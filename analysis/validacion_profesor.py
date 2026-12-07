"""Compara dos recetas de entrenamiento en las fotos anotadas del profesor."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean
import subprocess
import sys
import tempfile

from analysis.evaluate_detector import load_json, load_official_evaluator, sha256
from main import load_detector, write_predictions
from src.dataset import load_split


PROJECT = Path(__file__).resolve().parents[1]
COLAB_TRAINER = PROJECT / "colab_vision/team_g3_recortes/team_g3/train.py"
MODES = {"foto_completa": None, "foto_y_recortes": "legacy"}


def check_checkpoint(run, *, fold, train_ids, val_ids, annotations_hash, mixed, epochs):
    config = load_json(run / "config.json")
    expected = {
        "fold": fold, "annotations_sha256": annotations_hash,
        "epochs": epochs, "min_size": 960, "small_anchors": True,
        "learning_rate": 0.001, "seed": 42, "batch_size": 1,
        "iscrowd_training": "included_as_positive",
    }
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError(f"{run}: configuración distinta de la receta de comparación")
    if set(config["train_ids"]) != set(train_ids) or set(config["val_ids"]) != set(val_ids):
        raise ValueError(f"{run}: pesos de otro split o entrenados con las imágenes evaluadas")
    if bool(config.get("mixed_crops")) != mixed:
        raise ValueError(f"{run}: modo de entrenamiento incompatible")
    history = load_json(run / "training_history.json")["epochs"]
    if [entry["epoch"] for entry in history] != list(range(1, epochs + 1)):
        raise ValueError(f"{run}: entrenamiento incompleto")
    return config


def train_checkpoint(run, *, data, splits, fold, mixed, epochs, device):
    run.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".entrenamiento-", dir=run.parent) as stage:
        staged_run = Path(stage) / "run"
        command = [
            sys.executable, str(COLAB_TRAINER), "--data", str(data), "--splits", str(splits),
            "--fold", str(fold), "--device", device, "--output", str(staged_run),
            "--epochs", str(epochs), "--learning-rate", "0.001", "--min-size", "960",
            "--small-anchors", "--seed", "42",
        ]
        if mixed:
            command.append("--mixed-crops")
        subprocess.run(command, cwd=PROJECT, check=True)
        staged_run.rename(run)


def score_agnostic(evaluator, gt, predictions, image_ids):
    precision = evaluator._coco_eval(gt, predictions, image_ids, use_cats=False)
    metrics = {
        "AP_agnostic": evaluator._ap(precision),
        "AP50_agnostic": evaluator._ap(precision, t=0),
        "AP75_agnostic": evaluator._ap(precision, t=5),
        "AP_small_agnostic": evaluator._ap(precision, a=1),
        "AP_medium_agnostic": evaluator._ap(precision, a=2),
        "AP_large_agnostic": evaluator._ap(precision, a=3),
    }
    return {key: value if math.isfinite(value) else None for key, value in metrics.items()}


def evaluate_fold(data, output, fold, val_ids, gt, evaluator, device, recipe, weights):
    output.mkdir(parents=True, exist_ok=True)
    detector = load_detector(weights, device)
    scores = {}
    for mode, tiling in MODES.items():
        path = output / f"{recipe}_{mode}.json"
        write_predictions(data, path, detector, device, image_ids=val_ids, tiling=tiling)
        predictions, warnings = evaluator.validate(load_json(path), gt)
        if any(item["image_id"] not in val_ids for item in predictions):
            raise ValueError(f"{path}: predicciones fuera del árbol reservado")
        metrics = score_agnostic(evaluator, gt, predictions, val_ids)
        print(f"Fold {fold} · {recipe} / {mode} · AP agnóstico {metrics['AP_agnostic']:.4f}", flush=True)
        scores[mode] = {"metrics": metrics, "warnings": warnings}
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=PROJECT / "fruits_part1/train")
    parser.add_argument("--splits", type=Path, default=PROJECT / "splits")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--folds", type=int, nargs="+", choices=range(4), default=list(range(4)))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--train", action="store_true", help="Entrena los checkpoints que falten")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs debe ser positivo")
    if args.device == "cuda":
        import torch
        if not torch.cuda.is_available():
            parser.error("CUDA no disponible. Usa una GPU de Colab o indica --device cpu")

    data = args.data.resolve()
    splits = args.splits.resolve()
    output = args.output.resolve()
    report_path = output / "comparacion_profesor.json"
    if report_path.exists():
        parser.error(f"Ya existe {report_path}; usa otro directorio para otra comparación")

    evaluator = load_official_evaluator()
    gt = evaluator.load_gt(data / "annotations.json")
    report = {
        "protocol": "leave_one_tree_out",
        "primary_metric": "AP_agnostic",
        "epochs": args.epochs,
        "annotations_sha256": sha256(data / "annotations.json"),
        "folds": {},
    }
    for fold in sorted(set(args.folds)):
        train_ids, val_ids, info, annotations_hash = load_split(data, splits, fold)
        fold_out = output / f"fold_{fold}"
        fold_result = {"validation_species": info["val_species"], "image_ids": val_ids, "runs": {}}
        for recipe, mixed in (("completo", False), ("mixto", True)):
            run = fold_out / recipe
            if args.train and not run.exists():
                train_checkpoint(run, data=data, splits=splits, fold=fold, mixed=mixed,
                                 epochs=args.epochs, device=args.device)
            if not (run / "detector.pth").is_file():
                parser.error(f"Falta {run / 'detector.pth'}. Añade --train para entrenarlo")
            config = check_checkpoint(
                run, fold=fold, train_ids=train_ids, val_ids=val_ids,
                annotations_hash=annotations_hash, mixed=mixed, epochs=args.epochs,
            )
            weights = run / "detector.pth"
            fold_result["runs"][recipe] = {
                "config": config,
                "checkpoint_sha256": sha256(weights),
                "variants": evaluate_fold(data, fold_out, fold, val_ids, gt, evaluator, args.device, recipe, weights),
            }
        report["folds"][str(fold)] = fold_result
        (fold_out / "metricas.json").write_text(json.dumps(fold_result, indent=2) + "\n", encoding="utf-8")
    report["macro_AP_agnostic"] = {
        recipe: {
            mode: mean(
                fold["runs"][recipe]["variants"][mode]["metrics"]["AP_agnostic"]
                for fold in report["folds"].values()
            )
            for mode in MODES
        }
        for recipe in ("completo", "mixto")
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
