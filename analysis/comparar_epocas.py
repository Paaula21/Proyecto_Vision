"""Compara tres checkpoints de la misma trayectoria de entrenamiento por árbol."""

import argparse
from pathlib import Path
from statistics import mean
import subprocess
import sys
from time import perf_counter

import torch

from analysis.comparar_fusion import write_json
from analysis.evaluate_detector import load_json, load_official_evaluator, sha256
from analysis.validacion_profesor import COLAB_TRAINER, PROJECT, check_checkpoint, score_agnostic
from main import load_detector, write_predictions
from src.dataset import load_split


EPOCHS = (5, 8, 12)
TILING = "large-tiles"
METRICS = ("AP_agnostic", "AP_small_agnostic", "AP75_agnostic")


def train(args, fold, run, recovery=None):
    run.parent.mkdir(parents=True, exist_ok=True)
    resume_epoch, checkpoint, history = recovery if recovery else (0, None, None)
    command = [
        sys.executable, "-u", str(COLAB_TRAINER), "--data", str(args.data),
        "--splits", str(args.splits), "--fold", str(fold), "--device", args.device,
        "--output", str(run), "--epochs", str(EPOCHS[-1]), "--save-resume-state",
        "--learning-rate", "0.001", "--min-size", "960", "--small-anchors", "--seed", "42",
    ]
    snapshots = [str(epoch) for epoch in EPOCHS[:-1] if epoch > resume_epoch]
    if snapshots:
        command.extend(["--keep-epochs", *snapshots])
    if recovery:
        command.extend(["--resume-from", str(checkpoint), "--resume-history", str(history)])
    subprocess.run(command, cwd=PROJECT, check=True)


def recover_checkpoint(attempts):
    candidates = []
    for run in attempts:
        history = run / "training_history.json"
        if not history.is_file():
            continue
        epochs = load_json(history)["epochs"]
        if not epochs:
            continue
        latest = epochs[-1]["epoch"]
        candidates.append((latest, run / "detector.pth", history))
        candidates.extend((epoch, run / "checkpoints" / f"epoch_{epoch:03d}" / "detector.pth", history)
                          for epoch in EPOCHS[:-1] if epoch <= latest)
    for epoch, checkpoint, history in sorted(candidates, key=lambda item: item[0], reverse=True):
        if checkpoint.is_file():
            try:
                saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            except (OSError, EOFError, RuntimeError):
                continue
            if saved.get("epoch") == epoch and "optimizer_state_dict" in saved:
                return epoch, checkpoint, history
    return None


def training_attempt(args, fold, directory, species):
    original = directory / "entrenamiento"
    attempts = [original, *sorted(directory.glob("continuacion_*"))]
    for run in reversed(attempts):
        history = run / "training_history.json"
        if history.is_file() and len(load_json(history)["epochs"]) == EPOCHS[-1]:
            return run, attempts
    if not original.exists():
        print(f"Entrenando una trayectoria de 12 épocas para validar {species}", flush=True)
        train(args, fold, original)
        return original, attempts

    recovery = recover_checkpoint(list(reversed(attempts)))
    continuation = directory / f"continuacion_{len(attempts):03d}"
    if recovery:
        print(f"Reanudando {species} desde la época {recovery[0]} con su optimizador", flush=True)
    else:
        print(f"El entrenamiento incompleto no conserva el optimizador; reiniciando {species}", flush=True)
    train(args, fold, continuation, recovery)
    return continuation, [*attempts, continuation]


def snapshot_for(attempts, epoch, config):
    for attempt in reversed(attempts):
        snapshot = attempt / "checkpoints" / f"epoch_{epoch:03d}"
        if (snapshot / "detector.pth").is_file() and load_json(snapshot / "config.json") == config:
            return snapshot
    raise FileNotFoundError(f"Falta un checkpoint compatible de la época {epoch}")


def evaluate_epoch(args, evaluator, gt, ids, epoch, record, snapshot, directory, config, checksum, *, tiling=TILING):
    weights = snapshot / "detector.pth"
    if load_json(snapshot / "config.json") != config:
        raise ValueError(f"El checkpoint de la época {epoch} pertenece a otro entrenamiento")
    metadata = {
        "epoch": epoch, "checkpoint_sha256": sha256(weights), "annotations_sha256": checksum,
        "image_ids": ids, "tiling": tiling, "training_loss": record["loss"],
    }
    report_path = directory / f"metricas_ep{epoch}.json"
    predictions_path = directory / f"predicciones_ep{epoch}.json"
    if report_path.is_file():
        report = load_json(report_path)
        if any(report.get(key) != value for key, value in metadata.items()) or not predictions_path.is_file():
            raise ValueError(f"Resultados existentes incompatibles: {report_path}")
        return report

    print(f"Evaluando época {epoch} en {len(ids)} fotos reservadas", flush=True)
    detector = load_detector(weights, args.device)
    temporary = predictions_path.with_suffix(".json.tmp")
    started = perf_counter()
    write_predictions(args.data, temporary, detector, args.device, image_ids=ids, tiling=tiling)
    if args.device == "cuda":
        torch.cuda.synchronize()
    duration = perf_counter() - started
    predictions, warnings = evaluator.validate(load_json(temporary), gt)
    if {item["image_id"] for item in predictions} - set(ids):
        raise ValueError("El detector produjo predicciones fuera del árbol reservado")
    metrics = score_agnostic(evaluator, gt, predictions, ids)
    report = {**metadata, "metrics": metrics, "warnings": warnings, "inference_seconds": duration}
    temporary.replace(predictions_path)
    write_json(report_path, report)
    print(f"Época {epoch}: AP agnóstico {metrics['AP_agnostic']:.4f}", flush=True)
    return report


def compare(args):
    annotations = args.data / "annotations.json"
    split_data = {fold: load_split(args.data, args.splits, fold) for fold in args.folds}
    plan = {"folds": args.folds, "epochs": list(EPOCHS), "tiling": TILING,
            "annotations_sha256": sha256(annotations)}
    plan_path = args.output / "protocolo.json"
    args.output.mkdir(parents=True, exist_ok=True)
    if plan_path.is_file():
        if load_json(plan_path) != plan:
            raise ValueError("El directorio de resultados pertenece a otro protocolo")
    else:
        if any(args.output.iterdir()):
            raise ValueError("El directorio de resultados debe estar vacío")
        write_json(plan_path, plan)

    evaluator = load_official_evaluator()
    gt = evaluator.load_gt(annotations)
    trees = {}
    for fold, (train_ids, ids, info, checksum) in split_data.items():
        directory = args.output / f"fold_{fold}"
        run, attempts = training_attempt(args, fold, directory, info["val_species"])
        config = check_checkpoint(run, fold=fold, train_ids=train_ids, val_ids=ids,
                                  annotations_hash=checksum, mixed=False, epochs=EPOCHS[-1])
        history = load_json(run / "training_history.json")
        epochs = {}
        for epoch in EPOCHS:
            snapshot = run if epoch == EPOCHS[-1] else snapshot_for(attempts, epoch, config)
            epochs[str(epoch)] = evaluate_epoch(
                args, evaluator, gt, ids, epoch, history["epochs"][epoch - 1], snapshot, directory, config, checksum,
            )
        trees[info["val_species"]] = {"fold": fold, "training_images": len(train_ids),
                                     "recovery": history.get("recovery"), "evaluations": epochs}

    macro = {str(epoch): {metric: mean(tree["evaluations"][str(epoch)]["metrics"][metric]
                                      for tree in trees.values()) for metric in METRICS} for epoch in EPOCHS}
    report = {**plan, "trees": trees, "macro": macro}
    write_json(args.output / "comparacion_epocas.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "splits", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--folds", nargs="+", type=int, choices=range(4), default=[1])
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if len(set(args.folds)) != len(args.folds):
        parser.error("Selecciona cada árbol una sola vez")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("Activa una GPU para usar --device cuda")
    for key in ("data", "splits", "output"):
        setattr(args, key, getattr(args, key).resolve())
    compare(args)


if __name__ == "__main__":
    main()
