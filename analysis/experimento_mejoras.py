"""Entrena y compara las mejoras en cuatro árboles reservados."""

import argparse
from pathlib import Path
from statistics import mean
import subprocess
import sys
from types import SimpleNamespace

import torch

from analysis import calibrar_mascaras as calibration
from analysis import comparar_epocas as epochs
from analysis.comparar_fusion import write_json
from analysis.evaluate_detector import load_json, load_official_evaluator, sha256
from analysis.validacion_profesor import score_agnostic
from main import load_detector, write_predictions
from src.dataset import load_split


FOLDS = (0, 1, 2, 3)
METRICS = ("AP_agnostic", "AP_small_agnostic", "AP50_agnostic", "AP75_agnostic")
VARIANTS = {
    "ep5_800": "5 épocas · recortes a 800",
    "ep5_960": "5 épocas · recortes a 960",
    "ep8_960": "8 épocas · recortes a 960",
    "ep12_960": "12 épocas · recortes a 960",
    "ep12_calibrado": "12 épocas · recortes a 960 · calibración",
}
CONTRASTS = (
    ("Aumentar recortes de 800 a 960", "ep5_800", "ep5_960"),
    ("Entrenar de 5 a 8 épocas", "ep5_960", "ep8_960"),
    ("Entrenar de 8 a 12 épocas", "ep8_960", "ep12_960"),
    ("Entrenar de 5 a 12 épocas", "ep5_960", "ep12_960"),
    ("Calibrar la calidad de máscara", "ep12_960", "ep12_calibrado"),
    ("Cambio combinado", "ep5_800", "ep12_calibrado"),
)


def calibrate(args, directory, source, weights, train_ids, val_ids, evaluator, gt, provenance):
    report_path = directory / "metricas_ep12_calibrado.json"
    calibration_predictions = directory / "predicciones_entrenamiento_ep12.json"
    validation_predictions = directory / "predicciones_calibradas_ep12.json"
    model_path = directory / "calibrador_ep12.json"
    metadata = {"checkpoint_sha256": provenance["checkpoint_sha256"],
                "annotations_sha256": provenance["annotations_sha256"],
                "tiling": epochs.TILING, "calibration_image_ids": train_ids, "image_ids": val_ids}
    if report_path.is_file():
        report = load_json(report_path)
        if (any(report.get(key) != value for key, value in metadata.items())
                or not all(path.is_file() for path in (calibration_predictions, validation_predictions, model_path))):
            raise ValueError(f"Calibración guardada incompatible: {report_path}")
        return report

    if not calibration_predictions.is_file():
        print(f"Generando predicciones de ajuste en {len(train_ids)} fotos de entrenamiento", flush=True)
        detector = load_detector(weights, args.device)
        temporary = calibration_predictions.with_suffix(".json.tmp")
        write_predictions(args.data, temporary, detector, args.device, image_ids=train_ids, tiling=epochs.TILING)
        temporary.replace(calibration_predictions)
        del detector
    examples, _ = calibration.read_predictions(calibration_predictions, evaluator, gt, train_ids)
    baseline, _ = calibration.read_predictions(source, evaluator, gt, val_ids)
    model = calibration.fit(calibration.features(examples), calibration.quality_targets(examples, gt))
    candidate = calibration.rerank(baseline, model)
    metrics = score_agnostic(evaluator, gt, candidate, val_ids)
    write_json(model_path, model)
    write_json(validation_predictions, candidate)
    report = {**metadata, "metrics": metrics, "detections": len(candidate)}
    write_json(report_path, report)
    return report


def run_fold(args, fold, evaluator, gt):
    train_ids, val_ids, info, checksum = load_split(args.data, args.splits, fold)
    species = info["val_species"]
    directory = args.output / f"fold_{fold}"
    print(f"\nÁrbol {species}: {len(train_ids)} fotos de entrenamiento y {len(val_ids)} reservadas", flush=True)
    epoch_args = SimpleNamespace(data=args.data, splits=args.splits, output=directory / "epocas",
                                 folds=[fold], device=args.device)
    trajectory = epochs.compare(epoch_args)["trees"][species]
    evaluations = trajectory["evaluations"]
    training_dir = epoch_args.output / f"fold_{fold}"
    run, attempts = epochs.training_attempt(epoch_args, fold, training_dir, species)
    config = load_json(run / "config.json")
    reference_dir = directory / "referencia_800"
    reference_dir.mkdir(exist_ok=True)
    reference = epochs.evaluate_epoch(
        args, evaluator, gt, val_ids, 5, {"loss": evaluations["5"]["training_loss"]},
        epochs.snapshot_for(attempts, 5, config), reference_dir, config, checksum, tiling="legacy",
    )
    calibrated = calibrate(args, directory, training_dir / "predicciones_ep12.json", run / "detector.pth",
                           train_ids, val_ids, evaluator, gt, evaluations["12"])
    if calibrated["image_ids"] != evaluations["12"]["image_ids"]:
        raise ValueError("La calibración no se evaluó sobre las mismas fotos")
    results = {"ep5_800": reference, **{f"ep{epoch}_960": evaluations[str(epoch)] for epoch in epochs.EPOCHS},
               "ep12_calibrado": calibrated}
    row = {"species": species, "training_images": len(train_ids), "validation_images": len(val_ids),
           "recovery": trajectory.get("recovery"), "variants": results}
    print(f"{species} · AP agnóstico final: {calibrated['metrics']['AP_agnostic']:.4f}", flush=True)
    return row


def difference(before, after):
    return {metric: after[metric] - before[metric] for metric in METRICS}


def summarize(folds):
    macro = {name: {metric: mean(row["variants"][name]["metrics"][metric] for row in folds.values())
                    for metric in METRICS} for name in VARIANTS}
    changes = {label: difference(macro[before], macro[after]) for label, before, after in CONTRASTS}
    return {"completed_folds": list(folds), "folds": folds, "macro": macro, "changes": changes}


def markdown(report):
    def row(label, metrics, signed=False):
        spec = "+.2f" if signed else ".2f"
        return "| " + " | ".join([label, *[format(100 * metrics[key], spec).replace(".", ",") for key in METRICS]]) + " |"

    columns = "| Variante | AP agnóstico | AP pequeño | AP50 | AP75 |\n|---|---:|---:|---:|---:|"
    status = "Completo" if len(report["folds"]) == len(FOLDS) else "Parcial"
    lines = ["# g3 · Evaluación de mejoras por árbol", "",
             f"**{status}.** {len(report['folds'])} de {len(FOLDS)} árboles evaluados.", "",
             "Mask R-CNN V1 entrenado por árbol reservado. El umbral de máscara se mantiene en 0,50. "
             "La calibración ajusta las puntuaciones con las predicciones de entrenamiento del mismo detector "
             "congelado. Cada árbol queda fuera tanto del entrenamiento como del ajuste de su calibrador.", "",
             "## Media macro de los árboles evaluados", "", columns]
    lines.extend(row(label, report["macro"][name]) for name, label in VARIANTS.items())
    lines.extend(["", "## Cambio de cada intervención en puntos de AP", "", columns])
    lines.extend(row(label, report["changes"][label], signed=True) for label, _, _ in CONTRASTS)
    for fold, tree in report["folds"].items():
        lines.extend(["", f"## {tree['species']} · fold {fold}", "", columns])
        lines.extend(row(label, tree["variants"][name]["metrics"]) for name, label in VARIANTS.items())
        lines.extend(["", "Cambios dentro de este árbol.", "", columns])
        lines.extend(row(label, difference(tree["variants"][before]["metrics"], tree["variants"][after]["metrics"]),
                         signed=True) for label, before, after in CONTRASTS)
        if tree["recovery"]:
            recovery = tree["recovery"]
            lines.extend(["", f"Entrenamiento reanudado desde la época {recovery['from_epoch']}. "
                          f"Se restauró el estado aleatorio: {'sí' if recovery['rng_restored'] else 'no'}."])
    lines.extend(["", "Los cuatro árboles pertenecen a cuatro especies distintas. El AP agnóstico mide "
                  "localización y máscaras, y no estima el AP por especie del test oculto.", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "splits", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--worker-fold", type=int, choices=FOLDS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("Activa una GPU para usar --device cuda")
    for key in ("data", "splits", "output"):
        setattr(args, key, getattr(args, key).resolve())
    annotations = args.data / "annotations.json"
    plan = {"folds": list(FOLDS), "variants": list(VARIANTS), "annotations_sha256": sha256(annotations)}
    args.output.mkdir(parents=True, exist_ok=True)
    plan_path = args.output / "protocolo.json"
    if not plan_path.is_file() and not any(args.output.iterdir()):
        write_json(plan_path, plan)
    if not plan_path.is_file() or load_json(plan_path) != plan:
        raise ValueError("La carpeta de resultados corresponde a otro experimento")

    if args.worker_fold is not None:
        evaluator = load_official_evaluator()
        gt = evaluator.load_gt(annotations)
        fold = args.worker_fold
        fold_path = args.output / f"fold_{fold}" / "comparacion_mejoras.json"
        write_json(fold_path, run_fold(args, fold, evaluator, gt))
        return

    folds = {}
    for fold in FOLDS:
        fold_path = args.output / f"fold_{fold}" / "comparacion_mejoras.json"
        if not fold_path.is_file():
            # The worker exits between folds, releasing its entire CUDA context, including cached allocations.
            subprocess.run([
                sys.executable, "-u", "-m", "analysis.experimento_mejoras",
                "--data", str(args.data), "--splits", str(args.splits), "--output", str(args.output),
                "--device", args.device, "--worker-fold", str(fold),
            ], cwd=epochs.PROJECT, check=True)
        folds[str(fold)] = load_json(fold_path)
        report = summarize(folds)
        write_json(args.output / "comparacion_mejoras.json", report)
        temp = args.output / "informe_mejoras.tmp"
        temp.write_text(markdown(report), encoding="utf-8")
        temp.replace(args.output / "informe_mejoras.md")
        print(f"Árboles terminados: {len(folds)}/{len(FOLDS)}", flush=True)


if __name__ == "__main__":
    main()
