"""Evalúa una variante de inferencia con los pesos entrenados por árbol."""

import argparse
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch

from analysis.comparar_fusion import write_json
from analysis.evaluate_detector import load_json, load_official_evaluator, sha256
from analysis.validacion_profesor import check_checkpoint, score_agnostic
from main import load_detector, write_predictions
from src.dataset import load_split


VARIANTS = ("large-tiles", "flip-tta")
METRICS = ("AP_agnostic", "AP_small_agnostic", "AP75_agnostic")


def summarize(folds):
    macro = {
        source: {metric: mean(fold[source][metric] for fold in folds.values()) for metric in METRICS}
        for source in ("baseline", "candidate")
    }
    delta = {metric: macro["candidate"][metric] - macro["baseline"][metric] for metric in METRICS}
    latency = mean(fold["profile"]["seconds_per_image"] for fold in folds.values())
    load = max(fold["profile"]["load_seconds"] for fold in folds.values())
    peaks = [
        fold["profile"]["peak_cuda_reserved_bytes"] for fold in folds.values()
        if fold["profile"]["peak_cuda_reserved_bytes"] is not None
    ]
    peak = max(peaks) if peaks else None
    estimate = load + 200 * latency
    return {
        "macro": macro, "delta": delta,
        "trees_improved": sum(
            fold["candidate"]["AP_agnostic"] > fold["baseline"]["AP_agnostic"]
            for fold in folds.values()
        ),
        "profile": {
            "mean_seconds_per_image": latency,
            "estimated_seconds_for_200": estimate,
            "max_peak_cuda_reserved_bytes": peak,
            "within_estimated_resource_limits": (
                estimate <= 1200 and peak <= 6 * 1024**3 if peak is not None else None
            ),
        },
    }


def run_fold(data, evaluator, gt, weights, ids, device, variant, predictions_path):
    started = perf_counter()
    detector = load_detector(weights, device)
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    load_seconds = perf_counter() - started
    started = perf_counter()
    write_predictions(data, predictions_path, detector, device, image_ids=ids, tiling=variant)
    if device == "cuda":
        torch.cuda.synchronize()
    duration = perf_counter() - started
    profile = {
        "load_seconds": load_seconds, "inference_seconds_including_json": duration,
        "seconds_per_image": duration / len(ids),
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved() if device == "cuda" else None,
    }
    del detector
    if device == "cuda":
        torch.cuda.empty_cache()
    candidates, warnings = evaluator.validate(load_json(predictions_path), gt)
    if {item["image_id"] for item in candidates} - set(ids):
        raise ValueError(f"{predictions_path}: predicciones fuera del árbol reservado")
    return score_agnostic(evaluator, gt, candidates, ids), profile, warnings


def compare(args):
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA no disponible. Activa una GPU T4")
    baseline = load_json(args.baseline)
    annotations = args.data / "annotations.json"
    if baseline["annotations_sha256"] != sha256(annotations):
        raise ValueError("La referencia se midió con otras anotaciones")
    inputs = []
    for fold in range(4):
        train_ids, ids, info, checksum = load_split(args.data, args.splits, fold)
        run = args.weights_root / f"fold_{fold}" / "completo"
        weights = run / "detector.pth"
        check_checkpoint(run, fold=fold, train_ids=train_ids, val_ids=ids,
                         annotations_hash=checksum, mixed=False, epochs=5)
        reference = baseline["folds"][str(fold)]
        checksum_weights = sha256(weights)
        if reference["checkpoint_sha256"] != checksum_weights or reference["image_ids"] != ids:
            raise ValueError(f"El árbol {fold} no coincide en pesos e imágenes con la referencia")
        inputs.append((fold, ids, info["val_species"], weights, checksum_weights, reference))

    args.output.mkdir(parents=True)
    evaluator = load_official_evaluator()
    gt = evaluator.load_gt(annotations)
    folds = {}
    for fold, ids, species, weights, checksum, ref in inputs:
        print(f"{args.variant} · {species} · {len(ids)} fotos", flush=True)
        predictions = args.output / f"predicciones_fold_{fold}.json"
        metrics, profile, warnings = run_fold(
            args.data, evaluator, gt, weights, ids, device, args.variant, predictions,
        )
        folds[str(fold)] = {
            "species": species, "image_ids": ids, "checkpoint_sha256": checksum,
            "baseline": ref["variants"]["legacy"]["metrics"], "candidate": metrics,
            "profile": profile, "warnings": warnings,
        }
        write_json(args.output / f"metricas_fold_{fold}.json", folds[str(fold)])
        print(f"  AP agnóstico {metrics['AP_agnostic']:.4f} · {profile['seconds_per_image']:.2f} s/foto",
              flush=True)
    report = {
        "variant": args.variant, "baseline_variant": "legacy",
        "baseline_sha256": sha256(args.baseline), "folds": folds,
        "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
        "torch_version": str(torch.__version__), **summarize(folds),
    }
    write_json(args.output / "comparacion_inferencia.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--weights-root", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    compare(parser.parse_args())


if __name__ == "__main__":
    main()
