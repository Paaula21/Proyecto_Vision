"""Compara dos fusiones con los pesos ya entrenados de cada árbol reservado."""

import argparse
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from analysis.evaluate_detector import load_official_evaluator, sha256
from analysis.validacion_profesor import check_checkpoint, score_agnostic
from main import fuse_image_regions, iter_image_regions, load_detector
from src.dataset import load_split


MODES = ("legacy", "preserve-small")
METRICS = ("AP_agnostic", "AP_small_agnostic", "AP75_agnostic")


def summarize(folds):
    macro = {
        mode: {
            metric: mean(values) if (values := [
                fold["variants"][mode]["metrics"][metric]
                for fold in folds.values()
                if fold["variants"][mode]["metrics"][metric] is not None
            ]) else None
            for metric in METRICS
        }
        for mode in MODES
    }
    delta = {
        metric: macro["preserve-small"][metric] - macro["legacy"][metric]
        if all(macro[mode][metric] is not None for mode in MODES) else None
        for metric in METRICS
    }
    improved = sum(
        fold["variants"]["preserve-small"]["metrics"]["AP_agnostic"]
        > fold["variants"]["legacy"]["metrics"]["AP_agnostic"]
        for fold in folds.values()
    )
    promote = (delta["AP_agnostic"] >= 0.003 - 1e-12
               and delta["AP_small_agnostic"] is not None and delta["AP_small_agnostic"] > 0
               and improved >= 3)
    profiles = {
        "mean_seconds_per_image": {
            mode: mean(fold["variants"][mode]["seconds_per_image"] for fold in folds.values())
            for mode in MODES
        },
        "peak_cuda_allocated_bytes": mean_memory(folds, "peak_cuda_allocated_bytes"),
        "peak_cuda_reserved_bytes": mean_memory(folds, "peak_cuda_reserved_bytes"),
    }
    return {
        "macro": macro, "delta_preserve_small": delta, "trees_improved": improved,
        "selected_tiling": "preserve-small" if promote else "legacy", "profile": profiles,
    }


def mean_memory(folds, key):
    values = [fold[key] for fold in folds.values() if fold[key] is not None]
    return {"mean": mean(values), "max": max(values)} if values else None


def evaluate_pair(data, detector, device, val_ids, evaluator, gt, destination):
    import torch

    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    common_seconds = 0.0
    fusion_seconds = dict.fromkeys(MODES, 0.0)
    predictions = {mode: [] for mode in MODES}
    started = perf_counter()
    for full, tiled in iter_image_regions(data, detector, device, image_ids=val_ids, tiling="legacy"):
        common_seconds += perf_counter() - started
        for mode in MODES:
            started = perf_counter()
            predictions[mode].extend(fuse_image_regions(full, tiled, mode))
            fusion_seconds[mode] += perf_counter() - started
        started = perf_counter()

    result = {
        "shared_inference_seconds": common_seconds,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved() if device == "cuda" else None,
        "variants": {},
    }
    for mode, raw in predictions.items():
        valid, warnings = evaluator.validate(raw, gt)
        if any(item["image_id"] not in val_ids for item in valid):
            raise ValueError(f"{mode}: detecciones fuera de los ID del árbol reservado")
        write_json(destination / f"predicciones_{mode}.json", valid)
        result["variants"][mode] = {
            "metrics": score_agnostic(evaluator, gt, valid, val_ids),
            "fusion_seconds": fusion_seconds[mode],
            "seconds_per_image": (common_seconds + fusion_seconds[mode]) / len(val_ids),
            "warnings": warnings,
        }
    return result


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def compare(data, splits, weights_root, output, device):
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA no disponible. Activa una GPU en Colab")
    annotation_file = data / "annotations.json"
    runs = []
    for fold in range(4):
        train_ids, val_ids, info, annotation_hash = load_split(data, splits, fold)
        run = weights_root / f"fold_{fold}" / "completo"
        check_checkpoint(
            run, fold=fold, train_ids=train_ids, val_ids=val_ids,
            annotations_hash=annotation_hash, mixed=False, epochs=5,
        )
        weights = run / "detector.pth"
        runs.append((fold, val_ids, info["val_species"], weights, sha256(weights)))

    output.mkdir(parents=True)
    evaluator = load_official_evaluator()
    gt = evaluator.load_gt(annotation_file)
    folds = {}
    for fold, val_ids, species, weights, weights_hash in runs:
        destination = output / f"fold_{fold}"
        destination.mkdir()
        print(f"Evaluando {species} · {len(val_ids)} fotos · dos fusiones", flush=True)
        started = perf_counter()
        detector = load_detector(weights, device)
        if device == "cuda":
            torch.cuda.synchronize()
        load_seconds = perf_counter() - started
        result = evaluate_pair(data, detector, device, val_ids, evaluator, gt, destination)
        folds[str(fold)] = {
            "species": species, "image_ids": val_ids, "checkpoint_sha256": weights_hash,
            "load_seconds": load_seconds, **result,
        }
        write_json(destination / "metricas.json", folds[str(fold)])
        for mode in MODES:
            print(f"  {mode} · AP {result['variants'][mode]['metrics']['AP_agnostic']:.4f}", flush=True)
        del detector
        if device == "cuda":
            torch.cuda.empty_cache()

    report = {
        "protocol": "paired_fusion_leave_one_tree_out",
        "annotations_sha256": annotation_hash,
        "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
        "torch_version": str(torch.__version__),
        "folds": folds, **summarize(folds),
    }
    write_json(output / "comparacion_fusion.json", report)
    print(f"Fusión elegida: {report['selected_tiling']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--weights-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    compare(args.data, args.splits, args.weights_root, args.output, args.device)


if __name__ == "__main__":
    main()
