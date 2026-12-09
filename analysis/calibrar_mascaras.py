"""Reordena las máscaras de un detector congelado y mide el AP por árbol."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from pycocotools import mask
from scipy.optimize import linear_sum_assignment

from analysis.comparar_fusion import write_json
from analysis.evaluate_detector import load_json, load_official_evaluator, sha256
from analysis.validacion_profesor import check_checkpoint, score_agnostic
from main import load_detector, write_predictions
from src.dataset import load_split


FEATURES = ("score", "score_squared", "log_area", "box_fill", "elongation", "score_log_area")
METRICS = ("AP_agnostic", "AP_small_agnostic", "AP75_agnostic")
QUALITY_WEIGHT = 0.5
RIDGE = 0.01
AREA_BATCH_SIZE = 255  # pycocotools 2.0.11 overflows larger batches with NumPy 2.5.


def features(predictions):
    segments = [item["segmentation"] for item in predictions]
    scores = np.array([item["score"] for item in predictions])
    if not segments:
        return np.empty((0, len(FEATURES)))
    areas = np.concatenate([
        mask.area(segments[start:start + AREA_BATCH_SIZE])
        for start in range(0, len(segments), AREA_BATCH_SIZE)
    ]).astype(float)
    widths, heights = np.maximum(1, mask.toBbox(segments)[:, 2:]).T
    log_area = np.log1p(areas)
    return np.column_stack((
        scores, scores**2, log_area, areas / (widths * heights),
        np.abs(np.log(widths / heights)), scores * log_area,
    ))


def quality_targets(predictions, gt):
    """Asigna IoU por parejas únicas y excluye coincidencias solo con crowd."""
    by_image = defaultdict(list)
    for index, prediction in enumerate(predictions):
        by_image[prediction["image_id"]].append(index)
    targets = np.zeros(len(predictions))
    for image_id, indices in by_image.items():
        visible = []
        ignored = []
        for annotation in gt.imgToAnns[image_id]:
            (ignored if annotation["iscrowd"] else visible).append(annotation["segmentation"])
        segments = [predictions[index]["segmentation"] for index in indices]
        if visible:
            overlaps = mask.iou(segments, visible, [0] * len(visible))
            valid = overlaps >= 0.5
            reward = np.where(valid, min(overlaps.shape) + 1 + overlaps, 0)
            rows, columns = linear_sum_assignment(reward, maximize=True)
            for row, column in zip(rows, columns):
                if valid[row, column]:
                    targets[indices[row]] = overlaps[row, column]
        if ignored:
            crowd = mask.iou(segments, ignored, [1] * len(ignored)).max(axis=1)
            unmatched = targets[indices] == 0
            targets[np.array(indices)[unmatched & (crowd >= 0.5)]] = np.nan
    return targets


def fit(features_matrix, targets):
    keep = np.isfinite(targets)
    predictors, labels = features_matrix[keep], targets[keep]
    if not ((labels > 0).any() and (labels == 0).any()):
        raise ValueError("La calibración requiere coincidencias positivas y negativas")
    center = predictors.mean(axis=0)
    scale = predictors.std(axis=0)
    scale[scale == 0] = 1
    design = (predictors - center) / scale
    intercept = labels.mean()
    penalty = len(labels) * RIDGE * np.eye(design.shape[1])
    coefficients = np.linalg.solve(design.T @ design + penalty, design.T @ (labels - intercept))
    return {
        "features": FEATURES, "center": center.tolist(), "scale": scale.tolist(),
        "intercept": float(intercept), "coefficients": coefficients.tolist(),
        "quality_weight": QUALITY_WEIGHT, "ridge": RIDGE,
        "training_examples": len(labels), "positive_examples": int((labels > 0).sum()),
        "ignored_examples": int((~keep).sum()),
    }


def rerank(predictions, model):
    design = (features(predictions) - model["center"]) / model["scale"]
    quality = np.clip(model["intercept"] + design @ model["coefficients"], 0, 1)
    weight = model["quality_weight"]
    return [dict(item, score=(1 - weight) * item["score"] + weight * float(estimated))
            for item, estimated in zip(predictions, quality)]


def read_predictions(path, evaluator, gt, ids):
    raw = load_json(path)
    if {item["image_id"] for item in raw} - set(ids):
        raise ValueError(f"{path}: contiene predicciones fuera del conjunto esperado")
    return evaluator.validate(raw, gt)


def summarize(folds):
    macro = {kind: {key: mean(row[kind][key] for row in folds.values()) for key in METRICS}
             for kind in ("baseline", "calibrated")}
    delta = {key: macro["calibrated"][key] - macro["baseline"][key] for key in METRICS}
    return {"macro": macro, "delta": delta}


def compare(args):
    reference = load_json(args.reference / "comparacion_inferencia.json")
    if reference["variant"] != "large-tiles":
        raise ValueError("Se requiere la referencia de recortes a 960")
    evaluator = load_official_evaluator()
    gt = evaluator.load_gt(args.data / "annotations.json")
    splits = {fold: load_split(args.data, args.splits, fold) for fold in range(4)}
    reports = reference["folds"]
    strict = args.weights_root is not None
    selected = args.folds
    if len(set(selected)) != len(selected):
        raise ValueError("Los árboles solicitados deben ser distintos")

    validation = {}
    for fold, (_, ids, info, _) in splits.items():
        reference_fold = reports[str(fold)]
        if reference_fold["image_ids"] != ids or reference_fold["species"] != info["val_species"]:
            raise ValueError(f"Fold {fold}: la referencia usa otros IDs o especie")
        path = args.reference / f"predicciones_fold_{fold}.json"
        validation[fold] = read_predictions(path, evaluator, gt, ids)

    calibration = {}
    if not strict:
        for fold, (predictions, _) in validation.items():
            calibration[fold] = (features(predictions), quality_targets(predictions, gt))

    protocol = "frozen_checkpoint" if strict else "exploratory_archives"
    plan = {
        "protocol": protocol, "requested_folds": selected, "features": list(FEATURES),
        "quality_weight": QUALITY_WEIGHT, "ridge": RIDGE,
        "reference_sha256": sha256(args.reference / "comparacion_inferencia.json"),
        "annotations_sha256": splits[0][3],
    }
    plan_path = args.output / "protocolo.json"
    if plan_path.is_file():
        if load_json(plan_path) != plan:
            raise ValueError("El directorio de resultados pertenece a otro protocolo")
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        if any(args.output.iterdir()):
            raise ValueError("El directorio de resultados debe estar vacío")
        write_json(plan_path, plan)
    results = {}
    for fold in selected:
        train_ids, ids, info, checksum = splits[fold]
        validation_predictions, warnings = validation[fold]
        if strict:
            run = args.weights_root / f"fold_{fold}" / "completo"
            check_checkpoint(run, fold=fold, train_ids=train_ids, val_ids=ids,
                             annotations_hash=checksum, mixed=False, epochs=5)
            weights = run / "detector.pth"
            if sha256(weights) != reports[str(fold)]["checkpoint_sha256"]:
                raise ValueError(f"{weights}: los pesos no coinciden con la referencia")
            cache = args.output / f"ajuste_fold_{fold}.json"
            if not cache.is_file():
                detector = load_detector(weights, args.device)
                temporary = cache.with_suffix(".json.tmp")
                write_predictions(args.data, temporary, detector, args.device,
                                  image_ids=train_ids, tiling="large-tiles")
                temporary.replace(cache)
                del detector
            examples, _ = read_predictions(cache, evaluator, gt, train_ids)
            x, y = features(examples), quality_targets(examples, gt)
        else:
            others = [calibration[index] for index in splits if index != fold]
            x, y = (np.concatenate(part) for part in zip(*others))
        model = fit(x, y)
        start = perf_counter()
        candidate = rerank(validation_predictions, model)
        elapsed = perf_counter() - start
        baseline = score_agnostic(evaluator, gt, validation_predictions, ids)
        expected = reports[str(fold)]["candidate"]["AP_agnostic"]
        if abs(baseline["AP_agnostic"] - expected) > 1e-6:
            raise ValueError(f"Fold {fold}: el AP de referencia no se reproduce")
        calibrated = score_agnostic(evaluator, gt, candidate, ids)
        write_json(args.output / f"calibrador_fold_{fold}.json", model)
        write_json(args.output / f"predicciones_calibradas_fold_{fold}.json", candidate)
        results[str(fold)] = {
            "species": info["val_species"], "evaluation_image_ids": ids,
            "calibration_image_ids": train_ids, "detections": len(candidate),
            "baseline": baseline, "calibrated": calibrated, "warnings": warnings,
            "seconds_reranking": elapsed,
        }
        print(f"{info['val_species']}: {baseline['AP_agnostic']:.4f} -> {calibrated['AP_agnostic']:.4f}",
              flush=True)
    write_json(args.output / "comparacion_calibracion.json", {
        **plan,
        "limitation": (
            "El detector se ajustó con los árboles que se usan para calibrar; el árbol evaluado queda reservado."
            if strict else "Las predicciones de ajuste vienen de otros checkpoints que vieron el árbol evaluado."
        ),
        "reference": str(args.reference), "folds": results, **summarize(results),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    protocol = parser.add_mutually_exclusive_group(required=True)
    protocol.add_argument("--weights-root", type=Path, help="Ajuste estricto con el mismo detector congelado")
    protocol.add_argument("--exploratory-archives", action="store_true", help="Prueba CPU, con fuga indirecta")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--folds", nargs="+", type=int, choices=range(4), default=list(range(4)))
    compare(parser.parse_args())


if __name__ == "__main__":
    main()

