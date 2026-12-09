"""Mide la cobertura de fruta por etapa en los árboles de pera y naranja."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from pycocotools import mask
import torch

from analysis.comparar_fusion import write_json
from analysis.evaluate_detector import load_official_evaluator, sha256
from analysis.validacion_profesor import check_checkpoint, score_agnostic
from main import image_to_tensor, load_detector, predict_region
from src.dataset import load_split
from src.inference_recortes import (
    AREA_CUTOFF, area_fusion_candidates, suppress_duplicates, tile_windows,
)


FOLDS = (1, 2)
STAGES = (
    "propuestas_rpn", "cajas_roi", "mascaras_por_region",
    "filtro_area", "supresion_duplicados", "salida_300",
)
SIZES = ("todas", "pequenas", "menos_de_64")
THRESHOLD = 0.5


def boxes_to_original(boxes, resized_size, window):
    """Convierte XYXY del modelo a XYWH en las coordenadas COCO de la foto."""
    left, top, right, bottom = window
    resized_height, resized_width = resized_size
    width_scale = (right - left) / resized_width
    height_scale = (bottom - top) / resized_height
    result = boxes.detach().cpu().numpy().copy()
    result[:, 2:] -= result[:, :2]
    result *= [width_scale, height_scale, width_scale, height_scale]
    result[:, :2] += [left, top]
    return result.tolist()


def prediction_stages(detector, tensor, image):
    height, width = image["height"], image["width"]
    stages = {"propuestas_rpn": [], "cajas_roi": []}
    window = (0, 0, width, height)

    def capture_rpn(_model, inputs, output):
        images = inputs[0]
        boxes = output[0][0]
        stages["propuestas_rpn"].extend(boxes_to_original(boxes, images.image_sizes[0], window))

    def capture_roi(_model, inputs, output):
        boxes = output[0][0]["boxes"]
        stages["cajas_roi"].extend(boxes_to_original(boxes, inputs[2][0], window))

    rpn_handle = detector.rpn.register_forward_hook(capture_rpn)
    roi_handle = detector.roi_heads.register_forward_hook(capture_roi)
    original_size = detector.transform.min_size
    try:
        full = [item for item, _ in predict_region(detector, tensor, image)]
        full.sort(key=lambda item: -item["score"])
        full = full[:300]
        tiled = []
        detector.transform.min_size = (800,)
        for window in dict.fromkeys(tile_windows(width, height)):
            left, top, right, bottom = window
            crop = tensor[:, top:bottom, left:right]
            tiled.extend(item for item, _ in predict_region(detector, crop, image, tile=window))
    finally:
        detector.transform.min_size = original_size
        rpn_handle.remove()
        roi_handle.remove()

    qualifying_tiles = [item for item in tiled if mask.area(item["segmentation"]) < AREA_CUTOFF]
    candidates = area_fusion_candidates(full, qualifying_tiles)
    deduplicated = suppress_duplicates(candidates, limit=None)
    stages.update({
        "mascaras_por_region": full + tiled,
        "filtro_area": candidates,
        "supresion_duplicados": deduplicated,
        "salida_300": deduplicated[:300],
    })
    return stages


def coverage(stages, annotations):
    zeros = [0] * len(annotations)
    gt_boxes = [item["bbox"] for item in annotations]
    gt_masks = [item["segmentation"] for item in annotations]
    flags = {}
    for stage, candidates in stages.items():
        if not candidates or not annotations:
            flags[stage] = np.zeros(len(annotations), dtype=bool)
            continue
        if stage in ("propuestas_rpn", "cajas_roi"):
            overlaps = mask.iou(candidates, gt_boxes, zeros)
        else:
            overlaps = mask.iou([item["segmentation"] for item in candidates], gt_masks, zeros)
        flags[stage] = (overlaps >= THRESHOLD).any(axis=0)
    return flags


def count_coverage(stages, annotations):
    flags = coverage(stages, annotations)
    area = np.array([annotation["area"] for annotation in annotations])
    groups = {"todas": area >= 0, "pequenas": area <= 1024, "menos_de_64": area < 64}
    return {
        size: {
            "frutas": int(selected.sum()),
            "cubiertas": {stage: int((selected & flags[stage]).sum()) for stage in STAGES},
            "perdidas": {
                f"{before}_a_{after}": int((selected & flags[before] & ~flags[after]).sum())
                for before, after in zip(STAGES, STAGES[1:])
            },
            "recuperadas": {
                f"{before}_a_{after}": int((selected & ~flags[before] & flags[after]).sum())
                for before, after in zip(STAGES, STAGES[1:])
            },
        } for size, selected in groups.items()
    }


def summarize(image_results):
    total = {}
    for size in SIZES:
        group = [image["coverage"][size] for image in image_results]
        values = {key: Counter() for key in ("cubiertas", "perdidas", "recuperadas")}
        for image in group:
            for key, counts in values.items():
                counts.update(image[key])
        fruits = sum(image["frutas"] for image in group)
        total[size] = {
            "frutas": fruits, **values,
            "fraccion_cubierta": {
                stage: count / fruits if fruits else None
                for stage, count in values["cubiertas"].items()
            },
        }
    return total


@torch.inference_mode()
def evaluate_tree(detector, data, gt, evaluator, image_ids, device):
    output, predictions = [], []
    for index, image_id in enumerate(image_ids, 1):
        image = gt.imgs[image_id]
        tensor = image_to_tensor(data / "images" / image["file_name"]).to(device)
        stages = prediction_stages(detector, tensor, image)
        annotations = [item for item in gt.imgToAnns[image_id] if not item["iscrowd"]]
        predictions.extend(stages["salida_300"])
        output.append({
            "image_id": image_id,
            "file_name": image["file_name"],
            "counts": {stage: len(items) for stage, items in stages.items()},
            "coverage": count_coverage(stages, annotations),
        })
        if index % 10 == 0 or index == len(image_ids):
            print(f"  {index}/{len(image_ids)} imágenes", flush=True)
    valid, warnings = evaluator.validate(predictions, gt)
    return {
        "summary": summarize(output), "images": output, "warnings": warnings,
        "images_at_300": sum(result["counts"]["salida_300"] == 300 for result in output),
        "official_final": score_agnostic(evaluator, gt, valid, image_ids),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--weights-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--images-per-tree", type=int, help="Muestra uniforme por ID para una prueba corta")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA no disponible. Activa una GPU T4 en Colab")
    if args.images_per_tree is not None and not 1 <= args.images_per_tree <= 50:
        parser.error("--images-per-tree debe estar entre 1 y 50")
    args.output.mkdir(parents=True, exist_ok=True)
    report_path = args.output / "diagnostico_etapas.json"
    if report_path.exists():
        parser.error(f"Ya existe {report_path}; usa otro directorio")
    evaluator = load_official_evaluator()
    gt = evaluator.load_gt(args.data / "annotations.json")
    report = {
        "iou_threshold": THRESHOLD, "images_per_tree": args.images_per_tree or 50,
        "device": torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
        "torch_version": str(torch.__version__), "trees": {},
    }
    for fold in FOLDS:
        train_ids, image_ids, info, checksum = load_split(args.data, args.splits, fold)
        run = args.weights_root / f"fold_{fold}" / "completo"
        weights = run / "detector.pth"
        check_checkpoint(run, fold=fold, train_ids=train_ids, val_ids=image_ids,
                         annotations_hash=checksum, mixed=False, epochs=5)
        if args.images_per_tree:
            indices = np.linspace(0, len(image_ids) - 1, args.images_per_tree, dtype=int)
            image_ids = [image_ids[index] for index in indices]
        tree = info["val_species"]
        print(f"Evaluando {tree} · {len(image_ids)} imágenes", flush=True)
        detector = load_detector(weights, args.device)
        result = evaluate_tree(detector, args.data, gt, evaluator, image_ids, args.device)
        result["checkpoint_sha256"] = sha256(weights)
        result["annotations_sha256"] = checksum
        result["fold"] = fold
        write_json(args.output / f"etapas_{tree}.json", result)
        report["trees"][tree] = result
        del detector
        if args.device == "cuda":
            torch.cuda.empty_cache()
    write_json(report_path, report)


if __name__ == "__main__":
    main()
