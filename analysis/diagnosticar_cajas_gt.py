"""Mide el efecto de sustituir las cajas predichas por cajas anotadas."""

import argparse
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from pycocotools import mask
from scipy.optimize import linear_sum_assignment
from torchvision.models.detection.roi_heads import maskrcnn_inference, paste_masks_in_image
from torchvision.models.detection.transform import resize_boxes

from analysis.comparar_fusion import write_json
from analysis.evaluate_detector import load_official_evaluator, sha256
from analysis.validacion_profesor import check_checkpoint
from main import coco_rle, image_to_tensor, load_detector
from src.dataset import load_split


def pair_boxes(overlaps, threshold=0.5):
    valid = overlaps >= threshold
    rewards = np.where(valid, min(overlaps.shape) + 1 + overlaps, 0)
    predicted, annotated = linear_sum_assignment(rewards, maximize=True)
    keep = valid[predicted, annotated]
    return predicted[keep], annotated[keep]


def as_xywh(boxes):
    converted = boxes.detach().cpu().numpy().copy()
    converted[:, 2:] -= converted[:, :2]
    return converted.tolist()


def box_iou(boxes, targets, resized_shape, original_shape):
    if not len(boxes):
        return np.zeros((0, len(targets)))
    original = resize_boxes(boxes, resized_shape, original_shape)
    return mask.iou(as_xywh(original), targets, [0] * len(targets))


def classify(roi, features, boxes, image_shapes):
    pooled = roi.box_roi_pool(features, boxes, image_shapes)
    return roi.box_predictor(roi.box_head(pooled))


def aligned_mask_scores(roi, features, boxes, labels, annotations, resized_shape, original_shape, thresholds):
    scores = {str(threshold): [] for threshold in thresholds}
    # Keep only a handful of full-resolution masks on the GPU at once.
    for start in range(0, len(boxes), 16):
        batch = slice(start, start + 16)
        pooled = roi.mask_roi_pool(features, [boxes[batch]], [resized_shape])
        logits = roi.mask_predictor(roi.mask_head(pooled))
        probabilities = maskrcnn_inference(logits, [labels[batch]])[0]
        original_boxes = resize_boxes(boxes[batch], resized_shape, original_shape)
        masks = paste_masks_in_image(probabilities, original_boxes, original_shape)
        probabilities = masks[:, 0].cpu().numpy()
        expected = [item["segmentation"] for item in annotations[batch]]
        expected_areas = mask.area(expected).astype(float)
        for threshold in thresholds:
            binary = probabilities >= threshold
            segmentations = [coco_rle(item) for item in binary]
            ious = np.diag(mask.iou(segmentations, expected, [0] * len(expected)))
            areas = mask.area(segmentations).astype(float)
            intersection = ious * (areas + expected_areas) / (1 + ious)
            precision = np.divide(intersection, areas, out=np.zeros_like(intersection), where=areas > 0)
            recall = intersection / expected_areas
            scores[str(threshold)].extend(zip(ious.tolist(), precision.tolist(), recall.tolist()))
    return scores


@torch.inference_mode()
def diagnose_image(detector, tensor, annotations, thresholds=(0.5,)):
    if not annotations:
        return []

    original_shape = tensor.shape[-2:]
    transformed, _ = detector.transform([tensor])
    resized_shape = transformed.image_sizes[0]
    features = detector.backbone(transformed.tensors)
    if isinstance(features, torch.Tensor):
        features = OrderedDict([(str(0), features)])
    rpn, _ = detector.rpn(transformed, features)
    roi = detector.roi_heads
    logits, regression = classify(roi, features, rpn, transformed.image_sizes)
    boxes, _, labels = roi.postprocess_detections(logits, regression, rpn, transformed.image_sizes)
    targets = [item["bbox"] for item in annotations]
    rpn_iou = box_iou(rpn[0], targets, resized_shape, original_shape)
    roi_iou = box_iou(boxes[0], targets, resized_shape, original_shape)
    predicted, annotated = pair_boxes(roi_iou)

    gt_boxes = tensor.new_tensor(targets)
    gt_boxes[:, 2:] += gt_boxes[:, :2]
    gt_boxes = resize_boxes(gt_boxes, original_shape, resized_shape)
    gt_logits, _ = classify(roi, features, [gt_boxes], transformed.image_sizes)
    gt_labels = gt_logits[:, 1:].argmax(dim=1) + 1
    predicted_rows = labels[0].new_tensor(predicted)
    annotation_rows = labels[0].new_tensor(annotated)
    labels_matched = labels[0][predicted_rows]
    gt_labels[annotation_rows] = labels_matched

    predicted_scores = aligned_mask_scores(
        roi, features, boxes[0][predicted_rows], labels_matched,
        [annotations[index] for index in annotated], resized_shape, original_shape, thresholds,
    )
    gt_scores = aligned_mask_scores(
        roi, features, gt_boxes, gt_labels, annotations, resized_shape, original_shape, thresholds,
    )
    paired = {key: dict(zip(annotated.tolist(), scores)) for key, scores in predicted_scores.items()}
    return [
        {
            "annotation_id": annotation["id"], "area": annotation["area"],
            "rpn_box_iou": float(rpn_iou[:, index].max(initial=0)),
            "roi_box_iou": float(roi_iou[:, index].max(initial=0)),
            "predicted_mask_iou": paired["0.5"][index][0] if index in paired["0.5"] else None,
            "gt_box_mask_iou": gt_scores["0.5"][index][0],
            "mask_thresholds": {
                key: {"predicted_box": paired[key].get(index), "gt_box": values[index]}
                for key, values in gt_scores.items()
            },
        }
        for index, annotation in enumerate(annotations)
    ]


def size_groups(rows):
    return {"all": rows, "small": [row for row in rows if row["area"] < 1024],
            "under_64": [row for row in rows if row["area"] < 64]}


def summarize(rows):
    summary = {}
    for name, group in size_groups(rows).items():
        paired = [row for row in group if row["predicted_mask_iou"] is not None]
        summary[name] = {
            "instances": len(group), "paired_instances": len(paired),
            "rpn_box_coverage50": coverage(group, "rpn_box_iou", 0.5),
            "roi_box_coverage50": coverage(group, "roi_box_iou", 0.5),
            "gt_box_all_mask50": coverage(group, "gt_box_mask_iou", 0.5),
            "gt_box_all_mask75": coverage(group, "gt_box_mask_iou", 0.75),
            "paired": {
                f"{geometry}_{int(100 * threshold)}": coverage(paired, field, threshold)
                for geometry, field in (("predicted_box", "predicted_mask_iou"), ("gt_box", "gt_box_mask_iou"))
                for threshold in (0.5, 0.75)
            },
        }
    return summary


def summarize_thresholds(rows, thresholds):
    groups = size_groups(rows)
    result = {}
    for threshold in thresholds:
        key = str(threshold)
        result[key] = {}
        for name, group in groups.items():
            scores = [row["mask_thresholds"][key] for row in group]
            paired = [item for item in scores if item["predicted_box"] is not None]
            result[key][name] = {
                "paired_predicted_box": summarize_pixels([item["predicted_box"] for item in paired]),
                "paired_gt_box": summarize_pixels([item["gt_box"] for item in paired]),
                "all_gt_box": summarize_pixels([item["gt_box"] for item in scores]),
            }
    return result


def summarize_pixels(scores):
    if not scores:
        return {"instances": 0, "mean_iou": None, "iou50": None, "iou75": None,
                "mean_pixel_precision": None, "mean_pixel_recall": None}
    iou, precision, recall = np.asarray(scores).T
    return {
        "instances": len(scores), "mean_iou": float(iou.mean()),
        "iou50": float((iou >= 0.5).mean()), "iou75": float((iou >= 0.75).mean()),
        "mean_pixel_precision": float(precision.mean()), "mean_pixel_recall": float(recall.mean()),
    }


def coverage(rows, field, threshold):
    return sum(row[field] >= threshold for row in rows) / len(rows) if rows else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "splits", "weights-root", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--folds", nargs="+", type=int, choices=range(4), default=[1, 2])
    parser.add_argument("--images-per-tree", type=int, choices=range(1, 51), default=12, metavar="1–50")
    parser.add_argument("--mask-thresholds", nargs="+", type=float, default=[0.5],
                        help="Umbrales de binarización; siempre se incluye 0,50 como referencia")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("Activa una GPU para usar --device cuda")
    if len(set(args.folds)) != len(args.folds):
        parser.error("Cada árbol debe seleccionarse una sola vez")
    if any(not 0 < threshold < 1 for threshold in args.mask_thresholds):
        parser.error("Cada umbral de máscara debe estar entre 0 y 1, sin incluirlos")
    thresholds = sorted({0.5, *args.mask_thresholds})
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Elige una carpeta vacía para el diagnóstico")
    evaluator = load_official_evaluator()
    gt = evaluator.load_gt(args.data / "annotations.json")
    report = {"scope": "full_image", "pairing_iou": 0.5, "mask_threshold": 0.5,
              "mask_thresholds": thresholds, "per_mask_score_order": ["iou", "pixel_precision", "pixel_recall"],
              "paired_class": "predicted_box_label", "unmatched_gt_class": "best_foreground",
              "device": args.device, "torch_version": str(torch.__version__), "trees": {}}
    args.output.mkdir(parents=True, exist_ok=True)
    for fold in args.folds:
        train_ids, val_ids, info, checksum = load_split(args.data, args.splits, fold)
        run = args.weights_root / f"fold_{fold}" / "completo"
        check_checkpoint(run, fold=fold, train_ids=train_ids, val_ids=val_ids,
                         annotations_hash=checksum, mixed=False, epochs=5)
        weights = run / "detector.pth"
        detector = load_detector(weights, args.device)
        sample = np.linspace(0, len(val_ids) - 1, min(args.images_per_tree, len(val_ids)), dtype=int)
        ids = [val_ids[index] for index in sample]
        rows = []
        species = info["val_species"]
        for count, image_id in enumerate(ids, start=1):
            image = gt.imgs[image_id]
            annotations = [item for item in gt.imgToAnns[image_id] if not item["iscrowd"]]
            tensor = image_to_tensor(args.data / "images" / image["file_name"]).to(args.device)
            diagnosed = diagnose_image(detector, tensor, annotations, thresholds)
            rows.extend(dict(item, image_id=image_id) for item in diagnosed)
            if count % 4 == 0 or count == len(ids):
                print(f"{species} {count}/{len(ids)}", flush=True)
        report["trees"][species] = {
            "fold": fold, "image_ids": ids, "annotations_sha256": checksum,
            "checkpoint_sha256": sha256(weights), "summary": summarize(rows),
            "by_mask_threshold": summarize_thresholds(rows, thresholds),
        }
        write_json(args.output / f"instancias_{species}.json", rows)
        write_json(args.output / "diagnostico_cajas_gt.json", report)
        del detector
    print(args.output / "diagnostico_cajas_gt.json", flush=True)


if __name__ == "__main__":
    main()
