"""Compara la inferencia de imagen completa con recortes usando pesos ya entrenados."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
import sys

import numpy as np
from pycocotools import mask as mask_utils

from evaluate import evaluate, format_metrics, load_gt, validate


def validation_sample(gt, images_per_species):
    by_species = defaultdict(list)
    for image_id in sorted(gt.imgs):
        annotations = [item for item in gt.imgToAnns[image_id] if not item["iscrowd"]]
        if annotations:
            species = annotations[0]["category_id"]
            by_species[species].append((median(item["area"] for item in annotations), image_id))

    image_ids = []
    for images in by_species.values():
        ranked = sorted(images)
        count = min(images_per_species, len(ranked))
        for index in range(count):
            position = (2 * index + 1) * len(ranked) // (2 * count)
            image_ids.append(ranked[position][1])
    return sorted(image_ids)


def tile_windows(width, height):
    tile_width = min(width, round(width * 0.55))
    tile_height = min(height, round(height * 544 / 960))
    for y in (0, height - tile_height):
        for x in (0, width - tile_width):
            yield x, y, x + tile_width, y + tile_height


def encode_tile(local_mask, x, y, width, height):
    columns, rows = np.nonzero(local_mask.T)
    if not rows.size:
        return None

    pixels = (columns + x) * height + rows + y
    gaps = np.flatnonzero(np.diff(pixels) > 1)
    starts = np.r_[pixels[0], pixels[gaps + 1]]
    ends = np.r_[pixels[gaps], pixels[-1]]
    counts = np.empty(2 * len(starts) + 1, dtype=np.int64)
    counts[0] = starts[0]
    counts[1::2] = ends - starts + 1
    counts[2:-1:2] = starts[1:] - ends[:-1] - 1
    counts[-1] = width * height - ends[-1] - 1
    encoded = mask_utils.frPyObjects(
        [{"size": [height, width], "counts": counts.tolist()}], height, width
    )[0]
    encoded["counts"] = encoded["counts"].decode("ascii")
    return encoded


def suppress_duplicates(predictions, threshold=0.55, limit=300):
    ranked = sorted(predictions, key=lambda prediction: -prediction["score"])
    if not ranked:
        return []
    segments = [item["segmentation"] for item in ranked]
    overlaps = mask_utils.iou(segments, segments, [0] * len(segments))
    suppressed = np.zeros(len(ranked), dtype=bool)
    kept = []
    for index, item in enumerate(ranked):
        if not suppressed[index]:
            kept.append(item)
            if len(kept) == limit:
                break
            suppressed[index + 1:] |= overlaps[index, index + 1:] > threshold
    return kept


def fuse_by_area(full_predictions, tiled_predictions, area_cutoff=2048):
    large = [item for item in full_predictions if mask_utils.area(item["segmentation"]) >= area_cutoff]
    if large and tiled_predictions:
        # COCO uses intersection / detection area for crowd masks.
        overlaps = mask_utils.iou(
            [item["segmentation"] for item in tiled_predictions],
            [item["segmentation"] for item in large],
            [1] * len(large),
        )
        tiled_predictions = [
            item for item, row in zip(tiled_predictions, overlaps) if row.max() < 0.75
        ]
    return suppress_duplicates(large + tiled_predictions)


def score_variant(gt, image_ids, name, predictions):
    predictions, warnings = validate(predictions, gt)
    for warning in warnings:
        print(f"Aviso: {warning}")
    results = evaluate(gt, predictions, image_ids)
    print(f"\n{name}\n{format_metrics(results)}", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True, help="Carpeta extraída con main.py")
    parser.add_argument("--data", type=Path, required=True, help="Carpeta train del dataset")
    parser.add_argument("--run", type=Path, required=True, help="Carpeta con detector.pth y predicciones.json")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--images-per-species", type=int, default=6)
    args = parser.parse_args()
    if args.images_per_species < 1:
        parser.error("--images-per-species debe ser positivo")
    for path in (args.project / "main.py", args.run / "detector.pth", args.run / "predicciones.json"):
        if not path.is_file():
            parser.error(f"Falta {path}")

    sys.path.insert(0, str(args.project))
    from main import image_to_tensor, load_detector
    import torch

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("Selecciona GPU en Colab o usa --device cpu")

    gt = load_gt(args.data / "annotations.json")
    image_ids = validation_sample(gt, args.images_per_species)
    selected = set(image_ids)
    baseline = defaultdict(list)
    for prediction in json.loads((args.run / "predicciones.json").read_text(encoding="utf-8")):
        if prediction["image_id"] in selected:
            baseline[prediction["image_id"]].append(prediction)

    full_predictions = [item for group in baseline.values() for item in group]
    baseline_results = score_variant(gt, image_ids, "Imagen completa", full_predictions)
    deduplicated_results = score_variant(
        gt,
        image_ids,
        "Imagen completa con supresión de duplicados",
        [item for group in baseline.values() for item in suppress_duplicates(group)],
    )
    detector = load_detector(args.run / "detector.pth", args.device)
    # Conserva la escala de inferencia usada en el piloto con recortes.
    detector.transform.min_size = (800,)
    fused = []
    with torch.inference_mode():
        for index, image_id in enumerate(image_ids, 1):
            image = image_to_tensor(args.data / "images" / gt.imgs[image_id]["file_name"])
            height, width = image.shape[-2:]
            tiled = []
            for x, y, right, bottom in tile_windows(width, height):
                crop = image[:, y:bottom, x:right].to(args.device)
                prediction = detector([crop])[0]
                masks = prediction["masks"][:, 0].cpu()
                labels = prediction["labels"].tolist()
                scores = prediction["scores"].tolist()
                for probabilities, label, score in zip(masks, labels, scores):
                    local_mask = probabilities.ge(0.5).numpy()
                    if np.count_nonzero(local_mask) >= 2048:
                        continue
                    encoded = encode_tile(local_mask, x, y, width, height)
                    if encoded is not None:
                        tiled.append(dict(image_id=image_id, category_id=label, score=score, segmentation=encoded))

            fused.extend(fuse_by_area(baseline[image_id], tiled))
            print(f"Recortes procesados en {index}/{len(image_ids)} imágenes", flush=True)

    tiled_results = score_variant(gt, image_ids, "Recortes y fusión por tamaño", fused)
    output = args.run / "metricas_recortes.json"
    output.write_text(
        json.dumps(
            {
                "image_ids": image_ids,
                "imagen_completa": baseline_results,
                "imagen_completa_sin_duplicados": deduplicated_results,
                "recortes": tiled_results,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    print(f"Comparación guardada en {output}")


if __name__ == "__main__":
    main()
