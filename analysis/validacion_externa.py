"""Prepara fotos externas, importa máscaras COCO y compara dos checkpoints."""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import time
from zipfile import ZipFile

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils

from analysis.evaluate_detector import classify_errors, load_official_evaluator, sha256
from main import EXPECTED_CATEGORIES, coco_rle, load_detector, write_predictions


SIZE = (1280, 960)
CATEGORIES = [
    {"id": int(category_id), "name": name}
    for category_id, name in EXPECTED_CATEGORIES.items()
    if category_id != "0"
]
MANIFEST_FIELDS = (
    "image_id", "file_name", "source", "sha256", "pilot",
    "tree_id", "session_id", "independent", "reviewed",
)


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prepare(archive, output):
    with ZipFile(archive) as source:
        photos = sorted(name for name in source.namelist() if name.lower().endswith(".png"))
        if not photos or len(photos) != len(set(photos)):
            raise ValueError("El ZIP debe contener fotos PNG con rutas únicas")
        output.mkdir(parents=True)
        images_dir = output / "images"
        images_dir.mkdir()
        images, rows = [], []
        pilot_species = set()
        with ZipFile(output / "piloto.zip", "w") as pilot_zip:
            for image_id, original in enumerate(photos, 1):
                file_name = f"img_{image_id:06d}.png"
                raw = source.read(original)
                with Image.open(io.BytesIO(raw)) as photo:
                    if photo.width * SIZE[1] != photo.height * SIZE[0]:
                        raise ValueError(f"Relación de aspecto distinta de 4:3: {original}")
                    photo.convert("RGB").resize(SIZE, Image.Resampling.LANCZOS).save(images_dir / file_name)
                species_hint = PurePosixPath(original).stem.rsplit("_", 1)[0].casefold()
                is_pilot = species_hint not in pilot_species
                if is_pilot:
                    pilot_species.add(species_hint)
                    pilot_zip.write(images_dir / file_name, arcname=file_name)
                images.append({
                    "id": image_id, "file_name": file_name, "width": SIZE[0], "height": SIZE[1],
                })
                rows.append({
                    "image_id": image_id, "file_name": file_name, "source": original,
                    "sha256": hashlib.sha256(raw).hexdigest(), "pilot": int(is_pilot),
                })
        write_json(output / "images.json", {"images": images, "categories": CATEGORIES})
        with (output / "manifest.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=MANIFEST_FIELDS)
            writer.writeheader()
            writer.writerows(rows)


def import_coco(dataset, export, *, pilot):
    metadata = read_json(dataset / "images.json")
    raw = read_json(export)
    by_name = {image["file_name"]: image for image in metadata["images"]}
    mapped_images = {}
    for image in raw["images"]:
        name = PurePosixPath(image["file_name"]).name
        if name not in by_name or (image["width"], image["height"]) != SIZE:
            raise ValueError(f"Foto o dimensiones incompatibles: {name}")
        if image["id"] in mapped_images:
            raise ValueError(f"ID de imagen duplicado en COCO: {image['id']}")
        mapped_images[image["id"]] = by_name[name]
    rows = read_manifest(dataset, metadata)
    expected_ids = {image_id for image_id, row in rows.items() if not pilot or row["pilot"] == "1"}
    imported_ids = [image["id"] for image in mapped_images.values()]
    if not expected_ids or set(imported_ids) != expected_ids or len(imported_ids) != len(expected_ids):
        raise ValueError("La exportación debe contener exactamente las fotos del piloto o del lote completo")
    category_ids = {item["name"]: item["id"] for item in CATEGORIES}
    mapped_categories = {item["id"]: category_ids[item["name"]] for item in raw["categories"]}
    annotations = []
    for annotation in raw["annotations"]:
        segmentation = annotation["segmentation"]
        if isinstance(segmentation, list):
            segmentation = mask_utils.merge(mask_utils.frPyObjects(segmentation, SIZE[1], SIZE[0]))
        elif isinstance(segmentation["counts"], list):
            segmentation = mask_utils.frPyObjects(segmentation, SIZE[1], SIZE[0])
        if tuple(segmentation["size"]) != SIZE[::-1]:
            raise ValueError(f"Dimensiones de máscara incorrectas: anotación {annotation['id']}")
        mask = mask_utils.decode(segmentation)
        area = int(np.count_nonzero(mask))
        if not area:
            raise ValueError(f"Máscara vacía: anotación {annotation['id']}")
        rle = coco_rle(mask)
        annotations.append({
            "id": len(annotations) + 1,
            "image_id": mapped_images[annotation["image_id"]]["id"],
            "category_id": mapped_categories[annotation["category_id"]],
            "segmentation": rle,
            "bbox": mask_utils.toBbox(rle).tolist(),
            "area": area,
            "iscrowd": int(area < 20),
        })
    if {a["category_id"] for a in annotations if not a["iscrowd"]} != set(category_ids.values()):
        raise ValueError("La exportación debe contener fruta evaluable de las cuatro especies")
    return {
        "images": sorted(mapped_images.values(), key=lambda image: image["id"]),
        "categories": CATEGORIES,
        "annotations": annotations,
    }


def read_manifest(dataset, metadata):
    with (dataset / "manifest.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_id = {int(row["image_id"]): row for row in rows}
    pairs = {(image["id"], image["file_name"]) for image in metadata["images"]}
    if len(by_id) != len(rows) or pairs != {(i, row["file_name"]) for i, row in by_id.items()}:
        raise ValueError("El manifiesto no coincide con images.json")
    return by_id


def compare(dataset, weights, output, *, device, pilot, compare_union):
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("Selecciona una GPU en Colab o usa --device cpu")
    metadata = read_json(dataset / "images.json")
    rows = read_manifest(dataset, metadata)
    annotation_path = dataset / ("annotations_piloto.json" if pilot else "annotations.json")
    if not annotation_path.is_file():
        raise ValueError(f"Falta {annotation_path}. Importa primero las máscaras revisadas")
    evaluator = load_official_evaluator()
    ground_truth = evaluator.load_gt(annotation_path)
    image_ids = sorted(ground_truth.getImgIds())
    expected_ids = sorted(i for i, row in rows.items() if not pilot or row["pilot"] == "1")
    if not image_ids or image_ids != expected_ids:
        raise ValueError("Los ID de las anotaciones no coinciden con la selección del manifiesto")
    if any(rows[i]["reviewed"] != "1" for i in image_ids):
        raise ValueError("Marca reviewed=1 para cada foto cuyas máscaras hayas revisado")
    groups = {}
    if not pilot:
        for i in image_ids:
            row = rows[i]
            if not row["tree_id"].strip() or row["independent"] != "1":
                raise ValueError("Faltan árboles identificados y confirmados como externos en el manifiesto")
            groups.setdefault(row["tree_id"].strip(), []).append(i)
    for path in weights.values():
        if not path.is_file() or not path.with_name("config.json").is_file():
            raise ValueError(f"Faltan pesos o config.json de {path}")
    if weights["completo"].samefile(weights["mixto"]):
        raise ValueError("La comparación necesita dos checkpoints distintos")
    output.mkdir(parents=True)
    results = {
        "protocol": "pilot" if pilot else "external_trees",
        "image_ids": image_ids,
        "annotations_sha256": sha256(annotation_path),
        "manifest_sha256": sha256(dataset / "manifest.csv"),
        "device": torch.cuda.get_device_name(device) if device == "cuda" else "cpu",
        "torch_version": str(torch.__version__),
        "runs": {},
    }
    for name, path in weights.items():
        started = time.perf_counter()
        detector = load_detector(path, device)
        if device == "cuda":
            torch.cuda.synchronize()
        load_seconds = time.perf_counter() - started
        run = {
            "checkpoint_sha256": sha256(path),
            "config": read_json(path.with_name("config.json")),
            "load_seconds": load_seconds,
            "variants": {},
        }
        for mode in (None, "legacy", "union") if compare_union else (None, "legacy"):
            variant = mode or "full"
            predictions_path = output / f"{name}_{variant}.json"
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            write_predictions(dataset, predictions_path, detector, device, image_ids=image_ids, tiling=mode)
            if device == "cuda":
                torch.cuda.synchronize()
            seconds = time.perf_counter() - started
            peak = torch.cuda.max_memory_reserved() if device == "cuda" else None
            predictions, warnings = evaluator.validate(read_json(predictions_path), ground_truth)
            metrics = evaluator.evaluate(ground_truth, predictions, image_ids)
            run["variants"][variant] = {
                "metrics": json_metrics(metrics),
                "error_diagnostic_top_100": classify_errors(predictions, annotation_path, image_ids),
                "by_tree": {
                    tree: json_metrics(evaluator.evaluate(ground_truth, predictions, ids))
                    for tree, ids in groups.items()
                },
                "warnings": warnings,
                "inference_seconds": seconds,
                "estimated_seconds_200_images": load_seconds + 200 * seconds / len(image_ids),
                "peak_cuda_reserved_bytes": peak,
            }
            print(f"{name} / {variant} | AP {metrics['AP']:.4f} | {seconds:.1f} s", flush=True)
        results["runs"][name] = run
        del detector
        if device == "cuda":
            torch.cuda.empty_cache()
    first, second = (results["runs"][name]["variants"]["legacy"]["metrics"]["AP"] for name in weights)
    results["delta_ap_mixto_minus_completo_legacy"] = second - first
    write_json(output / "comparacion.json", results)


def json_metrics(metrics):
    return {key: value if math.isfinite(value) else None for key, value in metrics.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_args = commands.add_parser("prepare")
    prepare_args.add_argument("--zip", type=Path, required=True)
    prepare_args.add_argument("--output", type=Path, required=True)
    import_args = commands.add_parser("import-coco")
    import_args.add_argument("--dataset", type=Path, required=True)
    import_args.add_argument("--coco", type=Path, required=True)
    import_args.add_argument("--pilot", action="store_true")
    compare_args = commands.add_parser("compare")
    compare_args.add_argument("--dataset", type=Path, required=True)
    compare_args.add_argument("--completo", type=Path, required=True)
    compare_args.add_argument("--mixto", type=Path, required=True)
    compare_args.add_argument("--output", type=Path, required=True)
    compare_args.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    compare_args.add_argument("--pilot", action="store_true")
    compare_args.add_argument("--compare-union", action="store_true")
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            prepare(args.zip, args.output)
        elif args.command == "import-coco":
            annotations = import_coco(args.dataset, args.coco, pilot=args.pilot)
            name = "annotations_piloto.json" if args.pilot else "annotations.json"
            with (args.dataset / name).open("x", encoding="utf-8") as stream:
                json.dump(annotations, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
        else:
            compare(
                args.dataset, {"completo": args.completo, "mixto": args.mixto},
                args.output, device=args.device, pilot=args.pilot, compare_union=args.compare_union,
            )
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
