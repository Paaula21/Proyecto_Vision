"""COCO training crops from the approved mixed RF-DETR run."""

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils

from src.rfdetr_inference import grid_windows


def add_training_crops(data, directory, dataset, *, first_image_id=None):
    """Añade un recorte por foto después de separar los árboles."""
    originals = list(dataset["images"])
    by_image = {}
    for annotation in dataset["annotations"]:
        by_image.setdefault(annotation["image_id"], []).append(annotation)
    next_annotation_id = max((a["id"] for a in dataset["annotations"]), default=0) + 1
    next_image_id = first_image_id or max(image["id"] for image in originals) + 1
    for index, image in enumerate(originals):
        window = list(grid_windows(image["width"], image["height"]))[index % 9]
        left, top, right, bottom = window
        crop_id = next_image_id + index
        name = f"mixed_crop_{crop_id}.png"
        with Image.open(data / "images" / image["file_name"]) as opened:
            opened.convert("RGB").crop(window).save(directory / name)
        dataset["images"].append({"id": crop_id, "file_name": name,
                                  "width": right-left, "height": bottom-top})
        for annotation in by_image.get(image["id"], []):
            pixels = mask_utils.decode(annotation["segmentation"])[top:bottom, left:right]
            if not pixels.any():
                continue
            encoded = mask_utils.encode(np.asfortranarray(pixels, dtype=np.uint8))
            segment = {"size": encoded["size"], "counts": encoded["counts"].decode("ascii")}
            area = int(mask_utils.area(encoded))
            dataset["annotations"].append({**annotation, "id": next_annotation_id,
                "image_id": crop_id, "segmentation": segment,
                "bbox": mask_utils.toBbox(encoded).tolist(), "area": area,
                "iscrowd": int(bool(annotation["iscrowd"]) or area < 20)})
            next_annotation_id += 1
