"""Punto de entrada del detector de frutas."""

import argparse
import contextlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils

from src.inference_recortes import (
    AREA_CUTOFF, encode_tile, fuse_by_area, fuse_preserving_full, tile_windows,
)


EXPECTED_CATEGORIES = {
    "0": "background",
    "1": "orange",
    "2": "apple",
    "3": "pear",
    "4": "lemon",
}
DEFAULT_WEIGHTS = Path(".artifacts/inference/detector.pth")
BUNDLED_WEIGHTS = Path(__file__).resolve().parent / "weights" / "detector.pth"
TILING_MODES = ("legacy", "preserve-small", "union", "large-tiles", "flip-tta")


def load_detector(weights, device):
    """Carga un checkpoint local en la definición compartida del detector."""
    weights = Path(weights)
    if not weights.is_file():
        raise FileNotFoundError(f"No se encuentran los pesos del detector: {weights}")
    configuration_path = weights.with_name("config.json")
    configuration = json.loads(configuration_path.read_text(encoding="utf-8"))
    if configuration.get("categories") != EXPECTED_CATEGORIES:
        raise ValueError("categorías incompatibles con el modelo oficial")

    import torch

    from src.model import create_model

    options = {key: configuration[key] for key in ("min_size", "small_anchors") if key in configuration}
    model = create_model(pretrained=False, **options)
    checkpoint = torch.load(weights, map_location=device)
    if checkpoint.get("config") != configuration:
        raise ValueError("configuración del checkpoint incompatible con config.json")
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval()


def image_to_tensor(image_path):
    """Convierte una imagen RGB en el tensor que espera Mask R-CNN."""
    import torch

    with Image.open(image_path) as image:
        pixels = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    return torch.from_numpy(pixels).permute(2, 0, 1).float().div(255.0)


def coco_rle(mask):
    """Codifica una máscara booleana en el RLE comprimido de COCO."""
    encoded = mask_utils.encode(np.asfortranarray(mask, dtype=np.uint8))
    return {"size": encoded["size"], "counts": encoded["counts"].decode("ascii")}


def predict_region(detector, tensor, image, *, tile=None, tiling=None, horizontal_flip=False):
    if horizontal_flip:
        tensor = tensor.flip((-1,))
    outputs = detector([tensor])[0]
    masks = outputs["masks"].detach().cpu().numpy()[:, 0] >= 0.5
    if horizontal_flip:
        masks = masks[..., ::-1]
    labels = outputs["labels"].detach().cpu().numpy()
    scores = outputs["scores"].detach().cpu().numpy()
    width, height = image["width"], image["height"]
    left, top, right, bottom = tile or (0, 0, width, height)
    expected_shape = (bottom - top, right - left)
    for mask, label, score in zip(masks, labels, scores):
        category_id = int(label)
        if category_id not in (1, 2, 3, 4):
            raise ValueError(f"category_id inválido para una detección: {category_id}")
        score = float(score)
        if not 0.0 <= score <= 1.0:
            raise ValueError(f"score inválido para una detección: {score}")
        if mask.shape != expected_shape:
            raise ValueError(f"segmentation size inválido: {mask.shape} != {expected_shape}")
        if tile is None:
            segmentation = coco_rle(mask)
            touches_border = False
        else:
            area = np.count_nonzero(mask)
            if not area or (tiling == "legacy" and area >= AREA_CUTOFF):
                continue
            segmentation = encode_tile(mask, left, top, width, height)
            touches_border = tiling == "union" and (
                (left > 0 and mask[:, 0].any())
                or (top > 0 and mask[0].any())
                or (right < width and mask[:, -1].any())
                or (bottom < height and mask[-1].any())
            )
        yield {
            "image_id": image["id"],
            "category_id": category_id,
            "score": score,
            "segmentation": segmentation,
        }, touches_border


def predict_tiles(detector, tensor, image, tiling, *, min_size=800, horizontal_flip=False):
    original_size = detector.transform.min_size
    detector.transform.min_size = (min_size,)
    tiled = []
    try:
        for window in dict.fromkeys(tile_windows(image["width"], image["height"])):
            left, top, right, bottom = window
            tiled.extend(predict_region(
                detector, tensor[:, top:bottom, left:right], image, tile=window, tiling=tiling,
                horizontal_flip=horizontal_flip,
            ))
    finally:
        detector.transform.min_size = original_size
    return tiled


def iter_image_regions(input_dir, detector, device="cpu", *, image_ids=None, tiling=None):
    """Genera las detecciones de la foto y de sus recortes una vez por imagen."""
    images = json.loads((input_dir / "images.json").read_text(encoding="utf-8"))["images"]
    if image_ids is not None:
        by_id = {int(image["id"]): image for image in images}
        unknown = sorted(set(image_ids) - by_id.keys())
        if unknown:
            raise ValueError(f"IDs de imágenes fuera de images.json: {unknown}")
        images = [by_id[image_id] for image_id in dict.fromkeys(image_ids)]
    try:
        import torch
        context = torch.no_grad()
    except ModuleNotFoundError:
        context = contextlib.nullcontext()

    with context:
        for image in images:
            image_tensor = image_to_tensor(input_dir / "images" / image["file_name"]).to(device)
            image_predictions = [item for item, _ in predict_region(detector, image_tensor, image)]
            image_predictions.sort(key=lambda prediction: -prediction["score"])
            image_predictions = image_predictions[:300]
            tile_mode = "union" if tiling == "union" else "legacy"
            tile_size = 960 if tiling == "large-tiles" else 800
            tiled = predict_tiles(detector, image_tensor, image, tile_mode, min_size=tile_size) if tiling else []
            if tiling == "flip-tta":
                flipped = [item for item, _ in predict_region(
                    detector, image_tensor, image, horizontal_flip=True,
                )]
                flipped.sort(key=lambda prediction: -prediction["score"])
                image_predictions.extend(flipped[:300])
                tiled.extend(predict_tiles(detector, image_tensor, image, tile_mode, horizontal_flip=True))
            yield image_predictions, tiled


def fuse_image_regions(full, tiled, tiling):
    if tiling == "union":
        return fuse_preserving_full(full, tiled)
    if tiling in ("legacy", "preserve-small", "large-tiles", "flip-tta"):
        return fuse_by_area(full, [item for item, _ in tiled], keep_small_full=tiling == "preserve-small")
    return full


def write_predictions(input_dir, output_path, detector, device="cpu", *, image_ids=None, tiling=None):
    """Ejecuta el detector sobre todas las imágenes o sobre los IDs solicitados."""
    predictions = []
    for full, tiled in iter_image_regions(input_dir, detector, device, image_ids=image_ids, tiling=tiling):
        predictions.extend(fuse_image_regions(full, tiled, tiling))
    output_path.write_text(json.dumps(predictions), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="task", required=True)

    detect = subcommands.add_parser("detect", help="Genera predicciones de segmentación")
    detect.add_argument("--input", type=Path, required=True)
    detect.add_argument("--output", type=Path, required=True)
    detect.add_argument("--weights", type=Path, default=BUNDLED_WEIGHTS if BUNDLED_WEIGHTS.is_file() else DEFAULT_WEIGHTS)
    detect.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    detect.add_argument("--image-ids", type=int, nargs="+", help="IDs de imágenes que se deben inferir")

    detect.add_argument("--tiling", choices=TILING_MODES, help="Selecciona las vistas usadas al predecir")

    args = parser.parse_args(argv)
    if args.task == "detect":
        if args.device == "cuda":
            import torch

            if not torch.cuda.is_available():
                parser.error("Se solicitó CUDA, pero no hay una GPU CUDA disponible")
        tiling = args.tiling
        inference_config = args.weights.with_name("inference.json")
        if tiling is None and inference_config.is_file():
            tiling = json.loads(inference_config.read_text(encoding="utf-8")).get("tiling")
            if tiling is not None and tiling not in TILING_MODES:
                parser.error(f"Valor de tiling inválido en {inference_config}")
        options = {"tiling": tiling} if tiling else {}
        write_predictions(
            args.input,
            args.output,
            load_detector(args.weights, args.device),
            args.device,
            image_ids=args.image_ids,
            **options,
        )


if __name__ == "__main__":
    main()
