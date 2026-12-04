"""Punto de entrada del detector de frutas."""

import argparse
import contextlib
import json
from functools import partial
from pathlib import Path

import numpy as np
from PIL import Image


EXPECTED_CATEGORIES = {
    "0": "background",
    "1": "orange",
    "2": "apple",
    "3": "pear",
    "4": "lemon",
}
DEFAULT_WEIGHTS = Path(__file__).resolve().parent / "weights" / "detector.pth"


def postprocess_on_cpu(postprocess, results, image_sizes, original_image_sizes):
    """Amplía las máscaras en CPU para limitar el uso de memoria CUDA."""
    cpu_results = [
        {name: tensor.cpu() for name, tensor in detections.items()}
        for detections in results
    ]
    return postprocess(cpu_results, image_sizes, original_image_sizes)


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

    model_kwargs = {}
    for key in ("min_size", "small_anchors"):
        if key in configuration:
            model_kwargs[key] = configuration[key]
    model = create_model(pretrained=False, **model_kwargs)
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    if checkpoint.get("config") != configuration:
        raise ValueError("configuración del checkpoint incompatible con config.json")
    model.load_state_dict(checkpoint["model_state_dict"])
    if device == "cuda":
        model.transform.postprocess = partial(postprocess_on_cpu, model.transform.postprocess)
    return model.to(device).eval()


def image_to_tensor(image_path):
    """Convierte una imagen RGB en el tensor que espera Mask R-CNN."""
    import torch

    with Image.open(image_path) as image:
        pixels = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    return torch.from_numpy(pixels).permute(2, 0, 1).float().div(255.0)


def coco_rle(mask):
    """Codifica una máscara booleana en el RLE comprimido de COCO.

    Usa pycocotools, el mismo formato que espera el evaluador oficial
    (``mask_utils.encode`` con ``.decode('ascii')``).
    """
    from pycocotools import mask as mask_utils

    mask = np.asarray(mask, dtype=np.uint8)
    encoded = mask_utils.encode(np.asfortranarray(mask))
    return {"size": list(mask.shape), "counts": encoded["counts"].decode("ascii")}


def write_predictions(input_dir, output_path, detector, device="cpu"):
    """Ejecuta el detector para todas las imágenes del contrato oficial."""
    images = json.loads((input_dir / "images.json").read_text(encoding="utf-8"))["images"]
    try:
        import torch
        context = torch.no_grad()
    except ModuleNotFoundError:
        context = contextlib.nullcontext()

    predictions = []
    with context:
        for image in images:
            image_tensor = image_to_tensor(input_dir / "images" / image["file_name"]).to(device)
            outputs = detector([image_tensor])[0]
            masks = outputs["masks"].detach().cpu().numpy()[:, 0] >= 0.5
            labels = outputs["labels"].detach().cpu().numpy()
            scores = outputs["scores"].detach().cpu().numpy()
            image_predictions = []
            for mask, label, score in zip(masks, labels, scores):
                category_id = int(label)
                if category_id not in (1, 2, 3, 4):
                    raise ValueError(f"category_id inválido para una detección: {category_id}")
                score = float(score)
                if not 0.0 <= score <= 1.0:
                    raise ValueError(f"score inválido para una detección: {score}")
                expected_shape = (int(image["height"]), int(image["width"]))
                if tuple(mask.shape) != expected_shape:
                    raise ValueError(
                        f"segmentation size inválido: {tuple(mask.shape)} != {expected_shape}"
                    )
                image_predictions.append({
                    "image_id": image["id"],
                    "category_id": category_id,
                    "score": score,
                    "segmentation": coco_rle(mask),
                })
            image_predictions.sort(key=lambda prediction: -prediction["score"])
            predictions.extend(image_predictions[:300])
    output_path.write_text(json.dumps(predictions), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="task", required=True)

    detect = subcommands.add_parser("detect", help="Genera predicciones de segmentación")
    detect.add_argument("--input", type=Path, required=True)
    detect.add_argument("--output", type=Path, required=True)
    detect.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    detect.add_argument("--device", choices=["cpu", "cuda"], default="cpu")

    args = parser.parse_args(argv)
    if args.task == "detect":
        if args.device == "cuda":
            import torch

            if not torch.cuda.is_available():
                parser.error("Se solicitó CUDA, pero no hay una GPU CUDA disponible")
        write_predictions(args.input, args.output, load_detector(args.weights, args.device), args.device)


if __name__ == "__main__":
    main()
