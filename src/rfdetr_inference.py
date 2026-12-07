"""Inferencia autónoma RF-DETR con las vistas y scores de la receta del piloto."""

import contextlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils
import torch

from src.inference_recortes import encode_tile, suppress_duplicates, tile_windows


def features(predictions):
    segments = [item['segmentation'] for item in predictions]
    if not segments:
        return np.empty((0, 6))
    scores = np.array([item['score'] for item in predictions])
    areas = np.concatenate([mask_utils.area(segments[i:i+255]) for i in range(0, len(segments), 255)]).astype(float)
    widths, heights = np.maximum(1, mask_utils.toBbox(segments)[:, 2:]).T
    log_area = np.log1p(areas)
    return np.column_stack((scores, scores**2, log_area, areas / (widths * heights),
                            np.abs(np.log(widths / heights)), scores * log_area))


def rerank(predictions, calibrator):
    design = (features(predictions) - calibrator['center']) / calibrator['scale']
    quality = np.clip(calibrator['intercept'] + design @ calibrator['coefficients'], 0, 1)
    weight = calibrator['quality_weight']
    return [dict(row, score=float((1-weight)*row['score'] + weight*value))
            for row, value in zip(predictions, quality)]


def convert_detections(detections, image_id, window, width, height):
    if detections.mask is None:
        if len(detections):
            raise ValueError('El modelo devolvió cajas sin máscaras')
        return []
    left, top, right, bottom = window
    result = []
    for pixels, label, score in zip(detections.mask, detections.class_id, detections.confidence):
        if int(label) not in range(4):
            continue
        pixels = np.asarray(pixels, dtype=bool)
        if pixels.shape != (bottom-top, right-left):
            raise ValueError('Dimensiones de máscara incompatibles con la vista')
        if not pixels.any():
            continue
        if window == (0, 0, width, height):
            encoded = mask_utils.encode(np.asfortranarray(pixels, dtype=np.uint8))
            segment = {'size': encoded['size'], 'counts': encoded['counts'].decode('ascii')}
        else:
            segment = encode_tile(pixels, left, top, width, height)
        result.append({'image_id': image_id, 'category_id': int(label)+1,
                       'score': float(score), 'segmentation': segment})
    return result


def load_model(checkpoint, resolution, device):
    from rfdetr import RFDETR
    return RFDETR.from_checkpoint(str(checkpoint), resolution=resolution, device=device)


@torch.inference_mode()
def predict(model, data, output, device, *, image_ids=None, calibrator=None):
    data, output = Path(data), Path(output)
    images = json.loads((data / 'images.json').read_text())['images']
    if image_ids is not None:
        by_id = {row['id']: row for row in images}
        images = [by_id[i] for i in image_ids]
    result = []
    started = perf_counter()
    for index, image in enumerate(images, 1):
        width, height = image['width'], image['height']
        candidates = []
        with Image.open(data / 'images' / image['file_name']) as opened:
            source = opened.convert('RGB')
            for window in [(0, 0, width, height), *dict.fromkeys(tile_windows(width, height))]:
                context = torch.autocast('cuda', dtype=torch.float16) if device == 'cuda' else contextlib.nullcontext()
                with context:
                    detections = model.predict(source.crop(window), threshold=0.01,
                                               include_source_image=False, antialias=True)
                candidates.extend(convert_detections(detections, image['id'], window, width, height))
                del detections
        selected = suppress_duplicates(candidates, limit=300)
        result.extend(rerank(selected, calibrator) if calibrator is not None else selected)
        if index == 1 or index % 10 == 0 or index == len(images):
            elapsed = perf_counter()-started
            print(f'Inferencia {index}/{len(images)} · {elapsed/60:.1f} min · '
                  f'faltan ~{elapsed/index*(len(images)-index)/60:.1f} min', flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix+'.tmp')
    temporary.write_text(json.dumps(result, allow_nan=False))
    temporary.replace(output)
    return result
