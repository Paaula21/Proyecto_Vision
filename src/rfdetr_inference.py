"""Inferencia autónoma RF-DETR con las vistas y scores de la receta del piloto."""

import contextlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils
import torch

from src.inference_recortes import encode_tile, suppress_border_fragments, suppress_duplicates, tile_windows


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


def convert_detections(detections, image_id, window, width, height, *, with_provenance=False):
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
        item = {'image_id': image_id, 'category_id': int(label)+1,
                'score': float(score), 'segmentation': segment}
        if with_provenance:
            item['touches_internal_border'] = bool(
                (left > 0 and pixels[:, 0].any()) or
                (right < width and pixels[:, -1].any()) or
                (top > 0 and pixels[0, :].any()) or
                (bottom < height and pixels[-1, :].any()))
            item['view'] = list(window)
        result.append(item)
    return result


def load_model(checkpoint, resolution, device):
    from rfdetr import RFDETR
    return RFDETR.from_checkpoint(str(checkpoint), resolution=resolution, device=device)



def uses_grid(views):
    if views == 'full_plus_four_tiles':
        return False
    if views == 'full_plus_nine_tiles':
        return True
    raise ValueError(f'Receta de vistas desconocida: {views!r}')


def grid_windows(width, height):
    """Nine crops covering 40% of each dimension with overlap in both axes."""
    tile_width = max(1, round(width * 0.4))
    tile_height = max(1, round(height * 0.4))
    for y in (0, (height - tile_height) // 2, height - tile_height):
        for x in (0, (width - tile_width) // 2, width - tile_width):
            yield x, y, x + tile_width, y + tile_height


@torch.inference_mode()
def predict(model, data, output, device, *, image_ids=None, calibrator=None, grid=False,
            candidates_output=None, border_weight=1.0, soft_fusion=False, consensus=False):
    if soft_fusion:
        from src.rfdetr_soft_fusion import suppress_soft_fragments

    data, output = Path(data), Path(output)
    images = json.loads((data / 'images.json').read_text())['images']
    if image_ids is not None:
        by_id = {row['id']: row for row in images}
        images = [by_id[i] for i in image_ids]
    result = []
    captured = []
    started = perf_counter()
    for index, image in enumerate(images, 1):
        width, height = image['width'], image['height']
        candidates = []
        with Image.open(data / 'images' / image['file_name']) as opened:
            source = opened.convert('RGB')
            crop_windows = grid_windows if grid else tile_windows
            for window in dict.fromkeys([(0, 0, width, height), *crop_windows(width, height)]):
                context = torch.autocast('cuda', dtype=torch.float16) if device == 'cuda' else contextlib.nullcontext()
                with context:
                    detections = model.predict(source.crop(window), threshold=0.01,
                                               include_source_image=False, antialias=True)
                with_provenance = candidates_output is not None or border_weight != 1.0 or soft_fusion
                converted = convert_detections(detections, image['id'], window, width, height,
                                               with_provenance=with_provenance)
                if candidates_output is not None:
                    captured.extend(converted)
                candidates.extend(converted)
                del detections
        if soft_fusion:
            selected = suppress_soft_fragments(candidates, border_weight=border_weight, consensus=consensus)
        elif border_weight == 1.0:
            clean = [{key: value for key, value in item.items()
                      if key not in ('touches_internal_border', 'view')} for item in candidates]
            selected = suppress_duplicates(clean, limit=300)
        else:
            selected = suppress_border_fragments(candidates, border_weight=border_weight, limit=300)
        result.extend(rerank(selected, calibrator) if calibrator is not None else selected)
        if index == 1 or index % 10 == 0 or index == len(images):
            elapsed = perf_counter()-started
            print(f'Inferencia {index}/{len(images)} · {elapsed/60:.1f} min · '
                  f'faltan ~{elapsed/index*(len(images)-index)/60:.1f} min', flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix+'.tmp')
    temporary.write_text(json.dumps(result, allow_nan=False))
    temporary.replace(output)
    if candidates_output is not None:
        candidate_path = Path(candidates_output)
        candidate_path.parent.mkdir(parents=True, exist_ok=True)
        candidate_temp = candidate_path.with_suffix(candidate_path.suffix + '.tmp')
        candidate_temp.write_text(json.dumps(captured, allow_nan=False))
        candidate_temp.replace(candidate_path)
    return result
