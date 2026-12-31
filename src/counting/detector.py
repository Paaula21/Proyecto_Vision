import torch
import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils
from contextlib import nullcontext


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

def support_from_other_views(predictions, overlaps, scores):
    """Use the strongest matching mask from another view as confidence evidence."""
    view_ids = {view: i for i, view in enumerate(dict.fromkeys(tuple(p['view']) for p in predictions))}
    views = np.asarray([view_ids[tuple(p['view'])] for p in predictions])
    labels = np.asarray([p['category_id'] for p in predictions])
    interior = np.asarray([not p['touches_internal_border'] for p in predictions])
    agrees = ((overlaps >= 0.70) & (views[:, None] != views[None, :])
              & (labels[:, None] == labels[None, :]) & interior[None, :] & (scores[None, :] >= 0.05))
    corroboration = np.where(agrees, scores[None, :], 0.0).max(axis=1)
    return scores + 0.15 * corroboration * (1.0 - scores)


def suppress_soft_fragments(predictions, *, border_weight=0.8, limit=300, consensus=False):
    """Decay scores for moderate overlap and discard near duplicates."""
    if not predictions:
        return []

    segments = [prediction['segmentation'] for prediction in predictions]
    overlaps = mask_utils.iou(segments, segments, [0] * len(segments))
    scores = np.asarray([prediction['score'] for prediction in predictions], dtype=float)
    if consensus:
        scores = support_from_other_views(predictions, overlaps, scores)
    priority = np.asarray([
        border_weight if prediction['touches_internal_border'] else 1.0
        for prediction in predictions
    ])
    selected = []
    while len(selected) < limit:
        index = int(np.argmax(scores * priority))
        score = scores[index]
        if score < 0.01:
            break
        item = {key: value for key, value in predictions[index].items()
                if key not in ('touches_internal_border', 'view')}
        selected.append(dict(item, score=float(score)))
        row = overlaps[index]
        moderate = (row > 0.55) & (row <= 0.75)
        scores[moderate] *= 1.0 - row[moderate]
        scores[row > 0.75] = 0.0
        scores[index] = 0.0
    return selected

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


def grid_windows(width, height):
    """Nine crops covering 40% of each dimension with overlap in both axes."""
    tile_width = max(1, round(width * 0.4))
    tile_height = max(1, round(height * 0.4))
    for y in (0, (height - tile_height) // 2, height - tile_height):
        for x in (0, (width - tile_width) // 2, width - tile_width):
            yield x, y, x + tile_width, y + tile_height


def build(weights, device, config, calibrator):
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA no disponible")
    if device == "cpu":
        torch.set_num_threads(4)
    torch.manual_seed(42)
    if (config["views"] != "full_plus_nine_tiles" or calibrator["views"] != config["views"]
            or not config["soft_fusion"]):
        raise ValueError("Se necesita la configuración RF-DETR 3x3 de team_g3")
    model = load_model(weights / "detector.pth", config["resolution"], device)

    @torch.inference_mode()
    def predict(path, image_id):
        with Image.open(path) as opened:
            source = opened.convert("RGB")
        width, height = source.size
        candidates = []
        windows = [(0, 0, width, height), *grid_windows(width, height)]
        for window in dict.fromkeys(windows):
            context = torch.autocast("cuda", dtype=torch.float16) if device == "cuda" else nullcontext()
            with context:
                detections = model.predict(source.crop(window), threshold=.01,
                                           include_source_image=False, antialias=True)
            candidates.extend(convert_detections(detections, image_id, window, width, height,
                                                 with_provenance=True))
            del detections
        selected = suppress_soft_fragments(candidates, border_weight=config["border_weight"],
                                           consensus=config["consensus"])
        return rerank(selected, calibrator)

    return predict
