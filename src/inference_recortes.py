"""Ventanas y fusión de máscaras COCO para la inferencia con recortes."""

import numpy as np
from pycocotools import mask as mask_utils


AREA_CUTOFF = 2048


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
            if limit is not None and len(kept) == limit:
                break
            suppressed[index + 1:] |= overlaps[index, index + 1:] > threshold
    return kept


def suppress_border_fragments(predictions, border_weight=0.8, threshold=0.55, limit=300):
    """Prioriza máscaras completas al elegir entre duplicados y conserva sus scores."""
    if not 0 < border_weight <= 1:
        raise ValueError('border_weight debe estar entre 0 y 1')
    ranked = [dict(item, score=item['score'] *
                   (border_weight if item['touches_internal_border'] else 1.0),
                   original_score=item['score']) for item in predictions]
    selected = suppress_duplicates(ranked, threshold=threshold, limit=limit)
    return [{key: value for key, value in item.items()
             if key not in ('touches_internal_border', 'view', 'original_score')} |
            {'score': item['original_score']} for item in selected]


def area_fusion_candidates(full_predictions, tiled_predictions, area_cutoff=AREA_CUTOFF, *, keep_small_full=False):
    full_with_area = [(item, mask_utils.area(item["segmentation"])) for item in full_predictions]
    large = [item for item, area in full_with_area if area >= area_cutoff]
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
    full_candidates = [item for item, area in full_with_area if area > 0] if keep_small_full else large
    return full_candidates + tiled_predictions


def fuse_by_area(full_predictions, tiled_predictions, area_cutoff=AREA_CUTOFF, *, keep_small_full=False):
    return suppress_duplicates(area_fusion_candidates(
        full_predictions, tiled_predictions, area_cutoff, keep_small_full=keep_small_full,
    ))


def fuse_preserving_full(full_predictions, tiled_predictions, threshold=0.55):
    """Conserva las frutas de cualquier escala y da preferencia a máscaras completas."""
    candidates = [
        (item, False) for item in full_predictions if mask_utils.area(item["segmentation"])
    ] + tiled_predictions
    candidates.sort(key=lambda candidate: (candidate[1], -candidate[0]["score"]))
    kept = []
    by_category = {}
    for item, _touches_border in candidates:
        segment = item["segmentation"]
        peers = by_category.setdefault(item["category_id"], [])
        if peers and np.any(mask_utils.iou([segment], peers, [0] * len(peers)) > threshold):
            continue
        peers.append(segment)
        kept.append(item)
    return sorted(kept, key=lambda item: -item["score"])[:300]
