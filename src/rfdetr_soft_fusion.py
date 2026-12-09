"""Mask fusion that retains competing candidates with moderate overlap."""

import numpy as np
from pycocotools import mask as mask_utils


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
