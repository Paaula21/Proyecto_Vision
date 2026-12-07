from types import SimpleNamespace

import numpy as np
from pycocotools import mask

from analysis.calibrar_mascaras import features, fit, quality_targets, rerank


def segment(row, column):
    pixels = np.zeros((12, 12), dtype=np.uint8, order="F")
    pixels[row:row + 3, column:column + 3] = 1
    return mask.encode(pixels)


def prediction(segmentation, score):
    return {"image_id": 1, "category_id": 2, "segmentation": segmentation, "score": score}


def test_features_handle_more_than_255_masks_without_changing_predictions():
    rle = segment(1, 1)
    predictions = [prediction(rle, score) for score in np.linspace(0.1, 0.9, 300)]
    matrix = features(predictions)
    assert matrix.shape == (300, 6)
    assert np.allclose(matrix[:, 2], np.log1p(9))
    model = fit(matrix, np.where(matrix[:, 0] > 0.5, 0.85, 0))
    candidate = rerank(predictions, model)
    assert 0 <= candidate[0]["score"] < candidate[-1]["score"] <= 1
    assert predictions[0]["score"] == 0.1
    for before, after in zip(predictions, candidate):
        assert {k: v for k, v in before.items() if k != "score"} == {
            k: v for k, v in after.items() if k != "score"
        }


def test_quality_targets_credit_only_one_duplicate_and_ignore_crowd():
    visible = segment(1, 1)
    crowd = segment(7, 7)
    gt = SimpleNamespace(imgToAnns={1: [
        {"segmentation": visible, "iscrowd": 0},
        {"segmentation": crowd, "iscrowd": 1},
    ]})
    predictions = [prediction(visible, 0.7), prediction(visible, 0.6), prediction(crowd, 0.9)]
    targets = quality_targets(predictions, gt)
    assert sorted(targets[:2]) == [0, 1]
    assert np.isnan(targets[2])

