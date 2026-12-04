import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image
import torch

from analysis.comparar_fusion import summarize
from main import coco_rle, fuse_image_regions, iter_image_regions
from src.inference_recortes import fuse_by_area


def prediction(y, x, height, width, score, label=1):
    mask = np.zeros((128, 128), dtype=np.uint8)
    mask[y:y + height, x:x + width] = 1
    return {"image_id": 1, "category_id": label, "score": score, "segmentation": coco_rle(mask)}


class FusionTests(unittest.TestCase):
    def test_only_small_full_candidates_change_and_existing_filters_still_apply(self):
        big = prediction(0, 0, 48, 48, 0.9)
        covered = prediction(2, 2, 4, 4, 0.95)
        rescued = prediction(60, 60, 4, 4, 0.8)
        duplicate = prediction(60, 60, 4, 4, 0.7, label=2)
        tile = prediction(90, 90, 4, 4, 0.65)
        empty = prediction(80, 80, 0, 0, 0.98)

        self.assertEqual(fuse_by_area([big, rescued, empty], [covered, duplicate, tile]), [big, duplicate, tile])
        self.assertEqual(
            fuse_by_area([big, rescued, empty], [covered, duplicate, tile], keep_small_full=True),
            [big, rescued, tile],
        )

    def test_both_fusions_share_five_passes_and_use_the_same_tile_area_cut(self):
        class Detector:
            def __init__(self):
                self.calls = []
                self.transform = SimpleNamespace(min_size=(960,))

            def __call__(self, images):
                self.calls.append(self.transform.min_size)
                height, width = images[0].shape[-2:]
                masks = torch.ones((1, 1, height, width))
                if self.transform.min_size == (960,):
                    masks.zero_()
                    masks[0, 0, 60:64, 60:64] = 1
                return [{
                    "masks": masks, "scores": torch.tensor([0.75]), "labels": torch.tensor([1]),
                }]

        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            (data / "images").mkdir()
            Image.new("RGB", (128, 128)).save(data / "images/photo.png")
            (data / "images.json").write_text(json.dumps({"images": [
                {"id": 1, "file_name": "photo.png", "width": 128, "height": 128},
            ]}))
            model = Detector()
            [(full, tiled)] = list(iter_image_regions(data, model, image_ids=[1], tiling="legacy"))
        self.assertEqual(model.calls, [(960,), (800,), (800,), (800,), (800,)])
        self.assertEqual(tiled, [])
        self.assertEqual(fuse_image_regions(full, tiled, "legacy"), [])
        self.assertEqual(fuse_image_regions(full, tiled, "preserve-small"), full)

    def test_selection_checks_all_three_decision_rules(self):
        def make_folds(deltas, small_delta):
            return {
                str(i): {
                    "peak_cuda_allocated_bytes": None,
                    "peak_cuda_reserved_bytes": None,
                    "variants": {
                        mode: {
                            "metrics": {"AP_agnostic": ap, "AP_small_agnostic": small, "AP75_agnostic": 0.2},
                            "seconds_per_image": 1.0,
                        }
                        for mode, ap, small in (
                            ("legacy", 0.2, 0.1), ("preserve-small", 0.2 + delta, 0.1 + small_delta),
                        )
                    },
                }
                for i, delta in enumerate(deltas)
            }

        cases = [
            ([0.004] * 3 + [0.0], 0.01, "preserve-small"),
            ([0.002] * 4, 0.01, "legacy"),
            ([0.01] * 4, 0.0, "legacy"),
            ([0.04, 0.04, -0.01, -0.01], 0.01, "legacy"),
        ]
        for deltas, small_delta, expected in cases:
            with self.subTest(deltas=deltas, small_delta=small_delta):
                self.assertEqual(summarize(make_folds(deltas, small_delta))["selected_tiling"], expected)
