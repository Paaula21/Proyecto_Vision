import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from analysis.evaluate_detector import load_official_evaluator
from analysis.validacion_profesor import check_checkpoint, score_agnostic
from main import coco_rle


class ProfessorValidationTests(unittest.TestCase):
    def test_checkpoint_must_exclude_the_reserved_photos(self):
        config = {
            "fold": 0, "annotations_sha256": "same-hash",
            "epochs": 1, "min_size": 960, "small_anchors": True,
            "learning_rate": 0.001, "seed": 42, "batch_size": 1,
            "iscrowd_training": "included_as_positive", "train_ids": [1], "val_ids": [2],
        }
        options = {
            "fold": 0, "train_ids": [1], "val_ids": [2],
            "annotations_hash": "same-hash", "mixed": False, "epochs": 1,
        }
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            sidecar = run / "config.json"
            sidecar.write_text(json.dumps(config))
            (run / "training_history.json").write_text(json.dumps({"epochs": [{"epoch": 1}]}))
            self.assertEqual(check_checkpoint(run, **options), config)
            sidecar.write_text(json.dumps(config | {"train_ids": [1, 2], "val_ids": []}))
            with self.assertRaisesRegex(ValueError, "imágenes evaluadas"):
                check_checkpoint(run, **options)

    def test_agnostic_small_ap_uses_masks_even_if_species_is_wrong(self):
        evaluator = load_official_evaluator()
        gt = evaluator.COCO()
        segment = coco_rle(np.ones((8, 8), dtype=np.uint8))
        gt.dataset = {
            "images": [{"id": 1, "width": 8, "height": 8}],
            "categories": [{"id": 1, "name": "orange"}, {"id": 2, "name": "apple"}],
            "annotations": [{
                "id": 1, "image_id": 1, "category_id": 2, "segmentation": segment,
                "bbox": [0, 0, 8, 8], "area": 64, "iscrowd": 0,
            }],
        }
        gt.createIndex()
        prediction = {"image_id": 1, "category_id": 1, "score": 0.9, "segmentation": segment}
        result = score_agnostic(evaluator, gt, [prediction], [1])
        self.assertAlmostEqual(result["AP_agnostic"], 1)
        self.assertAlmostEqual(result["AP_small_agnostic"], 1)
        self.assertIsNone(result["AP_large_agnostic"])
