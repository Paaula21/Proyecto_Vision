import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from pycocotools import mask as mask_utils

from analysis.piloto_rfdetr import METRICS, convert_detections, prepare_dataset, resource_gate, summarize
from main import coco_rle


class RFPilotTests(unittest.TestCase):
    def test_disconnected_mask_maps_from_a_tile_without_filling_the_gap(self):
        pixels = np.zeros((1, 6, 8), dtype=bool)
        pixels[0, 1, 1] = pixels[0, 4, 6] = True
        detections = SimpleNamespace(mask=pixels, class_id=np.array([2]), confidence=np.array([0.8]))
        result = convert_detections(detections, 7, (10, 12, 18, 18), 30, 25)
        self.assertEqual(result[0]["category_id"], 3)
        restored = mask_utils.decode(result[0]["segmentation"])
        self.assertEqual(restored.shape, (25, 30))
        self.assertEqual(int(restored.sum()), 2)
        self.assertEqual(int(restored[13, 11]), 1)
        self.assertEqual(int(restored[16, 16]), 1)
        self.assertEqual(int(restored[14, 14]), 0)

    def test_dataset_keeps_rle_instances_and_excludes_validation_from_training(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "data"
            (data / "images").mkdir(parents=True)
            pixels = np.zeros((8, 8), dtype=np.uint8)
            pixels[1, 1] = pixels[6, 6] = 1
            rle = coco_rle(pixels)
            source = {"images": [{"id": i, "file_name": f'{i}.png', "width": 8, "height": 8} for i in (1, 2)],
                      "categories": [{"id": 1, "name": "orange"}],
                      "annotations": [{"id": i, "image_id": i, "category_id": 1,
                                       "segmentation": rle, "area": 2, "iscrowd": 1,
                                       "bbox": [1, 1, 6, 6]} for i in (1, 2)]}
            (data / "annotations.json").write_text(json.dumps(source))
            for i in (1, 2):
                (data / f'images/{i}.png').write_bytes(b'fixture')
            destination = root / "converted"
            with patch("analysis.piloto_rfdetr.load_split", return_value=([1], [2], {"val_species": "orange"}, "hash")):
                metadata = prepare_dataset(data, root, 1, destination)
            train = json.loads((destination / "train/_annotations.coco.json").read_text())
            val = json.loads((destination / "valid/_annotations.coco.json").read_text())
            self.assertEqual([x["id"] for x in train["images"]], [1])
            self.assertEqual([x["id"] for x in val["images"]], [2])
            self.assertEqual(train["annotations"][0]["segmentation"], rle)
            self.assertEqual(train["annotations"][0]["iscrowd"], 1)
            self.assertEqual(metadata["train_ids"], [1])
            self.assertTrue((destination / "train/1.png").is_symlink())

    def test_resource_gate_uses_double_the_estimate_and_rejects_unknown_memory(self):
        profile = {"load_seconds": 10, "seconds_per_image": 2,
                   "peak_cuda_reserved_bytes": 4 * 1024**3}
        self.assertTrue(resource_gate(profile)["resource_gate_passed"])
        self.assertEqual(resource_gate(profile)["estimated_seconds_with_margin"], 820)
        self.assertFalse(resource_gate({**profile, "seconds_per_image": 4})["resource_gate_passed"])
        self.assertFalse(resource_gate({**profile, "peak_cuda_reserved_bytes": None})["resource_gate_passed"])
        self.assertFalse(resource_gate({**profile, "peak_cuda_reserved_bytes": 6 * 1024**3})["resource_gate_passed"])

    def test_pilot_needs_gain_in_both_trees_and_reports_short_training_as_inconclusive(self):
        reference = {"folds": {str(f): {"variants": {"tiles960_calibrado": {
            "metrics": {key: 0.2 for key in METRICS}}}} for f in (1, 2)}}
        results = {str(f): {"status": "evaluated", "raw": {key: 0.22 for key in METRICS},
                           "calibrated": {key: 0.24 for key in METRICS}} for f in (1, 2)}
        self.assertEqual(summarize(results, reference, 20, 20)["status"], "promising_pilot")
        results["1"]["calibrated"] = {key: 0.19 for key in METRICS}
        self.assertEqual(summarize(results, reference, 10, 20)["status"], "inconclusive_training_budget")
        self.assertEqual(summarize(results, reference, 20, 20)["status"], "no_clear_gain")
        results["1"]["status"] = "resource_gate_failed"
        self.assertEqual(summarize(results, reference, 20, 20)["status"], "inconclusive_resources")


if __name__ == "__main__":
    unittest.main()
