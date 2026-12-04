import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils
import torch

from analysis.validacion_externa import CATEGORIES, compare, import_coco, prepare, write_json
from main import coco_rle, predict_tiles
from src.inference_recortes import encode_tile, fuse_by_area, fuse_preserving_full


class TileTests(unittest.TestCase):
    def test_tile_rle_uses_original_coordinates_and_preserves_disconnected_parts(self):
        mask = np.array([[1, 0, 0], [1, 0, 1]], dtype=bool)
        expected = np.zeros((6, 8), dtype=bool)
        expected[3:5, 2:5] = mask
        np.testing.assert_array_equal(mask_utils.decode(encode_tile(mask, 2, 3, 8, 6)), expected)

    def test_union_retains_small_full_mask_and_prefers_unclipped_mask(self):
        mask = np.zeros((12, 12), dtype=np.uint8)
        mask[2:6, 2:6] = 1
        full = {"category_id": 1, "score": 0.6, "segmentation": coco_rle(mask)}
        tile = {**full, "score": 0.9}
        self.assertEqual(fuse_by_area([full], []), [])
        self.assertEqual(fuse_preserving_full([full], []), [full])
        self.assertEqual(fuse_preserving_full([full], [(tile, True)]), [full])

    def test_tile_passes_use_800_and_restore_original_transform_even_on_error(self):
        class Detector:
            def __init__(self):
                self.transform = SimpleNamespace(min_size=(960,))
                self.calls = []

            def __call__(self, images):
                self.calls.append(self.transform.min_size)
                height, width = images[0].shape[-2:]
                return [{
                    "masks": torch.zeros((0, 1, height, width)),
                    "labels": torch.tensor([]),
                    "scores": torch.tensor([]),
                }]

        detector = Detector()
        image = {"id": 12, "width": 16, "height": 12}
        self.assertEqual(predict_tiles(detector, torch.ones((3, 12, 16)), image, "legacy"), [])
        self.assertEqual(detector.calls, [(800,)] * 4)
        self.assertEqual(detector.transform.min_size, (960,))
        with patch.object(Detector, "__call__", side_effect=RuntimeError("test")):
            with self.assertRaises(RuntimeError):
                predict_tiles(detector, torch.ones((3, 12, 16)), image, "legacy")
        self.assertEqual(detector.transform.min_size, (960,))


class ExternalValidationTests(unittest.TestCase):
    def test_import_and_comparison_use_same_reviewed_images_with_official_ap(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            photo = root / "photo.png"
            Image.new("RGB", (16, 12)).save(photo)
            archive = root / "photos.zip"
            with ZipFile(archive, "w") as source:
                for category in CATEGORIES:
                    source.write(photo, arcname=f"{category['name']}_01.png")
            data = root / "validation"
            prepare(archive, data)
            self.assertEqual(len(ZipFile(data / "piloto.zip").namelist()), 4)
            images = json.loads((data / "images.json").read_text())["images"]
            raw_annotations = []
            for image, category in zip(images, CATEGORIES):
                raw_annotations.append({
                    "id": image["id"],
                    "image_id": image["id"],
                    "category_id": category["id"],
                    "segmentation": [[10, 10, 16, 10, 16, 16, 10, 16], [20, 20, 26, 20, 26, 26, 20, 26]],
                })
            raw_annotations.append({
                "id": 5, "image_id": 1, "category_id": 1,
                "segmentation": [[0, 0, 2, 0, 2, 2, 0, 2]],
            })
            export = root / "cvat.json"
            write_json(export, {"images": images, "categories": CATEGORIES, "annotations": raw_annotations})
            annotations = import_coco(data, export, pilot=True)
            self.assertEqual(annotations["annotations"][-1]["iscrowd"], 1)
            write_json(data / "annotations_piloto.json", annotations)
            write_json(data / "annotations.json", annotations)
            weights = {}
            for name in ("completo", "mixto"):
                run = root / name
                run.mkdir()
                weights[name] = run / "detector.pth"
                weights[name].write_text(name, encoding="utf-8")
                write_json(run / "config.json", {})
            report_path = root / "results"
            with self.assertRaisesRegex(ValueError, "reviewed=1"):
                compare(data, weights, report_path, device="cpu", pilot=True, compare_union=False)

            manifest = data / "manifest.csv"
            with manifest.open(newline="") as stream:
                reader = csv.DictReader(stream)
                rows = list(reader)
                fieldnames = reader.fieldnames
            for row in rows:
                row["reviewed"] = "1"
            with manifest.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)

            with self.assertRaisesRegex(ValueError, "árboles identificados"):
                compare(data, weights, report_path, device="cpu", pilot=False, compare_union=False)

            predictions = [
                {key: annotation[key] for key in ("image_id", "category_id", "segmentation")} | {"score": 0.9}
                for annotation in annotations["annotations"] if not annotation["iscrowd"]
            ]

            def predict(_dataset, output, _model, _device, *, image_ids, tiling):
                self.assertEqual(image_ids, [1, 2, 3, 4])
                write_json(output, predictions)

            with (
                patch("analysis.validacion_externa.load_detector"),
                patch("analysis.validacion_externa.write_predictions", side_effect=predict),
            ):
                compare(data, weights, report_path, device="cpu", pilot=True, compare_union=True)

            result = json.loads((report_path / "comparacion.json").read_text())
            self.assertEqual(result["protocol"], "pilot")
            self.assertEqual(result["delta_ap_mixto_minus_completo_legacy"], 0)
            for run in result["runs"].values():
                self.assertEqual(set(run["variants"]), {"full", "legacy", "union"})
                for variant in run["variants"].values():
                    self.assertAlmostEqual(variant["metrics"]["AP"], 1)
                    self.assertIsNone(variant["metrics"]["AP_large"])
