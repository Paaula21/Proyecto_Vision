import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image
from pycocotools import mask
import torch

from main import write_predictions


class InferenceVariantsTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.data = Path(temporary.name)
        (self.data / "images").mkdir()
        (self.data / "images.json").write_text(json.dumps({"images": [
            {"id": 1, "file_name": "sample.png", "width": 128, "height": 96},
        ]}))
        self.output = self.data / "predictions.json"

    def test_large_tiles_use_960_and_keep_consistent_output_dimensions(self):
        class Detector:
            def __init__(self):
                self.transform = SimpleNamespace(min_size=(960,))

            def __call__(self, images):
                height, width = images[0].shape[-2:]
                scores = torch.zeros(0)
                masks = torch.zeros((0, 1, height, width))
                if (height, width) != (96, 128) and self.transform.min_size == (960,):
                    masks = torch.zeros((1, 1, height, width))
                    masks[0, 0, 4:8, 7:11] = 1
                    scores = torch.tensor([0.75])
                return [{"masks": masks, "scores": scores, "labels": torch.ones(len(scores))}]

        Image.new("RGB", (128, 96)).save(self.data / "images/sample.png")
        write_predictions(self.data, self.output, Detector(), tiling="legacy")
        self.assertEqual(json.loads(self.output.read_text()), [])
        write_predictions(self.data, self.output, Detector(), tiling="large-tiles")
        predictions = json.loads(self.output.read_text())
        self.assertEqual(len(predictions), 4)
        self.assertEqual({tuple(p["segmentation"]["size"]) for p in predictions}, {(96, 128)})
        self.assertTrue(all(mask.decode(p["segmentation"]).sum() == 16 for p in predictions))

    def test_flip_tta_restores_a_detection_to_the_original_crop_coordinates(self):
        class Detector:
            def __init__(self):
                self.transform = SimpleNamespace(min_size=(960,))

            def __call__(self, images):
                image = images[0]
                height, width = image.shape[-2:]
                scores = torch.zeros(0)
                masks = torch.zeros((0, 1, height, width))
                if (height, width) != (96, 128) and image[0, 3, -1] > 0.9:
                    masks = torch.zeros((1, 1, height, width))
                    masks[0, 0, 3:6, width-4:width-2] = 1
                    scores = torch.tensor([0.75])
                return [{"masks": masks, "scores": scores, "labels": torch.ones(len(scores))}]

        image = np.zeros((96, 128, 3), dtype=np.uint8)
        image[3, 0, 0] = 255
        Image.fromarray(image).save(self.data / "images/sample.png")
        write_predictions(self.data, self.output, Detector(), tiling="flip-tta")
        [prediction] = json.loads(self.output.read_text())
        expected = np.zeros((96, 128), dtype=np.uint8)
        expected[3:6, 2:4] = 1
        np.testing.assert_array_equal(mask.decode(prediction["segmentation"]), expected)
