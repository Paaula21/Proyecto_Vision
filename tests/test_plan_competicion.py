import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torchvision.ops import FrozenBatchNorm2d

from analysis.entrenar_competicion import recipe_config
from analysis.entrenar_competicion import train
from analysis.plan_competicion import METRICS, aggregate, select_common, validate_config
from analysis.plan_competicion import compare
from main import coco_rle
from src.competition_augmentation import flip, paste_instance
from src.competition_model import build


def tree(value, small=None, resources=True):
    metrics = {key: value for key in METRICS}
    metrics["AP_small_agnostic"] = small if small is not None else value
    return {"species": "example", "variants": {
        "tiles960": {"metrics": metrics, "profile": {"within_estimated_resource_limits": resources}},
    }}


def report(values, small=None):
    folds = {str(fold): tree(value, small) for fold, value in enumerate(values)}
    return {**aggregate(folds), "protocol": {
        "code_sha256": "same-code",
        "folds": {str(fold): {"train_ids": [10 + fold], "image_ids": [fold],
                              "annotations_sha256": "same-data"} for fold in range(4)},
    }}


class CompetitionTests(unittest.TestCase):
    def test_training_resumes_after_interruption_at_a_snapshot(self):
        class TinyDetector(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(1.0))

            def forward(self, images, targets):
                return {"loss": self.weight.square() * images[0].mean()}

        examples = [(torch.ones(3, 4, 4), {"image_id": torch.tensor(1)})]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = SimpleNamespace(device="cpu", data=root, splits=root, fold=0,
                                   output=root / "resumed", recipe="baseline")
            split = ([1], [2], {"val_species": "apple"}, "test-data")
            original_save = torch.save
            interrupted = False

            def save(state, destination):
                nonlocal interrupted
                if "epoch_005" in str(destination) and not interrupted:
                    interrupted = True
                    raise OSError("simulated Colab disconnect")
                original_save(state, destination)

            with patch("analysis.entrenar_competicion.load_split", return_value=split), \
                    patch("analysis.entrenar_competicion.FruitDataset", return_value=examples), \
                    patch("analysis.entrenar_competicion.build", side_effect=lambda *a, **k: TinyDetector()):
                with patch("analysis.entrenar_competicion.torch.save", side_effect=save):
                    with self.assertRaisesRegex(OSError, "disconnect"):
                        train(args)
                saved = torch.load(args.output / "detector.pth", weights_only=True)
                self.assertEqual(saved["epoch"], 5)
                train(args)
                resumed = torch.load(args.output / "detector.pth", weights_only=True)
                self.assertEqual([entry["epoch"] for entry in resumed["history"]], list(range(1, 13)))
                for epoch in (5, 8, 12):
                    path = args.output / "checkpoints" / f"epoch_{epoch:03d}" / "detector.pth"
                    self.assertEqual(torch.load(path, weights_only=True)["epoch"], epoch)
                args.output = root / "uninterrupted"
                train(args)
                direct = torch.load(args.output / "detector.pth", weights_only=True)
                torch.testing.assert_close(resumed["model_state_dict"]["weight"], direct["model_state_dict"]["weight"])

    def test_comparison_scores_masks_calibrates_and_resumes_verified_cache(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            correct = np.zeros((24, 24), dtype=np.uint8)
            wrong = correct.copy()
            correct[2:8, 2:8], wrong[15:21, 15:21] = 1, 1
            correct, wrong = coco_rle(correct), coco_rle(wrong)
            annotations = {
                "images": [{"id": i, "width": 24, "height": 24} for i in (1, 2)],
                "categories": [{"id": 1, "name": "orange"}],
                "annotations": [{"id": i, "image_id": i, "category_id": 1,
                                 "segmentation": correct, "area": 36, "bbox": [2, 2, 6, 6],
                                 "iscrowd": 0} for i in (1, 2)],
            }
            (root / "annotations.json").write_text(json.dumps(annotations))
            item = {"species": "orange", "train_ids": [1], "image_ids": [2],
                    "annotations_sha256": "test", "weights": "unused", "config": {}}
            args = SimpleNamespace(data=root, output=root / "results", device="cpu", epoch=5,
                                   rpn_top_n=0, calibrate=True, modes=["tiles960"], preflight=False)

            def predictions(data, output, model, device, *, image_ids, tiling):
                output.write_text(json.dumps([
                    {"image_id": i, "category_id": 1, "segmentation": rle, "score": score}
                    for i in image_ids for rle, score in ((correct, 0.6), (wrong, 0.9))
                ]))

            with patch("analysis.plan_competicion.inputs", return_value={"0": item}), \
                    patch("analysis.plan_competicion.load_model", return_value=object()), \
                    patch("analysis.plan_competicion.write_predictions", side_effect=predictions) as writer:
                compare(args)
                result = json.loads((args.output / "comparacion.json").read_text())
                self.assertFalse(result["complete"])
                rows = result["folds"]["0"]["variants"]
                self.assertGreater(rows["tiles960_calibrado"]["metrics"]["AP_agnostic"],
                                   rows["tiles960"]["metrics"]["AP_agnostic"])
                self.assertEqual(rows["tiles960_calibrado"]["calibration_image_ids"], [1])
                compare(args)
                self.assertEqual(writer.call_count, 2)
                cache = args.output / "fold_0/tiles960/validacion/predicciones.json"
                cache.write_text("[]")
                with self.assertRaisesRegex(ValueError, "Caché alterada"):
                    compare(args)

    def test_partial_results_cannot_select_a_winner(self):
        partial = report([0.3])
        self.assertFalse(partial["complete"])
        with self.assertRaisesRegex(ValueError, "cuatro árboles"):
            select_common([partial])

    def test_selection_requires_consistency_small_ap_and_resources(self):
        baseline = report([0.2] * 4)
        candidate = report([0.23, 0.23, 0.23, 0.19])
        result = select_common([baseline, candidate])
        self.assertEqual(result["selected"]["report_index"], 1)
        self.assertEqual(result["selected"]["trees_improved"], 3)
        self.assertIsNone(select_common([baseline, report([0.4] * 4, small=0.1)])["selected"])
        candidate["folds"]["0"]["variants"]["tiles960"]["profile"]["within_estimated_resource_limits"] = None
        self.assertIsNone(select_common([baseline, candidate])["selected"])
        candidate = report([0.8, 0.19, 0.19, 0.19])
        self.assertIsNone(select_common([baseline, candidate])["selected"])

    def test_selection_rejects_other_partitions_and_code(self):
        baseline, candidate = report([0.2] * 4), report([0.3] * 4)
        candidate["protocol"]["folds"]["0"]["image_ids"] = [99]
        with self.assertRaisesRegex(ValueError, "mismos IDs"):
            select_common([baseline, candidate])

    def test_all_data_checkpoint_and_duplicate_ids_are_rejected(self):
        config = {"fold": 0, "seed": 42, "train_ids": [1], "val_ids": [2], "annotations_sha256": "data"}
        validate_config(config, 0, [1], [2], "data")
        for invalid in ({**config, "train_ids": [1, 2]}, {**config, "train_ids": [1, 1]},
                        {**config, "fold": None}):
            with self.assertRaises(ValueError):
                validate_config(invalid, 0, [1], [2], "data")

    def test_copy_paste_keeps_disconnected_parts_and_updates_occlusion(self):
        image = torch.zeros(3, 10, 10)
        masks = torch.zeros(2, 10, 10, dtype=torch.uint8)
        masks[0, 3, 3] = 1  # Desaparecerá bajo el pegado.
        masks[1, 8, 8] = 1
        target = {"masks": masks, "labels": torch.tensor([1, 2]), "image_id": torch.tensor(1),
                  "boxes": torch.zeros(2, 4)}
        donor = torch.ones_like(image)
        donor_mask = torch.zeros(1, 10, 10, dtype=torch.uint8)
        donor_mask[0, 1, 1] = donor_mask[0, 3, 3] = 1
        donor_target = {"masks": donor_mask, "labels": torch.tensor([4])}
        pasted, output = paste_instance(image, target, donor, donor_target, 0, 3, 3)
        self.assertEqual(output["labels"].tolist(), [2, 4])
        self.assertEqual(int(output["masks"][-1].sum()), 2)
        self.assertEqual(output["boxes"][-1].tolist(), [3, 3, 6, 6])
        self.assertEqual(float(pasted[0, 4, 4]), 0)  # No se pega el fondo entre las partes.
        self.assertEqual(float(pasted[0, 5, 5]), 1)
        self.assertEqual(float(image.sum()), 0)
        _, flipped = flip(pasted, output)
        self.assertEqual(flipped["boxes"][-1].tolist(), [4, 3, 7, 6])

    def test_reloaded_model_preserves_norms_frozen_parameters_and_scale(self):
        config = recipe_config("multiscale")
        model = build(config, training=True)
        self.assertEqual(model.transform.min_size, (800, 960, 1120))
        self.assertEqual(model.transform.max_size, 1600)
        self.assertIsInstance(model.backbone.body.bn1, FrozenBatchNorm2d)
        self.assertFalse(model.backbone.body.conv1.weight.requires_grad)
        self.assertTrue(model.backbone.body.layer2[0].conv1.weight.requires_grad)
        # La carga de los tensores de una trayectoria conserva la arquitectura.
        state = model.state_dict()
        reloaded = build(config)
        reloaded.load_state_dict(state, strict=True)
        self.assertEqual(reloaded.transform.min_size, (960,))
        self.assertEqual(reloaded.transform.max_size, 1333)


if __name__ == "__main__":
    unittest.main()
