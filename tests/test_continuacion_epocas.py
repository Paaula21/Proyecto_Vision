import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from analysis.continuacion_epocas import choose_checkpoints, ensure_trajectory, link_weights, recover, select_epochs
from analysis.plan_competicion import METRICS, aggregate


def write_run(root, epochs, config=None, optimizer=False):
    root.mkdir(parents=True, exist_ok=True)
    config = config or {"epochs": 12, "seed": 42}
    (root / "config.json").write_text(json.dumps(config))
    (root / "training_history.json").write_text(json.dumps({
        "epochs": [{"epoch": epoch} for epoch in range(1, epochs + 1)]}))
    state = {"epoch": epochs, "config": config, "model_state_dict": {"weight": torch.tensor(1.0)}}
    if optimizer:
        state["optimizer_state_dict"] = {}
    torch.save(state, root / "detector.pth")
    return root


def report(score):
    folds = {}
    for fold in range(4):
        variants = {}
        for name, value in (("tiles960", score - 0.02), ("tiles960_calibrado", score)):
            variants[name] = {"metrics": {key: value for key in METRICS},
                              "profile": {"within_estimated_resource_limits": True}}
        folds[str(fold)] = {"variants": variants}
    return {**aggregate(folds), "protocol": {"code_sha256": "same", "runtime": "T4",
        "folds": {str(fold): {"train_ids": [10 + fold], "image_ids": [fold],
                             "annotations_sha256": "same"} for fold in range(4)}}}


class ContinuationTests(unittest.TestCase):
    def test_selects_snapshots_across_an_original_run_and_continuation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            original = write_run(root / "entrenamiento", 8, optimizer=True)
            five = write_run(original / "checkpoints/epoch_005", 5, optimizer=True)
            eight = write_run(original / "checkpoints/epoch_008", 8, optimizer=True)
            final = write_run(root / "continuacion_001", 12)
            chosen = choose_checkpoints([original, final])
            self.assertEqual(chosen, {5: five, 8: eight, 12: final})
            (eight / "config.json").write_text(json.dumps({"epochs": 12, "seed": 99}))
            self.assertIsNone(choose_checkpoints([original, final]))

    def test_reuses_existing_weights_without_launching_training(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = SimpleNamespace(runs=root, output=root, data=root, splits=root)
            chosen = {epoch: root for epoch in (5, 8, 12)}
            with patch("analysis.continuacion_epocas.choose_checkpoints", return_value=chosen), \
                    patch("analysis.continuacion_epocas.validate_recipe"), \
                    patch("analysis.continuacion_epocas.run_visible") as launch:
                self.assertEqual(ensure_trajectory(args, 0), chosen)
                launch.assert_not_called()

    def test_missing_historical_checkpoints_fail_without_restarting_them(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = SimpleNamespace(runs=root, output=root)
            with patch("analysis.continuacion_epocas.run_visible") as launch:
                with self.assertRaisesRegex(FileNotFoundError, "no se reiniciará"):
                    ensure_trajectory(args, 1)
                launch.assert_not_called()

    def test_resume_uses_latest_complete_optimizer_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            original = write_run(root / "attempt", 8, optimizer=True)
            self.assertEqual(recover([original])[0], 8)
            final = write_run(root / "final", 12)
            self.assertEqual(recover([original, final])[0], 8)
            (original / "training_history.json").write_text('{"epochs": []}')
            self.assertIsNone(recover([original, final]))

    def test_local_links_preserve_the_drive_sources(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = write_run(root / "drive", 5)
            chosen = {0: {5: source}}
            link_weights(root / "local", chosen, 5)
            link_weights(root / "local", chosen, 5)
            linked = root / "local/fold_0/completo/detector.pth"
            self.assertTrue(linked.is_symlink())
            self.assertEqual(linked.resolve(), (source / "detector.pth").resolve())
            self.assertTrue((source / "config.json").is_file())

    def test_compares_against_five_calibrated_and_chooses_one_common_epoch(self):
        results = select_epochs([report(0.20), report(0.23), report(0.21)])
        self.assertEqual(results["baseline"]["variant"], "tiles960_calibrado")
        self.assertEqual(results["best_common_calibrated_epoch"], 8)
        self.assertEqual(results["selected"]["report_index"], 1)
        # La calibración por sí sola ya no permite declarar una mejora de épocas.
        flat = select_epochs([report(0.20), report(0.20), report(0.20)])
        self.assertIsNone(flat["selected"])


if __name__ == "__main__":
    unittest.main()
