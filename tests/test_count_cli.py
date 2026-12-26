import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import main


class CountTests(unittest.TestCase):
    def test_single_fruit_and_empty_tree(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "tree"
            folder.mkdir()
            manifest = dict(categories=[dict(id=i) for i in range(1, 5)],
                            sequences=[dict(id=17, folder="tree", frames=21)])
            (root / "sequences.json").write_text(json.dumps(manifest))
            views = []
            for i in range(21):
                pose = np.eye(4)
                pose[0, 3] = (i - 10) / 25
                views.append(dict(frame=i, camera_to_world=pose.tolist(), file_name=f"{i}.jpg"))
            camera = dict(K=[[100, 0, 50], [0, 100, 50], [0, 0, 1]], frames=views)
            (folder / "cameras.json").write_text(json.dumps(camera))
            output = root / "counts.json"

            def predict(path, image_id):
                # Proyección de (0, 0, 2) en una cámara que avanza en X.
                x = 50 - 2 * (int(path.stem) - 10)
                mask = np.zeros((100, 100), dtype=np.uint8)
                mask[45:56, x-5:x+6] = 1
                return [dict(category_id=3, score=.91, segmentation=main.coco_rle(mask))]

            for detector, expected in [(predict, 1), (lambda *_: [], 0)]:
                with patch("src.counting.cli.make_predictor", return_value=detector):
                    main.main(["count", "--input", tmp, "--output", str(output)])
                self.assertEqual(json.loads(output.read_text()), [
                    dict(sequence_id=17, category_id=i, count=expected if i == 3 else 0)
                    for i in range(1, 5)
                ])

    def test_cached_four_trees(self):
        root = Path(__file__).resolve().parents[1]
        cache = root / ".artifacts/g3_p2/pred"
        data = root / "fruits_part2/train"
        if not (cache.exists() and data.exists()):
            self.skipTest("Requiere máscaras RF-DETR locales y cámaras de entrenamiento")
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "counts.json"
            main.main(["count", "--input", str(data), "--cache-dir", str(cache),
                       "--output", str(output)])
            expected = root / "analysis/resultados_parte2/conteo_hibrido.json"
            self.assertEqual(json.loads(output.read_text()), json.loads(expected.read_text()))
