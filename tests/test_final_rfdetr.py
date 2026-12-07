import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils

from analysis.entrenar_final_rfdetr import dataset_metadata, prepare_all_data, stop_at_completed_epoch, export_metrics
from analysis.calibrar_mascaras import features as original_features, rerank as original_rerank, fit
from analysis.piloto_rfdetr import convert_detections as original_convert
from main import coco_rle
from src.rfdetr_inference import convert_detections, features, predict, rerank


class FinalRFTests(unittest.TestCase):
    def test_all_data_keeps_every_instance_and_disables_holdout(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / 'data'
            (data / 'images').mkdir(parents=True)
            pixels = np.zeros((8, 8), dtype=np.uint8)
            pixels[1, 1] = pixels[6, 6] = 1
            images = [{'id': i, 'file_name': f'{i}.png', 'width': 8, 'height': 8} for i in range(1, 5)]
            raw = {'images': images, 'categories': [{'id': i, 'name': n} for i, n in enumerate(['orange','apple','pear','lemon'], 1)],
                   'annotations': [{'id': i, 'image_id': i, 'category_id': i, 'segmentation': coco_rle(pixels),
                                    'bbox': [1, 1, 6, 6], 'area': 2, 'iscrowd': i % 2} for i in range(1, 5)]}
            for image in images:
                Image.new('RGB', (8, 8)).save(data / 'images' / image['file_name'])
            (data / 'annotations.json').write_text(json.dumps(raw))
            (data / 'images.json').write_text(json.dumps({'images': images}))
            metadata = dataset_metadata(data, expected_images=4, expected_checksum=None)
            self.assertEqual(metadata['train_ids'], [1,2,3,4])
            self.assertEqual(metadata['val_ids'], [])
            self.assertTrue(metadata['validation_disabled'])
            prepare_all_data(data, root/'converted', metadata)
            saved = json.loads((root/'converted/train/_annotations.coco.json').read_text())
            self.assertEqual(saved, raw)
            self.assertEqual((root/'converted/valid').resolve(), (root/'converted/train').resolve())
            self.assertTrue((root/'converted/train/4.png').is_symlink())
            with self.assertRaisesRegex(ValueError, '200 imágenes'):
                dataset_metadata(data, expected_checksum=None)

    def test_stop_requires_a_complete_epoch_without_changing_scheduler_horizon(self):
        trainer = SimpleNamespace(current_epoch=9, should_stop=False, max_epochs=20)
        stop_at_completed_epoch(trainer, list(range(1, 10)), 10)
        self.assertFalse(trainer.should_stop)
        stop_at_completed_epoch(trainer, list(range(1, 11)), 10)
        self.assertTrue(trainer.should_stop)
        self.assertEqual(trainer.max_epochs, 20)

    def test_submission_calibration_matches_the_pilot_over_more_than_255_masks(self):
        pixels = np.zeros((12, 12), dtype=np.uint8)
        pixels[1:4, 2:6] = 1
        predictions = [{'image_id': 1, 'category_id': 1, 'segmentation': coco_rle(pixels), 'score': float(s)}
                       for s in np.linspace(.01, .99, 300)]
        np.testing.assert_array_equal(features(predictions), original_features(predictions))
        model = fit(original_features(predictions), np.array([0]*150+[.8]*150))
        self.assertEqual(rerank(predictions, model), original_rerank(predictions, model))

    def test_standalone_detector_maps_disconnected_tile_masks_like_the_pilot(self):
        pixels = np.zeros((1, 6, 8), dtype=bool)
        pixels[0, 1, 1] = pixels[0, 4, 6] = True
        detections = SimpleNamespace(mask=pixels, class_id=np.array([3]), confidence=np.array([.8]))
        args = (detections, 7, (10,12,18,18), 30,25)
        result = convert_detections(*args)
        self.assertEqual(result, original_convert(*args))
        self.assertEqual(result[0]['category_id'], 4)
        self.assertEqual(int(mask_utils.decode(result[0]['segmentation']).sum()), 2)

    def test_detector_needs_no_annotations_and_outputs_coco_classes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root/'images').mkdir()
            Image.new('RGB', (12,12)).save(root/'images/fruit.png')
            (root/'images.json').write_text(json.dumps({'images': [{'id': 42, 'file_name': 'fruit.png', 'width':12, 'height':12}]}))
            class Model:
                def predict(self, image, **kwargs):
                    pixels = np.zeros((1, image.height, image.width), dtype=bool)
                    pixels[0,1:3,1:3] = 1
                    return SimpleNamespace(mask=pixels, class_id=np.array([1]), confidence=np.array([.9]))
            result = predict(Model(), root, root/'out.json', 'cpu')
            self.assertTrue(result)
            self.assertTrue(all(row['image_id']==42 and row['category_id']==2 for row in result))
            self.assertTrue(all(row['segmentation']['size']==[12,12] for row in result))

    def test_metrics_exports_label_training_and_handle_undefined_metrics(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            report = export_metrics(root, {'AP': .4, 'accuracy': float('nan')}, {'AP': .5},
                                    {'wall_seconds_including_python_imports': 123})
            self.assertFalse(report['generalization_estimate'])
            self.assertEqual(report['dataset_role'], 'entrenamiento_200_no_independiente')
            self.assertIsNone(report['training_metrics']['raw']['accuracy'])
            self.assertIn('entrenamiento_200_no_independiente', (root/'metricas_entrenamiento.csv').read_text())
            self.assertIn('No estiman el AP del test', (root/'informe_entrenamiento.md').read_text())


if __name__ == '__main__':
    unittest.main()
