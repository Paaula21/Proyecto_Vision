import unittest

import numpy as np
import torch

from analysis.diagnosticar_etapas import STAGES, boxes_to_original, count_coverage
from main import coco_rle


class DiagnosticStageTests(unittest.TestCase):
    def test_proposal_remapping_uses_unpadded_window_dimensions(self):
        proposal = torch.tensor([[10., 20., 30., 50.]])
        result = boxes_to_original(proposal, (200, 200), (100, 50, 300, 150))
        self.assertEqual(result, [[110., 60., 20., 15.]])
        self.assertTrue(torch.equal(proposal, torch.tensor([[10., 20., 30., 50.]])))

    def test_cap_loss_is_counted_even_if_earlier_stage_covers_fruit(self):
        pixels = np.zeros((8, 8), dtype=np.uint8)
        pixels[2:6, 2:6] = 1
        segment = coco_rle(pixels)
        truth = [{"area": 16, "bbox": [2, 2, 4, 4], "segmentation": segment}]
        stages = {name: [{"segmentation": segment}] for name in STAGES}
        stages["propuestas_rpn"] = [[2, 2, 4, 4]]
        stages["cajas_roi"] = [[2, 2, 4, 4]]
        stages["salida_300"] = []
        counts = count_coverage(stages, truth)["menos_de_64"]
        self.assertEqual(counts["cubiertas"]["propuestas_rpn"], 1)
        self.assertEqual(counts["perdidas"]["supresion_duplicados_a_salida_300"], 1)
        self.assertEqual(counts["perdidas"]["filtro_area_a_supresion_duplicados"], 0)

if __name__ == "__main__":
    unittest.main()
