"""Comprueba los informes publicados sin necesitar pesos, imágenes ni cachés."""
from collections import Counter
import csv
import json
from pathlib import Path
import unittest


OUT = Path(__file__).resolve().parents[1] / "analysis/resultados_parte2"


def rows(name):
    with (OUT / (name + ".csv")).open(encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


class DecisionTests(unittest.TestCase):
    def test_loss_identity_and_cause(self):
        lost = {(r["seq"], r["fruit_id"]) for r in rows("hibrido_frutas")
                if r["hibrido"] == "0" and "1" in (r["anterior"], r["epipolar"])}
        audit = rows("perdidas_consenso")
        self.assertEqual(lost, {(r["seq"], r["fruit_id"]) for r in audit})
        self.assertEqual(Counter(r["cause"] for r in audit),
                         {"vistas": 2, "calidad": 11, "promedio": 3})
        for row in audit:
            if row["cause"] == "promedio":
                self.assertGreater(float(row["mm"]), 50)
            elif row["cause"] == "vistas":
                self.assertLess(int(row["views"]), 6)
            else:
                self.assertGreaterEqual(int(row["views"]), 6)
                self.assertLess(float(row["quality"]), 3)

    def test_reference_in_all_comparisons(self):
        expected = [r["count"] for r in json.loads((OUT/"conteo_hibrido.json").read_text())
                    if r["count"]]
        for name, method, count in (("posicion_consenso", "media_100", 15),
                                    ("filtro_consenso", "media_base", 27)):
            table = rows(name)
            self.assertEqual(len(table), 4*count)
            self.assertEqual(len({(r["method"], r["seq"]) for r in table}), 4*count)
            base = [r for r in table if r["method"] == method]
            self.assertEqual([int(r["count"]) for r in base], expected)
            self.assertEqual(sum(int(r["matches"]) for r in base), 647)
            for row in table:
                self.assertEqual(int(row["count"]), int(row["matches"])+int(row["extra"]))

    def test_orange_sample(self):
        missed = {r["fruit_id"] for r in rows("diagnostico_81") if r["seq"] == "3"}
        pilot = rows("naranjas_piloto")
        self.assertEqual(missed, {r["fruit_id"] for r in pilot})
        self.assertEqual(len(pilot), 45)
        for key in ("visible", "3x3", "4x4", "5x5", "dirigidos"):
            self.assertTrue(all(0 <= int(r[key]) <= int(r["visible"]) <= 6 for r in pilot))

    def test_balanced_crops(self):
        table = rows("recortes_entrenamiento")
        def windows(method):
            return {r["image_id"]: int(r["window"]) for r in table if r["method"] == method}
        base, selected = windows("rotacion"), windows("equilibrada")
        self.assertEqual(len(base), 200)
        self.assertEqual(base.keys(), selected.keys())
        self.assertEqual(Counter(base.values()), Counter(selected.values()))
        self.assertTrue(all(base[k] == selected[k] for k in list(base)[::2]))

    def test_subsampling_controls(self):
        full = rows("muestreo_hibrido")
        adapted = rows("muestreo_adaptado")
        self.assertEqual(len(full), 24)
        self.assertEqual(len(adapted), 180)
        def key(row):
            return row["seq"], row["step"], row["offset"]
        control = {key(r): r["count"] for r in full if r["step"] != "1"}
        reproduced = {key(r): r["count"] for r in adapted
                      if (r["views"], r["direct"], r["q"]) == ("6", "7", "3")}
        self.assertEqual(len(control), 20)
        self.assertEqual(control, reproduced)
        self.assertEqual(Counter(map(key, adapted)), Counter({k: 9 for k in control}))
