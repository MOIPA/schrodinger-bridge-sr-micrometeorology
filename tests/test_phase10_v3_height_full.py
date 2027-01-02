import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/phase10/v3_height_full_20270102T075500Z"


class TestV3HeightFull(unittest.TestCase):
    def test_all_checks_true(self):
        c = json.loads((OUT / "v3_height_full_checks.json").read_text())
        self.assertTrue(len(c) == 46)
        self.assertTrue(all(v is True for v in c.values() if isinstance(v, bool)))
        self.assertTrue(c["n_calls_672"] and c["all_n_11880"])

    def test_table_shapes_and_rmse(self):
        w = pd.read_csv(OUT / "v3_height_full_hourly_wind.csv")
        s = pd.read_csv(OUT / "v3_height_full_hourly_shear.csv")
        d = pd.read_csv(OUT / "v3_height_full_direct30-70.csv")
        self.assertEqual((len(w), len(s), len(d)), (32256, 28224, 4032))
        self.assertEqual(w["utc"].nunique(), 672)
        self.assertTrue((w.groupby("fold")["utc"].nunique() == 168).all())
        self.assertTrue((w["n"] == 11880).all() and (s["n"] == 11880).all())
        self.assertTrue(np.allclose(w["rmse"], np.sqrt(w["sse"] / w["n"])))
        self.assertTrue(np.allclose(s["rmse"], np.sqrt(s["sse"] / s["n"])))
        self.assertEqual(set(w["height_m"]), {30, 50, 70, 100, 150, 200, 300, 500})
        self.assertEqual(s["pair"].nunique(), 7)
        self.assertFalse(w.duplicated(["utc", "fold", "table", "method", "height_m"]).any())

    def test_effect_units_are_native_and_pct(self):
        e = pd.read_csv(OUT / "v3_height_full_effects.csv")
        self.assertFalse(e.duplicated(["scope", "metric"]).any())
        for metric in ("wind_500", "shear_300_500", "adj7"):
            r = e[(e["scope"] == "all672") & (e["metric"] == metric)].iloc[0]
            for model in ("R3", "V2"):
                delta = r[f"{model}_dynamic"] - r[f"{model}_static"]
                self.assertAlmostEqual(r[f"{model}_dynamic_minus_static"], delta, places=12)
                pct = 100 * delta / r[f"{model}_static"]
                self.assertAlmostEqual(r[f"{model}_dyn_vs_static_pct"], pct, places=9)
        self.assertGreater(float(e.loc[(e.scope == "all672") & (e.metric == "wind_500"), "R3_dyn_vs_static_pct"].iloc[0]), 0)
        self.assertLess(float(e.loc[(e.scope == "all672") & (e.metric == "shear_300_500"), "R3_dyn_vs_static_pct"].iloc[0]), 0)

    def test_round42_and_archive_reproduction(self):
        c = json.loads((OUT / "v3_height_full_checks.json").read_text())
        for key in ("r42_wind", "r42_shear", "r42_direct"):
            self.assertEqual(c[key + "_max_abs_rmse"], 0.0)
        self.assertLessEqual(c["static_archive_wind_max_abs_rmse"], 1e-5)
        self.assertLessEqual(c["static_archive_shear_max_abs_rmse"], 1e-6)

    def test_dynamic_height_geometry(self):
        g = pd.read_csv(OUT / "v3_height_full_geometry.csv")
        self.assertEqual(len(g), 672)
        self.assertTrue((g["n_idx_minus1"] == 0).all())
        self.assertTrue((g["w_sum_max_err"] == 0).all())
        self.assertTrue(g["mono_mass23"].all())
        self.assertTrue((g["idx500_mode"] == 8).all())
        self.assertTrue((g["frac_same_bracket_30_50_70"] == 1).all())
        self.assertTrue((g["n_masked"].sum() == 0) and (g["n_nan"].sum() == 0))


if __name__ == "__main__":
    unittest.main()
