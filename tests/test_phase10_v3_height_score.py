import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/phase10/v3_height_score_20270102T072525Z"


def _read(name):
    return pd.read_csv(OUT / name)


class TestV3HeightScore(unittest.TestCase):
    def test_checks_all_true(self):
        c = json.loads((OUT / "v3_height_score_checks.json").read_text())
        self.assertTrue(all(v is True for v in c.values() if isinstance(v, bool)))
        self.assertTrue(c["all_scores_have_n_11880"] and c["chosen_batches_match_original"])

    def test_rmse_and_coverage(self):
        w = _read("v3_height_score_hourly_wind.csv")
        s = _read("v3_height_score_hourly_shear.csv")
        self.assertEqual(set(w["height_m"]), {30, 50, 70, 100, 150, 200, 300, 500})
        self.assertEqual((len(w), len(s), w["utc"].nunique()), (576, 576, 12))
        self.assertTrue((w["n"] == 11880).all() and (s["n"] == 11880).all())
        self.assertTrue(np.allclose(w["rmse"], np.sqrt(w["sse"] / w["n"])))
        self.assertTrue(np.allclose(s["rmse"], np.sqrt(s["sse"] / s["n"])))

    def test_direct30_70_not_sum_of_adjacent_pairs(self):
        d = _read("v3_height_score_direct30-70.csv")
        self.assertEqual(len(d), 72)
        self.assertTrue((d["n"] == 11880).all())
        self.assertFalse(np.allclose(d["sse"], d["sse_adjacent_sum"]))
        self.assertTrue(np.allclose(d["rmse"], np.sqrt(d["sse"] / d["n"])))

    def test_sign_of_main_effects(self):
        e = _read("v3_height_score_effects.csv")
        q = e[(e.scope == "all12") & (e.metric == "wind_500")].iloc[0]
        self.assertGreater(q["R3_dyn_minus_static_pp"], 0)
        self.assertGreater(q["V2_dyn_minus_static_pp"], 0)
        q = e[(e.scope == "all12") & (e.metric == "shear_300_500")].iloc[0]
        self.assertLess(q["R3_dyn_minus_static_pp"], 0)
        self.assertLess(q["V2_dyn_minus_static_pp"], 0)
        q = e[(e.scope == "all12") & (e.metric == "adj7")].iloc[0]
        self.assertLess(q["V2_vs_R3_static_pct"], 0)
        self.assertLess(q["V2_vs_R3_dynamic_pct"], 0)

    def test_165_source_uses_corrected_units(self):
        src=(ROOT/"scripts/outline/165_phase10_v3_height_score.py").read_text()
        self.assertIn("R3_dynamic_minus_static_native",src)
        self.assertIn("R3_dyn_vs_static_pct",src)
        e=_read("v3_height_score_effects.csv")
        q=e[(e.scope=="all12")&(e.metric=="wind_500")].iloc[0]
        self.assertAlmostEqual(q["R3_dyn_minus_static_pp"]/100,q["R3_dynamic"]-q["R3_static"],places=8)

    def test_static_archive_reproduction_exact(self):
        c = _read("v3_height_score_static_archive_check.csv")
        self.assertEqual(len(c), 24)
        self.assertTrue((c["max_wind_sse_absdiff"] == 0.0).all())
        self.assertTrue((c["max_shear_sse_absdiff"] == 0.0).all())


if __name__ == "__main__":
    unittest.main()
