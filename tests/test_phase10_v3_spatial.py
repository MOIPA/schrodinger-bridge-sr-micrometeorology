import hashlib
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/phase10/v3_spatial_20270102T082055Z"
SIZES = {"water": 6030, "lowland": 2925, "highland": 2925, "land": 5850, "all": 11880}
METRIC_N = {"wind_30": 8, "wind_8h": 8, "adj7": 7, "six_direct": 6,
            "direct30_70": 1, "70_500": 3, "shear_300_500": 1}


class TestV3Spatial(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = json.loads((OUT / "v3_spatial_checks.json").read_text())
        cls.meta = json.loads((OUT / "v3_spatial_meta.json").read_text())
        cls.f = json.loads((OUT / "v3_spatial_partition_freeze.json").read_text())
        cls.w = pd.read_csv(OUT / "v3_spatial_hourly_wind.csv")
        cls.s = pd.read_csv(OUT / "v3_spatial_hourly_shear.csv")
        cls.d = pd.read_csv(OUT / "v3_spatial_hourly_direct30-70.csv")
        cls.hc = pd.read_csv(OUT / "v3_spatial_hourly_checks.csv")
        cls.sm = pd.read_csv(OUT / "v3_spatial_summary.csv")
        cls.e = pd.read_csv(OUT / "v3_spatial_effects.csv")

    def test_all_checks_true_and_budget(self):
        self.assertEqual(len(self.c), 106)
        self.assertTrue(all(v is True for v in self.c.values() if isinstance(v, bool)))
        self.assertEqual(self.meta["n_forward_calls"], 672)
        self.assertEqual(self.meta["n_weight_updates"], 0)
        self.assertLessEqual(self.meta["elapsed_s"], self.meta["budget_seconds"])

    def test_partition_freeze(self):
        p = self.f["partitions"]
        self.assertEqual(p["group_sizes"], SIZES)
        self.assertEqual(p["water_threshold"], 0.5)
        self.assertEqual(p["land_eq_median_count"], 0)
        self.assertEqual(p["overlap_water_land"], 0)
        self.assertAlmostEqual(p["land_hgt_median_m"], 45.9559440612793, places=12)
        self.assertEqual(self.f["rules"]["wind_8"], [30,50,70,100,150,200,300,500])
        self.assertEqual(self.f["script"], "167_phase10_v3_spatial.py")
        h = hashlib.sha256((ROOT / "scripts/outline/167_phase10_v3_spatial.py").read_bytes()).hexdigest()
        self.assertEqual(h, self.f["script_sha256"])

    def test_table_shapes_and_denominators(self):
        self.assertEqual((len(self.w), len(self.s), len(self.d)), (80640, 70560, 10080))
        self.assertEqual(len(self.hc), 672)
        self.assertEqual(self.w["utc"].nunique(), 672)
        self.assertEqual(self.s["pair"].nunique(), 7)
        self.assertFalse(self.w.duplicated(["utc", "fold", "method", "group", "height_m"]).any())
        for metric, k in (("wind_8h", 8), ("adj7", 7), ("six_direct", 6), ("direct30_70", 1)):
            r = self.sm[(self.sm.scope == "all672") & (self.sm.group == "all") & (self.sm.metric == metric)]
            self.assertEqual(int(r.iloc[0].n), 672 * 11880 * k)
        self.assertEqual(int(self.sm[(self.sm.scope == "all672") & (self.sm.group == "all") & (self.sm.metric == "wind_8h")].iloc[0].n), 63866880)
        self.assertEqual(self.c["n_idx_changed_8_total"], 7939813)
        self.assertEqual(self.c["n_idx_changed_8_denominator"], 63866880)
        self.assertAlmostEqual(self.c["frac_idx_changed_8"], 7939813 / 63866880, places=14)

    def test_rmse_and_group_closure(self):
        for z in (self.w, self.s, self.d):
            q = z[np.isfinite(z.sse) & np.isfinite(z.rmse)]
            self.assertTrue(np.allclose(q.rmse, np.sqrt(q.sse / q.n), rtol=1e-13, atol=1e-15))
        x = self.sm[(self.sm.scope == "all672") & (self.sm.metric == "wind_8h") & (self.sm.method == "R3")].set_index("group")
        self.assertEqual(int(x.loc[["water", "lowland", "highland"]].n.sum()), int(x.loc["all"].n))
        for metric in ("wind_8h", "adj7", "six_direct"):
            q = self.sm[(self.sm.scope == "all672") & (self.sm.metric == metric) & (self.sm.method == "R3")].set_index("group")
            self.assertAlmostEqual(q.loc["water"].sse + q.loc["lowland"].sse + q.loc["highland"].sse,
                                   q.loc["all"].sse, delta=1e-5 * max(1.0, q.loc["all"].sse))

    def test_effect_sign_and_percent_definition(self):
        for metric in ("wind_8h", "wind_500", "adj7", "direct30_70"):
            r = self.e[(self.e.scope == "all672") & (self.e.group == "all") & (self.e.metric == metric)].iloc[0]
            self.assertAlmostEqual(r.rmse_B0, np.sqrt(r.sse_B0 / r.n), places=12)
            self.assertAlmostEqual(r.rmse_R3, np.sqrt(r.sse_R3 / r.n), places=12)
            self.assertAlmostEqual(r.pct_V2_vs_R3, 100 * (r.rmse_V2 / r.rmse_R3 - 1), places=10)
            self.assertAlmostEqual(r.sse_R3_minus_V2, r.sse_R3 - r.sse_V2, delta=1e-9)
            self.assertEqual(r.sse_R3_minus_V2 > 0, r.pct_V2_vs_R3 < 0)

    def test_quantitative_correction_and_consistency(self):
        allg = self.e[(self.e.scope == "all672") & (self.e.group == "all")].set_index("metric")
        self.assertAlmostEqual(allg.loc["wind_8h", "pct_V2_vs_R3"], 0.32691, places=4)
        self.assertAlmostEqual(allg.loc["adj7", "pct_V2_vs_R3"], -5.14472, places=4)
        self.assertAlmostEqual(allg.loc["adj7", "sse_R3_minus_V2"], 209.70021, places=4)
        self.assertLess(allg.loc["wind_8h", "pct_V2_vs_R3"], 1.0)
        self.assertLess(allg.loc["adj7", "pct_V2_vs_R3"], -4.0)
        self.assertTrue(self.c["r43_wind_sse_rel_1e-6"])
        self.assertTrue(self.c["r43_shear_sse_rel_1e-6"])
        self.assertTrue(self.c["r43_direct_sse_rel_1e-6"])
        self.assertTrue(self.c["hourly_flags_all_wind"])
        self.assertLessEqual(self.c["r43_wind_max_rel_sse"], 1e-6)

    def test_scope_rows(self):
        self.assertEqual(set(self.sm.scope.unique()), {'all672', 'fold1', 'fold2', 'fold3', 'fold4', 'last48', 'drop_last2'})
        self.assertEqual(self.sm.groupby("scope").size().to_dict(), {k: 300 for k in self.sm.scope.unique()})
        self.assertEqual(self.e.groupby("scope").size().to_dict(), {k: 100 for k in self.e.scope.unique()})
        self.assertTrue(np.isfinite(self.e[["rmse_B0", "rmse_R3", "rmse_V2", "pct_V2_vs_R3"]].to_numpy()).all())


if __name__ == "__main__":
    unittest.main()
