"""Read-only regression checks for the Phase 10 B correction tables."""
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/phase10/les_reference_fix_20261231T165500Z"
ID = RUN / "identity_reaudit"
TARGETS = [30, 50, 70, 100, 150, 200, 300, 500]
WIND_LEVELS = {
    "30-100": TARGETS[:3],
    "100-500": TARGETS[3:],
    "30-500": TARGETS,
}
SHEAR_PAIRS = {
    "30-100": ["30-50", "50-70", "70-100"],
    "100-500": ["100-150", "150-200", "200-300", "300-500"],
    "30-500": ["30-50", "50-70", "70-100", "100-150", "150-200", "200-300", "300-500"],
}


class TestReferenceFix(unittest.TestCase):
    def test_geometry_and_counts(self):
        c = json.loads((RUN / "les_reference_fix_checks.json").read_text())
        self.assertEqual(c["n_hours"], 25)
        self.assertEqual(c["n_valid_common"], 25 * 8 * 784)
        self.assertEqual(c["n_valid_full"], 25 * 8 * 11880)
        self.assertTrue(c["common_mask_same_across_three_refs"])
        self.assertEqual(c["common_mask_sha256"],
                         "492df21ab9b9ff7056f0172c70e28dab6926a786cac69cf61d561e6f7b8dcfa8")
        g = c["geometry"]
        self.assertEqual(g["map_proj"], 3)
        self.assertLess(g["dx_ptp_m"], 5.0)
        self.assertLess(g["dy_ptp_m"], 5.0)
        self.assertEqual(g["weight_sum_min"], 1.0)
        self.assertEqual(g["weight_sum_max"], 1.0)
        self.assertEqual(g["nearest_unique"], 784)
        self.assertLess(g["rec_xy_max_norm_m"], 2.0)
        self.assertLess(g["xy_mixed_test_max_rel"], 1e-5)
        self.assertTrue(c["mainline_agl"]["idx_match"])
        self.assertEqual(c["mainline_agl"]["n_checks"], 4752000)
        self.assertTrue(c["all_levels_valid"])

    def test_coverage_and_reference_sets(self):
        cov = pd.read_csv(RUN / "les_reference_fix_coverage.csv")
        self.assertEqual(len(cov), 40)
        self.assertTrue((cov.n_valid == cov.n_expected).all())
        self.assertTrue((cov.coverage == 1.0).all())
        common = pd.read_csv(RUN / "les_reference_fix_common_hourly_level.csv")
        full = pd.read_csv(RUN / "les_reference_fix_full_hourly_level.csv")
        self.assertEqual(set(common.reference), {"main_common", "paired_common", "les_agg"})
        self.assertEqual(set(full.reference), {"main_full", "paired_full"})
        self.assertEqual(len(common), 3 * 25 * 8)
        self.assertEqual(len(full), 2 * 25 * 8)

    def test_pooled_g_recomputed_from_level_and_pair_tables(self):
        level = pd.read_csv(RUN / "les_reference_fix_level_summary.csv")
        pair = pd.read_csv(RUN / "les_reference_fix_pair_summary.csv")
        pool = pd.read_csv(RUN / "les_reference_fix_pool_summary.csv")
        poolw = pd.read_csv(RUN / "les_reference_fix_pool_summary_wind.csv")
        for ref, g in level.groupby("reference"):
            for band, heights in WIND_LEVELS.items():
                q = g[g.level.isin(heights)]
                got = 100.0 * (1.0 - np.sqrt(q.model_sse.sum() / q.b0_sse.sum()))
                want = poolw[(poolw.reference == ref) & (poolw.band == band)].iloc[0]
                self.assertAlmostEqual(got, want.G_wind, places=9)
                self.assertEqual(int(want.n_obs), int(q.n_cells.sum()))
        for ref, g in pair.groupby("reference"):
            for band, pairs in SHEAR_PAIRS.items():
                q = g[g.pair.isin(pairs)]
                got = 100.0 * (1.0 - np.sqrt(q.model_shear_sse.sum() / q.b0_shear_sse.sum()))
                want = pool[(pool.reference == ref) & (pool.band == band)].iloc[0]
                self.assertAlmostEqual(got, want.G_shear, places=9)

    def test_count_tables_agree(self):
        by_pair = pd.read_csv(RUN / "les_reference_fix_counts_by_pair.csv")
        overall = pd.read_csv(RUN / "les_reference_fix_counts_overall.csv")
        cols = ["n_both_improve", "n_both_improve_and_shear_worsen",
                "n_both_improve_1pct", "n_both_improve_1pct_and_shear_worsen_1pct"]
        agg = by_pair.groupby("reference")[cols].sum()
        for c in cols:
            np.testing.assert_array_equal(agg[c].values, overall.set_index("reference").loc[agg.index, c].values)

    def test_identity_reaudit(self):
        c = json.loads((ID / "les_reference_shear_identity_checks.json").read_text())
        cos = pd.read_csv(ID / "les_reference_identity_cosine_reaudit.csv")
        summ = pd.read_csv(ID / "les_reference_identity_cosine_reaudit_summary.csv")
        self.assertEqual(len(cos), 2520)
        self.assertTrue(c["all_summary_fail_equal_abs_criterion"])
        self.assertEqual(c["cosine_new_pass"] + c["cosine_new_fail"], 2520)
        for _, row in summ.iterrows():
            q = cos[cos.comparison == row.comparison]
            self.assertEqual(len(q), int(row.n))
            self.assertEqual(int(q["pass_abs1e-8"].sum()), int(row.new_pass_abs1e8_count))
            self.assertTrue(((q.abs_diff < 1e-8) == q["pass_abs1e-8"]).all())
            self.assertEqual(int(row.new_pass_abs1e8_count) + int(row.new_fail_abs1e8_count), int(row.n))
        self.assertEqual(c["cosine_summary_fail_total"], 163)
        self.assertEqual(c["cosine_old_pass_strict"], 1335)
        self.assertTrue(c["rmse_pass_strict_unchanged"])
        self.assertEqual(c["rmse_pass_count"] + c["rmse_fail_count"], c["rmse_n"])
        self.assertEqual(c["rmse_fail_count"], c["rmse_fail_summary_total"])
        self.assertEqual(c["shear_fail_abs1e8"], 0)
        self.assertEqual(c["shear_y0_fail_abs1e8"], 0)
        self.assertEqual(c["shear_firstframe_fail_abs1e8"], 3)
        self.assertEqual(c["shear_y0_firstframe_fail_abs1e8"], 3)
        self.assertFalse(c["b_formal_has_acc_sh_y0"])
        self.assertTrue(all("acc_sh_y0" not in ks for ks in c["b_perhour_keys"].values()))
        self.assertIn("round3", c["acc_sh_y0_source"])
        self.assertTrue(all(c["arrays_equal_b_vs_round3"].values()))
        for name in ("les_reference_shear_identity_hourly.csv",
                     "les_reference_shear_identity_firstframe.csv"):
            q = pd.read_csv(ID / name)
            self.assertIn("source", q.columns)
            self.assertTrue(q.source.notna().all())
            y0 = q[q.kind.str.contains("y0")]
            self.assertTrue(y0.source.str.contains("round3_test_perhour").all())


if __name__ == "__main__":
    unittest.main()
