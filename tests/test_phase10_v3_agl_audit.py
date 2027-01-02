"""Tests for the round-41 V3-B1 vertical-interpolation coefficient audit (164)."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/phase10/v3_agl_audit_20270102T065927Z"


class TestV3AGLAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.checks = json.loads((RUN / "v3_agl_checks.json").read_text())
        cls.summary = json.loads((RUN / "v3_agl_audit_summary.json").read_text())
        cls.synth = json.loads((RUN / "v3_agl_synthetic_logz.json").read_text())
        cls.h = pd.read_csv(RUN / "v3_agl_heights.csv")
        cls.cmp = pd.read_csv(RUN / "v3_agl_gradient_comparisons.csv")
        cls.t = pd.read_csv(RUN / "v3_agl_dynamic_times.csv")
        cls.hd = pd.read_csv(RUN / "v3_agl_dynamic_heights.csv")
        cls.byfold = pd.read_csv(RUN / "v3_agl_by_fold.csv")

    def test_checks_all_pass(self):
        self.assertEqual(len(self.checks), 27)
        self.assertTrue(all(bool(v) for v in self.checks.values()))
        self.assertTrue(self.summary["all_checks_pass"])

    def test_static_counts_and_requested_heights(self):
        self.assertEqual(len(self.h), 11)
        self.assertEqual(int(self.h["is_requested_30_500"].sum()), 8)
        self.assertEqual(int(self.h["n_columns"].iloc[0]), 11880)
        for n in self.h["n_obs_valid_all_hours"]:
            self.assertEqual(int(n), 672 * 11880)

    def test_weights_are_normalised(self):
        self.assertTrue((self.h["weight_sum_max_abs_err"].to_numpy() <= 1e-12).all())
        self.assertTrue((self.h["n_weight_sum_err_gt_1e_12"] == 0).all())

    def test_low_three_heights_share_support(self):
        low = self.h[self.h.height_m.isin([30, 50, 70])]
        self.assertEqual(low["idx_values"].tolist(), ["0:11880"] * 3)
        self.assertTrue((low["support_size_values"] == "2:11880").all())
        self.assertTrue((low["n_idx_minus1_below_first"] == 0).all())
        self.assertTrue((low["n_idx_minus3_no_solution"] == 0).all())

    def test_low_pair_gradient_is_proportional(self):
        x = self.cmp.iloc[0]
        self.assertEqual(x["lower_pair"], "30-50")
        self.assertEqual(x["upper_pair"], "50-70")
        self.assertEqual(int(x["n_same_support"]), 11880)
        self.assertLess(float(x["resid_max"]), 2e-16)
        self.assertEqual(int(x["n_resid_lt_1e_6"]), 11880)
        self.assertEqual(int(x["n_zero_denom_either"]), 0)
        self.assertAlmostEqual(float(x["ratio_median"]), 1.5181807, places=6)

    def test_theory_ratio_and_max_relative_deviation(self):
        theory = np.log(50.0 / 30.0) / np.log(70.0 / 50.0)
        self.assertAlmostEqual(float(self.summary["theory_ratio"]), theory, places=14)
        self.assertLess(float(self.cmp.iloc[0]["max_abs_ratio_minus_theory"]), 2e-7)

    def test_higher_pairs_are_not_one_dimensional(self):
        rest = self.cmp.iloc[1:]
        self.assertTrue((rest["n_same_support"] == 0).all())
        self.assertTrue((rest["n_resid_lt_1e_6"] == 0).all())

    def test_synthetic_below_first_weight_is_complementary(self):
        self.assertEqual(self.synth["idx"], -1)
        self.assertTrue(self.synth["w_is_complement"])
        self.assertGreater(abs(self.synth["value_logz"] - self.synth["truth_logz"]), 0.5)
        self.assertLess(self.synth["at_10_abs_err"], 1e-7)
        self.assertLess(self.synth["at_z0_abs_err"], 1e-7)
        self.assertAlmostEqual(self.synth["at_49_99_value"], np.log(10.0), places=2)

    def test_dynamic_times_are_complete_and_finite(self):
        self.assertEqual(len(self.t), 12)
        self.assertTrue(self.t["times_match"].all())
        self.assertTrue((self.t["n_nan"] == 0).all())
        self.assertTrue((self.t["n_masked"] == 0).all())
        self.assertFalse(self.t["has_fill_attr"].any())
        self.assertTrue((self.t["dynamic_ratio_columns"] == 11880).all())
        self.assertTrue((self.t["same_bracket_30_50_70_n"] == 11880).all())

    def test_dynamic_index_change_is_concentrated_at_500m(self):
        self.assertEqual(len(self.hd), 12 * 8)
        changed = self.hd.groupby("height_m")["n_idx_changed"].sum()
        self.assertTrue((changed.drop(500) == 0).all())
        self.assertGreater(int(changed.loc[500]), 0)
        self.assertTrue((self.hd[self.hd.height_m == 500]["idx_static_mode"] == 9).all())
        self.assertTrue((self.hd[self.hd.height_m == 500]["idx_dynamic_mode"] == 8).all())
        self.assertEqual(int(self.t["n_idx_changed_8"].sum()), int(changed.sum()))

    def test_dynamic_heights_are_lower_than_static(self):
        self.assertTrue((self.t["z_diff_mean_23"] > 0).all())
        self.assertTrue((self.t["z_diff_absmax_23"] > self.t["z_diff_mean_23"]).all())

    def test_by_fold_summary_matches_totals(self):
        self.assertEqual(len(self.byfold), 4 * 11)
        self.assertTrue(self.byfold["old_new_counts_equal"].all())
        self.assertTrue((self.byfold["n_hours"] == 168).all())
        for f in (1, 2, 3, 4):
            x = self.byfold[self.byfold.fold == f]
            self.assertEqual(int(x["n_obs_valid_old"].sum()), 11 * 168 * 11880)
        self.assertTrue((self.byfold["n_obs_valid_old"] ==
                         self.h.set_index("height_m").loc[
                             self.byfold["height_m"], "n_obs_valid_all_hours"].to_numpy() / 4).all())


if __name__ == "__main__":
    unittest.main()
