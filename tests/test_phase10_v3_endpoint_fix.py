"""Tests for phase-10 round-40 B0 endpoint-source correction (CPU only)."""

from __future__ import annotations

import importlib.util
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/phase10/v3_endpoint_fix_20270102T063748Z"
RUN39 = ROOT / "results/phase10/v3_endpoint_20270102T054800Z"
MOD_PATH = ROOT / "scripts/outline/163_phase10_v3_endpoint_fix.py"
spec = importlib.util.spec_from_file_location("v3_endpoint_fix_163", MOD_PATH)
ep = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(ep)


class TestRound40FixedOutputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.checks = json.loads((RUN / "v3_endpoint_checks.json").read_text())
        cls.indep = json.loads(
            (RUN / "v3_endpoint_fix_independent_checks.json").read_text())
        cls.hourly = pd.read_csv(RUN / "v3_endpoint_hourly.csv")
        cls.scopes = pd.read_csv(RUN / "v3_endpoint_scopes.csv")
        cls.qual = pd.read_csv(RUN / "v3_endpoint_common_qualification.csv")
        cls.strict = pd.read_csv(RUN / "v3_endpoint_strict_categories.csv")
        cls.cos = pd.read_csv(RUN / "v3_endpoint_cos_summary.csv")
        cls.v2 = pd.read_csv(RUN / "v3_endpoint_v2_denominator.csv")

    def test_checks_rows_and_independent_validation(self):
        self.assertEqual(len(self.checks), 39)
        self.assertTrue(all(bool(v) for v in self.checks.values()))
        self.assertEqual(len(self.hourly), 4704)
        self.assertEqual(len(self.scopes), 77)
        self.assertEqual(self.hourly["n_obs"].sum(), 672 * 7 * 11880)
        self.assertEqual(self.indep["n_hourly_rows_checked"], 4704)
        self.assertEqual(self.indep["n_scope_rows_checked"], 77)
        self.assertEqual(self.indep["n_cos_scopes_checked"], 7)
        self.assertTrue(self.indep["all_pass"])
        self.assertEqual(max(self.indep["row_max_abs_diff"].values()), 0.0)
        self.assertEqual(self.indep["cos_max_abs_diff"], 0.0)
        self.assertLess(max(self.indep["scope_max_abs_diff"].values()), 1e-10)

    def test_correct_b0_uses_acc_y0_not_acc_agl(self):
        x = self.scopes[(self.scopes.scope == "all") &
                        (self.scopes.member == "30-500")].iloc[0]
        self.assertAlmostEqual(x.b0_vec_mse, 3149.550981, places=4)
        self.assertAlmostEqual(x.b0_amplitude, 168.752722, places=4)
        self.assertAlmostEqual(x.b0_alignment, 2980.798260, places=4)
        # The round-39 wrong B0 input happened to coincide with the old model
        # amplitude; this is the signature that round 40 must not reproduce.
        self.assertAlmostEqual(x.old_amplitude, 62.661170, places=4)
        self.assertNotAlmostEqual(x.b0_amplitude, x.old_amplitude, places=2)
        self.assertTrue(bool(self.checks["b0_round39_wrong_source_detected"]))

    def test_corrected_b0_cos_and_qualification_counts(self):
        c = self.cos[self.cos.scope == "all"].iloc[0]
        self.assertAlmostEqual(c.b0_cos_min, 0.223723, places=5)
        self.assertAlmostEqual(c.b0_cos_max, 0.999304, places=5)
        self.assertEqual(int(c.b0_n_zero_denominator), 0)
        self.assertEqual(int(c.b0_n_cos_below_minus1), 0)
        self.assertEqual(int(c.b0_n_cos_above_plus1), 0)
        q = self.qual[(self.qual.scope == "all") &
                      (self.qual.threshold_pct == 0)].iloc[0]
        # Rates unchanged by the B0 fix: only the B0 inputs were wrong.
        self.assertEqual(int(q.n_common_endpoint_qual), 4444)
        self.assertEqual(int(q.common_joint_old), 4015)
        self.assertEqual(int(q.common_joint_new), 4138)
        self.assertEqual(int(q.common_strict_reversal_old), 429)
        self.assertEqual(int(q.common_strict_reversal_new), 306)

    def test_new_columns_are_n_normalised_and_units(self):
        h = self.hourly
        n = h["n_obs"].to_numpy(dtype=float)
        for key in ("b0", "old", "new"):
            np.testing.assert_allclose(
                h[f"{key}_rms_lower"], h[f"{key}_r_lower"] / np.sqrt(n),
                rtol=0, atol=1e-14)
            np.testing.assert_allclose(
                h[f"{key}_vec_mse_per_point"], h[f"{key}_vec_mse"] / n,
                rtol=0, atol=1e-12)
            np.testing.assert_allclose(
                h[f"{key}_amplitude_per_point"], h[f"{key}_amplitude"] / n,
                rtol=0, atol=1e-12)
        for c in [c for c in h if c.startswith("row_check")]:
            self.assertTrue(bool(h[c].all()), c)

    def test_old_new_columns_equal_round39(self):
        prev = pd.read_csv(RUN39 / "v3_endpoint_hourly.csv")
        for key in ("old", "new"):
            for col in ("r_lower", "r_upper", "vec_mse", "amplitude",
                        "alignment", "cos_uncentered"):
                np.testing.assert_allclose(
                    self.hourly[f"{key}_{col}"], prev[f"{key}_{col}"],
                    rtol=0, atol=1e-12)
        # The corrected B0 is deliberately different from the withdrawn round-39 B0.
        self.assertGreater(
            float(np.nanmax(np.abs(self.hourly["b0_cos_uncentered"] -
                                    prev["b0_cos_uncentered"]))), 0.3)

    def test_v2_denominator_reconciliation_unchanged(self):
        self.assertEqual(len(self.v2), 4)
        self.assertTrue(bool(self.v2.shared_denominator_old_new_b0.all()))
        self.assertLess(float(self.v2.max_abs_rmse_diff.max()), 5e-7)


class TestRound40B0IntegrationSynthetic(unittest.TestCase):
    """Synthetic integration test: B0 must track acc_y0, not model acc_agl."""

    @staticmethod
    def make_inputs(model_scale: float = 1.0):
        n = 672
        hours = pd.date_range("2020-07-04", periods=n, freq="h").strftime(
            "%Y-%m-%dT%H:%M:%S").to_numpy()
        agl = np.zeros((n, 11, 11, 6), dtype=np.float64)
        agl[:, :, :, 0] = 11880
        agl[:, 1:8, 0, 1] = model_scale
        agl[:, 2:9, 0, 1] = model_scale
        y0 = agl.copy()
        y0[:, 1:8, 0, 1] = 4.0   # sqrt(SSE)=2 for both endpoints
        y0[:, 2:9, 0, 1] = 4.0
        sh = np.zeros((n, 8, 11, 6), dtype=np.float64)
        sh[:, :, :, 0] = 11880
        sh[:, 1:8, 0, 1] = model_scale
        sh_y0 = sh.copy()
        sh_y0[:, 1:8, 0, 1] = 2.0
        old = {"hours": hours, "acc_agl": agl, "acc_y0": y0,
               "acc_sh": sh, "acc_sh_y0": sh_y0}
        new = {k: (v.copy() if isinstance(v, np.ndarray) else v.copy())
               for k, v in old.items()}
        return old, new

    def test_b0_tracks_y0_and_ignores_model_acc_agl(self):
        old, new = self.make_inputs(1.0)
        d1 = ep.build_hourly(old, new)
        # B0 endpoints were 4.0 -> r=2, unlike model endpoint SSE=1.0 -> r=1.
        np.testing.assert_allclose(d1["b0_r_lower"], 2.0)
        np.testing.assert_allclose(d1["old_r_lower"], 1.0)
        old2, new2 = self.make_inputs(9.0)  # change only model inputs
        d2 = ep.build_hourly(old2, new2)
        cols = [c for c in d1 if c.startswith("b0_")]
        pd.testing.assert_frame_equal(d1[cols], d2[cols], check_dtype=False)
        self.assertFalse(np.allclose(d1["old_r_lower"], d2["old_r_lower"]))
        self.assertTrue(((d1["b0_amplitude"] >= 0) &
                         (d1["b0_alignment"] >= 0)).all())


if __name__ == "__main__":
    unittest.main()
