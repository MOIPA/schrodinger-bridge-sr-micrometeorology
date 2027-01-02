"""Checks for the Phase 10 round-38 (V3) archived shear diagnostics."""

from __future__ import annotations

import importlib.util
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/phase10/v3_diagnostics_20270102T052429Z"
MOD_PATH = ROOT / "scripts/outline/161_phase10_v3_diagnostics.py"

spec = importlib.util.spec_from_file_location("v3_diagnostics_161", MOD_PATH)
v3 = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(v3)


class TestV3DiagnosticsOutput(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary = json.loads((RUN / "v3_summary.json").read_text())
        cls.checks = json.loads((RUN / "v3_checks.json").read_text())
        cls.m = pd.read_csv(RUN / "v3_shear_metrics.csv")
        cls.q = pd.read_csv(RUN / "v3_quadrants.csv")
        cls.t = pd.read_csv(RUN / "v3_quadrant_transitions.csv")
        cls.tie = pd.read_csv(RUN / "v3_threshold_ties_neutral.csv")
        cls.dec = pd.read_csv(RUN / "v3_shear_decomp_summary.csv")
        cls.dec_hourly = pd.read_csv(RUN / "v3_shear_decomp_hourly.csv")

    def test_all_declared_checks_pass(self):
        self.assertEqual(len(self.checks), 21)
        self.assertTrue(all(bool(v) for v in self.checks.values()))
        self.assertTrue(self.summary["checks"]["all_checks_pass"])

    def test_scope_coverage(self):
        by_scope = self.m.groupby("scope")["scope_key"].nunique().to_dict()
        self.assertEqual(by_scope["all"], 1)
        self.assertEqual(by_scope["fold"], 4)
        self.assertEqual(by_scope["day"], 28)
        self.assertEqual(by_scope["window48"], 27)
        self.assertEqual(by_scope["drop_last2"], 1)
        w = self.m[self.m["scope"] == "window48"].drop_duplicates("scope_key")
        self.assertEqual(int(w["cross_fold"].sum()), 3)
        self.assertEqual(set(w.loc[w["cross_fold"], "scope_key"]),
                         {"2020-07-10", "2020-07-17", "2020-07-24"})

    def test_all_period_bands(self):
        x = self.m[(self.m["scope"] == "all") & (self.m["family"] == "band")]
        self.assertEqual(x["member"].tolist(), ["30-500", "70-500", "100-500", "200-500"])
        got = x.set_index("member")["delta_g_pp"].to_dict()
        for band, expected in {
            "30-500": 4.047770,
            "70-500": 1.680665,
            "100-500": 1.101000,
            "200-500": 0.171554,
        }.items():
            self.assertAlmostEqual(got[band], expected, places=5)
        self.assertAlmostEqual(
            x.set_index("member").loc["30-500", "g_old_pct"], 15.498713, places=5
        )
        self.assertAlmostEqual(
            x.set_index("member").loc["30-500", "g_new_pct"], 19.546483, places=5
        )
        self.assertAlmostEqual(
            x.set_index("member").loc["30-500", "rel_rmse_change_pct"], -4.790187, places=5
        )

    def test_seven_pairs_exclude_10_to_30(self):
        p = self.m[(self.m["scope"] == "all") & (self.m["family"] == "pair")]
        self.assertEqual(p["member"].tolist(), v3.PAIRS)
        self.assertEqual(len(p), 7)
        self.assertNotIn("10-30", p["member"].tolist())
        self.assertTrue((p["n_pairs"] == 1).all())
        self.assertTrue((p["n_hours"] == 672).all())
        self.assertTrue((p["n_obs"] == 672 * 11880).all())

    def test_fold_main_band_and_heterogeneity(self):
        f = self.m[(self.m["scope"] == "fold") & (self.m["family"] == "band")
                   & (self.m["member"] == "30-500")].sort_values("scope_key")
        self.assertEqual(f["g_old_pct"].round(3).tolist(),
                         [23.767, 18.278, 13.351, 9.343])
        self.assertEqual(f["g_new_pct"].round(3).tolist(),
                         [28.514, 22.987, 18.330, 11.721])
        self.assertEqual(f["delta_g_pp"].round(3).tolist(),
                         [4.747, 4.710, 4.979, 2.378])
        for band, neg_count in {"70-500": 3, "100-500": 4, "200-500": 8}.items():
            d = self.m[(self.m["scope"] == "day") & (self.m["family"] == "band")
                       & (self.m["member"] == band)]["delta_g_pp"]
            self.assertEqual(int((d < 0).sum()), neg_count)
        d = self.m[(self.m["scope"] == "day") & (self.m["family"] == "band")
                   & (self.m["member"] == "30-500")]["delta_g_pp"]
        self.assertEqual(int((d < 0).sum()), 0)
        self.assertAlmostEqual(float(d.min()), 0.351, places=3)
        self.assertAlmostEqual(float(d.max()), 9.642, places=3)

    def test_quadrants_and_transitions(self):
        self.assertEqual(len(self.q), 6)
        self.assertTrue((self.q["n_eligible"] == 4704).all())
        self.assertTrue((self.q[list(v3.QUADRANT_STATES)].sum(axis=1) == 4704).all())
        for th in (0, 1, 5):
            z = self.q[self.q["threshold_pct"] == th].set_index("model")
            self.assertEqual(int(z.loc["old", "both"]), {0: 4051, 1: 4010, 5: 3815}[th])
            self.assertEqual(int(z.loc["new", "both"]), {0: 4142, 1: 4113, 5: 3959}[th])
            self.assertEqual(int(z.loc["new", "wind_only"]), {0: 312, 1: 328, 5: 393}[th])
            self.assertTrue((self.t[self.t["threshold_pct"] == th]["count"].sum() == 4704))
        for col in ("n_tie_wind_bottom", "n_tie_wind_top", "n_tie_shear"):
            self.assertTrue((self.tie[col] == 0).all())
        # threshold 0: common both 3969; enter 173; exit 82.
        z0 = self.t[self.t["threshold_pct"] == 0]
        common = int(z0[(z0["from_state"] == "both") & (z0["to_state"] == "both")]["count"].iloc[0])
        self.assertEqual(common, 3969)
        self.assertEqual(int(self.q.loc[(self.q["threshold_pct"] == 0)
                                        & (self.q["model"] == "old"), "both"].iloc[0]) - common, 82)
        self.assertEqual(int(self.q.loc[(self.q["threshold_pct"] == 0)
                                        & (self.q["model"] == "new"), "both"].iloc[0]) - common, 173)

    def test_decomposition_identity_and_sign(self):
        self.assertEqual(len(self.dec), 3)
        self.assertEqual(len(self.dec_hourly), 4704)
        self.assertTrue((self.dec_hourly["b0_align"] >= 0).all())
        self.assertTrue((self.dec_hourly["old_align"] >= 0).all())
        self.assertTrue((self.dec_hourly["new_align"] >= 0).all())
        for k in ("b0", "old", "new"):
            d = self.dec_hourly
            self.assertTrue(np.allclose(
                d[k + "_vec"], d[k + "_amp"] + d[k + "_align"], rtol=0, atol=1e-12
            ))
        old = self.dec.set_index("reference").loc["old"]
        new = self.dec.set_index("reference").loc["new"]
        self.assertAlmostEqual(float(old["vec_sse"] - new["vec_sse"]), 210.295222, places=5)
        self.assertGreaterEqual(float(old["align_sse"]), float(new["align_sse"]))
        self.assertAlmostEqual(float(self.dec["closure_abs_max"].max()), 2.220446e-16, places=18)

    def test_independent_pooled_recompute(self):
        """Recompute the headline 30-500 m G from the four old/new accumulators."""
        for name, run, pattern in (
            ("old", "round3_20261231T115816Z", "p4_27to1_reg_p10r2_fold{}_perhour.npz"),
            ("new", "v2_shear_run_20270101T101755Z", "p4_v2shear27to1_fold{}_perhour.npz"),
        ):
            sse = 0.0
            nsse = 0.0
            n = 0
            for f in (1, 2, 3, 4):
                with np.load(ROOT / "results/phase10" / run / f"fold{f}/test" /
                             pattern.format(f)) as z:
                    # The 30-500 m "band" in v3_shear_metrics is a shear metric:
                    # acc_sh index 1 is 30-50 m (10-30 m is index 0, excluded).
                    sse += z["acc_sh"][:, 1:8, 0, 1].sum()
                    nsse += z["acc_sh"][:, 1:8, 0, 0].sum()
                    n += z["acc_sh_y0"][:, 1:8, 0, 1].sum()
            g = 100.0 * (1.0 - np.sqrt(sse / nsse) / np.sqrt(n / nsse))
            row = self.m[(self.m["scope"] == "all") & (self.m["family"] == "band")
                         & (self.m["member"] == "30-500")].iloc[0]
            self.assertAlmostEqual(g, float(row["g_" + name + "_pct"]), places=10)
            self.assertAlmostEqual(np.sqrt(sse / nsse),
                                   float(row["rmse_" + name]), places=12)


class TestMetricArithmetic(unittest.TestCase):
    def test_row_metric(self):
        # one hour, eight levels (use only 1:9 in the real call), one stratum
        acc = np.zeros((1, 11, 1, 6), dtype=np.float64)
        acc[:, :, :, 0] = 10
        acc[:, :, :, 1] = np.arange(11)[None, :, None]
        b0 = acc.copy()
        b0[:, :, :, 1] = 16.0
        arrs = {"old_sh": acc, "new_sh": acc, "old_sh0": b0,
                "old_agl": acc, "new_agl": acc, "old_agl0": b0}
        mask = np.array([True])
        got = v3._row_metric(mask, (1, 2), arrs)
        # n_obs is 10 per pair => 20; sum e2 is 1+2=3 (old/new identical).
        self.assertEqual(got["n_obs"], 20)
        self.assertAlmostEqual(got["rmse_old"], np.sqrt(3 / 20), places=15)
        self.assertAlmostEqual(got["rmse_b0"], np.sqrt(32 / 20), places=15)
        self.assertEqual(got["delta_g_pp"], 0.0)

    def test_states_map(self):
        # state = 2*both_wind + shear is only an internal encoding.
        self.assertEqual(v3.QUADRANT_STATES, ("neither", "shear_only", "wind_only", "both"))


if __name__ == "__main__":
    unittest.main()
