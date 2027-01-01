"""Read-only checks for the Phase 10 mainline time-continuity audit outputs."""

from __future__ import annotations

import importlib.util
import json
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MOD_PATH = ROOT / "scripts/outline/150_phase10_time_continuity_audit.py"
RUN = ROOT / "results/phase10/time_continuity_20270101T021527Z"

spec = importlib.util.spec_from_file_location("time_continuity_audit_150", MOD_PATH)
audit = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(audit)


class TestTimeContinuityOutput(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary = json.loads((RUN / "time_continuity_summary.json").read_text())
        cls.hourly = pd.read_csv(RUN / "time_continuity_hourly.csv")
        cls.folds = pd.read_csv(RUN / "time_continuity_test_folds.csv")
        cls.transitions = pd.read_csv(RUN / "time_continuity_transitions.csv")

    def test_744_hours_and_no_gap_or_duplicate(self):
        h = self.hourly
        self.assertEqual(len(h), 744)
        self.assertTrue(h["hour_index"].equals(pd.Series(range(744))))
        self.assertTrue(h["utc"].is_unique)
        for d in ("d01", "d02", "d04"):
            self.assertTrue(h[f"{d}_present"].all())
            self.assertEqual(int(h[f"{d}_it"].isna().sum()), 0)
        self.assertEqual(self.summary["counts"]["time_gap_hours"], 0)
        self.assertEqual(self.summary["counts"]["duplicate_hours"], 0)
        for d in ("d01", "d02"):
            self.assertTrue(h[f"{d}_n_records_this_hour"].eq(1).all())
        self.assertTrue(h["d04_n_records_this_hour"].eq(6).all())
        self.assertTrue(h["d04_minute_pattern"].eq("0,10,20,30,40,50").all())
        self.assertTrue(h["d04_n_selected_minute0"].eq(1).all())

    def test_clock_resets_are_six_and_aligned_across_domains(self):
        h = self.hourly
        idx = h.index[h["d01_clock_reset"]].tolist()
        self.assertEqual(idx, [120, 240, 360, 480, 600, 672])
        for d in ("d01", "d02", "d04"):
            self.assertTrue(h.loc[idx, f"{d}_clock_reset"].all())
            self.assertTrue(h.loc[idx, f"{d}_it_decrease"].all())
            self.assertTrue(h.loc[idx, f"{d}_xtime_decrease"].all())
            self.assertEqual(int(h[f"{d}_clock_reset"].sum()), 6)
        self.assertEqual(
            self.summary["counts"]["start_date_change_hours"], 11
        )
        self.assertEqual(
            self.summary["counts"]["start_date_change_without_clock_reset"], 6
        )
        self.assertEqual(
            self.summary["counts"]["start_date_change_with_clock_reset"], 5
        )

    def test_sim_start_segments_and_xtime_float_tolerance(self):
        h = self.hourly
        self.assertEqual(h["segment"].nunique(), 7)
        self.assertEqual(h["segment"].value_counts().sort_index().tolist(),
                         [120, 120, 120, 120, 120, 72, 72])
        self.assertEqual(self.summary["counts"]["n_segments_sim_start"], 7)
        self.assertTrue((h["d01_sim_start"] == h["d02_sim_start"]).all())
        self.assertTrue((h["d01_sim_start"] == h["d04_sim_start"]).all())
        self.assertTrue((h["d01_xtime"] == h["d02_xtime"]).all())
        diff = (h["d04_xtime"] - h["d01_xtime"]).abs()
        self.assertAlmostEqual(float(diff.max()), 0.0498046875, places=12)
        self.assertEqual(int((diff > 0).sum()), 212)
        self.assertTrue((diff <= 0.1).all())
        self.assertEqual(int(h["d04_xtime_decrease"].sum()), 6)

    def test_test_folds_and_segment_coverage(self):
        f = self.folds.set_index("fold")
        self.assertEqual(f["n_test_hours"].tolist(), [168, 168, 168, 168])
        self.assertEqual(f["n_clock_reset_boundaries"].tolist(), [1, 2, 1, 2])
        self.assertEqual(f["n_segments_covered"].tolist(), [2, 2, 2, 3])
        self.assertEqual(f.loc[1, "test_start"], "2020-07-04 00:00")
        self.assertEqual(f.loc[1, "test_end"], "2020-07-10 23:00")
        self.assertEqual(int(self.hourly["test_fold"].notna().sum()), 672)
        self.assertEqual(self.hourly["test_fold"].value_counts().sort_index().tolist(),
                         [168, 168, 168, 168])

    def test_all_declared_checks_pass_and_transition_categories(self):
        self.assertTrue(all(self.summary["checks"].values()))
        self.assertEqual(self.summary["event_categories"],
                         {"clock_reset_with_sim_start_change": 18,
                          "start_date_change_only": 18})
        self.assertEqual(len(self.transitions), 36)
        self.assertEqual(self.transitions["domain"].nunique(), 3)
        self.assertTrue((self.transitions["domain"].value_counts() == 12).all())

    def test_coverage_pure_helper_flags_a_missing_hour(self):
        times = pd.date_range("2020-07-01", periods=744, freq="h")
        got = audit.coverage(times.delete(5), "d01")
        self.assertEqual(got["n_missing"], 1)
        self.assertEqual(got["n_duplicate"], 0)
        self.assertFalse(got["all_expected"])


if __name__ == "__main__":
    unittest.main()
