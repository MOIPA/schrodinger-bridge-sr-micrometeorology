"""Read-only checks for the Phase 10 v2 PBLH/HFX source-chain audit."""

from __future__ import annotations

import importlib.util
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/phase10/v2_pbl_source_20270101T034003Z"
MOD_PATH = ROOT / "scripts/outline/152_phase10_v2_pbl_source_audit.py"

spec = importlib.util.spec_from_file_location("v2_pbl_source_audit_152", MOD_PATH)
audit = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(audit)


class TestPblSourceOutputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hourly = pd.read_csv(RUN / "v2_pbl_source_recompute_12h.csv")
        cls.checks = json.loads(
            (RUN / "v2_pbl_source_checks.json").read_text()
        )["checks"]
        cls.foot = pd.read_csv(RUN / "v2_pbl_source_regrid_footprint.csv")
        cls.avail = pd.read_csv(RUN / "v2_pbl_source_variable_availability_summary.csv")
        cls.avail_time = pd.read_csv(
            RUN / "v2_pbl_source_variable_availability_by_time.csv"
        )
        cls.selected = pd.read_csv(RUN / "v2_pbl_source_selected_hours.csv")

    def test_selection_has_12_utc_times(self):
        self.assertEqual(len(self.selected), 12)
        self.assertEqual(self.selected["utc"].nunique(), 12)
        self.assertEqual(
            self.selected["utc"].tolist()[0], "2020-07-04 00:00:00"
        )
        self.assertEqual(self.selected["selection_reason"].value_counts().to_dict(),
                         {"fold_first_day": 8, "tail_fixed": 4})
        self.assertEqual(self.selected["fold"].tolist(),
                         [1, 1, 2, 2, 3, 3, 4, 4, 4, 4, 4, 4])

    def test_24_domain_hour_rows_and_wrf_records(self):
        self.assertEqual(len(self.hourly), 24)
        self.assertEqual(self.hourly["domain"].value_counts().to_dict(),
                         {"d01": 12, "d02": 12})
        self.assertEqual(self.hourly["utc"].nunique(), 12)
        self.assertEqual(self.hourly["n_records"].unique().tolist(), [24])
        self.assertListEqual(self.hourly.loc[self.hourly["domain"] == "d01",
                                               "record_index"].tolist(),
                             [0, 12] * 6)
        self.assertTrue(self.hourly["record_matches_calendar_hour"].all())
        self.assertEqual(self.hourly["times_min"].min(), "2020-07-04 00:00:00")
        self.assertEqual(self.hourly["times_max"].max(), "2020-07-31 23:00:00")

    def test_valid_counts_and_archive_denominator(self):
        self.assertTrue((self.hourly["n_valid"] == 11880).all())
        self.assertTrue((self.hourly["n_mask_true"] == 11880).all())
        self.assertTrue((self.hourly["n_missing"] == 0).all())
        self.assertTrue((self.hourly["archive_n"] == 11880).all())
        self.assertTrue(np.allclose(self.hourly["archive_coverage"], 1.0))
        self.assertTrue(self.checks["all_n_valid_11880"])
        self.assertTrue(self.checks["all_nMissing_0"])
        self.assertTrue(self.checks["all_coverage_1"])

    def test_source_to_npz_is_bit_exact(self):
        for col in ("src_vs_npz_PBLH_max_abs",
                    "src_vs_npz_HFX_max_abs",
                    "src_vs_npz_UST_max_abs"):
            self.assertTrue((self.hourly[col] == 0.0).all(), col)
        self.assertTrue(self.checks["all_src_vs_npz_exact"])

    def test_recomputation_differences_are_float_roundoff(self):
        self.assertLess(self.checks["max_abs_diff_PBLH"], 3e-5)
        self.assertLess(self.checks["max_abs_diff_HFX"], 5e-6)
        self.assertLess(self.checks["max_rel_diff_PBLH"], 1e-7)
        self.assertLess(self.checks["max_rel_diff_HFX"], 3e-7)
        self.assertLess(self.checks["max_abs_diff_native32_PBLH"], 1e-12)
        self.assertLess(self.checks["max_abs_diff_native32_HFX"], 1e-12)
        self.assertTrue(self.checks["float64_weight_path_all_within_1e-4"])
        self.assertTrue(self.checks["native_float32_path_all_within_1e-12"])

    def test_footprint_is_four_point_2x2(self):
        f = self.foot.set_index("domain")
        self.assertEqual(f.loc["d01", "source_shape"], "[150, 180]")
        self.assertEqual(f.loc["d02", "source_shape"], "[120, 150]")
        self.assertEqual(int(f.loc["d01", "n_unique_source_indices"]), 36)
        self.assertEqual(int(f.loc["d02", "n_unique_source_indices"]), 208)
        self.assertEqual(
            f.loc["d01", ["count_one", "count_two", "count_four"]].tolist(),
            [13, 677, 11190],
        )
        self.assertEqual(
            f.loc["d02", ["count_one", "count_two", "count_four"]].tolist(),
            [115, 2054, 9711],
        )
        self.assertTrue(f["all_quads_2x2"].all())
        self.assertTrue(f["valid_mask_all_true"].all())
        self.assertTrue((f["n_duplicate_indices_per_dest"] == 0).all())
        self.assertTrue((f["weight_sum_max_abs_err"] < 1e-7).all())
        self.assertLess(f["weight_sum_max_abs_err"].max(), 6e-8)

    def test_header_variables_available_without_fill_attributes(self):
        self.assertEqual(len(self.avail), 26)
        self.assertEqual(self.avail["variable"].nunique(), 13)
        self.assertTrue((self.avail["n_time_checked"] == 12).all())
        self.assertTrue((self.avail["n_masked_total"] == 0).all())
        self.assertTrue((self.avail["n_nonfinite_total"] == 0).all())
        self.assertTrue((self.avail["n_default_fill_total"] == 0).all())
        self.assertTrue(self.checks["all_13_header_variables_present_both_domains_all_12_times"])
        self.assertTrue(self.checks["all_units_equal_between_domains"])
        self.assertEqual(self.checks["variables_missing_any_time"], [])
        for field in ("has__FillValue", "has_missing_value", "has_valid_range",
                      "has_scale_factor", "has_add_offset"):
            self.assertFalse(self.avail[field].astype(bool).any(), field)
        self.assertFalse(self.checks["any_fill_or_scale_attrs"])
        self.assertEqual(len(self.avail_time), 2 * 12 * 13)

    def test_archived_statistic_is_a_median_not_a_mean(self):
        rng = self.checks
        self.assertLess(rng["min_mean_minus_median_PBLH"], -20)
        self.assertGreater(rng["max_mean_minus_median_PBLH"], 20)
        self.assertLess(rng["min_mean_minus_median_HFX"], -2)
        self.assertGreater(rng["max_mean_minus_median_HFX"], 8)

    def test_declared_boolean_checks_all_true(self):
        boolean_checks = {
            "all_hour_rows_have_both_archive_and_recompute",
            "no_missing_files",
            "all_times_selected_exactly_one_record",
            "all_record_index_matches_calendar_hour",
            "all_n_valid_11880",
            "all_nMissing_0",
            "all_coverage_1",
            "all_archive_n_11880",
            "float64_weight_path_all_within_1e-4",
            "native_float32_path_all_within_1e-12",
            "all_src_finite",
            "all_src_vs_npz_exact",
            "all_13_header_variables_present_both_domains_all_12_times",
            "all_units_equal_between_domains",
        }
        for key in boolean_checks:
            self.assertTrue(self.checks[key], key)
        self.assertEqual(self.checks["nonzero_auto_mask_total"], 0)
        self.assertEqual(self.checks["nonzero_nonfinite_total"], 0)
        self.assertEqual(self.checks["nonzero_default_fill_total"], 0)


class TestSliceCounter(unittest.TestCase):
    class FakeVar:
        def __init__(self, arr):
            self.arr = arr
            self.dtype = arr.dtype

        def __getitem__(self, record):
            return self.arr

    def test_finite_default_fill_sentinel_is_counted_even_if_unmasked(self):
        fill = np.float32(audit.default_fillvals["f4"])
        arr = np.array([1.0, float(fill), np.nan], dtype=np.float32)
        result = audit.audit_slice(self.FakeVar(arr), 0)
        self.assertEqual(result["n_values"], 3)
        self.assertEqual(result["n_default_fill"], 1)
        self.assertEqual(result["n_nonfinite"], 1)
        self.assertEqual(result["n_masked"], 0)

    def test_masked_slice_reports_mask_count(self):
        arr = np.ma.array([1.0, 2.0, 3.0], mask=[False, True, False], dtype=np.float32)
        result = audit.audit_slice(self.FakeVar(arr), 0)
        self.assertEqual(result["n_masked"], 1)
        self.assertEqual(result["n_default_fill"], 0)


if __name__ == "__main__":
    unittest.main()
