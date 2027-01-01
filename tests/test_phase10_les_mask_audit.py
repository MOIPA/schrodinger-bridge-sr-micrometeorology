"""Unit checks for the read-only Phase 10 mask/fill source-slice audit."""

from __future__ import annotations

import importlib.util
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MOD_PATH = ROOT / "scripts/outline/149_phase10_les_mask_audit.py"
RUN = ROOT / "results/phase10/les_mask_audit_20270101T013845Z"

spec = importlib.util.spec_from_file_location("les_mask_audit_149", MOD_PATH)
audit = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(audit)


class TestSummarizeSlice(unittest.TestCase):
    def test_finite_sentinel_can_escape_isfinite(self):
        # This is the exact failure mode the audit must expose: np.asarray
        # drops the mask, and a finite fill value passes np.isfinite.
        sentinel = 9.969209968386869e36
        a = np.ma.array([1.0, sentinel, np.nan], mask=[False, False, True])
        raw = np.array([1.0, sentinel, np.nan])
        rec = audit.summarize_slice(
            a, raw, {"_FillValue": sentinel},
            default_fill=sentinel,
        )
        self.assertEqual(rec["n_auto_masked"], 1)
        self.assertEqual(rec["n_auto_data_nonfinite"], 1)
        self.assertEqual(rec["n_asarray_nonfinite"], 1)
        self.assertEqual(rec["n_explicit_fill"], 1)
        self.assertEqual(rec["n_default_fill"], 1)
        self.assertFalse(rec["clean"])

    def test_masked_finite_sentinel_is_counted_as_mask_not_nonfinite(self):
        sentinel = 9.969209968386869e36
        a = np.ma.array([1.0, sentinel], mask=[False, True])
        rec = audit.summarize_slice(
            a, np.array([1.0, sentinel]), {"_FillValue": sentinel},
        )
        self.assertEqual(rec["n_auto_masked"], 1)
        self.assertEqual(rec["n_auto_unmasked_nonfinite"], 0)
        self.assertEqual(rec["n_asarray_nonfinite"], 0)
        self.assertFalse(rec["clean"])

    def test_fill_comparison_uses_raw_values_with_scale_offset(self):
        raw = np.array([0, 1, -32767], dtype=np.int16)
        auto = np.ma.array(
            [10.0, 10.01, 10.02],
            mask=[False, False, True],
            dtype=np.float64,
        )
        rec = audit.summarize_slice(
            auto, raw,
            {"_FillValue": -32767, "scale_factor": 0.01, "add_offset": 10.0},
        )
        self.assertTrue(rec["has_scale_offset"])
        self.assertEqual(rec["n_explicit_fill"], 1)
        self.assertEqual(rec["n_auto_masked"], 1)
        self.assertEqual(rec["decoded_min"], 10.0)
        self.assertFalse(rec["clean"])

    def test_valid_range_on_raw(self):
        rec = audit.summarize_slice(
            np.array([0.0, 5.0, 10.0]), np.array([0.0, 5.0, 10.0]),
            {"valid_range": np.array([1.0, 9.0])},
        )
        self.assertEqual(rec["n_outside_valid_range"], 2)
        self.assertTrue(rec["has_valid_range"])
        self.assertFalse(rec["clean"])

    def test_default_fill_is_detected_without_explicit_attr(self):
        sentinel = 9.969209968386869e36
        rec = audit.summarize_slice(
            np.array([1.0, sentinel]), np.array([1.0, sentinel]),
            {}, default_fill=sentinel,
        )
        self.assertEqual(rec["n_default_fill"], 1)
        self.assertEqual(rec["n_explicit_fill"], 0)
        self.assertFalse(rec["clean"])

    def test_clean_slice(self):
        rec = audit.summarize_slice(
            np.array([1.0, 2.0]), np.array([1.0, 2.0]), {},
            default_fill=9.969209968386869e36,
        )
        self.assertTrue(rec["clean"])
        self.assertEqual(rec["n_auto_masked"], 0)

    def test_specs_keep_non_path_variables_out_of_147_scope(self):
        main = audit._slice_specs("main_d04")
        self.assertFalse(any(x[4] for x in main if x[0] in {"U", "V", "U10", "V10"}))
        paired = audit._slice_specs("paired_d04")
        u = next(x for x in paired if x[0] == "U")
        self.assertTrue(u[4])
        self.assertEqual(u[1], (0, slice(None, 40)))
        les = audit._slice_specs("les_100m")
        self.assertTrue(any(x[0] == "U" and x[1] == (0,) for x in les))

    def test_aggregate_clean_flag_requires_all_slices_clean(self):
        import pandas as pd
        df = pd.DataFrame([
            {"status": "ok", "in_147_path": True, "n_total": 2,
             "n_auto_masked": 0, "n_auto_unmasked_nonfinite": 0,
             "n_asarray_nonfinite": 0, "n_masked_but_finite": 0,
             "n_explicit_fill": 0, "n_missing_value": 0,
             "n_default_fill": 0, "n_outside_valid_range": 0,
             "n_raw_nonfinite": 0, "clean": True, "has_scale_offset": False,
             "has_valid_range": False, "source": "x", "stamp": "s"},
            {"status": "ok", "in_147_path": True, "n_total": 2,
             "n_auto_masked": 0, "n_auto_unmasked_nonfinite": 0,
             "n_asarray_nonfinite": 0, "n_masked_but_finite": 0,
             "n_explicit_fill": 1, "n_missing_value": 0,
             "n_default_fill": 0, "n_outside_valid_range": 0,
             "n_raw_nonfinite": 0, "clean": False, "has_scale_offset": False,
             "has_valid_range": False, "source": "x", "stamp": "s"},
        ])
        agg = audit._aggregate(df)
        self.assertEqual(agg["n_clean_slices"], 1)
        self.assertEqual(agg["n_dirty_slices"], 1)
        self.assertFalse(agg["all_ok_slices_clean"])
        self.assertEqual(agg["total_n_explicit_fill"], 1)


class TestPublishedAudit(unittest.TestCase):
    def setUp(self):
        self.s = json.loads((RUN / "mask_audit_summary.json").read_text())
        self.sl = pd.read_csv(RUN / "mask_audit_slices.csv")
        self.v = pd.read_csv(RUN / "mask_audit_variables.csv")

    def test_summary_matches_slice_table(self):
        self.assertEqual(self.s["n_slice_rows"], len(self.sl), 1000)
        self.assertEqual(self.s["n_actual_147_slice_rows"], 900)
        self.assertEqual(self.s["total_values_scanned"], int(self.sl.n_total.sum()))
        self.assertEqual(self.s["n_clean_slices"], int(self.sl.clean.sum()))
        self.assertTrue(self.sl.clean.all())
        for k in (
            "n_auto_masked", "n_auto_unmasked_nonfinite", "n_asarray_nonfinite",
            "n_explicit_fill", "n_missing_value", "n_default_fill",
            "n_outside_valid_range",
        ):
            self.assertEqual(self.s["total_" + k], 0, k)

    def test_variable_catalogue_has_only_expected_missing_angles(self):
        self.assertTrue(self.v.present.sum() == 34)
        miss = self.v.loc[~self.v.present, ["source", "variable"]].values.tolist()
        self.assertEqual(sorted(miss), [
            ["main_d04", "COSALPHA"], ["main_d04", "SINALPHA"],
        ])

    def test_time_and_cache_tables(self):
        t = pd.read_csv(RUN / "mask_audit_times.csv")
        self.assertEqual(len(t), 75)
        self.assertTrue(t.all_expected.all())
        self.assertEqual(int(t.n_records.sum()), 1800)
        self.assertEqual(self.s["time_coverage"]["all_expected"], True)
        cf = pd.read_csv(RUN / "mask_audit_cached_fields.csv")
        ca = pd.read_csv(RUN / "mask_audit_cached_aux.csv")
        self.assertEqual(len(cf), 300)
        self.assertEqual(len(ca), 150)
        self.assertEqual(int(cf.n_nonfinite.fillna(0).sum()), 0)
        self.assertEqual(int(ca.n_nonfinite.fillna(0).sum()), 0)

    def test_stratification_mask_all_layer_only_is_all_true(self):
        m = pd.read_csv(RUN / "mask_audit_cached_masks.csv")
        self.assertEqual(len(m), 550)
        a = m[(m.stratum == "all") & (m.scope == "used8")]
        self.assertTrue(bool(a.all_true.all()))
        other = m[(m.stratum != "all") & (m.scope == "used8")]
        self.assertFalse(bool(other.all_true.all()))

    def test_manifest_hashes(self):
        import hashlib
        m = json.loads((RUN / "manifest.json").read_text())
        self.assertEqual(m["n_files"], 12)
        for rec in m["files"]:
            p = ROOT / rec["path"]
            self.assertTrue(p.is_file(), rec["path"])
            self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), rec["sha256"])


if __name__ == "__main__":
    unittest.main()
