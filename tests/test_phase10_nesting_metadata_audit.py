"""Read-only checks for the Phase 10 nesting/physics metadata audit."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MOD_PATH = ROOT / "scripts/outline/151_phase10_nesting_metadata_audit.py"
RUN = ROOT / "results/phase10/nesting_metadata_20270101T023038Z"

spec = importlib.util.spec_from_file_location("nesting_metadata_audit_151", MOD_PATH)
audit = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(audit)


class TestNestingMetadataOutput(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary = json.loads(
            (RUN / "nesting_metadata_summary.json").read_text()
        )
        cls.headers = pd.read_csv(RUN / "nesting_metadata_file_headers.csv")
        cls.fields = pd.read_csv(RUN / "nesting_metadata_field_summary.csv")
        cls.coverage = pd.read_csv(RUN / "nesting_metadata_coverage.csv")
        cls.config = pd.read_csv(RUN / "nesting_metadata_domain_segment_config.csv")
        cls.b2dates = pd.read_csv(RUN / "nesting_metadata_b2_dates.csv")
        cls.nl = pd.read_csv(RUN / "nesting_metadata_namelist_comparison.csv")

    def test_counts_and_declared_checks(self):
        c = self.summary["counts"]
        self.assertEqual(c["mainline_files"], 837)
        self.assertEqual(c["mainline_by_domain"],
                         {"d01": 31, "d02": 31, "d03": 31, "d04": 744})
        self.assertEqual(c["paired_d04_b2_files"], 25)
        self.assertEqual(c["les_d01_b2_files"], 25)
        self.assertEqual(c["mainline_domain_segments"], 28)
        self.assertEqual(c["segments"], 7)
        self.assertEqual(len(self.summary["checks"]), 22)
        self.assertTrue(all(self.summary["checks"].values()))
        self.assertEqual(len(self.headers), 887)

    def test_file_coverage_by_domain_and_segment(self):
        m = self.coverage[self.coverage["source"] == "mainline"]
        self.assertEqual(len(m), 28)
        self.assertTrue(m["all_expected"].all())
        self.assertEqual(m.groupby("domain")["n_files"].sum().to_dict(),
                         {"d01": 31, "d02": 31, "d03": 31, "d04": 744})
        for dom in ("d01", "d02", "d03"):
            self.assertEqual(
                m[m["domain"] == dom]["n_files"].tolist(),
                [5, 5, 5, 5, 5, 3, 3],
            )
            self.assertEqual(m[m["domain"] == dom]["n_expected"].tolist(),
                             [5, 5, 5, 5, 5, 3, 3])
        self.assertEqual(
            m[m["domain"] == "d04"]["n_files"].tolist(),
            [120, 120, 120, 120, 120, 72, 72],
        )
        b = self.coverage[self.coverage["source"] != "mainline"]
        self.assertEqual(len(b), 2)
        self.assertTrue(b["all_expected"].all())
        self.assertTrue((b["n_files"] == 25).all())
        self.assertTrue((b["n_expected"] == 25).all())

    def test_all_fields_present_and_segment_config_unique(self):
        self.assertTrue((self.fields["n_missing"] == 0).all())
        self.assertTrue((self.config["n_missing_fields"] == 0).all())
        self.assertTrue((self.config["n_nonuniform_fields"] == 0).all())
        m = self.config[self.config["source"] == "mainline"]
        self.assertEqual(len(m), 28)
        self.assertTrue((m["n_fields"] == 29).all())
        self.assertEqual(set(m["TITLE"]), {"OUTPUT FROM WRF V4.2.1 MODEL"})
        for f, expected in {
            "FEEDBACK": "1", "SMOOTH_OPTION": "2",
            "BL_PBL_PHYSICS": "2", "CU_PHYSICS": "16",
            "MP_PHYSICS": "6", "RA_LW_PHYSICS": "4",
            "RA_SW_PHYSICS": "4", "SF_SURFACE_PHYSICS": "2",
            "SF_SFCLAY_PHYSICS": "2", "GRID_FDDA": "0",
            "KM_OPT": "4", "DIFF_OPT": "1",
        }.items():
            self.assertEqual(set(m[f].astype(str)), {expected}, f)

    def test_nesting_chain_and_grid_geometry(self):
        m = self.config[self.config["source"] == "mainline"].drop_duplicates(
            subset=["domain"]
        ).set_index("domain")
        self.assertEqual(m["GRID_ID"].astype(int).tolist(), [1, 2, 3, 4])
        self.assertEqual(m["PARENT_ID"].astype(int).tolist(), [0, 1, 2, 3])
        self.assertEqual(m["PARENT_GRID_RATIO"].astype(int).tolist(), [1, 3, 3, 3])
        self.assertEqual(m["DX"].astype(float).tolist(),
                         [27000.0, 9000.0, 3000.0, 1000.0])
        self.assertEqual(m["I_PARENT_START"].astype(int).tolist(), [1, 67, 63, 47])
        self.assertEqual(m["J_PARENT_START"].astype(int).tolist(), [1, 53, 44, 45])
        self.assertEqual(m["WEST-EAST_GRID_DIMENSION"].astype(int).tolist(),
                         [181, 151, 151, 121])
        self.assertEqual(m["SOUTH-NORTH_GRID_DIMENSION"].astype(int).tolist(),
                         [151, 121, 121, 100])

    def test_b2_dates_and_km_diff_options(self):
        b = self.summary["b2"]
        self.assertEqual(b["paired_km_opt"], "4")
        self.assertEqual(b["paired_diff_opt"], "1")
        self.assertEqual(b["les_km_opt"], "2")
        self.assertEqual(b["les_diff_opt"], "2")
        self.assertEqual(b["les_start_date_values"],
                         ["2020-07-30_00:00:00", "2020-07-30_14:00:00"])
        self.assertEqual(b["paired_start_date_values"],
                         ["2020-07-28_00:00:00"])
        self.assertEqual(b["sim_start_values"],
                         {"paired_d04_b2": ["2020-07-28_00:00:00"],
                          "les_d01_b2": ["2020-07-30_00:00:00"]})
        counts = self.b2dates.groupby(["source", "START_DATE"]).size().to_dict()
        self.assertEqual(counts[("les_d01_b2", "2020-07-30_00:00:00")], 13)
        self.assertEqual(counts[("les_d01_b2", "2020-07-30_14:00:00")], 12)
        self.assertEqual(counts[("paired_d04_b2", "2020-07-28_00:00:00")], 25)

    def test_namelist_comparison_and_missing_key(self):
        s = self.summary["namelist_comparison"]
        self.assertEqual(s["namelist.input_SZ.6d"]["n_mismatch"], 9)
        self.assertEqual(s["namelist.input_SZ.6d"]["mismatch_fields"],
                         ["bl_pbl_physics", "grid_fdda",
                          "sf_sfclay_physics"])
        self.assertEqual(s["namelist.input_les.1d"]["n_mismatch"], 0)
        self.assertEqual(s["namelist.input_les.1d"]["missing_in_namelist_fields"],
                         ["grid_fdda"])
        bad = self.nl[self.nl["status"] == "mismatch"]
        self.assertEqual(len(bad), 9)
        self.assertEqual(set(bad["domain"]), {"d01", "d02", "d03", "d04"})
        self.assertEqual(int((bad["namelist_key"] == "bl_pbl_physics").sum()), 4)
        self.assertEqual(int((bad["namelist_key"] == "sf_sfclay_physics").sum()), 4)
        self.assertEqual(int((bad["namelist_key"] == "grid_fdda").sum()), 1)
        self.assertEqual(
            self.nl["status"].value_counts().to_dict(),
            {"match": 105, "mismatch": 9, "missing_in_namelist": 1},
        )

    def test_parser_handles_whitespace_lists_and_float32(self):
        text = (
            "&physics\n"
            " i_parent_start = 1, 67    63, 47, 28, 55,\n"
            " bl_pbl_physics = 1, 1, 1, 1, 2,\n"
            " /\n"
        )
        with tempfile.NamedTemporaryFile("w", suffix=".nml",
                                         delete=False) as fh:
            fh.write(text)
            name = fh.name
        try:
            nl = audit.parse_namelist(Path(name))
        finally:
            Path(name).unlink()
        self.assertEqual(nl["i_parent_start"][:4], [1.0, 67.0, 63.0, 47.0])
        self.assertTrue(audit._same("111.111", "111.11100006103516"))
        self.assertFalse(audit._same("1", "2"))


if __name__ == "__main__":
    unittest.main()
