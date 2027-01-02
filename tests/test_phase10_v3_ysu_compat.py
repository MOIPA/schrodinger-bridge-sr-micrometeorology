import json
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/phase10/v3_ysu_compat_20270102T084314Z"


class TestV3YsuCompat(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # locate the single non-empty result directory for this round
        cands = sorted(ROOT.glob("results/phase10/v3_ysu_compat_*"))
        cls.out = next(p for p in reversed(cands) if (p / "v3_ysu_checks.json").exists())
        cls.chk = json.loads((cls.out / "v3_ysu_checks.json").read_text())
        cls.dyn = pd.read_csv(cls.out / "v3_ysu_dynamic_samples.csv")
        cls.inv = pd.read_csv(cls.out / "v3_ysu_inventory.csv")

    def test_inventory_both_schemes(self):
        for sch in ("myj", "ysu"):
            d04 = self.inv[(self.inv.scheme == sch) & (self.inv.domain == "d04")].iloc[0]
            d01 = self.inv[(self.inv.scheme == sch) & (self.inv.domain == "d01")].iloc[0]
            self.assertEqual(int(d04.n_files), 744)
            self.assertEqual(int(d04.n_20200704_31), 672)
            self.assertEqual(int(d04.duplicate), 0)
            self.assertEqual(int(d01.n_files), 31)
            self.assertEqual(int(d01.n_20200704_31), 28)

    def test_static_identity_and_masks(self):
        self.assertTrue(self.chk["freeze_masks_match"])
        self.assertTrue(self.chk["four_fold_static_same_file_sha"])
        self.assertTrue(self.chk["xfer_static_is_same_file"])
        self.assertTrue(self.chk["four_fold_water_hgt_identical"])

    def test_676_hours_cover_disjoint(self):
        self.assertTrue(self.chk["fold_test_union_672_disjoint"])
        self.assertTrue(self.chk["fold_union_is_0704_0731"])
        self.assertEqual(len(self.dyn), 20 * 2 * 8)

    def test_dynamic_bracket_and_difference(self):
        self.assertEqual(int(self.dyn.n_idx_negative.sum()), 0)
        self.assertEqual(int(self.dyn.n_idx_above_n23.sum()), 0)
        ysu = self.dyn[self.dyn.scheme == "ysu"]
        self.assertEqual(int(ysu[ysu.target_m == 500].n_idx_changed_vs_other.sum()), 566)
        self.assertEqual(int(ysu[ysu.target_m <= 300].n_idx_changed_vs_other.sum()), 0)
        self.assertTrue((self.dyn.zmax_absdiff_vs_other >= 1.4).all())
        self.assertTrue((self.dyn.zmax_absdiff_vs_other < 8.0).all())

    def test_config_and_coordinates(self):
        v = json.loads((self.out / "v3_ysu_variables_config.json").read_text())
        self.assertEqual(v["d04"]["map_proj"], 3)
        self.assertEqual(v["d04"]["only_myj"], v["d01"]["only_myj"])
        self.assertIn("COSZEN", v["d04"]["only_myj"])
        self.assertEqual({d["attr"] for d in v["d04"]["attr_diff"]},
                         {"BL_PBL_PHYSICS", "SF_SFCLAY_PHYSICS"})
        c = pd.read_csv(self.out / "v3_ysu_coordinate_checks.csv")
        for col in ("max_abs_lat_static", "max_abs_lon_static",
                    "max_abs_lat_ysu_myj", "max_abs_lon_ysu_myj"):
            self.assertEqual(float(c[col].max()), 0.0)

    def test_old_cache_not_the_new_fourfold(self):
        c = json.loads((self.out / "v3_ysu_cache_checks.json").read_text())
        self.assertTrue(c["all_hourly_caches_for_672"])
        self.assertTrue(c["coszen_present_all_samples"])
        self.assertTrue(c["coszen_equal_all_samples"])
        self.assertTrue(c["old_norm_ysu_equals_myj_arrays"])
        self.assertEqual(c["old_ysu_test144_overlap_with_union672"], 144)
        self.assertTrue(c["old_ysu_split_count_test"] == 144)


if __name__ == "__main__":
    unittest.main()
