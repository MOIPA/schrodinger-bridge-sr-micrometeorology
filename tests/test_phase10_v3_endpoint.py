"""Tests for phase-10 round-39 endpoint-error decomposition (synthetic + outputs)."""

from __future__ import annotations

import importlib.util
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/phase10/v3_endpoint_20270102T054800Z"
MOD_PATH = ROOT / "scripts/outline/162_phase10_v3_endpoint.py"
spec = importlib.util.spec_from_file_location("v3_endpoint_162", MOD_PATH)
ep = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(ep)


class TestV3EndpointOutputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.checks = json.loads((RUN / "v3_endpoint_checks.json").read_text())
        cls.scopes = pd.read_csv(RUN / "v3_endpoint_scopes.csv")
        cls.hourly = pd.read_csv(RUN / "v3_endpoint_hourly.csv")
        cls.qual = pd.read_csv(RUN / "v3_endpoint_common_qualification.csv")
        cls.strict = pd.read_csv(RUN / "v3_endpoint_strict_categories.csv")
        cls.cos = pd.read_csv(RUN / "v3_endpoint_cos_summary.csv")
        cls.v2 = pd.read_csv(RUN / "v3_endpoint_v2_denominator.csv")

    def test_checks_and_shape(self):
        self.assertEqual(len(self.checks), 33)
        self.assertTrue(all(bool(v) for v in self.checks.values()))
        self.assertEqual(len(self.hourly), 4704)
        self.assertEqual(self.hourly["n_obs"].sum(), 672 * 7 * 11880)
        self.assertEqual(set(self.hourly["pair"]), set(ep.PAIRS))

    def test_acceptance_anchor_30_500_all(self):
        x = self.scopes[(self.scopes.scope == "all") &
                        (self.scopes.member == "30-500")].iloc[0]
        self.assertAlmostEqual(x.old_minus_new_vec_mse, 210.29522, places=4)
        self.assertAlmostEqual(x.old_minus_new_amplitude, -4.17721, places=4)
        self.assertAlmostEqual(x.old_minus_new_alignment, 214.47243, places=4)

    def test_acceptance_anchor_last2_70_500(self):
        x = self.scopes[(self.scopes.scope == "last2") &
                        (self.scopes.member == "70-500")].iloc[0]
        self.assertAlmostEqual(x.old_minus_new_vec_mse, -5.10231, places=4)
        self.assertAlmostEqual(x.old_minus_new_amplitude, -1.53377, places=4)
        self.assertAlmostEqual(x.old_minus_new_alignment, -3.56854, places=4)

    def test_cos_bounds_and_closure(self):
        c = self.cos[self.cos.scope == "all"].iloc[0]
        self.assertEqual(int(c.b0_n_zero_denominator), 0)
        self.assertEqual(int(c.old_n_zero_denominator), 0)
        self.assertEqual(int(c.new_n_zero_denominator), 0)
        self.assertEqual(int(c.b0_n_cos_below_minus1), 0)
        self.assertEqual(int(c.b0_n_cos_above_plus1), 0)
        self.assertAlmostEqual(c.b0_cos_min, -0.457827, places=5)
        self.assertAlmostEqual(c.new_cos_max, 0.998751, places=5)
        self.assertEqual(float(c.b0_max_closure_abs), 0.0)

    def test_common_qualification_t0(self):
        q = self.qual[(self.qual.scope == "all") &
                      (self.qual.threshold_pct == 0)].iloc[0]
        self.assertEqual(int(q.n_endpoint_qual_old), 4533)
        self.assertEqual(int(q.n_endpoint_qual_new), 4454)
        self.assertEqual(int(q.n_common_endpoint_qual), 4444)
        self.assertEqual(int(q.common_joint_old), 4015)
        self.assertEqual(int(q.common_joint_new), 4138)
        self.assertEqual(int(q.common_strict_reversal_old), 429)
        self.assertEqual(int(q.common_strict_reversal_new), 306)

    def test_strict_categories_do_not_conflate_neutral(self):
        t1 = self.strict[(self.strict.scope == "all") &
                         (self.strict.threshold_pct == 1)]
        old = t1[t1.model == "old"].iloc[0]
        new = t1[t1.model == "new"].iloc[0]
        self.assertEqual(int(old.n_shear_neutral), 71)
        self.assertEqual(int(old.n_strict_reversal), 441)
        self.assertEqual(int(new.n_shear_neutral), 46)
        self.assertEqual(int(new.n_strict_reversal), 282)
        self.assertEqual(int(old.n_wind_qualified),
                         int(old.n_joint_improve + old.n_shear_neutral +
                             old.n_strict_reversal))

    def test_v2_denominator_reconciliation(self):
        self.assertEqual(len(self.v2), 4)
        self.assertTrue(bool(self.v2.shared_denominator_old_new_b0.all()))
        self.assertTrue((self.v2.n_hours == 168).all())
        self.assertTrue((self.v2.n_obs_vec_8 == 168 * 8 * 11880).all())
        self.assertTrue((self.v2.n_obs_shear7 == 168 * 7 * 11880).all())
        self.assertLess(float(self.v2.max_abs_rmse_diff.max()), 5e-7)


class TestEndpointDecompositionSynthetic(unittest.TestCase):
    """Cases that distinguish endpoint-error vs round-38 shear-vector split."""

    @staticmethod
    def terms_from_rl_ru_vec(r_l, r_u, vec):
        # one hour, seven identical pairs; only the term vectors are used.
        acc_agl = np.zeros((1, 11, 11, 6), dtype=np.float64)
        acc_agl[0, 1:8, 0, 1] = np.square(r_l)
        acc_agl[0, 2:9, 0, 1] = np.square(r_u)
        acc_sh = np.zeros((1, 8, 11, 6), dtype=np.float64)
        acc_sh[0, 1:8, 0, 1] = vec
        return ep._terms(acc_agl, acc_sh)

    def test_cross_decomposition_disagrees(self):
        # e_lower=(1,0), e_upper=(0,1), dz=20 (the first V3 shear pair),
        # with truth shear (0, 1/dz).  endpoint: amplitude=0, alignment=2.
        # round38: |pred shear|-|truth shear| times dz = sqrt(5)-1, so its
        # magnitude term (in SSE units) is (sqrt(5)-1)^2 and its alignment
        # term is 2-(sqrt(5)-1)^2.  They are different quantities.
        dz = float(ep.DZ[0])
        self.assertAlmostEqual(dz, 20.0)
        t = self.terms_from_rl_ru_vec(1.0, 1.0, 2.0)
        self.assertAlmostEqual(float(t["amplitude"][0, 0]), 0.0)
        self.assertAlmostEqual(float(t["alignment"][0, 0]), 2.0)
        old_mag = (np.sqrt(5.0) - 1.0) ** 2
        old_align = 2.0 - old_mag
        self.assertNotAlmostEqual(float(t["alignment"][0, 0]), old_align)
        self.assertAlmostEqual(float(t["cos_uncentered"][0, 0]), 1.0 - dz ** 2)

    def test_common_mode_error_has_zero_shear_signal(self):
        t = self.terms_from_rl_ru_vec(1.0, 1.0, 0.0)
        self.assertAlmostEqual(float(t["amplitude"][0, 0]), 0.0)
        self.assertAlmostEqual(float(t["alignment"][0, 0]), 0.0)
        self.assertAlmostEqual(float(t["cos_uncentered"][0, 0]), 1.0)

    def test_cos_is_not_clipped_and_zero_denominator_is_nan(self):
        c = ep._cos_from_terms(np.array([1.0]), np.array([1.0]),
                               np.array([5.0]))
        self.assertLess(float(c[0]), -1.0)
        z = ep._cos_from_terms(np.array([0.0]), np.array([0.0]),
                               np.array([0.0]))
        self.assertTrue(bool(np.isnan(z[0])))

    def test_terms_closure_identity(self):
        t = self.terms_from_rl_ru_vec(2.0, 3.0, 4.0)
        np.testing.assert_allclose(t["vec_mse"], t["amplitude"] + t["alignment"])
        np.testing.assert_allclose(t["cos_uncentered"], t["cos_alt"])
