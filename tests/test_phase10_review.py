"""CPU regression checks for the July phase 10 review."""
import importlib
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/"scripts/outline"))
from agl_eval_common import STRATA, TARGET_AGL, accum_hour_shear, new_acc_shear
from wind_error_budget import error_budget

tables = importlib.import_module("125_phase10_tables")
review = importlib.import_module("130_phase10_review")


class TestReview(unittest.TestCase):
    def test_support(self):
        support = importlib.import_module("131_phase10_support")
        t = pd.date_range("2020-07-01", periods=744, freq="h")
        test = []
        for fold, n in enumerate([480, 432, 432, 456], start=1):
            roles = support.schedule(t, fold)
            self.assertEqual((roles == "train").sum(), n)
            test.extend(t[roles == "test"])
        self.assertEqual(test, list(t[72:]))
        df = pd.DataFrame(dict(u100=[1, 1, 1, 1, 1, -1], v100=0), index=t[[0, 1, 24, 25, 48, 72]])
        d = support.distances(df.iloc[:1], df)
        np.testing.assert_allclose(d.values, [[2, 0]])

    def test_pooled(self):
        t = pd.DataFrame(dict(km=[9]*3, window=["A", "A", "B"], n=[3, 3, 1], sse=[2, 4, 9]))
        u = tables.with_pooled_window(t, ["km"], ["n", "sse"])
        self.assertEqual(len(u), 3)
        self.assertEqual(u.loc[u.window == "AB", ["n", "sse"]].values.tolist(), [[7, 15]])
        with self.assertRaises(ValueError):
            tables.with_pooled_window(u, ["km"], ["n", "sse"])

    def test_vector_shear(self):
        t = .01*np.broadcast_to(np.asarray(TARGET_AGL)[:, None, None], (len(TARGET_AGL), 2, 2))
        v = np.zeros_like(t)
        masks = {k: np.ones_like(t, dtype=bool) for k in STRATA}
        # A sign reversal preserves the shear magnitude and changes the vector.
        for u, correct in [(t+2, 0.), (-t, .02), (v, .01)]:
            a = accum_hour_shear(new_acc_shear(), u, v, t, v, masks)
            np.testing.assert_allclose(np.sqrt(a[:, 0, 1]/a[:, 0, 0]), correct, atol=1e-10)

    def test_projection(self):
        t = np.array([[2., 0], [-2., 0]])
        b = np.ones_like(t)
        m = t/2 + 3
        q = pd.DataFrame([dict(**error_budget(t, b, m), base_mean_err_u=1,
                               base_mean_err_v=1, model_mean_err_u=3, model_mean_err_v=3)])
        x = review.project(q)
        np.testing.assert_allclose([x["field_cosine"], x["amplitude"], x["spatial_mse_skill"],
                                    x["best_single_scale"], x["oracle_skill"]], [1, .5, .75, 2, 1])


if __name__ == "__main__":
    unittest.main()
