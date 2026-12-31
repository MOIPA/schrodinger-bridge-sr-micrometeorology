"""Run from the repo root with python tests/test_phase10_round2.py (no torch)."""
from pathlib import Path
import importlib
import json
import sys
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/"scripts/outline"))
from src.dl_data.block_split import split_paths_by_manifest

audit = importlib.import_module("136_phase10_round2_review")
server = importlib.import_module("137_phase10_server_check")


class Round2Checks(unittest.TestCase):
    def test_explicit_exclusions_only(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"split.json"
            cfg = dict(hours=dict(train=["2020-07-01T00:00:00"], test=[], valid=[]))
            names = ["f_myj_20200701T"+x+".npz" for x in ("001000","010000","015000","020000")]
            names.append("bad.npz")
            path.write_text(json.dumps(cfg))
            self.assertEqual(split_paths_by_manifest(names,path)[1],names[1:])
            cfg["excluded_hours"] = ["2020-07-01T01:00:00"]
            path.write_text(json.dumps(cfg))
            used, unknown = split_paths_by_manifest(names,path)
            self.assertEqual(unknown,names[3:])
            self.assertEqual(used,dict(train=names[:1],valid=[],test=[]))
            cfg["hours"]["test"] = cfg["excluded_hours"]
            path.write_text(json.dumps(cfg))
            with self.assertRaises(ValueError):
                split_paths_by_manifest(names,path)
            cfg["hours"]["test"] = cfg["hours"]["train"]
            path.write_text(json.dumps(cfg))
            with self.assertRaises(ValueError):
                split_paths_by_manifest(names,path)

    def test_all_folds(self):
        rows = audit.check_folds().query("source=='d02_myj' and scope=='fold'")
        self.assertEqual(rows.pairs.sum(),83)
        self.assertEqual(rows.pairs_without_end.sum(),51)
        self.assertEqual(rows.test_valid.sum(),633)

    def test_real_path_validator(self):
        with tempfile.TemporaryDirectory() as directory:
            coarse = Path(directory)
            ds = SimpleNamespace(ps=["f_myj_20200701T000000.npz"])
            utc = ["2020-07-01T00:00:00"]
            with self.assertRaises(ValueError):
                server.verify_paths(ds,utc,coarse)
            (coarse/"c_myj_20200701T000000.npz").touch()
            self.assertEqual(server.verify_paths(ds,utc,coarse),1)
            with self.assertRaises(ValueError):
                server.verify_paths(ds,utc*2,coarse)

    def test_error_cosine(self):
        dz = np.diff(audit.HEIGHTS)
        winds = np.ones((1,8,2))*11880
        shear = np.ones((1,7,2))*11880
        # Unit errors, alternating signs across all levels.
        shear[0,:,1] *= (2/dz)**2
        np.testing.assert_allclose(audit.profiles(winds,shear)[2],-1)
        shear[0,:,1] = 0
        np.testing.assert_allclose(audit.profiles(winds,shear)[2],1)


if __name__ == "__main__":
    unittest.main()
