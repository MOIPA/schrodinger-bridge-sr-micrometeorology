import json, unittest
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/phase10/v3_ysu_boundaries_20270102T103210ZZ'
EXP={'2020-07-14T23:00:00','2020-07-15T00:00:00','2020-07-18T23:00:00','2020-07-19T00:00:00','2020-07-22T23:00:00','2020-07-23T00:00:00','2020-07-27T23:00:00','2020-07-28T00:00:00'}
class B48(unittest.TestCase):
 def test_targets(self):
  t=pd.read_csv(OUT/'v3_ysu_boundaries_targets.csv'); self.assertEqual(len(t),24); self.assertEqual((~t.in_prev47).sum(),8)
  self.assertEqual(set(t.utc[~t.in_prev47]),EXP)
 def test_checks(self):
  j=json.loads((OUT/'v3_ysu_boundaries_summary.json').read_text()); b=[k for k,v in j['checks'].items() if isinstance(v,bool)]; self.assertEqual(len(b),72); self.assertTrue(all(j['checks'][k] for k in b))
 def test_times(self):
  t=pd.read_csv(OUT/'v3_ysu_boundaries_times.csv'); self.assertEqual(len(t),16); self.assertTrue((t.frame>=0).all());
  self.assertEqual(set(t[t.domain=='d04'].frame),{0}); self.assertEqual(set(t[t.domain=='d01'].frame),{0,23}); self.assertTrue((t.n_times==t.archive_n).all()); self.assertTrue((t.frame==t.archive_frame).all())
 def test_raw(self):
  r=pd.read_csv(OUT/'v3_ysu_boundaries_raw_vs_cache.csv'); self.assertEqual(len(r),48); self.assertEqual(int(r.n.sum()),25248960); self.assertEqual(float(r.max_abs_diff.max()),0.0); self.assertTrue(r.bitwise_equal.all()); self.assertEqual(int(r.n_mask.sum()),0); self.assertTrue((r.n_finite==r.n).all())
 def test_headers(self):
  h=pd.read_csv(OUT/'v3_ysu_boundaries_headers.csv'); self.assertEqual(len(h),16)
  for c in ('MAP_PROJ','BL_PBL_PHYSICS','SF_SFCLAY_PHYSICS','SF_SURFACE_PHYSICS','FEEDBACK'): self.assertEqual(h[c].nunique(),1)
 def test_no_duplicates(self):
  t=pd.read_csv(OUT/'v3_ysu_boundaries_times.csv'); self.assertTrue((t.duplicate==0).all())
if __name__=='__main__': unittest.main()
