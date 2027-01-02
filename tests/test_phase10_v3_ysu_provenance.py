import json, tempfile, unittest
from pathlib import Path
import numpy as np, pandas as pd
import importlib.util, sys, types
sys.modules.setdefault("netCDF4",types.SimpleNamespace(Dataset=object))

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/phase10/v3_ysu_provenance_20270102T101908ZZ'
spec=importlib.util.spec_from_file_location('prov172', ROOT/'scripts/outline/172_phase10_v3_ysu_provenance.py')
prov=importlib.util.module_from_spec(spec); spec.loader.exec_module(prov)

class Prov(unittest.TestCase):
    def test_90_checks(self):
        j=json.loads((OUT/'v3_ysu_provenance_summary.json').read_text())
        b=[k for k,v in j['checks'].items() if isinstance(v,bool)]
        self.assertEqual(len(b),90); self.assertTrue(all(j['checks'][k] for k in b))
    def test_18_hours(self):
        j=json.loads((OUT/'v3_ysu_provenance_summary.json').read_text())
        self.assertEqual(len(j['selected_utc']),18); self.assertEqual(len(set(j['selected_utc'])),18)
        self.assertTrue(all('T' in x for x in j['selected_utc']))
    def test_raw_all_exact(self):
        r=pd.read_csv(OUT/'v3_ysu_provenance_raw_vs_cache.csv')
        self.assertEqual(len(r),108); self.assertEqual(set(r.domain),{'d01','d04'})
        self.assertEqual(float(r.max_abs_diff.max()),0.0); self.assertEqual(int(r.mismatch.sum()),0)
        self.assertEqual(int(r.n_mask.sum()),0); self.assertTrue(r.bitwise_equal.all())
    def test_headers(self):
        h=pd.read_csv(OUT/'v3_ysu_provenance_headers.csv'); self.assertEqual(len(h),36)
        self.assertEqual(set(h.MAP_PROJ.astype(str)),{'3'}); self.assertEqual(set(h.BL_PBL_PHYSICS.astype(str)),{'1'})
    def test_times(self):
        t=pd.read_csv(OUT/'v3_ysu_provenance_times.csv')
        self.assertEqual(len(t),36); self.assertTrue((t.target_index>=0).all()); self.assertTrue(t['unique'].all())
    def test_mask_sentinel(self):
        a=np.ma.array(np.array([1.0,2.0,3.0],dtype=np.float32),mask=[0,1,0])
        d,m=prov.raw_masked(a); self.assertEqual(int(m.sum()),1); self.assertEqual(d.dtype,np.float32)
    def test_sha(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'x'; p.write_bytes(b'abc'); self.assertEqual(prov.sha(p),'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad')
    def test_path_contracts(self):
        self.assertEqual(prov.cfgpath(Path('r'),'R3',2).name,'config_wind_canvas_p4_27to1_reg_p10r2_fold2.yml')
        self.assertEqual(prov.cfgpath(Path('r'),'V2',3).name,'config_wind_canvas_p4_v2shear27to1_fold3.yml')
        self.assertIn('p4_v2shear27to1_fold1',str(prov.ckpt_path(Path('r'),'V2',1)))

if __name__=='__main__': unittest.main()
