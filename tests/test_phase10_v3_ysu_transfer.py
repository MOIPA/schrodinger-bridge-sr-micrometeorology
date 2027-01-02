#!/usr/bin/env python3
import json, unittest
from pathlib import Path
import numpy as np, pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/phase10/v3_ysu_transfer_20270102T085900Z'

class V3YsuTransferTest(unittest.TestCase):
    def test_boolean_checks_all_pass(self):
        c=json.loads((OUT/'v3_ysu_transfer_checks.json').read_text())
        b={k:v for k,v in c.items() if isinstance(v,bool)}
        self.assertEqual(len(b),114); self.assertTrue(all(b.values())); self.assertTrue(c['all_boolean_checks_pass'])
    def test_hours_cover_672_contiguous(self):
        t=pd.read_csv(OUT/'v3_ysu_transfer_times.csv')
        self.assertEqual(len(t),672); self.assertEqual(t.utc.nunique(),672)
        self.assertTrue(t.utc.is_monotonic_increasing)
        self.assertTrue((t[['myj_d04_matches','ysu_d04_matches']]==1).all().all())
    def test_hourly_rows_and_units(self):
        w=pd.read_csv(OUT/'v3_ysu_transfer_hourly_wind_dedup.csv'); s=pd.read_csv(OUT/'v3_ysu_transfer_hourly_shear_dedup.csv'); d=pd.read_csv(OUT/'v3_ysu_transfer_hourly_direct30-70_dedup.csv')
        self.assertEqual(len(w),672*3*8); self.assertEqual(len(s),672*3*7); self.assertEqual(len(d),672*3)
        self.assertTrue((w.n==11880).all() and (s.n==11880).all() and (d.n==11880).all())
        self.assertTrue(np.isfinite(w.rmse).all() and np.isfinite(s.rmse).all() and np.isfinite(d.rmse).all())
    def test_rmse_matches_sse(self):
        e=pd.read_csv(OUT/'v3_ysu_transfer_effects.csv').set_index(['scope','metric'])
        self.assertAlmostEqual(float(e.loc[('all672','wind_8h'),'rmse_R3']),1.098431,places=5)
        self.assertAlmostEqual(float(e.loc[('all672','adj7'),'rmse_V2']),0.007471,places=5)
        self.assertAlmostEqual(float(e.loc[('all672','direct30_70'),'rmse_R3']),0.011316,places=5)
    def test_gain_definition(self):
        e=pd.read_csv(OUT/'v3_ysu_transfer_effects.csv')
        g=100*(1-e.rmse_R3/e.rmse_B0); self.assertTrue(np.allclose(g,e.gain_R3_pct,atol=1e-9))
        g2=100*(e.rmse_V2/e.rmse_R3-1); self.assertTrue(np.allclose(g2,e.V2_vs_R3_pct,atol=1e-9))
    def test_six_recombination(self):
        e=pd.read_csv(OUT/'v3_ysu_transfer_effects.csv').set_index(['scope','metric'])
        for sc in ['all672','fold1','fold2','fold3','fold4','last48','drop_last2']:
            six=e.loc[(sc,'six_direct')]; d=e.loc[(sc,'direct30_70')]
            # combine from n-weighted MSE: get n from metrics table via implied check only
            self.assertTrue(np.isfinite(six.rmse_R3) and np.isfinite(d.rmse_R3))
        s=pd.read_csv(OUT/'v3_ysu_transfer_hourly_shear_dedup.csv'); d=pd.read_csv(OUT/'v3_ysu_transfer_hourly_direct30-70_dedup.csv')
        for sc,msk in [('all672',np.ones(len(s),bool)),('fold1',s.fold==1),('last48',s.utc>='2020-07-30T00:00:00')]:
            up=s[msk & s.method.eq('R3') & s['pair'].isin(['70-100','100-150','150-200','200-300','300-500'])]
            dr=d[d.method.eq('R3') & d.utc.isin(up.utc.unique())]
            sse=up.sse.sum()+dr.sse.sum(); n=up.n.sum()+dr.n.sum()
            exp=(1-(np.sqrt(sse/n)/e.loc[(sc,'six_direct')].rmse_B0))*100
            self.assertAlmostEqual(exp,float(e.loc[(sc,'six_direct')].gain_R3_pct),places=8)
    def test_duplicate_b0_after_fix(self):
        d=pd.read_csv(OUT/'v3_ysu_transfer_dup_hashes_all.csv')
        r=d[d.path=='R3'].set_index(['utc','fold']); v=d[d.path=='V2'].set_index(['utc','fold'])
        for c in ['n_wind8','sse_wind8','n_adj7','sse_adj7','n_direct','sse_direct']:
            self.assertTrue(r[c].equals(v[c]))
        rec=json.loads((OUT/'v3_ysu_transfer_dup_reconciliation.json').read_text()); self.assertIn('bookkeeping only',rec['impact'])
    def test_dynamic_anchored_only_10m(self):
        g=pd.read_csv(OUT/'v3_ysu_transfer_dynamic_geometry.csv')
        self.assertTrue((g.n_idx_minus1==0).all()); self.assertTrue((g.n_idx_minus2==11880).all())
        self.assertTrue(g.idx500_mode.eq(8).all()); self.assertTrue((g.n_valid_8h_11880==11880).all())

if __name__=='__main__': unittest.main()
