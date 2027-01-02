#!/usr/bin/env python3
"""Round 46: independent qualification/reversal summary from transferred YSU hourly output.

This is recomputed from the new hourly CSVs; it does not read any round-43
qualification table.
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

HEIGHTS=[10,30,50,70,100,150,200,300,500,700,1000]
PAIRS7=['30-50','50-70','70-100','100-150','150-200','200-300','300-500']
SCOPES=['all672','fold1','fold2','fold3','fold4','last48','drop_last2']
TH=[0,1,5]

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',required=True); a=ap.parse_args(); o=Path(a.out)
    w=pd.read_csv(o/'v3_ysu_transfer_hourly_wind_dedup.csv'); s=pd.read_csv(o/'v3_ysu_transfer_hourly_shear_dedup.csv'); d=pd.read_csv(o/'v3_ysu_transfer_hourly_direct30-70_dedup.csv')
    wl=w.pivot_table(index=['utc','fold','method'],columns='height_m',values='rmse')
    sl=s.set_index(['utc','fold','method','pair'])['rmse'].unstack('pair')
    dl=d.set_index(['utc','fold','method'])['rmse']; utcs=dl.index.get_level_values('utc'); folds=dl.index.get_level_values('fold')
    u672=utcs[dl.index.get_level_values('method')=='R3'].unique()
    last48=set(u672[-48:]); drop=set(u672[:-48])
    def scope_mask(idx,sc):
        ff=idx.get_level_values('fold'); uu=idx.get_level_values('utc')
        if sc=='all672': return np.ones(len(idx),bool)
        if sc.startswith('fold'): return (ff==int(sc[-1]))
        if sc=='last48': return uu.isin(last48)
        return uu.isin(drop)
    qrows=[]; qsum=[]
    for th in TH:
        wQ={}
        for me in ('R3','V2'):
            q={}
            for h in HEIGHTS[1:9]:
                rm=wl.xs(me,level='method')[h]; b0=wl.xs('B0',level='method')[h]
                q[h]=100*(1-rm/b0)>th
            wQ[me]=pd.DataFrame(q)
        for setn in ('seven','six'):
            if setn=='seven':
                items=[(HEIGHTS[k],HEIGHTS[k+1],PAIRS7[k-1],False) for k in range(1,8)]
            else:
                items=[(30,70,'30-70direct',True)]+[(HEIGHTS[k],HEIGHTS[k+1],PAIRS7[k-1],False) for k in range(3,8)]
            for low,up,nm,isdirect in items:
                if isdirect:
                    g={me:100*(1-dl.xs(me,level='method')/dl.xs('B0',level='method')) for me in ('R3','V2')}
                else:
                    g={me:100*(1-sl.xs(me,level='method')[nm]/sl.xs('B0',level='method')[nm]) for me in ('R3','V2')}
                qo=wQ['R3'][low]&wQ['R3'][up]; qn=wQ['V2'][low]&wQ['V2'][up]
                for sc in SCOPES:
                    m=scope_mask(qo.index,sc)
                    qrows.append({'scope':sc,'set':setn,'threshold_pct':th,'item':nm,'n':int(m.sum()),
                      'n_q_old':int((qo&m).sum()),'n_q_new':int((qn&m).sum()),'n_common':int((qo&qn&m).sum()),
                      'n_joint_improve':int((qo&qn&(g['V2']>th)&m).sum()),
                      'n_strict_reversal':int((qo&qn&(g['V2']<-th)&m).sum())})
            qold=np.ones(len(wQ['R3']),bool); qnew=np.ones(len(wQ['R3']),bool)
            so={me:np.zeros(len(wQ['R3'])) for me in ('R3','V2')}; sb=np.zeros(len(wQ['R3']))
            for low,up,nm,isdirect in items:
                qold &= (wQ['R3'][low]&wQ['R3'][up]).to_numpy(); qnew &= (wQ['V2'][low]&wQ['V2'][up]).to_numpy()
                if isdirect:
                    for me in ('R3','V2'): so[me]+=(dl.xs(me,level='method')**2*11880).to_numpy()
                    sb+=(dl.xs('B0',level='method')**2*11880).to_numpy()
                else:
                    for me in ('R3','V2'): so[me]+=(sl.xs(me,level='method')[nm]**2*11880).to_numpy()
                    sb+=(sl.xs('B0',level='method')[nm]**2*11880).to_numpy()
            gs={me:100*(1-np.sqrt(so[me]/sb)) for me in ('R3','V2')}
            for sc in SCOPES:
                m=scope_mask(wQ['R3'].index,sc); common=qold&qnew&m
                qsum.append({'scope':sc,'set':setn,'threshold_pct':th,'n':int(m.sum()),
                  'n_q_old_all':int((qold&m).sum()),'n_q_new_all':int((qnew&m).sum()),'n_common':int(common.sum()),
                  'n_common_new_joint':int((common&(gs['V2']>th)).sum()),
                  'n_common_new_negative':int((common&(gs['V2']<0)).sum()),
                  'n_common_new_strict_reversal':int((common&(gs['V2']<-th)).sum()),
                  'set_gain_R3_pct':float(gs['R3'][m].mean()),'set_gain_V2_pct':float(gs['V2'][m].mean())})
    qd=pd.DataFrame(qrows); qs=pd.DataFrame(qsum)
    qd.to_csv(o/'v3_ysu_transfer_qualification.csv',index=False); qs.to_csv(o/'v3_ysu_transfer_qualification_summary.csv',index=False)
    print(json.dumps({'qual_rows':len(qd),'summary_rows':len(qs),'any_nan':bool(qd.isna().any().any() or qs.isna().any().any())}))
if __name__=='__main__': main()
