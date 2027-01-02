#!/usr/bin/env python3
"""第48轮：按第46轮归档 times 表补查8个YSU边界时次。只读CPU，无训练/前向。"""
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from netCDF4 import Dataset

REQ04=["PH","PHB","HGT","U","V","W","T","PBLH","HFX","T2","PSFC","UST","RMOL","XLAT","XLONG"]
REQ01=["U","V","W","T","PH","XLAT","XLONG","PBLH","HFX","UST","RMOL"]
HEAD=["MAP_PROJ","TRUELAT1","TRUELAT2","STAND_LON","DX","DY","BL_PBL_PHYSICS","SF_SFCLAY_PHYSICS","SF_SURFACE_PHYSICS","GRID_ID","PARENT_ID","PARENT_GRID_RATIO","FEEDBACK","MMINLU","START_DATE","SIMULATION_START_DATE"]
EXPECT=set(["2020-07-14T23:00:00","2020-07-15T00:00:00","2020-07-18T23:00:00","2020-07-19T00:00:00","2020-07-22T23:00:00","2020-07-23T00:00:00","2020-07-27T23:00:00","2020-07-28T00:00:00"])
def sha(p):
 h=hashlib.sha256();
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()
def times_nc(nc):
 a=np.asarray(nc.variables['Times'][:])
 if a.dtype.kind=='S': return [b''.join(x).decode() for x in a]
 return [''.join(str(c) for c in x).strip() for x in a]
def ga(nc,k):
 try: return str(nc.getncattr(k)).strip()
 except Exception: return None
def rawmask(v):
 return np.ma.getdata(v), np.ma.getmaskarray(v)
def derive_targets(t):
 T=t.sort_values('utc').reset_index(drop=True)
 reasons={i:set() for i in range(len(T))}
 for f,g in T.groupby('fold'):
  reasons[g.index[0]].add('fold_first'); reasons[g.index[-1]].add('fold_last')
 for c in ('ysu_start_date','ysu_sim_start'):
  for i in range(1,len(T)):
   if T[c].iloc[i]!=T[c].iloc[i-1]: reasons[i].add(c+'_change'); reasons[i-1].add('prev_of_'+c+'_change')
 for c in ('ysu_xtime','ysu_itimestep'):
  v=T[c].to_numpy()
  for i in range(1,len(T)):
   if not (v[i]>v[i-1]): reasons[i].add(c+'_nonincrease'); reasons[i-1].add('prev_of_'+c+'_nonincrease')
 rows=[dict(utc=T.utc.iloc[i], fold=int(T.fold.iloc[i]), reasons=';'.join(sorted(reasons[i]))) for i in reasons if reasons[i]]
 return sorted(rows,key=lambda x:x['utc'])
def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--times-csv',required=True); ap.add_argument('--prov-summary',required=True)
 ap.add_argument('--ysu-root',required=True); ap.add_argument('--fine-cache',required=True); ap.add_argument('--coarse-cache',required=True); ap.add_argument('--out',required=True)
 a=ap.parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=True); t0=time.time()
 T=pd.read_csv(a.times_csv); old=json.loads(Path(a.prov_summary).read_text())['selected_utc']
 B={}; B['times_rows_672']=len(T)==672; B['utc_unique_672']=T.utc.nunique()==672
 d=pd.to_datetime(T.utc).sort_values(); B['times_contiguous_hourly']=bool((d.diff().dropna()==pd.Timedelta('1h')).all())
 targ=pd.DataFrame(derive_targets(T)); targ['in_prev47']=targ.utc.isin(old)
 targ.to_csv(out/'v3_ysu_boundaries_targets.csv',index=False)
 s=set(targ.utc); S=set(old)
 B['targets_24']=len(s)==24; B['prev47_overlap16']=len(s&S)==16; B['prev47_nontarget2']=len(S-s)==2
 B['diff8']=len(s-S)==8; B['diff_equals_expected8']=set(s-S)==EXPECT; B['diff_csv_saved8']=len(s-S)==8
 diff=sorted(s-S); pd.DataFrame({'utc':diff}).to_csv(out/'v3_ysu_boundaries_gap8.csv',index=False)
 # audit only the 8 missing hours
 H=[]; HR=[]; RR=[]
 for u in diff:
  dt=pd.Timestamp(u); day=dt.strftime('%Y-%m-%d'); hh=dt.strftime('%H'); stamp=dt.strftime('%Y%m%dT%H%M%S')
  p1=Path(a.ysu_root)/f'wrfout_d01_{day}_00:00:00'; p4=Path(a.ysu_root)/f'wrfout_d04_{day}_{hh}:00:00'
  if not p1.is_file() or not p4.is_file(): B['gap8_files_exist']=False; continue
  row46=T[T.utc==u].iloc[0]
  with Dataset(p1) as n1, Dataset(p4) as n4:
   t1=times_nc(n1); t4=times_nc(n4); e=dt.strftime('%Y-%m-%d_%H:00:00')
   i1=t1.index(e) if e in t1 else -1; i4=t4.index(e) if e in t4 else -1
   H += [dict(utc=u,domain='d01',n_times=len(t1),frame=i1,duplicate=len(t1)-len(set(t1)),archive_n=int(row46.ysu_d01_n_times),archive_frame=int(row46.ysu_d01_frame)),
         dict(utc=u,domain='d04',n_times=len(t4),frame=i4,duplicate=len(t4)-len(set(t4)),archive_n=int(row46.ysu_d04_n_times),archive_frame=int(row46.ysu_d04_frame))]
   hr=dict(utc=u,domain='d01')
   for k in HEAD: hr[k]=ga(n1,k)
   hr['XTIME']=float(np.asarray(n1.variables['XTIME'][i1]).item()); hr['ITIMESTEP']=int(np.asarray(n1.variables['ITIMESTEP'][i1]).item())
   HR.append(hr); hr=dict(utc=u,domain='d04')
   for k in HEAD: hr[k]=ga(n4,k)
   hr['XTIME']=float(np.asarray(n4.variables['XTIME'][i4]).item()); hr['ITIMESTEP']=int(np.asarray(n4.variables['ITIMESTEP'][i4]).item())
   HR.append(hr)
   for dom,nc,idx in (('d01',n1,i1),('d04',n4,i4)):
    md=[x for x in (REQ01 if dom=='d01' else REQ04) if x not in nc.variables]
    B[f'{dom}_{u}_missing_required']=len(md)==0
   z4=dict(np.load(Path(a.fine_cache)/f'f_ysu_{stamp}.npz')); z1=dict(np.load(Path(a.coarse_cache)/f'c_ysu_{stamp}.npz'))
   def cmp(dom,name,rawv,cache):
    d,mm=rawmask(rawv); d=np.asarray(d,dtype=np.float32); c=np.asarray(cache,dtype=np.float32)
    same=d.shape==c.shape; n=int(d.size); nf=int(np.isfinite(d).sum()); nm=int(mm.sum()); cn=int(np.isfinite(c).sum())
    ma=float(np.max(np.abs(d.astype(np.float64)-c.astype(np.float64)))) if same else float('nan')
    eq=bool(same and np.array_equal(d,c,equal_nan=True)); mis=int(np.count_nonzero(~(d==c))) if same else -1
    RR.append(dict(utc=u,domain=dom,var=name,n=n,n_finite=nf,n_mask=nm,cache_finite=cn,same_shape=same,max_abs_diff=ma,mismatch=mis,bitwise_equal=eq,raw_shape=str(d.shape),cache_shape=str(c.shape)))
   cmp('d04','U',n4.variables['U'][i4,:40],z4['f_u']); cmp('d04','V',n4.variables['V'][i4,:40],z4['f_v'])
   cmp('d04','U10',n4.variables['U10'][i4],z4['f_u10']); cmp('d04','V10',n4.variables['V10'][i4],z4['f_v10'])
   cmp('d01','U',n1.variables['U'][i1,:40],z1['c_u']); cmp('d01','V',n1.variables['V'][i1,:40],z1['c_v'])
   # archive times check
   B[f'{u}_d04_archive_align']=bool(len(t4)==int(row46.ysu_d04_n_times) and i4==int(row46.ysu_d04_frame) and len(t4)-len(set(t4))==int(row46.ysu_d04_duplicate))
   B[f'{u}_d01_archive_align']=bool(len(t1)==int(row46.ysu_d01_n_times) and i1==int(row46.ysu_d01_frame) and len(t1)-len(set(t1))==int(row46.ysu_d01_duplicate))
   B[f'{u}_archive_start_align']=bool(ga(n4,'START_DATE')==row46.ysu_start_date and ga(n4,'SIMULATION_START_DATE')==row46.ysu_sim_start)
   B[f'{u}_archive_xtime_it_align']=bool(float(np.asarray(n4.variables['XTIME'][i4]).item())==float(row46.ysu_xtime) and int(np.asarray(n4.variables['ITIMESTEP'][i4]).item())==int(row46.ysu_itimestep))
 if len(H)!=16: B['gap8_files_exist']=False
 Hdf=pd.DataFrame(H); HRdf=pd.DataFrame(HR); Rdf=pd.DataFrame(RR)
 Hdf.to_csv(out/'v3_ysu_boundaries_times.csv',index=False); HRdf.to_csv(out/'v3_ysu_boundaries_headers.csv',index=False); Rdf.to_csv(out/'v3_ysu_boundaries_raw_vs_cache.csv',index=False)
 B['times_rows16']=len(Hdf)==16; B['headers_rows16']=len(HRdf)==16; B['raw_rows48']=len(Rdf)==48
 B['times_target_index_found']=bool((Hdf.frame>=0).all() and (Hdf.frame<Hdf.n_times).all())
 B['times_archive_all_align']=bool((Hdf.archive_frame==Hdf.frame).all() and (Hdf.archive_n==Hdf.n_times).all())
 B['all_raw_exact']=bool(Rdf.bitwise_equal.all() and float(Rdf.max_abs_diff.max())==0.0 and (Rdf.mismatch==0).all())
 B['all_raw_no_mask_no_nonfinite']=bool((Rdf.n_mask==0).all() and (Rdf.n_finite==Rdf.n).all() and (Rdf.cache_finite==Rdf.n).all() and Rdf.same_shape.all())
 B['all_headers_present']=bool(HRdf[HEAD].notna().all().all())
 B['all_required_fields_present']=all(v for k,v in B.items() if k.endswith('_missing_required'))
 # 必填字段全部已在逐时 B 中检查
 for c in ['BL_PBL_PHYSICS','SF_SFCLAY_PHYSICS','SF_SURFACE_PHYSICS','FEEDBACK','MAP_PROJ']:
  B[f'header_{c}_same_set']=HRdf[c].nunique()==1
 B['all_boolean_pass']=all(bool(v) for v in B.values() if isinstance(v,(bool,np.bool_)))
 summ={'task':'Round 48 YSU boundary provenance fill','elapsed_s':round(time.time()-t0,2),'targets24':targ.to_dict('records'),'diff8':diff,'checks':B}
 (out/'v3_ysu_boundaries_summary.json').write_text(json.dumps(summ,ensure_ascii=False,indent=1,default=lambda o:o.item() if hasattr(o,'item') else str(o)))
 print('CHECKS',sum(bool(v) for v in B.values() if isinstance(v,(bool,np.bool_))),'/',sum(isinstance(v,(bool,np.bool_)) for v in B.values()))
 print('FALSE',[k for k,v in B.items() if isinstance(v,(bool,np.bool_)) and not v]); print('diff',diff); print('rawrows',len(Rdf),'times',len(Hdf))
if __name__=='__main__': main()
