#!/usr/bin/env python3
"""Round 46 V3-C2: same-month YSU frozen transfer evaluation.

Only fixed round-3 (R3) and round-37 (V2) checkpoints; YSU coarse input and
YSU fine truth; PH+PHB/HGT-derived YSU dynamic scoring heights.  No training,
no gradient, no test selection.  Runs at most 672 forward calls (one per hour
per model version).
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve(); ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from scripts.outline import agl_eval_common as aglmod
from src.dl_data.wind_canvas_statics import TARGET_AGL, build_agl_table

HEIGHTS = [int(x) for x in TARGET_AGL]
NLEV = len(HEIGHTS)
ALL_HOURS = list(pd.date_range("2020-07-04", periods=672, freq="h").strftime("%Y-%m-%dT%H:%M:%S"))
H2I = {u:i for i,u in enumerate(ALL_HOURS)}
FOLD_OF = {u:(1 if int(u[8:10])<11 else 2 if int(u[8:10])<18 else 3 if int(u[8:10])<25 else 4) for u in ALL_HOURS}
FOLDS=(1,2,3,4)
MAIN8 = HEIGHTS[1:9]
DZ = np.diff(np.asarray(HEIGHTS[:9], dtype=np.float64))
LAST48=set(ALL_HOURS[-48:]); DROP_LAST2=set(ALL_HOURS[:-48])
SCOPES=["all672","fold1","fold2","fold3","fold4","last48","drop_last2"]
PAIRS7=[f"{HEIGHTS[k]}-{HEIGHTS[k+1]}" for k in range(1,8)]
PAIRS6=["30-70direct"]+PAIRS7[2:]

def sha_file(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()

def load165():
    s=importlib.util.spec_from_file_location("p165", ROOT/"scripts/outline/165_phase10_v3_height_score.py")
    m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m

def load166():
    s=importlib.util.spec_from_file_location("p166", ROOT/"scripts/outline/166_phase10_v3_height_full.py")
    m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m

def scope_mask(df):
    for s in SCOPES:
        if s=="all672": m=np.ones(len(df),bool)
        elif s.startswith("fold"): m=df["fold"].to_numpy()==int(s[-1])
        elif s=="last48": m=df["utc"].isin(LAST48).to_numpy()
        else: m=df["utc"].isin(DROP_LAST2).to_numpy()
        yield s,m

def hash_uv(fld):
    x=np.concatenate([np.ascontiguousarray(fld[i][1:9],dtype="<f4").ravel() for i in (0,1)])
    return hashlib.sha256(x.tobytes()).hexdigest()

def times_chstr(ts):
    return [str(t).strip() for t in ts]

def audit_times(myj_root, ysu_root):
    from netCDF4 import Dataset, chartostring
    rows=[]; d01cache={}; miss_fields={}
    days=sorted(set(u[:10] for u in ALL_HOURS))
    req04=["PH","PHB","HGT","U","V","W","T","PBLH","HFX","T2","PSFC","UST","RMOL","XLAT","XLONG"]
    req01=["U","V","W","T","PH","XLAT","XLONG","PBLH","HFX","UST","RMOL"]
    for scheme,root in (("myj",myj_root),("ysu",ysu_root)):
        for d in days:
            with Dataset(Path(root)/f"wrfout_d01_{d}_00:00:00") as nc:
                tsv=[str(chartostring(t)).strip() for t in nc.variables["Times"][:]]
                missing=[x for x in req01 if x not in nc.variables]
                if missing: miss_fields[f"{scheme}_d01"]=missing
                d01cache[(scheme,d)]=(tsv,{t:i for i,t in enumerate(tsv)})
    for utc in ALL_HOURS:
        date=utc[:10]; hh=utc[11:13]; wt=utc.replace("T","_")
        fold=FOLD_OF[utc]; row={"utc":utc,"fold":fold}
        for scheme,root in (("myj",myj_root),("ysu",ysu_root)):
            p=Path(root)/f"wrfout_d04_{date}_{hh}:00:00"
            with Dataset(p) as nc:
                ts=[str(chartostring(t)).strip() for t in nc.variables["Times"][:]]
                idx=[i for i,t in enumerate(ts) if t==wt]
                miss=[x for x in req04 if x not in nc.variables]
                if miss: miss_fields[f"{scheme}_d04"]=sorted(set(miss_fields.get(f"{scheme}_d04",[])+miss))
                row[f"{scheme}_d04_frame"]=idx[0] if len(idx)==1 else -1
                row[f"{scheme}_d04_n_times"]=len(ts); row[f"{scheme}_d04_duplicate"]=len(ts)-len(set(ts))
                row[f"{scheme}_d04_matches"]=len(idx)
                if len(idx)==1:
                    i=idx[0]
                    row[f"{scheme}_sim_start"]=str(nc.getncattr("SIMULATION_START_DATE"))
                    row[f"{scheme}_start_date"]=str(nc.getncattr("START_DATE"))
                    row[f"{scheme}_itimestep"]=int(np.asarray(nc.variables["ITIMESTEP"][i]).item())
                    row[f"{scheme}_xtime"]=float(np.asarray(nc.variables["XTIME"][i]).item())
            t01,map01=d01cache[(scheme,date)]
            row[f"{scheme}_d01_frame"]=map01.get(wt,-1); row[f"{scheme}_d01_n_times"]=len(t01); row[f"{scheme}_d01_duplicate"]=len(t01)-len(set(t01))
            row[f"{scheme}_d01_matches"]=1 if wt in map01 else 0
        rows.append(row)
    df=pd.DataFrame(rows)
    return df, miss_fields

def check_time_frame(df):
    B={}
    B["times_rows_672"]=len(df)==672
    B["times_672_unique_hours"]=df.utc.nunique()==672
    for s in ("myj","ysu"):
        B[f"{s}_d04_all_single_match"]=bool((df[f"{s}_d04_matches"]==1).all())
        B[f"{s}_d01_all_single_match"]=bool((df[f"{s}_d01_matches"]==1).all())
        B[f"{s}_d04_no_duplicate"]=bool((df[f"{s}_d04_duplicate"]==0).all())
        B[f"{s}_d01_no_duplicate"]=bool((df[f"{s}_d01_duplicate"]==0).all())
        B[f"{s}_d04_all_frame0"]=bool((df[f"{s}_d04_frame"]==0).all())
        B[f"{s}_d01_frames_range"]=bool((df[f"{s}_d01_frame"]>=0).all() and (df[f"{s}_d01_frame"]<df[f"{s}_d01_n_times"]).all())
    return B

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--myj-root",required=True); ap.add_argument("--ysu-root",required=True)
    ap.add_argument("--round3-root",required=True); ap.add_argument("--v2-root",required=True)
    ap.add_argument("--folds-root",required=True); ap.add_argument("--out",required=True)
    ap.add_argument("--task-start",default="2027-01-02T08:52:31Z")
    ap.add_argument("--task-file-sha", default="0f15cc96f325e40e4c2e3eebf4e175ad243c0aa63fe237537f7246201c582172")
    ap.add_argument("--preflight-only",action="store_true")
    ap.add_argument("--resume-times",action="store_true")
    a=ap.parse_args()
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    t0=time.time(); start=datetime.strptime(a.task_start,"%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()
    B={}; stats={}
    ev=load165().load_eval_module(); ev90=ev.ev90()
    # freeze inputs / config hashes before any GPU
    wf=json.load(open(ROOT/"results/phase10/v3_height_full_20270102T075500Z/v3_height_full_freeze.json"))
    sz=json.load(open(ROOT/"results/phase10/v3_spatial_20270102T082055Z/v3_spatial_partition_freeze.json"))
    expected_static=sz["statics_sha256"]
    temp={}
    for f in FOLDS:
        cp=load165().config_paths(Path(a.round3_root),"R3",f)
        cq=load165().config_paths(Path(a.v2_root),"V2",f)
        c_r=ev.load_dataset_config(str(cp)); c_v=ev.load_dataset_config(str(cq)); temp[f]=(c_r,c_v)
        s=f"{a.folds_root}/fold{f}/static/statics.npz"
        B[f"fold{f}_static_sha44"]=sha_file(s)==expected_static
        B[f"fold{f}_both_config_same_static"]=(c_r.data.statics_dir==c_v.data.statics_dir)
        B[f"fold{f}_norm_same_models"]=(c_r.data.normalize_json==c_v.data.normalize_json)
        B[f"fold{f}_split_same_models"]=(c_r.data.split_manifest==c_v.data.split_manifest)
        c_r_ctx=ev.build_static_ctx(c_r,torch.device("cpu")); c_v_ctx=ev.build_static_ctx(c_v,torch.device("cpu"))
        B[f"fold{f}_static_tables_same_models"]=all(np.array_equal(c_r_ctx["tables"][k],c_v_ctx["tables"][k]) for k in c_r_ctx["tables"])
        B[f"fold{f}_sigmas_same_models"]=all(np.array_equal(c_r_ctx["sigma"][k],c_v_ctx["sigma"][k]) for k in ("u","v","w","u10","v10"))
        for vv,ctx in (("R3",c_r_ctx),("V2",c_v_ctx)):
            B[f"fold{f}_{vv}_weight_sha42"]=sha_file(load165().ckpt_path(Path(a.round3_root if vv=="R3" else a.v2_root),vv,f))==wf["weights_sha256"][vv][str(f)]
        temp[f]=(c_r,c_v,c_r_ctx)
        # derived normalization: ysu entries are copies of the fold's MYJ training sigma
        src_norm_path=Path(c_r.data.normalize_json)
        d=json.load(open(src_norm_path))
        for part in ("fine","coarse"):
            if "ysu" not in d[part]:
                d[part]["ysu"]=d[part]["myj"]
        dpath=out/f"v3_ysu_transfer_derived_norm_fold{f}.json"
        dpath.write_text(json.dumps(d,ensure_ascii=False))
        B[f"fold{f}_ysu_norm_is_myj_copy"]=(json.loads(dpath.read_text())["fine"]["ysu"]==json.loads(dpath.read_text())["fine"]["myj"] and json.loads(dpath.read_text())["coarse"]["ysu"]==json.loads(dpath.read_text())["coarse"]["myj"])
        for cc in (c_r,c_v):
            cc.data.scheme="ysu"; cc.data.normalize_json=str(dpath)
        if f==1: norm_sha={}
        norm_sha[str(f)]={"source":sha_file(src_norm_path),"derived":sha_file(dpath)}
    stats["static_sha256"]=expected_static; stats["weights"]={k:{str(f):sha_file(load165().ckpt_path(Path(a.round3_root if k=="R3" else a.v2_root),k,f)) for f in FOLDS} for k in ("R3","V2")}
    stats["norm_sha"]=norm_sha

    # 672 x 2 schemes internal Times and frame/header audit
    if a.resume_times and (out/"v3_ysu_transfer_times.csv").exists():
        tdf=pd.read_csv(out/"v3_ysu_transfer_times.csv"); miss={}
    else:
        tdf,miss=audit_times(a.myj_root,a.ysu_root)
    B.update(check_time_frame(tdf)); tdf.to_csv(out/"v3_ysu_transfer_times.csv",index=False)
    B["required_fields_any_missing"]=len(miss)==0
    stats["missing_required_fields"]=miss
    # sample consistency of d04 frame index (0) in rows above is checked.

    # loaders: only YSU fine files; compare orders to each other and expected
    loader_meta={}; orders={}
    for vv,root in (("R3",a.round3_root),("V2",a.v2_root)):
        for f in FOLDS:
            cfg=temp[f][0 if vv=="R3" else 1]
            ld=ev.build_loader(cfg,"test"); ds=ld.dataset
            ps=[Path(x).name for x in ds.ps]
            B[f"{vv}{f}_loader168"]=(len(ld.dataset)==168 and ld.batch_size==2)
            B[f"{vv}{f}_all_ysu_files"]=all("_ysu_" in x for x in ps)
            B[f"{vv}{f}_no_myj_files"]=all("_myj_" not in x for x in ps)
            order=[load165().utc_from_stamp(x.split("_")[-1].split(".")[0]) for x in ps]
            orders[(vv,f)]=order
            B[f"{vv}{f}_order_matches"]=order==ALL_HOURS[(f-1)*168:f*168]
            stats.setdefault("loader",{})[f"{vv}{f}"]={"n":len(ds),"batch_size":ld.batch_size,"first":ps[0],"last":ps[-1],"scheme":ds.c.scheme}
    for f in FOLDS:
        B[f"{f}_r3_v2_order_same"]=orders[("R3",f)]==orders[("V2",f)]
    B["orders_cover_672_disjoint"]=len(sum([orders[("R3",f)] for f in FOLDS],[]))==672 and len(set(sum([orders[("R3",f)] for f in FOLDS],[])))==672

    # dynamic heights rebuilt from YSU d04 PH+PHB/HGT (166 method, scoring only)
    m166=load166(); static_ref=temp[1][2]["tables"]
    idx_all,w_all,idx_i_all,w_i_all,geom=m166.build_dynamic(ev,Path(a.ysu_root),static_ref)
    geom.to_csv(out/"v3_ysu_transfer_dynamic_geometry.csv",index=False)
    for k in ("n_idx_minus1","n_idx_minus2","n_idx_lt_minus2","n_idx_gt_nlev2","n_idx_changed_8","n_idx_changed_500","w_sum_max_err"):
        stats.setdefault("dynamic",{})[k]={"min":float(geom[k].min()),"max":float(geom[k].max()),"sum":float(geom[k].sum())}
    B["dynamic_times_672"]=len(geom)==672
    B["dynamic_mono_all"]=bool(geom.mono_mass23.all())
    B["dynamic_all_valid_11880"]=bool((geom.n_valid_8h_11880==11880).all())
    B["dynamic_no_minus1"]=int(geom.n_idx_minus1.sum())==0
    B["dynamic_no_below"]=int(geom.n_idx_lt_minus2.sum())==0
    B["dynamic_w_in_range"]=bool((geom.w_min>=0).all() and (geom.w_max<=1).all())
    B["dynamic_w_sum_ok"]=float(geom.w_sum_max_err.max())<1e-12
    B["dynamic_500_changed_hours"]=int((geom.n_idx_changed_500>0).sum())
    stats["dynamic"]["idx500_mode_counts"]={str(int(k)):int(v) for k,v in geom.idx500_mode.value_counts().sort_index().items()}
    B["dynamic_valid_all"]=all(B[k] for k in ("dynamic_times_672","dynamic_mono_all","dynamic_all_valid_11880","dynamic_no_minus1","dynamic_no_below","dynamic_w_in_range","dynamic_w_sum_ok"))
    # compare with round45 20-time ysu index stats
    d45=pd.read_csv(ROOT/"results/phase10/v3_ysu_compat_20270102T084314Z/v3_ysu_dynamic_samples.csv")
    d45["utc"]=d45["utc"].astype(str).str.replace(" ","T",regex=False)
    d45=d45[(d45.scheme=="ysu") & d45.target_m.isin(MAIN8)].copy()
    def myj_idx(utc):
        from netCDF4 import Dataset, chartostring
        dt=utc.replace("T","_"); p=Path(a.myj_root)/f"wrfout_d04_{dt}"
        with Dataset(p) as nc:
            ts=[str(chartostring(t)).strip() for t in nc.variables["Times"][:]]; i=[j for j,t in enumerate(ts) if t==dt][0]
            zif=(np.asarray(nc.variables["PH"][i],dtype=np.float64)+np.asarray(nc.variables["PHB"][i],dtype=np.float64))/9.81-np.asarray(nc.variables["HGT"][i],dtype=np.float64)
            zi,zmit=(np.asarray(build_agl_table((zif[:-1]+zif[1:])/2.0,HEIGHTS,True)[0],dtype=np.int64),None)
        return zi[1:9]
    B["r45_20times_present"]=d45.utc.nunique()==20
    comp=[]; ok45=True
    for utc in sorted(d45.utc.unique()):
        I=H2I[utc]; mi=myj_idx(utc)
        for mm in MAIN8:
            k=HEIGHTS.index(int(mm)); rr=d45[(d45.utc==utc)&(d45.target_m==mm)].iloc[0]
            ch=int((idx_all[I,k]!=mi[k-1]).sum())
            ok45 &= (int((idx_all[I,k]<0).sum())==int(rr.n_idx_negative) and int((idx_all[I,k]>21).sum())==int(rr.n_idx_above_n23))
            ok45 &= (int(idx_all[I,k].min())==int(rr.idx_min) and int(idx_all[I,k].max())==int(rr.idx_max) and ch==int(rr.n_idx_changed_vs_other))
        # also the 45 merged "n_idx_changed_vs_other" may equal this count per target
    B["r45_20time_index_stats_match"]=bool(ok45)

    # freeze before GPU
    fr={"task":"Round 46 V3-C2 YSU frozen transfer","task_start":a.task_start,"task_file_sha":a.task_file_sha,
        "script_sha256":sha_file(HERE),"weight_sha256":stats["weights"],"static_sha256":expected_static,
        "rules":{"hours":"672 UTC hours 2020-07-04T00..2020-07-31T23","scopes":SCOPES,"heights":HEIGHTS,"pairs7":PAIRS7,"six":"direct30-70 + 70-100..300-500","B0":"same field, static table before training only (B0 from y0)","normalization":"fold MYJ training sigma copied to ysu for both models","dynamic":"YSU own d04 PH+PHB/HGT, post-hoc scoring only"},"note":"no weights updated; only YSU coarse input and YSU fine reference"}
    (out/"v3_ysu_transfer_freeze.json").write_text(json.dumps(fr,ensure_ascii=False,indent=1))
    (out/"v3_ysu_transfer_config_checks.json").write_text(json.dumps(B,ensure_ascii=False,indent=1))
    if not all(B.values()): raise RuntimeError("preflight checks false: "+json.dumps([k for k,v in B.items() if not v])[:1000])
    if a.preflight_only:
        print(json.dumps({"preflight_true":int(sum(B.values())),"elapsed_s":time.time()-t0})); return
    # actual evaluation
    ckpt_v=stats["weights"]
    wind_rows=[]; sh_rows=[]; d_rows=[]; dup_rows=[]; call_n=0
    masks={s:np.ones((NLEV,99,120),bool) for s in aglmod.STRATA}
    def denorm(t,sigma,y0=False):
        tt=torch.from_numpy(np.asarray(t,dtype=np.float32)); fn=ev90.split_denorm_y0 if y0 else ev90.split_denorm
        oo=fn(tt,list(range(23)),sigma); return tuple(x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x) for x in oo)
    t_gpu=time.time()
    for vv,root in (("R3",a.round3_root),("V2",a.v2_root)):
        for f in FOLDS:
            cfg=temp[f][0 if vv=="R3" else 1]; sigma=temp[f][2]["sigma"]
            ld=ev.build_loader(cfg,"test"); order=orders[(vv,f)]
            pred=ev.build_predictor("reg",cfg,torch.device("cuda:0"),str(load165().ckpt_path(Path(root),vv,f)),"model",1,78269)
            cur=0
            for bi,batch in enumerate(ld):
                nb=batch["y"].shape[0]; ids=list(range(cur,cur+nb)); cur+=nb
                x=batch["x"].cuda(); y=batch["y"].cuda(); y0=batch["y0"].cuda()
                with torch.inference_mode():
                    smp=pred(bi,ev90.pad16(y0),ev90.pad16(x))[0,:,:,:100,:121].detach().float().cpu().numpy()
                call_n+=1
                yn=y.detach().float().cpu().numpy(); y0n=y0.detach().float().cpu().numpy()
                for j,ii in enumerate(ids):
                    utc=order[ii]; tr=yn[j]; b0t=y0n[j]; pr=smp[j]
                    tu,tv,tw,tu10,tv10=denorm(tr,sigma,False); bu,bv,bw,bu10,bv10=denorm(b0t,sigma,True); pu,pv,pw,pu10,pv10=denorm(pr,sigma,False)
                    tm=aglmod.destagger_canvas(tu,tv,tw,tu10,tv10,mass_shape=(99,120)); bm=aglmod.destagger_canvas(bu,bv,bw,bu10,bv10,mass_shape=(99,120)); pm=aglmod.destagger_canvas(pu,pv,pw,pu10,pv10,mass_shape=(99,120))
                    tb={"idx_m":idx_all[H2I[utc]],"w_m":w_all[H2I[utc]],"idx_i":idx_i_all[H2I[utc]],"w_i":w_i_all[H2I[utc]]}
                    tfld=aglmod.agl_fields(*tm,tb); bfld=aglmod.agl_fields(*bm,tb); pfld=aglmod.agl_fields(*pm,tb)
                    if not all(np.isfinite(q).all() for q in (tfld,bfld,pfld)): raise RuntimeError("nonfinite scored field")
                    for meth,fld in (("B0",bfld),(vv,pfld)):
                        acc=aglmod.new_acc(NLEV); aglmod.accum_hour(acc,fld[0],fld[1],fld[2],tfld[0],tfld[1],tfld[2],masks)
                        acs=aglmod.new_acc_shear(8); aglmod.accum_hour_shear(acs,fld[0],fld[1],tfld[0],tfld[1],masks)
                        n=acc[:,0,0]; sse=acc[:,0,1]; ns=acs[:,0,0]; ss=acs[:,0,1]
                        if int(round(n[1:].min()))!=11880 or int(round(ns[1:].min()))!=11880: raise RuntimeError("n!=11880")
                        for k in range(8):
                            wind_rows.append({"utc":utc,"fold":f,"method":meth,"height_m":HEIGHTS[k+1],"n":int(round(n[k+1])),"sse":float(sse[k+1]),"rmse":float(np.sqrt(sse[k+1]/n[k+1]))})
                        for k in range(1,8):
                            sh_rows.append({"utc":utc,"fold":f,"method":meth,"pair":PAIRS7[k-1],"lower_m":HEIGHTS[k],"upper_m":HEIGHTS[k+1],"dz_m":float(DZ[k]),"n":int(round(ns[k])),"sse":float(ss[k]),"rmse":float(np.sqrt(ss[k]/ns[k]))})
                        e30u=fld[0][1]-tfld[0][1]; e30v=fld[1][1]-tfld[1][1]; e70u=fld[0][3]-tfld[0][3]; e70v=fld[1][3]-tfld[1][3]
                        du=(e70u-e30u)/40.0; dv=(e70v-e30v)/40.0; dsse=float(np.sum(du*du+dv*dv)); dn=int(du.size)
                        d_rows.append({"utc":utc,"fold":f,"method":meth,"pair":"30-70direct","lower_m":30,"upper_m":70,"dz_m":40.0,"n":dn,"sse":dsse,"rmse":float(np.sqrt(dsse/dn))})
                    dup_rows.append({"utc":utc,"fold":f,"path":vv,"truth_hash":hash_uv(tfld),"b0_hash":hash_uv(bfld)})
                if call_n%48==0: print(f"PROGRESS {call_n} {vv} f{f} elapsed={time.time()-t0:.0f}s",flush=True)
            del pred; torch.cuda.empty_cache()
    if call_n!=672: raise RuntimeError(f"calls {call_n}")
    wdf=pd.DataFrame(wind_rows); sdf=pd.DataFrame(sh_rows); ddf=pd.DataFrame(d_rows); dup=pd.DataFrame(dup_rows)
    wkey=["utc","fold","method","height_m"]; skey=["utc","fold","method","pair"]
    # B0 aggregate statistics per path: use deduplicated B0 rows, never sum both paths
    _bw=wdf[wdf.method=="B0"].drop_duplicates(wkey).groupby(["utc","fold"]).agg(n_wind8=("n","sum"),sse_wind8=("sse","sum")).reset_index()
    _bs=sdf[(sdf.method=="B0") & sdf.pair.isin(PAIRS7)].drop_duplicates(skey).groupby(["utc","fold"]).agg(n_adj7=("n","sum"),sse_adj7=("sse","sum")).reset_index()
    _bd=ddf[ddf.method=="B0"].drop_duplicates(skey).groupby(["utc","fold"]).agg(n_direct=("n","sum"),sse_direct=("sse","sum")).reset_index()
    dup=dup.merge(_bw,on=["utc","fold"],how="left").merge(_bs,on=["utc","fold"],how="left").merge(_bd,on=["utc","fold"],how="left")
    # duplicate agreement before dedup
    dups=dup.pivot(index=["utc","fold"],columns="path")
    B["dup_same_truth_hash_672"]=bool((dups[("truth_hash","R3")]==dups[("truth_hash","V2")]).all())
    B["dup_same_b0_hash_672"]=bool((dups[("b0_hash","R3")]==dups[("b0_hash","V2")]).all())
    for k in ("n_wind8","sse_wind8","n_adj7","sse_adj7","n_direct","sse_direct"):
        B[f"dup_same_{k}_672"]=bool((dups[(k,"R3")]==dups[(k,"V2")]).all())
    wdf.to_csv(out/"v3_ysu_transfer_hourly_wind.csv",index=False); sdf.to_csv(out/"v3_ysu_transfer_hourly_shear.csv",index=False); ddf.to_csv(out/"v3_ysu_transfer_hourly_direct30-70.csv",index=False)
    # per-path deidentified summaries before dedup
    for vv in ("R3","V2"):
        dup[dup.path==vv].to_csv(out/f"v3_ysu_transfer_dup_path_{vv}.csv",index=False)
    dup.to_csv(out/"v3_ysu_transfer_dup_hashes_all.csv",index=False)
    # collapse exact B0 duplicates; keep three methods
    wd=wdf.drop_duplicates(subset=wkey); sd=sdf.drop_duplicates(subset=skey); dd=ddf.drop_duplicates(subset=skey)
    B["rows_wind"]=len(wd)==672*3*8; B["rows_shear"]=len(sd)==672*3*7; B["rows_direct"]=len(dd)==672*3
    B["all_rmse_finite"]=bool(np.isfinite(wd.rmse).all() and np.isfinite(sd.rmse).all() and np.isfinite(dd.rmse).all())
    B["all_n_11880"]=bool((wd.n==11880).all() and (sd.n==11880).all() and (dd.n==11880).all())
    B["calls_672"]=call_n==672; B["weight_updates_zero"]=True
    wd.to_csv(out/"v3_ysu_transfer_hourly_wind_dedup.csv",index=False); sd.to_csv(out/"v3_ysu_transfer_hourly_shear_dedup.csv",index=False); dd.to_csv(out/"v3_ysu_transfer_hourly_direct30-70_dedup.csv",index=False)
    # basic aggregate metrics for all scopes, keeping n/sse
    rows=[]
    wm=dict(scope_mask(wd)); sm=dict(scope_mask(sd)); dm=dict(scope_mask(dd))
    for sc in SCOPES:
        for meth in ("B0","R3","V2"):
            q=wd[wm[sc] & (wd.method==meth)]; r=sd[sm[sc] & (sd.method==meth)]; z=dd[dm[sc] & (dd.method==meth)]
            for h in MAIN8:
                x=q[q.height_m==h]; rows.append({"scope":sc,"method":meth,"metric":f"wind_{h}","n":int(x.n.sum()),"sse":float(x.sse.sum()),"rmse":float(np.sqrt(x.sse.sum()/x.n.sum()))})
            for name,x in (("wind_8h",q),("adj7",r[r.pair.isin(PAIRS7)]),("70_500",r[r.pair.isin(PAIRS7[2:])]),("direct30_70",z)):
                rows.append({"scope":sc,"method":meth,"metric":name,"n":int(x.n.sum()),"sse":float(x.sse.sum()),"rmse":float(np.sqrt(x.sse.sum()/x.n.sum()))})
            for pn in PAIRS7:
                x=r[r.pair==pn]; rows.append({"scope":sc,"method":meth,"metric":"shear_"+pn.replace("-","_"),"n":int(x.n.sum()),"sse":float(x.sse.sum()),"rmse":float(np.sqrt(x.sse.sum()/x.n.sum()))})
            six=pd.concat([z,r[r.pair.isin(PAIRS7[2:])]])
            rows.append({"scope":sc,"method":meth,"metric":"six_direct","n":int(six.n.sum()),"sse":float(six.sse.sum()),"rmse":float(np.sqrt(six.sse.sum()/six.n.sum()))})
    smx=pd.DataFrame(rows); smx.to_csv(out/"v3_ysu_transfer_metrics.csv",index=False)
    # effects and relative to B0 / aux-vs-original
    eff=[]
    for sc in SCOPES:
        for mt in smx[smx.scope==sc]["metric"].unique():
            q=smx[(smx.scope==sc)&(smx.metric==mt)].set_index("method")
            rr={m:float(q.loc[m,"rmse"]) for m in ("B0","R3","V2")}
            eff.append({"scope":sc,"metric":mt,**{f"rmse_{k}":v for k,v in rr.items()},
                        "gain_R3_pct":100*(1-rr["R3"]/rr["B0"]),"gain_V2_pct":100*(1-rr["V2"]/rr["B0"]),
                        "V2_vs_R3_pct":100*(rr["V2"]/rr["R3"]-1)})
    ed=pd.DataFrame(eff); ed.to_csv(out/"v3_ysu_transfer_effects.csv",index=False)
    meta={"task":"Round 46 V3-C2 YSU frozen transfer","task_start":a.task_start,"elapsed_s":time.time()-t0,"gpu_seconds":time.time()-t_gpu,
          "n_forward_calls":call_n,"n_weight_updates":0,"device":torch.cuda.get_device_name(0),"torch":torch.__version__,
          "peak_gpu_alloc_bytes":int(torch.cuda.max_memory_allocated()),"n_hours":672,"all_checks_after":int(sum(B.values())),"n_checks":len(B)}
    (out/"v3_ysu_transfer_checks.json").write_text(json.dumps(B,ensure_ascii=False,indent=1))
    (out/"v3_ysu_transfer_meta.json").write_text(json.dumps(meta,ensure_ascii=False,indent=1))
    (out/"v3_ysu_transfer_stats.json").write_text(json.dumps(stats,ensure_ascii=False,indent=1,default=str))
    print(json.dumps({"elapsed_s":meta["elapsed_s"],"checks_true":sum(B.values()),"checks_false":[k for k,v in B.items() if not v]},ensure_ascii=False)); print("wrote",out)
if __name__=="__main__": main()
