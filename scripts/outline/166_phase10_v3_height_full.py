#!/usr/bin/env python3
"""Round 43 (V3-B3): full 672-hour static/dynamic AGL paired scoring.

Only the fixed round-3 and round-37 models are inferred (no training).  The
dynamic height table is a post-hoc scoring table built from the MYJ d04
PH+PHB/HGT fields; it was never used to train either model.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

from scripts.outline import agl_eval_common as aglmod
from src.dl_data.wind_canvas_statics import TARGET_AGL, build_agl_table

HEIGHTS = [int(x) for x in TARGET_AGL]
NLEV = len(HEIGHTS)
ALL_HOURS = list(pd.date_range("2020-07-04", periods=672, freq="h").strftime("%Y-%m-%dT%H:%M:%S"))
H2I = {u: i for i, u in enumerate(ALL_HOURS)}
FOLD_OF = {}
for i, u in enumerate(ALL_HOURS):
    d = int(u[8:10])
    FOLD_OF[u] = 1 if d < 11 else (2 if d < 18 else (3 if d < 25 else 4))
FOLDS = (1, 2, 3, 4)
DZ = np.diff(np.asarray(HEIGHTS[:9], dtype=np.float64))
LAST48 = set(ALL_HOURS[-48:])
DROP_LAST2 = set(ALL_HOURS[:-48])
SCOPES = ["all672", "fold1", "fold2", "fold3", "fold4", "last48", "drop_last2"]
PAIRS7 = [f"{HEIGHTS[k]}-{HEIGHTS[k+1]}" for k in range(1, 8)]
PAIRS6 = [PAIRS7[0], "30-70direct"] + PAIRS7[2:]
ALL8 = [f"{HEIGHTS[k]}-{HEIGHTS[k+1]}" for k in range(8)]
THRESHOLDS = (0.0, 1.0, 5.0)


def load_165():
    spec = importlib.util.spec_from_file_location(
        "phase10_r42", ROOT / "scripts/outline/165_phase10_v3_height_score.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def scope_mask(df):
    for s in SCOPES:
        if s == "all672": m = np.ones(len(df), dtype=bool)
        elif s.startswith("fold"): m = df["fold"].to_numpy() == int(s[-1])
        elif s == "last48": m = df["utc"].isin(LAST48).to_numpy()
        else: m = df["utc"].isin(DROP_LAST2).to_numpy()
        yield s, m


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build_dynamic(ev, wrf_root, static_ref):
    from netCDF4 import Dataset, chartostring, default_fillvals
    idx_all = np.empty((len(ALL_HOURS), NLEV, 99, 120), dtype=np.int16)
    w_all = np.empty((len(ALL_HOURS), NLEV, 99, 120), dtype=np.float32)
    idxi_all = np.empty((len(ALL_HOURS), NLEV, 99, 120), dtype=np.int16)
    wi_all = np.empty((len(ALL_HOURS), NLEV, 99, 120), dtype=np.float32)
    rows = []
    n_files = 0
    df32 = float(np.float32(default_fillvals["f4"]))
    for h, utc in enumerate(ALL_HOURS):
        date = utc[:10]; hh = utc[11:13]
        fn = Path(wrf_root) / f"wrfout_d04_{date}_{hh}:00:00"
        if not fn.exists():
            raise FileNotFoundError(fn)
        n_files += 1
        with Dataset(fn) as nc:
            v = nc.variables
            if "PH" not in v or "PHB" not in v or "HGT" not in v:
                raise RuntimeError("missing dynamic height variable")
            ts = [str(chartostring(t)).strip() for t in v["Times"][:]]
            wtime = utc.replace("T", "_")
            ti = [i for i, t in enumerate(ts) if t == wtime]
            if len(ti) != 1:
                raise RuntimeError(f"hourly time {wtime} not unique in {fn} (n={len(ti)}, {ts[:2]})")
            ti = ti[0]
            rp = v["PH"][ti]; rpb = v["PHB"][ti]; rh = v["HGT"][ti]
            mp = np.ma.getmaskarray(rp); mpb = np.ma.getmaskarray(rpb); mh = np.ma.getmaskarray(rh)
            ph = np.asarray(rp, dtype=np.float64); phb = np.asarray(rpb, dtype=np.float64)
            hgt = np.asarray(rh, dtype=np.float64)
            n_masked = int(mp.sum() + mpb.sum() + mh.sum())
            n_nan = int(np.isnan(ph).sum() + np.isnan(phb).sum() + np.isnan(hgt).sum())
            n_def = int((ph == df32).sum() + (phb == df32).sum() + (hgt == df32).sum())
            hasfill = any(hasattr(v[n], "_FillValue") or hasattr(v[n], "missing_value") for n in ("PH", "PHB", "HGT"))
            zif = (ph + phb) / 9.81 - hgt
            zm = (zif[:-1] + zif[1:]) / 2.0
            zm23 = zm[:23]
            idxd, wd = build_agl_table(zm23, TARGET_AGL, True)
            idxd = np.asarray(idxd, dtype=np.int16); wd = np.asarray(wd, dtype=np.float32)
            idx_all[h] = idxd; w_all[h] = wd
            idxi, wi = build_agl_table(zif[:24], TARGET_AGL, False)
            idxi = np.asarray(idxi, dtype=np.int16); wi = np.asarray(wi, dtype=np.float32)
            idxi_all[h] = idxi; wi_all[h] = wi
            if (idxi < -2).any() or (idxi == -1).any():
                raise RuntimeError("dynamic interface idx below 0")
            if not ((wi >= 0) & (wi <= 1) & np.isfinite(wi)).all():
                raise RuntimeError("dynamic interface weight out of range")
            ch = idxd[1:9] != static_ref["idx_m"][1:9]
            n_ch_500 = int((idxd[8] != static_ref["idx_m"][8]).sum())
            bc = np.bincount(idxd[8].ravel())
            same = int(((idxd[1] == idxd[2]) & (idxd[2] == idxd[3])).sum())
            wsum_err = float(np.max(np.abs(wd[1:9].astype(np.float64) +
                                            (1.0 - wd[1:9].astype(np.float64)) - 1.0)))
            rows.append({"utc": utc, "fold": FOLD_OF[utc], "times_ok": True,
                         "n_masked": n_masked, "n_nan": n_nan, "n_defaultfill": n_def,
                         "has_fill_attr": bool(hasfill),
                         "n_idx_minus1": int((idxd == -1).sum()),
                         "n_idx_minus2": int((idxd == -2).sum()),
                         "n_idx_lt_minus2": int((idxd < -2).sum()),
                         "n_idx_gt_nlev2": int((idxd > 21).sum()),
                         "n_idx_changed_8": int(ch.sum()),
                         "n_idx_changed_500": n_ch_500,
                         "frac_idx_changed_500": n_ch_500 / 11880.0,
                         "idx500_mode": int(np.argmax(bc)),
                         "n_idx500_mode": int(bc.max()),
                         "n_same_bracket_30_50_70": same,
                         "frac_same_bracket_30_50_70": same / 11880.0,
                         "n_valid_8h_11880": int((idxd[1:9] >= -2).all(axis=0).sum()),
                         "w_min": float(wd.min()), "w_max": float(wd.max()),
                         "w_sum_max_err": wsum_err,
                         "mono_mass23": bool((np.diff(zm23, axis=0) > 0).all())})
    if n_files != 672 or len(rows) != 672:
        raise RuntimeError(f"expected 672 files/672 hours, got {n_files}/{len(rows)}")
    return idx_all, w_all, idxi_all, wi_all, pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round3-root", required=True)
    ap.add_argument("--v2-root", required=True)
    ap.add_argument("--wrf-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dyn-cache", required=True)
    ap.add_argument("--task-start", default="2027-01-02T07:39:03Z")
    ap.add_argument("--budget-seconds", type=int, default=1800)
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--resume-csv", action="store_true")
    args = ap.parse_args()
    task_start = datetime.strptime(args.task_start, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    deadline = task_start.timestamp() + args.budget_seconds

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    r3 = Path(args.round3_root); v2 = Path(args.v2_root)
    ev = load_165().load_eval_module()
    ev90 = ev.ev90()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()

    def remaining():
        if time.time() >= deadline:
            raise RuntimeError("30-min budget exhausted")

    # freeze before any GPU use: script hash, weights, scoring rules
    r3h = load_165().checkpoint_hashes(r3, "R3"); v2h = load_165().checkpoint_hashes(v2, "V2")
    for ver, root, hh in (("R3", r3, r3h), ("V2", v2, v2h)):
        for f in FOLDS:
            got = sha_file(load_165().ckpt_path(root, ver, f))
            if got != hh[f]:
                raise RuntimeError(f"checkpoint hash mismatch {ver}{f}")
    freeze = {
        "task": "Round 43 V3-B3 full 672h static/dynamic AGL paired scoring",
        "task_start": args.task_start, "budget_seconds": args.budget_seconds,
        "script": str(HERE.name), "script_sha256": sha_file(HERE),
        "weights_sha256": {"R3": r3h, "V2": v2h},
        "rules": {
            "hours": "672 UTC hours 2020-07-04T00:00:00 .. 2020-07-31T23:00:00",
            "scopes": SCOPES, "thresholds_percent": list(THRESHOLDS),
            "wind_8": HEIGHTS[1:9], "shear7": PAIRS7,
            "six": "30-70 direct + 70-100,100-150,150-200,200-300,300-500",
            "direct30_70": "((e_u70-e_u30)/40)^2 + ((e_v70-e_v30)/40)^2",
            "gate": "same batch/order/weights/precision; no retraining; one GPU",
            "budget": "1800 s total from task_start including preflight and inference",
        },
    }
    (out / "v3_height_full_freeze.json").write_text(json.dumps(freeze, indent=2, ensure_ascii=False))

    # static tables and fold/v2 consistency
    static = {}
    ctxs = {}
    for f in FOLDS:
        cp = load_165().config_paths(r3, "R3", f)
        cfg = ev.load_dataset_config(str(cp))
        ctx = ev.build_static_ctx(cfg, torch.device("cpu"))
        static[f] = ctx["tables"]; ctxs[f] = ctx
        cv = ev.load_dataset_config(str(load_165().config_paths(v2, "V2", f)))
        if not bool(getattr(cv.data, "return_agl_tables", False)):
            raise RuntimeError("V2 return_agl_tables not true")
        ctv = ev.build_static_ctx(cv, torch.device("cpu"))
        for k in ("idx_m", "w_m", "idx_i", "w_i"):
            if not np.array_equal(static[f][k], ctv["tables"][k]):
                raise RuntimeError(f"static table differs across models fold{f} {k}")
    for f in FOLDS[1:]:
        for k in ("idx_m", "w_m", "idx_i", "w_i"):
            if not np.array_equal(static[1][k], static[f][k]):
                raise RuntimeError("static tables differ across folds")

    # CPU preflight: all 672 dynamic tables
    if not args.preflight_only and Path(args.dyn_cache).exists():
        # only reuse our own cache (shape-checked below)
        z = np.load(args.dyn_cache)
        idx_all = z["idx_m"]; w_all = z["w_m"]; idxi_all = z["idx_i"]; wi_all = z["w_i"]
        geom = pd.read_csv(out / "v3_height_full_geometry.csv")
    else:
        idx_all, w_all, idxi_all, wi_all, geom = build_dynamic(ev, Path(args.wrf_root), static[1])
    geom.to_csv(out / "v3_height_full_geometry.csv", index=False)
    checks = {}
    checks["n_hours_672"] = len(geom) == 672
    checks["folds_168"] = all((geom["fold"] == f).sum() == 168 for f in FOLDS)
    checks["all_times_ok"] = bool(geom["times_ok"].all())
    checks["n_masked_zero"] = int(geom["n_masked"].sum()) == 0
    checks["n_nan_zero"] = int(geom["n_nan"].sum()) == 0
    checks["n_defaultfill_zero"] = int(geom["n_defaultfill"].sum()) == 0
    checks["no_fill_attrs"] = not bool(geom["has_fill_attr"].any())
    checks["idx_minus1_zero"] = int(geom["n_idx_minus1"].sum()) == 0
    checks["idx_lt_minus2_zero"] = int(geom["n_idx_lt_minus2"].sum()) == 0
    checks["idx_gt21_zero"] = int(geom["n_idx_gt_nlev2"].sum()) == 0
    checks["all_valid_11880"] = bool((geom["n_valid_8h_11880"] == 11880).all())
    checks["all_w_in_0_1"] = bool(geom["w_min"].min() >= 0 and geom["w_max"].max() <= 1)
    checks["mono_all"] = bool(geom["mono_mass23"].all())
    checks["w_sum_err_all"] = float(geom["w_sum_max_err"].max())
    checks["w_sum_err_ok"] = checks["w_sum_err_all"] < 1e-12
    checks["n_idx_changed_500_total"] = int(geom["n_idx_changed_500"].sum())
    checks["frac_idx_changed_500"] = float(geom["n_idx_changed_500"].sum() / (672 * 11880))
    checks["n_hours_500_changed"] = int((geom["n_idx_changed_500"] > 0).sum())
    checks["idx500_mode_counts"] = {str(int(k)): int(v) for k, v in geom["idx500_mode"].value_counts().sort_index().items()}
    checks["same_30_50_70_frac_min"] = float(geom["frac_same_bracket_30_50_70"].min())
    checks["same_30_50_70_frac_max"] = float(geom["frac_same_bracket_30_50_70"].max())
    checks["n_idx_changed_8_total"] = int(geom["n_idx_changed_8"].sum())
    checks["frac_idx_changed_8"] = float(geom["n_idx_changed_8"].sum() / (672 * 11880))
    checks["n_hours_same3_incomplete"] = int((geom["frac_same_bracket_30_50_70"] < 1).sum())
    checks["elapsed_cpu_s"] = time.time() - t0
    if not all(checks[k] for k in ("n_hours_672", "folds_168", "all_times_ok", "n_masked_zero", "n_nan_zero",
                                  "n_defaultfill_zero", "no_fill_attrs", "idx_minus1_zero", "idx_lt_minus2_zero",
                                  "idx_gt21_zero", "all_valid_11880", "all_w_in_0_1", "mono_all", "w_sum_err_ok")):
        (out / "v3_height_full_preflight_checks.json").write_text(json.dumps(checks, indent=2))
        raise RuntimeError("preflight failed: see checks")
    if args.preflight_only:
        (out / "v3_height_full_preflight_checks.json").write_text(json.dumps(checks, indent=2))
        print(json.dumps(checks, indent=2)); return
    np.savez(args.dyn_cache, idx_m=idx_all, w_m=w_all, idx_i=idxi_all, w_i=wi_all)
    (out / "v3_height_full_preflight_checks.json").write_text(json.dumps(checks, indent=2))

    # loaders: all 168 per fold, original batch size 2 and order
    orders = {}; chosen_batches = {}
    for ver, root in (("R3", r3), ("V2", v2)):
        for f in FOLDS:
            cfg = ev.load_dataset_config(str(load_165().config_paths(root, ver, f)))
            loader = ev.build_loader(cfg, "test")
            ds = loader.dataset
            if len(ds) != 168 or getattr(loader, "batch_size", None) != 2:
                raise RuntimeError("unexpected loader size/batch_size")
            ps = [Path(p).name.split("_")[-1].split(".")[0] for p in ds.ps]
            orders[(ver, f)] = [load_165().utc_from_stamp(p) for p in ps]
    for f in FOLDS:
        if orders[("R3", f)] != orders[("V2", f)] or set(orders[("R3", f)]) != set(ALL_HOURS[(f-1)*168:f*168]):
            raise RuntimeError("loader order differs or hour set mismatch")
        if orders[("R3", f)] != ALL_HOURS[(f-1)*168:f*168]:
            raise RuntimeError("fold hour order is not chronological")
    checks["loader_order_same_chronological"] = True

    if args.resume_csv:
        wdf=pd.read_csv(out/"v3_height_full_hourly_wind.csv")
        sdf=pd.read_csv(out/"v3_height_full_hourly_shear.csv")
        ddf=pd.read_csv(out/"v3_height_full_direct30-70.csv")
        call_n=672
    else:
        masks = {s: np.ones((NLEV, 99, 120), dtype=bool) for s in aglmod.STRATA}
        wind_rows = []; sh_rows = []; d_rows = []
        seen = set(); call_n = 0

        def denorm(t, sigma, y0=False):
            tt = torch.from_numpy(np.asarray(t, dtype=np.float32))
            fun = ev90.split_denorm_y0 if y0 else ev90.split_denorm
            oo = fun(tt, list(range(23)), sigma)
            return tuple(x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x) for x in oo)

        for ver, root in (("R3", r3), ("V2", v2)):
            for f in FOLDS:
                cfg = ev.load_dataset_config(str(load_165().config_paths(root, ver, f)))
                loader = ev.build_loader(cfg, "test")
                sigma = ctxs[f]["sigma"]
                pred = ev.build_predictor("reg", cfg, torch.device("cuda:0"),
                                          str(load_165().ckpt_path(root, ver, f)), "model", 1, 78269)
                cur = 0
                for bi, batch in enumerate(loader):
                    nb = int(batch["y"].shape[0]); ids = list(range(cur, cur + nb)); cur += nb
                    remaining()
                    x = batch["x"].cuda(); y = batch["y"].cuda(); y0 = batch["y0"].cuda()
                    with torch.inference_mode():
                        smp = pred(bi, ev90.pad16(y0), ev90.pad16(x))[0, :, :, :100, :121].detach().float().cpu().numpy()
                    call_n += 1
                    yn = y.detach().float().cpu().numpy(); y0n = y0.detach().float().cpu().numpy()
                    for j, idx in enumerate(ids):
                        utc = orders[(ver, f)][idx]
                        if utc in seen:  # B0/R3/V2 share; seen only across ver after tables done
                            pass
                        tr = yn[j]; b0t = y0n[j]; pr = smp[j]
                        tu, tv, tw, tu10, tv10 = denorm(tr, sigma, False)
                        bu, bv, bw, bu10, bv10 = denorm(b0t, sigma, True)
                        pu, pv, pw, pu10, pv10 = denorm(pr, sigma, False)
                        tm = aglmod.destagger_canvas(tu, tv, tw, tu10, tv10, mass_shape=(99, 120))
                        bm = aglmod.destagger_canvas(bu, bv, bw, bu10, bv10, mass_shape=(99, 120))
                        pm = aglmod.destagger_canvas(pu, pv, pw, pu10, pv10, mass_shape=(99, 120))
                        for tn, tb in (("static", static[f]), ("dynamic", {"idx_m": idx_all[H2I[utc]], "w_m": w_all[H2I[utc]], "idx_i": idxi_all[H2I[utc]], "w_i": wi_all[H2I[utc]]})):
                            tfld = aglmod.agl_fields(*tm, tb)
                            if not all(np.isfinite(a).all() for a in tfld):
                                raise RuntimeError("nonfinite truth")
                            pfld = aglmod.agl_fields(*pm, tb); bfld = aglmod.agl_fields(*bm, tb)
                            for meth, fld in (("B0", bfld), (ver, pfld)):
                                acc = aglmod.new_acc(NLEV)
                                aglmod.accum_hour(acc, fld[0], fld[1], fld[2], tfld[0], tfld[1], tfld[2], masks)
                                acs = aglmod.new_acc_shear(8)
                                aglmod.accum_hour_shear(acs, fld[0], fld[1], tfld[0], tfld[1], masks)
                                n = acc[:, 0, 0]; sse = acc[:, 0, 1]
                                ns = acs[:, 0, 0]; ss = acs[:, 0, 1]
                                if int(round(n[1:].min())) != 11880 or int(round(ns[1:].min())) != 11880:
                                    raise RuntimeError("n not 11880")
                                for k in range(8):
                                    wind_rows.append({"utc": utc, "fold": f, "table": tn, "method": meth,
                                                      "height_m": HEIGHTS[k+1], "n": int(round(n[k+1])),
                                                      "sse": float(sse[k+1]), "rmse": float(np.sqrt(sse[k+1]/n[k+1]))})
                                for k in range(1, 8):
                                    sh_rows.append({"utc": utc, "fold": f, "table": tn, "method": meth,
                                                    "pair": PAIRS7[k-1], "lower_m": HEIGHTS[k], "upper_m": HEIGHTS[k+1],
                                                    "dz_m": float(DZ[k]), "n": int(round(ns[k])), "sse": float(ss[k]),
                                                    "rmse": float(np.sqrt(ss[k]/ns[k]))})
                                e30u=fld[0][1]-tfld[0][1]; e30v=fld[1][1]-tfld[1][1]
                                e70u=fld[0][3]-tfld[0][3]; e70v=fld[1][3]-tfld[1][3]
                                du=(e70u-e30u)/40.0; dv=(e70v-e30v)/40.0
                                dsse=float(np.sum(du*du+dv*dv)); dn=int(du.size)
                                d_rows.append({"utc": utc, "fold": f, "table": tn, "method": meth,
                                               "pair": "30-70direct", "lower_m": 30, "upper_m": 70, "dz_m": 40.0,
                                               "n": dn, "sse": dsse, "rmse": float(np.sqrt(dsse/dn))})
                    remaining()
                    if call_n % 24 == 0:
                        print(f"PROGRESS calls={call_n} ver={ver} fold={f} batch={bi} elapsed={time.time()-t0:.0f}s", flush=True)
                del pred; torch.cuda.empty_cache()
    if call_n != 672:
        raise RuntimeError(f"expected 672 forward calls got {call_n}")
    if not args.resume_csv:
        wdf = pd.DataFrame(wind_rows); sdf = pd.DataFrame(sh_rows); ddf = pd.DataFrame(d_rows)
    wkey = ["utc","fold","table","method","height_m"]; skey = ["utc","fold","table","method","pair"]
    bdup = wdf[wdf.method=="B0"].groupby(wkey)[["n","sse"]].nunique()
    bsame = bool((bdup.to_numpy() <= 1).all() and len(bdup)==672*2*8)
    sdup = sdf[sdf.method=="B0"].groupby(skey)[["n","sse"]].nunique()
    sames = bool((sdup.to_numpy() <= 1).all() and len(sdup)==672*2*7)
    wdf=wdf.drop_duplicates(subset=wkey); sdf=sdf.drop_duplicates(subset=skey); ddf=ddf.drop_duplicates(subset=skey)
    wdf.to_csv(out/"v3_height_full_hourly_wind.csv", index=False)
    sdf.to_csv(out/"v3_height_full_hourly_shear.csv", index=False)
    ddf.to_csv(out/"v3_height_full_direct30-70.csv", index=False)
    checks["b0_same_across_models_wind"]=bsame; checks["b0_same_across_models_shear"]=sames
    checks["n_calls_672"] = call_n == 672
    checks["n_wind_rows"] = len(wdf)==672*2*3*8
    checks["n_shear_rows"] = len(sdf)==672*2*3*7
    checks["n_direct_rows"] = len(ddf)==672*2*3
    checks["all_rmse_finite"] = bool(np.isfinite(wdf.rmse).all() and np.isfinite(sdf.rmse).all() and np.isfinite(ddf.rmse).all())
    checks["all_n_11880"] = bool((wdf.n==11880).all() and (sdf.n==11880).all() and (ddf.n==11880).all())

    # summary scopes/metrics
    sumrows=[]
    wmasks=dict(scope_mask(wdf)); smasks=dict(scope_mask(sdf)); dmasks=dict(scope_mask(ddf))
    for sc in SCOPES:
        ss=wdf[wmasks[sc]]; sds=sdf[smasks[sc]]; dds=ddf[dmasks[sc]]
        for (tb,me),g in ss.groupby(["table","method"]):
            for h in HEIGHTS[1:9]:
                x=g[g.height_m==h]; n=int(x.n.sum()); s=float(x.sse.sum())
                sumrows.append({"scope":sc,"table":tb,"method":me,"metric":f"wind_{h}","n":n,"sse":s,"rmse":float(np.sqrt(s/n))})
            x=g; n=int(x.n.sum()); s=float(x.sse.sum())
            sumrows.append({"scope":sc,"table":tb,"method":me,"metric":"wind_8h","n":n,"sse":s,"rmse":float(np.sqrt(s/n))})
            sg=sds[(sds.table==tb)&(sds.method==me)]
            for pn in PAIRS7:
                x=sg[sg.pair==pn]; n=int(x.n.sum()); s=float(x.sse.sum())
                sumrows.append({"scope":sc,"table":tb,"method":me,"metric":"shear_"+pn.replace("-","_"),"n":n,"sse":s,"rmse":float(np.sqrt(s/n))})
            for nm, ps in (("adj7",PAIRS7),("70_500",PAIRS7[2:])):
                x=sg[sg.pair.isin(ps)]; n=int(x.n.sum()); s=float(x.sse.sum())
                sumrows.append({"scope":sc,"table":tb,"method":me,"metric":nm,"n":n,"sse":s,"rmse":float(np.sqrt(s/n))})
            dd=dds[(dds.table==tb)&(dds.method==me)]; n=int(dd.n.sum()); s=float(dd.sse.sum())
            sumrows.append({"scope":sc,"table":tb,"method":me,"metric":"direct30_70","n":n,"sse":s,"rmse":float(np.sqrt(s/n))})
            n6=int(sg[sg.pair.isin(PAIRS7[2:])].n.sum())+n
            s6=float(sg[sg.pair.isin(PAIRS7[2:])].sse.sum())+s
            sumrows.append({"scope":sc,"table":tb,"method":me,"metric":"six_direct","n":n6,"sse":s6,"rmse":float(np.sqrt(s6/n6))})
    sm=pd.DataFrame(sumrows); sm.to_csv(out/"v3_height_full_summary.csv", index=False)

    # effect table; exact units: native RMSE deltas (not pp) + proper closed pairs
    eff=[]
    mets=["wind_30","wind_50","wind_70","wind_100","wind_150","wind_200","wind_300","wind_500","wind_8h",
          "adj7","70_500","six_direct","direct30_70"]+["shear_"+p.replace("-","_") for p in PAIRS7]
    for sc in SCOPES:
        for mt in mets:
            q=sm[(sm.scope==sc)&(sm.metric==mt)]
            get=lambda tb,me: float(q[(q.table==tb)&(q.method==me)].rmse.iloc[0])
            r3s=get("static","R3"); r3d=get("dynamic","R3"); v2s=get("static","V2"); v2d=get("dynamic","V2"); b0s=get("static","B0"); b0d=get("dynamic","B0")
            eff.append({"scope":sc,"metric":mt,
                        "R3_static":r3s,"R3_dynamic":r3d,"V2_static":v2s,"V2_dynamic":v2d,"B0_static":b0s,"B0_dynamic":b0d,
                        "R3_dynamic_minus_static":r3d-r3s,"V2_dynamic_minus_static":v2d-v2s,
                        "R3_dyn_vs_static_pct":100*(r3d/r3s-1),"V2_dyn_vs_static_pct":100*(v2d/v2s-1),
                        "V2_vs_R3_static_pct":100*(v2s/r3s-1),"V2_vs_R3_dynamic_pct":100*(v2d/r3d-1),
                        "V2_vs_R3_dyn_minus_static_pp":100*(v2d/r3d-1)-100*(v2s/r3s-1)})
    ed=pd.DataFrame(eff); ed.to_csv(out/"v3_height_full_effects.csv", index=False)

    # qualification/reversal: common endpoint-qualified hours (round-40 logic)
    wl = wdf.pivot_table(index=['utc','fold','table','method'], columns='height_m', values='rmse')
    sl = sdf.set_index(['utc','fold','table','method','pair'])['rmse'].unstack('pair')
    dl = ddf.set_index(['utc','fold','table','method'])['rmse']
    qrows=[]; qsum=[]
    for tb in ('static','dynamic'):
        d60 = dl.xs(tb, level='table')
        for me in ('R3','V2'):
            pass
        for th in THRESHOLDS:
            wQ={}
            for me in ('R3','V2'):
                q={}
                for h in HEIGHTS[1:9]:
                    rm=wl.xs((tb,me),level=('table','method'))[h]
                    b0=wl.xs((tb,'B0'),level=('table','method'))[h]
                    q[h]=100*(1-rm/b0)>th
                wQ[me]=pd.DataFrame(q)
            for setn in ('seven','six'):
                if setn=='seven':
                    items=[(HEIGHTS[k],HEIGHTS[k+1],PAIRS7[k-1],False) for k in range(1,8)]
                else:
                    items=[(30,70,'30-70direct',True)]+[(HEIGHTS[k],HEIGHTS[k+1],PAIRS7[k-1],False) for k in range(3,8)]
                for low,up,nm,is_direct in items:
                    if is_direct:
                        g={me:100*(1-dl.xs((tb,me),level=('table','method'))/dl.xs((tb,'B0'),level=('table','method'))) for me in ('R3','V2')}
                    else:
                        g={me:100*(1-sl.xs((tb,me),level=('table','method'))[nm]/sl.xs((tb,'B0'),level=('table','method'))[nm]) for me in ('R3','V2')}
                    qo=wQ['R3'][low]&wQ['R3'][up]; qn=wQ['V2'][low]&wQ['V2'][up]
                    for sc in SCOPES:
                        maskfm=np.ones(len(g['R3']),bool)
                        if sc.startswith('fold'): maskfm=(g['R3'].index.get_level_values('fold')==int(sc[-1]))
                        elif sc=='last48': maskfm=g['R3'].index.get_level_values('utc').isin(LAST48)
                        elif sc=='drop_last2': maskfm=g['R3'].index.get_level_values('utc').isin(DROP_LAST2)
                        qrows.append({'scope':sc,'table':tb,'set':setn,'threshold_pct':th,'item':nm,
                          'n':int(maskfm.sum()),'n_q_old':int((qo&maskfm).sum()),'n_q_new':int((qn&maskfm).sum()),
                          'n_common':int((qo&qn&maskfm).sum()),
                          'n_joint_improve':int((qo&qn&(g['V2']>th)&maskfm).sum()),
                          'n_strict_reversal':int((qo&qn&(g['V2']<-th)&maskfm).sum())})
                # set aggregate: all items both endpoint-qualified, and set RMSE gain
                qold=np.ones(len(g['R3']),bool); qnew=np.ones(len(g['R3']),bool)
                so={me:np.zeros(len(g['R3'])) for me in ('R3','V2')}; sb=np.zeros(len(g['R3']))
                for low,up,nm,isdirect in items:
                    qold &= (wQ['R3'][low]&wQ['R3'][up]).to_numpy(); qnew &= (wQ['V2'][low]&wQ['V2'][up]).to_numpy()
                    if isdirect:
                        for me in ('R3','V2'):
                            x=dl.xs((tb,me),level=('table','method')); so[me]+= (x*11880).to_numpy()
                        sb += (dl.xs((tb,'B0'),level=('table','method'))*11880).to_numpy()
                    else:
                        for me in ('R3','V2'):
                            x=sl.xs((tb,me),level=('table','method'))[nm]; so[me]+=(x**2*11880).to_numpy()
                        sb += (sl.xs((tb,'B0'),level=('table','method'))[nm]**2*11880).to_numpy()
                gs={me:100*(1-np.sqrt(so[me]/sb)) for me in ('R3','V2')}
                for sc in SCOPES:
                    maskfm=np.ones(len(gs['R3']),bool)
                    if sc.startswith('fold'): maskfm=(g['R3'].index.get_level_values('fold')==int(sc[-1]))
                    elif sc=='last48': maskfm=g['R3'].index.get_level_values('utc').isin(LAST48)
                    elif sc=='drop_last2': maskfm=g['R3'].index.get_level_values('utc').isin(DROP_LAST2)
                    common=qold&qnew&maskfm
                    qsum.append({'scope':sc,'table':tb,'set':setn,'threshold_pct':th,
                      'n':int(maskfm.sum()),'n_q_old_all':int((qold&maskfm).sum()),'n_q_new_all':int((qnew&maskfm).sum()),
                      'n_common':int(common.sum()),'n_common_new_joint':int((common&(gs['V2']>th)).sum()),
                      'set_gain_R3_pct':float(gs['R3'][maskfm].mean()),'set_gain_V2_pct':float(gs['V2'][maskfm].mean()),
                      'n_common_new_negative':int((common&(gs['V2']<0)).sum()),
                      'n_common_new_strict_reversal':int((common&(gs['V2']<-th)).sum())})
    qd=pd.DataFrame(qrows); qd.to_csv(out/'v3_height_full_qualification.csv',index=False)
    qs=pd.DataFrame(qsum); qs.to_csv(out/'v3_height_full_qualification_summary.csv',index=False)
    print('QUAL',len(qd),len(qs),flush=True)

    # checks against round-42 12-hour outputs
    oldw=pd.read_csv(ROOT/'results/phase10/v3_height_score_20270102T072525Z/v3_height_score_hourly_wind.csv')
    olds=pd.read_csv(ROOT/'results/phase10/v3_height_score_20270102T072525Z/v3_height_score_hourly_shear.csv')
    oldd=pd.read_csv(ROOT/'results/phase10/v3_height_score_20270102T072525Z/v3_height_score_direct30-70.csv')
    mw=oldw.merge(wdf,on=['utc','fold','table','method','height_m'],suffixes=('_42','_43'))
    olds7=olds[olds['pair'].isin(PAIRS7)]
    ms=olds7.merge(sdf,on=['utc','fold','table','method','pair'],suffixes=('_42','_43'))
    md=oldd.merge(ddf,on=['utc','fold','table','method','pair'],suffixes=('_42','_43'))
    checks['r42_wind_rows_matched']=len(mw)==len(oldw)
    checks['r42_shear_rows_matched']=len(ms)==len(olds7) and len(olds7)==504
    checks['r42_direct_rows_matched']=len(md)==len(oldd)
    checks['r42_wind_max_abs_rmse']=float(np.max(np.abs(mw.rmse_42-mw.rmse_43))) if len(mw) else 999
    checks['r42_shear_max_abs_rmse']=float(np.max(np.abs(ms.rmse_42-ms.rmse_43))) if len(ms) else 999
    checks['r42_direct_max_abs_rmse']=float(np.max(np.abs(md.rmse_42-md.rmse_43))) if len(md) else 999
    checks['r42_wind_within_1e5']=checks['r42_wind_max_abs_rmse']<=1e-5
    checks['r42_shear_within_1e6']=checks['r42_shear_max_abs_rmse']<=1e-6

    # checks against archives for static table (all hours); n and SSE via RMSE
    arch=[]; aw=0.0; as_=0.0
    for ver,root in (('R3',r3),('V2',v2)):
        for f in FOLDS:
            p0=root/'results/phase10'/('round3_20261231T115816Z' if ver=='R3' else 'v2_shear_run_20270101T101755Z')/f'fold{f}/test'
            pp=sorted(p0.glob('*_perhour.npz'))
            if len(pp)!=1: raise FileNotFoundError(p0)
            z=np.load(pp[0])
            hh=z['hours'].astype(str).tolist()
            for u in ALL_HOURS[(f-1)*168:f*168]:
                i=hh.index(u)
                wv=wl.xs((u,'static',ver),level=('utc','table','method')); sv=sl.xs((u,'static',ver),level=('utc','table','method'))
                oww=np.sqrt(z['acc_agl'][i,1:9,0,1]/z['acc_agl'][i,1:9,0,1].sum()*z['acc_agl'][i,1:9,0,0]) if False else None
                oldn=z['acc_agl'][i,1:9,0,0]; oldsse=z['acc_agl'][i,1:9,0,1]
                neww=wv[list(HEIGHTS[1:9])].to_numpy()
                oldrmse=np.sqrt(oldsse/oldn); newrmse=np.asarray(neww).ravel()
                # 11880 is n; archive n safe below
                if not (oldn==11880).all(): raise RuntimeError('archive n not 11880')
                aw=max(aw,float(np.max(np.abs(newrmse-oldrmse))))
                # shear 7 only
                pn=PAIRS7
                oldss=z['acc_sh'][i,1:8,0,1]; newss=sv[pn].to_numpy()
                newss=np.asarray(newss).ravel(); oldss=np.asarray(oldss).ravel()
                as_=max(as_,float(np.max(np.abs(newss-np.sqrt(oldss/11880)))))
                arch.append({'version':ver,'fold':f,'utc':u,'max_wind_rmse_absdiff':float(np.max(np.abs(newrmse-oldrmse))),
                             'max_shear_rmse_absdiff':float(np.max(np.abs(newss-np.sqrt(oldss/11880))))})
    pd.DataFrame(arch).to_csv(out/'v3_height_full_static_archive_check.csv',index=False)
    checks['static_archive_wind_max_abs_rmse']=aw; checks['static_archive_shear_max_abs_rmse']=as_
    checks['static_archive_wind_pass_1e5']=aw<=1e-5; checks['static_archive_shear_pass_1e6']=as_<=1e-6

    meta={'task':'Round 43 V3-B3 full 672h static/dynamic AGL paired scoring',
          'task_start':args.task_start,'budget_seconds':args.budget_seconds,
          'elapsed_s':time.time()-t0,'n_forward_calls':call_n,'n_weight_updates':0,
          'device':torch.cuda.get_device_name(0),'torch':torch.__version__,
          'peak_gpu_alloc_bytes':int(torch.cuda.max_memory_allocated()),
          'note':'dynamic height table is post-hoc scoring only.'}
    (out/'v3_height_full_meta.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2))
    (out/'v3_height_full_checks.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2))
    print(json.dumps({'elapsed_s':meta['elapsed_s'],'checks':checks},ensure_ascii=False,indent=2))
    print('wrote',out)

if __name__=='__main__':
    main()
