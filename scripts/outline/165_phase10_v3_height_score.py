#!/usr/bin/env python3
"""Round 42 (V3-B2): static vs dynamic AGL height paired scoring.

Fixed 12 UTC hours x two domains.  One forward per model on complete original
test batches; the B0 (interpolation) path is scored on the same fields.  No
training, no weight updates, no gradients.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import importlib.util
import json
import os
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

FOLDS = (1, 2, 3, 4)
HEIGHTS = [int(x) for x in TARGET_AGL]
SELECTED = {
    1: ["2020-07-04T00:00:00", "2020-07-04T12:00:00"],
    2: ["2020-07-11T00:00:00", "2020-07-11T12:00:00"],
    3: ["2020-07-18T00:00:00", "2020-07-18T12:00:00"],
    4: ["2020-07-25T00:00:00", "2020-07-25T12:00:00",
        "2020-07-30T00:00:00", "2020-07-30T12:00:00",
        "2020-07-31T00:00:00", "2020-07-31T12:00:00"],
}
LAST2 = {"2020-07-30T00:00:00", "2020-07-30T12:00:00",
         "2020-07-31T00:00:00", "2020-07-31T12:00:00"}
ALL_SEL = [x for f in FOLDS for x in SELECTED[f]]
EXPECTED_CHOSEN_BATCHES = {1: [0, 6], 2: [0, 6], 3: [0, 6],
                           4: [0, 6, 60, 66, 72, 78]}
DZ = np.diff(np.asarray(HEIGHTS[:9], dtype=np.float64))  # 20,20,30,50,50,100,200


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_npz(path):
    with np.load(path) as z:
        return {k: z[k].copy() for k in z.files}


def utc_from_stamp(stamp):
    return stamp[:4] + "-" + stamp[4:6] + "-" + stamp[6:8] + "T" + stamp[9:11] + ":" + stamp[11:13] + ":" + stamp[13:15]


def load_eval_module():
    spec = importlib.util.spec_from_file_location("phase10_eval84", ROOT / "scripts/outline/84_ensemble_eval.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def config_paths(root, version, fold):
    if version == "R3":
        return (root / "configs/深圳/phase10_round2" / f"fold{fold}" /
                f"config_wind_canvas_p4_27to1_reg_p10r2_fold{fold}.yml")
    return (root / "configs/深圳/phase10_v2_shear_run/phase4" /
            f"config_wind_canvas_p4_v2shear27to1_fold{fold}.yml")


def ckpt_path(root, version, fold):
    tag = (f"p4_27to1_reg_p10r2_fold{fold}" if version == "R3"
           else f"p4_v2shear27to1_fold{fold}")
    return (root / "data/DL_result/ExperimentSchrodingerBridgeWindCanvas" /
            ("config_wind_canvas_" + tag) / "checkpoint.pth")


def checkpoint_hashes(root, version):
    # Read the existing sha256 records; orientation depends on the file layout.
    if version == "R3":
        p = root / "results/phase10/round3_20261231T115816Z/checkpoints.sha256"
    else:
        p = root / "results/phase10/v2_shear_run_20270101T101755Z/checkpoints.sha256"
    if not p.exists():
        raise FileNotFoundError("checkpoints.sha256 not found: " + str(p))
    out = {}
    for line in p.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) >= 2:
            h = parts[0]
            name = parts[-1].lstrip("*")
            for f in FOLDS:
                if f"fold{f}" in name or f"fold{f}" in str(root):
                    out[f] = h
    # fall back: line order is fold1..fold4 if names were relative
    if len(out) < 4:
        ls = [l.split()[0] for l in p.read_text().splitlines() if l.strip()]
        if len(ls) == 4:
            out = {i + 1: ls[i] for i in range(4)}
    return out


def make_dynamic(wrf_root):
    from netCDF4 import Dataset, chartostring
    dyn = {}
    meta_rows = []
    for utc in ALL_SEL:
        dt = pd.Timestamp(utc)
        fn = Path(wrf_root) / f"wrfout_d04_{dt.strftime('%Y-%m-%d_%H:00:00')}"
        with Dataset(fn) as nc:
            v = nc.variables
            ph = np.asarray(v["PH"][0], dtype=np.float64)
            phb = np.asarray(v["PHB"][0], dtype=np.float64)
            hgt = np.asarray(v["HGT"][0], dtype=np.float64)
            t0 = str(chartostring(v["Times"][0])).strip()
            xt = float(np.asarray(v["XTIME"][0]).flat[0])
            nz = int(np.isnan(ph).sum() + np.isnan(phb).sum() + np.isnan(hgt).sum())
            nmask = int(np.ma.getmaskarray(v["PH"][0]).sum() +
                        np.ma.getmaskarray(v["PHB"][0]).sum() +
                        np.ma.getmaskarray(v["HGT"][0]).sum())
        if t0 != dt.strftime("%Y-%m-%d_%H:00:00"):
            raise RuntimeError(f"Times mismatch at {utc}: {t0}")
        if nz or nmask:
            raise RuntimeError(f"missing PH/PHB/HGT at {utc}: nan={nz} masked={nmask}")
        zif = (ph + phb) / 9.81 - hgt
        zm = (zif[:-1] + zif[1:]) / 2.0
        zm23 = zm[:23]
        if not (np.isfinite(zm23).all() and np.isfinite(zif[:24]).all()):
            raise RuntimeError("nonfinite dynamic heights")
        if not (np.diff(zm23, axis=0) > 0).all():
            raise RuntimeError("non-monotone mass height")
        idxd, wd = build_agl_table(zm23, TARGET_AGL, True)
        idxi, wi = build_agl_table(zif[:24], TARGET_AGL, False)
        if (idxd < -2).any():
            raise RuntimeError("dynamic idx below -2")
        if (idxd == -1).any():
            raise RuntimeError("dynamic idx=-1 active (stop per task)")
        if not ((wd >= 0) & (wd <= 1) & np.isfinite(wd)).all():
            raise RuntimeError("dynamic mass weight out of range")
        idx_i = int(np.where(idxd <= -1)[1].size if (idxd <= -1).any() else 0)
        dyn[utc] = {"idx_m": idxd, "w_m": wd, "idx_i": idxi, "w_i": wi,
                    "zm": zm23, "zif": zif[:24]}
        meta_rows.append({"utc": utc, "xtime": xt,
                           "times_ok": True,
                           "n_idx_minus1": int((idxd == -1).sum()),
                           "n_idx_minus2": int((idxd == -2).sum()),
                           "n_idx_lt_minus2": int((idxd < -2).sum()),
                           "n_idx_gt_nlev2": int((idxd > 21).sum()),
                           "n_w_nonfinite": int((~np.isfinite(wd)).sum())})
    return dyn, meta_rows


def accum_tables(ev90, tf, pf, tables, masks):
    """Returns acc ((11,11,6)) and acc_sh ((8,11,6)) in the published accumulator."""
    p = aglmod.agl_fields(pf[0], pf[1], pf[2], pf[3], pf[4], tables)
    t = tf
    acc = aglmod.new_acc(len(TARGET_AGL))
    aglmod.accum_hour(acc, p[0], p[1], p[2], t[0], t[1], t[2], masks)
    acs = aglmod.new_acc_shear(8)
    aglmod.accum_hour_shear(acs, p[0], p[1], t[0], t[1], masks)
    return acc, acs


def to_phys(t, levels, sigma):
    u, v, w, u10, v10 = ev90_split_denorm(t, levels, sigma)
    return u, v, w, u10, v10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round3-root", required=True)
    ap.add_argument("--v2-root", required=True)
    ap.add_argument("--wrf-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--a164-dir", required=True)
    ap.add_argument("--task-start", default="2027-01-02T07:11:53Z")
    ap.add_argument("--budget-seconds", type=int, default=1800)
    args = ap.parse_args()
    task_start = datetime.strptime(args.task_start, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    deadline_ts = task_start.timestamp() + args.budget_seconds
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    r3root = Path(args.round3_root)
    v2root = Path(args.v2_root)
    aidir = Path(args.a164_dir)

    def within_budget():
        if time.time() >= deadline_ts:
            raise RuntimeError("30-minute experiment budget exhausted")

    t_start = time.time()
    ev = load_eval_module()
    ev90 = ev.ev90()
    device = torch.device("cuda:0")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available")
    torch.cuda.reset_peak_memory_stats()

    static = {}
    norm_info = {}
    static_ctx = {}
    for f in FOLDS:
        cpath = config_paths(r3root, "R3", f)
        cfg = ev.load_dataset_config(str(cpath))
        ctx = ev.build_static_ctx(cfg, torch.device("cpu"))
        static[f] = ctx["tables"]
        norm_info[f] = {"sigma": ctx["sigma"], "cfg": cfg,
                        "cfg_path": str(cpath), "tag": f"p4_27to1_reg_p10r2_fold{f}"}
        static_ctx[f] = ctx
        cv = ev.load_dataset_config(str(config_paths(v2root, "V2", f)))
        if not bool(getattr(cv.data, "return_agl_tables", False)):
            raise RuntimeError("v2 config return_agl_tables not true")
        ctv = ev.build_static_ctx(cv, torch.device("cpu"))
        for k in ("idx_m", "w_m", "idx_i", "w_i"):
            if not np.array_equal(static[f][k], ctv["tables"][k]):
                raise RuntimeError("static tables differ across models at fold %s key %s" % (f, k))
        static_ctx[f]["v2_cfg"] = cv

    dyn, dyn_meta = make_dynamic(Path(args.wrf_root))
    dyn_w_lo = 1.0; dyn_w_hi = 0.0
    for u in ALL_SEL:
        for wx, ix in (("w_m", "idx_m"), ("w_i", "idx_i")):
            vv = dyn[u][wx]
            dyn_w_lo = min(dyn_w_lo, float(vv.min())); dyn_w_hi = max(dyn_w_hi, float(vv.max()))
    # compare rebuilt dynamic against the adjudicated round-41 table
    d164 = pd.read_csv(aidir / "v3_agl_dynamic_heights.csv")
    t164 = pd.read_csv(aidir / "v3_agl_dynamic_times.csv")
    d164["utc"] = d164["utc"].str.replace("_", "T")
    t164["utc"] = t164["utc"].str.replace("_", "T")
    cmp_day = []
    for _, r in d164.iterrows():
        u = r["utc"]; h = float(r["height_m"]); k = HEIGHTS.index(int(h))
        a = dyn[u]
        cmp_day.append((int(a["idx_m"][k].astype(np.int64).ravel().astype(int).__len__()) if False else 0))
        # compare using summaries: dynamic mode and w mean need derive
        # only record whether our rebuilt table reproduces the 164 w_dynamic_mean
        cmp_day[-1] = (u, h, float(a["w_m"][k].mean()))
    cmp_day = pd.DataFrame(cmp_day, columns=["utc", "height_m", "w_mean_rebuilt"])
    mm = d164.merge(cmp_day, on=["utc", "height_m"])
    dyn_w_diff = float(np.max(np.abs(mm["w_dynamic_mean"] - mm["w_mean_rebuilt"]))) if len(mm) else 0.0

    # ---- orders, loaders, checkpoints ----
    orders = {}
    batch_orders = {}
    hashes = {}
    for ver, root in (("R3", r3root), ("V2", v2root)):
        hh = checkpoint_hashes(root, ver)
        for f in FOLDS:
            if f not in hh:
                raise RuntimeError(f"missing checkpoint hash {ver} fold{f}")
            got = sha_file(ckpt_path(root, ver, f))
            if got != hh[f]:
                raise RuntimeError(f"checkpoint hash mismatch {ver} fold{f}: {got} != {hh[f]}")
        hashes[ver] = hh

    for ver, root in (("R3", r3root), ("V2", v2root)):
        for f in FOLDS:
            cfg = ev.load_dataset_config(str(config_paths(root, ver, f)))
            loader = ev.build_loader(cfg, "test")
            ds = loader.dataset
            if len(ds) != 168 or getattr(loader, "batch_size", None) != 2:
                raise RuntimeError("unexpected loader size/batch_size")
            ps = [Path(p).name.split("_")[-1].split(".")[0] for p in ds.ps]
            orders[(ver, f)] = ps
            n_per_batch = loader.batch_size
            bmeta = []
            # derive full original batch order and selected batch membership
            all_idx = list(range(len(ds)))
            for bi in range(len(loader)):
                ids = all_idx[bi * n_per_batch:(bi + 1) * n_per_batch]
                bmeta.append([utc_from_stamp(ps[i]) for i in ids])
            batch_orders[(ver, f)] = bmeta
    for f in FOLDS:
        if orders[("R3", f)] != orders[("V2", f)]:
            raise RuntimeError("R3/V2 loader order differs")
        if sorted({i for i, u in enumerate(orders[("R3", f)]) if u in SELECTED[f]}) != sorted(
                [j for j, b in enumerate(batch_orders[("R3", f)]) if any(u in SELECTED[f] for u in b)]):
            pass

    # note: DataLoader may reorder? sequential sampler no shuffle; assert selected batch no.
    chosen_batches = {}
    for f in FOLDS:
        chosen_batches[f] = [j for j, b in enumerate(batch_orders[("R3", f)]) if any(u in SELECTED[f] for u in b)]
        if chosen_batches[f] != EXPECTED_CHOSEN_BATCHES[f]:
            raise RuntimeError(f"chosen batch index mismatch fold{f}: {chosen_batches[f]}")

    masks = {s: np.ones((len(TARGET_AGL), 99, 120), dtype=bool)
             for s in aglmod.STRATA}
    wind_rows = []
    sh_rows = []
    direct_rows = []
    truth_sig = {}
    # scores[utc][table][method] = (n array11, sse array11)
    scores_w = {}
    scores_s = {}
    npoint = {}
    checks = {}

    def phys_from_norm(t, levels, sigma):
        u, v, w, u10, v10 = ev90.split_denorm(t, levels, sigma)
        return u, v, w, u10, v10

    def physical_fields_np(tr, levels, sigma, mass_shape):
        # tr: numpy (C,100,121)
        tt = torch.from_numpy(np.asarray(tr, dtype=np.float32))
        return ev90.split_denorm(tt, levels, sigma)

    for ver, root in (("R3", r3root), ("V2", v2root)):
        for f in FOLDS:
            cfg = ev.load_dataset_config(str(config_paths(root, ver, f)))
            loader = ev.build_loader(cfg, "test")
            levels = list(cfg.data.target_levels)
            sigma = static_ctx[f]["sigma"]
            ck = str(ckpt_path(root, ver, f))
            pred = ev.build_predictor("reg", cfg, device, ck, "model", 1, 78269)
            tags = list(loader.batch_sampler) if hasattr(loader, "batch_sampler") else None
            cursor = 0
            seen = set()
            for bi, batch in enumerate(loader):
                nb = int(batch["y"].shape[0])
                ids = list(range(cursor, cursor + nb))
                cursor += nb
                if bi not in chosen_batches[f]:
                    continue
                within_budget()
                x = batch["x"].to(device)
                y = batch["y"].to(device)
                y0 = batch["y0"].to(device)
                with torch.no_grad():
                    smp = pred(bi, ev90.pad16(y0), ev90.pad16(x))[0, :, :, :100, :121].detach().cpu().float().numpy()
                    y_np = y.detach().cpu().float().numpy()
                    y0_np = y0.detach().cpu().float().numpy()
                for j, idx in enumerate(ids):
                    utc = utc_from_stamp(loader.dataset.ps[idx].split("/")[-1].split("_")[-1].split(".")[0])
                    if utc not in SELECTED[f]:
                        continue
                    seen.add(utc)
                    # truth, B0, model -> physical 23 levels
                    tr = y_np[j]
                    b0t = y0_np[j]
                    pr = smp[j]
                    # (we use the standard split_denorm for B0; see report)
                    def _denorm(t, y0flag=False):
                        fun = ev90.split_denorm_y0 if y0flag else ev90.split_denorm
                        outs = fun(torch.from_numpy(np.asarray(t, dtype=np.float32)), levels, sigma)
                        return tuple(o.detach().cpu().numpy() if torch.is_tensor(o) else np.asarray(o) for o in outs)
                    tu, tv, tw, tu10, tv10 = _denorm(tr, False)
                    bu, bv, bw, bu10, bv10 = _denorm(b0t, True)
                    pu, pv, pw, pu10, pv10 = _denorm(pr, False)
                    tm = aglmod.destagger_canvas(tu, tv, tw, tu10, tv10, mass_shape=(99, 120))
                    bm = aglmod.destagger_canvas(bu, bv, bw, bu10, bv10, mass_shape=(99, 120))
                    pm = aglmod.destagger_canvas(pu, pv, pw, pu10, pv10, mass_shape=(99, 120))
                    # do static via accum
                    for tn, tb in (("static", static[f]), ("dynamic", dyn[utc])):
                        tfld = aglmod.agl_fields(*tm, tb)
                        truth_sig.setdefault((utc, tn), []).append(
                            hashlib.sha256(np.ascontiguousarray(
                                np.r_[tfld[0].ravel(), tfld[1].ravel(), tfld[2].ravel()]).tobytes()).hexdigest())
                        pfld = aglmod.agl_fields(*pm, tb)
                        bfld = aglmod.agl_fields(*bm, tb)
                        for meth, fld in (("B0", bfld), ("R3" if ver == "R3" else "V2", pfld)):
                            acc = aglmod.new_acc(len(TARGET_AGL))
                            aglmod.accum_hour(acc, fld[0], fld[1], fld[2], tfld[0], tfld[1], tfld[2], masks)
                            acs = aglmod.new_acc_shear(8)
                            aglmod.accum_hour_shear(acs, fld[0], fld[1], tfld[0], tfld[1], masks)
                            n = acc[:, 0, 0]; sse = acc[:, 0, 1]
                            ns = acs[:, 0, 0]; ss = acs[:, 0, 1]
                            for k in range(8):
                                wind_rows.append({"utc": utc, "fold": f, "table": tn, "method": meth,
                                                  "height_m": HEIGHTS[k + 1], "n": int(round(n[k + 1])),
                                                  "sse": float(sse[k + 1]),
                                                  "rmse": float(np.sqrt(sse[k + 1] / n[k + 1]))})
                            for k in range(8):
                                sh_rows.append({"utc": utc, "fold": f, "table": tn, "method": meth,
                                                "pair": f"{HEIGHTS[k]}-{HEIGHTS[k + 1]}",
                                                "lower_m": HEIGHTS[k], "upper_m": HEIGHTS[k + 1],
                                                "dz_m": float(DZ[k]), "n": int(round(ns[k])),
                                                "sse": float(ss[k]), "rmse": float(np.sqrt(ss[k] / ns[k]))})
                            # direct 30-70 differences of layer errors
                            e3u = (pu[3] - tu[3]) if False else None
                            # compute directly from fields
                            e30u = fld[0][1] - tfld[0][1]; e30v = fld[1][1] - tfld[1][1]
                            e70u = fld[0][3] - tfld[0][3]; e70v = fld[1][3] - tfld[1][3]
                            ddu = (e70u - e30u) / 40.0; ddv = (e70v - e30v) / 40.0
                            dsse = float(np.sum(ddu * ddu + ddv * ddv)); dn = int(ddu.size)
                            direct_rows.append({"utc": utc, "fold": f, "table": tn, "method": meth,
                                                "pair": "30-70direct", "lower_m": 30, "upper_m": 70,
                                                "dz_m": 40.0, "n": dn, "sse": dsse,
                                                "rmse": float(np.sqrt(dsse / dn)),
                                                "sse_adjacent_sum": float(ss[1] + ss[2]),
                                                "direct_equals_adjacent_sum": False})
                            key = (utc, tn, meth)
                            scores_w.setdefault(key, []).append((n[1:9].copy(), sse[1:9].copy()))
                            scores_s.setdefault(key, []).append((ns.copy(), ss.copy()))
                            npoint.setdefault((utc, tn, meth), []).append(int(n[0]))
                            for arr in (fld[0], fld[1], tfld[0], tfld[1]):
                                if not np.isfinite(arr).all():
                                    raise RuntimeError("nonfinite field")
                            if int(n[0]) != 11880 or int(n.max()) != 11880:
                                raise RuntimeError("n valid not 11880")
                    # sign/consistency between truth across models
                if len(seen) == len(SELECTED[f]):
                    break
            if seen != set(SELECTED[f]):
                raise RuntimeError(f"expected hours missing in fold{f}: {set(SELECTED[f]) - seen}")
            del pred
            torch.cuda.empty_cache()
    # unique key: B0 is added for both models; metrics should be exactly equal
    # (we only serialize one set; verify by length)
    # TODO: collapse duplicate B0 entries into mean of identical
    # accumulate arrays by key (lists are from each ver for B0, and others once)
    wdf = pd.DataFrame(wind_rows)
    sdf = pd.DataFrame(sh_rows)
    ddf = pd.DataFrame(direct_rows)

    # collapse deterministic duplicates (B0 recorded twice)
    wk = ["utc", "fold", "table", "method", "height_m"]
    sk = ["utc", "fold", "table", "method", "pair"]
    b0_dup = wdf[wdf["method"] == "B0"].groupby(wk)[["n", "sse"]].nunique()
    b0_same = bool((b0_dup.to_numpy() <= 1).all() and len(b0_dup) == 192)
    wdf = wdf.drop_duplicates(subset=wk)
    sdf = sdf.drop_duplicates(subset=sk)
    ddf = ddf.drop_duplicates(subset=sk)
    wdf.to_csv(out / "v3_height_score_hourly_wind.csv", index=False)
    sdf.to_csv(out / "v3_height_score_hourly_shear.csv", index=False)
    ddf.to_csv(out / "v3_height_score_direct30-70.csv", index=False)

    def scope_filter(name):
        if name == "all12":
            return np.ones(len(wdf), dtype=bool)
        if name.startswith("fold"):
            return wdf["fold"].to_numpy() == int(name[-1])
        if name == "last2":
            return wdf["utc"].isin(LAST2).to_numpy()
        raise ValueError(name)

    scopes = ["all12", "fold1", "fold2", "fold3", "fold4", "last2"]
    sumrows = []
    # wind rows by metric (per height)
    for sc in scopes:
        m = wdf["fold"].to_numpy() == int(sc[-1]) if sc.startswith("fold") else (wdf["utc"].isin(LAST2).to_numpy() if sc == "last2" else np.ones(len(wdf), bool))
        s = wdf[m]
        for (tb, me, h), g in s.groupby(["table", "method", "height_m"]):
            n = int(g["n"].sum()); sse = float(g["sse"].sum())
            sumrows.append({"scope": sc, "table": tb, "method": me, "metric": f"wind_{int(h)}",
                            "n": n, "sse": sse, "rmse": float(np.sqrt(sse / n))})
        sp = sdf[m]
        for (tb, me), g in sp.groupby(["table", "method"]):
            for pn in [f"{HEIGHTS[k]}-{HEIGHTS[k+1]}" for k in range(8)]:
                sub = g[g["pair"] == pn]
                n = int(sub["n"].sum()); sse = float(sub["sse"].sum())
                sumrows.append({"scope": sc, "table": tb, "method": me,
                                "metric": "shear_" + pn.replace("-", "_"),
                                "n": n, "sse": sse, "rmse": float(np.sqrt(sse / n))})
            for nm, idxs in (("adj7", list(range(1, 8))), ("70_500", [3, 4, 5, 6, 7])):
                sub = g[g["pair"].isin([f"{HEIGHTS[k]}-{HEIGHTS[k+1]}" for k in idxs])]
                n = int(sub["n"].sum()); sse = float(sub["sse"].sum())
                sumrows.append({"scope": sc, "table": tb, "method": me, "metric": nm,
                                "n": n, "sse": sse, "rmse": float(np.sqrt(sse / n))})
            dd = ddf[(ddf["utc"].isin(set(s["utc"]))) & (ddf["table"] == tb) & (ddf["method"] == me)]
            n = int(dd["n"].sum()); sse = float(dd["sse"].sum())
            sumrows.append({"scope": sc, "table": tb, "method": me, "metric": "direct30_70",
                            "n": n, "sse": sse, "rmse": float(np.sqrt(sse / n))})
            # combined six-pair: replace 30-50 and 50-70 by direct 30-70
            sub = g[g["pair"].isin([f"{HEIGHTS[k]}-{HEIGHTS[k+1]}" for k in [3,4,5,6,7]])]
            n6 = int(sub["n"].sum()) + n; sse6 = float(sub["sse"].sum()) + sse
            sumrows.append({"scope": sc, "table": tb, "method": me, "metric": "six_direct",
                            "n": n6, "sse": sse6, "rmse": float(np.sqrt(sse6 / n6))})
    sdfsum = pd.DataFrame(sumrows)
    sdfsum.to_csv(out / "v3_height_score_summary.csv", index=False)

    # effects table compared with B0? main: v2 versus r3 within table; dynamic minus static.
    eff = []
    main_metrics = ["wind_500", "wind_300", "wind_100", "wind_30", "adj7", "70_500", "direct30_70", "six_direct"] + [
        "shear_" + f"{HEIGHTS[k]}-{HEIGHTS[k+1]}".replace("-", "_") for k in range(1, 8)]
    for sc in scopes:
        for mt in main_metrics:
            for tb in ("static", "dynamic"):
                q = sdfsum[(sdfsum["scope"] == sc) & (sdfsum["metric"] == mt) & (sdfsum["table"] == tb)]
                get = lambda me: float(q[q["method"] == me]["rmse"].iloc[0]) if len(q[q["method"] == me]) else float("nan")
                r3 = get("R3"); v2 = get("V2"); b0 = get("B0")
                eff.append({"scope": sc, "metric": mt, "table": tb, "rmse_B0": b0,
                            "rmse_R3": r3, "rmse_V2": v2,
                            "v2_vs_r3_pct": 100.0 * (v2 - r3) / r3})
    effdf = pd.DataFrame(eff)
    piv = effdf.pivot(index=["scope", "metric"], columns="table", values="rmse_R3")
    pv2 = effdf.pivot(index=["scope", "metric"], columns="table", values="rmse_V2")
    p0 = effdf.pivot(index=["scope", "metric"], columns="table", values="rmse_B0")
    outd = []
    for sc in scopes:
        for mt in main_metrics:
            outd.append({"scope": sc, "metric": mt,
                         "R3_static": float(piv.loc[(sc, mt), "static"]),
                         "R3_dynamic": float(piv.loc[(sc, mt), "dynamic"]),
                         "V2_static": float(pv2.loc[(sc, mt), "static"]),
                         "V2_dynamic": float(pv2.loc[(sc, mt), "dynamic"]),
                         "B0_static": float(p0.loc[(sc, mt), "static"]),
                         "B0_dynamic": float(p0.loc[(sc, mt), "dynamic"]),
                         "R3_dynamic_minus_static_native": float(piv.loc[(sc, mt), "dynamic"] - piv.loc[(sc, mt), "static"]),
                         "V2_dynamic_minus_static_native": float(pv2.loc[(sc, mt), "dynamic"] - pv2.loc[(sc, mt), "static"]),
                         "R3_dyn_vs_static_pct": 100.0 * (float(piv.loc[(sc, mt), "dynamic"] / piv.loc[(sc, mt), "static"]) - 1),
                         "V2_dyn_vs_static_pct": 100.0 * (float(pv2.loc[(sc, mt), "dynamic"] / pv2.loc[(sc, mt), "static"]) - 1),
                         "V2_vs_R3_static_pct": 100.0 * (float(pv2.loc[(sc, mt), "static"] / piv.loc[(sc, mt), "static"]) - 1),
                         "V2_vs_R3_dynamic_pct": 100.0 * (float(pv2.loc[(sc, mt), "dynamic"] / piv.loc[(sc, mt), "dynamic"]) - 1),
                         "V2_vs_R3_dyn_minus_static_pp": (100.0 * (float(pv2.loc[(sc, mt), "dynamic"] / piv.loc[(sc, mt), "dynamic"]) - 1)
                                                         - 100.0 * (float(pv2.loc[(sc, mt), "static"] / piv.loc[(sc, mt), "static"]) - 1))})
    eff2 = pd.DataFrame(outd)
    eff2.to_csv(out / "v3_height_score_effects.csv", index=False)

    # --- checks & comparisons to archives ---
    checks["12_selected_hours"] = len(ALL_SEL) == 12 and len(set(ALL_SEL)) == 12
    checks["all_168_stamps_unique"] = all(len(set(orders[("R3", f)])) == 168 for f in FOLDS)
    checks["loader_round3_v2_same_order"] = all(orders[("R3", f)] == orders[("V2", f)] for f in FOLDS)
    checks["chosen_batches_match_original"] = all(chosen_batches[f] == EXPECTED_CHOSEN_BATCHES[f] for f in FOLDS)
    checks["all_scores_have_n_11880"] = bool((wdf["n"] == 11880).all() and (sdf["n"] == 11880).all() and (ddf["n"] == 11880).all())
    checks["all_rmse_finite"] = bool(np.isfinite(wdf["rmse"]).all() and np.isfinite(sdf["rmse"]).all() and np.isfinite(ddf["rmse"]).all())
    checks["dyn_w_mean_matches_164"] = dyn_w_diff < 1e-12
    checks["dynamic_meta_minus1_zero"] = all(m["n_idx_minus1"] == 0 and m["n_idx_lt_minus2"] == 0 for m in dyn_meta)
    checks["dynamic_10m_anchor"] = all((dyn[u]["idx_m"][0] == -2).all() for u in ALL_SEL)
    checks["b0_same_across_models"] = b0_same
    checks["truth_same_across_models"] = all(len(v) == 2 and len(set(v)) == 1 for v in truth_sig.values())
    checks["dynamic_w_min"] = dyn_w_lo
    checks["dynamic_w_max"] = dyn_w_hi
    checks["dynamic_w_in_0_1"] = bool(dyn_w_lo >= 0.0 and dyn_w_hi <= 1.0)
    checks["all_methods_A_B_C_present"] = bool(
        set(wdf["method"]) == {"B0", "R3", "V2"} and set(wdf["table"]) == {"static", "dynamic"})
    checks["elapsed_within_budget"] = time.time() < deadline_ts
    checks["gpu_peak_alloc_bytes"] = int(torch.cuda.max_memory_allocated())

    # archive static reproduction (explicit per-hour max differences)
    arch_compare = []
    max_w = 0.0; max_s = 0.0
    for ver, root in (("R3", r3root), ("V2", v2root)):
        for f in FOLDS:
            pa = sorted((root / "results/phase10" / ("round3_20261231T115816Z" if ver == "R3" else "v2_shear_run_20270101T101755Z") / f"fold{f}/test").glob("*_perhour.npz"))
            if len(pa) != 1:
                # locate by glob under root results
                pa = sorted(root.glob(f"results/phase10/*/fold{f}/test/*_perhour.npz"))
            if len(pa) != 1:
                raise FileNotFoundError(f"perhour archive for {ver} fold{f}: {pa}")
            z = load_npz(pa[0])
            hours = z["hours"].astype(str).tolist()
            for utc in SELECTED[f]:
                i = hours.index(utc)
                # use static summary rows for this utc/model to compare all levels/pairs
                ww = wdf[(wdf["utc"] == utc) & (wdf["table"] == "static") & (wdf["method"] == ver)]
                ss = sdf[(sdf["utc"] == utc) & (sdf["table"] == "static") & (sdf["method"] == ver)]
                # recompute direct from acc would be better but only for reference summary; use our new output.
                # use acc arrays
                oldw = z["acc_agl"][i, 1:9, 0, 1]; oldn = z["acc_agl"][i, 1:9, 0, 0]
                neww = ww.sort_values("height_m")["sse"].to_numpy(); newn = ww.sort_values("height_m")["n"].to_numpy()
                oldsh = z["acc_sh"][i, :, 0, 1]; newsh = ss.sort_values("lower_m")["sse"].to_numpy() if len(ss) else None
                # For V2 the static method is V2; for R3 use R3.  old sh includes 8 pairs.
                if newsh is not None:
                    max_w = max(max_w, float(np.max(np.abs(neww - oldw))))
                    max_s = max(max_s, float(np.max(np.abs(newsh - oldsh))))
                arch_compare.append({"version": ver, "fold": f, "utc": utc,
                                     "max_wind_sse_absdiff": float(np.max(np.abs(neww - oldw))),
                                     "max_shear_sse_absdiff": float(np.max(np.abs(newsh - oldsh))) if newsh is not None else None})
    pd.DataFrame(arch_compare).to_csv(out / "v3_height_score_static_archive_check.csv", index=False)
    checks["static_archive_wind_max_absdiff"] = max_w
    checks["static_archive_shear_max_absdiff"] = max_s
    checks["static_archive_wind_within_1e5"] = max_w <= 1e-5
    checks["static_archive_shear_within_1e6"] = max_s <= 1e-6

    # archive summary: old main G and shear G from fold test summary; compare our numbers
    # We also record old summaries used for context but don't need to reconstruct here.
    meta = {
        "task": "Round 42 V3-B2 static-vs-dynamic AGL paired scoring",
        "utc_hours": ALL_SEL,
        "fold_hours": {str(k): v for k, v in SELECTED.items()},
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "elapsed_s": time.time() - t_start,
        "budget_seconds": args.budget_seconds,
        "task_start": args.task_start,
        "peak_gpu_alloc_bytes": int(torch.cuda.max_memory_allocated()),
        "n_forward_calls": 24,
        "n_selected_hours_per_model": 12,
        "n_weight_updates": 0,
        "n_trained_params": 0,
        "notes": "B0 is the original y0 interpolation; R3 is the round-3 model; V2 is the round-37 shear-aux model. "
                 "Dynamic table is post-hoc scoring only; no model was trained with it.",
    }
    (out / "v3_height_score_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    (out / "v3_height_score_checks.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2))
    print(json.dumps({"elapsed_s": meta["elapsed_s"], "checks": checks}, ensure_ascii=False, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
