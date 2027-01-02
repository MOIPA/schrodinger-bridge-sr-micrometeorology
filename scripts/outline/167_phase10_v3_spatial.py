#!/usr/bin/env python3
"""Round 44 (V3-B4): fixed-partition spatial diagnostics on dynamic AGL tables.

Read-only CPU preflight + one existing-checkpoint inference pass.  No weight
updates and no test-window selection: all 672 test hours are used.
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


def _load_166():
    spec = importlib.util.spec_from_file_location(
        "phase10_r43", ROOT / "scripts/outline/166_phase10_v3_height_full.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


R166 = _load_166()
L165 = R166.load_165()
HEIGHTS = R166.HEIGHTS
DZ = np.asarray(R166.DZ, dtype=np.float64)
ALL_HOURS = R166.ALL_HOURS
H2I = R166.H2I
FOLD_OF = R166.FOLD_OF
FOLDS = R166.FOLDS
SCOPES = R166.SCOPES
PAIRS7 = R166.PAIRS7
GNAMES = ("water", "lowland", "highland", "land", "all")
PART3 = ("water", "lowland", "highland")


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def mask_sha(m):
    return hashlib.sha256(np.packbits(np.asarray(m, dtype=np.uint8)).tobytes()).hexdigest()


def wind_digest(u, v):
    a = np.ascontiguousarray(np.stack([u[1:9], v[1:9]]).astype(np.float64))
    return hashlib.sha256(a.tobytes()).hexdigest()


def build_partitions(npz):
    z = np.load(npz)
    water = np.asarray(z["water_fine"], dtype=np.float64)
    hgt = np.asarray(z["hgt_fine"], dtype=np.float64)
    if water.shape != (99, 120) or hgt.shape != (99, 120):
        raise RuntimeError("unexpected static shape")
    wm = water >= 0.5
    land = ~wm
    med = float(np.median(hgt[land]))
    low = land & (hgt <= med)
    high = land & (hgt > med)
    masks = {"water": wm, "lowland": low, "highland": high, "land": land,
             "all": np.ones((99, 120), dtype=bool)}
    info = {
        "water_threshold": 0.5,
        "land_hgt_median_m": med,
        "land_median_rule": "lowland = land & hgt<=median; highland = land & hgt>median",
        "group_sizes": {k: int(v.sum()) for k, v in masks.items()},
        "group_mask_sha256": {k: mask_sha(v) for k, v in masks.items()},
        "water_min": float(water.min()), "water_max": float(water.max()),
        "hgt_min": float(hgt.min()), "hgt_max": float(hgt.max()),
        "land_eq_median_count": int(np.sum(land & (hgt == med))),
        "overlap_water_land": int(np.sum(wm & land)),
    }
    checks = {
        "water_6030": info["group_sizes"]["water"] == 6030,
        "lowland_2925": info["group_sizes"]["lowland"] == 2925,
        "highland_2925": info["group_sizes"]["highland"] == 2925,
        "land_5850": info["group_sizes"]["land"] == 5850,
        "all_11880": info["group_sizes"]["all"] == 11880,
        "partition_sum": (info["group_sizes"]["water"] + info["group_sizes"]["lowland"]
                          + info["group_sizes"]["highland"]) == 11880,
        "no_water_land_overlap": info["overlap_water_land"] == 0,
        "low_high_disjoint": int(np.sum(low & high)) == 0,
        "no_land_eq_median": info["land_eq_median_count"] == 0,
    }
    return masks, info, checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round3-root", required=True)
    ap.add_argument("--v2-root", required=True)
    ap.add_argument("--round43-results", required=True)
    ap.add_argument("--statics-npz", required=True)
    ap.add_argument("--dyn-cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--task-start", required=True)
    ap.add_argument("--budget-seconds", type=int, default=1800)
    args = ap.parse_args()

    task_start = datetime.strptime(args.task_start, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    deadline = task_start.timestamp() + args.budget_seconds
    t0 = time.time()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    r3 = Path(args.round3_root); v2 = Path(args.v2_root)
    r43 = Path(args.round43_results)

    ev = L165.load_eval_module()
    ev90 = ev.ev90()

    # ---------- CPU partition freeze BEFORE any GPU use ----------
    masks, pinfo, chk = build_partitions(args.statics_npz)
    gm = {k: np.asarray(v, dtype=bool).reshape(-1) for k, v in masks.items()}
    dyn = np.load(args.dyn_cache)
    idx_all = dyn["idx_m"]; w_all = dyn["w_m"]; idxi_all = dyn["idx_i"]; wi_all = dyn["w_i"]
    if idx_all.shape != (672, 11, 99, 120) or w_all.shape != idx_all.shape:
        raise RuntimeError("dynamic cache shape mismatch")
    weights_hashes = {"R3": L165.checkpoint_hashes(r3, "R3"),
                      "V2": L165.checkpoint_hashes(v2, "V2")}
    for ver, root in (("R3", r3), ("V2", v2)):
        for f in FOLDS:
            if sha_file(L165.ckpt_path(root, ver, f)) != weights_hashes[ver][f]:
                raise RuntimeError(f"checkpoint hash mismatch {ver}{f}")
    freeze = {
        "task": "Round 44 V3-B4 fixed-partition spatial diagnostics (dynamic height)",
        "task_start": args.task_start, "budget_seconds": args.budget_seconds,
        "script": HERE.name, "script_sha256": sha_file(HERE),
        "statics_sha256": sha_file(args.statics_npz),
        "dyn_cache_sha256": sha_file(args.dyn_cache),
        "weights_sha256": weights_hashes,
        "partitions": pinfo,
        "rules": {
            "hours": "672 UTC hours 2020-07-04 .. 2020-07-31; 4 folds of 168",
            "groups": "water>=0.5; land low/high at median hgt; land=low+high; all=11880",
            "dyn": "round-43 dynamic AGL tables (post-hoc; never used for training)",
            "scopes": SCOPES,
            "wind_8": HEIGHTS[1:9],
            "shear7": PAIRS7,
            "six": "30-70 direct + 70-100,100-150,150-200,200-300,300-500",
            "direct30_70": "((e_u70-e_u30)/40)^2+((e_v70-e_v30)/40)^2",
            "units": "RMSE = sqrt(sum SSE / sum n); wind 8h n=8*group_size*hours",
            "budget": "1800 s from task_start including GPU preflight/retry",
        },
    }
    (out / "v3_spatial_partition_freeze.json").write_text(
        json.dumps(freeze, ensure_ascii=False, indent=2))
    if not all(chk.values()):
        raise RuntimeError("partition freeze checks failed: " + str(chk))

    # ---------- static context, weights, loaders (CPU) ----------
    ctxs = {}
    for f in FOLDS:
        cfg = ev.load_dataset_config(str(L165.config_paths(r3, "R3", f)))
        ctx = ev.build_static_ctx(cfg, torch.device("cpu"))
        ctxs[f] = ctx
        cv = ev.load_dataset_config(str(L165.config_paths(v2, "V2", f)))
        if not bool(getattr(cv.data, "return_agl_tables", False)):
            raise RuntimeError("V2 return_agl_tables not true")
        ctv = ev.build_static_ctx(cv, torch.device("cpu"))
        if f == 1:
            static_tables = ctx["tables"]
        for k in ("idx_m", "w_m", "idx_i", "w_i"):
            if not np.array_equal(static_tables[k], ctv["tables"][k]):
                raise RuntimeError(f"static table differs across models fold{f} {k}")
    for f in FOLDS[1:]:
        for k in ("idx_m", "w_m", "idx_i", "w_i"):
            if not np.array_equal(static_tables[k], ctxs[f]["tables"][k]):
                raise RuntimeError("static tables differ across folds")

    # dynamic index changes per height; denominator is corrected (x8)
    common_shape = (672, 8, 99, 120)
    ch8 = np.asarray(idx_all[:, 1:9] != static_tables["idx_m"][1:9])
    if ch8.shape != common_shape:
        raise RuntimeError("change shape mismatch")
    per_height = ch8.reshape(672, 8, -1).sum(axis=(0, 2))
    n_total_h = 672 * 11880
    hrows = []
    for k in range(8):
        hrows.append({"height_m": int(HEIGHTS[k+1]), "n_changed": int(per_height[k]),
                      "n_total": int(n_total_h), "frac": float(per_height[k]) / n_total_h})
    hdf = pd.DataFrame(hrows)
    hdf.to_csv(out / "v3_spatial_height_index_changes.csv", index=False)
    idx_changed_8 = int(per_height.sum())
    denom8 = int(672 * 11880 * 8)
    idx_lt_m2 = int((idx_all < -2).sum()); idx_eq_m1 = int((idx_all == -1).sum())
    idx_gt = int((idx_all > 21).sum())
    wsum_err = float(np.max(np.abs(w_all.astype(np.float64) + (1.0 - w_all.astype(np.float64)) - 1.0)))

    orders = {}; chosen = {}
    for ver, root in (("R3", r3), ("V2", v2)):
        for f in FOLDS:
            cfg = ev.load_dataset_config(str(L165.config_paths(root, ver, f)))
            loader = ev.build_loader(cfg, "test")
            if len(loader.dataset) != 168 or getattr(loader, "batch_size", None) != 2:
                raise RuntimeError("unexpected loader size/batch_size")
            ps = [Path(p).name.split("_")[-1].split(".")[0] for p in loader.dataset.ps]
            orders[(ver, f)] = [L165.utc_from_stamp(p) for p in ps]
    for f in FOLDS:
        exp = ALL_HOURS[(f - 1) * 168:f * 168]
        if orders[("R3", f)] != exp or orders[("V2", f)] != exp:
            raise RuntimeError(f"fold{f} loader order not chronological/shared")

    checks = {**chk,
              "dyn_cache_shape_ok": True,
              "dyn_idx_minus1_zero": idx_eq_m1 == 0,
              "dyn_idx_lt_minus2_zero": idx_lt_m2 == 0,
              "dyn_idx_gt21_zero": idx_gt == 0,
              "dyn_w_sum_ident_0": wsum_err == 0.0,
              "loader_order_same_chronological": True,
              "n_loader_hours_672": sum(len(orders[("R3", f)]) for f in FOLDS) == 672,
              "n_idx_changed_8_total": idx_changed_8,
              "n_idx_changed_8_denominator": denom8,
              "frac_idx_changed_8": idx_changed_8 / denom8,
              "round43_denominator_missing_factor": 8,
              }
    (out / "v3_spatial_preflight_checks.json").write_text(
        json.dumps(checks, ensure_ascii=False, indent=2))

    mask_flat = gm
    wind_rows = []; shear_rows = []; direct_rows = []
    hash_by_utc = {}
    call_n = 0

    def remaining():
        if time.time() > deadline:
            raise RuntimeError("GPU budget exhausted (1800 s from task_start)")

    def denorm(t, sigma, y0=False):
        tt = torch.from_numpy(np.asarray(t, dtype=np.float32))
        fun = ev90.split_denorm_y0 if y0 else ev90.split_denorm
        oo = fun(tt, list(range(23)), sigma)
        return tuple(x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x) for x in oo)

    def record(utc, f, method, fld, tfld):
        pu, pv = fld[0], fld[1]
        tu, tv = tfld[0], tfld[1]
        du = pu[1:9] - tu[1:9]; dv = pv[1:9] - tv[1:9]
        e_wind = du * du + dv * dv
        e_sh = []
        for k in range(1, 8):
            su = (pu[k + 1] - pu[k] - (tu[k + 1] - tu[k])) / DZ[k]
            sv = (pv[k + 1] - pv[k] - (tv[k + 1] - tv[k])) / DZ[k]
            e_sh.append(su * su + sv * sv)
        e_sh = np.asarray(e_sh)
        du70 = (pu[3] - tu[3] - (pu[1] - tu[1])) / 40.0
        dv70 = (pv[3] - tv[3] - (pv[1] - tv[1])) / 40.0
        e_dir = du70 * du70 + dv70 * dv70
        e_all = np.concatenate([e_wind.reshape(8, -1), e_sh.reshape(7, -1), e_dir.reshape(1, -1)])
        for g in GNAMES:
            m = mask_flat[g]
            s = e_all[:, m].sum(axis=1)
            n_g = int(m.sum())
            for k in range(8):
                wind_rows.append({"utc": utc, "fold": f, "method": method, "group": g,
                                  "height_m": int(HEIGHTS[k + 1]), "n": n_g,
                                  "sse": float(s[k]), "rmse": float(np.sqrt(s[k] / n_g))})
            for k in range(7):
                shear_rows.append({"utc": utc, "fold": f, "method": method, "group": g,
                                   "pair": PAIRS7[k], "lower_m": int(HEIGHTS[k + 1]),
                                   "upper_m": int(HEIGHTS[k + 2]),
                                   "dz_m": float(DZ[k + 1]), "n": n_g,
                                   "sse": float(s[8 + k]),
                                   "rmse": float(np.sqrt(s[8 + k] / n_g))})
            direct_rows.append({"utc": utc, "fold": f, "method": method, "group": g,
                                "pair": "30-70direct", "lower_m": 30, "upper_m": 70,
                                "dz_m": 40.0, "n": n_g, "sse": float(s[15]),
                                "rmse": float(np.sqrt(s[15] / n_g))})

    for ver, root in (("R3", r3), ("V2", v2)):
        for f in FOLDS:
            cfg = ev.load_dataset_config(str(L165.config_paths(root, ver, f)))
            loader = ev.build_loader(cfg, "test")
            sigma = ctxs[f]["sigma"]
            pred = ev.build_predictor("reg", cfg, torch.device("cuda:0"),
                                      str(L165.ckpt_path(root, ver, f)), "model", 1, 78269)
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
                    tr = yn[j]; b0t = y0n[j]; pr = smp[j]
                    tu, tv, tw, tu10, tv10 = denorm(tr, sigma, False)
                    bu, bv, bw, bu10, bv10 = denorm(b0t, sigma, True)
                    pu, pv, pw, pu10, pv10 = denorm(pr, sigma, False)
                    tm = aglmod.destagger_canvas(tu, tv, tw, tu10, tv10, mass_shape=(99, 120))
                    bm = aglmod.destagger_canvas(bu, bv, bw, bu10, bv10, mass_shape=(99, 120))
                    pm = aglmod.destagger_canvas(pu, pv, pw, pu10, pv10, mass_shape=(99, 120))
                    tb = {"idx_m": idx_all[H2I[utc]], "w_m": w_all[H2I[utc]],
                          "idx_i": idxi_all[H2I[utc]], "w_i": wi_all[H2I[utc]]}
                    tfld = aglmod.agl_fields(*tm, tb)
                    bfld = aglmod.agl_fields(*bm, tb)
                    pfld = aglmod.agl_fields(*pm, tb)
                    if not all(np.isfinite(a).all() for a in tfld + bfld + pfld):
                        raise RuntimeError("nonfinite frozen field")
                    td = wind_digest(tfld[0], tfld[1]); bd = wind_digest(bfld[0], bfld[1])
                    pdg = wind_digest(pfld[0], pfld[1])
                    h = hash_by_utc.setdefault(utc, {"truth": td, "B0": bd, "R3": None, "V2": None})
                    if h["truth"] != td or h["B0"] != bd:
                        raise RuntimeError("truth/B0 digest differs across models")
                    if h[ver] is None:
                        h[ver] = pdg
                    elif h[ver] != pdg:
                        raise RuntimeError("repeat digest differs")
                    record(utc, f, "B0", bfld, tfld)
                    record(utc, f, ver, pfld, tfld)
                remaining()
                if call_n % 24 == 0:
                    print(f"PROGRESS calls={call_n} ver={ver} fold={f} batch={bi} "
                          f"elapsed={time.time()-t0:.0f}s", flush=True)
            del pred; torch.cuda.empty_cache()
    if call_n != 672:
        raise RuntimeError(f"expected 672 forward calls got {call_n}")

    wdf = pd.DataFrame(wind_rows); sdf = pd.DataFrame(shear_rows); ddf = pd.DataFrame(direct_rows)
    for nm, df, keys in (
            ("wind", wdf, ["utc", "fold", "method", "group", "height_m"]),
            ("shear", sdf, ["utc", "fold", "method", "group", "pair"]),
            ("direct", ddf, ["utc", "fold", "method", "group", "pair"])):
        g = df[df.method == "B0"].groupby(keys)[["n", "sse"]].nunique()
        checks[f"B0_same_across_models_{nm}"] = bool((g.to_numpy() <= 1).all())
    wdf = wdf.drop_duplicates(subset=["utc", "fold", "method", "group", "height_m"])
    sdf = sdf.drop_duplicates(subset=["utc", "fold", "method", "group", "pair"])
    ddf = ddf.drop_duplicates(subset=["utc", "fold", "method", "group", "pair"])
    wdf.to_csv(out / "v3_spatial_hourly_wind.csv", index=False)
    sdf.to_csv(out / "v3_spatial_hourly_shear.csv", index=False)
    ddf.to_csv(out / "v3_spatial_hourly_direct30-70.csv", index=False)

    checks["n_wind_rows"] = len(wdf) == 672 * 3 * 5 * 8
    checks["n_shear_rows"] = len(sdf) == 672 * 3 * 5 * 7
    checks["n_direct_rows"] = len(ddf) == 672 * 3 * 5
    for g, expn in (("water", 6030), ("lowland", 2925), ("highland", 2925), ("land", 5850), ("all", 11880)):
        checks[f"n_group_{g}_cond"] = bool((wdf.loc[wdf.group == g, "n"] == expn).all()
                                           and (sdf.loc[sdf.group == g, "n"] == expn).all()
                                           and (ddf.loc[ddf.group == g, "n"] == expn).all())
    checks["all_finite"] = bool(np.isfinite(wdf.sse).all() and np.isfinite(sdf.sse).all()
                                and np.isfinite(ddf.sse).all())
    # per-hour global closure: three disjoint groups sum to all
    for nm, df, kk in (("wind", wdf, ["utc", "method", "height_m"]),
                       ("shear", sdf, ["utc", "method", "pair"]),
                       ("direct", ddf, ["utc", "method", "pair"])):
        allv = df[df.group == "all"].set_index(kk).sse
        part = df[df.group.isin(PART3)].groupby(kk).sse.sum()
        d = float(np.max(np.abs(allv.loc[part.index].to_numpy() - part.to_numpy())))
        checks[f"closure_water_low_high_eq_all_{nm}_max_abs_sse"] = d
        land = df[df.group == "land"].set_index(kk).sse
        p2 = df[df.group.isin(("lowland", "highland"))].groupby(kk).sse.sum()
        checks[f"closure_low_high_eq_land_{nm}_max_abs_sse"] = float(
            np.max(np.abs(land.loc[p2.index].to_numpy() - p2.to_numpy())))

    # compare full 672-hour dynamic results with round-43
    oldw = pd.read_csv(r43 / "v3_height_full_hourly_wind.csv")
    olds = pd.read_csv(r43 / "v3_height_full_hourly_shear.csv")
    oldd = pd.read_csv(r43 / "v3_height_full_direct30-70.csv")
    mw = wdf[wdf.group == "all"].merge(oldw[oldw.table == "dynamic"],
                                       on=["utc", "fold", "method", "height_m"],
                                       suffixes=("_44", "_43"), how="outer", indicator=True)
    ms = sdf[sdf.group == "all"].merge(olds[olds.table == "dynamic"],
                                       on=["utc", "fold", "method", "pair"],
                                       suffixes=("_44", "_43"), how="outer", indicator=True)
    md = ddf[ddf.group == "all"].merge(oldd[oldd.table == "dynamic"],
                                       on=["utc", "fold", "method", "pair"],
                                       suffixes=("_44", "_43"), how="outer", indicator=True)
    for nm, mm in (("wind", mw), ("shear", ms), ("direct", md)):
        checks[f"r43_{nm}_all_matched"] = bool((mm._merge == "both").all())
        checks[f"r43_{nm}_max_abs_sse"] = float(np.nanmax(np.abs(mm["sse_44"] - mm["sse_43"])))
        checks[f"r43_{nm}_max_rel_sse"] = float(np.nanmax(
            np.abs(mm["sse_44"] - mm["sse_43"]) / np.maximum(np.abs(mm["sse_43"]), 1e-300)))
        checks[f"r43_{nm}_max_abs_n"] = float(np.nanmax(np.abs(mm["n_44"] - mm["n_43"])))
        checks[f"r43_{nm}_sse_rel_1e-6"] = checks[f"r43_{nm}_max_rel_sse"] <= 1e-6
        checks[f"r43_{nm}_n_exact"] = checks[f"r43_{nm}_max_abs_n"] == 0
    # per-hour flags only (no grid values)
    hourly = pd.DataFrame({"utc": ALL_HOURS, "fold": [FOLD_OF[u] for u in ALL_HOURS]})
    for nm, mm in (("wind", mw), ("shear", ms), ("direct", md)):
        z = mm.copy()
        z["ok"] = ((z._merge == "both")
                   & (np.abs(z["sse_44"] - z["sse_43"]) <= 1e-6 * np.maximum(np.abs(z["sse_43"]), 1e-300))
                   & (z["n_43"] == z["n_44"]))
        ok = z.groupby("utc")["ok"].all()
        hourly[f"{nm}_matches_round43"] = hourly.utc.map(ok).fillna(False).astype(bool)
    for g in ("water", "lowland", "highland", "land", "all"):
        hourly[f"n_{g}"] = int({"water": 6030, "lowland": 2925, "highland": 2925, "land": 5850, "all": 11880}[g])
    hd = pd.DataFrame(H2I.keys(), columns=["utc"]).set_index("utc")
    for ver in ("truth", "B0", "R3", "V2"):
        hourly[f"{ver}_wind8_sha256"] = hourly.utc.map(lambda u: hash_by_utc[u][ver])
    hourly["truth_B0_pair_sha256"] = hourly.apply(
        lambda r: hashlib.sha256(bytes.fromhex(r.truth_wind8_sha256) + bytes.fromhex(r.B0_wind8_sha256)).hexdigest(),
        axis=1)
    hourly.to_csv(out / "v3_spatial_hourly_checks.csv", index=False)
    checks["hourly_flags_all_wind"] = bool(hourly.wind_matches_round43.all())
    checks["hourly_flags_all_shear"] = bool(hourly.shear_matches_round43.all())
    checks["hourly_flags_all_direct"] = bool(hourly.direct_matches_round43.all())
    checks["hash_truth_unique"] = int(hourly.truth_wind8_sha256.nunique())
    checks["hash_B0_unique"] = int(hourly.B0_wind8_sha256.nunique())
    checks["hash_truth_b0_pair_unique"] = int(hourly.truth_B0_pair_sha256.nunique())

    # ---------- pooled summary ----------
    def scope_bool(df, sc):
        if sc == "all672": return np.ones(len(df), dtype=bool)
        if sc.startswith("fold"): return df.fold.to_numpy() == int(sc[-1])
        if sc == "last48": return df.utc.isin(R166.LAST48).to_numpy()
        return df.utc.isin(R166.DROP_LAST2).to_numpy()

    srows = []
    for sc in SCOPES:
        ww = wdf[scope_bool(wdf, sc)]; ss = sdf[scope_bool(sdf, sc)]; dd = ddf[scope_bool(ddf, sc)]
        for g in GNAMES:
            for meth in ("B0", "R3", "V2"):
                q = ww[(ww.group == g) & (ww.method == meth)]
                for h in HEIGHTS[1:9]:
                    x = q[q.height_m == h]; n = int(x.n.sum()); s = float(x.sse.sum())
                    srows.append({"scope": sc, "group": g, "method": meth, "metric": f"wind_{h}",
                                  "n": n, "sse": s, "rmse": float(np.sqrt(s / n))})
                n = int(q.n.sum()); s = float(q.sse.sum())
                srows.append({"scope": sc, "group": g, "method": meth, "metric": "wind_8h",
                              "n": n, "sse": s, "rmse": float(np.sqrt(s / n))})
                qq = ss[(ss.group == g) & (ss.method == meth)]
                for pn in PAIRS7:
                    x = qq[qq.pair == pn]; n = int(x.n.sum()); s = float(x.sse.sum())
                    srows.append({"scope": sc, "group": g, "method": meth,
                                  "metric": "shear_" + pn.replace("-", "_"), "n": n,
                                  "sse": s, "rmse": float(np.sqrt(s / n))})
                for nm, ps in (("adj7", PAIRS7), ("70_500", PAIRS7[2:])):
                    x = qq[qq.pair.isin(ps)]; n = int(x.n.sum()); s = float(x.sse.sum())
                    srows.append({"scope": sc, "group": g, "method": meth, "metric": nm,
                                  "n": n, "sse": s, "rmse": float(np.sqrt(s / n))})
                xd = dd[(dd.group == g) & (dd.method == meth)]
                n = int(xd.n.sum()); s = float(xd.sse.sum())
                srows.append({"scope": sc, "group": g, "method": meth, "metric": "direct30_70",
                              "n": n, "sse": s, "rmse": float(np.sqrt(s / n))})
                qq2 = qq[qq.pair.isin(PAIRS7[2:])]
                n6 = int(qq2.n.sum()) + n; s6 = float(qq2.sse.sum()) + s
                srows.append({"scope": sc, "group": g, "method": meth, "metric": "six_direct",
                              "n": n6, "sse": s6, "rmse": float(np.sqrt(s6 / n6))})
    sm = pd.DataFrame(srows)
    sm.to_csv(out / "v3_spatial_summary.csv", index=False)

    # closure on the pooled summary
    for met in sm.metric.unique():
        q = sm[sm.metric == met].pivot_table(index=["scope", "method"], columns="group", values="sse", aggfunc="sum")
        d = np.max(np.abs(q["all"] - (q["water"] + q["lowland"] + q["highland"])))
        checks[f"pooled_closure_global_{met}_max_abs_sse"] = float(d)
        checks[f"pooled_closure_land_{met}_max_abs_sse"] = float(
            np.max(np.abs(q["land"] - (q["lowland"] + q["highland"]))))

    # effect table, signed SSE and relative ratio
    erows = []
    for (sc, g, met), q in sm.groupby(["scope", "group", "metric"]):
        d = {r.method: r for r in q.itertuples(index=False)}
        r3r, v2r, b0r = d["R3"], d["V2"], d["B0"]
        erows.append({"scope": sc, "group": g, "metric": met,
                      "n": int(r3r.n),
                      "sse_B0": b0r.sse, "sse_R3": r3r.sse, "sse_V2": v2r.sse,
                      "rmse_B0": b0r.rmse, "rmse_R3": r3r.rmse, "rmse_V2": v2r.rmse,
                      "sse_R3_minus_V2": r3r.sse - v2r.sse,
                      "pct_V2_vs_R3": 100 * (v2r.rmse / r3r.rmse - 1),
                      "pct_R3_vs_B0": 100 * (r3r.rmse / b0r.rmse - 1),
                      "pct_V2_vs_B0": 100 * (v2r.rmse / b0r.rmse - 1)})
    edf = pd.DataFrame(erows)
    edf.to_csv(out / "v3_spatial_effects.csv", index=False)

    checks["n_summary_rows"] = len(sm) == 7 * 5 * 3 * 20
    checks["n_effect_rows"] = len(edf) == 7 * 5 * 20
    checks["all_summary_rmse_finite"] = bool(np.isfinite(sm.rmse).all())
    checks["all_effect_pct_finite"] = bool(np.isfinite(edf.pct_V2_vs_R3).all())
    meta = {
        "task": "Round 44 V3-B4 fixed-partition spatial diagnostics",
        "task_start": args.task_start, "budget_seconds": args.budget_seconds,
        "elapsed_s": time.time() - t0, "n_forward_calls": call_n,
        "n_weight_updates": 0, "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "peak_gpu_alloc_bytes": int(torch.cuda.max_memory_allocated()),
        "note": "dynamic AGL table is post-hoc scoring only; no training or selection",
    }
    (out / "v3_spatial_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    (out / "v3_spatial_checks.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2))
    print(json.dumps({"elapsed_s": meta["elapsed_s"], "checks": checks}, ensure_ascii=False, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
