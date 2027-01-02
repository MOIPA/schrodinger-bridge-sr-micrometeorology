#!/usr/bin/env python3
"""Round 41 (V3-B1): vertical-interpolation coefficient audit.

Read-only CPU audit of the frozen round-3 (7383ddc) and round-37 (23e9aa0)
archives.  It reconstructs the AGL tables from the same statics that the
models used, builds explicit weights on the 23 native mass levels plus the
10 m anchor, and compares the static AGL definition with an independent
PH+PHB reconstruction at the 12 requested hours.

This script diagnoses the carried implementation.  It does not change the
operator, the tables, or any published result.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.dl_data.wind_canvas_statics import TARGET_AGL, build_agl_table
from scripts.outline import agl_eval_common as aglmod

FOLDS = (1, 2, 3, 4)
HEIGHTS = np.asarray(TARGET_AGL, dtype=np.float64)
N_LEVELS = 23
N_ANCHOR = 1
N_COL = 99 * 120
PAIRS = [(10, 30), (30, 50), (50, 70), (70, 100), (100, 150),
         (150, 200), (200, 300), (300, 500)]
DZ = np.diff(HEIGHTS[:9]).astype(np.float64)
DATES = [("2020-07-04", 0), ("2020-07-04", 12),
         ("2020-07-11", 0), ("2020-07-11", 12),
         ("2020-07-18", 0), ("2020-07-18", 12),
         ("2020-07-25", 0), ("2020-07-25", 12),
         ("2020-07-30", 0), ("2020-07-30", 12),
         ("2020-07-31", 0), ("2020-07-31", 12)]
G = 9.81


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha_array(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def load_npz(path):
    with np.load(path) as z:
        return {k: z[k].copy() for k in z.files}


def one_file(pattern):
    fs = sorted(glob.glob(pattern))
    if len(fs) != 1:
        raise FileNotFoundError(f"{pattern}: expected 1 file, got {len(fs)}")
    return fs[0]


def load_all_perhour(root, tag):
    out = {}
    for fold in FOLDS:
        p = one_file(str(Path(root) / f"fold{fold}" / "test" / "*_perhour.npz"))
        out[str(fold)] = load_npz(p)
    return out


def concat_perhour(perfold, key):
    return np.concatenate([perfold[str(f)][key] for f in FOLDS], axis=0)


def weights_from_table(idx, w):
    """Sparse (nt,24,N) weight matrix on native levels + 10 m anchor."""
    nt = idx.shape[0]
    W = np.zeros((nt, N_LEVELS + N_ANCHOR, N_COL), dtype=np.float64)
    cs = np.arange(N_COL)
    for t in range(nt):
        k = np.asarray(idx[t]).ravel()
        ww = np.asarray(w[t], dtype=np.float64).ravel()
        m = k >= 0
        W[t, k[m], cs[m]] = ww[m]
        W[t, k[m] + 1, cs[m]] = 1.0 - ww[m]
        m = k == -1
        W[t, 0, cs[m]] = ww[m]
        W[t, N_LEVELS, cs[m]] = 1.0 - ww[m]
        m = k == -2
        W[t, N_LEVELS, cs[m]] = 1.0
    return W


def rtype(counter):
    return ";".join(f"{int(k)}:{int(v)}" for k, v in sorted(counter.items()))


def fold_summary(oldp, newp, heights):
    """Per-fold x height valid-count summary (required by the task sheet)."""
    rows = []
    for fold in FOLDS:
        old = oldp[str(fold)]
        new = newp[str(fold)]
        for t in range(len(HEIGHTS)):
            n_old = old["acc_agl"][:, t, 0, 0].astype(np.int64)
            n_new = new["acc_agl"][:, t, 0, 0].astype(np.int64)
            rows.append({
                "fold": fold,
                "height_m": float(HEIGHTS[t]),
                "n_hours": int(len(old["hours"])),
                "n_obs_valid_old": int(n_old.sum()),
                "n_obs_valid_new": int(n_new.sum()),
                "n_per_hour_min_old": int(n_old.min()),
                "n_per_hour_max_old": int(n_old.max()),
                "n_per_hour_min_new": int(n_new.min()),
                "n_per_hour_max_new": int(n_new.max()),
                "n_hours_all_11880": int((n_old == N_COL).sum()),
                "old_new_counts_equal": bool(np.array_equal(n_old, n_new)),
                "idx_values": heights.iloc[t]["idx_values"],
                "w_min": float(heights.iloc[t]["w_min"]),
                "w_max": float(heights.iloc[t]["w_max"]),
            })
    return pd.DataFrame(rows)


def static_audit(statics_dir, old_all, new_all):
    st0 = load_npz(Path(statics_dir) / "fold1" / "static" / "statics.npz")
    z_static = np.asarray(st0["zagl_mass_fine"], np.float64)
    z23 = z_static[:N_LEVELS]
    idx, w = build_agl_table(z23, HEIGHTS, True)
    W = weights_from_table(idx, w)
    sumerr = np.abs(W.sum(axis=1) - 1.0)

    static_equal = []
    for fold in FOLDS:
        st = load_npz(Path(statics_dir) / f"fold{fold}" / "static" / "statics.npz")
        static_equal.append(all(np.array_equal(st[k], st0[k]) for k in st0))

    valid11 = old_all["acc_agl"][:, :, 0, 0].astype(np.int64)
    # Rows: all 11 target levels for the coefficient summary.
    rows = []
    for t in range(len(HEIGHTS)):
        use = (np.abs(W[t]) > 0).any(axis=0)
        supp = (np.abs(W[t]) > 0).sum(axis=0)
        u, c = np.unique(idx[t], return_counts=True)
        su, sc = np.unique(supp, return_counts=True)
        union_layers = np.flatnonzero((np.abs(W[t]) > 0).any(axis=1))
        nvalid_t = int(valid11[:, t].sum())
        rows.append({
            "height_m": float(HEIGHTS[t]),
            "is_requested_30_500": bool(1 <= t <= 8),
            "n_columns": N_COL,
            "n_obs_valid_all_hours": nvalid_t,
            "n_idx_minus2_anchor": int((idx[t] == -2).sum()),
            "n_idx_minus1_below_first": int((idx[t] == -1).sum()),
            "n_idx_minus3_no_solution": int((idx[t] == -3).sum()),
            "n_bracketed": int((idx[t] >= 0).sum()),
            "n_target_above_top": int(np.sum(z23[-1] < HEIGHTS[t])),
            "idx_values": rtype(dict(zip(u.tolist(), c.tolist()))),
            "w_min": float(w[t].min()),
            "w_max": float(w[t].max()),
            "w_mean": float(w[t].mean()),
            "support_size_values": rtype(dict(zip(su.tolist(), sc.tolist()))),
            "union_support_layers": ";".join(map(str, union_layers.tolist())),
            "n_nonzero_source": int(len(union_layers)),
            "n_columns_using": int(use.sum()),
            "weight_sum_min": float(W[t].sum(axis=0).min()),
            "weight_sum_max": float(W[t].sum(axis=0).max()),
            "weight_sum_max_abs_err": float(sumerr[t].max()),
            "n_weight_sum_err_gt_1e_12": int((sumerr[t] > 1e-12).sum()),
            "n_finite_agl_points": int(np.isfinite(z23).sum()),
            "max_abs_or_overflow_check": float(np.max(np.abs(w[t]))),
        })
    wh = pd.DataFrame(rows)

    # 7 adjacent pairs in 30--500 (30-50 ... 300-500).
    G = np.empty((7, N_LEVELS + N_ANCHOR, N_COL), dtype=np.float64)
    for p in range(7):
        G[p] = (W[p + 2] - W[p + 1]) / DZ[p + 1]
    nrm = np.linalg.norm(G, axis=1)
    pr = []
    for p in range(7):
        lo, hi = PAIRS[p + 1]
        nz = (nrm[p] > 0)
        pr.append({
            "pair": f"{lo}-{hi}", "low_m": lo, "high_m": hi,
            "dz_m": float(DZ[p + 1]), "n_rows": N_COL,
            "n_nonzero_low_norm": int(nz.sum()),
            "n_zero_norm": int((~nz).sum()),
            "norm_median": float(np.median(nrm[p][nz])),
            "norm_min": float(nrm[p][nz].min()),
            "norm_max": float(nrm[p][nz].max()),
            "n_columns_zero_denom_for_ratio": int((~nz).sum()),
        })
    pg = pd.DataFrame(pr)

    # Adjacent gradient-vector comparisons (6 rows).
    cmp = []
    for p in range(6):
        a, b = G[p], G[p + 1]
        na, nb = nrm[p], nrm[p + 1]
        den = (na > 0) & (nb > 0)
        aa = a[:, den]
        bb = b[:, den]
        naa = na[den]
        nbb = nb[den]
        ratio = naa / nbb
        c = (aa * bb).sum(axis=0) / (bb * bb).sum(axis=0)
        resid = np.linalg.norm(aa - c * bb, axis=0) / naa
        sa = np.abs(a) > 1e-14
        sb = np.abs(b) > 1e-14
        inter = (sa & sb).sum(axis=0)
        union = (sa | sb).sum(axis=0)
        same_supp = (sa == sb).all(axis=0)
        q = np.quantile(resid, [0.0, 0.5, 0.95, 0.99, 0.999, 1.0])
        cmp.append({
            "lower_pair": f"{PAIRS[p + 1][0]}-{PAIRS[p + 1][1]}",
            "upper_pair": f"{PAIRS[p + 2][0]}-{PAIRS[p + 2][1]}",
            "n_valid_denom": int(den.sum()),
            "n_zero_denom_either": int((~den).sum()),
            "n_same_support": int(same_supp.sum()),
            "frac_same_support": float(same_supp.mean()),
            "mean_support_intersection": float(inter.mean()),
            "mean_support_union": float(union.mean()),
            "ratio_median": float(np.median(ratio)),
            "ratio_p05": float(np.quantile(ratio, 0.05)),
            "ratio_p95": float(np.quantile(ratio, 0.95)),
            "ratio_min": float(ratio.min()),
            "ratio_max": float(ratio.max()),
            "resid_min": float(q[0]), "resid_median": float(q[1]),
            "resid_p95": float(q[2]), "resid_p99": float(q[3]),
            "resid_p999": float(q[4]), "resid_max": float(q[5]),
            "n_resid_lt_1e_6": int((resid < 1e-6).sum()),
            "n_resid_lt_1e_5": int((resid < 1e-5).sum()),
            "n_nonpositive_projection": int((c <= 0).sum()),
        })
    cg = pd.DataFrame(cmp)
    theory = np.log(50.0 / 30.0) / np.log(70.0 / 50.0)
    lo_ratio = cg.loc[0, "ratio_median"]
    cg["theory_ratio"] = np.nan
    cg.loc[0, "theory_ratio"] = theory
    cg["abs_ratio_minus_theory"] = np.nan
    cg.loc[0, "abs_ratio_minus_theory"] = abs(lo_ratio - theory)
    cg["max_abs_ratio_minus_theory"] = np.nan
    cg.loc[0, "max_abs_ratio_minus_theory"] = float(
        np.max(np.abs((nrm[0] / nrm[1]) / theory - 1.0)))

    # Synthetic ln-z check of the below-first-layer path (z0=50, h=30; z0=50 ~ h).
    zsyn = np.full((N_LEVELS, 1, 1), 50.0)
    zsyn[1:, 0, 0] = 70.0 + np.arange(N_LEVELS - 1) * 10.0
    isyn, wsyn = build_agl_table(zsyn, {30.0}, True)
    # build_agl_table expects an array/list of targets
    ok = np.all(isyn == -1)
    wb = float(wsyn[0, 0, 0])
    f0 = np.log(50.0)
    f10 = np.log(10.0)
    val = wb * f0 + (1.0 - wb) * f10
    synth = {
        "z0_m": 50.0, "target_m": 30.0,
        "idx": int(isyn[0, 0, 0]), "w": wb,
        "correct_w_for_f0": float(np.log(30.0 / 10.0) / np.log(50.0 / 10.0)),
        "w_is_complement": bool(np.isclose(wb, 1 - np.log(30.0 / 10.0) /
                                            np.log(50.0 / 10.0))),
        "value_logz": float(val), "truth_logz": float(np.log(30.0)),
        "value_is_f10_side": bool(np.isclose(val, f10, atol=0.05)),
        "at_10_idx": int(build_agl_table(zsyn, {10.0}, True)[0][0, 0, 0]),
        "at_10_value": None,
        "at_z0_idx": int(build_agl_table(zsyn, {50.0}, True)[0][0, 0, 0]),
        "at_z0_w": float(build_agl_table(zsyn, {50.0}, True)[1][0, 0, 0]),
        "w_at_49_99": float(build_agl_table(zsyn, {49.999}, True)[1][0, 0, 0]),
        "w_correct_49_99": float(
            np.log(49.999 / 10.0) / np.log(50.0 / 10.0)),
    }
    fld = np.log(zsyn)
    f10arr = np.full((1, 1), np.log(10.0), dtype=np.float32)
    i10, w10 = build_agl_table(zsyn, [10.0], True)
    i50, w50 = build_agl_table(zsyn, [50.0], True)
    i30, w30 = build_agl_table(zsyn, [30.0], True)
    i4999, w4999 = build_agl_table(zsyn, [49.999], True)
    synth["at_10_value"] = float(aglmod.agl_interp(fld, i10, w10, f10arr)[0, 0, 0])
    synth["at_10_expected"] = float(np.log(10.0))
    synth["at_10_abs_err"] = abs(synth["at_10_value"] - np.log(10.0))
    synth["at_30_value"] = float(aglmod.agl_interp(fld, i30, w30, f10arr)[0, 0, 0])
    synth["at_30_expected"] = float(np.log(30.0))
    synth["at_30_abs_err"] = abs(synth["at_30_value"] - np.log(30.0))
    synth["at_z0_value"] = float(aglmod.agl_interp(fld, i50, w50, f10arr)[0, 0, 0])
    synth["at_z0_abs_err"] = abs(synth["at_z0_value"] - np.log(50.0))
    synth["at_49_99_value"] = float(aglmod.agl_interp(fld, i4999, w4999, f10arr)[0, 0, 0])
    synth["at_49_99_expected"] = float(np.log(49.999))

    return {
        "heights": wh, "pairs": pg, "comp": cg,
        "idx": idx, "w": w, "W": W, "G": G, "nrm": nrm,
        "synth": synth, "static_equal": bool(all(static_equal)),
        "static_sha": sha_file(Path(statics_dir) / "fold1" / "static" / "statics.npz"),
        "z_static": z_static, "idx_static": idx, "w_static": w,
        "n_obs": valid11.sum(axis=0).astype(int).tolist(),
        "n_obs_min": valid11.min(axis=0).astype(int).tolist(),
    }


def dynamic_audit(wrf_root, z_static, idx_static, w_static):
    from netCDF4 import Dataset, chartostring

    times = []
    heights_rows = []
    level_rows = []
    times_rows = []
    for date, hh in DATES:
        fn = Path(wrf_root) / f"wrfout_d04_{date}_{hh:02d}:00:00"
        with Dataset(fn) as nc:
            v = nc.variables
            ph = np.asarray(v["PH"][0], dtype=np.float64)
            phb = np.asarray(v["PHB"][0], dtype=np.float64)
            hgt = np.asarray(v["HGT"][0], dtype=np.float64)
            t0 = str(chartostring(v["Times"][0])).strip()
            xt = float(np.asarray(v["XTIME"][0]).flat[0])
            sim = str(getattr(nc, "SIMULATION_START_DATE", ""))
            start = str(getattr(nc, "START_DATE", ""))
            has_fill = any(hasattr(v[n], "_FillValue") or hasattr(v[n], "missing_value")
                           for n in ("PH", "PHB", "HGT"))
            units = {"PH": str(getattr(v["PH"], "units", "")),
                     "PHB": str(getattr(v["PHB"], "units", "")),
                     "HGT": str(getattr(v["HGT"], "units", ""))}
            nz = int(np.isnan(ph).sum() + np.isnan(phb).sum() + np.isnan(hgt).sum())
            from netCDF4 import Dataset as _
            mask_sum = int(np.ma.getmaskarray(v["PH"][0]).sum() +
                           np.ma.getmaskarray(v["PHB"][0]).sum() +
                           np.ma.getmaskarray(v["HGT"][0]).sum())
            data = v["PH"][0, :, :, :].shape
            gattr = None

        zif = (ph + phb) / G - hgt
        zm = (zif[:-1] + zif[1:]) / 2.0
        zm23 = zm[:N_LEVELS]
        zdiff = zm23 - z_static[:N_LEVELS]
        idxd, wd = build_agl_table(zm23, HEIGHTS, True)

        fold = 1 if date < "2020-07-11" else (2 if date < "2020-07-18" else
                                             (3 if date < "2020-07-25" else 4))
        times.append({"utc": t0, "fold": fold, "xtime": xt,
                      "simulation_start": sim, "start_date": start,
                      "times_match": bool(t0 == f"{date}_{hh:02d}:00:00"),
                      "n_nan": nz, "n_masked": mask_sum,
                      "has_fill_attr": bool(has_fill),
                      "units": json.dumps(units, ensure_ascii=False),
                      "ph_shape": str(ph.shape), "xtime_unit": "minutes"})
        times_rows.append(times[-1])
        n_idx_changed8 = int((idxd[1:9] != idx_static[1:9]).sum())
        same28 = int((idxd[1] == idxd[2]).sum())
        same_bracket = int(((idxd[1] == idxd[2]) & (idxd[2] == idxd[3])).sum())
        times[-1].update({
            "n_idx_changed_8": n_idx_changed8,
            "same_support_30_50_n": same28,
            "same_bracket_30_50_70_n": int(same_bracket),
            "frac_same_bracket_30_50_70": float(same_bracket / N_COL),
            "z_diff_mean_23": float(zdiff.mean()),
            "z_diff_min_23": float(zdiff.min()),
            "z_diff_max_23": float(zdiff.max()),
            "z_diff_absmax_23": float(np.max(np.abs(zdiff))),
        })
        for t in range(8):
            h = float(HEIGHTS[t + 1])
            he = int((idxd[t + 1] != idx_static[t + 1]).sum())
            s = int((idxd[t + 1] == idxd[t + 2]).sum())
            heights_rows.append({
                "utc": t0, "fold": fold, "height_m": h,
                "idx_static_mode": int(np.bincount(idx_static[t + 1].ravel()).argmax()),
                "idx_dynamic_mode": int(np.bincount(np.clip(idxd[t + 1], 0, N_LEVELS - 2).ravel()).argmax()),
                "n_idx_changed": he,
                "frac_idx_changed": he / N_COL,
                "n_same_idx_lo": s,
                "frac_same_idx_lo": s / N_COL,
                "w_static_mean": float(w_static[t + 1].mean()),
                "w_dynamic_mean": float(wd[t + 1].mean()),
                "w_dynamic_min": float(wd[t + 1].min()),
                "w_dynamic_max": float(wd[t + 1].max()),
                "z_static_mean": float(z_static[t + 1].mean()),
                "z_dynamic_mean": float(zm23[t + 1].mean()),
                "z_diff_mean": float(zdiff[t + 1].mean()),
                "z_diff_absmax": float(np.abs(zdiff[t + 1]).max()),
            })
        for k in range(N_LEVELS):
            level_rows.append({
                "utc": t0, "fold": fold, "level_index": k,
                "z_static_mean": float(z_static[k].mean()),
                "z_dynamic_mean": float(zm23[k].mean()),
                "z_diff_mean": float(zdiff[k].mean()),
                "z_diff_absmax": float(np.abs(zdiff[k]).max()),
            })
        # The theory ratio only needs identical bracketing.  Compute the
        # ratio on the dynamic tables too (no clipping).
        J = np.zeros((4, N_LEVELS + 1, N_COL), dtype=np.float64)
        # 30,50,70 only -- reuse tiny weight computation locally
        ti = [1, 2, 3]
        for j, t in enumerate(ti):
            kk = idxd[t].ravel()
            ww = wd[t].astype(np.float64).ravel()
            cs = np.arange(N_COL)
            m = kk >= 0
            J[j, kk[m], cs[m]] = ww[m]
            J[j, kk[m] + 1, cs[m]] = 1 - ww[m]
            m = kk == -1
            J[j, 0, cs[m]] = ww[m]
            J[j, N_LEVELS, cs[m]] = 1 - ww[m]
            m = kk == -2
            J[j, N_LEVELS, cs[m]] = 1
        gg1 = (J[1] - J[0]) / DZ[1]
        gg2 = (J[2] - J[1]) / DZ[2]
        nn1 = np.linalg.norm(gg1, axis=0)
        nn2 = np.linalg.norm(gg2, axis=0)
        ok = (nn1 > 0) & (nn2 > 0)
        if ok.any():
            rt = nn1[ok] / nn2[ok]
            th = np.log(50.0 / 30.0) / np.log(70.0 / 50.0)
            times[-1]["dynamic_ratio_median"] = float(np.median(rt))
            times[-1]["dynamic_ratio_maxrel"] = float(np.max(np.abs(rt / th - 1)))
            times[-1]["dynamic_ratio_columns"] = int(ok.sum())

    td = pd.DataFrame(times_rows)
    hd = pd.DataFrame(heights_rows)
    ld = pd.DataFrame(level_rows)
    return td, hd, ld


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round3", required=True)
    ap.add_argument("--v2", required=True)
    ap.add_argument("--statics-dir", required=True)
    ap.add_argument("--wrf-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-dynamic", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    oldp = load_all_perhour(args.round3, "round3")
    newp = load_all_perhour(args.v2, "v2")
    old = {k: concat_perhour(oldp, k) for k in oldp["1"]}
    new = {k: concat_perhour(newp, k) for k in newp["1"]}
    checks = {}
    hp = old["hours"].astype(str)
    checks["hours_672_unique"] = len(np.unique(hp)) == 672
    checks["hours_old_new_equal"] = bool(np.array_equal(old["hours"], new["hours"]))
    checks["fold_168_each"] = all(len(oldp[str(f)]["hours"]) == 168 for f in FOLDS)
    for k in ("acc_agl", "acc_y0", "acc_sh", "acc_sh_y0"):
        checks[f"shape_{k}"] = (old[k].shape == new[k].shape and
                                old[k].shape[0] == 672)
    checks["counts_agl_all_11880"] = bool(
        np.array_equal(old["acc_agl"][:, 1:9, 0, 0], np.full((672, 8), 11880.0)) and
        np.array_equal(new["acc_agl"][:, 1:9, 0, 0], np.full((672, 8), 11880.0)))
    checks["counts_sh_all_11880"] = bool(
        np.array_equal(old["acc_sh"][:, :, 0, 0], np.full((672, 8), 11880.0)))
    checks["counts_old_new_equal"] = bool(
        np.array_equal(old["acc_agl"][..., 0], new["acc_agl"][..., 0]))
    checks["old_new_hours_are_expected_test_folds"] = bool(
        (pd.to_datetime(hp) >= pd.Timestamp("2020-07-04")).all())

    aa = static_audit(args.statics_dir, old, new)
    fsum = fold_summary(oldp, newp, aa["heights"])
    fsum.to_csv(out / "v3_agl_by_fold.csv", index=False)
    checks["statics_equal_across_4folds"] = aa["static_equal"]
    checks["requested_8_heights_valid_all_hours"] = bool(
        np.all(np.asarray(aa["n_obs"]) == 672 * 11880))
    checks["no_idx_minus1_any_active"] = bool(
        sum(int((aa["idx"][t] == -1).sum()) for t in range(11)) == 0)
    checks["no_idx_minus3_any"] = bool(
        sum(int((aa["idx"][t] == -3).sum()) for t in range(11)) == 0)
    checks["all_weight_sums_one_1e_12"] = bool(
        aa["heights"]["weight_sum_max_abs_err"].max() <= 1e-12)
    checks["low_two_same_support_all_columns"] = bool(
        aa["comp"].loc[0, "frac_same_support"] == 1.0)
    checks["low_two_resid_lt_1e_6_all"] = bool(
        aa["comp"].loc[0, "n_resid_lt_1e_6"] == N_COL)
    checks["low_two_resid_lt_1e_5_all"] = bool(
        aa["comp"].loc[0, "n_resid_lt_1e_5"] == N_COL)
    checks["low_two_no_zero_denom"] = bool(aa["comp"].loc[0, "n_zero_denom_either"] == 0)
    checks["synthetic_below_first_id_minus1"] = bool(aa["synth"]["idx"] == -1)

    aa["heights"].to_csv(out / "v3_agl_heights.csv", index=False)
    aa["pairs"].to_csv(out / "v3_agl_pairs.csv", index=False)
    aa["comp"].to_csv(out / "v3_agl_gradient_comparisons.csv", index=False)
    with open(out / "v3_agl_synthetic_logz.json", "w") as f:
        json.dump(aa["synth"], f, indent=2)
    with open(out / "v3_agl_synthetic_logz.csv", "w") as f:
        json.dump(aa["synth"], f, indent=2)

    if not args.skip_dynamic:
        td, hd, ld = dynamic_audit(args.wrf_root, aa["z_static"], aa["idx"], aa["w"])
        td.to_csv(out / "v3_agl_dynamic_times.csv", index=False)
        hd.to_csv(out / "v3_agl_dynamic_heights.csv", index=False)
        ld.to_csv(out / "v3_agl_dynamic_levels.csv", index=False)
        checks["dynamic_12_times"] = bool(len(td) == 12)
        checks["dynamic_times_match"] = bool(td["times_match"].all())
        checks["dynamic_no_missing"] = bool((td["n_nan"] == 0).all() and
                                             (td["n_masked"] == 0).all())
        checks["dynamic_low2_same_bracket_all"] = bool(
            (td["same_bracket_30_50_70_n"] == N_COL).all())
        checks["dynamic_idx_changes_observed"] = bool((td["n_idx_changed_8"] > 0).any())
        checks["dynamic_30_50_70_brackets_unchanged"] = bool(
            (hd.loc[hd["height_m"].isin([30, 50, 70]), "n_idx_changed"] == 0).all())
    else:
        td = hd = ld = None

    summary = {
        "n_hours": 672, "n_folds": 4, "n_rows_level": int(len(aa["heights"])),
        "n_pair_rows": int(len(aa["pairs"])),
        "n_obs_30_500_each": int(672 * 11880),
        "statics_sha_fold1": aa["static_sha"],
        "theory_ratio": float(np.log(50 / 30) / np.log(70 / 50)),
        "height_obs": aa["n_obs"],
        "checks": checks,
        "all_checks_pass": bool(all(bool(v) for v in checks.values())),
    }
    with open(out / "v3_agl_audit_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    with open(out / "v3_agl_checks.json", "w") as f:
        json.dump(checks, f, indent=2)
    print(json.dumps(summary, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
