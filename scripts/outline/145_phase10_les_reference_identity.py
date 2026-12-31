#!/usr/bin/env python3
"""B 项身份/数值检查：new formal vs old test、同次 diag vs accumulator、单帧 batch 效应。

只用已有只读输出；不训练、不写原 RUN。是 freeze §1 的数值审计，不是新科学结果。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

TAG = "p4_27to1_reg_p10r2_fold{}"
HEIGHTS = np.array([10, 30, 50, 70, 100, 150, 200, 300, 500], dtype=float)
DZ = np.diff(HEIGHTS[1:])
PAIR_NAMES = [f"{int(a)}-{int(b)}" for a, b in zip(HEIGHTS[1:-1], HEIGHTS[2:])]
RTOL, ATOL, COS_TOL = 1e-10, 1e-12, 1e-8


def diag_metrics(path: Path):
    """From one 11-level field: e (8 start levels), s and direct cosine (7 pairs)."""
    with np.load(path, allow_pickle=False) as z:
        du = z["mean_u"][1:9].astype(np.float64) - z["truth_u"][1:9].astype(np.float64)
        dv = z["mean_v"][1:9].astype(np.float64) - z["truth_v"][1:9].astype(np.float64)
    e2 = (du ** 2 + dv ** 2).mean(axis=(1, 2))
    e = np.sqrt(e2)
    s2 = ((np.diff(du, axis=0) ** 2 + np.diff(dv, axis=0) ** 2) / DZ[:, None, None] ** 2).mean(axis=(1, 2))
    s = np.sqrt(s2)
    num = (du[:-1] * du[1:] + dv[:-1] * dv[1:]).mean(axis=(1, 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        cos_direct = num / (e[:-1] * e[1:])
        cos_formula = (e2[:-1] + e2[1:] - s2 * DZ ** 2) / (2 * e[:-1] * e[1:])
    return e, s, cos_direct, cos_formula


def perhour_metrics(path: Path):
    with np.load(path, allow_pickle=False) as z:
        n = z["acc_agl"][:, 1, 0, 0].astype(np.float64)
        e = np.sqrt(z["acc_agl"][:, 1:9, 0, 1].astype(np.float64) / n[:, None])
        s = np.sqrt(z["acc_sh"][:, 1:8, 0, 1].astype(np.float64) / n[:, None])
        hours = pd.to_datetime(z["hours"])
    cos = (e[:, :-1] ** 2 + e[:, 1:] ** 2 - (s * DZ) ** 2) / (2 * e[:, :-1] * e[:, 1:])
    assert np.isfinite(e).all() and np.isfinite(s).all() and np.isfinite(cos).all()
    return hours, e, s, cos, n


def stamp(path: Path) -> str:
    # files end in YYYYMMDDTHHMMSS.npz
    return path.stem.rsplit("_", 1)[-1]


def rows_for(a, b, compare, fold, is_level=True):
    """a/b are (T,...) arrays at same T; emit long CSV rows and fail counts."""
    out = []
    for t in range(a.shape[0]):
        for j in range(a.shape[1]):
            av, bv = float(a[t, j]), float(b[t, j])
            ad = abs(av - bv)
            out.append(dict(comparison=compare, fold=fold, time_index=t,
                            name=(f"{int(HEIGHTS[j])}m" if is_level else PAIR_NAMES[j]),
                            a=av, b=bv, abs_diff=ad,
                            rel_diff=ad / max(abs(bv), 1e-300),
                            pass_strict=bool(np.isclose(av, bv, rtol=RTOL, atol=ATOL))))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--old-run", type=Path, required=True)
    ap.add_argument("--new-run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    old, new, out = args.old_run.resolve(), args.new_run.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    summary, rows_e, rows_c = [], [], []

    for f in (1, 2, 3, 4):
        tag = TAG.format(f)
        nd = sorted((new / f"fold{f}" / "diag").glob("*.npz"))
        nt = sorted((old / f"fold{f}" / "directcheck" / "diag").glob("*.npz"))
        oh, oe, os_, oc, on = perhour_metrics(old / f"fold{f}" / "directcheck" / f"{tag}_perhour.npz")
        th, te, ts, tc, tn = perhour_metrics(old / f"fold{f}" / "test" / f"{tag}_perhour.npz")
        nh, ne, ns, nc, nn = perhour_metrics(new / f"fold{f}" / f"{tag}_perhour.npz")

        # rows: new formal diag vs its own formal accumulator
        dh = [pd.Timestamp(stamp(p)) for p in nd]
        # compare on all new diag stamps (2 for f1-3, 168 for f4)
        e_nd = np.array([diag_metrics(p)[0] for p in nd])
        s_nd = np.array([diag_metrics(p)[1] for p in nd])
        c_nd = np.array([diag_metrics(p)[2] for p in nd])
        ci = [int(np.flatnonzero(nh == t)[0]) for t in dh]
        for rr in rows_for(e_nd, ne[ci], "new_formal_diag_vs_same_pass_acc", f, True): rows_e.append(rr)
        for rr in rows_for(c_nd, nc[ci], "new_formal_diag_vs_same_pass_acc", f, False): rows_c.append(rr)

        # old direct diag vs old direct accumulator (one first hour)
        e_od, s_od, c_od, _ = diag_metrics(nt[0])
        oi = int(np.flatnonzero(oh == pd.Timestamp(stamp(nt[0])))[0])
        for rr in rows_for(e_od[None], oe[oi:oi+1], "old_direct_diag_vs_same_pass_acc", f, True): rows_e.append(rr)
        for rr in rows_for(c_od[None], oc[oi:oi+1], "old_direct_diag_vs_same_pass_acc", f, False): rows_c.append(rr)

        # old direct accumulator vs old formal test accumulator (same hour)
        di = [int(np.flatnonzero(th == t)[0]) for t in oh]
        for rr in rows_for(oe, te[di], "old_direct_acc_vs_old_test_acc", f, True): rows_e.append(rr)
        for rr in rows_for(oc, tc[di], "old_direct_acc_vs_old_test_acc", f, False): rows_c.append(rr)

        # new formal accumulator vs old formal test (all overlapping hours)
        ii = [int(np.flatnonzero(th == t)[0]) for t in nh]
        for rr in rows_for(ne, te[ii], "new_formal_acc_vs_old_test_acc", f, True): rows_e.append(rr)
        for rr in rows_for(nc, tc[ii], "new_formal_acc_vs_old_test_acc", f, False): rows_c.append(rr)

        # new formal diag vs old direct diag: batch-1 vs batch-2 field difference
        e_bd = np.linalg.norm(e_nd[0] - e_od)
        s_bd = np.max(np.abs(s_nd[0] - s_od)) if f else np.nan
        for rr in rows_for(e_nd[:1], e_od[None], "new_formal_diag_vs_old_direct_diag", f, True): rows_e.append(rr)
        for rr in rows_for(c_nd[:1], c_od[None], "new_formal_diag_vs_old_direct_diag", f, False): rows_c.append(rr)

        # direct identity between formula cos and direct inner product in float64
        formula_diff = float(np.max(np.abs(c_nd - np.array([diag_metrics(p)[3] for p in nd]))))

        for nm, a, b, isc in [
            ("new_formal_diag_vs_same_pass_acc", e_nd, ne[ci], True),
            ("old_direct_diag_vs_same_pass_acc", e_od[None], oe[oi:oi+1], True),
            ("old_direct_acc_vs_old_test_acc", oe, te[di], True),
            ("new_formal_acc_vs_old_test_acc", ne, te[ii], True),
            ("new_formal_diag_vs_old_direct_diag", e_nd[:1], e_od[None], True),
        ]:
            if isc:
                ad = np.abs(a - b)
                fail = int((~np.isclose(a, b, rtol=RTOL, atol=ATOL)).sum())
                summary.append(dict(comparison=nm, fold=f, n_hours=len(a), n_checks=ad.size,
                                    fail_strict=fail, max_abs=float(ad.max()),
                                    max_rel=float(np.max(ad / np.maximum(np.abs(b), 1e-300))), kind="rmse"))
        for nm, a, b in [
            ("new_formal_diag_vs_same_pass_acc", c_nd, nc[ci]),
            ("old_direct_diag_vs_same_pass_acc", c_od[None], oc[oi:oi+1]),
            ("old_direct_acc_vs_old_test_acc", oc, tc[di]),
            ("new_formal_acc_vs_old_test_acc", nc, tc[ii]),
            ("new_formal_diag_vs_old_direct_diag", c_nd[:1], c_od[None]),
        ]:
            ad = np.abs(a - b)
            summary.append(dict(comparison=nm, fold=f, n_hours=len(a), n_checks=ad.size,
                                fail_strict=int((ad >= COS_TOL).sum()), max_abs=float(ad.max()),
                                max_rel=np.nan, kind="cosine"))
        summary.append(dict(comparison="float64_cos_formula_vs_direct_inner", fold=f, n_hours=len(nd),
                            n_checks=1, fail_strict=0, max_abs=formula_diff,
                            max_rel=np.nan, kind="identity"))
        print("fold", f, "new diag hours", len(nd), "new acc hours", len(nh),
              "old diag", len(nt), "old acc", len(oh), "old test", len(th))

    pd.DataFrame(rows_e).to_csv(out / "les_reference_identity_rmse.csv", index=False)
    pd.DataFrame(rows_c).to_csv(out / "les_reference_identity_cosine.csv", index=False)
    sm = pd.DataFrame(summary)
    sm.to_csv(out / "les_reference_identity_summary.csv", index=False)
    meta = dict(rtol_rmse=RTOL, atol_rmse=ATOL, cosine_tol=COS_TOL,
                note="RMSE=same-pass field vs accumulator; strict thresholds preserved from freeze; fail_strict is count not passing np.isclose")
    (out / "les_reference_identity_checks.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    print(sm.groupby(["comparison", "kind"]).agg(fail=("fail_strict", "sum"), max_abs=("max_abs", "max")).to_string())


if __name__ == "__main__":
    main()
