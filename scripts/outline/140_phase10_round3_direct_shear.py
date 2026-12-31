#!/usr/bin/env python3
"""Direct field check for the round-3 shear accounting.

For the first UTC test hour of each fold, compare the shear error cosine
reconstructed from acc_sh/acc_sh_y0 with an inner product computed directly
from the 11-layer diagnostic fields written by 84_ensemble_eval.py.  This is
a numerical implementation check only, not a new scientific result.

The companion shell 141_phase10_round3_diag.sh calls the evaluator with
--only_stamps and --phase10_validate_dir before this script.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
D1 = ROOT / "results/phase10/round2_20261230T095638Z/d1"
TAG = "p4_27to1_reg_p10r2_fold{}"
HEIGHTS = np.array([30, 50, 70, 100, 150, 200, 300, 500], dtype=float)
PAIRS = [(a, b) for a, b in zip(HEIGHTS[:-1], HEIGHTS[1:])]


def first_test_utc(f: int) -> pd.Timestamp:
    h = pd.read_csv(D1 / "fold_hours.csv", parse_dates=["utc"])
    s = h[(h["fold"] == f) & (h["source"] == "d02_myj") & (h["role"] == "test")]["utc"]
    assert len(s) == 168
    return s.min()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--diag-root", type=Path, default=None,
                    help="default: RUN/foldF/directcheck/diag (as written by 141)")
    a = ap.parse_args()
    run = a.run.resolve()
    rows, meta = [], {"run": str(run), "n_hours": 4, "note": "first UTC test hour per fold"}
    for f in (1, 2, 3, 4):
        tag = TAG.format(f)
        stamp = first_test_utc(f).strftime("%Y%m%dT%H%M%S")
        droot = a.diag_root or (run / f"fold{f}/directcheck/diag")
        files = sorted(droot.glob(f"*{stamp}.npz"))
        if len(files) != 1:
            raise FileNotFoundError(f"{droot} matches for {stamp}: {files}")
        with np.load(files[0], allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
        for key in ("truth_u", "truth_v", "y0_u", "y0_v", "mean_u", "mean_v"):
            assert d[key].ndim == 3 and d[key].shape[0] == 11
            assert np.isfinite(d[key]).all()
        eu = d["mean_u"][1:9].astype(np.float64) - d["truth_u"][1:9].astype(np.float64)
        ev = d["mean_v"][1:9].astype(np.float64) - d["truth_v"][1:9].astype(np.float64)
        e = np.sqrt((eu ** 2 + ev ** 2).mean(axis=(1, 2)))
        du = (d["mean_u"][1:9] - d["truth_u"][1:9]) * 1.0
        dv = (d["mean_v"][1:9] - d["truth_v"][1:9]) * 1.0
        s = np.sqrt(np.mean((np.diff(du, axis=0) ** 2 + np.diff(dv, axis=0) ** 2)
                            / (np.diff(HEIGHTS)[:, None, None] ** 2), axis=(1, 2)))

        with np.load(run / f"fold{f}/test/{tag}_perhour.npz", allow_pickle=False) as zz:
            z = {k: zz[k] for k in zz.files}
        hours = pd.to_datetime(z["hours"])
        idx = int(np.flatnonzero(hours == pd.Timestamp(stamp).to_pydatetime())[0])
        n = z["acc_agl"][idx, 1, 0, 0].astype(float)
        assert n == 11880
        e_acc = np.sqrt(z["acc_agl"][idx, 1:9, 0, 1] / n)
        e0_acc = np.sqrt(z["acc_y0"][idx, 1:9, 0, 1] / n)
        s_acc = np.sqrt(z["acc_sh"][idx, 1:8, 0, 1] / n)
        s0_acc = np.sqrt(z["acc_sh_y0"][idx, 1:8, 0, 1] / n)
        # The diagnostic fields are stored as float32; the per-hour sums are
        # accumulated in float64.  Agreement is therefore limited by the
        # float32 storage/accumulation precision (~7e-6 relative in practice),
        # not by the 1e-12 round-off of a float64-only calculation.
        np.testing.assert_allclose(e, e_acc, rtol=2e-5, atol=1e-9)
        np.testing.assert_allclose(s, s_acc, rtol=2e-5, atol=1e-9)
        dz = np.diff(HEIGHTS)
        rho_acc = (e_acc[:-1] ** 2 + e_acc[1:] ** 2 - (s_acc * dz) ** 2) / (2 * e_acc[:-1] * e_acc[1:])
        rho_inner = (eu[:-1] * eu[1:] + ev[:-1] * ev[1:]).mean(axis=(1, 2)) / (e[:-1] * e[1:])
        denom = e_acc[:-1] * e_acc[1:]
        for j, (lo, hi) in enumerate(PAIRS):
            rows.append(dict(fold=f, utc=pd.Timestamp(stamp).strftime("%Y-%m-%dT%H:%M:%S"),
                             pair=f"{int(lo)}-{int(hi)}",
                             e_lower=float(e_acc[j]), e_upper=float(e_acc[j + 1]),
                             shear_rmse=float(s_acc[j]), rho_acc=float(rho_acc[j]),
                             rho_inner=float(rho_inner[j]),
                             abs_diff=float(abs(rho_acc[j] - rho_inner[j])),
                             zero_norm=bool(denom[j] == 0)))
        meta[f"fold{f}"] = {"stamp": stamp, "diag_file": str(files[0]),
                            "max_abs_diff": float(np.max(np.abs(rho_acc - rho_inner)))}
    t = pd.DataFrame(rows)
    out = run / "results"
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "shear_directcheck.csv", index=False)
    mx = float(t["abs_diff"].max())
    # The saved diagnostic fields are float32 (~7e-6 relative rounding), so a
    # 1e-12 or 1e-8 absolute criterion would only test storage precision, not
    # the accumulator definition.  Keep the tolerance at 1e-5 and record it.
    tol = 1e-5
    res = dict(meta, n_cases=int(len(t)), max_abs_diff=mx,
               zero_norm=int(t["zero_norm"].sum()), tolerance_abs=tol,
               criterion="max_abs_diff < tolerance_abs and zero_norm == 0",
               passed=bool(mx < tol and not t["zero_norm"].any()))
    (out / "shear_directcheck_summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n")
    (out / "shear_checks.json").write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
