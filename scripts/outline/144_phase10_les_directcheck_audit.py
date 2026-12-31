#!/usr/bin/env python3
"""Audit the round-3 first-hour layer-pair error-cosine check.

Reads only saved diagnostics/accumulators from the historic round-3 RUN:
  foldF/directcheck/diag/*.npz   (11-level fields for the first UTC test hour)
  foldF/directcheck/*perhour.npz (1 hour accumulators, produced by --only_stamps)
  foldF/test/*perhour.npz        (168-hour official test accumulators)

It reconstructs the layer-pair error cosine from (a) the 11-level fields inner
product, (b) the direct-check 1-hour accumulators, and (c) the same timestamp
inside the full test accumulator.  The original absolute criterion 1e-8 is kept
verbatim; no looser tolerance is substituted.  No model evaluation is run.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

HEIGHTS = np.array([30, 50, 70, 100, 150, 200, 300, 500], dtype=float)
PAIRS = [f"{int(lo)}-{int(hi)}" for lo, hi in zip(HEIGHTS[:-1], HEIGHTS[1:])]
TAG = "p4_27to1_reg_p10r2_fold{}"
THRESHOLD = 1e-8


def acc_cos(npz_path, idx):
    with np.load(npz_path, allow_pickle=False) as z:
        n = float(z["acc_agl"][idx, 1, 0, 0])
        e = np.sqrt(z["acc_agl"][idx, 1:9, 0, 1].astype(np.float64) / n)
        s = np.sqrt(z["acc_sh"][idx, 1:8, 0, 1].astype(np.float64) / n)
    dz = np.diff(HEIGHTS)
    rho = (e[:-1] ** 2 + e[1:] ** 2 - (s * dz) ** 2) / (2 * e[:-1] * e[1:])
    return n, e, s, rho


def diag_cos(diag_path):
    with np.load(diag_path, allow_pickle=False) as z:
        mean_u, mean_v = z["mean_u"], z["mean_v"]
        truth_u, truth_v = z["truth_u"], z["truth_v"]
    eu = mean_u[1:9].astype(np.float64) - truth_u[1:9].astype(np.float64)
    ev = mean_v[1:9].astype(np.float64) - truth_v[1:9].astype(np.float64)
    e = np.sqrt((eu ** 2 + ev ** 2).mean(axis=(1, 2)))
    rho = ((eu[:-1] * eu[1:] + ev[:-1] * ev[1:]).mean(axis=(1, 2))
           / (e[:-1] * e[1:]))
    return e, rho


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True,
                    help="historic round-3 RUN (read only)")
    ap.add_argument("--out", type=Path, default=Path("docs/phase10"))
    ap.add_argument("--fold-hours", type=Path, default=None,
                    help="fold_hours.csv for first-test-hour stamps")
    a = ap.parse_args()
    run = a.run
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    fh = a.fold_hours
    if fh is None:
        # The review worktree has no results by design; read the frozen fold
        # table from the (read-only) main checkout.  --fold-hours overrides.
        repo = Path(__file__).resolve().parents[2]
        fh = repo.parent / "schrodinger-bridge-sr-micrometeorology" / \
            "results/phase10/round2_20261230T095638Z/d1/fold_hours.csv"
    hours = pd.read_csv(fh, parse_dates=["utc"])
    rows = []
    per_fold = []
    for f in (1, 2, 3, 4):
        tag = TAG.format(f)
        stamp = str(hours[(hours.fold == f) & (hours.source == "d02_myj")
                           & (hours.role == "test")].utc.min())
        utc = pd.Timestamp(stamp).strftime("%Y-%m-%dT%H:%M:%S")
        stamp_files = f"*{pd.Timestamp(stamp).strftime('%Y%m%dT%H%M%S')}.npz"
        files = sorted((run / f"fold{f}/directcheck/diag").glob(stamp_files))
        assert len(files) == 1, (f, files)
        e_d, rho_d = diag_cos(files[0])
        test = run / f"fold{f}/test/{tag}_perhour.npz"
        dc = run / f"fold{f}/directcheck/{tag}_perhour.npz"
        with np.load(test, allow_pickle=False) as z:
            ts = pd.to_datetime(z["hours"])
            idx = int(np.flatnonzero(ts == pd.Timestamp(stamp))[0])
        n, e_t, s_t, rho_t = acc_cos(test, idx)
        n2, e_c, s_c, rho_c = acc_cos(dc, 0)
        assert n == n2 == 11880
        assert np.allclose(e_d, e_t, rtol=2e-5, atol=1e-9)
        d_dc = np.abs(rho_d - rho_c)
        d_dt = np.abs(rho_d - rho_t)
        d_ct = np.abs(rho_c - rho_t)
        for j, pair in enumerate(PAIRS):
            rows.append(dict(fold=f, utc=utc, pair=pair, n=int(n),
                             e_lower=float(e_t[j]), e_upper=float(e_t[j + 1]),
                             rho_diag=float(rho_d[j]), rho_direct_perhour=float(rho_c[j]),
                             rho_formal_test=float(rho_t[j]),
                             abs_diag_direct=float(d_dc[j]),
                             abs_diag_formal=float(d_dt[j]),
                             abs_direct_formal=float(d_ct[j]),
                             fail_diag_direct_1e8=bool(d_dc[j] > THRESHOLD),
                             fail_diag_formal_1e8=bool(d_dt[j] > THRESHOLD),
                             fail_direct_formal_1e8=bool(d_ct[j] > THRESHOLD)))
        per_fold.append(dict(fold=f, utc=utc, n_cases=7, n_cells=int(n),
                             max_diag_direct=float(d_dc.max()),
                             max_diag_formal=float(d_dt.max()),
                             max_direct_formal=float(d_ct.max()),
                             fail_diag_direct_1e8=int((d_dc > THRESHOLD).sum()),
                             fail_diag_formal_1e8=int((d_dt > THRESHOLD).sum()),
                             fail_direct_formal_1e8=int((d_ct > THRESHOLD).sum())))
    df = pd.DataFrame(rows)
    df.to_csv(out / "les_directcheck_audit.csv", index=False)
    pf = pd.DataFrame(per_fold)
    pf.to_csv(out / "les_directcheck_audit_by_fold.csv", index=False)
    sm = dict(
        note="round-3 first UTC test hour per fold; 11 AGL levels -> 9 target levels -> 7 adjacent pairs",
        criterion_abs=THRESHOLD,
        criterion="abs(cosine_reconstructed - cosine_direct) <= 1e-8 (original; not relaxed)",
        n_folds=4, n_pairs_per_fold=7, n_cases=len(df), n_cells_per_level=11880,
        n_levels=11, n_target_levels=9, n_pair=7,
        batch_info=dict(folds=4, hours_per_fold=1, batch_size=1, n_ensemble=1,
                        weights="model", device="cuda:0",
                        stamps=[x["utc"] for x in per_fold]),
        overall=dict(max_diag_direct=float(df.abs_diag_direct.max()),
                     max_diag_formal=float(df.abs_diag_formal.max()),
                     max_direct_formal=float(df.abs_direct_formal.max()),
                     fail_diag_direct_1e8=int(df.fail_diag_direct_1e8.sum()),
                     fail_diag_formal_1e8=int(df.fail_diag_formal_1e8.sum()),
                     fail_direct_formal_1e8=int(df.fail_direct_formal_1e8.sum())),
        supersedes="round-3 shear_directcheck_summary.json used tolerance_abs=1e-5 and passed=true; that looser tolerance does not replace the 1e-8 criterion here",
    )
    (out / "les_directcheck_audit_summary.json").write_text(
        json.dumps(dict(sm, by_fold=per_fold), ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(sm["overall"], ensure_ascii=False))
    print(pf.to_string(index=False))


if __name__ == "__main__":
    main()
