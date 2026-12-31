#!/usr/bin/env python3
"""Re-audit the 145 cosine criterion and the missing acc_sh/acc_sh_y0 checks.

Reads the frozen old B identity CSVs, the old B RUN's per-hour accumulators and
diag fields, and the preceding round-3 test accumulators.  It never overwrites
the old files.  The B formal run has no acc_sh_y0 field; the frozen round-3
test accumulator is used after checking exact equality of the B and round-3
acc_agl, acc_y0 and acc_sh arrays over every B-inference hour.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


RTOL = 1e-10
ATOL = 1e-12
COS_TOL = 1e-8
HEIGHTS = np.array([30, 50, 70, 100, 150, 200, 300, 500], dtype=float)
PAIRS = [f"{int(a)}-{int(b)}" for a, b in zip(HEIGHTS[:-1], HEIGHTS[1:])]
DZ = np.diff(HEIGHTS)
TAG = "p4_27to1_reg_p10r2_fold{}"


def parse_hours(z):
    return pd.to_datetime(z["hours"])


def read_diag_map(run, fold):
    out = {}
    for p in (run / f"fold{fold}" / "diag").glob("*.npz"):
        t = pd.Timestamp(p.stem.rsplit("_", 1)[-1])
        if t in out:
            raise AssertionError(("duplicate diag", fold, t))
        out[t] = p
    return out


def direct_from_diag(p):
    with np.load(p, allow_pickle=False) as z:
        d = {k: np.asarray(z[k], dtype=np.float64) for k in
             ("truth_u", "truth_v", "y0_u", "y0_v", "mean_u", "mean_v")}
    for k, v in d.items():
        if v.ndim != 3 or v.shape[0] != 11:
            raise AssertionError((k, v.shape))
        if not np.isfinite(v).all():
            raise AssertionError((p, k))
    eu = d["mean_u"][1:9] - d["truth_u"][1:9]
    ev = d["mean_v"][1:9] - d["truth_v"][1:9]
    eu0 = d["y0_u"][1:9] - d["truth_u"][1:9]
    ev0 = d["y0_v"][1:9] - d["truth_v"][1:9]
    e = np.sqrt(np.mean(eu ** 2 + ev ** 2, axis=(1, 2)))
    e0 = np.sqrt(np.mean(eu0 ** 2 + ev0 ** 2, axis=(1, 2)))
    s = np.sqrt(np.mean((np.diff(eu, axis=0) ** 2 + np.diff(ev, axis=0) ** 2)
                        / (DZ[:, None, None] ** 2), axis=(1, 2)))
    s0 = np.sqrt(np.mean((np.diff(eu0, axis=0) ** 2 + np.diff(ev0, axis=0) ** 2)
                         / (DZ[:, None, None] ** 2), axis=(1, 2)))
    rho = (eu[:-1] * eu[1:] + ev[:-1] * ev[1:]).mean(axis=(1, 2)) / (e[:-1] * e[1:])
    rho0 = (eu0[:-1] * eu0[1:] + ev0[:-1] * ev0[1:]).mean(axis=(1, 2)) / (e0[:-1] * e0[1:])
    return dict(e=e, e0=e0, s=s, s0=s0, rho=rho, rho0=rho0)


def reaudit_cosine_and_rmse(identity_dir, out):
    """Strict abs-difference criterion for cosine; original isclose for RMSE."""
    rows = pd.read_csv(identity_dir / "les_reference_identity_cosine.csv")
    rmse = pd.read_csv(identity_dir / "les_reference_identity_rmse.csv")
    if len(rows) != 2520:
        raise AssertionError(len(rows))
    ad = np.abs(rows["a"].astype(float) - rows["b"].astype(float))
    rows["abs_diff_recomputed"] = ad
    rows["abs_diff_matches"] = np.isclose(ad, rows["abs_diff"], rtol=0, atol=0)
    rows["old_pass_strict"] = rows["pass_strict"].astype(bool)
    rows["pass_abs1e-8"] = ad.to_numpy() < COS_TOL
    rows["pass_abs1e-8_recomputed_from_ab"] = ad.to_numpy() < COS_TOL
    rows["new_fail_abs1e-8"] = ~rows["pass_abs1e-8"]
    rows.to_csv(out / "les_reference_identity_cosine_reaudit.csv", index=False)

    g = rows.groupby("comparison", sort=False).agg(
        n=("abs_diff", "size"), old_pass_strict_count=("old_pass_strict", "sum"),
        new_pass_abs1e8_count=("pass_abs1e-8", "sum"),
        new_fail_abs1e8_count=("new_fail_abs1e-8", "sum"),
        max_abs=("abs_diff", "max")).reset_index()
    g["old_pass_strict_count"] = g["old_pass_strict_count"].astype(int)
    g["new_pass_abs1e8_count"] = g["new_pass_abs1e8_count"].astype(int)
    g["new_fail_abs1e8_count"] = g["new_fail_abs1e8_count"].astype(int)

    s = pd.read_csv(identity_dir / "les_reference_identity_summary.csv")
    s = s[s.kind == "cosine"]
    os_ = s.groupby("comparison", sort=False).agg(
        old_summary_fail=("fail_strict", "sum"),
        old_summary_n=("n_checks", "sum")).reset_index()
    g = g.merge(os_, on="comparison", how="left")
    g["summary_matches_abs_criterion"] = (
        g["old_summary_fail"] == g["new_fail_abs1e8_count"])
    g.to_csv(out / "les_reference_identity_cosine_reaudit_summary.csv", index=False)

    # RMSE keeps exactly its frozen np.isclose criterion.
    rp = np.isclose(rmse["a"].astype(float), rmse["b"].astype(float),
                    rtol=RTOL, atol=ATOL)
    if "pass_strict" in rmse.columns:
        rmse["pass_strict_recomputed"] = rp
        rmse_unchanged = bool((rp == rmse["pass_strict"].astype(bool)).all())
    else:
        raise AssertionError("rmse pass_strict missing")
    # For the appendix-level statement, old RMSE fail counts also equal summary.
    s2 = pd.read_csv(identity_dir / "les_reference_identity_summary.csv")
    s2 = s2[s2.kind == "rmse"]
    rsum = s2.groupby("comparison", sort=False).agg(
        old_summary_fail=("fail_strict", "sum"), old_summary_n=("n_checks", "sum")).reset_index()
    checks = dict(
        cosine_n=int(len(rows)),
        cosine_new_pass=int(g.new_pass_abs1e8_count.sum()),
        cosine_new_fail=int(g.new_fail_abs1e8_count.sum()),
        cosine_old_pass_strict=int(g.old_pass_strict_count.sum()),
        cosine_summary_fail_total=int(g.old_summary_fail.sum()),
        all_summary_fail_equal_abs_criterion=bool(g.summary_matches_abs_criterion.all()),
        cosine_abs_diff_recomputed_max_delta=float(np.max(np.abs(
            rows["abs_diff"].astype(float).to_numpy() - ad.to_numpy()))),
        cosine_abs_diff_recomputed_matches_csv_roundoff=bool(
            np.max(np.abs(rows["abs_diff"].astype(float).to_numpy() - ad.to_numpy())) < 1e-15),
        rmse_n=int(len(rmse)),
        rmse_pass_strict_unchanged=rmse_unchanged,
        rmse_pass_count=int(rp.sum()),
        rmse_fail_count=int((~rp).sum()),
        rmse_fail_summary_total=int(rsum.old_summary_fail.sum()),
        criteria_note=("Cosine: strict |a-b| < 1e-8; RMSE: np.isclose(rtol=1e-10, "
                       "atol=1e-12), both frozen values. Only the cosine per-row "
                       "pass_strict label was wrong; old summary fail_strict already used "
                       "the absolute criterion."),
    )
    return rows, g, checks


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--b-run", type=Path, required=True)
    ap.add_argument("--round3-run", type=Path, required=True)
    ap.add_argument("--identity-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    out = a.out.resolve(); out.mkdir(parents=True, exist_ok=True)

    rows, cs, checks = reaudit_cosine_and_rmse(a.identity_dir, out)

    detail, first, pair_summary = [], [], []
    b_key_sets = {}
    arrays_equal = {}
    for f in (1, 2, 3, 4):
        tag = TAG.format(f)
        bp = a.b_run / f"fold{f}" / f"{tag}_perhour.npz"
        rp = a.round3_run / f"fold{f}" / "test" / f"{tag}_perhour.npz"
        with np.load(bp, allow_pickle=False) as zb:
            b_key_sets[f"fold{f}"] = sorted(zb.files)
            bh = parse_hours(zb); b_agl = zb["acc_agl"].astype(np.float64)
            b_y0 = zb["acc_y0"].astype(np.float64); b_sh = zb["acc_sh"].astype(np.float64)
        with np.load(rp, allow_pickle=False) as zr:
            rh = parse_hours(zr); r_agl = zr["acc_agl"].astype(np.float64)
            r_y0 = zr["acc_y0"].astype(np.float64)
            r_sh = zr["acc_sh"].astype(np.float64); r_sh0 = zr["acc_sh_y0"].astype(np.float64)
        rindex = {t: i for i, t in enumerate(rh)}
        rows_idx = np.asarray([rindex.get(t, -1) for t in bh])
        if (rows_idx < 0).any():
            raise AssertionError((f, "B hour missing from round3 perhour"))
        arrays_equal[f"fold{f}_acc_agl"] = bool(np.array_equal(b_agl, r_agl[rows_idx]))
        arrays_equal[f"fold{f}_acc_y0"] = bool(np.array_equal(b_y0, r_y0[rows_idx]))
        arrays_equal[f"fold{f}_acc_sh"] = bool(np.array_equal(b_sh, r_sh[rows_idx]))
        if not all(arrays_equal[f"fold{f}_acc_{k}"] for k in ("agl", "y0", "sh")):
            raise AssertionError((f, arrays_equal))
        # n is identical across model and baseline accumulators in the old outputs
        n = b_agl[:, 1, 0, 0].astype(np.float64)
        e = np.sqrt(b_agl[:, 1:9, 0, 1] / n[:, None])
        e0 = np.sqrt(b_y0[:, 1:9, 0, 1] / n[:, None])
        s = np.sqrt(b_sh[:, 1:8, 0, 1] / n[:, None])
        s0 = np.sqrt(r_sh0[rows_idx][:, 1:8, 0, 1] / n[:, None])
        dmap = read_diag_map(a.b_run, f)
        missing = [str(t) for t in bh if t not in dmap]
        if missing:
            raise FileNotFoundError((f, missing[:3], "diag missing"))
        for i, t in enumerate(bh):
            d = direct_from_diag(dmap[t])
            for dkind, av, bv in (
                ("shear", d["s"], s[i]),
                ("shear_y0", d["s0"], s0[i]),
            ):
                for j in range(7):
                    a_ = float(av[j]); b_ = float(bv[j])
                    ad = abs(a_ - b_)
                    detail.append(dict(
                        kind=dkind, fold=f, utc=t.strftime("%Y-%m-%d %H:%M:%S"),
                        pair=PAIRS[j], direct=a_, accumulated=b_, abs_diff=ad,
                        rel_diff=ad / max(abs(b_), 1e-300),
                        pass_strict=bool(np.isclose(a_, b_, rtol=RTOL, atol=ATOL)),
                        source=("b_diag_perhour" if dkind == "shear"
                                else "accumulated=round3_test_perhour; direct=b_diag")))
            if i == 0:
                for dkind, ee, ss, rho_i in (
                    ("shear_cos", e[i], s[i], d["rho"]),
                    ("shear_y0_cos", e0[i], s0[i], d["rho0"]),
                ):
                    rho_acc = ((ee[:-1] ** 2 + ee[1:] ** 2 - (ss * DZ) ** 2)
                               / (2 * ee[:-1] * ee[1:]))
                    for j in range(7):
                        ad = abs(float(rho_acc[j]) - float(rho_i[j]))
                        first.append(dict(
                            kind=dkind, fold=f, utc=t.strftime("%Y-%m-%d %H:%M:%S"),
                            pair=PAIRS[j], rho_acc=float(rho_acc[j]),
                            rho_direct=float(rho_i[j]), abs_diff=ad,
                            pass_original_abs1e8=bool(ad < COS_TOL),
                            zero_norm=bool(ee[j] * ee[j + 1] == 0),
                            source=("b_diag_perhour" if dkind == "shear_cos"
                                    else "accumulated=round3_test_perhour; direct=b_diag")))
    detail = pd.DataFrame(detail)
    first = pd.DataFrame(first)
    detail.to_csv(out / "les_reference_shear_identity_hourly.csv", index=False)
    first.to_csv(out / "les_reference_shear_identity_firstframe.csv", index=False)

    # Aggregate summaries with max absolute and max relative errors.
    dsum = detail.groupby(["kind", "fold"], sort=False).agg(
        n_checks=("abs_diff", "size"), fail_strict=("pass_strict", lambda x: int((~x).sum())),
        max_abs=("abs_diff", "max"), max_rel=("rel_diff", "max")).reset_index()
    dsum.to_csv(out / "les_reference_shear_identity_summary.csv", index=False)
    fsum = first.groupby(["kind", "fold"], sort=False).agg(
        n_checks=("abs_diff", "size"), fail_original=("pass_original_abs1e8", lambda x: int((~x).sum())),
        max_abs=("abs_diff", "max"), zero_norm=("zero_norm", "sum")).reset_index()
    fsum.to_csv(out / "les_reference_shear_identity_firstframe_summary.csv", index=False)

    for kind, first_kind in (("shear", "shear_cos"), ("shear_y0", "shear_y0_cos")):
        q = detail[detail.kind == kind]
        qf = first[first.kind == first_kind]
        checks[f"{kind}_n_checks"] = int(len(q))
        checks[f"{kind}_fail_isclose_rtol1e-10_atol1e-12"] = int((~q.pass_strict).sum())
        checks[f"{kind}_fail_abs1e8"] = int((q.abs_diff >= 1e-8).sum())
        checks[f"{kind}_max_abs_diff"] = float(q.abs_diff.max())
        checks[f"{kind}_max_rel_diff"] = float(q.rel_diff.max())
        checks[f"{kind}_firstframe_n"] = int(len(qf))
        checks[f"{kind}_firstframe_fail_abs1e8"] = int((~qf.pass_original_abs1e8).sum())
        checks[f"{kind}_firstframe_max_abs_diff"] = float(qf.abs_diff.max())
    checks["arrays_equal_b_vs_round3"] = arrays_equal
    checks["b_formal_has_acc_sh_y0"] = any("acc_sh_y0" in ks for ks in b_key_sets.values())
    checks["b_perhour_keys"] = b_key_sets
    checks["acc_sh_y0_source"] = "round3 test perhour; B acc_agl/acc_y0/acc_sh exact equal"
    checks["hour_count"] = int(detail.utc.nunique())
    (out / "les_reference_shear_identity_checks.json").write_text(
        json.dumps(checks, ensure_ascii=False, indent=2, default=str) + "\n")
    print(json.dumps(checks, ensure_ascii=False, indent=2, default=str))
    print(dsum.to_string(index=False))
    print(fsum.to_string(index=False))
    print(rows.groupby("comparison").agg(
        n=("abs_diff", "size"), oldpass=("old_pass_strict", "sum"),
        newpass=("pass_abs1e-8", "sum")))


if __name__ == "__main__":
    main()
