#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Phase 10 round 2 D0 validation: numeric reconciliation and interior-5 summaries.

Writes only below the given round-2 RUN directory. No model, data or old result is
modified.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "outline"))
from agl_eval_common import SHEAR_DZ, STRATA  # noqa: E402
from phase10_vector_shear import HOURS, TAGS  # noqa: E402

OLD = ROOT / "results/phase10/20261230T070756Z/B/main"
ROUND1_WEATHER = ROOT / "results/phase10/20261230T070756Z/weather_hourly.csv"
STAMPS = ["20200717T060000", "20200731T060000"]


def array_reconciliation(b0: Path):
    rows = []
    for km, tag in TAGS.items():
        old = np.load(OLD / f"{tag}_perhour.npz", allow_pickle=False)
        new = np.load(b0 / f"{tag}_perhour.npz", allow_pickle=False)
        np.testing.assert_array_equal(old["hours"], new["hours"])
        for key in ("acc_agl", "acc_y0", "acc_sh"):
            np.testing.assert_allclose(new[key], old[key], rtol=1e-5, atol=1e-10)
            diff = np.abs(new[key].astype(float) - old[key].astype(float))
            rows.append(dict(km=km, tag=tag, key=key, shape=str(new[key].shape),
                             n_cells=int(new[key].size),
                             max_abs_diff=float(diff.max()),
                             max_rel_diff=float((diff / np.maximum(np.abs(old[key]), 1e-300)).max()),
                             exact_equal=bool(np.array_equal(new[key], old[key])),
                             pass_tolerance=True))
        assert np.array_equal(new["acc_sh"][..., 0], new["acc_sh_y0"][..., 0])
        rows.append(dict(km=km, tag=tag, key="acc_sh_vs_acc_sh_y0_counts",
                         shape=str(new["acc_sh"].shape),
                         n_cells=int(new["acc_sh"][..., 0].size),
                         max_abs_diff=0.0, max_rel_diff=0.0, exact_equal=True,
                         pass_tolerance=True))
    return pd.DataFrame(rows)


def single_frame_check(validate_dir: Path, eval_dir: Path, b0: Path):
    """Independently construct dV/dz for two frames and compare with the accumulators."""
    rows = []
    for km, tag in TAGS.items():
        q = np.load(eval_dir / f"{tag}_perhour.npz", allow_pickle=False)
        full = np.load(b0 / f"{tag}_perhour.npz", allow_pickle=False)
        for stamp in STAMPS:
            f = np.load(validate_dir / f"{tag}_{stamp}.npz", allow_pickle=False)
            i_utc = pd.Timestamp(stamp).strftime("%Y-%m-%dT%H:%M:%S")
            ih = int(np.where(q["hours"] == i_utc)[0][0])
            ih_full = int(np.where(full["hours"] == i_utc)[0][0])
            for ref, ku, kv, acckey in (("model", "mean_u", "mean_v", "acc_sh"),
                                         ("B0", "y0_u", "y0_v", "acc_sh_y0")):
                u, v = f[ku], f[kv]
                # independent manual construction, all eight adjacent main-level pairs
                du = np.diff(u[:9], axis=0) / SHEAR_DZ[:, None, None]
                dv = np.diff(v[:9], axis=0) / SHEAR_DZ[:, None, None]
                su = np.diff(f["truth_u"][:9], axis=0) / SHEAR_DZ[:, None, None]
                sv = np.diff(f["truth_v"][:9], axis=0) / SHEAR_DZ[:, None, None]
                e2 = (du - su) ** 2 + (dv - sv) ** 2
                masks = f["masks"]
                for si in range(len(STRATA)):
                    m = masks[si][1:9]
                    nn = m.sum(axis=(1, 2))
                    ss = (e2 * m).sum(axis=(1, 2))
                    got = (q[acckey] if acckey == "acc_sh" else full[acckey])[
                        (ih if acckey == "acc_sh" else ih_full), :, si, :]
                    assert np.array_equal(got[:, 0].astype(np.int64), nn.astype(np.int64))
                    np.testing.assert_allclose(got[:, 1], ss, rtol=1e-12, atol=1e-14)
                    rows.append(dict(km=km, stamp=stamp, ref=ref, stratum=STRATA[si],
                                     n_pairs=8, max_abs_count_diff=0.0,
                                     max_abs_sse_diff=float(np.max(np.abs(got[:, 1] - ss))),
                                     max_rel_sse_diff=float(np.max(
                                         np.abs(got[:, 1] - ss) / np.maximum(got[:, 1], 1e-300))),
                                     pass_check=True))
    return pd.DataFrame(rows)


def shear_baselines(review: Path, out: Path):
    d = pd.read_csv(review / "diagnostics.csv")
    d["gain_vs_B0_pct"] = 100.0 * (1.0 - d["shear_model"] / d["shear_B0"])
    d["gain_vs_B2_pct_roundtrip"] = 100.0 * (1.0 - d["shear_model"] / d["shear_B2"])
    np.testing.assert_allclose(d["gain_vs_B2_pct_roundtrip"], d["shear_gain_vs_B2_pct"], atol=1e-10)
    cols = ["km", "seed", "window", "hours", "shear_model", "shear_B0", "shear_B2",
            "gain_vs_B0_pct", "gain_vs_B2_pct"]
    cols[8] = "shear_gain_vs_B2_pct"
    out_t = d[cols].copy()
    out_t.to_csv(out / "shear_baselines.csv", index=False)
    return out_t


def interior5(b0: Path, review: Path):
    w = pd.read_csv(ROUND1_WEATHER, parse_dates=["utc"])
    w = w[w.source == "d02_myj"][["utc", "group"]].copy()
    summ, lodo, comp = [], [], []
    full = pd.read_csv(review / "diagnostics.csv").query("seed == 78269")
    full_turn = pd.read_csv(review / "turn.csv").query("seed == 78269")
    for km, tag in TAGS.items():
        d = pd.read_csv(b0 / f"budget_interior5_{tag}.csv", parse_dates=["utc"])
        assert len(d) == 1152 and (d.n == 9790).all() and (d.km == km).all()
        assert d.agl_m.nunique() == 8 and d.utc.nunique() == 144
        d = d.merge(w, on="utc", how="left", validate="many_to_one")
        d["window"] = np.where(d.utc.dt.day < 20, "A", "B")
        for win in ("A", "B", "AB"):
            x = d if win == "AB" else d[d.window == win]
            # equal weight over levels by averaging each hour first (same as 130)
            h = x.groupby("utc", as_index=False).agg(
                saved_total=("saved_total", "mean"), saved_spatial=("saved_spatial", "mean"),
                saved_uniform=("saved_uniform", "mean"), model_total=("model_total", "mean"),
                base_total=("base_total", "mean"), group=("group", "first"))
            g = 100.0 * (1.0 - np.sqrt(h.model_total.mean() / h.base_total.mean()))
            v = h.dropna(subset=["group"])
            usual = v.loc[v.group == "usual", "saved_spatial"]
            high = v.loc[v.group == "high_turn", "saved_spatial"]
            row = dict(km=km, seed=78269, window=win, hours=len(h),
                       n_usual_hours=len(usual), n_high_hours=len(high),
                       D=h.saved_total.mean(), D_spatial=h.saved_spatial.mean(),
                       D_uniform=h.saved_uniform.mean(), G=g,
                       usual=usual.mean(), high=high.mean(),
                       delta=usual.mean() - high.mean())
            summ.append(row)
            f = full[(full.km == km) & (full.window == win)].iloc[0]
            ft = full_turn[(full_turn.km == km) & (full_turn.window == win)].iloc[0]
            for metric, fv, iv in (("D", f.D, row["D"]), ("D_spatial", f.D_spatial, row["D_spatial"]),
                                   ("D_uniform", f.D_uniform, row["D_uniform"]),
                                   ("G", f.gain_pct, row["G"]), ("delta", ft.delta, row["delta"])):
                comp.append(dict(km=km, window=win, metric=metric, full=float(fv),
                                 interior=float(iv), interior_minus_full=float(iv - fv),
                                 ratio=float(iv / fv) if fv != 0 else np.nan,
                                 same_sign=bool(np.sign(iv) == np.sign(fv))))
        # A-B difference of interior-5, and its full-domain comparator (both positive)
        ab = d[d.window == "A"].saved_spatial.mean() - d[d.window == "B"].saved_spatial.mean()
        fa = full[(full.km == km) & (full.window == "A")].D_spatial.iloc[0]
        fb = full[(full.km == km) & (full.window == "B")].D_spatial.iloc[0]
        comp.append(dict(km=km, window="A-B", metric="D_spatial_A_minus_B",
                         full=float(fa - fb), interior=float(ab),
                         interior_minus_full=float(ab - (fa - fb)),
                         ratio=float(ab / (fa - fb)), same_sign=bool(np.sign(ab) == np.sign(fa - fb))))
        for win in ("A", "B", "AB"):
            x = d if win == "AB" else d[d.window == win]
            for day in sorted(x.utc.dt.day.unique()):
                y = x[x.utc.dt.day != day]
                h = y.groupby("utc", as_index=False).agg(
                    saved_total=("saved_total", "mean"), saved_spatial=("saved_spatial", "mean"),
                    group=("group", "first"))
                v = h.dropna(subset=["group"])
                lodo.append(dict(km=km, window=win, dropped_day=int(day),
                                 D=float(h.saved_total.mean()),
                                 D_spatial=float(h.saved_spatial.mean()),
                                 G=float(100 * (1 - np.sqrt(
                                     y.model_total.mean() / y.base_total.mean()))),
                                 delta=float(v.loc[v.group == "usual", "saved_spatial"].mean()
                                             - v.loc[v.group == "high_turn", "saved_spatial"].mean())))
    return pd.DataFrame(summ), pd.DataFrame(lodo), pd.DataFrame(comp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, type=Path)
    args = ap.parse_args()
    run = args.run.resolve()
    out = run / "validation"
    out.mkdir(exist_ok=True)
    b0 = run / "b0"
    review = run / "review"
    a = array_reconciliation(b0)
    a.to_csv(out / "array_reconciliation.csv", index=False)
    s = single_frame_check(run / "validate_fields", run / "validate_eval", b0)
    s.to_csv(out / "single_frame_shear_check.csv", index=False)
    sb = shear_baselines(review, out)
    si, sl, sc = interior5(b0, review)
    si.to_csv(out / "interior5_summary.csv", index=False)
    sl.to_csv(out / "interior5_lodo_by_day.csv", index=False)
    sc.to_csv(out / "interior5_vs_full.csv", index=False)
    assert sc["same_sign"].all(), sc[~sc["same_sign"]].to_string()
    lo = sl.groupby(["km", "window"]).agg(
        D_min=("D", "min"), D_max=("D", "max"),
        D_spatial_min=("D_spatial", "min"), D_spatial_max=("D_spatial", "max"),
        delta_min=("delta", "min"), delta_max=("delta", "max")).reset_index()
    lo.to_csv(out / "interior5_lodo_range.csv", index=False)
    summary = dict(
        array_reconciliation=dict(rows=len(a), all_pass=bool(a.pass_tolerance.all()),
                                  max_abs_diff=float(a.max_abs_diff.max()),
                                  exact_equal=bool(a.exact_equal.all())),
        single_frame=dict(rows=len(s), all_pass=bool(s.pass_check.all()),
                          max_abs_sse_diff=float(s.max_abs_sse_diff.max()),
                          max_rel_sse_diff=float(s.max_rel_sse_diff.max())),
        interior5=dict(rows=int(len(si)),
                       all_sign_matched=bool(sc.same_sign.all()),
                       delta_signs={f"{r.km}/{r.window}": float(r.delta) for r in si.itertuples()}),
        shear=dict(rows=len(sb)),
    )
    (out / "d0_validation_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(si.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
