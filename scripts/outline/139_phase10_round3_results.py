#!/usr/bin/env python3
"""Phase 10 round 3: four-fold result tables from CPU-archived accumulators.

Reads only the output of the four-fold evaluator plus the frozen D1 labels. No
raw WRF fields are used. The optional first-hour field check is written by
140_phase10_round3_direct_shear.py and merged into shear_checks.json here if
present.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
D1 = ROOT / "results/phase10/round2_20261230T095638Z/d1"
OLD = ROOT / "results/phase10/20261230T070756Z"
HEIGHTS = np.array([30, 50, 70, 100, 150, 200, 300, 500], dtype=float)
PAIRS = np.array([f"{int(a)}-{int(b)}" for a, b in zip(HEIGHTS[:-1], HEIGHTS[1:])])
SIX_DAYS = {16, 17, 18, 19, 30, 31}
FOLDS = (1, 2, 3, 4)
TAG = "p4_27to1_reg_p10r2_fold{}"
ZERO = 1e-12


def tag(f: int) -> str:
    return TAG.format(f)


def read_eval(run: Path, f: int):
    """Return one fold's per-hour budget and full-domain accumulators."""
    d = run / f"fold{f}" / "test"
    b = pd.read_csv(d / f"budget_hourly_{tag(f)}.csv", parse_dates=["utc"])
    with np.load(d / f"{tag(f)}_perhour.npz", allow_pickle=False) as z:
        z = {k: z[k] for k in z.files}
    assert len(b) == 168 * 8
    assert (b["km"] == 27).all() and (b["seed"] == 78269).all()
    assert (b["n"] == 11880).all() and (b["region"] == "all").all()
    assert len(z["hours"]) == 168
    hours = pd.to_datetime(z["hours"])
    assert hours.equals(pd.DatetimeIndex(b["utc"].drop_duplicates()))
    for k in ("acc_agl", "acc_y0"):
        assert (z[k][:, :, 0, 0] == 11880).all()
        assert np.isfinite(z[k]).all()
    return b, z, hours


def wmean(x, w):
    return float(np.sum(np.asarray(x) * np.asarray(w)) / np.sum(w))


def fold_metrics(run: Path):
    """Per-fold and per-UTC-day skill, decomposition and B1 recalculation."""
    bias = pd.read_csv(D1 / "fold_b1_bias.csv")
    bias = bias[bias["km"] == 27]
    rows = []
    for f in FOLDS:
        b, z, _ = read_eval(run, f)
        parts = [("fold", "ALL", b)]
        for date, g in b.groupby(b["utc"].dt.strftime("%Y-%m-%d"), sort=True):
            parts.append(("day", date, g))
        for scope, date, g in parts:
            w = g["n"].to_numpy()
            b0 = float(np.sqrt(wmean(g["base_total"], w)))
            mod = float(np.sqrt(wmean(g["model_total"], w)))
            # accumulator cross-check on fold rows
            if scope == "fold":
                # Compare with the eight MAIN_LEVELS (30-500 m, indices 1:9),
                # all-domain stratum 0 only; the full array also holds the
                # 10 m level, 1000 m level and the ten availability strata.
                n = z["acc_y0"][:, 1:9, 0, 0].sum()
                b0z = float(np.sqrt(z["acc_y0"][:, 1:9, 0, 1].sum() / n))
                mz = float(np.sqrt(z["acc_agl"][:, 1:9, 0, 1].sum() / n))
                np.testing.assert_allclose([b0, mod], [b0z, mz], atol=1e-12)
            vals = {}
            for name, col in {
                "D": "saved_total", "D_uniform": "saved_uniform",
                "D_spatial": "saved_spatial", "D_speed": "saved_magnitude",
                "D_turning": "saved_turning",
            }.items():
                vals[name] = wmean(g[col], w)
            np.testing.assert_allclose(vals["D"], vals["D_uniform"] + vals["D_spatial"], atol=2e-9)
            np.testing.assert_allclose(vals["D"], vals["D_speed"] + vals["D_turning"], atol=2e-9)

            mu = bias[bias["fold"] == f][["agl_m", "mu_u", "mu_v"]]
            h = g.merge(mu, on="agl_m", how="left", validate="many_to_one")
            assert h[["mu_u", "mu_v"]].notna().all().all()
            b1 = (h["base_total"]
                  - 2 * (h["mu_u"] * h["base_mean_err_u"] + h["mu_v"] * h["base_mean_err_v"])
                  + h["mu_u"] ** 2 + h["mu_v"] ** 2)
            b1_rmse = float(np.sqrt(wmean(b1, w)))
            # a negative B1 MSE is an error in the bias table / alignment
            assert np.isfinite(b1).all() and (b1 >= 0).all()
            rows.append({
                "scope": scope, "fold": f,
                "utc_date": date if scope == "day" else "ALL",
                "n_hours": int(g["utc"].nunique()), "n_obs": int(g["n"].sum()),
                "rmse_b0": b0, "rmse_model": mod,
                "G_pct": 100.0 * (1 - mod / b0),
                "D": vals["D"], "D_uniform": vals["D_uniform"],
                "D_spatial": vals["D_spatial"], "D_speed": vals["D_speed"],
                "D_turning": vals["D_turning"],
                "D_magnitude": vals["D_speed"], "D_direction": vals["D_turning"],
                "rmse_b1": b1_rmse,
                "G_b1_pct": 100.0 * (1 - b1_rmse / b0),
                # b1 carries the merge's RangeIndex while g keeps the original
                # index labels after groupby; align by position, not by label.
                "D_b1": wmean(b1.to_numpy() - g["model_total"].to_numpy(), w),
                "B1_minus_B0_rmse": b1_rmse - b0,
            })
    return pd.DataFrame(rows)


def hourly_table(run: Path):
    """Four folds' 8-level mean D_spatial by UTC hour (all test hours)."""
    parts = []
    for f in FOLDS:
        b, _, _ = read_eval(run, f)
        g = b.groupby("utc", sort=True)
        n = g["n"].sum()
        h = pd.DataFrame(index=g.size().index)
        for c in ("saved_spatial", "saved_total", "base_total", "model_total",
                  "base_spatial", "model_spatial", "saved_uniform", "saved_magnitude",
                  "saved_turning", "alignment", "cost", "base_mean_err_u",
                  "base_mean_err_v", "model_mean_err_u", "model_mean_err_v"):
            h[c] = (b[c] * b["n"]).groupby(b["utc"]).sum() / n
        h["n"] = n
        h["fold"] = f
        h = h.reset_index()
        parts.append(h)
    out = pd.concat(parts, ignore_index=True)
    assert len(out) == 672 and out["utc"].nunique() == 672
    return out


def interior_metrics(run: Path):
    """Required sensitivity: same eight-level skill on the interior5 mask."""
    rows = []
    for f in FOLDS:
        p = pd.read_csv(
            run / f"fold{f}" / "test" / f"budget_interior5_{tag(f)}.csv",
            parse_dates=["utc"],
        )
        assert len(p) == 168 * 8
        assert (p["km"] == 27).all() and (p["seed"] == 78269).all()
        assert (p["n"] == 9790).all() and (p["region"] == "interior5").all()
        parts = [("fold", "ALL", p)]
        for date, g in p.groupby(p["utc"].dt.strftime("%Y-%m-%d"), sort=True):
            parts.append(("day", date, g))
        for scope, date, g in parts:
            w = g["n"].to_numpy()
            b0 = float(np.sqrt(wmean(g["base_total"], w)))
            mod = float(np.sqrt(wmean(g["model_total"], w)))
            rows.append({
                "scope": scope, "fold": f,
                "utc_date": date if scope == "day" else "ALL",
                "n_hours": int(g["utc"].nunique()), "n_obs": int(g["n"].sum()),
                "rmse_b0": b0, "rmse_model": mod,
                "G_pct": 100.0 * (1 - mod / b0),
                "D": wmean(g["saved_total"], w),
                "D_uniform": wmean(g["saved_uniform"], w),
                "D_spatial": wmean(g["saved_spatial"], w),
                "D_speed": wmean(g["saved_magnitude"], w),
                "D_turning": wmean(g["saved_turning"], w),
            })
    return pd.DataFrame(rows)


def ten_m_metrics(run: Path):
    """Required single-column 10 m result, excluded from the eight-level main metric."""
    rows = []
    for f in FOLDS:
        _, z, _ = read_eval(run, f)
        n = z["acc_y0"][:, 0, 0, 0].sum()
        assert n == z["acc_agl"][:, 0, 0, 0].sum()
        b0 = float(np.sqrt(z["acc_y0"][:, 0, 0, 1].sum() / n))
        mod = float(np.sqrt(z["acc_agl"][:, 0, 0, 1].sum() / n))
        rows.append({"fold": f, "n_hours": int(len(z["hours"])), "n_obs": int(n),
                     "rmse_b0": b0, "rmse_model": mod,
                     "G_pct": 100.0 * (1 - mod / b0)})
    return pd.DataFrame(rows)


def profile_shear_check(run: Path, shear: pd.DataFrame):
    """Recover the 136 profile identity (e, s -> error cosine) from accumulators.

    The legacy profiles_*.csv ``shear`` rows are magnitude errors of the shear
    vector (see 84_ensemble_eval.py), not the vector shear SSE, so they cannot
    be used for this check.  The vector accumulators acc_sh/acc_sh_y0 and the
    level-vector accumulators acc_agl/acc_y0 share the exact same masks.
    """
    rows = []
    for f in FOLDS:
        _, z, _ = read_eval(run, f)
        e0 = np.sqrt(z["acc_y0"][:, 1:9, 0, 1].sum(0) / z["acc_y0"][:, 1:9, 0, 0].sum(0))
        e = np.sqrt(z["acc_agl"][:, 1:9, 0, 1].sum(0) / z["acc_agl"][:, 1:9, 0, 0].sum(0))
        s0 = np.sqrt(z["acc_sh_y0"][:, 1:8, 0, 1].sum(0) / z["acc_sh_y0"][:, 1:8, 0, 0].sum(0))
        s = np.sqrt(z["acc_sh"][:, 1:8, 0, 1].sum(0) / z["acc_sh"][:, 1:8, 0, 0].sum(0))
        table = shear[(shear["scope"] == "fold") & (shear["fold"] == f)]
        for ref, ev, sv, acc_name in (("y0", e0, s0, "B0_shear"), ("model", e, s, "model_shear")):
            for j, pair in enumerate(PAIRS):
                t = table[table["pair"] == pair].iloc[0]
                rho = (ev[j] ** 2 + ev[j + 1] ** 2 - (sv[j] * np.diff(HEIGHTS)[j]) ** 2) \
                    / (2 * ev[j] * ev[j + 1])
                rows.append({
                    "fold": f, "pair": pair, "reference": ref,
                    "formula_shear": float(sv[j]), "table_shear": float(t[acc_name]),
                    "rel_diff": float(abs(sv[j] - t[acc_name]) / t[acc_name]),
                    "rho_formula": float(rho),
                    "rho_table": float(t["error_cosine"]) if ref == "model" else np.nan,
                    "rho_abs_diff": (float(abs(rho - t["error_cosine"]))
                                     if ref == "model" else np.nan),
                })
    assert np.isfinite(np.asarray(rows[0]["rho_formula"], dtype=float))
    return pd.DataFrame(rows)


def _lodo(dates, values, groups):
    """Leave-one-date-out range of mean(usual) - mean(high_turn)."""
    q = pd.DataFrame({"date": dates, "value": values, "group": groups})
    out = []
    for d in sorted(q["date"].unique()):
        z = q[q["date"] != d]
        a = z.loc[z["group"] == "usual", "value"]
        b = z.loc[z["group"] == "high_turn", "value"]
        if len(a) and len(b):
            out.append(float(a.mean() - b.mean()))
    return (min(out), max(out), len(out)) if out else (np.nan, np.nan, 0)


def turn_analysis(run: Path, hourly: pd.DataFrame):
    """Pre-registered usual-vs-high-turn contrast with fold leave-one-out."""
    full = []
    cells_out = []
    summary = []
    # day/night and auxiliary variables come from the first-round all-July table
    w_old = pd.read_csv(OLD / "weather_hourly.csv", parse_dates=["utc"])
    w_old = w_old[w_old["source"] == "d02_myj"].set_index("utc")
    for f in FOLDS:
        w = pd.read_csv(D1 / f"fold{f}_d02_myj_weather_R.csv", parse_dates=["utc"])
        w = w[w["role"] == "test"].set_index("utc")
        h = hourly[hourly["fold"] == f].set_index("utc")
        assert h.index.equals(w.index)
        h = h.join(w[["group_fold", "R_fold", "V100"]])
        h["date"] = h.index.strftime("%Y-%m-%d")
        h["daynight"] = w_old["daynight"].reindex(h.index).to_numpy()
        assert h["daynight"].notna().all()
        valid = h[h["group_fold"].isin(["usual", "high_turn"])].copy()
        a = valid[valid["group_fold"] == "usual"]["saved_spatial"]
        q = valid[valid["group_fold"] == "high_turn"]["saved_spatial"]
        delta = float(a.mean() - q.mean())
        lmin, lmax, nld = _lodo(valid["date"], valid["saved_spatial"], valid["group_fold"])
        # training V100 median: use all rows, not only this test frame
        wt = pd.read_csv(D1 / f"fold{f}_d02_myj_weather_R.csv", parse_dates=["utc"])
        med = float(wt.loc[wt["role"] == "train", "V100"].median())
        h["windbin"] = np.where(h["V100"] >= med, "high_wind", "low_wind")
        # Confound 2x2 cells, retained if both groups occur.
        vv = h[h["group_fold"].isin(["usual", "high_turn"])].copy()
        for wb in ("low_wind", "high_wind"):
            for dn in ("day", "night"):
                z = vv[(vv["windbin"] == wb) & (vv["daynight"] == dn)]
                nu = int((z["group_fold"] == "usual").sum())
                nh = int((z["group_fold"] == "high_turn").sum())
                retained = (nu > 0 and nh > 0)
                dd = (float(z.loc[z["group_fold"] == "usual", "saved_spatial"].mean()
                            - z.loc[z["group_fold"] == "high_turn", "saved_spatial"].mean())
                      if retained else np.nan)
                cells_out.append(dict(
                    fold=f, windbin=wb, daynight=dn, n=len(z), n_usual=nu,
                    n_high_turn=nh, n_days=z["date"].nunique(),
                    share_of_valid=len(z) / len(vv), retained=bool(retained),
                    delta_cell=dd))
        cells = pd.DataFrame([c for c in cells_out if c["fold"] == f])
        r = cells[cells["retained"]]
        support = float(r["share_of_valid"].sum())
        adj = (float((r["delta_cell"] * r["share_of_valid"]).sum() / support)
               if support > 0 else np.nan)
        missing = "|".join((cells.loc[~cells["retained"], "windbin"] + "_"
                             + cells.loc[~cells["retained"], "daynight"]).tolist())
        full.append(dict(
            label_source="d02_myj", fold=f, n_valid=len(valid),
            n_usual=len(a), n_high_turn=len(q),
            mean_Dspatial_usual=float(a.mean()),
            mean_Dspatial_high_turn=float(q.mean()),
            delta=delta, lodo_min=lmin, lodo_max=lmax, n_lodo_estimable=nld,
            n_days=valid["date"].nunique(),
            n_high_turn_days=valid.loc[valid["group_fold"] == "high_turn", "date"].nunique(),
            threshold_fold=float(w.loc[w.index.isin(valid.index), "threshold_fold"].iloc[0]),
            median_train_V100=med, adjusted_delta=adj, support_share=support,
            missing_cells=missing,
            base_rmse_usual=float(np.sqrt(valid.loc[valid["group_fold"] == "usual", "base_total"].mean())),
            base_rmse_high_turn=float(np.sqrt(valid.loc[valid["group_fold"] == "high_turn", "base_total"].mean())),
            model_rmse_usual=float(np.sqrt(valid.loc[valid["group_fold"] == "usual", "model_total"].mean())),
            model_rmse_high_turn=float(np.sqrt(valid.loc[valid["group_fold"] == "high_turn", "model_total"].mean())),
            R_median_usual=float(valid.loc[valid["group_fold"] == "usual", "R_fold"].median()),
            R_median_high_turn=float(valid.loc[valid["group_fold"] == "high_turn", "R_fold"].median()),
        ))
    out = pd.DataFrame(full)
    # d01 sensitivity, same definitions, no adjustment
    d01 = []
    for f in FOLDS:
        w = pd.read_csv(D1 / f"fold{f}_d01_myj_weather_R.csv", parse_dates=["utc"])
        w = w[w["role"] == "test"].set_index("utc")
        h = hourly[hourly["fold"] == f].set_index("utc").join(w[["group_fold", "R_fold", "V100"]])
        valid = h[h["group_fold"].isin(["usual", "high_turn"])].copy()
        a = valid[valid["group_fold"] == "usual"]["saved_spatial"]
        q = valid[valid["group_fold"] == "high_turn"]["saved_spatial"]
        d01.append(dict(label_source="d01_myj", fold=f, n_valid=len(valid),
                        n_usual=len(a), n_high_turn=len(q),
                        mean_Dspatial_usual=float(a.mean()),
                        mean_Dspatial_high_turn=float(q.mean()),
                        delta=float(a.mean() - q.mean()),
                        lodo_min=np.nan, lodo_max=np.nan, n_lodo_estimable=0,
                        n_days=valid.index.strftime("%Y-%m-%d").nunique(),
                        n_high_turn_days=valid.loc[valid["group_fold"] == "high_turn"].index.strftime("%Y-%m-%d").nunique(),
                        threshold_fold=np.nan, median_train_V100=np.nan,
                        adjusted_delta=np.nan, support_share=np.nan, missing_cells="",
                        base_rmse_usual=np.nan, base_rmse_high_turn=np.nan,
                        model_rmse_usual=np.nan, model_rmse_high_turn=np.nan,
                        R_median_usual=np.nan, R_median_high_turn=np.nan,
                        ))
    d01 = pd.DataFrame(d01)
    out = pd.concat([out, d01], ignore_index=True, sort=False)
    # four-fold summaries, equal fold weight
    for src in ("d02_myj", "d01_myj"):
        sub = out[out["label_source"] == src]
        values = sub["delta"].to_numpy()
        loo = []
        for k in range(len(values)):
            loo.append(float(np.delete(values, k).mean()))
        summary.append(dict(
            label_source=src, summary="fold_equal_weight",
            n_folds=len(values), mean_delta=float(np.mean(values)),
            loo_fold_min=float(np.min(loo)), loo_fold_max=float(np.max(loo)),
            n_negative=int((values < 0).sum()),
            adjusted_delta=float(sub["adjusted_delta"].mean()),
        ))
    # diagnostic only: pool all valid hours from all folds
    pooled = []
    for f in FOLDS:
        w = pd.read_csv(D1 / f"fold{f}_d02_myj_weather_R.csv", parse_dates=["utc"])
        w = w[w["role"] == "test"].set_index("utc")
        h = hourly[hourly["fold"] == f].set_index("utc").join(w[["group_fold"]])
        q = h[h["group_fold"].isin(["usual", "high_turn"])]
        q["fold"] = f
        pooled.append(q)
    p = pd.concat(pooled)
    a = p[p["group_fold"] == "usual"]["saved_spatial"]
    b = p[p["group_fold"] == "high_turn"]["saved_spatial"]
    summary.append(dict(label_source="d02_myj", summary="pooled_hours_diagnostic_only",
                        n_folds=4, mean_delta=float(a.mean() - b.mean()),
                        loo_fold_min=np.nan, loo_fold_max=np.nan,
                        n_negative=np.nan, adjusted_delta=np.nan))
    return out, pd.DataFrame(cells_out), pd.DataFrame(summary)


def _pair_covariates(p, w_all, w_fold):
    """Attach far/near weather values from the corrected all-July table."""
    w = w_all[["V100", "R", "daynight", "PBLH", "HFX", "coszen_mean"]].copy()
    wf = w_fold.set_index("utc")
    p["far_group_fold"] = p.utc.map(wf["group_fold"]).to_numpy()
    p["control_group_fold"] = p.control.map(wf["group_fold"]).to_numpy()
    p["R_fold_far"] = p.utc.map(wf["R_fold"]).to_numpy()
    f = p.utc.map(w["V100"]).to_numpy()
    c = p.control.map(w["V100"]).to_numpy()
    p["V100_far"] = f
    p["V100_control"] = c
    p["speed_abs_diff"] = np.abs(f - c)
    p["speed_diff"] = f - c
    p["daynight_far"] = p.utc.map(w["daynight"]).to_numpy()
    p["daynight_control"] = p.control.map(w["daynight"]).to_numpy()
    p["HFX_far"] = p.utc.map(w["HFX"]).to_numpy()
    p["HFX_control"] = p.control.map(w["HFX"]).to_numpy()
    p["PBLH_far"] = p.utc.map(w["PBLH"]).to_numpy()
    p["PBLH_control"] = p.control.map(w["PBLH"]).to_numpy()
    p["R_far"] = p.utc.map(w["R"]).to_numpy()
    p["R_control"] = p.control.map(w["R"]).to_numpy()
    return p


def _pair_summary(p, name):
    """Day-equal pair contrast and diagnostic summaries for one subset."""
    d = p.groupby(p["utc"].dt.strftime("%Y-%m-%d"))["delta"].mean()
    loo = []
    for k in d.index:
        loo.append(float(d.drop(k).mean()))
    return dict(
        subset=name, n_pairs=len(p), n_days=len(d), n_controls=p["control"].nunique(),
        n_far_hours=p["utc"].nunique(),
        mean_delta_day_equal=float(d.mean()),
        lodo_min=float(min(loo)) if loo else np.nan,
        lodo_max=float(max(loo)) if loo else np.nan,
        n_negative_days=int((d < 0).sum()),
        mean_gap=float(p["gap"].mean()),
        mean_speed_abs_diff=float(p["speed_abs_diff"].mean()),
        median_speed_abs_diff=float(p["speed_abs_diff"].median()),
        frac_far_day=float((p["daynight_far"] == "day").mean()),
        far_high_turn_frac=float((p["far_group_fold"] == "high_turn").mean()),
        control_high_turn_frac=float((p["control_group_fold"] == "high_turn").mean()),
        HFX_far_mean=float(p["HFX_far"].mean()),
        PBLH_far_mean=float(p["PBLH_far"].mean()),
        R_far_median=float(p["R_far"].median()),
        base_mse_far=float(p["base_total_far"].mean()),
        base_mse_control=float(p["base_total_control"].mean()),
        base_mse_delta=float(p["base_total_control"].mean() - p["base_total_far"].mean()),
        model_mse_far=float(p["model_total_far"].mean()),
        model_mse_control=float(p["model_total_control"].mean()),
    )


def _field_projection(p, hourly_budget):
    """De-meaned correction-field cosine and amplitude with day-equal weighting.

    Follows the round-1 projection identity: dot = alignment/2 - dc*db,
    r = base_spatial, c = cost - |dc|^2.  Inner products are aggregated across
    the selected UTC hours before taking ratios (never averaged cosines).
    """
    q = hourly_budget.copy()
    q["dc_u"] = q["model_mean_err_u"] - q["base_mean_err_u"]
    q["dc_v"] = q["model_mean_err_v"] - q["base_mean_err_v"]
    q["c"] = q["cost"] - q["dc_u"] ** 2 - q["dc_v"] ** 2
    q["r"] = q["base_spatial"]
    q["dot"] = (q["alignment"] / 2
                - q["dc_u"] * (-q["base_mean_err_u"])
                - q["dc_v"] * (-q["base_mean_err_v"]))
    rows = []
    for label, col in (("near", "control"), ("far", "utc")):
        # q comes from hourly budget, keyed only by utc (and fold is inside)
        for date, g in p.groupby(p["utc"].dt.strftime("%Y-%m-%d")):
            sel = q.copy()
            ss = sel.merge(g[["fold", col]].drop_duplicates().rename(columns={col: "utc"}),
                           on=["fold", "utc"], how="inner")
            dot = ss["dot"].mean(); r = ss["r"].mean(); c = ss["c"].mean()
            rows.append(dict(date=date, side=label, dot=dot, r=r, c=c))
    t = pd.DataFrame(rows)
    out = {}
    for side in ("near", "far"):
        s = t[t["side"] == side].mean(numeric_only=True)
        out[f"cosine_{side}"] = float(s["dot"] / np.sqrt(s["r"] * s["c"]))
        out[f"amplitude_{side}"] = float(np.sqrt(s["c"] / s["r"]))
    return out


def pairs_analysis(run: Path, hourly: pd.DataFrame):
    """Matched near/far pair contrasts, with the pre-registered day weights."""
    m = pd.read_csv(D1 / "matches_with_ids.csv", parse_dates=["utc", "control"])
    assert m["match_id"].is_unique
    w_all = pd.read_csv(OLD / "weather_hourly.csv", parse_dates=["utc"])
    w_by_source = {k: g.set_index("utc") for k, g in w_all.groupby("source")}
    wf = pd.concat([pd.read_csv(D1 / f"fold{f}_d02_myj_weather_R.csv", parse_dates=["utc"]).assign(fold=f)
                    for f in FOLDS] +
                   [pd.read_csv(D1 / f"fold{f}_d01_myj_weather_R.csv", parse_dates=["utc"]).assign(fold=f)
                    for f in FOLDS], ignore_index=True)
    wf = wf[wf["role"] == "test"]
    # hourly budget with the per-hour error-budget fields required by project()
    hp = []
    for f in FOLDS:
        b, _, _ = read_eval(run, f)
        g = b.groupby("utc", sort=True)
        n = g["n"].sum()
        h = pd.DataFrame(index=g.size().index)
        for c in ("saved_spatial", "saved_total", "base_total", "model_total",
                  "base_spatial", "model_spatial", "cost", "alignment",
                  "base_mean_err_u", "base_mean_err_v",
                  "model_mean_err_u", "model_mean_err_v"):
            h[c] = (b[c] * b["n"]).groupby(b["utc"]).sum() / n
        h["fold"] = f
        hp.append(h.reset_index())
    hb = pd.concat(hp, ignore_index=True)

    def run_group(sel, name, source_name):
        p = m[sel].copy()
        p = p.merge(hb[["fold", "utc", "saved_spatial", "base_total", "model_total"]]
                    .rename(columns={"saved_spatial": "D_far", "base_total": "base_total_far",
                                     "model_total": "model_total_far"}),
                    on=["fold", "utc"], how="left")
        p = p.merge(hb[["fold", "utc", "saved_spatial", "base_total", "model_total"]]
                    .rename(columns={"saved_spatial": "D_control", "base_total": "base_total_control",
                                     "model_total": "model_total_control"}),
                    left_on=["fold", "control"], right_on=["fold", "utc"], how="left",
                    suffixes=("", "_drop"))
        p = p.drop(columns=[c for c in ("utc_drop",) if c in p.columns])
        assert p[["D_far", "D_control"]].notna().all().all()
        p["delta"] = p["D_control"] - p["D_far"]
        p = _pair_covariates(p, w_by_source[source_name], wf[wf["source"] == source_name])
        p["date"] = p["utc"].dt.strftime("%Y-%m-%d")
        # project the selected hours for field cosine.
        fc = _field_projection(p, hb)
        ps = _pair_summary(p, name)
        ps.update(fc)
        return p, ps

    # only d02 is the primary; d01 is sensitivity
    p0, s0 = run_group((m["source"] == "d02_myj") & (m["scope"] == "fold") & (m["matched"]), "d02_fold", "d02_myj")
    p1, s1 = run_group((m["source"] == "d02_myj") & (m["scope"] == "day") & (m["matched"]), "d02_day", "d02_myj")
    p2, s2 = run_group((m["source"] == "d01_myj") & (m["scope"] == "fold") & (m["matched"]), "d01_fold", "d01_myj")
    p3, s3 = run_group((m["source"] == "d01_myj") & (m["scope"] == "day") & (m["matched"]), "d01_day", "d01_myj")
    assert len(p0) == 83 and p0["date"].nunique() == 14 and p0["control"].nunique() == 53
    p0_keep = p0[(~p0["utc"].dt.day.isin([30, 31])) & (~p0["control"].dt.day.isin([30, 31]))].copy()
    assert len(p0_keep) == 51
    # field projection for keep subset uses its own day weights; recompute.
    s4 = _pair_summary(p0_keep, "d02_fold_excluding_30_31")
    s4.update(_field_projection(p0_keep, hb))
    p0_keep["subset"] = "d02_fold_excluding_30_31"
    summ = pd.DataFrame([s0, s4, s1, s2, s3])
    out = pd.concat([p0.assign(subset="d02_fold"), p0_keep, p1.assign(subset="d02_day"),
                     p2.assign(subset="d01_fold"), p3.assign(subset="d01_day")], ignore_index=True)
    # covariates table (all subset-specific is too much; this is the primary 83)
    cov = p0[["match_id", "fold", "date", "utc", "control", "gap", "delta",
              "control_weight", "V100_far", "V100_control", "speed_abs_diff",
              "daynight_far", "HFX_far", "PBLH_far", "R_far"]].copy()
    return out, summ, cov


def _shear_table(e, e0, s, s0, scope, fold, date):
    """Build 7 pair rows plus three band rows from hourly RMSE vectors."""
    e = np.sqrt(np.mean(e ** 2, axis=0))
    e0 = np.sqrt(np.mean(e0 ** 2, axis=0))
    s = np.sqrt(np.mean(s ** 2, axis=0))
    s0 = np.sqrt(np.mean(s0 ** 2, axis=0))
    dz = np.diff(HEIGHTS)
    rho = (e[:-1] ** 2 + e[1:] ** 2 - (s * dz) ** 2) / (2 * e[:-1] * e[1:])
    assert np.all(np.isfinite(rho)) and np.all(np.abs(rho) <= 1 + 1e-6)
    gain = 100 * (1 - e / e0)
    out = []
    for j, pair in enumerate(PAIRS):
        out.append(dict(scope=scope, fold=fold, date=date, pair=pair, band="",
                        lower_uv_gain=float(gain[j]),
                        upper_uv_gain=float(gain[j + 1]),
                        shear_gain_pct=float(100 * (1 - s[j] / s0[j])),
                        error_cosine=float(rho[j]), B0_shear=float(s0[j]),
                        model_shear=float(s[j])))
    for name, lo, hi, sl in (("30-100", 0, 3, slice(0, 3)),
                              ("100-500", 3, 7, slice(3, 7)),
                              ("30-500", 0, 7, slice(0, 7))):
        b0 = float(np.sqrt(np.mean(s0[sl] ** 2)))
        mm = float(np.sqrt(np.mean(s[sl] ** 2)))
        ww = e[:-1][sl] * e[1:][sl]
        cosin = float(np.sum(rho[sl] * ww) / np.sum(ww))
        out.append(dict(scope=scope, fold=fold, date=date, pair=name, band=name,
                        lower_uv_gain=float(gain[lo]),
                        upper_uv_gain=float(gain[hi]),
                        shear_gain_pct=float(100 * (1 - mm / b0)),
                        error_cosine=cosin, B0_shear=b0, model_shear=mm))
    return out


def shear_analysis(run: Path):
    """Four-fold adjacent-layer vector-shear accounting (full domain).

    Pooling uses the same per-gridpoint count everywhere (11880 per hour and
    layer). All 28 days are four separate weekly test folds; no fold's model
    sees the test hours of another fold.
    """
    frames = []
    for f in FOLDS:
        b, z, hours = read_eval(run, f)
        for key in ("acc_agl", "acc_y0", "acc_sh", "acc_sh_y0"):
            assert np.isfinite(z[key]).all()
        e = np.sqrt(z["acc_agl"][:, 1:9, 0, 1] / z["acc_agl"][:, 1:9, 0, 0])
        e0 = np.sqrt(z["acc_y0"][:, 1:9, 0, 1] / z["acc_y0"][:, 1:9, 0, 0])
        s = np.sqrt(z["acc_sh"][:, 1:8, 0, 1] / z["acc_sh"][:, 1:8, 0, 0])
        s0 = np.sqrt(z["acc_sh_y0"][:, 1:8, 0, 1] / z["acc_sh_y0"][:, 1:8, 0, 0])
        assert np.isfinite(e).all() and np.isfinite(s).all()
        frames.append(dict(fold=f, hours=hours, e=e, e0=e0, s=s, s0=s0))

    allrows = []
    counts = []
    for x in frames:
        allrows += _shear_table(x["e"], x["e0"], x["s"], x["s0"], "fold", x["fold"], "ALL")
        daystr = x["hours"].strftime("%Y-%m-%d").to_numpy()
        for date in sorted(set(daystr)):
            sel = daystr == date
            allrows += _shear_table(x["e"][sel], x["e0"][sel], x["s"][sel], x["s0"][sel],
                                    "day", x["fold"], date)
        both = (x["e"] < x["e0"])[:, :-1] & (x["e"] < x["e0"])[:, 1:]
        worse = x["s"] > x["s0"]
        for j, pair in enumerate(PAIRS):
            counts.append(dict(scope="fold", fold=x["fold"], pair=pair,
                               n_both_improve=int(both[:, j].sum()),
                               n_shear_worsens=int((both[:, j] & worse[:, j]).sum())))

    EC = np.concatenate([x["e"] for x in frames])
    E0C = np.concatenate([x["e0"] for x in frames])
    SC = np.concatenate([x["s"] for x in frames])
    S0C = np.concatenate([x["s0"] for x in frames])
    DC = pd.to_datetime(np.concatenate([np.asarray(x["hours"]) for x in frames])).strftime("%Y-%m-%d")
    dates = pd.DatetimeIndex(pd.to_datetime(DC))
    allrows += _shear_table(EC, E0C, SC, S0C, "all28", 0, "ALL")
    keep22 = ~np.isin(np.asarray(dates.day), list(SIX_DAYS))
    allrows += _shear_table(EC[keep22], E0C[keep22], SC[keep22], S0C[keep22],
                            "day22", 0, "ALL")
    for scope, sel in (("all28", np.ones(len(EC), dtype=bool)), ("day22", keep22)):
        both = (EC[sel] < E0C[sel])[:, :-1] & (EC[sel] < E0C[sel])[:, 1:]
        worse = SC[sel] > S0C[sel]
        for j, pair in enumerate(PAIRS):
            counts.append(dict(scope=scope, fold=0, pair=pair,
                               n_both_improve=int(both[:, j].sum()),
                               n_shear_worsens=int((both[:, j] & worse[:, j]).sum())))
    return pd.DataFrame(allrows), pd.DataFrame(counts)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True)
    args = ap.parse_args()
    run = args.run.resolve()
    out = run / "results"
    out.mkdir(parents=True, exist_ok=True)
    fm = fold_metrics(run)
    fm.to_csv(out / "fold_metrics.csv", index=False)
    hourly = hourly_table(run)
    hourly.to_csv(out / "hourly_metrics.csv", index=False)
    turn, cells, tsum = turn_analysis(run, hourly)
    turn.to_csv(out / "turn.csv", index=False)
    cells.to_csv(out / "turn_confound_cells.csv", index=False)
    tsum.to_csv(out / "turn_summary.csv", index=False)
    pairs, psum, cov = pairs_analysis(run, hourly)
    pairs.to_csv(out / "pairs.csv", index=False)
    psum.to_csv(out / "pairs_summary.csv", index=False)
    cov.to_csv(out / "pairs_covariates.csv", index=False)
    shear, scount = shear_analysis(run)
    shear.to_csv(out / "shear.csv", index=False)
    scount.to_csv(out / "shear_worse_counts.csv", index=False)
    im = interior_metrics(run)
    im.to_csv(out / "interior5_metrics.csv", index=False)
    tm = ten_m_metrics(run)
    tm.to_csv(out / "tenm_metrics.csv", index=False)
    psc = profile_shear_check(run, shear)
    psc.to_csv(out / "profile_shear_check.csv", index=False)
    assert psc["rel_diff"].max() < 1e-5
    assert psc["rho_abs_diff"].max() < 1e-5
    notes = dict(
        run=str(run), rows=dict(fold_metrics=len(fm), hourly_metrics=len(hourly),
                               turn=len(turn), pairs=len(pairs), shear=len(shear),
                               interior5_metrics=len(im), tenm_metrics=len(tm),
                               profile_shear_check=len(psc)),
        folds=FOLDS, primary="27->1 km seed 78269; 8 levels (30-500 m); all domain",
        b2="not computed: optional in round3.md; B1 recomputed from fold_b1_bias.csv",
        interior5="same eight-level metrics on the pre-registered interior5 mask (n=9790/hour)",
        tenm="single-column sensitivity from acc_y0/acc_agl level 0; not part of the eight-level main metric",
        profile_shear_check_max_rel_diff=float(psc["rel_diff"].max()),
        profile_shear_check_max_rho_abs_diff=float(psc["rho_abs_diff"].max()),
        note="All contrasts are descriptive; no independent-event p-values.",
        day_equal_pair_weight=True,
        field_projection="dot=alignment/2 - dc*(-dbar), r=base_spatial, c=cost-|dc|^2",
    )
    (out / "round3_results_notes.json").write_text(json.dumps(notes, ensure_ascii=False, indent=2) + "\n")
    print("fold_metrics rows", len(fm))
    print(fm[fm.scope == "fold"].to_string(index=False))
    print("turn summary:\n", tsum.to_string(index=False))
    print("pairs summary:\n", psum.to_string(index=False))
    print("shear fold bands:\n", shear[(shear.scope == "fold") & (shear.band != "")].to_string(index=False))


if __name__ == "__main__":
    main()
