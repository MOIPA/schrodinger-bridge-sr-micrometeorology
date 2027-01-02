#!/usr/bin/env python3
"""Round 40 correction of V3-04 endpoint-error decomposition.

This supersedes the round-39 B0 endpoint inputs (round 39 mistakenly passed
old model acc_agl into B0 while pairing it with acc_sh_y0).  B0 now uses
acc_y0 together with acc_sh_y0.  Round-39 records are retained unchanged.
CPU-only re-analysis of the frozen round-3 and round-37 archives.
The round-38 shear magnitude--alignment split is kept as a distinct
decomposition: it compares predicted and reference *shear vectors*.  This
script uses the error field between the two model levels of one shear pair:

    r_l = sqrt(sum |e_l|^2), r_u = sqrt(sum |e_u|^2)
    amplitude = (r_u - r_l)^2 / dz^2
    alignment = shear_mse - amplitude
    cos_unclipped = 1 - alignment * dz^2 / (2 * r_l * r_u)

All quantities here are exploratory, post-hoc descriptions of the same
already-seen test window.  No independent validation is claimed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OLD_RUN = ROOT / "results/phase10/round3_20261231T115816Z"
NEW_RUN = ROOT / "results/phase10/v2_shear_run_20270101T101755Z"

FOLDS = (1, 2, 3, 4)
OLD_STEM = "p4_27to1_reg_p10r2_fold{}"
NEW_STEM = "p4_v2shear27to1_fold{}"

LEVELS = (30, 50, 70, 100, 150, 200, 300, 500)
PAIRS = ("30-50", "50-70", "70-100", "100-150",
         "150-200", "200-300", "300-500")
DZ = np.asarray(np.diff(np.asarray(LEVELS, dtype=np.float64)))  # 7

# positions in acc_sh[:,1:8]:  0 -> acc_sh index 1, ...
BAND_POS = {
    "30-500": tuple(range(0, 7)),
    "70-500": tuple(range(2, 7)),
    "100-500": tuple(range(3, 7)),
    "200-500": tuple(range(5, 7)),
}
THRESHOLDS = (0, 1, 5)
SCOPE_ORDER = ("all", "fold1", "fold2", "fold3", "fold4",
               "last2", "drop_last2")


def load_run(kind: str) -> dict[str, np.ndarray]:
    """Load and concatenate the four test-fold per-hour archives."""
    out: dict[str, list[np.ndarray]] = {}
    for fold in FOLDS:
        if kind == "old":
            p = OLD_RUN / f"fold{fold}" / "test" / f"{OLD_STEM.format(fold)}_perhour.npz"
        else:
            p = NEW_RUN / f"fold{fold}" / "test" / f"{NEW_STEM.format(fold)}_perhour.npz"
        z = np.load(p)
        for k in z.files:
            out.setdefault(k, []).append(z[k])
    return {k: np.concatenate(v, axis=0) for k, v in out.items()}


def _cos_from_terms(r_l: np.ndarray, r_u: np.ndarray,
                    alignment: np.ndarray) -> np.ndarray:
    """Uncentred cosine from the endpoint-error norms; no clipping."""
    denom = r_l * r_u
    ok = denom > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        out = 1.0 - alignment * (DZ ** 2) / (2.0 * denom)
    out = np.where(ok, out, np.nan)
    return out


def _terms(acc_agl: np.ndarray, acc_sh: np.ndarray):
    """Return per-hour x 7-pair endpoint norms and the two terms (SSE units)."""
    r_l = np.sqrt(acc_agl[:, 1:8, 0, 1].astype(np.float64))
    r_u = np.sqrt(acc_agl[:, 2:9, 0, 1].astype(np.float64))
    vec = acc_sh[:, 1:8, 0, 1].astype(np.float64)
    amp = (r_u - r_l) ** 2 / (DZ ** 2)
    align = vec - amp
    cos = _cos_from_terms(r_l, r_u, align)
    # The same cosine written with the directly reconstructed error dot product.
    dot = (r_l ** 2 + r_u ** 2 - vec * (DZ ** 2)) / 2.0
    with np.errstate(divide="ignore", invalid="ignore"):
        cos_alt = dot / (r_l * r_u)
    return {
        "r_lower": r_l, "r_upper": r_u, "vec_mse": vec,
        "amplitude": amp, "alignment": align,
        "cos_uncentered": cos, "cos_alt": cos_alt,
    }


def build_hourly(old: dict, new: dict) -> pd.DataFrame:
    hours = old["hours"].astype(str)
    assert np.array_equal(old["hours"], new["hours"])
    fold_hour = np.repeat(np.asarray(FOLDS, dtype=np.int16), 168)

    t = {
        "b0": _terms(old["acc_y0"], old["acc_sh_y0"]),
        "old": _terms(old["acc_agl"], old["acc_sh"]),
        "new": _terms(new["acc_agl"], new["acc_sh"]),
    }
    n_obs = old["acc_agl"][:, 1:8, 0, 0].astype(np.int64).ravel()
    n_lower = old["acc_agl"][:, 1:8, 0, 0].astype(np.int64)
    n_upper = old["acc_agl"][:, 2:9, 0, 0].astype(np.int64)
    assert np.array_equal(n_lower, n_upper)

    out = {
        "hour_index": np.repeat(np.arange(672), 7),
        "utc": np.repeat(hours, 7),
        "fold": np.repeat(fold_hour, 7),
        "pair": np.tile(np.asarray(PAIRS), 672),
        "lower_m": np.tile(np.asarray(LEVELS[:-1]), 672),
        "upper_m": np.tile(np.asarray(LEVELS[1:]), 672),
        "dz_m": np.tile(DZ, 672),
        "n_obs": n_obs,
    }
    for key, val in t.items():
        for col in ("r_lower", "r_upper", "vec_mse", "amplitude",
                    "alignment", "cos_uncentered"):
            out[f"{key}_{col}"] = val[col].ravel()

    # Gains used only for the endpoint qualification; percent MSE reduction.
    b0 = old["acc_y0"][:, 1:9, 0, 1].astype(np.float64)
    a_old = old["acc_agl"][:, 1:9, 0, 1].astype(np.float64)
    a_new = new["acc_agl"][:, 1:9, 0, 1].astype(np.float64)
    gb_o = 100.0 * (1.0 - a_old[:, :7] / b0[:, :7])
    gt_o = 100.0 * (1.0 - a_old[:, 1:] / b0[:, 1:])
    gb_n = 100.0 * (1.0 - a_new[:, :7] / b0[:, :7])
    gt_n = 100.0 * (1.0 - a_new[:, 1:] / b0[:, 1:])
    gs_o = 100.0 * (1.0 - old["acc_sh"][:, 1:8, 0, 1] /
                    old["acc_sh_y0"][:, 1:8, 0, 1])
    gs_n = 100.0 * (1.0 - new["acc_sh"][:, 1:8, 0, 1] /
                    old["acc_sh_y0"][:, 1:8, 0, 1])
    out["old_gb_pct"] = gb_o.ravel()
    out["old_gt_pct"] = gt_o.ravel()
    out["new_gb_pct"] = gb_n.ravel()
    out["new_gt_pct"] = gt_n.ravel()
    out["old_gs_pct"] = gs_o.ravel()
    out["new_gs_pct"] = gs_n.ravel()

    df = pd.DataFrame(out)
    df["old_closure_abs"] = np.abs(
        df["old_vec_mse"] - df["old_amplitude"] - df["old_alignment"])
    df["new_closure_abs"] = np.abs(
        df["new_vec_mse"] - df["new_amplitude"] - df["new_alignment"])
    df["b0_closure_abs"] = np.abs(
        df["b0_vec_mse"] - df["b0_amplitude"] - df["b0_alignment"])

    # Round 40 clarification: the historical columns named *_vec_mse,
    # *_amplitude and *_alignment are accumulated SSE (sums over n grid
    # points; unit s^-2), not averages.  Also expose n-normalised values explicitly.
    n = df["n_obs"].to_numpy(dtype=np.float64)
    for key in ("b0", "old", "new"):
        df[f"{key}_rms_lower"] = df[f"{key}_r_lower"] / np.sqrt(n)
        df[f"{key}_rms_upper"] = df[f"{key}_r_upper"] / np.sqrt(n)
        df[f"{key}_vec_mse_per_point"] = df[f"{key}_vec_mse"] / n
        df[f"{key}_amplitude_per_point"] = df[f"{key}_amplitude"] / n
        df[f"{key}_alignment_per_point"] = df[f"{key}_alignment"] / n

    # Per-row audit fields (all must be True for the delivered archive).
    expected_hours = pd.date_range("2020-07-04 00:00:00", periods=672,
                                   freq="h").strftime("%Y-%m-%dT%H:%M:%S")
    df["row_check_n_obs_11880"] = (df["n_obs"].to_numpy() == 11880)
    df["row_check_hour"] = (df["utc"].to_numpy() ==
                            np.repeat(expected_hours.to_numpy(), 7))
    df["row_check_pair"] = (df["pair"].to_numpy() ==
                            np.tile(np.asarray(PAIRS), 672))
    df["row_check_layer_pair"] = (
        (df["lower_m"].to_numpy() ==
         np.tile(np.asarray(LEVELS[:-1]), 672)) &
        (df["upper_m"].to_numpy() ==
         np.tile(np.asarray(LEVELS[1:]), 672)) &
        (df["dz_m"].to_numpy() == np.tile(DZ, 672)))
    den_ok = np.ones(len(df), dtype=bool)
    cos_ok = np.ones(len(df), dtype=bool)
    for key in ("b0", "old", "new"):
        den_ok &= (df[f"{key}_r_lower"] * df[f"{key}_r_upper"] > 0).to_numpy()
        cc = df[f"{key}_cos_uncentered"].to_numpy(dtype=float)
        cos_ok &= np.isfinite(cc) & (cc >= -1.0) & (cc <= 1.0)
    df["row_check_denominator_positive"] = den_ok
    df["row_check_cos_in_unit_interval"] = cos_ok
    return df


def _t_scope(hours: np.ndarray, fold_hour: np.ndarray):
    """Seven requested scopes on the hourly axis."""
    dt = pd.to_datetime(hours)
    masks = {"all": np.ones(len(hours), dtype=bool)}
    for f in FOLDS:
        masks[f"fold{f}"] = fold_hour == f
    masks["last2"] = np.asarray(dt >= pd.Timestamp("2020-07-30"))
    masks["drop_last2"] = np.asarray(dt < pd.Timestamp("2020-07-30"))

    out = []
    for name in SCOPE_ORDER:
        m = masks[name]
        out.append({
            "scope": name,
            "scope_key": f"{dt[m][0]}..{dt[m][-1]}",
            "n_hours": int(m.sum()),
            "start_utc": str(dt[m][0]),
            "end_utc": str(dt[m][-1]),
            "hour_mask": m,
        })
    return out


def build_scope_table(hourly: pd.DataFrame, scopes: list[dict]) -> pd.DataFrame:
    """Point-count-weighted sums of the three terms for the requested scopes."""
    rows = []
    for s in scopes:
        hi = np.flatnonzero(s["hour_mask"])
        m = hourly["hour_index"].isin(hi)
        for family, members in (("pair", [(p, (i,)) for i, p in enumerate(PAIRS)]),
                                ("band", [(b, BAND_POS[b]) for b in BAND_POS])):
            for member, pos in members:
                sel = m & hourly["pair"].isin(
                    [PAIRS[i] for i in pos])
                sub = hourly.loc[sel]
                row = {
                    "scope": s["scope"], "scope_key": s["scope_key"],
                    "n_hours": s["n_hours"],
                    "n_obs": int(sub["n_obs"].sum()),
                    "family": family, "member": member,
                    "n_pairs": len(pos),
                }
                for key in ("b0", "old", "new"):
                    for col in ("vec_mse", "amplitude", "alignment"):
                        row[f"{key}_{col}"] = float(sub[f"{key}_{col}"].sum())
                for col in ("vec_mse", "amplitude", "alignment"):
                    row[f"old_minus_new_{col}"] = (
                        row[f"old_{col}"] - row[f"new_{col}"])
                rows.append(row)
    return pd.DataFrame(rows)


def _cos_summary(hourly: pd.DataFrame, mask: np.ndarray) -> dict:
    sub = hourly.loc[mask]
    out = {}
    for key in ("b0", "old", "new"):
        cos = sub[f"{key}_cos_uncentered"].to_numpy(float)
        align = sub[f"{key}_alignment"].to_numpy(float)
        out[f"{key}_n_cells"] = int(len(sub))
        out[f"{key}_n_zero_denominator"] = int(
            (sub[f"{key}_r_lower"].to_numpy(float) *
             sub[f"{key}_r_upper"].to_numpy(float) == 0).sum())
        out[f"{key}_n_nonfinite_cos"] = int((~np.isfinite(cos)).sum())
        out[f"{key}_cos_min"] = float(np.nanmin(cos))
        out[f"{key}_cos_max"] = float(np.nanmax(cos))
        out[f"{key}_n_cos_below_minus1"] = int((cos < -1).sum())
        out[f"{key}_n_cos_above_plus1"] = int((cos > 1).sum())
        out[f"{key}_n_negative_alignment"] = int((align < 0).sum())
        out[f"{key}_min_alignment"] = float(np.nanmin(align))
        out[f"{key}_max_closure_abs"] = float(
            sub[f"{key}_closure_abs"].max())
    return out


def _qualification_table(hourly: pd.DataFrame,
                         scopes: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Three MSE thresholds: endpoint qualification, common set, transitions."""
    qrows = []
    trows = []
    for s in scopes:
        m = hourly["hour_index"].isin(np.flatnonzero(s["hour_mask"])).to_numpy()
        for th in THRESHOLDS:
            qo = ((hourly["old_gb_pct"].to_numpy() > th) &
                  (hourly["old_gt_pct"].to_numpy() > th))
            qn = ((hourly["new_gb_pct"].to_numpy() > th) &
                  (hourly["new_gt_pct"].to_numpy() > th))
            qo, qn = qo & m, qn & m
            common = qo & qn
            gso = hourly["old_gs_pct"].to_numpy()
            gsn = hourly["new_gs_pct"].to_numpy()
            jo, jn = common & (gso > th), common & (gsn > th)
            no, nn = common & (np.abs(gso) <= th), common & (np.abs(gsn) <= th)
            ro, rn = common & (gso < -th), common & (gsn < -th)
            row = {
                "scope": s["scope"], "scope_key": s["scope_key"],
                "threshold_pct": th, "n_hours": s["n_hours"],
                "n_cells": int(m.sum()),
                "n_endpoint_qual_old": int((qo & m).sum()),
                "n_endpoint_qual_new": int((qn & m).sum()),
                "n_common_endpoint_qual": int(common.sum()),
                "n_endpoint_qual_new_only": int((qn & ~qo).sum()),
                "n_endpoint_qual_old_only": int((qo & ~qn).sum()),
                "common_joint_old": int(jo.sum()),
                "common_joint_new": int(jn.sum()),
                "common_neutral_old": int(no.sum()),
                "common_neutral_new": int(nn.sum()),
                "common_strict_reversal_old": int(ro.sum()),
                "common_strict_reversal_new": int(rn.sum()),
                "common_joint_enter": int((~jo & jn).sum()),
                "common_joint_exit": int((jo & ~jn).sum()),
                "common_strict_reversal_enter": int((~ro & rn).sum()),
                "common_strict_reversal_exit": int((ro & ~rn).sum()),
                "common_joint_to_strict_reversal": int((jo & rn).sum()),
                "common_strict_reversal_to_joint": int((ro & jn).sum()),
            }
            qrows.append(row)
            for a_name, a in (("joint", jo), ("neutral", no),
                               ("strict_reversal", ro)):
                for b_name, b in (("joint", jn), ("neutral", nn),
                                   ("strict_reversal", rn)):
                    trows.append({
                        "scope": s["scope"], "threshold_pct": th,
                        "from_category": a_name, "to_category": b_name,
                        "count": int((a & b).sum()),
                    })
    return pd.DataFrame(qrows), pd.DataFrame(trows)


def build_strict_categories(hourly: pd.DataFrame,
                            scopes: list[dict]) -> pd.DataFrame:
    """Per-model categories over its own endpoint-qualified set (all units)."""
    rows = []
    for s in scopes:
        m = hourly["hour_index"].isin(np.flatnonzero(s["hour_mask"])).to_numpy()
        for th in THRESHOLDS:
            for model in ("old", "new"):
                gb = hourly[f"{model}_gb_pct"].to_numpy()
                gt = hourly[f"{model}_gt_pct"].to_numpy()
                gs = hourly[f"{model}_gs_pct"].to_numpy()
                qual = m & (gb > th) & (gt > th)
                rows.append({
                    "scope": s["scope"], "threshold_pct": th, "model": model,
                    "n_wind_qualified": int(qual.sum()),
                    "n_joint_improve": int((qual & (gs > th)).sum()),
                    "n_shear_neutral": int((qual & (np.abs(gs) <= th)).sum()),
                    "n_strict_reversal": int((qual & (gs < -th)).sum()),
                })
    return pd.DataFrame(rows)


def build_v2_reconciliation(old: dict, new: dict,
                           fold_hour: np.ndarray) -> pd.DataFrame:
    """Recompute V2 fold RMSE from the common denominators and counts."""
    fm = pd.read_csv(NEW_RUN / "v2_shear_run_fold_metrics.csv").sort_values("fold")
    rows = []
    for f in FOLDS:
        m = fold_hour == f
        ao, an = old["acc_agl"][m], new["acc_agl"][m]
        bo = old["acc_y0"][m]
        so, sn = old["acc_sh"][m], new["acc_sh"][m]
        s0o = old["acc_sh_y0"][m]
        same = (np.array_equal(ao[:, 1:9, 0, 0], an[:, 1:9, 0, 0]) and
                np.array_equal(ao[:, 1:9, 0, 0], bo[:, 1:9, 0, 0]) and
                np.array_equal(so[:, 1:8, 0, 0], sn[:, 1:8, 0, 0]) and
                np.array_equal(so[:, 1:8, 0, 0], s0o[:, 1:8, 0, 0]) and
                np.array_equal(so[:, 1:8, 0, 0], ao[:, 2:9, 0, 0]))
        def rmse(a, col, lo, hi):
            return float(np.sqrt(a[:, lo:hi, 0, 1].sum() /
                                 a[:, lo:hi, 0, 0].sum()))
        rec = {
            "fold": f, "n_hours": int(m.sum()),
            "n_obs_vec_8": int(ao[:, 1:9, 0, 0].sum()),
            "n_obs_shear7": int(so[:, 1:8, 0, 0].sum()),
            "shared_denominator_old_new_b0": bool(same),
            "vec_rmse_old_recomputed": rmse(ao, "old", 1, 9),
            "vec_rmse_new_recomputed": rmse(an, "new", 1, 9),
            "vec_rmse_b0_recomputed": rmse(bo, "y0", 1, 9),
            "shear7_rmse_old_recomputed": rmse(so, "old", 1, 8),
            "shear7_rmse_new_recomputed": rmse(sn, "new", 1, 8),
            "shear7_rmse_b0_recomputed": rmse(s0o, "y0", 1, 8),
        }
        reported = fm.loc[fm["fold"] == f].iloc[0]
        for k in ("vec_rmse_old", "vec_rmse_new", "vec_y0_rmse",
                  "shear7_rmse_old", "shear7_rmse_new", "shear7_y0_rmse"):
            rec[k] = float(reported[k])
        diffs = [abs(rec["vec_rmse_old_recomputed"] - rec["vec_rmse_old"]),
                 abs(rec["vec_rmse_new_recomputed"] - rec["vec_rmse_new"]),
                 abs(rec["vec_rmse_b0_recomputed"] - rec["vec_y0_rmse"]),
                 abs(rec["shear7_rmse_old_recomputed"] - rec["shear7_rmse_old"]),
                 abs(rec["shear7_rmse_new_recomputed"] - rec["shear7_rmse_new"]),
                 abs(rec["shear7_rmse_b0_recomputed"] - rec["shear7_y0_rmse"])]
        rec["max_abs_rmse_diff"] = max(diffs)
        rows.append(rec)
    return pd.DataFrame(rows)


def independent_b0_validation(old: dict, hourly: pd.DataFrame,
                               scopes: list[dict],
                               scope_table: pd.DataFrame,
                               cos_df: pd.DataFrame) -> dict:
    """Re-derive B0 terms directly from raw acc_y0/acc_sh_y0, 4704 rows."""
    acc = old["acc_y0"]
    sh = old["acc_sh_y0"]
    rl = np.sqrt(acc[:, 1:8, 0, 1].astype(np.float64))
    ru = np.sqrt(acc[:, 2:9, 0, 1].astype(np.float64))
    vec = sh[:, 1:8, 0, 1].astype(np.float64)
    amp = (ru - rl) ** 2 / (DZ ** 2)
    align = vec - amp
    den = rl * ru
    with np.errstate(divide="ignore", invalid="ignore"):
        cos = 1.0 - align * (DZ ** 2) / (2.0 * den)
    direct = {"r_lower": rl, "r_upper": ru, "vec_mse": vec,
              "amplitude": amp, "alignment": align,
              "cos_uncentered": cos}
    out = {"n_hourly_rows_checked": int(len(hourly)),
           "n_scope_rows_checked": int(len(scope_table)),
           "n_cos_scopes_checked": int(len(cos_df))}
    md = {}
    ok = True
    for name, arr in direct.items():
        got = hourly[f"b0_{name}"].to_numpy(float)
        d = float(np.nanmax(np.abs(got - arr.ravel())))
        md[name] = d
        ok &= bool(d < 1e-10)
    out["row_max_abs_diff"] = md

    # Recompute all 77 scope rows directly from the raw per-hour arrays.
    smap = {s["scope"]: s["hour_mask"] for s in scopes}
    smd = {"vec_mse": 0.0, "amplitude": 0.0, "alignment": 0.0}
    for row in scope_table.itertuples(index=False):
        h = np.flatnonzero(smap[row.scope])
        if row.family == "band":
            pos = BAND_POS[row.member]
        else:
            pos = (PAIRS.index(row.member),)
        for name in smd:
            direct_val = float(direct[name][h][:, pos].sum())
            d = abs(float(getattr(row, f"b0_{name}")) - direct_val)
            smd[name] = max(smd[name], d)
    out["scope_max_abs_diff"] = smd
    ok &= all(v < 1e-8 for v in smd.values())

    # Recompute all seven B0 cosine-summary rows (not only the closure).
    cmd = {}
    for s in scopes:
        h = np.flatnonzero(s["hour_mask"])
        c = cos[h].ravel()
        al = align[h].ravel()
        de = den[h].ravel()
        exp = {
            "n_cells": len(c),
            "n_zero_denominator": int((de == 0).sum()),
            "n_nonfinite_cos": int((~np.isfinite(c)).sum()),
            "cos_min": float(np.nanmin(c)),
            "cos_max": float(np.nanmax(c)),
            "n_cos_below_minus1": int((c < -1).sum()),
            "n_cos_above_plus1": int((c > 1).sum()),
            "n_negative_alignment": int((al < 0).sum()),
            "min_alignment": float(np.nanmin(al)),
            "max_closure_abs": float(np.max(np.abs(
                vec[h].ravel() - amp[h].ravel() - al))),
        }
        row = cos_df.loc[cos_df["scope"] == s["scope"]].iloc[0]
        for field, ev in exp.items():
            if isinstance(ev, int):
                ok &= bool(int(row[f"b0_{field}"]) == ev)
            else:
                d = abs(float(row[f"b0_{field}"]) - ev)
                cmd[f"{s['scope']}:{field}"] = d
                ok &= bool(d < 1e-12)
    out["cos_max_abs_diff"] = max(cmd.values()) if cmd else 0.0
    out["cos_fields_checked"] = len(cmd)
    out["all_pass"] = bool(ok)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    old = load_run("old")
    new = load_run("new")
    hours = old["hours"].astype(str)
    fold_hour = np.repeat(np.asarray(FOLDS, dtype=np.int16), 168)
    hourly = build_hourly(old, new)
    assert len(hourly) == 4704
    v2rec = build_v2_reconciliation(old, new, fold_hour)

    hours_all = pd.to_datetime(hours)
    scopes = _t_scope(hours, fold_hour)
    scope_table = build_scope_table(hourly, scopes)
    qual, trans = _qualification_table(hourly, scopes)
    strict = build_strict_categories(hourly, scopes)

    hourly.to_csv(out / "v3_endpoint_hourly.csv", index=False)
    v2rec.to_csv(out / "v3_endpoint_v2_denominator.csv", index=False)
    scope_table.to_csv(out / "v3_endpoint_scopes.csv", index=False)
    qual.to_csv(out / "v3_endpoint_common_qualification.csv", index=False)
    trans.to_csv(out / "v3_endpoint_common_transitions.csv", index=False)
    strict.to_csv(out / "v3_endpoint_strict_categories.csv", index=False)

    cos_rows = []
    for s in scopes:
        cs = _cos_summary(hourly, s["hour_mask"].repeat(7))
        cs.update({"scope": s["scope"], "n_cells": int(s["n_hours"] * 7)})
        cos_rows.append(cs)
    cos_df = pd.DataFrame(cos_rows)
    cos_df.to_csv(out / "v3_endpoint_cos_summary.csv", index=False)

    indep = independent_b0_validation(old, hourly, scopes, scope_table, cos_df)
    (out / "v3_endpoint_fix_independent_checks.json").write_text(
        json.dumps(indep, indent=2, ensure_ascii=False))

    checks = {}
    checks["v2_denominator_same_old_new_b0"] = bool(
        v2rec["shared_denominator_old_new_b0"].all())
    checks["v2_rmse_reconciliation_max_lt_5e-7"] = bool(
        v2rec["max_abs_rmse_diff"].max() < 5e-7)
    checks["v2_vec_nobs_168x8x11880"] = bool(
        (v2rec["n_obs_vec_8"] == 168 * 8 * 11880).all())
    checks["v2_shear7_nobs_168x7x11880"] = bool(
        (v2rec["n_obs_shear7"] == 168 * 7 * 11880).all())
    checks["hours_unique_672"] = bool(len(np.unique(hours)) == 672)
    checks["hours_contiguous_hourly"] = bool(
        (hours_all == pd.date_range(hours_all[0], periods=672, freq="h")).all())
    checks["fold_hours_168_each"] = bool(
        all((fold_hour == f).sum() == 168 for f in FOLDS))
    checks["hours_equal_old_new"] = bool(np.array_equal(old["hours"], new["hours"]))
    checks["b0_agl_identical_old_new"] = bool(
        np.array_equal(old["acc_y0"], new["acc_y0"]))
    checks["b0_shear_identical_old_new"] = bool(
        np.array_equal(old["acc_sh_y0"], new["acc_sh_y0"]))
    checks["hourly_rows_4704"] = bool(len(hourly) == 4704)
    checks["scope_rows_77"] = bool(len(scope_table) == 77)
    checks["qualification_rows_21"] = bool(len(qual) == 21)
    checks["scope_hours_expected"] = bool(
        scope_table.groupby("scope")["n_hours"].first().to_dict() ==
        {"all": 672, "fold1": 168, "fold2": 168, "fold3": 168,
         "fold4": 168, "last2": 48, "drop_last2": 624})
    checks["all_n_obs_pairs"] = bool(
        hourly["n_obs"].sum() == 672 * 7 * 11880)
    checks["n_obs_constant_11880"] = bool((hourly["n_obs"] == 11880).all())
    checks["all_terms_finite"] = bool(np.isfinite(
        hourly[[c for c in hourly.columns
                if c.endswith(("_r_lower", "_r_upper", "_vec_mse",
                               "_amplitude", "_alignment"))]].to_numpy()).all())
    checks["all_cos_finite"] = bool(np.isfinite(
        hourly[[c for c in hourly.columns if c.endswith("cos_uncentered")]]
        .to_numpy()).all())
    checks["no_zero_cos_denominator"] = bool(
        (cos_df[[c for c in cos_df.columns if c.endswith("n_zero_denominator")]]
         .to_numpy() == 0).all())
    checks["cos_unclipped_in_unit_interval"] = bool(
        (cos_df[[c for c in cos_df.columns if c.endswith("n_cos_below_minus1")]]
         .to_numpy() == 0).all() and
        (cos_df[[c for c in cos_df.columns if c.endswith("n_cos_above_plus1")]]
         .to_numpy() == 0).all())
    checks["no_negative_alignment"] = bool(
        (cos_df[[c for c in cos_df.columns if c.endswith("n_negative_alignment")]]
         .to_numpy() == 0).all())
    checks["closure_within_1e-12"] = bool(
        max(hourly["b0_closure_abs"].max(),
            hourly["old_closure_abs"].max(),
            hourly["new_closure_abs"].max()) < 1e-12)
    alt = {}
    dzf = hourly["dz_m"].to_numpy()
    for k in ("b0", "old", "new"):
        c = hourly[f"{k}_cos_uncentered"].to_numpy()
        rl = hourly[f"{k}_r_lower"].to_numpy()
        ru = hourly[f"{k}_r_upper"].to_numpy()
        v = hourly[f"{k}_vec_mse"].to_numpy()
        dot = (rl ** 2 + ru ** 2 - v * dzf ** 2) / 2.0
        alt[k] = float(np.max(np.abs(c - dot / (rl * ru))))
    checks["cos_identity_roundtrip_max_lt_1e-12"] = bool(
        max(alt.values()) < 1e-12)

    # Independent acceptance anchors (recorded in the round-38 review file;
    # no manuscript was read).
    band30 = scope_table[(scope_table["scope"] == "all") &
                         (scope_table["family"] == "band") &
                         (scope_table["member"] == "30-500")].iloc[0]
    last2_70 = scope_table[(scope_table["scope"] == "last2") &
                          (scope_table["family"] == "band") &
                          (scope_table["member"] == "70-500")].iloc[0]
    for col, expected in (
        ("old_minus_new_vec_mse", 210.29522),
        ("old_minus_new_amplitude", -4.17721),
        ("old_minus_new_alignment", 214.47243),
    ):
        checks[f"acceptance_all_30_500_{col}"] = bool(
            abs(float(band30[col]) - expected) < 1e-4)
    for col, expected in (
        ("old_minus_new_vec_mse", -5.10231),
        ("old_minus_new_amplitude", -1.53377),
        ("old_minus_new_alignment", -3.56854),
    ):
        checks[f"acceptance_last2_70_500_{col}"] = bool(
            abs(float(last2_70[col]) - expected) < 1e-4)

    # Round-38 wind-only states conflated shear-neutral and strict-reversal.
    # Confirm that our strict categories split them exactly.
    q0 = qual[(qual["scope"] == "all") & (qual["threshold_pct"] == 0)].iloc[0]
    checks["common_qual_le_4704"] = bool(
        (qual["n_common_endpoint_qual"] <= qual["n_cells"]).all())
    all_joint_old = ((hourly["old_gb_pct"] > 0) &
                     (hourly["old_gt_pct"] > 0) &
                     (hourly["old_gs_pct"] > 0)).sum()
    checks["all_joint_old_is_round38_both"] = bool(int(all_joint_old) == 4051)
    checks["common_qual_all_t0_4444"] = bool(
        int(q0["n_common_endpoint_qual"]) == 4444)

    checks["independent_b0_validation_all_pass"] = bool(indep["all_pass"])
    checks["independent_b0_rows_4704"] = bool(
        indep["n_hourly_rows_checked"] == 4704)
    checks["independent_b0_scopes_77"] = bool(
        indep["n_scope_rows_checked"] == 77)
    checks["row_checks_all_true"] = bool(
        hourly[[c for c in hourly.columns if c.startswith("row_check_")]
               ].to_numpy(dtype=bool).all())
    checks["b0_r_lower_matches_acc_y0"] = bool(
        np.allclose(hourly["b0_r_lower"].to_numpy(),
                    np.sqrt(old["acc_y0"][:, 1:8, 0, 1]).ravel()))
    checks["b0_round39_wrong_source_detected"] = bool(
        not np.allclose(hourly["b0_r_lower"].to_numpy(),
                        np.sqrt(old["acc_agl"][:, 1:8, 0, 1]).ravel()))
    checks["all_checks_pass"] = bool(all(checks.values()))
    (out / "v3_endpoint_checks.json").write_text(
        json.dumps(checks, indent=2, ensure_ascii=False))

    summary = {
        "scope": "V3-04 endpoint-error decomposition, round 40 corrected B0 (post-hoc CPU)",
        "validation_status": "exploratory; same already-seen 672 test hours",
        "definitions": {
            "r_lower_upper": "sqrt of the archived endpoint vector SSE (not divided by n)",
            "amplitude": "(r_upper-r_lower)^2/dz^2",
            "alignment": "accumulated shear SSE minus amplitude; contains the amplitude product",
            "cos_uncentered": "1 - alignment*dz^2/(2*r_lower*r_upper), not clipped",
            "point_count_weighted": "sums over hour x pair cells; n_obs sums to point evaluations",
            "common_qualification": "at a rounded MSE threshold, both old and new satisfy both endpoint strict improvements; intersection of the two endpoint-improvement sets",
            "strict_reversal": "accumulated shear SSE above B0*(1+threshold), i.e. gs < -threshold",
            "neutral": "|shear MSE improvement| <= threshold; counted separately",
        },
        "n_hours": 672, "n_pairs": 7, "n_cells": 4704,
        "n_obs": int(hourly["n_obs"].sum()),
        "all_band30_500": band30.to_dict(),
        "last2_band70_500": last2_70.to_dict(),
        "cos_summary": cos_df.to_dict(orient="records"),
        "v2_denominator_reconciliation": v2rec.to_dict(orient="records"),
        "common_qualification_all": qual[
            qual["scope"] == "all"].to_dict(orient="records"),
        "checks": checks,
        "round40_correction": {
            "bug": "round-39 line 103 passed old acc_agl as B0 endpoint errors while using acc_sh_y0 for B0 shear",
            "fix": "B0 now uses old acc_y0 together with old acc_sh_y0",
            "withdrawn": "round-39 B0 endpoint decomposition, B0 cosine and any summaries derived from them are withdrawn; round-39 record kept unchanged",
            "unit_note": "columns named *_vec_mse/_amplitude/_alignment are accumulated SSE over n_obs (=11880) grid points, unit s^-2, not per-point means; *_rms_lower/_rms_upper (m/s) and *_per_point (s^-2) columns are also given",
            "independent_validation": indep,
        },
        "notes": {
            "round38_fold_convention": "round-38 v3_shear_decomp_bands.csv used fold 0-3 for actual folds 1-4; this table uses actual fold numbers 1-4",
            "two_decompositions": "round-38 magnitude term is sum(|s_pred|-|s_truth|)^2 (shear-vector relationship), distinct from the endpoint-error amplitude (r_u-r_l)^2/dz^2; they coincide only in special cases",
            "no_causal_claim": "the alignment term is algebraic and includes r_l*r_u; it is not pure direction and not independent validation",
        },
    }
    (out / "v3_endpoint_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str))

    print("all checks:", checks["all_checks_pass"], "n=", len(checks))
    print(scope_table[(scope_table["scope"] == "all")].to_string(index=False))
    print(qual[qual["scope"] == "all"].to_string(index=False))
    print(cos_df[["scope", "b0_cos_min", "b0_cos_max", "old_cos_min",
                  "old_cos_max", "new_cos_min", "new_cos_max"]].to_string(index=False))


if __name__ == "__main__":
    main()
