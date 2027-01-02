#!/usr/bin/env python3
"""V3 diagnostics on the frozen four-fold hourly archives (CPU only).

Reads the 7383ddc (round-3) and 23e9aa0 (round-37, V2 shear) four-fold
per-hour archives.  It never reads fields, predictions or test targets.

Everything here is an exploratory re-analysis of the same already-seen test
window.  No confidence interval, p value or confirmatory claim is attached to
the new subgroup results.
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

# The seven pairs below exclude 10-30 m, as requested.
PAIRS = ["30-50", "50-70", "70-100", "100-150", "150-200", "200-300", "300-500"]
PAIR_INDEX = {
    "30-50": 1, "50-70": 2, "70-100": 3, "100-150": 4,
    "150-200": 5, "200-300": 6, "300-500": 7,
}
BANDS = {
    "30-500": (1, 2, 3, 4, 5, 6, 7),
    "70-500": (3, 4, 5, 6, 7),
    "100-500": (4, 5, 6, 7),
    "200-500": (6, 7),
}
THRESHOLDS = (0, 1, 5)
QUADRANT_STATES = ("neither", "shear_only", "wind_only", "both")


def _npz_name(run: str, fold: int) -> str:
    if run == "old":
        return "{}_perhour.npz".format(OLD_STEM.format(fold))
    return "{}_perhour.npz".format(NEW_STEM.format(fold))


def _profile_name(run: str, fold: int) -> str:
    if run == "old":
        return "profiles_{}.csv".format(OLD_STEM.format(fold))
    return "profiles_{}.csv".format(NEW_STEM.format(fold))


def load_fold(run: str, fold: int) -> dict[str, np.ndarray]:
    base = (OLD_RUN if run == "old" else NEW_RUN) / "fold{}".format(fold) / "test"
    z = np.load(base / _npz_name(run, fold))
    return {k: z[k] for k in z.files}


def concat_folds(run: str):
    zs = [load_fold(run, f) for f in FOLDS]
    out = {k: np.concatenate([z[k] for z in zs], axis=0) for k in zs[0]}
    return out, zs


def load_shear_profile(run: str, fold: int, reference: str) -> pd.DataFrame:
    base = (OLD_RUN if run == "old" else NEW_RUN) / "fold{}".format(fold) / "test"
    p = pd.read_csv(base / _profile_name(run, fold))
    p = p[(p["variable"] == "shear") & (p["reference"] == reference)].copy()
    p["_pair_order"] = p["level_or_pair"].map(PAIR_INDEX)
    if p["_pair_order"].isna().any():
        raise AssertionError("unknown shear pair labels in profile CSV")
    p = p.sort_values(["utc", "_pair_order"], kind="stable").reset_index(drop=True)
    if len(p) != 168 * 7:
        raise AssertionError("shear profile must have 168*7 rows per fold")
    return p


def _row_metric(mask: np.ndarray, pair_idx: tuple[int, ...], arrs: dict) -> dict:
    """Pooled RMSE and skill for one hour mask and a pair set."""
    n = float(arrs["old_sh"][mask][:, list(pair_idx), 0, 0].sum())
    assert n == float(arrs["new_sh"][mask][:, list(pair_idx), 0, 0].sum())
    assert n == float(arrs["old_sh0"][mask][:, list(pair_idx), 0, 0].sum())
    sse_old = float(arrs["old_sh"][mask][:, list(pair_idx), 0, 1].sum())
    sse_new = float(arrs["new_sh"][mask][:, list(pair_idx), 0, 1].sum())
    sse_b0 = float(arrs["old_sh0"][mask][:, list(pair_idx), 0, 1].sum())
    rmse_old = float(np.sqrt(sse_old / n))
    rmse_new = float(np.sqrt(sse_new / n))
    rmse_b0 = float(np.sqrt(sse_b0 / n))
    g_old = 100.0 * (1.0 - rmse_old / rmse_b0)
    g_new = 100.0 * (1.0 - rmse_new / rmse_b0)
    return {
        "n_hours": int(mask.sum()),
        "n_obs": int(n),
        "n_pairs": len(pair_idx),
        "rmse_old": rmse_old,
        "rmse_new": rmse_new,
        "rmse_b0": rmse_b0,
        "g_old_pct": g_old,
        "g_new_pct": g_new,
        "delta_g_pp": g_new - g_old,
        "rel_rmse_change_pct": 100.0 * (rmse_new / rmse_old - 1.0),
    }


def build_scope_masks(hours: np.ndarray, fold_id: np.ndarray) -> list[dict]:
    """Return masks/keys for all, fold, day, 27 x 48h and drop-last-2 scopes."""
    dt = pd.to_datetime(hours)
    out = []
    full = np.ones(len(hours), dtype=bool)
    out.append({"scope": "all", "key": "all", "mask": full,
                "start": str(dt[0]), "end": str(dt[-1]), "cross_fold": False})

    for f in FOLDS:
        m = fold_id == f
        out.append({"scope": "fold", "key": "fold{}".format(f), "mask": m,
                    "start": str(dt[m][0]), "end": str(dt[m][-1]), "cross_fold": False})

    for day in sorted(pd.Series(dt.normalize()).unique()):
        m = dt.normalize() == day
        out.append({"scope": "day", "key": str(day.date()), "mask": np.asarray(m),
                    "start": str(dt[m][0]), "end": str(dt[m][-1]), "cross_fold": False})

    for w in range(27):  # 27 daily-starting 48 h windows, not all 625 starts
        i = 24 * w
        m = np.zeros(len(hours), dtype=bool)
        m[i:i + 48] = True
        spans = np.unique(fold_id[m])
        cross = len(spans) > 1
        out.append({"scope": "window48", "key": str(dt[i].date()), "mask": m,
                    "start": str(dt[i]), "end": str(dt[i + 47]),
                    "cross_fold": bool(cross),
                    "fold_span": "{}-{}".format(int(spans.min()), int(spans.max()))})

    drop = np.asarray(dt < pd.Timestamp("2020-07-30"))
    out.append({"scope": "drop_last2", "key": "exclude_0730_0731", "mask": drop,
                "start": str(dt[drop][0]), "end": str(dt[drop][-1]), "cross_fold": False})
    return out


def build_shear_metrics(scopes: list[dict], arrs: dict) -> pd.DataFrame:
    rows = []
    for s in scopes:
        for band, idx in BANDS.items():
            row = {"scope": s["scope"], "scope_key": s["key"], "family": "band",
                   "member": band, "start_utc": s["start"], "end_utc": s["end"],
                   "cross_fold": s.get("cross_fold", False),
                   "fold_span": s.get("fold_span", "")}
            row.update(_row_metric(s["mask"], idx, arrs))
            rows.append(row)
        for pair in PAIRS:
            row = {"scope": s["scope"], "scope_key": s["key"], "family": "pair",
                   "member": pair, "start_utc": s["start"], "end_utc": s["end"],
                   "cross_fold": s.get("cross_fold", False),
                   "fold_span": s.get("fold_span", "")}
            row.update(_row_metric(s["mask"], (PAIR_INDEX[pair],), arrs))
            rows.append(row)
    return pd.DataFrame(rows)


def _improvement_parts(arrs: dict) -> dict[str, np.ndarray]:
    """Per hour x pair MSE-reduction percentages and endpoint arrays (all stratum)."""
    # 672 x 8 levels, 30..500 m; pair k uses level k and k+1.
    w_old = arrs["old_agl"][:, 1:9, 0, 1]
    w_new = arrs["new_agl"][:, 1:9, 0, 1]
    w_b0 = arrs["old_agl0"][:, 1:9, 0, 1]
    s_old = arrs["old_sh"][:, 1:8, 0, 1]
    s_new = arrs["new_sh"][:, 1:8, 0, 1]
    s_b0 = arrs["old_sh0"][:, 1:8, 0, 1]
    gb_old = 100.0 * (1.0 - w_old[:, :7] / w_b0[:, :7])
    gt_old = 100.0 * (1.0 - w_old[:, 1:] / w_b0[:, 1:])
    gs_old = 100.0 * (1.0 - s_old / s_b0)
    gb_new = 100.0 * (1.0 - w_new[:, :7] / w_b0[:, :7])
    gt_new = 100.0 * (1.0 - w_new[:, 1:] / w_b0[:, 1:])
    gs_new = 100.0 * (1.0 - s_new / s_b0)
    return {
        "gb_old": gb_old, "gt_old": gt_old, "gs_old": gs_old,
        "gb_new": gb_new, "gt_new": gt_new, "gs_new": gs_new,
        "wind_old": np.stack([gb_old, gt_old], -1),
        "wind_new": np.stack([gb_new, gt_new], -1),
        "shear_old": gs_old, "shear_new": gs_new,
    }


def _states(parts: dict, model: str, threshold: int) -> np.ndarray:
    if model == "old":
        gb, gt, gs = parts["gb_old"], parts["gt_old"], parts["gs_old"]
    else:
        gb, gt, gs = parts["gb_new"], parts["gt_new"], parts["gs_new"]
    both_wind = (gb > threshold) & (gt > threshold)
    shear = gs > threshold
    return 2 * both_wind.astype(np.int8) + shear.astype(np.int8)


def build_quadrant_tables(parts: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    rows = []
    trans_rows = []
    details = {}
    for th in THRESHOLDS:
        so = _states(parts, "old", th).ravel()
        sn = _states(parts, "new", th).ravel()
        for model, state in (("old", so), ("new", sn)):
            counts = [int((state == i).sum()) for i in range(4)]
            row = {"threshold_pct": th, "model": model, "n_eligible": int(state.size)}
            row.update(dict(zip(QUADRANT_STATES, counts)))
            row["share_both_pct"] = 100.0 * counts[3] / state.size
            row["share_wind_only_pct"] = 100.0 * counts[2] / state.size
            row["share_shear_only_pct"] = 100.0 * counts[1] / state.size
            row["share_neither_pct"] = 100.0 * counts[0] / state.size
            rows.append(row)

        for i, from_state in enumerate(QUADRANT_STATES):
            for j, to_state in enumerate(QUADRANT_STATES):
                trans_rows.append({"threshold_pct": th, "from_state": from_state,
                                   "to_state": to_state,
                                   "count": int(((so == i) & (sn == j)).sum())})

        joint_old = so == 3
        joint_new = sn == 3
        details[str(th)] = {
            "n_eligible": int(so.size),
            "joint_old": int(joint_old.sum()),
            "joint_new": int(joint_new.sum()),
            "enter": int((~joint_old & joint_new).sum()),
            "exit": int((joint_old & ~joint_new).sum()),
            "strict_reversal_old": int((so == 2).sum()),  # wind both improve, shear not
            "strict_reversal_new": int((sn == 2).sum()),
        }

    # tie / neutral counts (separate from improvement).
    tie_rows = []
    for th in THRESHOLDS:
        for model, prefix in (("old", "old"), ("new", "new")):
            gb = parts["gb_" + prefix].ravel()
            gt = parts["gt_" + prefix].ravel()
            gs = parts["gs_" + prefix].ravel()
            tie_rows.append({
                "threshold_pct": th, "model": model,
                "n_tie_wind_bottom": int((gb == 0).sum()),
                "n_tie_wind_top": int((gt == 0).sum()),
                "n_tie_shear": int((gs == 0).sum()),
                "n_neutral_wind_bottom": int(((gb > 0) & (gb <= th)).sum()),
                "n_neutral_wind_top": int(((gt > 0) & (gt <= th)).sum()),
                "n_neutral_shear": int(((gs > 0) & (gs <= th)).sum()),
            })
    return pd.DataFrame(rows), pd.DataFrame(trans_rows), details, pd.DataFrame(tie_rows)


def build_decomposition(arrs: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Decompose vector shear SSE into magnitude-difference SSE and alignment SSE.

    The magnitude-difference term is the legacy ``variable == 'shear'`` profile
    SSE (already divided by dz^2); alignment = vector SSE - magnitude SSE.
    """
    old_folds = {f: load_fold("old", f) for f in FOLDS}
    new_folds = {f: load_fold("new", f) for f in FOLDS}
    blocks = []
    for fold in FOLDS:
        assert np.array_equal(old_folds[fold]["acc_sh_y0"], new_folds[fold]["acc_sh_y0"])
        for ref, key in (("y0", "b0"), ("model", "old")):
            blocks.append((fold, key, load_shear_profile("old", fold, ref)))
        blocks.append((fold, "new", load_shear_profile("new", fold, "model")))

    out_parts = {}
    # Use string timestamps as key.
    for fold, key, p in blocks:
        ss = np.empty((168, 7), dtype=np.float64)
        # row order: 168 utc x 7 pairs, after sorting by utc then pair order
        a = p["sse"].to_numpy(dtype=np.float64)
        if len(a) != 168 * 7:
            raise AssertionError("profile rows")
        ss = a.reshape(168, 7)
        out_parts.setdefault(key, []).append(ss)

    h = np.concatenate([old_folds[f]["hours"] for f in FOLDS])
    rows = []
    for fi, fold in enumerate(FOLDS):
        for ti in range(168):
            idx = fi * 168 + ti
            for pi, pair in enumerate(PAIRS):
                row = {"utc": str(h[idx]), "fold": fold, "pair": pair}
                vec = {
                    "b0": float(old_folds[fold]["acc_sh_y0"][ti, pi + 1, 0, 1]),
                    "old": float(old_folds[fold]["acc_sh"][ti, pi + 1, 0, 1]),
                    "new": float(new_folds[fold]["acc_sh"][ti, pi + 1, 0, 1]),
                }
                for key in ("b0", "old", "new"):
                    amp = float(out_parts[key][fi][ti, pi])
                    al = vec[key] - amp
                    row[key + "_vec"] = vec[key]
                    row[key + "_amp"] = amp
                    row[key + "_align"] = al
                row["n"] = int(old_folds[fold]["acc_sh"][ti, pi + 1, 0, 0])
                rows.append(row)

    hourly = pd.DataFrame(rows)
    summary_rows = []
    for key in ("b0", "old", "new"):
        v = hourly[key + "_vec"].to_numpy()
        a = hourly[key + "_amp"].to_numpy()
        al = hourly[key + "_align"].to_numpy()
        summary_rows.append({
            "reference": key, "n_hours": 672, "n_pairs": 7, "n_obs": int(hourly["n"].sum()),
            "vec_sse": float(v.sum()), "amp_sse": float(a.sum()), "align_sse": float(al.sum()),
            "amp_share_pct": 100.0 * float(a.sum() / v.sum()),
            "align_share_pct": 100.0 * float(al.sum() / v.sum()),
            "min_align": float(al.min()), "neg_align_count": int((al < 0).sum()),
            "closure_abs_max": float(np.max(np.abs(v - (a + al)))),
        })
    summary = pd.DataFrame(summary_rows)

    band_rows = []
    for band, idx in list(BANDS.items()) + [("all7", tuple(range(1, 8)))]:
        pidx = [i - 1 for i in idx]
        for fold in [0, 1, 2, 3, "all"]:
            m = np.ones(len(hourly), dtype=bool) if fold == "all" else (hourly["fold"] == fold + 1)
            sub = hourly[m & hourly["pair"].isin([PAIRS[i - 1] for i in idx])]
            r = {"band": band, "fold": fold, "n_hours": 672 if fold == "all" else 168}
            for key in ("b0", "old", "new"):
                r[key + "_vec"] = float(sub[key + "_vec"].sum())
                r[key + "_amp"] = float(sub[key + "_amp"].sum())
                r[key + "_align"] = float(sub[key + "_align"].sum())
            for key in ("vec", "amp", "align"):
                r["d_" + key] = r["new_" + key] - r["old_" + key]
            band_rows.append(r)
    band_df = pd.DataFrame(band_rows)
    meta = {"n_rows": int(len(hourly)), "closure_abs_max": float(summary["closure_abs_max"].max()),
            "min_align": float(summary["min_align"].min()),
            "neg_align_count": int(summary["neg_align_count"].sum())}
    return hourly, summary, band_df, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    old, old_folds = concat_folds("old")
    new, new_folds = concat_folds("new")
    hours = old["hours"].astype(str)
    fold_id = np.repeat(np.asarray(FOLDS, dtype=np.int16), 168)
    dt = pd.to_datetime(hours)

    # B0 arrays are from acc_sh_y0/acc_y0 in the old archive; assert identical in new.
    arrs = {
        "old_sh": old["acc_sh"], "new_sh": new["acc_sh"],
        "old_agl": old["acc_agl"], "new_agl": new["acc_agl"],
        "old_sh0": old["acc_sh_y0"], "new_sh0": new["acc_sh_y0"],
        "old_agl0": old["acc_y0"], "new_agl0": new["acc_y0"],
    }

    checks = {}
    numeric_checks = {}
    checks["hours_unique_672"] = bool(len(np.unique(hours)) == 672)
    checks["hours_contiguous_hourly"] = bool((dt == pd.date_range(dt[0], periods=672, freq="h")).all())
    checks["fold_hours_168_each"] = bool(all((fold_id == f).sum() == 168 for f in FOLDS))
    checks["hours_equal_old_new"] = bool(np.array_equal(old["hours"], new["hours"]))
    checks["all_counts_11880"] = bool(
        np.array_equal(old["acc_agl"][:, 0, 0, 0], np.full(672, 11880.0))
        and np.array_equal(old["acc_sh"][:, 0, 0, 0], np.full(672, 11880.0))
    )
    # Only the all-hours stratum (index 0) is used here.  Other strata contain
    # structural zeros (e.g. no night hours in a daytime-only subset); do not
    # use those masks for this diagnostic and do not require them to be positive.
    checks["counts_positive_all_hours_levels"] = bool(
        (old["acc_agl"][:, :, 0, 0] > 0).all() and (old["acc_sh"][:, :, 0, 0] > 0).all()
    )
    checks["counts_equal_between_models"] = bool(
        np.array_equal(old["acc_agl"][..., 0], new["acc_agl"][..., 0])
        and np.array_equal(old["acc_sh"][..., 0], new["acc_sh"][..., 0])
    )
    checks["counts_equal_baseline"] = bool(
        np.array_equal(old["acc_agl"][..., 0], old["acc_y0"][..., 0])
        and np.array_equal(old["acc_sh"][..., 0], old["acc_sh_y0"][..., 0])
    )
    checks["shear_count_is_upper_level_count"] = bool(
        np.array_equal(old["acc_sh"][:, :, :, 0], old["acc_agl"][:, 1:9, :, 0])
    )
    checks["b0_wind_identical_old_new"] = bool(np.array_equal(old["acc_y0"], new["acc_y0"]))
    checks["b0_shear_identical_old_new"] = bool(np.array_equal(old["acc_sh_y0"], new["acc_sh_y0"]))
    checks["all_used_accumulators_finite"] = bool(
        all(np.isfinite(a[..., :2]).all() for a in
            (old["acc_sh"], new["acc_sh"], old["acc_sh_y0"], old["acc_agl"], new["acc_agl"],
             old["acc_y0"]))
    )
    # profile equality for the B0 baseline
    prof_eq = []
    for f in FOLDS:
        a = load_shear_profile("old", f, "y0")["sse"].to_numpy()
        b = load_shear_profile("new", f, "y0")["sse"].to_numpy()
        prof_eq.append(np.array_equal(a, b))
    checks["b0_profile_identical_old_new"] = bool(all(prof_eq))

    scopes = build_scope_masks(hours, fold_id)
    metrics = build_shear_metrics(scopes, arrs)
    metrics.to_csv(out / "v3_shear_metrics.csv", index=False)

    parts = _improvement_parts(arrs)
    quad, trans, qdetail, tie_rows = build_quadrant_tables(parts)
    quad.to_csv(out / "v3_quadrants.csv", index=False)
    trans.to_csv(out / "v3_quadrant_transitions.csv", index=False)
    tie_rows.to_csv(out / "v3_threshold_ties_neutral.csv", index=False)

    hourly, decsum, decband, decmeta = build_decomposition(arrs)
    hourly.to_csv(out / "v3_shear_decomp_hourly.csv", index=False)
    decsum.to_csv(out / "v3_shear_decomp_summary.csv", index=False)
    decband.to_csv(out / "v3_shear_decomp_bands.csv", index=False)

    # Sanity checks on the new outputs.
    checks["quadrant_total_4704"] = bool((quad["n_eligible"] == 4704).all())
    checks["quadrant_counts_sum_to_total"] = bool(
        (quad[list(QUADRANT_STATES)].sum(axis=1) == 4704).all()
    )
    checks["transition_rows_sum_4704"] = bool(
        (trans.groupby("threshold_pct")["count"].sum() == 4704).all()
    )
    checks["decomp_hourly_rows_4704"] = bool(len(hourly) == 4704)
    checks["decomp_no_negative_align"] = bool(decmeta["neg_align_count"] == 0)
    checks["decomp_magnitude_le_vector"] = bool(
        all((hourly[k + "_amp"] <= hourly[k + "_vec"] + 1e-12).all()
            for k in ("b0", "old", "new"))
    )
    checks["decomp_closure_within_1e-12"] = bool(decmeta["closure_abs_max"] < 1e-12)
    checks["all_checks_pass"] = bool(all(bool(v) for v in checks.values()))

    # Headline tables for a compact summary.
    full = metrics[(metrics["scope"] == "all") & (metrics["family"] == "band")]
    fold_bands = metrics[(metrics["scope"] == "fold") & (metrics["family"] == "band")]
    dec_all = decsum.to_dict(orient="records")
    summary = {
        "scope": "Phase 10 V3 diagnostics (round 38)",
        "source_commits": {"old": "7383ddc", "new": "23e9aa0"},
        "validation_status": "exploratory post-hoc reanalysis of the same already-seen test hours; not independent",
        "n_folds": 4, "n_hours": 672, "n_hours_per_fold": 168,
        "n_pairs": 7,
        "pair_labels": PAIRS,
        "bands": {k: [PAIRS[i - 1] for i in v] for k, v in BANDS.items()},
        "thresholds_pct": list(THRESHOLDS),
        "all_bands": full.to_dict(orient="records"),
        "fold_main_band": fold_bands[fold_bands["member"] == "30-500"].to_dict(orient="records"),
        "quadrant_details": qdetail,
        "decomposition": dec_all,
        "decomposition_meta": decmeta,
        "checks": checks,
    }
    (out / "v3_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    (out / "v3_checks.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2))

    print("all checks:", checks["all_checks_pass"])
    print(full.to_string(index=False))
    print(decsum.to_string(index=False))
    print(quad.to_string(index=False))
    print(qdetail)


if __name__ == "__main__":
    main()
