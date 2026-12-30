#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Phase 10 round 2 D1 preflight: new per-fold manifests, thresholds, leakage checks.

Reads only the round-2 feasibility tables (coarse weather only; no d04 field or model
error is opened) and the round-1 frozen weather table.
Writes below <run>/d1. Does not train a model.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

RUN = Path("results/phase10/round2_20261230T095638Z")
ROUND1 = Path("results/phase10/20261230T070756Z")
T0 = pd.Timestamp("2020-07-01")
DAYS = pd.date_range("2020-07-01", "2020-07-31", freq="D")
ROLES = ("train", "valid", "test", "excluded")


def build_blocks(day_role):
    """group contiguous dates of the same role into blocks (manifest-compatible)."""
    blocks, i = [], 0
    start = DAYS[0]
    cur = day_role.iloc[0]
    for j in range(1, len(DAYS) + 1):
        if j == len(DAYS) or day_role.iloc[j] != cur:
            end = DAYS[j - 1]
            blocks.append(dict(idx=i, start=str(start.date()), end=str(end.date()),
                               n_days=int((end - start).days + 1),
                               n_hours=int((end - start).days + 1) * 24,
                               split=str(cur)))
            i += 1
            if j < len(DAYS):
                start = DAYS[j]
                cur = day_role.iloc[j]
    return blocks


def role_schedule():
    fh = pd.read_csv(RUN / "feasibility/fold_hours.csv", parse_dates=["utc"])
    out = {}
    for fold in range(1, 5):
        a = fh[(fh["fold"] == fold) & (fh.source == "d02_myj")].sort_values("utc")
        b = fh[(fh["fold"] == fold) & (fh.source == "d01_myj")].sort_values("utc")
        assert len(a) == len(b) == 744
        assert a.utc.is_unique and b.utc.is_unique
        assert (a.utc.values == b.utc.values).all()
        assert (a.role.values == b.role.values).all(), "d02/d01 role mismatch"
        m = a.set_index("utc")["role"].to_dict()
        assert set(m.values()) <= set(ROLES)
        for day in DAYS:
            vals = {m[pd.Timestamp(day) + pd.Timedelta(hours=h)] for h in range(24)}
            assert len(vals) == 1, (fold, day, vals)
        day_role = pd.Series({d: next(iter({m[pd.Timestamp(d) + pd.Timedelta(hours=h)] for h in range(24)})) for d in DAYS})
        out[fold] = (a, day_role)
    return fh, out


def gap(a, b):
    x = np.sort(pd.to_datetime(a["utc"]).values)
    y = np.sort(pd.to_datetime(b["utc"]).values)
    d = np.abs(x[:, None] - y[None, :]).min()
    return pd.Timedelta(d).total_seconds() / 3600.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=RUN)
    args = ap.parse_args()
    out = args.run / "d1"
    out.mkdir(exist_ok=True)
    (out / "folds").mkdir(exist_ok=True)

    fh, roles = role_schedule()
    gap_rows, leak_rows = [], []
    for fold, (a, day_role) in roles.items():
        blocks = build_blocks(day_role)
        hours = {s: sorted([pd.Timestamp(x).strftime("%Y-%m-%dT%H:%M:%S")
                            for x in a.loc[a.role == s, "utc"]]) for s in ("train", "valid", "test")}
        excl = sorted([pd.Timestamp(x).strftime("%Y-%m-%dT%H:%M:%S") for x in a.loc[a.role == "excluded", "utc"]])
        counts = {s: int((a.role == s).sum()) for s in ROLES}
        assert sum(len(v) for v in hours.values()) + len(excl) == 744
        for b in blocks:
            sel = a[(a.utc >= pd.Timestamp(b["start"])) & (a.utc < pd.Timestamp(b["end"]) + pd.Timedelta(days=1))]
            assert len(sel) == b["n_hours"] and (sel.role == b["split"]).all()
        man = {
            "generated": "2026-12-30", "fold": fold,
            "method": "phase10 round2 D1: per-fold split rebuilt from 131 fold_hours.csv (coarse-weather-only)",
            "indicator_scheme": "myj",
            "ratios_target": None, "ratios_actual": ["train", "valid", "test"],
            "blocks": blocks, "hours": hours, "counts": counts,
            "excluded_hours": excl,
            "note": "No old 24-split normalisation is reused. UTC. valid 1-3 with boundary day removed; "
                    "train excludes days <=24h from valid/test.",
        }
        (out / "folds" / f"fold{fold}").mkdir(parents=True, exist_ok=True)
        (out / "folds" / f"fold{fold}" / "split.json").write_text(
            json.dumps(man, indent=2, ensure_ascii=False) + "\n")
        pd.DataFrame({"utc": excl}).to_csv(out / "folds" / f"fold{fold}" / "excluded_hours.csv", index=False)

        # time gaps between the three role groups
        tr, va, te = (a[a.role == s] for s in ("train", "valid", "test"))
        g = {"train-valid": gap(tr, va), "train-test": gap(tr, te), "valid-test": gap(va, te)}
        assert min(g.values()) > 24.0, (fold, g)
        gap_rows.append(dict(fold=fold, **g,
                             n_train=counts["train"], n_valid=counts["valid"],
                             n_test=counts["test"], n_excluded=counts["excluded"]))
        # no overlap in requested sets
        assert not (set(hours["train"]) & set(hours["valid"]))
        assert not (set(hours["train"]) & set(hours["test"]))
        assert not (set(hours["valid"]) & set(hours["test"]))
        leak_rows.append(dict(fold=fold, n_hours=744, n_used=counts["train"] + counts["valid"] + counts["test"],
                             n_excluded=counts["excluded"], capacity=1.0,
                             all_used_hours_accounted=True, min_gap_gt_24h=True))
    pd.DataFrame(gap_rows).to_csv(out / "time_gaps.csv", index=False)
    pd.DataFrame(leak_rows).to_csv(out / "leakage_checks.csv", index=False)

    # thresholds from d02 (primary diagnostic) and d01 (sensitivity), rebuilt per fold
    w = pd.read_csv(ROUND1 / "weather_hourly.csv", parse_dates=["utc"])
    thr, detail = [], []
    for fold, (a, day_role) in roles.items():
        m = a.set_index("utc").role
        bset = {}
        for b in build_blocks(day_role):
            for h in pd.date_range(pd.Timestamp(b["start"]), pd.Timestamp(b["end"]) + pd.Timedelta(hours=23),
                                   freq="h"):
                bset[h] = b["idx"]
        for source in ("d02_myj", "d01_myj"):
            z = w[w.source == source].sort_values("utc").reset_index(drop=True).copy()
            assert len(z) == 744
            z["role"] = [m[pd.Timestamp(x)] for x in z.utc]
            z["block_idx"] = [bset[pd.Timestamp(x)] for x in z.utc]
            R, why = [], []
            byt = z.set_index("utc")
            for t in z.utc:
                prev = t - pd.Timedelta(hours=3)
                if prev not in byt.index or byt.at[prev, "block_idx"] != byt.at[t, "block_idx"]:
                    R.append(np.nan); why.append("no_same_block_prev3h"); continue
                q = byt.loc[prev]; x = byt.loc[t]
                if not (np.isfinite(q.V100) and np.isfinite(x.V100)):
                    R.append(np.nan); why.append("missing"); continue
                if q.V100 < 2.0 or x.V100 < 2.0:
                    R.append(np.nan); why.append("weak_endpoint_lt2"); continue
                cr = q.u100 * x.v100 - q.v100 * x.u100
                dt = q.u100 * x.u100 + q.v100 * x.v100
                R.append(float(np.degrees(np.arctan2(abs(cr), dt)))); why.append("valid")
            z["R_fold"] = R
            z["invalid_reason_fold"] = why
            trv = z[(z.role == "train") & z.R_fold.notna()]
            th = float(np.percentile(trv.R_fold.to_numpy(), 75, method="linear"))
            z["threshold_fold"] = th
            z["group_fold"] = np.where(z.R_fold.isna(), "NA",
                                       np.where(z.R_fold.to_numpy() >= th, "high_turn", "usual"))
            z[["utc", "source", "role", "block_idx", "u100", "v100", "V100", "R_fold",
               "invalid_reason_fold", "threshold_fold", "group_fold"]].to_csv(
                out / f"fold{fold}_{source}_weather_R.csv", index=False)
            detail.append(dict(fold=fold, source=source, n=744,
                               n_valid_R=int(z.R_fold.notna().sum()),
                               n_weak=int((z.invalid_reason_fold == "weak_endpoint_lt2").sum()),
                               n_missing_block=int((z.invalid_reason_fold == "no_same_block_prev3h").sum()),
                               n_train_valid=len(trv), threshold_deg=th,
                               train_V100_median=float(z.loc[z.role == "train", "V100"].median()),
                               group_usual=int((z.group_fold == "usual").sum()),
                               group_high=int((z.group_fold == "high_turn").sum()),
                               group_NA=int((z.group_fold == "NA").sum())))
    pd.DataFrame(detail).to_csv(out / "thresholds.csv", index=False)

    # per-fold B1 bias from the frozen round-1 B1 training budget tables
    b1 = []
    for fold, (a, _) in roles.items():
        trset = set(a.loc[a.role == "train", "utc"].dt.strftime("%Y-%m-%dT%H:%M:%S"))
        for km, tag in ((9, "p3_arch_reg"), (27, "p4_27to1_reg")):
            d = pd.concat([
                pd.read_csv(ROUND1 / "B1/train" / f"budget_hourly_{tag}.csv"),
                pd.read_csv(args.run / "b0" / f"budget_hourly_{tag}.csv"),
            ], ignore_index=True).drop_duplicates(["utc", "agl_m"])
            d = d[d.utc.isin(trset)]
            assert d.utc.nunique() == len(trset), (fold, km, d.utc.nunique(), len(trset))
            g = d.groupby("agl_m").apply(
                lambda x: pd.Series(dict(n_hours=x.utc.nunique(), n=x.n.sum(),
                                         mu_u=(x.base_mean_err_u * x.n).sum() / x.n.sum(),
                                         mu_v=(x.base_mean_err_v * x.n).sum() / x.n.sum())),
                include_groups=False).reset_index()
            g.insert(0, "fold", fold); g.insert(1, "km", km)
            b1.append(g)
    b1 = pd.concat(b1, ignore_index=True)
    b1.to_csv(out / "fold_b1_bias.csv", index=False)

    # stable IDs for the 131 matching table; record control reuse weights
    mm = pd.read_csv(args.run / "feasibility/matches.csv")
    mm.insert(0, "match_id", [f"F{r.fold}_{r.source.split('_')[0]}_{r.scope}_{i:04d}"
                              for i, r in mm.iterrows()])
    mm["matched"] = mm.control.notna()
    cnt = mm[mm.matched].groupby(["source", "fold", "scope", "control"])["match_id"].transform("size")
    mm["control_weight"] = np.nan
    mm.loc[mm.matched, "control_weight"] = cnt.astype(float)
    mm.to_csv(out / "matches_with_ids.csv", index=False)

    # fold-hours copy with stable id as a standalone new list
    fh2 = fh.copy(); fh2.insert(0, "hour_id", [f"F{r.fold}_{r.source.split('_')[0]}_{i:04d}" for i, r in fh2.iterrows()])
    fh2.to_csv(out / "fold_hours.csv", index=False)

    # summary for the report and machine check
    s = dict(folds=4, hours=744,
             total_train_hours=int(fh[fh.role == "train"].shape[0]),
             total_test_hours=int(fh[fh.role == "test"].shape[0]),
             all_gaps_gt_24h=bool((pd.read_csv(out / "time_gaps.csv")[["train-valid", "train-test", "valid-test"]].values > 24).all()),
             thresholds=pd.DataFrame(detail).to_dict(orient="records"),
             b1_rows=int(len(b1)), match_rows=int(len(mm)),
             matched_rows=int(mm.matched.sum()),
             match_scope_counts=mm.groupby(["scope"]).size().to_dict())
    (out / "d1_preflight_summary.json").write_text(json.dumps(s, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(s, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
