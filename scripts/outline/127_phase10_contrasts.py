#!/usr/bin/env python3
"""Phase 10 C1: pre-registered turn contrast on the frozen weather labels.

Primary: 27->1, seed 78269, 30-500 m, all domain.  Window A and B separately.
9->1 and the other seed are direction checks only.  No p-values.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "results/phase10/20261230T070756Z"
W = pd.read_csv(RUN / "weather_hourly.csv")
W["utc"] = pd.to_datetime(W["utc"])
W["date"] = W["utc"].dt.date

SCOPES = [
    dict(scope="27to1_78269", km=27, seed=78269, role="primary",
         path=RUN / "B/main/budget_hourly_p4_27to1_reg.csv"),
    dict(scope="9to1_78269", km=9, seed=78269, role="direction",
         path=RUN / "B/main/budget_hourly_p3_arch_reg.csv"),
    dict(scope="27to1_78270", km=27, seed=78270, role="direction",
         path=RUN / "B/main_s2/budget_hourly_p4_27to1_reg_s2.csv"),
    dict(scope="9to1_78270", km=9, seed=78270, role="direction",
         path=RUN / "B/main_s2/budget_hourly_p3_arch_reg_s2.csv"),
]


def window_of(t):
    return "A" if t < pd.Timestamp("2020-07-20") else "B"


def weighted_hour(df):
    """Pool the eight levels by grid-point count, then average hours equally."""
    g = df.groupby("utc", sort=True)
    n = g["n"].sum()
    out = pd.DataFrame(index=g.size().index)
    # vectorised weighted means (n equal in this run, kept explicit)
    d = df.assign(_n=df["n"], _sn=df["saved_spatial"] * df["n"])
    sums = d.groupby("utc")["_sn"].sum()
    out["D_spatial"] = sums / n
    out["saved_spatial"] = out["D_spatial"]
    for col in ["saved_total", "saved_magnitude", "saved_turning",
                "base_total", "model_total", "base_spatial", "model_spatial"]:
        if col == "saved_spatial":
            continue
        z = df.assign(_x=df[col] * df["n"]).groupby("utc")["_x"].sum() / n
        out[col] = z
    out["n"] = n
    out = out.reset_index()
    out["window"] = out["utc"].map(window_of)
    return out


def lodo(hourly, group_col="group", value_col="D_spatial"):
    """Leave-one-date-out range of mean(usual) - mean(high_turn)."""
    vals = []
    for d in sorted(hourly["date"].unique()):
        h = hourly[hourly["date"] != d]
        a = h.loc[h[group_col] == "usual", value_col]
        b = h.loc[h[group_col] == "high_turn", value_col]
        if len(a) and len(b):
            vals.append(float(a.mean() - b.mean()))
    return (min(vals), max(vals), len(vals), len(hourly["date"].unique())) if vals else (np.nan, np.nan, 0, len(hourly["date"].unique()))


def main():
    hourly_parts = []
    contrast_rows = []
    w02 = W[W["source"] == "d02_myj"].copy()
    w02["utc"] = pd.to_datetime(w02["utc"])
    w02 = w02.set_index("utc")
    for s in SCOPES:
        b = pd.read_csv(s["path"])
        b["utc"] = pd.to_datetime(b["utc"])
        assert set(b["km"].unique()) == {s["km"]}
        assert set(b["seed"].unique()) == {s["seed"]}
        assert (b.groupby("utc").size() == 8).all()
        assert set(b["agl_m"].unique()) == {30., 50., 70., 100., 150., 200., 300., 500.}
        b = b[b["region"] == "all"].copy()
        h = weighted_hour(b)
        h = h.merge(w02[["group", "R", "V100", "speed_mean", "shear", "PBLH", "HFX",
                          "coszen_mean", "daynight", "threshold", "invalid_reason",
                          "split", "date"]],
                    left_on="utc", right_index=True, how="left")
        assert h["group"].notna().sum() == h["R"].notna().sum()
        h["scope"] = s["scope"]; h["km"] = s["km"]; h["seed"] = s["seed"]; h["role"] = s["role"]
        hourly_parts.append(h)
        hv = h[h["group"].isin(["usual", "high_turn"])].copy()
        for w in ["A", "B"]:
            x = hv[hv.window == w]
            a = x[x.group == "usual"]["D_spatial"]
            bb = x[x.group == "high_turn"]["D_spatial"]
            lmin, lmax, nl, nd = lodo(x)
            contrast_rows.append(dict(
                analysis_scope=s["scope"], window=w, role=s["role"], km=s["km"], seed=s["seed"],
                n_valid=len(x), n_usual=len(a), n_high_turn=len(bb),
                mean_Dspatial_usual=float(a.mean()) if len(a) else np.nan,
                mean_Dspatial_high_turn=float(bb.mean()) if len(bb) else np.nan,
                delta=float(a.mean() - bb.mean()) if len(a) and len(bb) else np.nan,
                mean_Dspatial_all_valid=float(x.D_spatial.mean()) if len(x) else np.nan,
                lodo_min=lmin, lodo_max=lmax, n_lodo_estimable=nl, n_days=nd,
                identifiable=("both_groups" if len(a) and len(bb) else "single_group_or_empty"),
                baseline_mse_usual=float(x[x.group == "usual"].base_total.mean()) if len(a) else np.nan,
                model_mse_usual=float(x[x.group == "usual"].model_total.mean()) if len(a) else np.nan,
                baseline_mse_high_turn=float(x[x.group == "high_turn"].base_total.mean()) if len(bb) else np.nan,
                model_mse_high_turn=float(x[x.group == "high_turn"].model_total.mean()) if len(bb) else np.nan,
            ))
    hourly = pd.concat(hourly_parts, ignore_index=True)
    hourly.to_csv(RUN / "C1_contrast_hourly.csv", index=False)
    c = pd.DataFrame(contrast_rows)
    c.to_csv(RUN / "contrasts.csv", index=False)
    print("\nCONTRASTS\n", c[["analysis_scope", "window", "n_valid", "n_usual", "n_high_turn",
                               "mean_Dspatial_usual", "mean_Dspatial_high_turn", "delta",
                               "lodo_min", "lodo_max", "n_lodo_estimable"]].to_string(index=False))
    print("day counts by group:\n", hourly[hourly.group.isin(["usual", "high_turn"])]
          .groupby(["scope", "window", "group", "date"]).size().unstack().to_string())

    # Confound diagnostic: wind-speed bin x day/night, primary only.
    tr = W[(W.source == "d02_myj") & (W.split == "train")]
    med = float(tr["V100"].median())
    W["windbin"] = np.where(W["V100"] >= med, "high_wind", "low_wind")
    hourly["windbin"] = hourly["utc"].map(
        W.loc[W.source == "d02_myj"].set_index("utc")["windbin"])
    cells = []
    for w in ["A", "B"]:
        x = hourly[(hourly.scope == "27to1_78269") & (hourly.window == w) &
                   hourly.group.isin(["usual", "high_turn"])].copy()
        N = len(x)
        for wb in ["low_wind", "high_wind"]:
            for dn in ["day", "night"]:
                z = x[(x.windbin == wb) & (x.daynight == dn)]
                nu = int((z.group == "usual").sum()); nh = int((z.group == "high_turn").sum())
                retained = nu > 0 and nh > 0
                dd = float(z[z.group == "usual"].D_spatial.mean() - z[z.group == "high_turn"].D_spatial.mean()) if retained else np.nan
                cells.append(dict(window=w, windbin=wb, daynight=dn, n=len(z), n_usual=nu,
                                  n_high_turn=nh, n_days=int(z.date.nunique()),
                                  share_of_valid=(len(z) / N if N else np.nan),
                                  retained=bool(retained), delta_cell=dd))
    cells = pd.DataFrame(cells)
    cells.to_csv(RUN / "C1_confound_cells.csv", index=False)
    conf = []
    for w in ["A", "B"]:
        z = cells[cells.window == w]
        r = z[z.retained]
        sup = float(r.share_of_valid.sum())
        adj = (float((r.delta_cell * r.share_of_valid).sum() / sup) if sup > 0 else np.nan)
        miss = "|".join((z.loc[~z.retained, "windbin"] + "_" + z.loc[~z.retained, "daynight"]).tolist())
        conf.append(dict(window=w, n_valid=int(c.loc[(c.window == w) & (c.analysis_scope == "27to1_78269"), "n_valid"].iloc[0]),
                         n_cells=4, retained_cells=int(len(r)), support_share=sup,
                         missing_cells=miss, adjusted_delta=adj,
                         n_days=int(hourly[(hourly.scope == "27to1_78269") & (hourly.window == w)].date.nunique())))
    conf = pd.DataFrame(conf)
    conf.to_csv(RUN / "C1_confound_summary.csv", index=False)
    print("\nCONFOUND\n", conf.to_string(index=False))
    print(cells.to_string(index=False))
    c["adjusted_delta"] = np.nan
    c["support_share"] = np.nan
    c["missing_cells"] = ""
    mm = c.analysis_scope == "27to1_78269"
    cc = conf.set_index("window")
    c.loc[mm, "adjusted_delta"] = c.loc[mm, "window"].map(cc["adjusted_delta"])
    c.loc[mm, "support_share"] = c.loc[mm, "window"].map(cc["support_share"])
    c.loc[mm, "missing_cells"] = c.loc[mm, "window"].map(cc["missing_cells"])
    c.to_csv(RUN / "contrasts.csv", index=False)

    # Weather distribution summaries on the valid-R subset, per source.
    metrics = {"R_deg": "R", "wind_speed_ms": "speed_mean", "shear_s-1": "shear", "V100_vec_ms": "V100"}
    dist = []
    for source in ["d02_myj", "d01_myj"]:
        z = W[W.source == source].copy()
    for source in ["d02_myj", "d01_myj"]:
        z = W[W.source == source].copy()
        z["seg"] = z.split
        z.loc[(z.split == "test") & (z.utc < pd.Timestamp("2020-07-20")), "seg"] = "test_A"
        z.loc[(z.split == "test") & (z.utc >= pd.Timestamp("2020-07-20")), "seg"] = "test_B"
        for seg in ["train", "valid", "test_A", "test_B"]:
            q = z[(z.seg == seg) & z.R.notna()]
            if not len(q): continue
            for mn, col in metrics.items():
                x = q[col].dropna().to_numpy()
                trx = z[(z.seg == "train") & z.R.notna()][col].dropna().to_numpy()
                qs = np.percentile(trx, [5, 25, 50, 75, 95])
                outfrac = float(np.mean((x < qs[0]) | (x > qs[4])))
                dist.append(dict(source=source, segment=seg, metric=mn, n=len(x),
                                 q05=qs[0], q25=qs[1], q50=qs[2], q75=qs[3], q95=qs[4],
                                 frac_outside_train_5_95=outfrac))
    dist = pd.DataFrame(dist)
    dist.to_csv(RUN / "C1_weather_distribution.csv", index=False)
    print("\nDIST\n", dist.to_string(index=False))

    # d01 versus d02 label agreement.
    a = W[W.source == "d02_myj"].set_index("utc")
    b = W[W.source == "d01_myj"].set_index("utc")
    j = a[["group", "split", "R"]].join(b[["group", "R"]], lsuffix="_d02", rsuffix="_d01")
    j["window"] = np.where(j.index < pd.Timestamp("2020-07-20"), "A", "B")
    agree = []
    for w in ["A", "B"]:
        z = j[(j.split == "test") & (j.window == w)]
        v = z[(z.group_d02.isin(["usual", "high_turn"])) & (z.group_d01.isin(["usual", "high_turn"]))]
        agree.append(dict(window=w, n=len(v), agree=int((v.group_d02 == v.group_d01).sum()),
                          disagree=int((v.group_d02 != v.group_d01).sum())))
    agree = pd.DataFrame(agree); agree.to_csv(RUN / "C1_weather_source_agreement.csv", index=False)
    print("\nAGREE\n", agree.to_string(index=False), "\n", pd.crosstab(j.group_d02, j.group_d01).to_string())
    json.dump(dict(threshold_d02=float(W[W.source == "d02_myj"].threshold.iloc[0]),
                   threshold_d01=float(W[W.source == "d01_myj"].threshold.iloc[0]),
                   wind_median_train_d02=med,
                   note="C1 contrasts are descriptive; no independent-process p-values"),
              open(RUN / "C1_notes.json", "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
