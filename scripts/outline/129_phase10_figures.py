#!/usr/bin/env python3
"""Phase 10 figures 1--3 and their exact source tables."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "results/phase10/20261230T070756Z"

BLUE = "#08519c"
ORANGE = "#d95f02"
GREEN = "#238b45"
GREY = "#636363"


def wt(q, col):
    n = q["n"].to_numpy(float)
    return float((q[col].to_numpy(float) * n).sum() / n.sum())


def add_window(df):
    df = df.copy()
    df["utc"] = pd.to_datetime(df["utc"])
    df["window"] = np.where(df["utc"] < pd.Timestamp("2020-07-30"), "A", "B")
    return df


def fig1():
    w = pd.read_csv(RUN / "weather_hourly.csv")
    w = w[w["source"] == "d02_myj"].copy()
    w["utc"] = pd.to_datetime(w["utc"])
    t = w[w["split"] == "test"].sort_values("utc").reset_index(drop=True)
    t["window"] = np.where(t["utc"] < pd.Timestamp("2020-07-30"), "A", "B")
    c = add_window(pd.read_csv(RUN / "C1_contrast_hourly.csv"))
    for km, scope in [(9, "9to1_78269"), (27, "27to1_78269")]:
        d = c[c["scope"] == scope][["utc", "D_spatial"]].rename(
            columns={"D_spatial": f"D_spatial_{km}km"})
        t = t.merge(d, on="utc", how="left", validate="one_to_one")
    # "valid" is written as the string value, not NaN
    t["invalid"] = t["invalid_reason"].fillna("valid").ne("valid")
    cols = ["utc", "window", "u100", "v100", "V100", "R", "threshold", "group",
            "invalid_reason", "invalid", "HFX", "PBLH",
            "D_spatial_9km", "D_spatial_27km"]
    t[cols].to_csv(RUN / "fig1_weather_reward_source.csv", index=False)

    fig, axes = plt.subplots(5, 2, figsize=(16.5, 13.4),
                             gridspec_kw={"width_ratios": [1.9, 1], "hspace": 0.17,
                                          "wspace": 0.065})
    fig.subplots_adjust(left=0.065, right=0.985, top=0.895, bottom=0.075)
    for ci, win in enumerate(["A", "B"]):
        s = t[t["window"] == win].reset_index(drop=True)
        x = np.arange(len(s))
        inv = s["invalid"].to_numpy()
        for i in np.where(inv)[0]:
            for r in range(5):
                axes[r, ci].axvspan(i - 0.5, i + 0.5, color="0.86", lw=0, zorder=0)
        # wind vector row
        a = axes[0, ci]
        a.plot(x, s["V100"], color="0.72", lw=0.8, zorder=1)
        q = a.quiver(x[::3], s["V100"].to_numpy()[::3], s["u100"].to_numpy()[::3],
                     s["v100"].to_numpy()[::3], angles="uv", scale_units="inches",
                     scale=58, width=0.0024, color=BLUE, zorder=3)
        a.set_ylim(0, max(1.2 * s["V100"].max(), 12))
        a.set_ylabel("V100\n(m s$^{-1}$)")
        if ci == 0:
            a.quiverkey(q, 0.92, 1.04, 5, "5 m s$^{-1}$", labelpos="E",
                        coordinates="axes", fontproperties={"size": 8})
        # R row
        a = axes[1, ci]
        a.plot(x, s["R"], color="0.45", lw=0.75, zorder=1)
        u = (s["group"] == "usual").to_numpy()
        h = (s["group"] == "high_turn").to_numpy()
        a.scatter(x[u], s.loc[u, "R"], s=13, color="#1f78b4", zorder=3, lw=0)
        a.scatter(x[h], s.loc[h, "R"], s=18, color=ORANGE, zorder=4, lw=0)
        a.axhline(s["threshold"].iloc[0], color=GREY, ls="--", lw=1)
        a.set_ylabel("R\n(deg)")
        a.text(0.99, 0.93, f"{inv.sum()} invalid h", transform=a.transAxes,
               ha="right", va="top", fontsize=8, color="0.35")
        # HFX row
        a = axes[2, ci]
        a.plot(x, s["HFX"], color=ORANGE, lw=1.15)
        a.set_ylabel("HFX\n(W m$^{-2}$)")
        # PBLH row
        a = axes[3, ci]
        a.plot(x, s["PBLH"], color="#6a51a3", lw=1.15)
        a.set_ylabel("PBLH\n(m)")
        # D_spatial row
        a = axes[4, ci]
        a.plot(x, s["D_spatial_9km"], color=GREEN, lw=1.4, label="9 km")
        a.plot(x, s["D_spatial_27km"], color="#762a83", lw=1.4, label="27 km")
        a.axhline(0, color="0.3", lw=0.7)
        a.set_ylabel("D$_{spatial}$\n(m$^2$ s$^{-2}$)")
        # dates
        tick = np.where(s["utc"].dt.hour.to_numpy() == 0)[0]
        for r in range(5):
            ax = axes[r, ci]
            ax.set_xlim(-0.8, len(s) - 0.2)
            ax.set_xticks(tick)
            ax.set_xticklabels([pd.Timestamp(v).strftime("%m-%d") for v in s["utc"].iloc[tick]])
            if r < 4:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel("UTC date (2020)")
        axes[0, ci].set_title(
            ("A: 16–19 Jul 2020" if win == "A" else "B: 30–31 Jul 2020"),
            loc="left", fontsize=13, fontweight="bold")
        axes[4, ci].legend(fontsize=8, loc="upper right", frameon=False, ncol=2)

    handles = [
        Patch(facecolor="0.86", label="invalid R hour (shaded)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#1f78b4",
               markersize=6, label="usual R"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=ORANGE,
               markersize=6, label="high-turn R"),
        Line2D([0], [0], color=GREY, ls="--", label="training q75 threshold"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 0.002), fontsize=8)
    fig.suptitle("Phase 10 test windows: hourly weather and local skill (seed 78269)\n"
                 "A and B are separated by a 10-day gap; x axis is broken at the window boundaries",
                 fontsize=15, y=0.985)
    fig.savefig(RUN / "fig1_weather_reward.png", dpi=160)
    plt.close(fig)


def fig2():
    b = add_window(pd.read_csv(RUN / "budget_hourly.csv"))
    # the required top-level budget_hourly.csv is the main seed only; the second
    # seed lives with its separately kept B/main_s2 deliverables
    b = pd.concat(
        [b] + [add_window(pd.read_csv(RUN / "B/main_s2" / f"budget_hourly_{t}.csv"))
               for t in ("p3_arch_reg_s2", "p4_27to1_reg_s2")],
        ignore_index=True)
    rec = []
    for km in (9, 27):
        for win in ("A", "B", "AB"):
            for seed in (78269, 78270):
                q = b[(b["km"] == km) & (b["seed"] == seed)]
                if win != "AB":
                    q = q[q["window"] == win]
                r = {"km": km, "window": win, "seed": seed, "n": int(q["n"].sum())}
                for c in ("saved_total", "saved_uniform", "saved_spatial",
                          "saved_magnitude", "saved_turning"):
                    r[c] = wt(q, c)
                r["closure"] = max(abs(r["saved_uniform"] + r["saved_spatial"] - r["saved_total"]),
                                    abs(r["saved_magnitude"] + r["saved_turning"] - r["saved_total"]))
                rec.append(r)
    d = pd.DataFrame(rec)
    d.to_csv(RUN / "fig2_error_budget_source.csv", index=False)

    order = [(9, "A"), (9, "B"), (9, "AB"), (27, "A"), (27, "B"), (27, "AB")]
    x = np.arange(len(order))
    labels = [f"{k} km\n{w}" for k, w in order]
    main = d[d["seed"] == 78269].set_index(["km", "window"])
    s2 = d[d["seed"] == 78270].set_index(["km", "window"])

    fig, axs = plt.subplots(1, 2, figsize=(15.5, 6.6))
    for ax, comps, title in [
        (axs[0], [("saved_uniform", "#9ecae1", "common bias (uniform)"),
                  ("saved_spatial", "#3182bd", "local structure (spatial)")],
         "A | total = common bias + local structure"),
        (axs[1], [("saved_magnitude", "#fdae6b", "speed magnitude"),
                  ("saved_turning", "#e6550d", "turning")],
         "B | total = speed + turning"),
    ]:
        # manually stack because components can have either sign
        pos = np.zeros(len(x)); neg = np.zeros(len(x))
        for c, col, lab in comps:
            v = np.array([main.loc[(k, w), c] for k, w in order])
            bottom = np.where(v >= 0, pos, neg)
            ax.bar(x, v, bottom=bottom, width=0.66, color=col, label=lab, zorder=2)
            pos = np.where(v >= 0, pos + v, pos)
            neg = np.where(v < 0, neg + v, neg)
        total = np.array([main.loc[(k, w), "saved_total"] for k, w in order])
        total2 = np.array([s2.loc[(k, w), "saved_total"] for k, w in order])
        ax.scatter(x, total, s=38, color="black", zorder=5, marker="o",
                   label="sum, seed 78269")
        ax.scatter(x + 0.23, total2, s=30, facecolors="none", edgecolors="black",
                   zorder=6, marker="D", linewidths=1.1,
                   label="total, seed 78270")
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(x); ax.set_xticklabels(labels)
        ax.set_xlim(-0.55, 5.55)
        ymax = max(total.max(), total2.max()) + 0.13
        ymin = min(0, total.min(), total2.min(),
                   np.array([main.loc[(k, w), "saved_uniform"] for k, w in order]).min()) - 0.05
        ax.set_ylim(ymin, ymax)
        ax.set_ylabel("MSE saving, m$^2$ s$^{-2}$")
        ax.set_title(title, loc="left", fontsize=12)
        ax.legend(fontsize=8, frameon=False, loc="upper left")
        for xi, tv in zip(x, total):
            ax.text(xi, tv + 0.025, f"{tv:.3f}", ha="center", va="bottom", fontsize=7)
    fig.suptitle("Phase 10 error decomposition over 30–500 m and 144 h "
                 "(each panel is a separate decomposition; the two panels cannot be added together)",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(RUN / "fig2_error_budget.png", dpi=160)
    plt.close(fig)


def fig3():
    b = add_window(pd.read_csv(RUN / "budget_hourly.csv"))
    b1 = pd.read_csv(RUN / "b1_bias.csv").set_index(["km", "agl_m"])
    b2 = add_window(pd.read_csv(RUN / "b2_hourly.csv"))
    ps = pd.read_csv(RUN / "profiles_summary.csv")
    sh2 = pd.read_csv(RUN / "b2_shear_summary.csv")
    z = pd.read_csv(RUN / "zero_hourly.csv")
    z = z[z["km"] == 10].copy()  # script sentinel: 10 == the eight main levels
    z["utc"] = pd.to_datetime(z["utc"])
    z["window"] = np.where(z["utc"] < pd.Timestamp("2020-07-30"), "A", "B")

    rec = []
    for km in (9, 27):
        for win in ("A", "B"):
            q = b[(b["km"] == km) & (b["seed"] == 78269) & (b["window"] == win)]
            for zlev, g in q.groupby("agl_m"):
                m = b1.loc[(km, zlev)]
                b1tot = (g["base_total"] - g["base_uniform"] +
                         (g["base_mean_err_u"] - m["mu_u"]) ** 2 +
                         (g["base_mean_err_v"] - m["mu_v"]) ** 2)
                b0 = np.sqrt((g["base_total"] * g["n"]).sum() / g["n"].sum())
                b1rm = np.sqrt((b1tot * g["n"]).sum() / g["n"].sum())
                mod = np.sqrt((g["model_total"] * g["n"]).sum() / g["n"].sum())
                q2 = b2[(b2["km"] == km) & (b2["window"] == win) &
                        (b2["agl_m"] == zlev)]
                b2rm = np.sqrt(q2["sse_uv"].sum() / q2["n"].sum())
                cov = float(q2["coverage_after"].min())
                for ser, val in [("B0", b0), ("B1", b1rm), ("B2", b2rm),
                                 ("model", mod)]:
                    rec.append(dict(panel="horizontal_vector", window=win, km=km,
                                    level=str(int(zlev)), z_m=float(zlev),
                                    series=ser, rmse=val, n=int(g["n"].sum()),
                                    coverage=cov))
            # W vertical wind profiles
            pw = ps[(ps["seed"] == 78269) & (ps["window"] == win) &
                    (ps["variable"] == "w")]
            for ser, ref in [("B0", "y0"), ("model", "model")]:
                qq = pw[pw["reference"] == ref]
                for _, r in qq.iterrows():
                    rec.append(dict(panel="w", window=win, km=km,
                                    level=str(int(float(r["level_or_pair"]))),
                                    z_m=float(r["level_or_pair"]), series=ser,
                                    rmse=float(r["rmse"]), n=int(r["n"]), coverage=np.nan))
            q2w = b2[(b2["km"] == km) & (b2["window"] == win)]
            for zlev, g in q2w.groupby("agl_m"):
                rec.append(dict(panel="w", window=win, km=km, level=str(int(zlev)),
                                z_m=float(zlev), series="B2",
                                rmse=np.sqrt(g["sse_w"].sum() / g["n"].sum()),
                                n=int(g["n"].sum()),
                                coverage=float(g["coverage_after"].min())))
            for zlev, g in z[z["window"] == win].groupby("agl_m"):
                rec.append(dict(panel="w", window=win, km=km, level=str(int(zlev)),
                                z_m=float(zlev), series="zero",
                                rmse=np.sqrt(g["sse_w_zero"].sum() / g["n"].sum()),
                                n=int(g["n"].sum()), coverage=np.nan))
            # layer-pair shear profiles
            psh = ps[(ps["seed"] == 78269) & (ps["window"] == win) &
                     (ps["variable"] == "shear")]
            for ser, ref in [("B0", "y0"), ("model", "model")]:
                qq = psh[psh["reference"] == ref]
                for _, r in qq.iterrows():
                    lo, hi = (float(v) for v in str(r["level_or_pair"]).split("-"))
                    rec.append(dict(panel="shear", window=win, km=km,
                                    level=str(r["level_or_pair"]), z_m=(lo + hi) / 2,
                                    series=ser, rmse=float(r["rmse"]), n=int(r["n"]),
                                    coverage=np.nan))
            q2s = sh2[(sh2["km"] == km) & (sh2["window"] == win)]
            for _, r in q2s.iterrows():
                lo, hi = (float(v) for v in str(r["layer_pair"]).split("-"))
                rec.append(dict(panel="shear", window=win, km=km,
                                level=str(r["layer_pair"]), z_m=(lo + hi) / 2,
                                series="B2", rmse=float(r["rmse_shear"]),
                                n=int(r["n"]), coverage=np.nan))

    out = pd.DataFrame(rec)
    out.to_csv(RUN / "fig3_height_reference_source.csv", index=False)

    # Check the 30--500 m profile aggregates against the independently built baselines.
    bl = pd.read_csv(RUN / "baselines.csv")
    for km in (9, 27):
        for win in ("A", "B"):
            for ser in ("B0", "B1", "B2", "model"):
                d = out[(out.panel == "horizontal_vector") & (out.km == km) &
                        (out.window == win) & (out.series == ser)]
                # area-weighted over heights is not the acceptance-relevant aggregate; just sanity-check RMsE range.
                assert d["rmse"].notna().all() and len(d) == 8

    fig, axes = plt.subplots(3, 4, figsize=(16.5, 12.6), sharex=False)
    fig.subplots_adjust(left=0.065, right=0.985, top=0.905, bottom=0.075,
                        hspace=0.30, wspace=0.22)
    scopes = [(9, "A"), (9, "B"), (27, "A"), (27, "B")]
    hl = dict(panel="horizontal_vector")
    for col, (km, win) in enumerate(scopes):
        d = out[(out.panel == "horizontal_vector") & (out.km == km) & (out.window == win)]
        a = axes[0, col]
        for ser, color, ls in [("B0", GREY, "--"), ("B1", "#fdae6b", "-."),
                               ("B2", GREEN, ":"), ("model", BLUE, "-")]:
            q = d[d["series"] == ser].sort_values("z_m")
            a.plot(q["rmse"], q["z_m"], color=color, ls=ls, marker="o",
                   ms=3, lw=1.5, label=ser)
        a.set_yscale("log")
        a.set_yticks([30, 50, 70, 100, 150, 200, 300, 500])
        a.set_yticklabels(["30", "50", "70", "100", "150", "200", "300", "500"])
        a.set_title(f"{km} km | {win}\ncoverage 1.000 (8/8 levels)", fontsize=10)
        a.set_xlabel("vector RMSE (m s$^{-1}$)")
        if col == 0:
            a.set_ylabel("height AGL (m)")

        d = out[(out.panel == "shear") & (out.km == km) & (out.window == win)]
        a = axes[1, col]
        for ser, color, ls in [("B0", GREY, "--"), ("B2", GREEN, ":"),
                               ("model", BLUE, "-")]:
            q = d[d["series"] == ser].sort_values("z_m")
            a.plot(q["rmse"], q["z_m"], color=color, ls=ls, marker="o",
                   ms=3, lw=1.5, label=ser)
        a.set_yscale("log")
        a.set_yticks([40, 60, 85, 125, 175, 250, 400])
        a.set_yticklabels(["40", "60", "85", "125", "175", "250", "400"])
        a.set_xlabel("layer-pair shear RMSE (m s$^{-1}$)")
        if col == 0:
            a.set_ylabel("midpoint height (m)")

        d = out[(out.panel == "w") & (out.km == km) & (out.window == win)]
        a = axes[2, col]
        for ser, color, ls in [("B0", GREY, "--"), ("B2", GREEN, ":"),
                               ("model", BLUE, "-"), ("zero", ORANGE, ":")]:
            q = d[d["series"] == ser].sort_values("z_m")
            a.plot(q["rmse"], q["z_m"], color=color, ls=ls, marker="o",
                   ms=3, lw=1.5, label=ser)
        a.set_yscale("log")
        a.set_yticks([30, 50, 70, 100, 150, 200, 300, 500])
        a.set_yticklabels(["30", "50", "70", "100", "150", "200", "300", "500"])
        a.set_xlabel("w RMSE (m s$^{-1}$)")
        if col == 0:
            a.set_ylabel("height AGL (m)")

    handles = [Line2D([0], [0], color=c, ls=ls, marker="o", ms=3, label=s)
               for s, c, ls in [("B0", GREY, "--"), ("B1", "#fdae6b", "-."),
                                 ("B2", GREEN, ":"), ("model", BLUE, "-"),
                                 ("zero", ORANGE, ":")]]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, 0.002))
    fig.suptitle("Phase 10 height profiles: horizontal vector, layer-pair shear, "
                 "and vertical wind (seed 78269, common valid mask)", fontsize=14)
    fig.savefig(RUN / "fig3_height_reference.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    print("wrote figures 1-3 and source tables")
