#!/usr/bin/env python3
"""Round-3 figures.  Reads only aggregated tables already in the run directory."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "results/phase10/round3_20261231T115816Z"
RES = RUN / "results"
OUT = RUN / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.size": 10, "axes.titlesize": 11})

fm = pd.read_csv(RES / "fold_metrics.csv")
f = fm[fm.scope == "fold"].sort_values("fold").reset_index(drop=True)
assert len(f) == 4
i5 = pd.read_csv(RES / "interior5_metrics.csv")
i5 = i5[i5.scope == "fold"].sort_values("fold").reset_index(drop=True)
tm = pd.read_csv(RES / "tenm_metrics.csv").sort_values("fold").reset_index(drop=True)


def cols(df, keep, prefix):
    return df[keep + ["fold"]].set_index("fold").add_prefix(prefix)


s1 = cols(
    f,
    ["G_pct", "D", "D_uniform", "D_spatial", "D_speed", "D_turning"],
    "full_",
).join(
    cols(i5, ["G_pct", "D_spatial"], "interior5_")
).join(cols(tm, ["G_pct"], "tenm_"))
s1 = s1.join(f.set_index("fold")[["rmse_b0", "rmse_model"]])
s1.reset_index().to_csv(OUT / "fig1_fold_skill_source.csv", index=False)

# --- fig 1 -----------------------------------------------------------------
fig, axs = plt.subplots(2, 2, figsize=(15.5, 10.5), constrained_layout=True)
ax = axs[0, 0]
x = np.arange(4)
w = 0.36
ax.bar(x - w / 2, f.rmse_b0, w, label="B0 interpolation", color="#9a9a9a")
ax.bar(x + w / 2, f.rmse_model, w, label="model", color="#2c6e9b")
for i in range(4):
    ax.text(i, f.rmse_b0.max() * 1.08, f"G={f.G_pct[i]:.1f}%", ha="center", fontsize=10)
ax.set_xticks(x, [f"fold {k}" for k in f.fold])
ax.set_ylim(0, f.rmse_b0.max() * 1.18)
ax.set_ylabel("vector RMSE (m s$^{-1}$)")
ax.set_title("a | 27 to 1 km, all 168 test h (30-500 m, 8 levels)")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)

for ax, left, right, title in (
    (axs[0, 1], "D_uniform", "D_spatial", "b | MSE saving = common bias + local structure"),
    (axs[1, 0], "D_speed", "D_turning", "c | MSE saving = speed magnitude + turning"),
):
    ax.bar(x, f[left], 0.62, label=left.replace("D_", ""), color="#a6c9dc")
    ax.bar(x, f[right], 0.62, bottom=f[left], label=right.replace("D_", ""), color="#e28a43")
    for i in range(4):
        ax.text(i, f[left][i] + f[right][i] + 0.02, f"D={f.D[i]:.3f}", ha="center", fontsize=9)
    ax.set_xticks(x, [f"fold {k}" for k in f.fold])
    ax.set_ylabel("MSE saving (m$^2$ s$^{-2}$)")
    ax.set_title(title)
    ax.legend(frameon=False)

ax = axs[1, 1]
w = 0.26
ax.bar(x - w, s1["full_G_pct"], w, label="full 30-500 m (primary)", color="#2c6e9b")
ax.bar(x, s1["interior5_G_pct"], w, label="interior 30-500 m", color="#7fb3c7")
ax.bar(x + w, s1["tenm_G_pct"], w, label="10 m only (separate)", color="#d8a65c")
ax.set_xticks(x, [f"fold {k}" for k in f.fold])
ax.set_ylabel("gain over interpolation (%)")
ax.set_title("d | fold skill and the two supplementary slices")
ax.legend(frameon=False, fontsize=8, ncol=1, loc="upper right")
fig.suptitle(
    "Phase 10 round 3: 27 to 1 km, four day-blocked folds, seed 78269 (same month, internal check)",
    fontsize=13,
)
fig.savefig(OUT / "fig1_fold_skill.png", dpi=170)
plt.close(fig)

# --- fig 2 -----------------------------------------------------------------
t = pd.read_csv(RES / "turn.csv")
d2 = t[t.label_source == "d02_myj"].sort_values("fold").reset_index(drop=True)
d1 = t[t.label_source == "d01_myj"].sort_values("fold").reset_index(drop=True)
ts = pd.read_csv(RES / "turn_summary.csv")
fig = plt.figure(figsize=(16, 5.8), constrained_layout=True)
gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1, 1])
ax = fig.add_subplot(gs[0, 0])
col = ["#2c6e9b" if v >= 0 else "#c44e52" for v in d2.delta]
ax.bar(d2.fold, d2.delta, color=col, width=0.62)
ax.errorbar(
    d2.fold, d2.delta,
    yerr=[d2.delta - d2.lodo_min, d2.lodo_max - d2.delta],
    fmt="none", ecolor="black", capsize=3,
)
ax.axhline(0, color="black", lw=0.8)
ax.axhline(ts.loc[(ts.label_source == "d02_myj") & (ts.summary == "fold_equal_weight"), "mean_delta"].iloc[0],
           color="gray", ls="--", lw=1)
top = max(d2.lodo_max.max(), 0) + 0.10
for i in range(4):
    ax.text(i, top, f"{d2.n_high_turn[i]}/{d2.n_valid[i]}", ha="center", va="bottom", fontsize=9)
ax.set_ylim(d2.lodo_min.min() - 0.05, top + 0.05)
ax.set_xticks(d2.fold, [f"fold {k}" for k in d2.fold])
ax.set_ylabel(r"$\Delta = \overline{D}_{spatial,usual} - \overline{D}_{spatial,high}$ (m$^2$ s$^{-2}$)")
ax.set_title("a | D02: high-turn minus usual (labels: high/n)")

ax = fig.add_subplot(gs[0, 1])
ax.bar(d2.fold - 0.18, d2.base_rmse_usual, 0.36, label="usual", color="#7fb3c7")
ax.bar(d2.fold + 0.18, d2.base_rmse_high_turn, 0.36, label="high-turn", color="#c44e52")
ax.set_xticks(d2.fold, [f"fold {k}" for k in d2.fold])
ax.set_ylabel("B0 vector RMSE (m s$^{-1}$)")
ax.set_title("b | Are high-turn hours harder for B0?")
ax.legend(frameon=False)

ax = fig.add_subplot(gs[0, 2])
for i, src in enumerate(["d02_myj", "d01_myj"]):
    row = ts[(ts.label_source == src) & (ts.summary == "fold_equal_weight")].iloc[0]
    ax.bar(i, row.mean_delta, 0.55, color=["#2c6e9b", "#777777"][i])
    ax.errorbar(i, row.mean_delta,
                yerr=[[row.mean_delta - row.loo_fold_min], [row.loo_fold_max - row.mean_delta]],
                fmt="none", ecolor="black", capsize=3)
pool = ts[(ts.label_source == "d02_myj") & (ts.summary == "pooled_hours_diagnostic_only")].iloc[0]
ax.bar(2, pool.mean_delta, 0.55, color="#d8a65c", hatch="//")
ax.axhline(0, color="black", lw=0.8)
ax.set_xticks([0, 1, 2], ["D02 folds", "D01 folds", "D02 pooled\n(diagnostic)"])
ax.set_ylabel("mean delta (m$^2$ s$^{-2}$)")
ax.set_title("c | fold-equal contrast and leave-one-fold range")
fig.suptitle("Phase 10 round 3: high-turn contrast does not show a consistent negative effect", fontsize=13)
fig.savefig(OUT / "fig2_turn_contrast.png", dpi=170)
plt.close(fig)
pd.concat(
    [t.assign(table="turn"), ts.assign(subset=ts.label_source, table="turn_summary")],
    ignore_index=True,
).to_csv(OUT / "fig2_turn_source.csv", index=False)

# --- fig 3 -----------------------------------------------------------------
s = pd.read_csv(RES / "shear.csv")
sw = pd.read_csv(RES / "shear_worse_counts.csv")
sf = s[s.scope == "fold"]
bands = ["30-100", "100-500", "30-500"]
fig = plt.figure(figsize=(16, 5.4), constrained_layout=True)
gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1, 1])
ax = fig.add_subplot(gs[0, 0])
w = 0.26
cols3 = ["#7fb3c7", "#e28a43", "#2c6e9b"]
for j, band in enumerate(bands):
    v = sf[sf.band == band].sort_values("fold").shear_gain_pct.values
    ax.bar(np.arange(4) + (j - 1) * w, v, w, label=band + " m", color=cols3[j])
ax.set_xticks(np.arange(4), [f"fold {i}" for i in [1, 2, 3, 4]])
ax.set_ylabel("shear gain over B0 (%)")
ax.set_title("a | shear skill gain (pairwise gradient)")
ax.legend(frameon=False, fontsize=8)

ax = fig.add_subplot(gs[0, 1])
agg = sw[sw.scope == "fold"].groupby("fold")[["n_both_improve", "n_shear_worsens"]].sum()
ax.bar(agg.index, agg.n_both_improve, color="#cbdce6", label="both levels improve")
ax.bar(agg.index, agg.n_shear_worsens, bottom=agg.n_both_improve, color="#c44e52",
       label="and shear worsens")
for i in agg.index:
    ax.text(i, agg.n_both_improve[i] + agg.n_shear_worsens[i] + 18,
            f"{100 * agg.n_shear_worsens[i] / agg.n_both_improve[i]:.1f}%", ha="center", fontsize=9)
ax.set_xticks(agg.index, [f"fold {i}" for i in agg.index])
ax.set_ylabel("hour × level pairs")
ax.set_title("b | both levels improve, but the pair gradient can worsen")
ax.legend(frameon=False, fontsize=8)

ax = fig.add_subplot(gs[0, 2])
for band, c in [("30-500", "#2c6e9b"), ("300-500", "#c44e52")]:
    v = sf[sf["band"].eq(band) | sf["pair"].eq(band)].sort_values("fold").error_cosine.values
    ax.plot(range(1, 5), v, "o-", label=band + " m", color=c)
ax.set_xticks([1, 2, 3, 4], [f"fold {i}" for i in [1, 2, 3, 4]])
ax.set_ylim(0.3, 1.02)
ax.axhline(1, color="black", lw=0.8, ls="--")
ax.set_ylabel("error cosine (1 = ideal)")
ax.set_title("c | amplitude and direction of shear error")
ax.legend(frameon=False)
fig.suptitle("Phase 10 round 3: shear skill gain is much smaller than the vector gain", fontsize=13)
fig.savefig(OUT / "fig3_shear.png", dpi=170)
plt.close(fig)
sf[sf.band.isin(bands)].to_csv(OUT / "fig3_shear_source.csv", index=False)
agg.to_csv(OUT / "fig3_shear_worse_source.csv")

# --- fig 4 -----------------------------------------------------------------
ps = pd.read_csv(RES / "pairs_summary.csv")
fig, axs = plt.subplots(1, 2, figsize=(15.5, 5.4), constrained_layout=True)
ax = axs[0]
y = np.arange(len(ps))[::-1]
ax.barh(y, ps.mean_delta_day_equal, color=["#2c6e9b"] * len(ps))
ax.errorbar(ps.mean_delta_day_equal, y,
            xerr=[ps.mean_delta_day_equal - ps.lodo_min, ps.lodo_max - ps.mean_delta_day_equal],
            fmt="none", ecolor="black", capsize=3)
ax.axvline(0, color="black", lw=0.8)
ax.set_yticks(y, ps.subset)
ax.set_xlabel(r"matched-day mean $\Delta$ (m$^2$ s$^{-2}$)")
ax.set_title("a | far minus control: mean, leave-one-day range")
ax = axs[1]
ax.plot(ps.cosine_near, y, "o", label="near (control)")
ax.plot(ps.cosine_far, y, "o", label="far")
for yy, a, b in zip(y, ps.cosine_near, ps.cosine_far):
    ax.plot([a, b], [yy, yy], color="gray", lw=1)
ax.set_yticks(y, [""] * len(ps))
ax.set_xlabel("error cosine")
ax.set_title("b | cosine with the field error (1 = same direction)")
ax.legend(frameon=False)
fig.suptitle("Phase 10 round 3: the matched contrast is positive in every subset", fontsize=13)
fig.savefig(OUT / "fig4_pairs.png", dpi=170)
plt.close(fig)
ps.to_csv(OUT / "fig4_pairs_source.csv", index=False)

print("wrote fig1-fig4 and source tables to", OUT)
