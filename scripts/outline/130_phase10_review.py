"""Recompute historical phase 10 contrasts, exposure and residual diagnostics on CPU."""
import argparse
import importlib
from pathlib import Path

import numpy as np
import pandas as pd

from phase10_vector_shear import HOURS, HEIGHTS, TAGS, vector_shear

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "results/phase10/20261230T070756Z"


def weather(out):
    w = pd.read_csv(RUN / "weather_hourly.csv", parse_dates=["utc"])
    rows = []
    for source, g in w.groupby("source"):
        g = g.sort_values("utc").set_index("utc", verify_integrity=True)
        np.testing.assert_array_equal(g.index, pd.date_range("2020-07-01", periods=744, freq="h"))
        prev = g.shift(3)
        valid = (g.block == prev.block) & (g.V100 >= 2) & (prev.V100 >= 2)
        r = np.degrees(np.arctan2(abs(prev.u100*g.v100-prev.v100*g.u100),
                                  prev.u100*g.u100+prev.v100*g.v100)).where(valid)
        np.testing.assert_allclose(g.R, r, atol=1e-9, equal_nan=True)
        train = g[g.split == "train"]
        assert len(train) == 528
        threshold = r[train.index].quantile(.75)
        np.testing.assert_allclose(g.threshold, threshold, atol=1e-9)
        np.testing.assert_array_equal(g.group.fillna("NA"),
                                      np.where(valid, np.where(r >= threshold, "high_turn", "usual"), "NA"))
        test = g[g.split == "test"].copy()
        np.testing.assert_array_equal(test.index, pd.to_datetime(HOURS))
        test["window"] = np.where(test.index.day < 20, "A", "B")
        for window, x in test.groupby("window"):
            rows.append(dict(source=source, window=window, hours=len(x), threshold_deg=threshold,
                             train_U_min=train.u100.min(), train_U_max=train.u100.max(),
                             U_below=int((x.u100 < train.u100.min()).sum()),
                             U_above=int((x.u100 > train.u100.max()).sum()),
                             speed_outside=int((~x.V100.between(train.V100.min(), train.V100.max())).sum()),
                             mean_U=x.u100.mean(), mean_V=x.v100.mean(), mean_speed=x.V100.mean(),
                             median_R=x.R.median(), valid_R=x.R.count()))
        if source == "d02_myj":
            labels = test[["group", "window"]]
    pd.DataFrame(rows).to_csv(out/"exposure.csv", index=False)
    return labels


def project(q):
    """Remove each hour/level's domain mean before pooling inner products."""
    c = q.cost - sum((q["model_mean_err_"+k]-q["base_mean_err_"+k])**2 for k in "uv")
    r = q.base_spatial
    dot = q.alignment/2 - sum(
        (q["model_mean_err_"+k]-q["base_mean_err_"+k])*(-q["base_mean_err_"+k])
        for k in "uv")
    np.testing.assert_allclose(2*dot-c, q.saved_spatial, atol=2e-6)
    cosine = dot.mean()/np.sqrt(r.mean()*c.mean())
    amplitude = np.sqrt(c.mean()/r.mean())
    skill = 1-q.model_spatial.mean()/r.mean()
    np.testing.assert_allclose(skill, cosine**2-(amplitude-cosine)**2, atol=1e-6)
    return dict(field_cosine=cosine, amplitude=amplitude, spatial_mse_skill=skill,
                best_single_scale=dot.mean()/c.mean(), oracle_skill=cosine**2)


def plot_support(out, contrasts):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    w = pd.read_csv(RUN/"weather_hourly.csv", parse_dates=["utc"]).query("source == 'd02_myj'")
    train = w[w.split == "train"]
    test = w[w.split == "test"]
    a, b = test[test.utc.dt.day < 20], test[test.utc.dt.day >= 20]
    ink, blue, orange = "#172f47", "#006da2", "#c15014"
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.2, 5.4), width_ratios=[1.15, 1])
    fig.subplots_adjust(left=.075, bottom=.20, top=.77, right=.97, wspace=.34)
    for panel in (ax, bx):
        panel.spines[["top", "right", "left"]].set_visible(False)
        panel.spines["bottom"].set_color("#b9c7d4")
        panel.tick_params(colors=ink, length=0, pad=7)
        panel.set_axisbelow(True)
        panel.grid(axis="x", color="#e3eaf0", linewidth=.9)
    ax.axvline(train.u100.min(), ls="--", color="#60778b", lw=1.2)
    for g, name, color, marker, size in [(train, "Train", "#a6b8c8", "o", 12),
                                          (a, "A", blue, "o", 24), (b, "B", orange, "^", 33)]:
        ax.scatter(g.u100, g.v100, s=size, c=color, label=f"{name} ({len(g)} h)",
                   marker=marker, linewidths=0, alpha=.8)
    ax.set(xlabel="Area-mean U (m/s)", ylabel="Area-mean V (m/s)")
    ax.text(train.u100.min()-.4, ax.get_ylim()[1]-1, "Training\nminimum U", ha="right",
            va="top", color="#526579", fontsize=9)
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=3, frameon=False,
              handletextpad=.1, columnspacing=1, fontsize=9)
    ax.set_title("100 m background wind   /   d02", loc="left", pad=34, weight="bold", color=ink)
    bx.set_title("Spatial MSE saved   /   27 to 1 km", loc="left", pad=34, weight="bold", color=ink)
    z = contrasts.query("km == 27 and seed == 78269").set_index("window").loc[["AB", "A", "B"]]
    y = np.array([2, 1, 0])
    bx.axhline(1.5, color="#c7d3dc", ls="--", lw=1)
    bx.hlines(y, z.usual, z.high, lw=3, color="#afbfcd")
    for x, shift, name, color, shape in [(z.usual, .17, "Usual", ink, "o"),
                                         (z.high, -.17, "High turn", "#8c468d", "D")]:
        bx.scatter(x, y, marker=shape, s=64, facecolor=color, edgecolor="white", label=name, zorder=4)
        for i, j in zip(x, y):
            bx.text(i, j+shift, f"{i:.3f}", ha="center", va="center", color=color, fontsize=10)
    bx.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, handletextpad=.15)
    bx.set(yticks=y, yticklabels=["Pooled", "A", "B"], ylim=(-.45, 2.45), xlim=(0, 2.6),
           xlabel="B0 minus model (m²/s²)")
    fig.text(.075, .936, "Shenzhen   /   July 2020     •     A   16–19 July     B   30–31 July     •     UTC",
             color=ink, weight="bold", fontsize=13)
    fig.text(.075, .043, "Left   All test hours.     Right   Only hours with a valid 3 h turn (A 93 h, B 45 h)."
             "   Seed 78269, 30–500 m.   WRF simulation.", color="#466078", fontsize=10)
    fig.savefig(out/"support_turn.png", dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--b0-dir", type=Path, help="optional rerun with acc_sh_y0")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    labels = weather(out)
    importlib.import_module("125_phase10_tables").summarize(
        pd.read_csv(RUN/"B/profiles.csv"), RUN/"B", out)
    summaries, contrasts = [], []
    prev = pd.read_csv(RUN/"contrasts.csv").set_index(["km", "seed", "window"])
    bl = pd.read_csv(RUN/"baselines.csv").query("height_range == '30-500'").set_index(
        ["km", "seed", "window", "reference"])
    for km, tag in TAGS.items():
        for seed, suffix in [(78269, ""), (78270, "_s2")]:
            path = RUN/"B"/("main"+suffix)
            b = pd.read_csv(path/f"budget_hourly_{tag}{suffix}.csv", parse_dates=["utc"])
            b = b.sort_values(["utc", "agl_m"])
            np.testing.assert_array_equal(b.utc, np.repeat(labels.index, 8))
            np.testing.assert_array_equal(b.agl_m, np.tile(HEIGHTS, 144))
            assert (b.n == 11880).all() and (b.km == km).all() and (b.seed == seed).all()
            np.testing.assert_allclose(b.saved_total, b.saved_uniform+b.saved_spatial, atol=1e-10)
            np.testing.assert_allclose(b.saved_total, b.saved_magnitude+b.saved_turning, atol=1e-10)
            with np.load(path/f"{tag}{suffix}_perhour.npz", allow_pickle=False) as z:
                for name, field in [("acc_agl", "model_total"), ("acc_y0", "base_total")]:
                    a = z[name][:, 1:9, 0, :]
                    np.testing.assert_allclose((a[..., 1]/a[..., 0]).ravel(), b[field], rtol=2e-6)
            shear = vector_shear(RUN, km, seed, args.b0_dir)
            h = b.groupby("utc").saved_spatial.mean().to_frame().join(labels)
            b = b.join(labels.window, on="utc")
            for win in ("A", "B", "AB"):
                q = b if win == "AB" else b[b.window == win]
                s = shear if win == "AB" else shear[shear.window == win]
                x = h if win == "AB" else h[h.window == win]
                x = x.dropna(subset=["group"])
                usual = x.loc[x.group == "usual", "saved_spatial"]
                high = x.loc[x.group == "high_turn", "saved_spatial"]
                delta = usual.mean()-high.mean()
                if win != "AB":
                    row = prev.loc[km, seed, win]
                    np.testing.assert_allclose([delta, len(usual), len(high)],
                                               [row.delta, row.n_usual, row.n_high_turn], atol=1e-10)
                key = dict(km=km, seed=seed, window=win)
                contrasts.append(dict(**key, usual_h=len(usual), high_h=len(high),
                                      usual=usual.mean(), high=high.mean(), delta=delta))
                gain = 100*(1-np.sqrt(q.model_total.mean()/q.base_total.mean()))
                np.testing.assert_allclose(gain, bl.loc[(km, seed, win, "B0"), "G"])
                sh = {ref: np.sqrt(s[ref].sum()/s.n.sum()) for ref in ("model", "B2", "B0") if ref in s}
                summaries.append(dict(**key, hours=q.utc.nunique(), gain_pct=gain,
                                      D=q.saved_total.mean(), D_spatial=q.saved_spatial.mean(),
                                      D_uniform=q.saved_uniform.mean(), **project(q),
                                      shear_model=sh["model"], shear_B2=sh["B2"],
                                      shear_B0=sh.get("B0", np.nan),
                                      shear_gain_vs_B2_pct=100*(1-sh["model"]/sh["B2"])))
    pd.DataFrame(summaries).to_csv(out/"diagnostics.csv", index=False)
    pd.DataFrame(contrasts).to_csv(out/"turn.csv", index=False)
    plot_support(out, pd.DataFrame(contrasts))
    importlib.import_module("129_phase10_figures").fig3(out, args.b0_dir)
    print("Checks passed for both spans and seeds. Review outputs:", out)


if __name__ == "__main__":
    main()
