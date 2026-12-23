# -*- coding: utf-8 -*-
"""103_plot_cv_folds.py — 四折 CV 的逐折增益(柱 + 每折 95% CI),对照单划分基线。

读 results/phase4/cv_folds_gain.json(由 93b_cv_folds.py 生成)。
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BASE_GAIN = 29.1      # 单划分 p4_27to1_reg(6 天 test,修正口径 y0)
MEAN_GAIN = 32.13     # 四折均值(与 json 对齐,脚本会覆盖)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="results/phase4/cv_folds_gain.json")
    ap.add_argument("--out", default="docs/阶段4e_四折CV.png")
    args = ap.parse_args()

    d = json.load(open(args.json, encoding="utf-8"))
    rows = d["rows"]
    mean = d["mean"]

    labels = [r["tag"].replace("p4_cv27to1_", "fold ") for r in rows]
    gains = [r["gain_pct"] for r in rows]
    los = [r["gain_ci"][0] for r in rows]
    his = [r["gain_ci"][1] for r in rows]

    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=160)
    x = range(len(rows))
    ax.bar(x, gains, width=0.62, color="#3a6ea5", alpha=0.9, zorder=2)
    for i, (g, lo, hi) in enumerate(zip(gains, los, his)):
        ax.errorbar([i], [g], yerr=[[g - lo], [hi - g]], fmt="none",
                    ecolor="#1f3b57", elinewidth=1.2, capsize=4, zorder=3)
        ax.annotate("{:.1f}%".format(g), (i, hi), textcoords="offset points",
                    xytext=(0, 4), ha="center", fontsize=8.6, fontweight="bold")
    ax.axhline(BASE_GAIN, ls="--", lw=1.2, color="#b03030", zorder=1)
    ax.annotate("single split (6 test days) 29.1%", (len(rows) - 0.45, BASE_GAIN + 0.6),
                fontsize=7.6, color="#b03030", ha="right")
    ax.axhline(mean, ls=":", lw=1.2, color="#444", zorder=1)
    ax.annotate("4-fold mean {:.1f}%".format(mean), (0.02, mean + 0.6),
                fontsize=7.6, color="#444", ha="left",
                transform=ax.get_yaxis_transform())

    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylabel("gain over interpolation (%)")
    ax.set_ylim(0, max(his) * 1.12)
    ax.set_title("4-fold day-blocked CV, 27->1 regression (test 168 h per fold)", fontsize=10.5)
    ax.grid(axis="y", alpha=0.25, zorder=0)
    fig.text(0.5, -0.04,
             "bars = held-out week gain (1 - RMSE/y0); whiskers = 95% block bootstrap (24 h, 2000x); "
             "every fold trains on the other 21 days", ha="center", fontsize=7.2, color="#444")
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")
    print("图已保存:", args.out)


if __name__ == "__main__":
    main()
