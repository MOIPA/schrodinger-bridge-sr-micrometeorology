# -*- coding: utf-8 -*-
"""104_plot_two_noise.py — 两种噪声的对比:换种子 vs 换测试周。

左:4 个 seed(同一划分)的增益;右:4 折(同一 seed)的增益。同一纵轴,直接看散度差。
数据:seed 值内联(见 docs/阶段3_多种子重复_噪声地板.md 表),fold 值读 cv_folds_gain.json。
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

Y0 = 1.5378   # 修正口径(勘误_y0_10m_归一化.md)
SEEDS = [("78269", 1.0909), ("78270", 1.0991), ("78271", 1.0990), ("78272", 1.0940)]


def gain(rmse):
    return 100.0 * (1.0 - rmse / Y0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv_json", default="results/phase4/cv_folds_gain.json")
    ap.add_argument("--out", default="docs/阶段4e_两种噪声.png")
    args = ap.parse_args()

    folds = json.load(open(args.cv_json, encoding="utf-8"))["rows"]
    g_seed = [gain(v) for _, v in SEEDS]
    g_fold = [r["gain_pct"] for r in folds]
    n_seed = [s for s, _ in SEEDS]
    n_fold = [r["tag"].replace("p4_cv27to1_", "fold ") for r in folds]

    fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.9), dpi=160, sharey=True)
    for a, vals, names, color, title in (
            (ax[0], g_seed, n_seed, "#2f6f4f", "same split, different seed"),
            (ax[1], g_fold, n_fold, "#3a6ea5", "same seed, different held-out week")):
        a.bar(range(len(vals)), vals, width=0.6, color=color, alpha=0.9)
        for i, v in enumerate(vals):
            a.annotate("{:.2f}%".format(v), (i, v), textcoords="offset points",
                       xytext=(0, 3), ha="center", fontsize=8)
        a.set_xticks(range(len(vals)))
        a.set_xticklabels(names, fontsize=7.6)
        a.set_title(title, fontsize=9.6)
        a.grid(axis="y", alpha=0.25)
        a.set_ylim(0, 45)
        span = max(vals) - min(vals)
        a.annotate("spread {:.2f} pp".format(span), (0.03, 0.93), xycoords="axes fraction",
                   ha="left", fontsize=8.6, color=color, fontweight="bold",
                   bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
    ax[0].set_ylabel("gain over interpolation (%)")
    fig.suptitle("two sources of spread: training randomness vs test-week choice", fontsize=10.5)
    fig.text(0.5, -0.03,
             "same model family (27->1, V*, 167 ch); gain = 1 - RMSE / y0(1.5168); "
             "seed spread is ~29x smaller than week spread (0.59 vs 15.70 pp)", ha="center", fontsize=7.2, color="#444")
    fig.tight_layout()
    fig.savefig(args.out, bbox_inches="tight")
    print("图已保存:", args.out)


if __name__ == "__main__":
    main()
