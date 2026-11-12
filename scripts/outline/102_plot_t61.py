# -*- coding: utf-8 -*-
"""102_plot_t61.py — T6.1 跨参数化四臂的增益图(带 seed 散点)。

为什么这样画:
  四个臂的主结论是"可迁移但不对称"。柱高给 seed 均值,散点给每个 seed 的实际读数,
  这样"臂间差 3–5 pp"与"seed 内差 0.5–1.6 pp"一眼可比 —— 只看柱高会把贴线的
  反向臂画得比实际更确定。

用法(仓库根目录):
  python scripts/outline/102_plot_t61.py --out docs/阶段6_T61_跨参数化.png
"""
import argparse
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 臂定义:(标签, 训练→评估, seed -> (目录, tag))
ARMS = [
    ("myj → myj\n(in-distribution)", [
        ("results/phase4", "p4_27to1_reg"),
        ("results/phase6", "p4_27to1_reg_s2")]),
    ("ysu → ysu\n(in-distribution)", [
        ("results/phase6", "p4_27to1_ysu_reg"),
        ("results/phase6", "p4_27to1_ysu_reg_s2"),
        ("results/phase6", "p4_27to1_ysu_reg_s3")]),
    ("myj → ysu\n(forward, zero-shot)", [
        ("results/phase6", "p4_xfer27to1_ysu"),
        ("results/phase6", "p4_xfer27to1_ysu_s2")]),
    ("ysu → myj\n(reverse, zero-shot)", [
        ("results/phase6", "p4_xfer27to1_myj"),
        ("results/phase6", "p4_xfer27to1_myj_s2"),
        ("results/phase6", "p4_xfer27to1_myj_s3")]),
]
COLORS = ["#2f6f9f", "#3f9f6f", "#c06a2a", "#a03030"]


sys.path.insert(0, os.path.join(REPO, "scripts", "outline"))
sys.path.insert(0, REPO)
from agl_eval_common import STRATA, main_levels_idx  # noqa: E402


def gain_of(rel_dir, tag):
    """与 cmp_casc/93 同口径:AGL 10-500 m 池化 RMSE,acc_agl[h,lv,'all',0/1]。"""
    path = os.path.join(REPO, rel_dir, f"{tag}_perhour.npz")
    z = np.load(path, allow_pickle=False)
    acc, y0 = z["acc_agl"], z["acc_y0"]
    idx = main_levels_idx()
    s_all = STRATA.index("all")
    m = float(np.sqrt(acc[:, idx, s_all, 1].sum() / acc[:, idx, s_all, 0].sum()))
    n = float(np.sqrt(y0[:, idx, s_all, 1].sum() / y0[:, idx, s_all, 0].sum()))
    return 100.0 * (1.0 - m / n), m, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/阶段6_T61_跨参数化.png")
    args = ap.parse_args()

    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    xs = range(len(ARMS))
    for i, (label, seeds) in enumerate(ARMS):
        vals = [gain_of(d, t)[0] for d, t in seeds]
        mean = sum(vals) / len(vals)
        ax.bar(i, mean, width=0.58, color=COLORS[i], alpha=0.82,
               edgecolor="black", linewidth=0.6, zorder=2)
        jitter = [(-0.10, 0.10)[k % 2] for k in range(len(vals))]
        ax.scatter([i + j for j in jitter], vals, s=34, color="white",
                   edgecolor="black", linewidth=0.8, zorder=3,
                   label="individual seeds" if i == 0 else None)
        ax.annotate(f"{mean:.2f}%", (i, mean), textcoords="offset points",
                    xytext=(0, 7), ha="center", fontsize=9.0, fontweight="bold")
        span = max(vals) - min(vals)
        ax.annotate(f"seed span {span:.1f} pp", (i, 2.0), ha="center",
                    fontsize=7.2, color="#444444")

    ax.set_xticks(list(xs))
    ax.set_xticklabels([a[0] for a in ARMS], fontsize=8.4)
    ax.set_ylabel("gain over interpolation (%)", fontsize=9.5)
    ax.set_ylim(0, 36)
    ax.grid(axis="y", alpha=0.25, zorder=0)
    ax.set_title("T6.1 cross-parameterization transfer (test 2020-07-16..31, 144 h)", fontsize=10.5)
    ax.axhline(24.0, color="#a03030", linestyle=":", linewidth=1.0, zorder=1)
    ax.annotate("pre-registered line 24%", (0.02, 24.55), fontsize=7.4,
                color="#a03030", ha="left",
                bbox=dict(facecolor="white", alpha=0.88, edgecolor="none", pad=0.8))
    ax.legend(frameon=False, fontsize=7.6, loc="upper left")
    fig.text(0.5, -0.02,
             "bars = seed mean, dots = individual seeds; gain = 1 − RMSE/y0 on AGL 10–500 m u/v",
             ha="center", fontsize=7.4, color="#444444")
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.join(REPO, args.out)), exist_ok=True)
    fig.savefig(os.path.join(REPO, args.out), dpi=200, bbox_inches="tight")
    print(f"图已保存: {args.out}")


if __name__ == "__main__":
    main()
