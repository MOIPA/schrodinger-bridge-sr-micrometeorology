#!/usr/bin/env python3
"""组会 2026-11-20 用图:阶段 3 六臂主指标与切变。

数据源(全部可追溯):
- 主指标: results/phase3_arch/<tag>_summary.json 的 main_rmse_vec(144 h test, AGL 10-500 m);
- 切变: docs/阶段报告/阶段3h_容量对照与种子稳健性.md 主表(8 对相邻主层, 池化)。

用法: python scripts/outline/110_plot_p3_arms.py --out 组会汇报/2026-11-20/fig_p3_arms.png
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "results", "phase3_arch")

# tag, 轴标签, 切变 RMSE, 颜色
ARMS = [
    ("p2_l1r2_lr2e4_ens16", "base\nUNet ens16\n79M", 0.00960, "#9e9e9e"),
    ("p3_arch_reg", "reg\n79M", 0.00809, "#2b6cb0"),
    ("p3_arch_reg_s2", "reg s2\n79M", 0.00803, "#63b3ed"),
    ("p3_arch_edm", "EDM\n79M", 0.00948, "#805ad5"),
    ("p3_arch_swin", "SwinIR\n19M", 0.00843, "#dd6b20"),
    ("p3_arch_unet_small", "UNet-sm\n20M", 0.01141, "#c53030"),
]


def load_rmse(tag):
    with open(os.path.join(RES, f"{tag}_summary.json")) as f:
        return float(json.load(f)["main_rmse_vec"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "图", "阶段3_六臂.png"))
    args = ap.parse_args()

    names = [a[1] for a in ARMS]
    rmse = [load_rmse(a[0]) for a in ARMS]
    shear = [a[2] for a in ARMS]
    colors = [a[3] for a in ARMS]
    base_rmse, base_shear = rmse[0], shear[0]

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6), dpi=200)
    panels = [
        (axes[0], rmse, base_rmse, "Q1  main metric: AGL 10-500 m vector RMSE (m/s)",
         "RMSE (m/s)", "%.4f", True),
        (axes[1], shear, base_shear, "Q2  shear: pooled RMSE of 8 adjacent main layers",
         "shear RMSE (m/s)", "%.5f", False),
    ]
    for ax, vals, base, title, ylab, fmt, lower_better in panels:
        x = np.arange(len(vals))
        bars = ax.bar(x, vals, color=colors, edgecolor="white", linewidth=0.8, width=0.68)
        ax.axhline(base, color="k", ls="--", lw=1, alpha=0.55)
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=8.5)
        ax.set_ylabel(ylab)
        ax.set_title(title, fontsize=11)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        top = max(vals) * 1.30
        ax.set_ylim(0, top)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + top * 0.015,
                    fmt % v, ha="center", va="bottom", fontsize=8.6)

    fig.suptitle("Stage 3 architecture arms (test 2020-07-16..31, 144 h, seed 78269 unless noted)",
                 fontsize=12)
    fig.text(0.5, 0.005,
             "source: main_rmse_vec in results/phase3_arch/*_summary.json; shear from the "
             "phase3h report table (capacity + seed robustness).  reg_s2 = second seed.",
             ha="center", fontsize=7.6, color="0.35")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")
    print("saved", args.out)


if __name__ == "__main__":
    main()
