# -*- coding: utf-8 -*-
"""99_plot_t51.py — 阶段 5a(T5.1)结果图:逐 τ 技巧 + 10 分钟增量。

读 `results/phase5/<tag>/eval.json`,画两张子图:
  Q1 逐 10 分钟位置 τ 的 u/v RMSE:LI 基线 vs 模型,并在下方标增益;
  Q2 10 分钟增量的空间 RMS:真值 / LI / 模型,标 ratio。

用法: python scripts/outline/99_plot_t51.py --json results/phase5/p5_t51_li_unet/eval.json \
          --out docs/阶段5_时间降尺度.png
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="results/phase5/p5_t51_li_unet/eval.json")
    ap.add_argument("--out", default="docs/阶段5_时间降尺度.png")
    a = ap.parse_args()

    with open(a.json, encoding="utf-8") as f:
        r = json.load(f)
    pt_phys = r.get("per_tau_uv_phys")
    pt = pt_phys if pt_phys else r["per_tau_uv"]
    unit = "m/s" if pt_phys else "normalized" 
    taus = sorted(int(k) for k in pt)
    rm = [pt[str(t)]["rmse_model"] for t in taus]
    rl = [pt[str(t)]["rmse_li"] for t in taus]
    gn = [pt[str(t)]["gain_pct"] for t in taus]
    inc = r["tenmin_increment_rms"]
    ratio = r["tenmin_increment_ratio_vs_truth"]

    err = r.get("tenmin_increment_err_rmse")
    err_skill = r.get("tenmin_increment_err_skill_pct")
    has_err = err is not None and err_skill is not None
    fig, axes = plt.subplots(1, 3 if has_err else 2, figsize=(15.6 if has_err else 11.2, 4.3))
    ax = axes
    x = np.arange(len(taus))
    w = 0.38
    ax[0].bar(x - w / 2, rl, w, label="linear interpolation (T5.2 baseline)",
              color="#b0b0b0", edgecolor="white")
    ax[0].bar(x + w / 2, rm, w, label="network", color="#2f6db3", edgecolor="white")
    top = max(max(rl), max(rm))
    ax[0].set_ylim(0, top * 1.34)
    for xi, g in zip(x, gn):
        ax[0].annotate(f"{g:+.1f}%", (xi, max(rl[int(xi)], rm[int(xi)]) * 1.03),
                       ha="center", va="bottom", fontsize=8, color="#7f2b29")
    ax[0].set_xticks(x)
    ax[0].set_xticklabels([f"+{10*t} min" for t in taus])
    ax[0].set_ylabel(f"u/v RMSE ({unit}, 23 AGL levels)")
    ax[0].set_title("Q1  skill at each 10-min position")
    ax[0].legend(frameon=False, fontsize=8, loc="upper right", ncol=1)
    ax[0].grid(axis="y", alpha=0.25)

    names = ["truth", "li", "model"]
    vals = [inc[k] for k in names]
    cols = ["#444444", "#b0b0b0", "#2f6db3"]
    lab = ["truth", "LI", "network"]
    bars = ax[1].bar(names, vals, color=cols, edgecolor="white")
    for b, v, k in zip(bars, vals, names):
        extra = "" if k == "truth" else f"\n×{ratio[k]:.2f}"
        ax[1].annotate(f"{v:.3f}{extra}", (b.get_x() + b.get_width() / 2, v),
                       ha="center", va="bottom", fontsize=8)
    ax[1].set_xticklabels(lab)
    ax[1].set_ylabel(f"RMS of 10-min increment ({unit})")
    ax[1].set_title("Q2  sub-hourly variability (× = ratio to truth)")
    ax[1].grid(axis="y", alpha=0.25)

    if has_err:
        ax2 = ax[2]
        names2 = ["li", "model"]
        vals2 = [err[k] for k in names2]
        b2 = ax2.bar(["LI", "network"], vals2, color=["#b0b0b0", "#2f6db3"], edgecolor="white")
        for b, v in zip(b2, vals2):
            ax2.annotate(f"{v:.3f}", (b.get_x() + b.get_width() / 2, v),
                         ha="center", va="bottom", fontsize=8)
        ax2.set_ylabel(f"RMSE of 10-min increment error ({unit})")
        ax2.set_title(f"Q3  does it get the 10-min change right?  ({err_skill:+.1f}%)",
                      fontsize=10)
        ax2.grid(axis="y", alpha=0.25)
        ax2.set_ylim(0, max(vals2) * 1.34)

    fig.suptitle("T5.1 temporal downscaling: 1 h endpoints → intermediate 10-min frames"
                 f"  (test, {r['n_windows']} windows)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, dpi=170, bbox_inches="tight")
    print("图已保存:", a.out)


if __name__ == "__main__":
    raise SystemExit(main())
