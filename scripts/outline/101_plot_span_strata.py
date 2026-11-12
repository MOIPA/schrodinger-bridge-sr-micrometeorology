# -*- coding: utf-8 -*-
"""101_plot_span_strata.py — 阶段 4c 配图:分层技能保持率 vs 跨度。

左图:总增益(4 个跨度)+ 各风型分层(弱/中/强)折线,说明"平台"是两种相反趋势的叠加;
右图:同一条曲线换成"相对跨度归一"的直觉检查 —— 每层增益随跨度的变化量(pp)。

读 `results/phase4/skill_span_strata.json`。
用法: python scripts/outline/101_plot_span_strata.py --out docs/阶段4_技能保持率_分层.png
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

ARMS = [("sq3to1_reg", 3.0), ("p3_arch_reg", 9.0), ("p4_27to1_reg", 27.0), ("p4_54to1_reg", 54.0)]
STYLE = {
    "all": dict(color="#222222", lw=2.4, label="all hours"),
    "weak": dict(color="#2f6db3", lw=1.6, label="weak wind"),
    "mid": dict(color="#8a8a8a", lw=1.6, label="mid wind"),
    "strong": dict(color="#c0392b", lw=1.6, label="strong wind"),
    "pbl_low": dict(color="#7fb069", lw=1.3, ls="--", label="PBL low"),
    "pbl_ent": dict(color="#e0a458", lw=1.3, ls="--", label="PBL entrain."),
    "pbl_high": dict(color="#8e6c88", lw=1.3, ls="--", label="PBL high"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="results/phase4/skill_span_strata.json")
    ap.add_argument("--out", default="docs/阶段4_技能保持率_分层.png")
    a = ap.parse_args()

    with open(a.json, encoding="utf-8") as f:
        d = json.load(f)
    rows = {r["stratum"]: r for r in d["rows"]}
    xs = [s for _, s in ARMS]

    fig, ax = plt.subplots(1, 2, figsize=(11.6, 4.5))
    for name, st in STYLE.items():
        if name not in rows:
            continue
        ys = [rows[name][tag]["gain_pct"] for tag, _ in ARMS]
        ax[0].plot(xs, ys, marker="o", ms=3.5, **st)
    ax[0].set_xscale("log")
    ax[0].xaxis.set_major_locator(FixedLocator(xs))
    ax[0].xaxis.set_minor_locator(NullLocator())
    ax[0].xaxis.set_major_formatter(FixedFormatter([f"{int(v)}" for v in xs]))
    ax[0].set_xlabel("coarse resolution (km)")
    ax[0].set_ylabel("gain over interpolation (%)")
    ax[0].set_title("Q1  skill retention by stratum")
    ax[0].grid(alpha=0.25)
    ax[0].set_ylim(11, 40)
    ax[0].legend(frameon=False, fontsize=7.8, ncol=3, loc="upper center",
                 bbox_to_anchor=(0.5, -0.16), handlelength=1.6, columnspacing=1.1)

    # 右图:每个分层的"3→54 km 变化量"(pp),正=随跨度变好,负=变差
    names, deltas, colors = [], [], []
    for name, st in STYLE.items():
        if name not in rows:
            continue
        g = [rows[name][tag]["gain_pct"] for tag, _ in ARMS]
        names.append(st["label"])
        deltas.append(g[-1] - g[0])
        colors.append(st["color"])
    order = sorted(range(len(deltas)), key=lambda i: deltas[i])
    ax[1].barh([names[i] for i in order], [deltas[i] for i in order],
               color=[colors[i] for i in order], edgecolor="white")
    ax[1].axvline(0, color="#333333", lw=0.9)
    ax[1].set_xlabel("gain change, 3 km → 54 km (pp)")
    ax[1].set_title("Q2  does the span hurt everyone equally?")
    ax[1].grid(axis="x", alpha=0.25)

    fig.suptitle("skill retention vs downscaling span, split by regime "
                 "(test 2020-07-16..31, block bootstrap 24 h / 2000)", fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, dpi=170, bbox_inches="tight")
    print("图已保存:", a.out)


if __name__ == "__main__":
    raise SystemExit(main())
