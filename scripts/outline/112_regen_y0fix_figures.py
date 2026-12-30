# -*- coding: utf-8 -*-
"""112_regen_y0fix_figures.py — 按修正后的 y0 口径重画 3 张论文图(2026-12-24)。

旧图 `docs/阶段4_技能跨度曲线.png`、`docs/阶段4_技能保持率_分层.png`、
`docs/阶段6_T61_跨参数化.png` 仍用勘误前 y0(10 m 代理被 ×σ_u10/σ_u[0])。
本脚本不改旧图,把新图画到 `docs/论文/figures/`：

  图 5-1  figures/阶段4_技能跨度曲线.png
       ← results/phase4/skill_span_curve.json(2026-12-23 按 y0fix 重算的版本)
  图 5-2  figures/阶段4_技能保持率_分层.png
       ← results/phase4/skill_span_strata.json(同上)
  图 6-1  figures/阶段6_T61_跨参数化.png
       ← 逐 seed 修正后增益取自阶段 6b §0 修正表;见下方 T61_CORRECTED_SEED_GAIN
         与 docs/论文/合并草稿_图件.md 的"数据来源与阻塞"节。

T6.1 的完整 y0fix per-hour 数组(results/phase6_y0fix/*.npz)未入库,所以
T61 的逐 seed 修正读数只能取阶段 6b §0 报告值。脚本同时用旧 perhour 的
acc_agl + y0_quirk_probe.json 的 fixed y0 做交叉核对(见 raw_crosscheck)。

用法:
  python scripts/outline/112_regen_y0fix_figures.py
  python scripts/outline/112_regen_y0fix_figures.py --figdir docs/论文/figures
"""
import argparse
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "scripts", "outline"))
sys.path.insert(0, REPO)
from agl_eval_common import STRATA, main_levels_idx  # noqa: E402

# 阶段 6b §0 修正后(修正 y0)逐 seed 增益表。y0fix perhour 缺失,只能取自报告;
# 各臂均值 = 28.80 / 29.83 / 26.81 / 24.91(与第 6 章正文、阶段 6b 主表一致)。
T61_CORRECTED_SEED_GAIN = [
    ("myj → myj\n(in-distribution)", "#2f6f9f", [29.06, 28.53]),
    ("ysu → ysu\n(in-distribution)", "#3f9f6f", [29.69, 29.68, 30.13]),
    ("myj → ysu\n(forward, zero-shot)", "#c06a2a", [27.59, 26.03]),
    ("ysu → myj\n(reverse, zero-shot)", "#a03030", [25.10, 24.30, 25.32]),
]
# 旧 perhour 文件路径(仅供 raw 交叉核对;画图用上面的修正读数)
T61_RAW = [
    [("results/phase4", "p4_27to1_reg"), ("results/phase6", "p4_27to1_reg_s2")],
    [("results/phase6", "p4_27to1_ysu_reg"), ("results/phase6", "p4_27to1_ysu_reg_s2"),
     ("results/phase6", "p4_27to1_ysu_reg_s3")],
    [("results/phase6", "p4_xfer27to1_ysu"), ("results/phase6", "p4_xfer27to1_ysu_s2")],
    [("results/phase6", "p4_xfer27to1_myj"), ("results/phase6", "p4_xfer27to1_myj_s2"),
     ("results/phase6", "p4_xfer27to1_myj_s3")],
]
T61_SIDE = ["myj", "ysu", "ysu", "myj"]  # y0 取决于真值/粗场侧,同侧相同


def _repo(*parts):
    return os.path.join(REPO, *parts)


def fig_skill_span(figdir):
    """图 5-1:结构照 94_plot_skill_span.py,数据换成本地已修正的 json。"""
    d = json.load(open(_repo("results", "phase4", "skill_span_curve.json"), encoding="utf-8"))
    rows = sorted(d["rows"], key=lambda r: r["span_km"])
    x = [r["span_km"] for r in rows]
    rmse = [r["rmse"] for r in rows]
    rmse_lo = [r["rmse"] - r["rmse_ci"][0] for r in rows]
    rmse_hi = [r["rmse_ci"][1] - r["rmse"] for r in rows]
    y0 = [r["y0_rmse"] for r in rows]
    gain = [r["gain_pct"] for r in rows]
    g_lo = [r["gain_pct"] - r["gain_ci"][0] for r in rows]
    g_hi = [r["gain_ci"][1] - r["gain_pct"] for r in rows]
    syn = [r["span_km"] == 54.0 for r in rows]
    real_x = [xi for xi, s in zip(x, syn) if not s]
    real_rmse = [v for v, s in zip(rmse, syn) if not s]
    real_gain = [v for v, s in zip(gain, syn) if not s]

    C_M, C_Y, C_G = "#1f4e79", "#999999", "#c0504d"
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.7), dpi=170)
    ax[0].plot(real_x, y0[:3], "s--", color=C_Y, label="interp y0")
    ax[0].plot(real_x, real_rmse, "o-", color=C_M, label="model")
    for xi, v, lo, hi, s in zip(x, rmse, rmse_lo, rmse_hi, syn):
        ax[0].errorbar([xi], [v], yerr=[[lo], [hi]], fmt="o", capsize=3,
                       mfc=C_M if not s else "white", mec=C_M, color=C_M)
    for xi, v, s in zip(x, y0, syn):
        ax[0].plot([xi], [v], "s", mfc=C_Y if not s else "white", mec=C_Y, ms=6)
    ax[0].plot([real_x[-1], x[-1]], [real_rmse[-1], rmse[-1]], ":", color=C_M, lw=1.2)
    ax[0].plot([real_x[-1], x[-1]], [y0[2], y0[3]], ":", color=C_Y, lw=1.2)
    ax[0].set_xscale("log")
    ax[0].xaxis.set_major_locator(FixedLocator(x))
    ax[0].xaxis.set_minor_locator(NullLocator())
    ax[0].xaxis.set_major_formatter(FixedFormatter([f"{v}" for v in x]))
    ax[0].set_xlabel("coarse resolution (km)")
    ax[0].set_ylabel("vector RMSE (m/s), AGL 10-500 m")
    ax[0].set_title("Q1  absolute skill")
    ax[0].grid(alpha=.3)
    ax[0].legend(frameon=False, fontsize=8)

    ax[1].plot(real_x, real_gain, "o-", color=C_G)
    for xi, v, lo, hi, s in zip(x, gain, g_lo, g_hi, syn):
        ax[1].errorbar([xi], [v], yerr=[[lo], [hi]], fmt="o", capsize=3,
                       mfc=C_G if not s else "white", mec=C_G, color=C_G)
    ax[1].plot([real_x[-1], x[-1]], [real_gain[-1], gain[-1]], ":", color=C_G, lw=1.2)
    ax[1].axhspan(min(real_gain), max(real_gain), color=C_G, alpha=.08)
    ax[1].axhline(sum(real_gain) / len(real_gain), ls=":", color="#555555", lw=1)
    ax[1].set_xscale("log")
    ax[1].xaxis.set_major_locator(FixedLocator(x))
    ax[1].xaxis.set_minor_locator(NullLocator())
    ax[1].xaxis.set_major_formatter(FixedFormatter([f"{v}" for v in x]))
    ax[1].set_xlabel("coarse resolution (km)")
    ax[1].set_ylabel("gain over interpolation (%)")
    ax[1].set_title("Q2  skill retention (95% CI, block bootstrap)")
    ax[1].grid(alpha=.3)
    # 修正后 3 km 的 95% CI 上端为 47.2%,旧图的 15–46 会截断误差棒
    ax[1].set_ylim(15, 50)

    fig.text(0.5, -0.115,
             "gain over interpolation (corrected y0): " + " / ".join(
                 f"{g:+.1f}% ({int(xi)} km)" for xi, g in zip(x, gain)),
             ha="center", fontsize=7.6, color="#7f2b29")
    fig.text(0.5, -0.07,
             "open marker = 54 km synthesized from d01 by 2x2 decimation "
             "(no real WRF domain): an input-dilution probe, not a fourth nesting level",
             ha="center", fontsize=7.0, color="#555555")
    fig.suptitle("skill vs downscaling span  (test 2020-07-16..31, 144 h, 6 days)",
                 fontsize=9, y=1.03)
    fig.tight_layout()
    out = os.path.join(figdir, "阶段4_技能跨度曲线.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    vals = {"spans_km": x, "rmse": rmse, "y0_rmse": y0,
            "gain_pct": gain, "gain_ci": [r["gain_ci"] for r in rows]}
    return out, vals


def fig_span_strata(figdir):
    """图 5-2:结构照 101_plot_span_strata.py,数据换成本地已修正的 json。"""
    ARMS = [("sq3to1_reg", 3.0), ("p3_arch_reg", 9.0),
            ("p4_27to1_reg", 27.0), ("p4_54to1_reg", 54.0)]
    STYLE = {
        "all": dict(color="#222222", lw=2.4, label="all hours"),
        "weak": dict(color="#2f6db3", lw=1.6, label="weak wind"),
        "mid": dict(color="#8a8a8a", lw=1.6, label="mid wind"),
        "strong": dict(color="#c0392b", lw=1.6, label="strong wind"),
        "pbl_low": dict(color="#7fb069", lw=1.3, ls="--", label="PBL low"),
        "pbl_ent": dict(color="#e0a458", lw=1.3, ls="--", label="PBL entrain."),
        "pbl_high": dict(color="#8e6c88", lw=1.3, ls="--", label="PBL high"),
    }
    d = json.load(open(_repo("results", "phase4", "skill_span_strata.json"), encoding="utf-8"))
    rows = {r["stratum"]: r for r in d["rows"]}
    xs = [s for _, s in ARMS]

    fig, ax = plt.subplots(1, 2, figsize=(11.6, 4.5))
    for name, st in STYLE.items():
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
    # 修正后 weak(9 km)=40.4%、mid(3 km)=37.3% 会超出旧图 11–40 的上界
    ax[0].set_ylim(10, 43)
    ax[0].legend(frameon=False, fontsize=7.8, ncol=3, loc="upper center",
                 bbox_to_anchor=(0.5, -0.16), handlelength=1.6, columnspacing=1.1)

    names, deltas, colors = [], [], []
    for name, st in STYLE.items():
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
                 "(corrected y0; test 2020-07-16..31, block bootstrap 24 h / 2000)",
                 fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = os.path.join(figdir, "阶段4_技能保持率_分层.png")
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    vals = {name: {tag: rows[name][tag]["gain_pct"] for tag, _ in ARMS} for name in STYLE}
    return out, vals


def _raw_t61_crosscheck():
    """用旧 perhour(acc_agl/acc_y0) + probe 的 fixed y0 复算逐 seed 增益。"""
    probe = json.load(open(_repo("results", "phase4", "y0_quirk_probe.json"), encoding="utf-8"))
    by_tag = {r["tag"]: r for r in probe}
    yfix = {"myj": by_tag["p4_27to1_reg"]["y0_pooled_fixed"],
            "ysu": by_tag["p4_27to1_ysu_reg"]["y0_pooled_fixed"]}
    idx = main_levels_idx()
    s_all = STRATA.index("all")
    out = []
    for arms, side in zip(T61_RAW, T61_SIDE):
        vals = []
        for rel_dir, tag in arms:
            z = np.load(_repo(rel_dir, f"{tag}_perhour.npz"), allow_pickle=False)
            acc = z["acc_agl"]
            m = float(np.sqrt(acc[:, idx, s_all, 1].sum() / acc[:, idx, s_all, 0].sum()))
            vals.append(100.0 * (1.0 - m / yfix[side]))
        out.append(vals)
    return out, yfix


def fig_t61(figdir):
    """图 6-1:T6.1 四臂;柱=seed 均值,点=逐 seed;修正后 y0 口径。"""
    raw, yfix = _raw_t61_crosscheck()
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    xs = range(len(T61_CORRECTED_SEED_GAIN))
    for i, (label, color, vals) in enumerate(T61_CORRECTED_SEED_GAIN):
        mean = sum(vals) / len(vals)
        ax.bar(i, mean, width=0.58, color=color, alpha=0.82,
               edgecolor="black", linewidth=0.6, zorder=2)
        jitter = [(-0.10, 0.10)[k % 2] for k in range(len(vals))]
        ax.scatter([i + j for j in jitter], vals, s=34, color="white",
                   edgecolor="black", linewidth=0.8, zorder=3,
                   label="individual seeds" if i == 0 else None)
        ax.annotate(f"{mean:.2f}%", (i, mean), textcoords="offset points",
                    xytext=(0, 7), ha="center", fontsize=9.0, fontweight="bold")
        span = max(vals) - min(vals)
        # 报告逐 seed 只给两位小数,ysu→ysu 的 30.13−29.68 在二进制里是 0.4499…;
        # 加 1e-9 后再保留一位,得到正文的 0.5 pp。
        ax.annotate(f"seed span {span + 1e-9:.1f} pp", (i, 2.0), ha="center",
                    fontsize=7.2, color="#444444")

    ax.set_xticks(list(xs))
    ax.set_xticklabels([a[0] for a in T61_CORRECTED_SEED_GAIN], fontsize=8.4)
    ax.set_ylabel("gain over interpolation (%)", fontsize=9.5)
    ax.set_ylim(0, 36)
    ax.grid(axis="y", alpha=0.25, zorder=0)
    ax.set_title("T6.1 cross-parameterization transfer (corrected y0; "
                 "test 2020-07-16..31, 144 h)", fontsize=10.5)
    ax.axhline(24.0, color="#a03030", linestyle=":", linewidth=1.0, zorder=1)
    ax.annotate("pre-registered line 24%", (0.02, 24.55), fontsize=7.4,
                color="#a03030", ha="left",
                bbox=dict(facecolor="white", alpha=0.88, edgecolor="none", pad=0.8))
    ax.legend(frameon=False, fontsize=7.6, loc="upper left")
    fig.text(0.5, -0.02,
             "bars = seed mean, dots = individual seeds; gain = 1 − RMSE/y0 "
             "on AGL 10–500 m u/v (corrected y0)",
             ha="center", fontsize=7.4, color="#444444")
    fig.tight_layout()
    out = os.path.join(figdir, "阶段6_T61_跨参数化.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    vals = [{"label": a[0].replace("\n", " "),
             "corrected_seed_gain_pct": a[2],
             "mean_pct": sum(a[2]) / len(a[2]),
             "seed_span_pp": max(a[2]) - min(a[2]),
             "raw_crosscheck_seed_gain_pct": raw[i]}
            for i, a in enumerate(T61_CORRECTED_SEED_GAIN)]
    return out, {"arms": vals, "fixed_y0": yfix}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figdir", default=os.path.join("docs", "论文", "figures"))
    a = ap.parse_args()
    figdir = a.figdir if os.path.isabs(a.figdir) else _repo(a.figdir)
    os.makedirs(figdir, exist_ok=True)

    out1, v1 = fig_skill_span(figdir)
    out2, v2 = fig_span_strata(figdir)
    out3, v3 = fig_t61(figdir)
    manifest = {
        "generated_by": "scripts/outline/112_regen_y0fix_figures.py",
        "y0_caliber": "corrected y0 (10 m proxy back-normalised with sigma_u0/sigma_v0)",
        "figures": {
            "阶段4_技能跨度曲线.png": {
                "chapter": "第05章 图 5-1",
                "source": "results/phase4/skill_span_curve.json (y0fix recompute, 2026-12-23)",
                "values": v1},
            "阶段4_技能保持率_分层.png": {
                "chapter": "第05章 图 5-2",
                "source": "results/phase4/skill_span_strata.json (y0fix recompute, 2026-12-23)",
                "values": v2},
            "阶段6_T61_跨参数化.png": {
                "chapter": "第06章 图 6-1",
                "source": ("corrected per-seed gains from 阶段6b §0 table; raw acc_agl/acc_y0 "
                           "perhour + y0_quirk_probe fixed y0 cross-check"),
                "values": v3},
        },
    }
    with open(os.path.join(figdir, "figure_data_manifest_v1.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    print("saved:", out1)
    print("saved:", out2)
    print("saved:", out3)


if __name__ == "__main__":
    raise SystemExit(main())
