# -*- coding: utf-8 -*-
"""94_plot_skill_span.py — 画"技巧–跨度"双子图(阶段 4 核心图草案)。

输入:`results/phase4/skill_span_curve.json`(由 `93_skill_span_curve.py` 生成)。
输出:`docs/阶段4_技能跨度曲线.png`。

Q1 绝对技巧:model RMSE 与插值 y0 随粗端分辨率的变化(Q1 的 CI 是 model 的块 bootstrap);
Q2 技巧保持率:相对插值增益(%)与其 95% CI —— 这是唯一可跨尺度比较的量。

用法(仓库根目录):
  python scripts/outline/94_plot_skill_span.py
"""
import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = json.load(open("results/phase4/skill_span_curve.json"))
rows = sorted(d["rows"], key=lambda r: r["span_km"])
x = [r["span_km"] for r in rows]
rmse = [r["rmse"] for r in rows]
rmse_lo = [r["rmse"] - r["rmse_ci"][0] for r in rows]
rmse_hi = [r["rmse_ci"][1] - r["rmse"] for r in rows]
y0 = [r["y0_rmse"] for r in rows]
gain = [r["gain_pct"] for r in rows]
g_lo = [r["gain_pct"] - r["gain_ci"][0] for r in rows]
g_hi = [r["gain_ci"][1] - r["gain_pct"] for r in rows]

fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.6), dpi=160)
ax[0].plot(x, y0, "s--", color="#999999", label="interp y0")
ax[0].errorbar(x, rmse, yerr=[rmse_lo, rmse_hi], fmt="o-", color="#1f4e79",
               capsize=3, label="model")
ax[0].set_xlabel("coarse resolution (km)"); ax[0].set_ylabel("vector RMSE (m/s), AGL 10-500 m")
ax[0].set_title("Q1  absolute skill"); ax[0].grid(alpha=.3); ax[0].legend(frameon=False, fontsize=8)
ax[0].set_xticks(x); ax[0].set_xticklabels([f"{v}" for v in x])

ax[1].errorbar(x, gain, yerr=[g_lo, g_hi], fmt="o-", color="#c0504d", capsize=3)
ax[1].axhspan(min(gain), max(gain), color="#c0504d", alpha=.08)
ax[1].axhline(27.0, ls=":", color="#555555", lw=1)
ax[1].set_xlabel("coarse resolution (km)"); ax[1].set_ylabel("gain over interpolation (%)")
ax[1].set_title("Q2  skill retention (95% CI, block bootstrap)")
ax[1].set_xticks(x); ax[1].set_xticklabels([f"{v}" for v in x])
ax[1].grid(alpha=.3)
offs = [(-20, 12), (0, 12), (20, 12)]
for xi, g, (dx, dy) in zip(x, gain, offs):
    ax[1].annotate(f"{g:+.1f}%", (xi, g), textcoords="offset points", xytext=(dx, dy),
                   ha="center", fontsize=8.5, color="#7f2b29")
ax[1].set_ylim(15, 43)
fig.suptitle("skill vs downscaling span  (test 2020-07-16..31, 144 h, 6 days)", fontsize=9, y=1.02)
fig.tight_layout()
fig.savefig("docs/阶段4_技能跨度曲线.png", bbox_inches="tight")
print("saved")
