# -*- coding: utf-8 -*-
"""94_plot_skill_span.py — 画"技巧–跨度"双子图(阶段 4 核心图)。

输入:`results/phase4/skill_span_curve.json`(由 `93_skill_span_curve.py` 生成)。
输出:`docs/阶段4_技能跨度曲线.png`。

Q1 绝对技巧:model RMSE 与插值 y0 随粗端分辨率的变化(model 的 CI 是块 bootstrap);
Q2 技巧保持率:相对插值增益(%)与其 95% CI —— 唯一可跨尺度比较的量。

横轴用 log 刻度(3/9/27/54 km 跨度不等);**合成点**(SYNTHETIC 里的跨度)画空心、
与真实点的连线用点线,图注写明来源 —— 54 km 没有真实 WRF 域,由 d01 隔点抽样得到,
不能与三个真实嵌套并列。

用法(仓库根目录):
  python scripts/outline/94_plot_skill_span.py
"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator

# 合成点:不是真实 WRF 嵌套域(见 docs/阶段4_退化曲线_口径与臂清单.md §3.6)
SYNTHETIC = {54}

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
syn = [r["span_km"] in SYNTHETIC for r in rows]

real_x = [xi for xi, s in zip(x, syn) if not s]
real_rmse = [v for v, s in zip(rmse, syn) if not s]
real_y0 = [v for v, s in zip(y0, syn) if not s]
real_gain = [v for v, s in zip(gain, syn) if not s]

C_M, C_Y, C_G = "#1f4e79", "#999999", "#c0504d"
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.7), dpi=170)

ax[0].plot(real_x, real_y0, "s--", color=C_Y, label="interp y0")
ax[0].plot(real_x, real_rmse, "o-", color=C_M, label="model")
for xi, v, lo, hi, s in zip(x, rmse, rmse_lo, rmse_hi, syn):
    ax[0].errorbar([xi], [v], yerr=[[lo], [hi]], fmt="o", capsize=3,
                   mfc=C_M if not s else "white", mec=C_M, color=C_M)
for xi, v, s in zip(x, y0, syn):
    ax[0].plot([xi], [v], "s", mfc=C_Y if not s else "white", mec=C_Y, ms=6)
if any(syn):
    ax[0].plot([real_x[-1], x[-1]], [real_rmse[-1], rmse[-1]], ":", color=C_M, lw=1.2)
    ax[0].plot([real_x[-1], x[-1]], [real_y0[-1], y0[-1]], ":", color=C_Y, lw=1.2)
ax[0].set_xscale("log")
ax[0].xaxis.set_major_locator(FixedLocator(x))
ax[0].xaxis.set_minor_locator(NullLocator())
ax[0].xaxis.set_major_formatter(FixedFormatter([f"{v}" for v in x]))
ax[0].set_xlabel("coarse resolution (km)")
ax[0].set_ylabel("vector RMSE (m/s), AGL 10-500 m")
ax[0].set_title("Q1  absolute skill"); ax[0].grid(alpha=.3)
ax[0].legend(frameon=False, fontsize=8)

ax[1].plot(real_x, real_gain, "o-", color=C_G)
for xi, v, lo, hi, s in zip(x, gain, g_lo, g_hi, syn):
    ax[1].errorbar([xi], [v], yerr=[[lo], [hi]], fmt="o", capsize=3,
                   mfc=C_G if not s else "white", mec=C_G, color=C_G)
if any(syn):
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
ax[1].set_ylim(15, 46)
fig.text(0.5, -0.115,
         "gain over interpolation: " + " / ".join(f"{g:+.1f}% ({int(xi)} km)"
                                                   for xi, g in zip(x, gain)),
         ha="center", fontsize=7.6, color="#7f2b29")
if any(syn):
    fig.text(0.5, -0.07,
             "open marker = 54 km synthesized from d01 by 2x2 decimation "
             "(no real WRF domain): an input-dilution probe, not a fourth nesting level",
             ha="center", fontsize=7.0, color="#555555")
fig.suptitle("skill vs downscaling span  (test 2020-07-16..31, 144 h, 6 days)", fontsize=9, y=1.03)
fig.tight_layout()
fig.savefig("docs/阶段4_技能跨度曲线.png", bbox_inches="tight")
print("saved")
