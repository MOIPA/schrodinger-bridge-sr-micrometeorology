# -*- coding: utf-8 -*-
"""draw_patent_figs.py — 专利交底书附图 1–4(本地绘制,不占服务器)。

图 1  方法流程图(S1–S4 主线 + 旁支 S3′/S4′/S5′)
图 2  系统框图(数据层 → 预处理 → 训练 → 部署 → 交付)
图 3  通道布局(条件 95 / 骨干输入 167 / EDM 上下文 239)
图 4  效果对照(主结果 + 四折)

数字来源:
  主结果 1.0909 / y0 1.5168  -> results/phase4/p4_27to1_reg_summary.json + acc_y0 复算
  四折 33.54/39.31/31.86/23.82 -> results/phase4/cv_folds_gain.json(docs/阶段报告/阶段4e_四折CV_复核.md §2)
用法: python 专利/脚本/draw_patent_figs.py          # 彩色审阅版
      python 专利/脚本/draw_patent_figs.py --bw     # 黑白线条图(专利提交用, *_黑白.png)
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Arial Unicode MS", "STHeiti", "Songti SC"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 10.5

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(REPO, "专利", "图")

# --bw: 专利正式提交用黑白线条图(白底、黑线、以图案填充区分,无彩色、无灰底)
BW = "--bw" in sys.argv
SUFFIX = "_黑白" if BW else ""

INK = "#000000" if BW else "#1a1a1a"
C_MAIN = "#ffffff" if BW else "#dbe7f4"
C_AUX = "#ffffff" if BW else "#f2efe6"
C_OUT = "#ffffff" if BW else "#e5f0e3"
C_EDGE = "#000000" if BW else "#2f4f6f"

if BW:
    plt.rcParams["hatch.linewidth"] = 0.45


def box(ax, x, y, w, h, text, fc=C_MAIN, fs=10.0, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.010",
                                fc=fc, ec=C_EDGE, lw=1.1, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, zorder=3,
            color=INK, weight="bold" if bold else "normal", linespacing=1.45)


def arrow(ax, p0, p1, style="-|>", ls="-", color=C_EDGE, lw=1.2, zorder=1):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=11,
                                 lw=lw, ls=ls, color=color, zorder=zorder,
                                 shrinkA=1, shrinkB=1))


def fig1():
    fig, ax = plt.subplots(figsize=(7.9, 9.6))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    W, H = 0.505, 0.105
    X = 0.175
    ys = [0.845, 0.705, 0.565, 0.425]
    steps = [
        "S1 数据构造\n粗端逐时三维风场，水平重网格得 y0\n垂直层不重映射；细端真值为 y\ny 与 y0 按同一标准差 s 缩放",
        "S2 条件编码\n粗端 u、v 廓线 + 粗端 ln z_agl + log z0\n细端地形与 ln z_agl + cos SZA\n合并为条件张量 x，95 通道",
        "S3 残差学习\nŷ = y0 + Net(y0, x)\n网络只输出相对插值基线的修正量",
        "S4 训练与推理\n标准化空间 L1 损失 + 早停\n一帧一次前向，再逐格点 ln z_agl 线性插值\n得到 11 个 AGL 交付高度",
    ]
    for y, t in zip(ys, steps):
        box(ax, X, y, W, H, t, fs=12.0)
    for i in range(3):
        arrow(ax, (X + W / 2, ys[i]), (X + W / 2, ys[i + 1] + H))

    # 输入源
    box(ax, 0.008, 0.845, 0.15, 0.11, "粗分辨率区域\n数值模式输出\n27/9/3 km", fc=C_AUX, fs=10.6)
    box(ax, 0.008, 0.58, 0.15, 0.11, "高分辨率\n目标网格真值\n1 km，模式层", fc=C_AUX, fs=10.6)
    arrow(ax, (0.16, 0.90), (X, 0.90))
    arrow(ax, (0.16, 0.635), (X, 0.635))

    # 旁支
    ax.text(0.855, 0.915, "旁支，可选", fontsize=12.5, ha="center", color=C_EDGE, weight="bold")
    box(ax, 0.705, 0.755, 0.27, 0.125,
        "S3′ 输入适配\n粗端垂直层抽稀\n强制保留末层\n按层序线性插回\n作用于 w；不重训", fc=C_AUX, fs=10.8)
    box(ax, 0.705, 0.625, 0.27, 0.115,
        "S4′ 多档联合\n新增档通道追加\n在条件张量尾部\n主尺度通道索引不变", fc=C_AUX, fs=10.8)
    box(ax, 0.705, 0.485, 0.27, 0.115,
        "S5′ 两步生成式\n骨干输出 ŷ₁，加残差扩散头\nctx = [ŷ₁, y0, x] = 239\n骨干可冻结，也可联合微调", fc=C_AUX, fs=10.8)
    arrow(ax, (X + W, 0.8175), (0.705, 0.8175), ls="--", zorder=5)
    arrow(ax, (X + W, 0.6825), (0.705, 0.6825), ls="--", zorder=5)
    arrow(ax, (X + W, 0.5425), (0.705, 0.5425), ls="--", zorder=5)

    # 输出
    box(ax, X, 0.30, W, 0.10,
        "输出：1 km 三维模式层风场\nu/v 各 23 层 + w 24 界面层 + 10 m\n及 11 层 AGL 交付廓线", fc=C_OUT, fs=12.0)
    arrow(ax, (X + W / 2, ys[3]), (X + W / 2, 0.40))

    # 辅助输入来源注记
    box(ax, 0.008, 0.055, 0.972, 0.175,
        "辅助输入的来源与计算方式，详见说明书 6.1.3：\n"
        "① 粗端 log z0：WPS 静态地理数据按 Noah Z0BRD 公式重建\n"
        "② 逐层 z_agl：由 wrfout 的 PHB/g 减 HGT 计算\n"
        "③ cos SZA：由经纬度与时次计算\n"
        "④ 54 km 档：d01 隔点抽样，仅用于跨度曲线\n"
        "⑤ 3/9 km 档：算例 WRF 嵌套 d03/d02\n"
        "⑥ 单层 10 m 风：粗端最低层风，对照输入",
        fc=("#ffffff" if BW else "#fbf3e4"), fs=10.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "图1_流程图" + SUFFIX + ".png"), dpi=200, transparent=True)
    plt.close(fig)


def fig2():
    fig, ax = plt.subplots(figsize=(8.8, 6.6))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    rows = [
        (0.80, "数据层", ["WRF 粗端逐时场\nd01 27 km", "WRF 细端真值\nd04 1 km", "WPS 静态地理\n和月植被覆盖度", "离线重网格权重\nmass / U / V"]),
        (0.60, "预处理层", ["水平重网格 → y0", "条件分组标准化\nx 95 通道", "辅助输入量\nlog z0 / z_agl / cos SZA", "按时间切块划分\n训练 / 验证 / 测试"]),
        (0.40, "训练层", ["残差 U-Net 骨干\nin 167 → out 72", "输入适配抽稀\nS3′", "多档通道拼装\nS4′", "残差扩散头\nctx 239"]),
        (0.20, "部署层", ["一帧一次前向推理", "ln z_agl 线性插值\n→ 11 层 AGL", "逐分层评估\npooled RMSE", "概率化多成员输出\n可选"]),
    ]
    colors = [C_AUX, C_MAIN, C_MAIN, C_OUT]
    for (y, label, items), fc in zip(rows, colors):
        ax.text(0.055, y + 0.07, label, ha="right", va="center", fontsize=13.0, weight="bold", color=C_EDGE)
        for i, t in enumerate(items):
            box(ax, 0.085 + i * 0.228, y, 0.205, 0.14, t, fc=fc, fs=11.0)
    for i in range(1, 4):
        ym = 0.80 - i * 0.20
        for j in range(4):
            arrow(ax, (0.085 + j * 0.228 + 0.1025, ym + 0.14), (0.085 + j * 0.228 + 0.1025, ym + 0.20),
                  style="-|>", color=("#000000" if BW else "#888888"), lw=0.9, zorder=5)

    box(ax, 0.085, 0.045, 0.88, 0.10,
        "交付：1 km 三维模式层风场，u/v 各 23 层、w 24 界面层，另含 10 m 诊断风；\n并附逐风能高度水平风剖面，插值基线 y0 由本方案生成",
        fc=C_OUT, fs=10.8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "图2_系统框图" + SUFFIX + ".png"), dpi=200, transparent=True)
    plt.close(fig)


def fig3():
    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")

    # 第 4 列 = 黑白模式下的 hatch 图案(白底 + 黑斜线/点/十字,替代彩色区分)
    groups = [
        ("粗端 u 廓线", 23, "#4f7fbf", "///"),
        ("粗端 v 廓线", 23, "#6f9ed3", "\\\\"),
        ("粗端 ln z_agl", 23, "#9fb8a5", "..."),
        ("粗端 log z0", 1, "#c9a24a", "xxx"),
        ("细端地形高度", 1, "#c07b52", "+++"),
        ("细端 ln z_agl", 23, "#d9a679", "ooo"),
        ("cos SZA", 1, "#b06a9a", "|||"),
    ]
    total = sum(g[1] for g in groups)
    assert total == 95, total

    x0, wbar = 6, 86

    def seg_kw(c, hatch):
        if BW:
            return dict(fc="#ffffff", ec="#000000", lw=0.8, hatch=hatch)
        return dict(fc=c, ec="#ffffff", lw=0.8)

    def bar(y, h, segs, label_left, label_right, note=None):
        x = x0
        for name, n, c, hatch in segs:
            w = wbar * n / 95.0
            ax.add_patch(plt.Rectangle((x, y), w, h, **seg_kw(c, hatch)))
            if w > 3.0:
                ax.text(x + w / 2, y + h / 2, name, ha="center", va="center", fontsize=12.0, color="#1b1b1b",
                        zorder=3, bbox=dict(facecolor="white", edgecolor="none", pad=0.4) if BW else None)

            x += w
        ax.text(x0 - 2.5, y + h / 2, label_left, ha="right", va="center", fontsize=12.5, weight="bold")
        ax.text(x0 + wbar + 1.5, y + h / 2, label_right, ha="left", va="center", fontsize=12.0, weight="bold")
        if note:
            ax.text(x0 + wbar / 2, y - 3.2, note, ha="center", va="top", fontsize=6.9, color="#444444")

    # 条件张量
    bar(74, 9, groups, "条件张量 x", "95 通道")
    # 骨干输入
    segs_b = [("状态 y0(72)", 72, "#8d8d8d", "---")] + groups
    x, y, h = x0, 47, 9
    for name, n, c, hatch in segs_b:
        w = wbar * n / 167.0
        ax.add_patch(plt.Rectangle((x, y), w, h, **seg_kw(c, hatch)))
        x += w
    ax.text(x0 - 2.5, y + h / 2, "骨干输入", ha="right", va="center", fontsize=12.5, weight="bold")
    ax.text(x0 + wbar + 1.5, y + h / 2, "167 通道 = 72 + 95", ha="left", va="center", fontsize=12.0, weight="bold")
    ax.text(x0 + wbar * 72 / 167 / 2, y + h / 2, "y0:u23 v23 w24 u10 v10", ha="center", va="center", fontsize=11.0,
            zorder=3, bbox=dict(facecolor="white", edgecolor="none", pad=0.4) if BW else None)

    # EDM 上下文
    segs_e = [("ŷ₁(72)", 72, "#8d8d8d", ""), ("y0(72)", 72, "#b0b0b0", "---")] + groups
    x, y, h = x0, 20, 9
    for name, n, c, hatch in segs_e:
        w = wbar * n / 239.0
        ax.add_patch(plt.Rectangle((x, y), w, h, **seg_kw(c, hatch)))
        x += w
    ax.text(x0 - 2.5, y + h / 2, "EDM 上下文", ha="right", va="center", fontsize=12.5, weight="bold")
    ax.text(x0 + wbar + 1.5, y + h / 2, "239 通道 = 72 + 72 + 95", ha="left", va="center", fontsize=12.0, weight="bold")
    ax.text(x0 + wbar * 72 / 239 / 2, y + h / 2, "ŷ₁", ha="center", va="center", fontsize=11.5, zorder=3)
    ax.text(x0 + wbar * 108 / 239, y + h / 2, "y0", ha="center", va="center", fontsize=11.5, zorder=3,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.4) if BW else None)

    # 细端几何组(地形 1 + z_agl 23)合并标注:三根条中该组起点一致
    for y in (74, 47, 20):
        pass
    ax.text(50, 6.0,
            "三数关系:条件 95 → 骨干输入 167(72 状态 + 95 条件)→ EDM 上下文 239(72 ŷ₁ + 72 y0 + 95 条件)。\n"
            "多档联合时每个附加档在条件张量尾部追加 46 通道(前缀命名),骨干输入随之 +46。",
            ha="center", va="center", fontsize=11.0, color=("#000000" if BW else "#333333"), linespacing=1.6)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "图3_通道布局" + SUFFIX + ".png"), dpi=200, transparent=True)
    plt.close(fig)


def fig4():
    s = json.load(open(os.path.join(REPO, "results/phase4/p4_27to1_reg_summary.json"), encoding="utf-8"))
    main = s["main_rmse_vec"]
    y0 = 1.5168249209417675   # acc_y0 + pooled_rmse(9 层)复算,见交底书 E1
    cv = json.load(open(os.path.join(REPO, "results/phase4/cv_folds_gain.json"), encoding="utf-8"))
    folds = cv["rows"]
    labels = ["f{}".format(i + 1) for i in range(len(folds))]
    gains = [f["gain_pct"] for f in folds]
    cis = [f["gain_ci"] for f in folds]

    fig, ax = plt.subplots(1, 2, figsize=(9.4, 4.2))
    # 左:主结果
    accent = "#000000" if BW else "#c0392b"
    if BW:
        bars = ax[0].bar(["插值基线 y0", "本方案"], [y0, main], color="#ffffff", edgecolor="#000000",
                         linewidth=0.8, width=0.55)
        bars[1].set_hatch("///")
    else:
        bars = ax[0].bar(["插值基线 y0", "本方案"], [y0, main], color=["#b8b8b8", "#3f6ea8"], width=0.55)
    for b, v in zip(bars, [y0, main]):
        ax[0].text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.4f}", ha="center", fontsize=13.5)
    ax[0].annotate("", xy=(0.5, y0), xytext=(0.5, main),
                   arrowprops=dict(arrowstyle="<->", color=accent, lw=1.2))
    ax[0].text(0.62, (y0 + main) / 2 + 0.14, "−28.1%\n95% CI\n[+16.6, +41.1]%", color=accent, fontsize=12.0,
               va="center", ha="left", linespacing=1.5)
    ax[0].set_ylim(0, 1.80)
    ax[0].set_ylabel("AGL 10–500 m 9 层 pooled RMSE (m/s)", fontsize=12)
    ax[0].set_title("(a) 主实施例：27 km → 1 km，144 h", fontsize=13.0)
    ax[0].spines[["top", "right"]].set_visible(False)
    ax[0].tick_params(labelsize=11.5)

    # 右:四折
    yerr = [[g - c[0] for g, c in zip(gains, cis)],
            [c[1] - g for g, c in zip(gains, cis)]]
    if BW:
        ax[1].bar(labels, gains, color="#ffffff", edgecolor="#000000", linewidth=0.8, hatch="///",
                  width=0.55, yerr=yerr, capsize=3.5, ecolor="#000000", error_kw=dict(lw=0.9))
    else:
        ax[1].bar(labels, gains, color="#3f6ea8", width=0.55, yerr=yerr,
                  capsize=3.5, ecolor="#333333", error_kw=dict(lw=0.9))
    for i, g in enumerate(gains):
        ax[1].text(i, cis[i][1] + 1.0, f"{g:.2f}%", ha="center", fontsize=11.8)
    mean = sum(gains) / len(gains)
    ax[1].axhline(mean, color=accent, ls="--", lw=1.1)
    ax[1].text(len(gains) - 0.18, mean + 0.8, "均值 {:.2f}%".format(mean), color=accent, fontsize=11.3, ha="left")
    ax[1].set_xlim(-0.6, len(gains) + 0.35)
    ax[1].set_ylim(0, max(c[1] for c in cis) * 1.18)
    ax[1].set_ylabel("相对插值基线降低 (%)", fontsize=12)
    ax[1].set_title("(b) 四折留出周稳定性", fontsize=13.0)
    ax[1].spines[["top", "right"]].set_visible(False)
    ax[1].tick_params(labelsize=11.5)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "图4_效果对照" + SUFFIX + ".png"), dpi=200, transparent=True)
    plt.close(fig)
    print("main", main, "gains", gains)


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4()
    print("done")
