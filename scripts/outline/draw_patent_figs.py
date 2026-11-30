# -*- coding: utf-8 -*-
"""draw_patent_figs.py — 专利交底书附图 1–4(本地绘制,不占服务器)。

图 1  方法流程图(S1–S4 主线 + 旁支 S3′/S4′/S5′)
图 2  系统框图(数据层 → 预处理 → 训练 → 部署 → 交付)
图 3  通道布局(条件 95 / 骨干输入 167 / EDM 上下文 239)
图 4  效果对照(主结果 + 四折)

数字来源:
  主结果 1.0909 / y0 1.5168  -> results/phase4/p4_27to1_reg_summary.json + acc_y0 复算
  四折 33.54/39.31/31.86/23.82 -> results/phase4/cv_folds_gain.json(docs/阶段报告/阶段4e_四折CV_复核.md §2)
用法: python scripts/outline/draw_patent_figs.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Arial Unicode MS", "STHeiti", "Songti SC"]
plt.rcParams["axes.unicode_minus"] = False

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(REPO, "docs")

INK = "#1a1a1a"
C_MAIN = "#dbe7f4"
C_AUX = "#f2efe6"
C_OUT = "#e5f0e3"
C_EDGE = "#2f4f6f"


def box(ax, x, y, w, h, text, fc=C_MAIN, fs=8.2, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.012",
                                fc=fc, ec=C_EDGE, lw=1.1, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, zorder=3,
            color=INK, weight="bold" if bold else "normal", linespacing=1.45)


def arrow(ax, p0, p1, style="-|>", ls="-", color=C_EDGE, lw=1.2):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=11,
                                 lw=lw, ls=ls, color=color, zorder=1,
                                 shrinkA=1, shrinkB=1))


def fig1():
    fig, ax = plt.subplots(figsize=(9.2, 10.4))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    ax.text(0.5, 0.985, "图 1  方法流程图", ha="center", fontsize=12, weight="bold")

    W, H = 0.50, 0.082
    X = 0.20
    ys = [0.865, 0.735, 0.605, 0.475]
    steps = [
        "S1 数据构造\n粗端逐时三维风场 —水平重网格→ y0(垂直层不重映射)\n细端真值 → 目标张量 y(同一 σ 组织)",
        "S2 条件编码\n粗端 u/v 廓线 + 粗端 ln z_agl + log z0\n细端地形与 ln z_agl + cos SZA → 条件张量 x(95)",
        "S3 残差学习\nŷ = y0 + Net(y0, x)\n网络输出相对插值基线的修正量",
        "S4 训练与推理\n标准化空间 L1 损失 + 早停;一帧一次前向\n→ 逐格点 ln z_agl 线性插值到 11 个 AGL 交付高度",
    ]
    for y, t in zip(ys, steps):
        box(ax, X, y, W, H, t)
    for i in range(3):
        arrow(ax, (X + W / 2, ys[i]), (X + W / 2, ys[i + 1] + H))

    # 输入源
    box(ax, 0.015, 0.845, 0.16, 0.11, "粗分辨率区域\n数值模式输出\n(27/9/3 km)", fc=C_AUX, fs=7.6)
    box(ax, 0.015, 0.6, 0.16, 0.11, "高分辨率\n目标网格真值\n(1 km,模式层)", fc=C_AUX, fs=7.6)
    arrow(ax, (0.17, 0.90), (X, 0.90))
    arrow(ax, (0.17, 0.655), (X, 0.645))

    # 旁支
    ax.text(0.855, 0.905, "旁支(可选)", fontsize=9, ha="center", color=C_EDGE, weight="bold")
    box(ax, 0.73, 0.775, 0.25, 0.105,
        "S3′ 输入适配\n粗端垂直层抽稀(隔层 + 强制保留末层)\n层序线性插回 + 作用于 w;不重训", fc=C_AUX, fs=7.4)
    box(ax, 0.73, 0.645, 0.25, 0.10,
        "S4′ 多档联合\n带尺度前缀通道在尾部追加\n新增档不影响主尺度索引", fc=C_AUX, fs=7.4)
    box(ax, 0.73, 0.505, 0.25, 0.115,
        "S5′ 两步生成式\n回归骨干输出 ŷ₁;残差扩散头\nctx = [ŷ₁, y0, x] = 239,采样 N 成员", fc=C_AUX, fs=7.4)
    arrow(ax, (X + W, 0.826), (0.73, 0.826), ls="--")
    arrow(ax, (X + W, 0.696), (0.73, 0.696), ls="--")
    arrow(ax, (X + W, 0.566), (0.73, 0.566), ls="--")

    # 输出
    box(ax, X, 0.335, W, 0.085, "输出:1 km 三维模式层风场(u/v 各 23 层 + w 24 界面层 + 10 m)\n及 11 层 AGL 交付廓线", fc=C_OUT, fs=7.8)
    arrow(ax, (X + W / 2, ys[3]), (X + W / 2, 0.42))

    # 自建项注记
    box(ax, 0.015, 0.10, 0.96, 0.145,
        "标注为项目自建的输入(非导师提供文件):\n"
        "① 粗端 log z0 —— 由 WPS 静态地理数据按 Noah Z0BRD 公式重建\n"
        "② 逐层 z_agl —— 由 wrfout PHB/g − HGT 自算   ③ cos SZA —— 由经纬度与时次计算   ④ 54 km 档 —— d01 隔点采样合成(仅作跨度曲线)",
        fc="#fbf3e4", fs=7.4)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "专利_图1_流程图.png"), dpi=200)
    plt.close(fig)


def fig2():
    fig, ax = plt.subplots(figsize=(10.2, 7.6))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.5, 0.975, "图 2  系统框图", ha="center", fontsize=12, weight="bold")

    rows = [
        (0.80, "数据层", ["WRF 粗端逐时场\n(d01 27 km)", "WRF 细端真值\n(d04 1 km)", "WPS 静态地理\n+ 月植被覆盖度", "离线重网格权重\n(mass / U / V)"]),
        (0.60, "预处理层", ["水平重网格 → y0", "条件分组标准化\n(x 95 通道)", "自建辅助量\n(log z0 / z_agl / cos SZA)", "按时间切块划分\n训练 / 验证 / 测试"]),
        (0.40, "训练层", ["残差 U-Net 骨干\nin 167 → out 72", "输入适配抽稀\nS3′", "多档通道拼装\nS4′", "残差扩散头\nctx 239(E5)"]),
        (0.20, "部署层", ["一帧一次前向推理", "ln z_agl 线性插值\n→ 11 层 AGL", "逐分层评估\n(pooled RMSE)", "概率化多成员输出\n(可选)"]),
    ]
    colors = [C_AUX, C_MAIN, C_MAIN, C_OUT]
    for (y, label, items), fc in zip(rows, colors):
        ax.text(0.055, y + 0.055, label, ha="right", va="center", fontsize=9, weight="bold", color=C_EDGE)
        for i, t in enumerate(items):
            box(ax, 0.085 + i * 0.228, y, 0.205, 0.11, t, fc=fc, fs=7.4)
    for i in range(1, 4):
        ym = 0.80 - i * 0.20
        for j in range(4):
            arrow(ax, (0.085 + j * 0.228 + 0.1025, ym + 0.11), (0.085 + j * 0.228 + 0.1025, ym + 0.09),
                  style="-|>", color="#888888", lw=0.9)

    box(ax, 0.085, 0.055, 0.88, 0.085,
        "交付:1 km 三维模式层风场(u/v 各 23 层、w 24 界面层、10 m 诊断风)+ 逐风能高度水平风剖面;不依赖预先插值到细网格的中间产品",
        fc=C_OUT, fs=7.8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "专利_图2_系统框图.png"), dpi=200)
    plt.close(fig)


def fig3():
    fig, ax = plt.subplots(figsize=(11.0, 4.6))
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    ax.text(50, 97, "图 3  通道布局(实施例:N = 23 层)", ha="center", fontsize=12, weight="bold")

    groups = [
        ("粗端 u 廓线", 23, "#4f7fbf"),
        ("粗端 v 廓线", 23, "#6f9ed3"),
        ("粗端 ln z_agl", 23, "#9fb8a5"),
        ("粗端 log z0", 1, "#c9a24a"),
        ("细端地形高度", 1, "#c07b52"),
        ("细端 ln z_agl", 23, "#d9a679"),
        ("cos SZA", 1, "#b06a9a"),
    ]
    total = sum(g[1] for g in groups)
    assert total == 95, total

    x0, wbar = 6, 86

    def bar(y, h, segs, label_left, label_right, note=None):
        x = x0
        for name, n, c in segs:
            w = wbar * n / 95.0
            ax.add_patch(plt.Rectangle((x, y), w, h, fc=c, ec="white", lw=0.8))
            if w > 3.0:
                ax.text(x + w / 2, y + h / 2, name, ha="center", va="center", fontsize=6.6, color="#1b1b1b")

            x += w
        ax.text(x0 - 2.5, y + h / 2, label_left, ha="right", va="center", fontsize=7.4, weight="bold")
        ax.text(x0 + wbar + 1.5, y + h / 2, label_right, ha="left", va="center", fontsize=7.4, weight="bold")
        if note:
            ax.text(x0 + wbar / 2, y - 3.2, note, ha="center", va="top", fontsize=6.9, color="#444444")

    # 条件张量
    bar(74, 9, groups, "条件张量 x", "95 通道")
    # 骨干输入
    segs_b = [("状态 y0(72)", 72, "#8d8d8d")] + groups
    x, y, h = x0, 47, 9
    for name, n, c in segs_b:
        w = wbar * n / 167.0
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=c, ec="white", lw=0.8))
        x += w
    ax.text(x0 - 2.5, y + h / 2, "骨干输入", ha="right", va="center", fontsize=7.4, weight="bold")
    ax.text(x0 + wbar + 1.5, y + h / 2, "167 通道 = 72 + 95", ha="left", va="center", fontsize=7.4, weight="bold")
    ax.text(x0 + wbar * 72 / 167 / 2, y + h / 2, "y0:u23 v23 w24 u10 v10", ha="center", va="center", fontsize=6.4)

    # EDM 上下文
    segs_e = [("ŷ₁(72)", 72, "#8d8d8d"), ("y0(72)", 72, "#b0b0b0")] + groups
    x, y, h = x0, 20, 9
    for name, n, c in segs_e:
        w = wbar * n / 239.0
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=c, ec="white", lw=0.8))
        x += w
    ax.text(x0 - 2.5, y + h / 2, "EDM 上下文", ha="right", va="center", fontsize=7.4, weight="bold")
    ax.text(x0 + wbar + 1.5, y + h / 2, "239 通道 = 72 + 72 + 95", ha="left", va="center", fontsize=7.4, weight="bold")
    ax.text(x0 + wbar * 72 / 239 / 2, y + h / 2, "ŷ₁", ha="center", va="center", fontsize=6.4)
    ax.text(x0 + wbar * 108 / 239 / 2, y + h / 2, "y0", ha="center", va="center", fontsize=6.4)

    # 细端几何组(地形 1 + z_agl 23)合并标注:三根条中该组起点一致
    for y in (74, 47, 20):
        pass
    ax.text(50, 6.0,
            "三数关系:条件 95 → 骨干输入 167(72 状态 + 95 条件)→ EDM 上下文 239(72 ŷ₁ + 72 y0 + 95 条件)。\n"
            "多档联合时每个附加档在条件张量尾部追加 46 通道(前缀命名),骨干输入随之 +46。",
            ha="center", va="center", fontsize=7.2, color="#333333", linespacing=1.6)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "专利_图3_通道布局.png"), dpi=200)
    plt.close(fig)


def fig4():
    s = json.load(open(os.path.join(REPO, "results/phase4/p4_27to1_reg_summary.json"), encoding="utf-8"))
    main = s["main_rmse_vec"]
    y0 = 1.5168249209417675   # acc_y0 + pooled_rmse(9 层)复算,见交底书 E1
    cv = json.load(open(os.path.join(REPO, "results/phase4/cv_folds_gain.json"), encoding="utf-8"))
    folds = cv["rows"]
    labels = ["f{}".format(i + 1) for i in range(len(folds))]
    gains = [f["gain_pct"] for f in folds]

    fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.4))
    # 左:主结果
    bars = ax[0].bar(["插值基线 y0", "本方案"], [y0, main], color=["#b8b8b8", "#3f6ea8"], width=0.55)
    for b, v in zip(bars, [y0, main]):
        ax[0].text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.4f}", ha="center", fontsize=9)
    ax[0].annotate("", xy=(0.5, y0), xytext=(0.5, main),
                   arrowprops=dict(arrowstyle="<->", color="#c0392b", lw=1.2))
    ax[0].text(0.62, (y0 + main) / 2, "−28.1%\n95% CI\n[+16.6, +41.1]%", color="#c0392b", fontsize=8.4,
               va="center", ha="left", linespacing=1.5)
    ax[0].set_ylim(0, 1.80)
    ax[0].set_ylabel("AGL 10–500 m 9 层 pooled RMSE (m/s)")
    ax[0].set_title("(a) 主实施例 27 km → 1 km,测试 2020-07-16~31(144 h)", fontsize=9.2)
    ax[0].spines[["top", "right"]].set_visible(False)

    # 右:四折
    ax[1].bar(labels, gains, color="#3f6ea8", width=0.55)
    for i, g in enumerate(gains):
        ax[1].text(i, g + 0.5, f"{g:.2f}%", ha="center", fontsize=8)
    mean = sum(gains) / len(gains)
    ax[1].axhline(mean, color="#c0392b", ls="--", lw=1.1)
    ax[1].set_xlim(-0.6, len(gains) - 0.35)
    ax[1].text(len(gains) - 0.42, mean + 1.0, "均值 {:.2f}%".format(mean), color="#c0392b", fontsize=8, ha="right")
    ax[1].set_ylim(0, max(gains) * 1.25)
    ax[1].set_ylabel("相对插值基线降低 (%)")
    ax[1].set_title("(b) 四折留出周 CV 稳定性(每折训练 504 h / 测试 168 h)", fontsize=9.2)
    ax[1].spines[["top", "right"]].set_visible(False)

    fig.suptitle("图 4  效果对照:主实施例与四折稳定性", fontsize=12, weight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "专利_图4_效果对照.png"), dpi=200)
    plt.close(fig)
    print("main", main, "gains", gains)


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4()
    print("done")
