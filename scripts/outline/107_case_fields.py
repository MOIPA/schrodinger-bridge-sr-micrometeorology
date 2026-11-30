#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 4 论文第 4 章:个例风场三联图(真值 / 模型 / 误差),AGL 100 m 风速。

数据来源(全部已有产物,零 GPU):
    - 真值:`data/DL_data/wrf_3d_v2_canvas/f_<scheme>_<stamp>.npz`(f_u/f_v/f_w/f_u10/f_v10)
    - 模型:`results/phase4/case_dump/d_<stamp>.npz`(84 --dump_fields 的回写,物理单位、原生交错网格)
    - AGL 插值表与地形:`CanvasStatics(<statics_dir>)` + `agl_eval_common.load_tables`

口径:
    - 风速 = sqrt(u^2+v^2),取 AGL 100 m 层(主指标 10–500 m 的中间层,近轮毂高度);
    - 误差 = |model - truth|,单位 m/s,三张图共用同一色标范围(否则误差图会"被放大");
    - 图中给出该时次的主指标层(10–500 m)RMSE,便于与全测试集数字对应。

用法:
    python scripts/outline/107_case_fields.py \
        --statics prepare_npz_outline_static_d01 \
        --cases 20200731T060000 20200717T060000 \
        --out docs/阶段4_个例风场.png
"""
import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "scripts", "outline"))
sys.path.insert(0, REPO)

from agl_eval_common import TARGET_AGL, agl_fields, destagger_canvas, load_tables  # noqa: E402
from src.dl_data.wind_canvas_statics import CanvasStatics  # noqa: E402

LEVELS = list(range(23))
SCHEME = "myj"
LEVEL_PICK = 100  # AGL m


def _norm_crop(a, shape=(99, 120)):
    """把数组裁到质量点画布 (99,120)(与训练时 hr_cropped_shape 一致)。"""
    return a[..., :shape[0], :shape[1]]


def load_truth(root, stamp, levels):
    p = os.path.join(root, "data/DL_data/wrf_3d_v2_canvas",
                     "f_{}_{}.npz".format(SCHEME, stamp))
    if not os.path.exists(p):
        raise SystemExit("FAIL 真值缺失: " + p)
    z = np.load(p)
    return (z["f_u"][levels], z["f_v"][levels], z["f_w"],
            z["f_u10"], z["f_v10"])


def load_model(root, stamp, sub="case_dump", member=False):
    p = os.path.join(root, "results/phase4", sub, "d_{}.npz".format(stamp))
    if not os.path.exists(p):
        raise SystemExit("FAIL 模型回写缺失: " + p)
    z = np.load(p)
    if member and "u_m0" in z:
        return z["u_m0"], z["v_m0"], z["w_m0"], z["u10_m0"], z["v10_m0"]
    return z["u"], z["v"], z["w"], z["u10"], z["v10"]


def speed_at_agl(fields, tables, level_m):
    u, v, w, u10, v10 = fields
    m = destagger_canvas(u, v, w, u10, v10, mass_shape=(99, 120))
    au, av, _ = agl_fields(m[0], m[1], m[2], m[3], m[4], tables)
    k = int(np.where(np.asarray(TARGET_AGL) == level_m)[0][0])
    return np.sqrt(au[k] ** 2 + av[k] ** 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/data/users/tangziqing/sbr")
    ap.add_argument("--statics", default="prepare_npz_outline_static_d01")
    ap.add_argument("--cases", nargs="+", default=["20200731T060000", "20200717T060000"])
    ap.add_argument("--edm_dump", default="case_dump_edm",
                    help="EDM 回写目录(相对 results/phase4);传空串则不画 EDM 列")
    ap.add_argument("--out", default="docs/阶段4_个例风场.png")
    args = ap.parse_args()

    statics = CanvasStatics(os.path.join(args.root, args.statics))
    tables = load_tables(statics, LEVELS)

    panels = []
    vmax_all = 0.0
    emax_all = 0.0
    for stamp in args.cases:
        t = load_truth(args.root, stamp, LEVELS)
        st = speed_at_agl(t, tables, LEVEL_PICK)
        cols = [("truth", st)]
        try:
            m = load_model(args.root, stamp, "case_dump")
            sm = speed_at_agl(m, tables, LEVEL_PICK)
            cols.append(("deterministic", sm))
            cols.append(("|det - truth|", np.abs(sm - st)))
        except SystemExit:
            pass
        if args.edm_dump:
            try:
                e = load_model(args.root, stamp, args.edm_dump)
                se = speed_at_agl(e, tables, LEVEL_PICK)
                cols.append(("EDM mean (N=16)", se))
                cols.append(("|EDM mean - truth|", np.abs(se - st)))
                try:
                    e1 = load_model(args.root, stamp, args.edm_dump, member=True)
                    s1 = speed_at_agl(e1, tables, LEVEL_PICK)
                    cols.append(("EDM single member", s1))
                    cols.append(("|member - truth|", np.abs(s1 - st)))
                except SystemExit:
                    pass
            except SystemExit:
                pass
        panels.append((stamp, cols))
        for _, arr in cols:
            if arr.shape == st.shape:
                if "|" in _:
                    emax_all = max(emax_all, float(np.percentile(arr, 99.5)))
                else:
                    vmax_all = max(vmax_all, float(np.percentile(arr, 99.5)))
    emax_all = max(emax_all, 0.5)

    ncol = max(len(c) for _, c in panels)
    fig, axes = plt.subplots(len(panels), ncol, figsize=(3.4 * ncol, 3.5 * len(panels)),
                             constrained_layout=True)
    if len(panels) == 1:
        axes = np.asarray([axes])
    for i, (stamp, cols) in enumerate(panels):
        day = "{}-{}-{} {}:00 UTC".format(stamp[:4], stamp[4:6], stamp[6:8], stamp[9:11])
        for j, (title, arr) in enumerate(cols):
            is_err = "|" in title
            kw = dict(vmin=0, vmax=(emax_all if is_err else vmax_all),
                      cmap=("magma" if is_err else "viridis"))
            im = axes[i, j].imshow(arr, origin="lower", **kw)
            axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
            if i == 0:
                axes[i, j].set_title(title, fontsize=8.5)
            cb = fig.colorbar(im, ax=axes[i, j], fraction=0.046, pad=0.02)
            cb.ax.tick_params(labelsize=6.5)
            cb.set_label("m/s", fontsize=6.5)
            if is_err:
                rmse = float(np.sqrt(np.mean(arr ** 2)))
                axes[i, j].text(0.03, 0.04, "{:.3f}".format(rmse),
                                transform=axes[i, j].transAxes, fontsize=7,
                                color="white")
        axes[i, 0].set_ylabel(day, fontsize=8)
    fig.suptitle("27 km -> 1 km at AGL {} m: deterministic vs generative (EDM) "
                 "(test 2020-07; white number = hour RMSE)".format(LEVEL_PICK), fontsize=10)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=200)
    print("图已保存:", args.out)


if __name__ == "__main__":
    main()
