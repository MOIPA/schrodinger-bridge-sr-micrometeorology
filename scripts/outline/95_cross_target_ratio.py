# -*- coding: utf-8 -*-
"""95_cross_target_ratio.py — 第二条轴:同样的跨度比,不同目标分辨率,增益是否一样?

背景(阶段 4 曲线):沿"→1 km"这条轴,3→1 / 9→1 / 27→1 三点的相对插值增益几乎不变
(26.2% / 25.8% / 28.1%)。一个自然的追问是:**增益是不是只由跨度比决定?**

外传的三尺度 arms 里正好有三个"3× 跨度"、目标分辨率各不相同:
  3→1(目标 1 km)、9→3(目标 3 km)、27→9(目标 9 km)。
如果增益只由跨度比决定,这三点的增益应当一样;若不一样,说明增益随**目标分辨率**变。

本脚本**不是**要在同一根轴上再加一个点(目标网格不同,RMSE 不可比),而是把这
三个 3× 步长并排放,回答上面那个问题。口径与 `93_skill_span_curve.py` 完全一致:
主指标 AGL 10–500 m 矢量 RMSE、同一次块抽样里同时重算 model 与 y0 的增益、
移动块 bootstrap(默认 24 h / 2000 次 / 种子 0)。

用法(纯 numpy,仓库根目录;全部 0 卡时):
  python scripts/outline/95_cross_target_ratio.py \
      --point 1:3:sq3to1_reg:sidequest_scale3x/results \
      --point 3:9:sq9to3_reg:sidequest_scale3x/results \
      --point 9:27:sq27to9_reg:sidequest_scale3x/results \
      --out_json results/phase4/skill_span_cross_target.json \
      --out_md docs/阶段报告/_skill_span_cross_target.md
"""
import argparse
import importlib.util
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SPEC = importlib.util.spec_from_file_location(
    "skill_span_curve", os.path.join(REPO, "scripts", "outline", "93_skill_span_curve.py"))
S93 = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(S93)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--point", action="append", required=True,
                    help="目标km:跨度km:tag:结果目录(目录可用逗号分隔多个)")
    ap.add_argument("--block", type=int, default=24)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_json", default=None)
    ap.add_argument("--out_md", default=None)
    args = ap.parse_args()

    pts = []
    for spec in args.point:
        t_km, s_km, tag, dirs_s = spec.split(":", 3)
        dirs = [d.strip() for d in dirs_s.split(",") if d.strip()]
        pts.append({"target_km": float(t_km), "span_km": float(s_km), "tag": tag,
                    "data": S93.load_arm(dirs, tag)})
    pts.sort(key=lambda p: (p["target_km"], p["span_km"]))

    ref_hours = pts[0]["data"]["hours"]
    for p in pts:
        h = p["data"]["hours"]
        if ref_hours is not None and h is not None and h[:len(ref_hours)] != ref_hours:
            raise SystemExit("[{}] 的 hours 与 {} 不一致,不能同表".format(p["tag"], pts[0]["tag"]))

    n = min(len(p["data"]["acc"]) for p in pts)
    lv = S93.main_levels_idx()

    for p in pts:
        p["data"]["acc"] = p["data"]["acc"][:n]
        p["data"]["y0"] = p["data"]["y0"][:n]
        p["rmse"] = S93.rmse_on(p["data"]["acc"], np.arange(n), lv)
        p["y0_rmse"] = S93.rmse_on(p["data"]["y0"], np.arange(n), lv)
        p["gain_pct"] = (1.0 - p["rmse"] / p["y0_rmse"]) * 100.0
        p["ratio"] = p["rmse"] / p["y0_rmse"]

    boot = {p["tag"]: [] for p in pts}
    for idx in S93.iter_blocks(n, args.block, args.n_boot, seed=args.seed):
        for p in pts:
            m = S93.rmse_on(p["data"]["acc"], idx, lv)
            y = S93.rmse_on(p["data"]["y0"], idx, lv)
            boot[p["tag"]].append((1.0 - m / y) * 100.0)

    rows = []
    for p in pts:
        rows.append({
            "target_km": p["target_km"], "span_km": p["span_km"], "span_ratio": p["span_km"] / p["target_km"],
            "tag": p["tag"], "npz": p["data"]["path"], "n_hours": int(n),
            "rmse": p["rmse"], "y0_rmse": p["y0_rmse"],
            "gain_pct": p["gain_pct"], "gain_ci": S93.ci(boot[p["tag"]]), "ratio": p["ratio"],
        })

    payload = {"block": args.block, "n_boot": args.n_boot, "seed": args.seed,
               "hours": {"first": ref_hours[0] if ref_hours else None,
                         "last": ref_hours[-1] if ref_hours else None},
               "rows": rows}
    if args.out_json:
        os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    lines = ["| 目标 | 跨度 | 比 | 臂 | RMSE | 插值 y0 | 增益 | 95% CI |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append("| {:.0f} km | {:.0f} km | {:.0f}× | `{}` | {:.4f} | {:.4f} | **{:+.1f}%** | [{:+.1f}, {:+.1f}] |".format(
            r["target_km"], r["span_km"], r["span_ratio"], r["tag"], r["rmse"], r["y0_rmse"],
            r["gain_pct"], r["gain_ci"][0], r["gain_ci"][1]))
    md = "\n".join(lines)
    print(md)
    if args.out_md:
        os.makedirs(os.path.dirname(args.out_md) or ".", exist_ok=True)
        with open(args.out_md, "w", encoding="utf-8") as f:
            f.write("<!-- 由 scripts/outline/95_cross_target_ratio.py 生成,勿手改 -->\n\n" + md + "\n")


if __name__ == "__main__":
    main()
