# -*- coding: utf-8 -*-
"""93_skill_span_curve.py — 技巧–跨度退化曲线:同一批天气、同一口径、带配对块 bootstrap 的三点表。

回答的问题(阶段 4 大纲标"全文核心图"):
  1) Q1 最终产品精度:绝对 RMSE 随粗端分辨率怎么变;
  2) Q2 技巧保持率:相对插值 y0 的增益随粗端分辨率怎么变(唯一可跨尺度比较的量);
  3) 预测检验:模型 RMSE / y0 的比值是不是近似常数(若成立,新跨度可用 y0 预测)。

口径与 summary3 / 阶段 3 / 4a / 4b 完全一致:主指标 = AGL 10–500 m 矢量 RMSE,
`acc_agl` 的层级维按 `agl_eval_common.main_levels_idx()`,分层取 `STRATA.index('all')`。

为什么不用 cmp_casc.py:那个工具算的是"两臂之差"的配对 CI,而本图要的是
"增益 = 1 − RMSE/y0"本身的 CI —— 需要在同一次块抽样里同时重算 model 与 y0。

用法(纯 numpy,仓库根目录):
  python scripts/outline/93_skill_span_curve.py \
      --arm 3:sq3to1_reg:sidequest_scale3x/results \
      --arm 9:p3_arch_reg:results/phase3_arch \
      --arm 27:p4_27to1_reg:results/phase4 \
      --block 24 --n_boot 2000 \
      --out_json results/phase4/skill_span_curve.json \
      --out_md docs/阶段报告/_skill_span_curve.md
"""
import argparse
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# 口径来源:`scripts/outline/agl_eval_common.py`。那个模块会连带 import torch(经
# src.dl_data.wind_canvas_statics),而本工具是纯 numpy 后处理,不该为此要求 torch;
# 所以优先用它的定义,拿不到时退回同一组常量。
AGL = [10, 30, 50, 70, 100, 150, 200, 300, 500, 700, 1000]
_STRATA_FALLBACK = ['all', 'day', 'night', 'urban', 'rural', 'weak', 'mid', 'strong',
                    'pbl_low', 'pbl_ent', 'pbl_high']
_SRC = os.path.join(REPO, "scripts", "outline")
if os.path.isdir(_SRC):
    sys.path.insert(0, _SRC)
try:
    from agl_eval_common import STRATA, main_levels_idx  # noqa: E402
except Exception:  # 典型原因:本机没装 torch
    STRATA = _STRATA_FALLBACK
    main_levels_idx = lambda: [i for i, z in enumerate(AGL) if z <= 500]
STRATA_LIST = list(STRATA)
SI = STRATA_LIST.index("all")


def load_arm(dirs, tag):
    for d in dirs:
        path = os.path.join(d, "{}_perhour.npz".format(tag))
        if os.path.exists(path):
            z = np.load(path, allow_pickle=True)
            if "acc_y0" not in z.files:
                raise SystemExit("{} 的 npz 没有 acc_y0,无法算增益".format(tag))
            return {"path": path,
                    "hours": [str(h) for h in z["hours"]] if "hours" in z.files else None,
                    "acc": z["acc_agl"], "y0": z["acc_y0"]}
    raise SystemExit("找不到 {}_perhour.npz(找过:{})".format(tag, dirs))


def rmse_on(acc, idx, lv):
    se = acc[idx][..., lv, SI, 1].sum()
    n = acc[idx][..., lv, SI, 0].sum()
    return float(np.sqrt(se / max(n, 1.0)))


def iter_blocks(n_hours, block, n_boot, seed=0):
    """移动块 bootstrap(与 cmp_casc.py 同口径):块起点均匀、块数 ceil(n/block)、截到 n。"""
    rng = np.random.default_rng(seed)
    starts = np.arange(0, n_hours - block + 1, 1)
    if len(starts) == 0:
        starts = np.arange(0, max(n_hours - block, 0) + 1, 1)
    n_blocks = int(np.ceil(n_hours / block))
    for _ in range(n_boot):
        pick = rng.choice(starts, size=n_blocks, replace=True)
        yield np.concatenate([np.arange(s, s + block) for s in pick])[:n_hours]


def ci(vals, lo=2.5, hi=97.5):
    return [float(np.percentile(vals, lo)), float(np.percentile(vals, hi))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True,
                    help="跨度km:tag:结果目录,可重复(目录可用逗号分隔多个)")
    ap.add_argument("--block", type=int, default=24)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_json", default=None)
    ap.add_argument("--out_md", default=None)
    args = ap.parse_args()

    arms = []
    for spec in args.arm:
        span_s, tag, dirs_s = spec.split(":", 2)
        dirs = [d.strip() for d in dirs_s.split(",") if d.strip()]
        arms.append({"span": float(span_s), "tag": tag,
                     "data": load_arm(dirs, tag)})
    arms.sort(key=lambda a: a["span"])

    # 同一批时次:三份 npz 的 hours 必须逐位一致,否则不可比
    ref_hours = arms[0]["data"]["hours"]
    for a in arms:
        h = a["data"]["hours"]
        if ref_hours is not None and h is not None and h[:len(ref_hours)] != ref_hours:
            raise SystemExit("[{}] 的 hours 与 {} 不一致,不能同一张图".format(
                a["tag"], arms[0]["tag"]))
    n = min(len(a["data"]["acc"]) for a in arms)
    lv = main_levels_idx()

    for a in arms:
        a["data"]["acc"] = a["data"]["acc"][:n]
        a["data"]["y0"] = a["data"]["y0"][:n]
        a["rmse"] = rmse_on(a["data"]["acc"], np.arange(n), lv)
        a["y0_rmse"] = rmse_on(a["data"]["y0"], np.arange(n), lv)
        a["gain_pct"] = (1.0 - a["rmse"] / a["y0_rmse"]) * 100.0
        a["ratio"] = a["rmse"] / a["y0_rmse"]

    # 配对块 bootstrap:同一次抽样里同时重算 model 与 y0,得到增益的 CI
    boot_rmse = {a["tag"]: [] for a in arms}
    boot_gain = {a["tag"]: [] for a in arms}
    for idx in iter_blocks(n, args.block, args.n_boot, seed=args.seed):
        for a in arms:
            m = rmse_on(a["data"]["acc"], idx, lv)
            y = rmse_on(a["data"]["y0"], idx, lv)
            boot_rmse[a["tag"]].append(m)
            boot_gain[a["tag"]].append((1.0 - m / y) * 100.0)

    rows, prof = [], {}
    for a in arms:
        t = a["tag"]
        rows.append({
            "span_km": a["span"], "tag": t, "npz": a["data"]["path"],
            "n_hours": int(n),
            "rmse": a["rmse"], "rmse_ci": ci(boot_rmse[t]),
            "y0_rmse": a["y0_rmse"],
            "gain_pct": a["gain_pct"], "gain_ci": ci(boot_gain[t]),
            "ratio": a["ratio"],
        })
        # 逐层增益(N4):所有 AGL 层,"all" 分层
        levels = []
        for i, z in enumerate(AGL):
            m = rmse_on(a["data"]["acc"], np.arange(n), [i])
            y = rmse_on(a["data"]["y0"], np.arange(n), [i])
            levels.append({"agl": z, "rmse": m, "y0": y,
                           "gain_pct": (1.0 - m / y) * 100.0})
        prof[t] = levels

    lines = ["| 跨度 | 臂 | 小时数 | RMSE (95% CI) | 插值 y0 | 增益 | 增益 95% CI | model/y0 |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append("| {}→1 | `{}` | {} | {:.4f} [{:.4f}, {:.4f}] | {:.4f} | **{:+.1f}%** | "
                     "[{:+.1f}, {:+.1f}] | {:.3f} |".format(
                         int(r["span_km"]), r["tag"], r["n_hours"], r["rmse"],
                         r["rmse_ci"][0], r["rmse_ci"][1], r["y0_rmse"],
                         r["gain_pct"], r["gain_ci"][0], r["gain_ci"][1], r["ratio"]))
    md = "\n".join(lines)

    # 预登记判读(§2 的规则,机械执行)
    gains = [r["gain_pct"] for r in rows]
    span_gap = max(gains) - min(gains)
    overlap = all(not (a["gain_ci"][1] < b["gain_ci"][0] or b["gain_ci"][1] < a["gain_ci"][0])
                  for i, a in enumerate(rows) for b in rows[i + 1:])
    mono = all(gains[i] >= gains[i + 1] for i in range(len(gains) - 1))
    if overlap and span_gap < 3.0:
        verdict = "平台:增益与跨度无关(CI 全重叠,极差 {:.1f} pp < 3 pp)".format(span_gap)
    elif mono and not overlap:
        verdict = "退化:增益单调下降且首尾 CI 不重叠"
    else:
        verdict = ("未落入 §2 判读表:极差 {:.1f} pp,CI {}重叠,单调={}"
                   .format(span_gap, "" if not overlap else "互相", mono))
    md += "\n\n**机械判读**:{}\n".format(verdict)
    print(md)

    out = {"block": args.block, "n_boot": args.n_boot, "seed": args.seed,
           "n_hours": int(n), "levels_agl": AGL, "rows": rows,
           "per_level": prof, "verdict": verdict}
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print("[json] {}".format(args.out_json))
    if args.out_md:
        with open(args.out_md, "w", encoding="utf-8") as f:
            f.write(md + "\n")
        print("[md] {}".format(args.out_md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
