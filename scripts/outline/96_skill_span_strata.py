# -*- coding: utf-8 -*-
"""96_skill_span_strata.py — 把"技巧–跨度"曲线拆到分层(天气型/昼夜/城乡/PBL)。

为什么需要它:4c 的增益平台是**全样本池化**的结果。池化会把"某些层/某些天气型
增益高、另一些低"平均掉。分层看能回答两个问题:
  1) 平台是不是平均出来的假象(比如弱风增益 40%、强风 5%)?
  2) 如果真要"挑一个能讲故事的分层",哪一层是稳的、哪一层是噪声?

口径与 93/cmp_casc 完全相同:主指标 = AGL 10–500 m 矢量 RMSE,
`acc_agl[h, lv, s, 0]` 是格点数 n、`[h, lv, s, 1]` 是平方误差和 se;
rmse = sqrt(Σse / Σn),gain = 1 − rmse_model / rmse_y0。

用法(仓库根目录,纯 numpy):
  python scripts/outline/96_skill_span_strata.py \
      --arm 3:sq3to1_reg:sidequest_scale3x/results \
      --arm 9:p3_arch_reg:results/phase3_arch \
      --arm 27:p4_27to1_reg:results/phase4 \
      --arm 54:p4_54to1_reg:results/phase4 \
      --block 24 --n_boot 2000 \
      --out_json results/phase4/skill_span_strata.json \
      --out_md docs/阶段报告/_skill_span_strata.md
"""
import argparse
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
AGL = [10, 30, 50, 70, 100, 150, 200, 300, 500, 700, 1000]
_STRATA_FALLBACK = ['all', 'day', 'night', 'urban', 'rural', 'weak', 'mid', 'strong',
                    'pbl_low', 'pbl_ent', 'pbl_high']
_SRC = os.path.join(REPO, "scripts", "outline")
if os.path.isdir(_SRC):
    sys.path.insert(0, _SRC)
try:
    from agl_eval_common import STRATA, main_levels_idx  # noqa: E402
except Exception:
    STRATA = _STRATA_FALLBACK
    main_levels_idx = lambda: [i for i, z in enumerate(AGL) if z <= 500]
STRATA_LIST = list(STRATA)
LV = main_levels_idx()


def load_arm(dirs, tag):
    for d in dirs:
        p = os.path.join(d, "{}_perhour.npz".format(tag))
        if os.path.exists(p):
            z = np.load(p, allow_pickle=True)
            if "acc_y0" not in z.files:
                raise SystemExit("{} 没有 acc_y0".format(tag))
            return {"hours": [str(h) for h in z["hours"]],
                    "acc": np.asarray(z["acc_agl"], dtype=np.float64),
                    "y0": np.asarray(z["acc_y0"], dtype=np.float64)}
    raise SystemExit("找不到 {}_perhour.npz".format(tag))


def rmse_stat(acc, idx, si):
    """返回 (n, se) — 池化所有层(10–500 m)与给定小时。"""
    sub = acc[idx][:, LV, si, :]
    return float(sub[..., 0].sum()), float(sub[..., 1].sum())


def iter_blocks(n, block, n_boot, seed=0):
    rng = np.random.default_rng(seed)
    starts = np.arange(0, max(n - block, 0) + 1, 1)
    n_blocks = int(np.ceil(n / block))
    for _ in range(n_boot):
        pick = rng.choice(starts, size=n_blocks, replace=True)
        yield np.concatenate([np.arange(s, s + block) for s in pick])[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True,
                    help="跨度km:tag:目录 (目录可用逗号分隔多个)")
    ap.add_argument("--block", type=int, default=24)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_json", default=None)
    ap.add_argument("--out_md", default=None)
    a = ap.parse_args()

    arms = []
    for spec in a.arm:
        span, tag, dirs = spec.split(":")
        arms.append({"span": float(span), "tag": tag,
                     "data": load_arm([d for d in dirs.split(",") if d], tag)})
    arms.sort(key=lambda r: r["span"])

    n = len(arms[0]["data"]["hours"])
    for r in arms[1:]:
        assert r["data"]["hours"] == arms[0]["data"]["hours"], "hours 不一致"

    rows = []
    for si, sname in enumerate(STRATA_LIST):
        row = {"stratum": sname}
        for r in arms:
            acc, y0 = r["data"]["acc"], r["data"]["y0"]
            nm, sm = rmse_stat(acc, np.arange(n), si)
            ny, sy = rmse_stat(y0, np.arange(n), si)
            rm = np.sqrt(sm / max(nm, 1.0))
            ry = np.sqrt(sy / max(ny, 1.0))
            boots = []
            for idx in iter_blocks(n, a.block, a.n_boot, a.seed):
                m = np.sqrt(acc[idx][:, LV, si, 1].sum() / max(acc[idx][:, LV, si, 0].sum(), 1.0))
                y = np.sqrt(y0[idx][:, LV, si, 1].sum() / max(y0[idx][:, LV, si, 0].sum(), 1.0))
                boots.append((1.0 - m / y) * 100.0)
            row[r["tag"]] = {
                "rmse": float(rm), "y0": float(ry),
                "gain_pct": float((1.0 - rm / ry) * 100.0),
                "gain_ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                "n_cells": float(nm),
            }
        rows.append(row)

    tags = [r["tag"] for r in arms]
    lines = ["| 分层 | " + " | ".join("{} km `{}`".format(int(r["span"]), r["tag"]) for r in arms) + " |",
             "|---" * (len(arms) + 1) + "|"]
    for row in rows:
        cells = []
        for t in tags:
            d = row[t]
            cells.append("{:+.1f}% [{:+.1f}, {:+.1f}]".format(
                d["gain_pct"], d["gain_ci"][0], d["gain_ci"][1]))
        lines.append("| {} | ".format(row["stratum"]) + " | ".join(cells) + " |")
    md = "\n".join(lines)
    print(md)
    if a.out_md:
        with open(a.out_md, "w", encoding="utf-8") as f:
            f.write(md + "\n")
    if a.out_json:
        with open(a.out_json, "w", encoding="utf-8") as f:
            json.dump({"block": a.block, "n_boot": a.n_boot, "rows": rows},
                      f, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
