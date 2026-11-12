# -*- coding: utf-8 -*-
"""98b_t51_bootstrap.py — T5.1 增益的配对块 bootstrap(判据 A 需要 CI)。

主指标与 `98_t51_eval.py` 一致:u/v 23 层的 RMSE(标准化空间),5 个 τ 帧合并。
统计量 gain = 1 − sqrt(Σ SSE_model / Σ n) / sqrt(Σ SSE_li / Σ n)
         = 1 − sqrt(Σ SSE_model / Σ SSE_li)

块 = 24 h(与阶段 4 的 `cmp_casc --block 24` 同口径);test 只有 6 天 ⇒ 只有 6 个块,
这是本任务 CI 宽的根因,脚本会把块数打印出来。

用法:
  python scripts/outline/98b_t51_bootstrap.py \
      --json results/phase5/p5_t51_li_unet/eval.json --n_boot 2000 --seed 0
"""
import argparse
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="results/phase5/p5_t51_li_unet/eval.json")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    with open(a.json, encoding="utf-8") as f:
        r = json.load(f)
    wins = r["per_window"]

    sse_m = np.array([w["sse_model"] for w in wins], dtype=float)
    sse_l = np.array([w["sse_li"] for w in wins], dtype=float)
    # per_window 里的 "hour" 是窗口起始时刻的前 10 个字符(如 20200716T1),日期取前 8 位
    day = np.array([w["hour"][:8] for w in wins])
    days = sorted(set(day.tolist()))
    nb = len(days)

    def gain_of(idx):
        sm, sl = sse_m[idx].sum(), sse_l[idx].sum()
        return 1.0 - np.sqrt(sm / sl)

    point = float(gain_of(np.arange(len(wins))))
    # 以"日"为块:先对每天的窗口求 SSE 和,再对 6 个日块做有放回重抽
    day_m = np.array([sse_m[day == d].sum() for d in days])
    day_l = np.array([sse_l[day == d].sum() for d in days])
    rng = np.random.default_rng(a.seed)
    boots = np.empty(a.n_boot)
    for b in range(a.n_boot):
        pick = rng.integers(0, nb, nb)
        boots[b] = 1.0 - np.sqrt(day_m[pick].sum() / day_l[pick].sum())
    lo, hi = np.percentile(boots, [2.5, 97.5])

    res = {
        "json": a.json, "n_windows": int(len(wins)), "n_blocks": int(nb),
        "block": "24 h (one day per block)",
        "n_boot": a.n_boot, "seed": a.seed,
        "gain_pct": 100.0 * point,
        "ci95_pct": [100.0 * float(lo), 100.0 * float(hi)],
        "significant": bool(lo > 0 or hi < 0),
        "note": ("只有 6 个日块:CI 宽是样本量问题,不是模型问题;"
                 "'CI 含 0'应读作'看不出',不能读作'证明无效'。"),
    }
    print(json.dumps(res, ensure_ascii=False, indent=2))
    out = a.out or os.path.join(os.path.dirname(a.json), "bootstrap.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("已保存:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
