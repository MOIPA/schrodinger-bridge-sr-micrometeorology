#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 6c:确定性(单成员 CRPS = 风速 MAE)vs EDM 两步法的 CRPS 配对块 bootstrap。

为什么需要:
    84_ensemble_eval.py 只在 N>1 时算样本式 CRPS,N=1 直接 raise,所以"确定性侧
    的 CRPS"必须用等价量补:单成员预报的 CRPS 在数学上就等于风速 MAE。本脚本把两侧
    **逐小时**的值从同一份 npz 取出来(acc_maespeed / acc_crps),在日内做配对
    块 bootstrap,回答"CRPS 的改善是否超过抽样噪声"。

口径(冻结,不得改):
    - 指标 = 主指标层(AGL 10–500 m,9 层)逐层值的算术平均,与 summary 的
      crps_speed_main / mae_speed_main 同一定义;
    - 块 = 自然日(24 h),与 4b/4c/5a 一致;中心样本 2000 次,seed 0;
    - 报告 Δ = CRPS_det − CRPS_edm(正数表示 EDM 更好)及其 95% CI。

用法:
    python scripts/outline/106_crps_bootstrap.py \
        --det results/phase4/p4_27to1_reg_detcrps_perhour.npz \
        --edm results/phase4/p4_27to1_edm_crps_perhour.npz \
        --out_json results/phase4/crps_bootstrap.json
"""
import argparse
import json
import os

import numpy as np

MAIN_LEVELS = 9          # AGL 10..500 m
BLOCK = 24
N_BOOT = 2000
SEED = 0


def load_hourly(path, key):
    z = np.load(path, allow_pickle=True)
    if key not in z:
        raise SystemExit("FAIL {}: 缺键 {}（现有键 {}）".format(path, key, list(z.keys())))
    a = np.asarray(z[key], dtype=np.float64)      # (T, 11)
    hours = [str(h) for h in z["hours"]]
    v = a[:, :MAIN_LEVELS].mean(axis=1)           # 主指标层算术平均 -> (T,)
    return hours, v


def day_blocks(hours):
    days = [h[:10] for h in hours]
    uniq = sorted(set(days))
    return uniq, np.array([uniq.index(d) for d in days])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", required=True, help="确定性臂 perhour npz（含 acc_maespeed）")
    ap.add_argument("--edm", required=True, help="EDM 臂 perhour npz（含 acc_crps）")
    ap.add_argument("--out_json", default="results/phase4/crps_bootstrap.json")
    args = ap.parse_args()

    h1, det = load_hourly(args.det, "acc_maespeed")
    h2, edm = load_hourly(args.edm, "acc_crps")
    if h1 != h2:
        raise SystemExit("FAIL: 两臂的 hours 不一致（{} vs {}）".format(len(h1), len(h2)))

    uniq, block_id = day_blocks(h1)
    n_day = len(uniq)
    d = det - edm                                   # 正 = EDM 更好
    obs = float(d.mean())
    rng = np.random.default_rng(SEED)
    boots = np.empty(N_BOOT)
    for i in range(N_BOOT):
        pick = rng.integers(0, n_day, n_day)
        idx = np.concatenate([np.nonzero(block_id == b)[0] for b in pick])
        boots[i] = d[idx].mean()
    lo, hi = np.percentile(boots, [2.5, 97.5])

    rel = obs / float(det.mean()) * 100.0
    out = {
        "det_npz": args.det, "edm_npz": args.edm,
        "n_hours": len(h1), "n_day_blocks": n_day, "days": uniq,
        "metric": "AGL 10-500 m 逐层算术平均（与 summary 的 *_main 同定义）",
        "det_mae_speed": float(det.mean()),
        "edm_crps_speed": float(edm.mean()),
        "delta": obs, "delta_ci95": [float(lo), float(hi)],
        "delta_pct_of_det": rel,
        "significant": bool(lo > 0 or hi < 0),
        "block": BLOCK, "n_boot": N_BOOT, "seed": SEED,
        "note": "Δ = det − edm，正数表示 EDM 的 CRPS 更低；块 = 自然日。",
    }
    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)

    print("确定性 CRPS(等价 MAE) : {:.4f}".format(out["det_mae_speed"]))
    print("EDM CRPS               : {:.4f}".format(out["edm_crps_speed"]))
    print("Δ = det − edm          : {:.4f}  95% CI [{:.4f}, {:.4f}]  相对 {:.1f}%".format(
        obs, lo, hi, rel))
    print("块数 = {}（天）  显著 = {}".format(n_day, out["significant"]))
    print("写出", args.out_json)


if __name__ == "__main__":
    main()
