#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""sidequest_les100m · 76 号:A3 vs A1 配对块 bootstrap(CRPS 差的 95% CI)。

主线 scripts/outline/106_crps_bootstrap.py 的 sidequest 版,口径对齐处:
- det = A1 确定性风速 MAE(单成员预报的 CRPS 即等于它,主线 6c 确定性臂口径),
  edm = A3 集合 fair CRPS(Hersbach 2000,84 号 crps_sample);
- 两者来自 75 号同一次评估循环(同一批帧、同一骨干前向),配对天然对齐;
- 逐帧值 = (T,11) 数组在前 9 个主指标层(10–500 m)上算术平均(106 号 a[:, :9] 同式;
  sidequest TARGET_AGL = [10,30,50,70,100,150,200,300,500,700,1000],前 9 层即主指标层,
  与 main_levels_idx() 一致,此处再按 main_levels_idx() 显式核对);
- 与主线的唯一差异:块 = 自然小时(小时字符串前 13 位)而非自然日 —— 预登记 §3 P3
  写死"块=小时,2000 次,seed 0"(主线 6c 为自然日块,块大小 24 帧;sidequest 测试
  150 帧为 10 分钟间隔,每块 6 帧,块数更多);
- Δ = det − edm,正数表示 A3 的 CRPS 更低(更好);CI = bootstrap 分布的
  2.5/97.5 百分位(default_rng(0),2000 次)。
- 注意:LES 为模式输出,参考真值为项目自建口径(非观测)。

用法(任意有 numpy 的环境):
  python sidequest_les100m/scripts/76_crps_bootstrap_a3.py \
      --npz sidequest_les100m/results/a3_perhour.npz \
      --out sidequest_les100m/results/a3_crps_bootstrap.json
"""
import argparse
import json
import pathlib
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))                          # agl_eval_common 内 from src.* 需要
sys.path.insert(0, str(REPO / "scripts" / "outline"))
from agl_eval_common import TARGET_AGL, main_levels_idx  # noqa: E402


def load_hourly(path, key):
    """读 perhour npz 的 (T,11) 累计量;主指标 9 层算术平均 → 逐帧值 (T,)。"""
    z = np.load(path, allow_pickle=False)
    a = np.asarray(z[key], dtype=np.float64)
    hours = [str(h) for h in z['hours']]
    assert a.ndim == 2 and a.shape[1] == len(TARGET_AGL), (
        "{} 形状 {} != (T,11)".format(key, a.shape))
    m_idx = main_levels_idx()
    assert m_idx == list(range(9)), "主指标层不是前 9 层,需改 106 同式切片"
    v = a[:, m_idx].mean(axis=1)
    return hours, v


def main():
    ap = argparse.ArgumentParser(description="A3 vs A1 CRPS 配对块 bootstrap")
    ap.add_argument("--npz", required=True, help="75 号产物 a3_perhour.npz")
    ap.add_argument("--out", required=True, help="输出 json 路径")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    h_det, det = load_hourly(args.npz, "acc_maespeed_det")   # A1 确定性风速 MAE
    h_edm, edm = load_hourly(args.npz, "acc_crps")           # A3 集合 CRPS
    assert h_det == h_edm, "两臂帧序列不一致(75 号同循环产出,不应发生)"
    T = len(h_det)

    d = det - edm                                          # 正 = A3 更好
    d0 = float(d.mean())
    blocks = {}
    for i, h in enumerate(h_det):
        blocks.setdefault(h[:13], []).append(i)             # 自然小时块
    block_list = [np.asarray(v) for v in blocks.values()]
    n_blocks = len(block_list)
    block_sizes = sorted(int(len(b)) for b in block_list)

    rng = np.random.default_rng(args.seed)
    boots = np.empty(args.n_boot)
    for b in range(args.n_boot):
        idx = np.concatenate([block_list[j]
                              for j in rng.integers(0, n_blocks, n_blocks)])
        boots[b] = d[idx].mean()
    lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))

    out = {
        "npz": args.npz,
        "n_frames": T,
        "det_arm": "a1_deterministic (backbone forward, mae of wind speed)",
        "edm_arm": "a3_two_step ensemble (fair CRPS, Hersbach 2000)",
        "det_mae_speed": float(det.mean()),
        "edm_crps_speed": float(edm.mean()),
        "delta": d0,
        "delta_ci95": [lo, hi],
        "delta_pct_of_det": float(100.0 * d0 / det.mean()),
        "significant": bool(lo > 0 or hi < 0),
        "note": "Δ = det − edm,正数表示 A3 的 CRPS 更低;块 = 自然小时(预登记 §3 P3:"
                "块=小时,2000 次,seed 0);口径出处:主线 106_crps_bootstrap.py "
                "(阶段 6c),逐帧值 = (T,11) 主指标 9 层算术平均。",
        "n_day_blocks": n_blocks,
        "block": "hour",
        "block_sizes": block_sizes,
        "n_boot": args.n_boot,
        "seed": args.seed,
        "hours_first": h_det[0],
        "hours_last": h_det[-1],
        "truth_note": "LES 为模式输出,参考真值为项目自建口径(非观测)",
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print("det (A1 MAE speed)     : {:.4f}".format(out["det_mae_speed"]))
    print("edm (A3 CRPS)          : {:.4f}".format(out["edm_crps_speed"]))
    print("Δ = det − edm          : {:.4f}  95% CI [{:.4f}, {:.4f}]  相对 {:.1f}%".format(
        d0, lo, hi, out["delta_pct_of_det"]))
    print("显著(CI 不含 0)       : {}".format(out["significant"]))
    print("块数(小时)            : {} (块大小 {})".format(n_blocks, block_sizes))
    print("写出 {}".format(args.out))


if __name__ == "__main__":
    main()
