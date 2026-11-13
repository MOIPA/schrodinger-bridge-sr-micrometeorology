# -*- coding: utf-8 -*-
"""93b_cv_folds.py — 四折 CV 的逐折增益与判据核对。

与 93_skill_span_curve.py 的区别:93 要求各臂**同一批时次**才能画一张图;四折
的 test 天各不相同,不能那样比。这里改为**逐折各算各的**:

  gain_f = 1 − RMSE_model / RMSE_y0   (该折自己的 168 h 与自己的 y0)

再按 docs/阶段4e_四折CV_方案.md §4 的冻结判据机械核对:
  |mean − 28.1%| ≤ 2 pp、range ≤ 4 pp、四折都 > 20%。

用法:
  python scripts/outline/93b_cv_folds.py --dirs results/phase4 \
      --tags p4_cv27to1_f1,p4_cv27to1_f2,p4_cv27to1_f3,p4_cv27to1_f4 \
      --block 24 --n_boot 2000 --out_json results/phase4/cv_folds_gain.json
"""
import argparse
import importlib.util
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("s93", os.path.join(HERE, "93_skill_span_curve.py"))
_s93 = importlib.util.module_from_spec(_spec)
_argv_backup = list(sys.argv)          # 备份真实参数
sys.argv = [sys.argv[0]]               # import 期间屏蔽,避免被模块级 argparse 读到
_spec.loader.exec_module(_s93)
sys.argv = _argv_backup                # 恢复,供下面的 main() 解析

BASELINE_GAIN = 28.1   # 单划分 p4_27to1_reg 的增益(%)
TOL_MEAN = 2.0         # pp
TOL_RANGE = 4.0        # pp
MIN_GAIN = 20.0        # %


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", default="results/phase4")
    ap.add_argument("--tags", required=True)
    ap.add_argument("--block", type=int, default=24)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_json", default="results/phase4/cv_folds_gain.json")
    args = ap.parse_args()

    dirs = [d.strip() for d in args.dirs.split(",") if d.strip()]
    tags = [t.strip() for t in args.tags.split(",") if t.strip()]

    rows = []
    for tag in tags:
        d = _s93.load_arm(dirs, tag)
        n = len(d["hours"])
        lv = _s93.main_levels_idx()
        idx = np.arange(n)
        rmse_m = [_s93.rmse_on(d["acc"], idx, l) for l in lv]
        rmse_y = [_s93.rmse_on(d["y0"], idx, l) for l in lv]
        # 主指标:AGL 10–500 m 的矢量 RMSE(全部主层聚合成一个数)
        m = float(np.sqrt(np.mean([r ** 2 for r in rmse_m])))
        y = float(np.sqrt(np.mean([r ** 2 for r in rmse_y])))
        gain = 100.0 * (1.0 - m / y)

        boots = []
        for sel in _s93.iter_blocks(n, args.block, args.n_boot, args.seed):
            mb = float(np.sqrt(np.mean([_s93.rmse_on(d["acc"], sel, l) ** 2 for l in lv])))
            yb = float(np.sqrt(np.mean([_s93.rmse_on(d["y0"], sel, l) ** 2 for l in lv])))
            boots.append(100.0 * (1.0 - mb / yb))
        lo, hi = _s93.ci(np.array(boots))

        rows.append({"tag": tag, "n_hours": n, "rmse_model": round(m, 4),
                     "rmse_y0": round(y, 4), "gain_pct": round(gain, 2),
                     "gain_ci": [round(lo, 2), round(hi, 2)]})
        print("| {} | {} | {:.4f} | {:.4f} | **{:+.2f}%** | [{:+.2f}, {:+.2f}] |".format(
            tag, n, m, y, gain, lo, hi))

    gains = [r["gain_pct"] for r in rows]
    mean = float(np.mean(gains))
    rng = float(max(gains) - min(gains))
    ok_mean = abs(mean - BASELINE_GAIN) <= TOL_MEAN
    ok_range = rng <= TOL_RANGE
    ok_min = min(gains) > MIN_GAIN
    verdict = "稳健" if (ok_mean and ok_range and ok_min) else ("需修订" if (not ok_min or rng > 6) else "稳健但离散")

    print("\n[汇总] mean {:.2f}% / range {:.2f} pp / 最小 {:.2f}%".format(mean, rng, min(gains)))
    print("[判据] |mean−{:.1f}|≤{:.0f}pp → {} ; range≤{:.0f}pp → {} ; 全部>{}% → {}".format(
        BASELINE_GAIN, TOL_MEAN, ok_mean, TOL_RANGE, ok_range, MIN_GAIN, ok_min))
    print("[判读] {}".format(verdict))

    if args.out_json:
        os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump({"rows": rows, "mean": round(mean, 2), "range_pp": round(rng, 2),
                       "criteria": {"baseline_gain": BASELINE_GAIN, "tol_mean_pp": TOL_MEAN,
                                    "tol_range_pp": TOL_RANGE, "min_gain_pct": MIN_GAIN},
                       "checks": {"mean_ok": ok_mean, "range_ok": ok_range, "min_ok": ok_min},
                       "verdict": verdict}, f, ensure_ascii=False, indent=1)
        print("[写出] {}".format(args.out_json))


if __name__ == "__main__":
    main()
