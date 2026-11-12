# -*- coding: utf-8 -*-
"""24_make_folds.py — 为"扩 test 样本"建四折按日交叉验证的 split。

为什么需要它:现有 test 只有 6 天(144 h),块 bootstrap 只有 6 个独立样本,
增益 CI 宽 ±11 pp,导致"平台""迁移"这类结论只能写"无法区分"。扩样本不能靠编数据
(只有 2020-07 一个月),只能**换划分**:把 7/04–7/31 的 28 天切成 4 个连续 7 天块,
每块各当一次 test,其余 21 天训练。

设计(写在结果之前,判据见 `docs/阶段4e_四折CV_方案.md`):
  - valid 固定 07-01..07-03(不参与任何 fold 的 test),减少"验证集也在变"的混淆;
  - test = 某一块 7 天(168 h),train = 其余 21 天(504 h);
  - 四块连续、互不重叠,覆盖 07-04..07-31 全部 28 天;
  - 标准化 σ 沿用基座 `prepare_npz_outline_static_d01` 的 normalize_config.json
    (在 train 侧算的),**不随 fold 重算** —— 这是已知的小泄漏,写进报告局限。

用法(服务器仓库根):
  python scripts/outline/24_make_folds.py --base prepare_npz_outline_static_d01 \
      --out_prefix prepare_npz_outline_static_d01_cv --n_folds 4 --days_per_fold 7
"""
import argparse
import json
import os
import shutil
from collections import Counter

DAYS_ALL = ["2020-07-%02d" % d for d in range(1, 32)]
VALID_DAYS = ["2020-07-01", "2020-07-02", "2020-07-03"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="prepare_npz_outline_static_d01")
    ap.add_argument("--out_prefix", default="prepare_npz_outline_static_d01_cv")
    ap.add_argument("--n_folds", type=int, default=4)
    ap.add_argument("--days_per_fold", type=int, default=7)
    args = ap.parse_args()

    base = args.base
    with open(os.path.join(base, "split.json"), encoding="utf-8") as f:
        src = json.load(f)

    pool_days = [d for d in DAYS_ALL if d not in VALID_DAYS]
    need = args.n_folds * args.days_per_fold
    if need > len(pool_days):
        raise SystemExit(f"天数不够:需要 {need},可用 {len(pool_days)}")
    pool_days = pool_days[:need]

    folds = [pool_days[i * args.days_per_fold:(i + 1) * args.days_per_fold]
             for i in range(args.n_folds)]

    for k, test_days in enumerate(folds, start=1):
        out = f"{args.out_prefix}{k}"
        os.makedirs(out, exist_ok=True)
        for fn in ("statics.npz", "normalize_config.json"):
            s = os.path.join(base, fn)
            if os.path.exists(s):
                shutil.copy2(s, os.path.join(out, fn))

        test_set = set(test_days)
        hours = {"train": [], "valid": [], "test": []}
        for day, hs in _by_day(src["hours"]):
            if day in test_set:
                hours["test"].extend(hs)
            elif day in VALID_DAYS:
                hours["valid"].extend(hs)
            else:
                hours["train"].extend(hs)
        for name in hours:
            hours[name].sort()

        split = {
            "generated": src.get("generated"),
            "method": "四折按日交叉验证(24_make_folds.py):连续 7 天块轮换当 test,valid 固定 07-01..03",
            "indicator_scheme": src.get("indicator_scheme"),
            "ratios_target": None,
            "ratios_actual": {k2: round(len(v) / max(1, sum(len(x) for x in hours.values())), 4)
                              for k2, v in hours.items()},
            "folds": {"n_folds": args.n_folds, "fold": k,
                      "test_days": test_days, "valid_days": VALID_DAYS},
            "blocks": [{"fold": k, "test_days": test_days}],
            "hours": hours,
            "counts": {k2: len(v) for k2, v in hours.items()},
            "note": "由 24_make_folds.py 从基座 split 重建;时间戳口径不变(UTC)",
        }
        with open(os.path.join(out, "split.json"), "w", encoding="utf-8") as f:
            json.dump(split, f, ensure_ascii=False, indent=1)
        print(f"{out}: train {len(hours['train'])} / valid {len(hours['valid'])} / "
              f"test {len(hours['test'])}  ({test_days[0]}..{test_days[-1]})")


def _by_day(hours):
    buckets = {}
    for h in hours["train"] + hours["valid"] + hours["test"]:
        buckets.setdefault(h[:10], []).append(h)
    return sorted(buckets.items())


if __name__ == "__main__":
    main()
