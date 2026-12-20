# -*- coding: utf-8 -*-
"""sidequest_les100m · 30 号:预登记切分(在服务器运行)。

主线 scripts/outline/30_blocks_and_split.py 的 split.json 结构同构,但切分依据
不再是"逐日指标最优分段",而是 sidequest 预登记(docs/预登记_les100m.md §2,已冻结):
  训练 = 07-13 个例前 21 h(07-13 00:00 .. 21:00,不含)      126 帧(21×6)
  验证 = 07-13 个例末 5 h(07-13 21:00 .. 07-14 02:00,不含)   30 帧(5×6)
  测试 = 07-30 个例全 25 h(07-30 01:00 .. 07-31 02:00,不含)  150 帧(25×6)
10 分钟对齐:每小时的 HH:00/10/20/30/40/50 帧。

hours 口径与主线一致(整点 'YYYY-MM-DDTHH:MM:00' 列表,即各小时首帧时刻);
帧级展开由 frame_plan() 承担。原子写(主线同法)。
"""
import argparse
import json
import os
import sys
from datetime import datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from les_common import OUT_COARSE, OUT_STATIC, OUT_TARGET, SPLIT_SPEC, ensure_dir, frame_plan


def main():
    ap = argparse.ArgumentParser(description="sidequest 预登记切分(主线 30 号同构)")
    ap.add_argument("--out_json", default=os.path.join(OUT_STATIC, "split.json"))
    ap.add_argument("--coarse_dir", default=OUT_COARSE)
    ap.add_argument("--target_dir", default=OUT_TARGET)
    args = ap.parse_args()

    plan = frame_plan()
    counts = {k: len(v) for k, v in plan.items()}
    expected = {'train': 126, 'valid': 30, 'test': 150}
    assert counts == expected, "帧计划 {} != 预登记 {}".format(counts, expected)

    blocks = []
    fmt = '%Y-%m-%dT%H:%M:%S'
    hour_fmt = '%Y-%m-%dT%H:00:00'
    for bi, split_name in enumerate(('train', 'valid', 'test')):
        spec = SPLIT_SPEC[split_name]
        frames = plan[split_name]
        t0 = frames[0][0]
        t1 = frames[-1][0]
        blocks.append({
            'idx': int(bi),
            'start': t0.strftime(hour_fmt),
            'end': t1.strftime(hour_fmt),
            'n_days': int(spec['hours'] // 24),
            'n_hours': int(spec['hours']),
            'case': spec['case'],
            'split': split_name,
            'indicators': {},  # 主线是逐日天气指标分段;本试点按预登记冻结切分,无指标
        })

    hours = {'train': [], 'valid': [], 'test': []}
    for split_name, frames in plan.items():
        seen = set()
        for dt, *_ in frames:
            hk = dt.strftime(hour_fmt)
            if hk not in seen:
                seen.add(hk)
                hours[split_name].append(dt.strftime(fmt))
        hours[split_name].sort()

    import glob as _glob
    fine_files = len(_glob.glob(os.path.join(args.target_dir, "f_*_*.npz")))
    coarse_files = len(_glob.glob(os.path.join(args.coarse_dir, "c_*_*.npz")))
    tot_h = sum(len(hours[k]) for k in hours)

    split = {
        'generated': datetime.now().strftime('%Y-%m-%dT%H:%M:%S'),
        'method': 'sidequest 预登记切分(冻结):07-13 前 21 h 训练 / 末 5 h 验证 / '
                  '07-30 全 25 h 测试;10 分钟对齐(HH:00/10/20/30/40/50);'
                  '非主线的逐日指标分段',
        'indicator_scheme': None,
        'ratios_target': None,
        'ratios_actual': {'train': len(hours['train']) / tot_h,
                          'valid': len(hours['valid']) / tot_h,
                          'test': len(hours['test']) / tot_h},
        'blocks': blocks,
        'hours': hours,
        'counts': {'coarse_hours': {k: len(v) for k, v in hours.items()},
                   'frames_10min': counts,
                   'fine_files_total': fine_files,
                   'coarse_files_total': coarse_files},
        'note': '时间戳(UTC)以粗端 meso d04 与 LES 逐帧对齐为准(frame_plan 硬校验);'
                'hours 为各小时首帧时刻;10 分钟帧由 Dataset 侧按 hour+minute 展开',
    }
    ensure_dir(os.path.dirname(args.out_json))
    tmp = args.out_json + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(split, f, indent=2, ensure_ascii=False, default=str)
    os.rename(tmp, args.out_json)   # 原子落盘(主线同法)
    print("写出: " + args.out_json)
    print("小时数: " + json.dumps(split['counts']['coarse_hours']))
    print("10 分钟帧: " + json.dumps(counts))
    print("train 首/末小时: {} / {}".format(hours['train'][0], hours['train'][-1]))
    print("valid 首/末小时: {} / {}".format(hours['valid'][0], hours['valid'][-1]))
    print("test  首/末小时: {} / {}".format(hours['test'][0], hours['test'][-1]))


if __name__ == "__main__":
    main()
