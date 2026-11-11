# -*- coding: utf-8 -*-
"""O1′ 决策检查:54 km(隔点抽样)与 27 km 的**插值基线 y0** 在同一官方口径下差多少。

动机(2026-11-11):
  54 km 粗端是用 `23_synth_coarse54.py` 在 27 km 网格上隔点抽样合成的,它**保留**了
  d01 这场模拟的状态,只把采样密度减半。若 y0 几乎不变,说明"跨度曲线"里 y0 的增长
  主要来自粗端**模拟本身**的误差(不同嵌套域),而不是插值距离——那么 O1′ 只是
  "同状态下的采样敏感性",信息量与另三点不同,要不要花 35 min GPU 就该先看这个数。

做法:借 84_ensemble_eval 的官方评估链(`evaluate` + `acc_y0`),把"模型"设成 y0,
  只读它顺手写下的 acc_y0 累加量,再用同一个 pooled_rmse(主指标 10–500 m)算 y0。

用法(登录节点,CPU):
  python scripts/outline/23b_y0_span_check.py \
      --config 27to1:configs/深圳/phase4/config_wind_canvas_p4_27to1_reg.yml \
      --config 54to1:configs/深圳/phase4/config_wind_canvas_p4_54to1_reg.yml \
      --out results/phase4/y0_span_check.json
"""
import argparse
import importlib.util
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)


def load_84():
    spec = importlib.util.spec_from_file_location('ev84', os.path.join(HERE, '84_ensemble_eval.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', action='append', required=True, help='tag:配置文件')
    ap.add_argument('--split', default='test')
    ap.add_argument('--out', default='results/phase4/y0_span_check.json')
    ap.add_argument('--tmp_dir', default='/tmp/y0_span_check')
    args = ap.parse_args()

    ev = load_84()
    os.makedirs(args.tmp_dir, exist_ok=True)
    rows = []
    for item in args.config:
        tag, cfg_path = item.split(':', 1)
        config = ev.load_dataset_config(cfg_path)
        loader = ev.build_loader(config, args.split)
        ctx = ev.build_static_ctx(config, 'cpu')

        # "模型" = y0 本身;evaluate 顺手把 y0 的逐时累加量写进 npz 的 acc_y0。
        def predictor(bi, y0_pad, x_pad):
            return y0_pad[None]

        ev.evaluate(tag + '_y0only', 'reg', config, loader, ctx, predictor,
                    out_dir=args.tmp_dir, out_suffix='', n_ensemble=1,
                    split=args.split, weights='model', verbose=False,
                    meta={'config_path': cfg_path})
        with np.load(os.path.join(args.tmp_dir, tag + '_y0only_perhour.npz')) as z:
            acc = z['acc_y0'].sum(axis=0)
            n_h = int(z['hours'].size)
        rmse, n_cells = ev.pooled_rmse(acc, 'all', ev.main_levels_idx())
        rows.append({'tag': tag, 'n_hours': n_h, 'y0_main_rmse': float(rmse),
                     'n_cells': int(n_cells),
                     'coarse_shape': [int(v) for v in ctx['statics'].d['regrid_shape_mass']]})
        print('{:<8s} n_h={} y0_main_rmse={:.6f} coarse_shape={}'.format(
            tag, n_h, rmse, rows[-1]['coarse_shape']))

    if len(rows) >= 2:
        base = rows[0]['y0_main_rmse']
        for r in rows[1:]:
            r['delta_vs_first'] = r['y0_main_rmse'] - base
            r['pct_vs_first'] = 100.0 * (r['y0_main_rmse'] / base - 1.0)
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as fh:
        json.dump({'note': 'y0 用 84 官方链的 acc_y0 累加量,主指标 AGL 10-500 m 矢量 RMSE',
                   'rows': rows}, fh, ensure_ascii=False, indent=1)
    print(json.dumps(rows, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
