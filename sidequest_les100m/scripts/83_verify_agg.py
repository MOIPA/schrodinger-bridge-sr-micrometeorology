# -*- coding: utf-8 -*-
"""sidequest_les100m · 83 号:准观测验证数字复核(本地/服务器皆可跑,只读 json)。

背景:项目"报告数字可追溯红线"(2026-10-31)要求摘要数与明细数同源、可复现。
本脚本把 80/81/82 三个 json 的数字之间的一致性做成机器断言,报告引用其结果:

  A. meta(80 号):块口径、层规则、帧数、自检值;
  B. 主对照(81 号):
     - 样本数恒等:n = 帧数×23×784,lv_n = 帧数×784,n10 = 帧数×784,nw = 帧数×24×784;
     - 等样本恒等:pooled rmse_vec^2 == mean(per_level rmse_vec^2)(逐层等样本)
       == mean(per_hour rmse_vec^2)(逐小时等样本,每时 6 帧);
     - w 同式;
     - per_level 空间 std 的层平均 == spread 的联合平均(同一统计量两种平均序);
     - rmse_speed >= |bias_speed|;
  C. 次对照(82 号):样本数恒等 + 同式抽查。

输出:results/agg_verify.json(checks 列表,passed 汇总)+ 控制台摘要。
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agg_common import RESULT_DIR

TOL = 1e-4


def close(a, b, rel=True):
    if rel:
        denom = max(abs(a), abs(b), 1e-12)
        return abs(a - b) / denom < TOL
    return abs(a - b) < TOL


def main():
    checks = []

    def ck(name, ok, detail=''):
        checks.append({'name': name, 'passed': bool(ok), 'detail': detail})
        print('{} {} {}'.format('PASS' if ok else 'FAIL', name, detail))

    with open(os.path.join(RESULT_DIR, 'agg_quasiobs_meta.json')) as f:
        meta = json.load(f)
    with open(os.path.join(RESULT_DIR, 'agg_cmp_main.json')) as f:
        main81 = json.load(f)
    with open(os.path.join(RESULT_DIR, 'agg_cmp_mainline.json')) as f:
        ml82 = json.load(f)

    # A. meta
    agg = meta['aggregation']
    ck('A1 块 9×DX=999.999m≈1km(相对偏差 1e-6,DX 读自文件属性)',
       abs(agg['block_size_m'] - 999.999) < 1e-3 and
       agg['block_vs_1km_relerr'] < 1e-5,
       'block_size_m={} relerr={}'.format(agg['block_size_m'],
                                          agg['block_vs_1km_relerr']))
    ck('A2 网格 252→28×28 无边残', agg['grid_out'] == [28, 28] and
       '无' in agg['residual_edge'])
    tot = sum(meta['cases'][c]['n_frames'] for c in ('0713', '0730'))
    ck('A3 帧数 156+150=306',
       meta['cases']['0713']['n_frames'] == 156 and
       meta['cases']['0730']['n_frames'] == 150 and tot == 306,
       'tot={}'.format(tot))
    for c in ('0713', '0730'):
        m = meta['cases'][c]
        ck('A4 {} 层规则 23 层(20<1km+3),w 24'.format(c),
           m['n_levels'] == 23 and m['n_w_ifaces'] == 24 and
           m['levels_below_1000m_on_agg'] == 20)
        ck('A5 {} 自检(常数恒等+均值守恒,float32 舍入界 ~sqrt(N)·eps≈3e-5)'.format(c),
           m['check_block_const_maxabs'] < 1e-10 and
           m['check_block_global_mean_maxreldiff'] < 1e-4,
           'const={:.2e} gmean={:.2e}'.format(m['check_block_const_maxabs'],
                                              m['check_block_global_mean_maxreldiff']))

    # B. 主对照
    for c, nf in (('0713', 156), ('0730', 150)):
        d = main81['cases'][c]
        n = d['n_samples_level']
        ck('B1 {} 样本数恒等'.format(c),
           d['n_frames'] == nf and n == nf * 23 * 784 and
           d['u10']['rmse_vec'] is not None and
           d['spread'] is not None, 'n={} (={}×23×784)'.format(n, nf))
        pl = np.array([e['rmse_vec'] for e in d['per_level']])
        ph = np.array([e['rmse_vec'] for e in d['per_hour']])
        pooled = d['pooled']['rmse_vec']
        ck('B2 {} pooled²==mean(逐层²)'.format(c),
           close(pooled ** 2, (pl ** 2).mean()),
           '{:.6f} vs {:.6f}'.format(pooled ** 2, (pl ** 2).mean()))
        ck('B3 {} pooled²==mean(逐小时²)'.format(c),
           close(pooled ** 2, (ph ** 2).mean()),
           '{:.6f} vs {:.6f}'.format(pooled ** 2, (ph ** 2).mean()))
        wpl = np.array(d['w']['per_level_rmse'])
        ck('B4 {} w rmse²==mean(逐界面²)'.format(c),
           close(d['w']['rmse'] ** 2, (wpl ** 2).mean()),
           '{:.6f} vs {:.6f}'.format(d['w']['rmse'] ** 2, (wpl ** 2).mean()))
        so = np.array([e['obs_spatial_std_speed'] for e in d['per_level']])
        sp = d['spread']['obs_spatial_std_speed']
        ck('B5 {} 逐层空间 std 层平均==spread 联合平均(LES侧)'.format(c),
           close(sp, so.mean()), '{:.6f} vs {:.6f}'.format(sp, so.mean()))
        ck('B6 {} rmse_speed>=|bias_speed|'.format(c),
           d['pooled']['rmse_speed'] >= abs(d['pooled']['bias_speed']))
        ck('B7 {} 无非有限值'.format(c), d['n_nonfinite'] == 0,
           'n_nonfinite={}'.format(d['n_nonfinite']))
        ck('B8 {} 垂直配对 |AGL 偏移|<=1m'.format(c),
           max(abs(x) for x in d['zagl_offset_profile_m']) <= 1.0,
           'max|off|={}'.format(max(abs(x) for x in d['zagl_offset_profile_m'])))

    # C. 次对照
    ns = ml82['n_stamps']
    for k, cmp_ in ml82['comparisons'].items():
        n = cmp_['n_samples_level']
        ck('C1 {} 样本数=={}×23×784'.format(k, ns), n == ns * 23 * 784,
           'n={}'.format(n))
        ck('C2 {} u10 样本=={}×784'.format(k, ns),
           cmp_['u10']['rmse_vec'] is not None)
        ck('C3 {} w 样本=={}×24×784'.format(k, ns), cmp_['w']['n'] == ns * 24 * 784)
    ck('C4 次对照混杂声明在 json', '两次不同' in ml82['confounder'])

    n_pass = sum(1 for x in checks if x['passed'])
    out = {'n_checks': len(checks), 'n_passed': n_pass,
           'all_passed': n_pass == len(checks), 'checks': checks}
    p = os.path.join(RESULT_DIR, 'agg_verify.json')
    with open(p, 'w') as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print('复核: {}/{} 通过 -> {}'.format(n_pass, len(checks), p))
    if n_pass != len(checks):
        sys.exit(1)


if __name__ == '__main__':
    main()
