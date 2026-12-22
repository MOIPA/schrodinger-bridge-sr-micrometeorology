# -*- coding: utf-8 -*-
"""sidequest_les100m · 82 号:次对照(有混杂,只作参考)——主线 1 km 系 vs LES1km 准观测。

对象(0730 个例,主线 test 日,25 个整点:07-30 01:00..07-31 01:00):
  (a) mainline d04(meso_202007_myj wrfout,直接读 U/V/W/U10/V10)
      → 去交错 → regrid_weights 双线性到 agg 28×28 → vs LES1km;
  (b) 主线 27→1 产品 results/phase4/case_dump/d_*.npz(SR 确定性输出,reg N=1,
      23 层/24 界面 + u10/v10 画布)→ 去交错(同管线)→ vs LES1km;
  (c) 同管线下 |产品 − mainline d04|(产品对自身真值,供三角分解)。

混杂因子(显式):case-meso(LES 同 run 的 d04)与 mainline-meso 是**两次不同的
WRF run**,run 间差(边值/参数/积分)混入 (a)/(b) 的数字,故只作参考,不进判读。

输出:results/agg_cmp_mainline.json(全部数字带键;含 confounder 声明)。
红线:LES 是模式输出;"准观测"为项目自建口径——LES 是模式,非观测。

运行:python sidequest_les100m/scripts/82_cmp_mainline.py
"""
import argparse
import json
import os
import sys
from datetime import datetime, timedelta

import numpy as np
from netCDF4 import Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agg_common import (RESULT_DIR, REPO, SQ_ROOT, apply_regrid, block_mean,
                        destag_x, destag_y, regrid_weights)
from les_common import SCHEME, stamp

NPZ_DIR = os.path.join(SQ_ROOT, 'prepare_npz_les100m')
MAINLINE_D04 = '/data/shared/Data_WRFout/case01_Shenzhen/meso_202007_myj'
CASE_DUMP = os.path.join(REPO, 'results', 'phase4', 'case_dump')
NLEV = 23
NWL = 24
KEYS = ('du2', 'dv2', 'dspd2', 'du', 'dv', 'dspd')


def r6(x):
    return round(float(x), 6)


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    return o


def accum(dst, du, dv, dspd):
    dst['du2'] += float((du * du).sum())
    dst['dv2'] += float((dv * dv).sum())
    dst['dspd2'] += float((dspd * dspd).sum())
    dst['du'] += float(du.sum())
    dst['dv'] += float(dv.sum())
    dst['dspd'] += float(dspd.sum())


class Acc:
    def __init__(self):
        self.s = dict.fromkeys(KEYS, 0.0)
        self.n = 0
        self.s10 = dict.fromkeys(KEYS, 0.0)
        self.n10 = 0
        self.w2 = 0.0
        self.wsum = 0.0
        self.nw = 0
        self.lv = [dict.fromkeys(KEYS, 0.0) for _ in range(NLEV)]
        self.lv_n = 0
        self.n_nonfinite = 0

    def add(self, ou, ov, pu, pv, ou10, ov10, pu10, pv10, ow=None, pw=None):
        ou = np.asarray(ou, dtype=np.float64).reshape(NLEV, -1)
        ov = np.asarray(ov, dtype=np.float64).reshape(NLEV, -1)
        pu = np.asarray(pu, dtype=np.float64).reshape(NLEV, -1)
        pv = np.asarray(pv, dtype=np.float64).reshape(NLEV, -1)
        o10u = np.asarray(ou10, dtype=np.float64).ravel()
        o10v = np.asarray(ov10, dtype=np.float64).ravel()
        p10u = np.asarray(pu10, dtype=np.float64).ravel()
        p10v = np.asarray(pv10, dtype=np.float64).ravel()
        assert ou.shape == pu.shape == (NLEV, 784), (ou.shape, pu.shape)
        assert o10u.size == o10v.size == p10u.size == p10v.size == 784
        self.n_nonfinite += int((~np.isfinite(pu)).sum() +
                                 (~np.isfinite(p10u)).sum())
        du, dv = pu - ou, pv - ov
        dspd = np.hypot(pu, pv) - np.hypot(ou, ov)
        self.n += ou.size
        accum(self.s, du, dv, dspd)
        du10, dv10 = p10u - o10u, p10v - o10v
        d10spd = np.hypot(p10u, p10v) - np.hypot(o10u, o10v)
        self.n10 += o10u.size
        accum(self.s10, du10, dv10, d10spd)
        for k in range(NLEV):
            accum(self.lv[k], du[k], dv[k], dspd[k])
        self.lv_n += ou.shape[1]
        if ow is not None and pw is not None:
            dw = np.asarray(pw, dtype=np.float64).ravel() - \
                np.asarray(ow, dtype=np.float64).ravel()
            self.nw += dw.size
            self.w2 += float((dw * dw).sum())
            self.wsum += float(dw.sum())


def pooled(s, n):
    return {
        'rmse_vec': r6(np.sqrt((s['du2'] + s['dv2']) / n)),
        'rmse_speed': r6(np.sqrt(s['dspd2'] / n)),
        'bias_u': r6(s['du'] / n),
        'bias_v': r6(s['dv'] / n),
        'bias_speed': r6(s['dspd'] / n),
    }


def read_mainline_d04(dt):
    """读 mainline d04 该整点场(文件首帧=文件名时刻):U/V 去交错,W 原生界面。"""
    path = os.path.join(MAINLINE_D04, 'wrfout_d04_{}'.format(
        dt.strftime('%Y-%m-%d_%H:%M:%S')))
    with Dataset(path) as nc:
        tstr = nettime(nc.variables['Times'][0])
        assert tstr == dt.strftime('%Y-%m-%d_%H:%M:%S'), (path, tstr)
        u = np.asarray(nc.variables['U'][0, :NLEV], dtype=np.float32)
        v = np.asarray(nc.variables['V'][0, :NLEV], dtype=np.float32)
        w = np.asarray(nc.variables['W'][0, :NWL], dtype=np.float32)
        u10 = np.asarray(nc.variables['U10'][0], dtype=np.float32)
        v10 = np.asarray(nc.variables['V10'][0], dtype=np.float32)
        nz = int(nc.variables['U'].shape[1])
    return destag_x(u), destag_y(v), w, u10, v10, nz


def nettime(v):
    """WRF Times 变量 → 字符串(兼容 S19 与逐字符两种存法)。"""
    if isinstance(v, bytes):
        return v.decode('ascii', 'ignore').strip('\x00 ')
    return np.asarray(v).tobytes().decode('ascii', 'ignore').strip('\x00 ')


def read_product(st):
    """读 27→1 产品逐时场;u10/v10 画布切原生质量区。"""
    p = os.path.join(CASE_DUMP, 'd_{}.npz'.format(st))
    with np.load(p) as z:
        u = np.asarray(z['u'], dtype=np.float32)      # (23,99,121) x-stagger
        v = np.asarray(z['v'], dtype=np.float32)      # (23,100,120) y-stagger
        w = np.asarray(z['w'], dtype=np.float32)      # (24,99,120)
        u10 = np.asarray(z['u10'], dtype=np.float32)  # (100,121) 画布
        v10 = np.asarray(z['v10'], dtype=np.float32)  # (100,120) 画布
    assert u.shape == (NLEV, 99, 121) and v.shape == (NLEV, 100, 120) \
        and w.shape == (NWL, 99, 120), (st, u.shape, v.shape, w.shape)
    return (destag_x(u), destag_y(v), w,
            u10[:99, :120].copy(), v10[:99, :120].copy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(RESULT_DIR,
                                                  'agg_cmp_mainline.json'))
    args = ap.parse_args()

    statics = np.load(os.path.join(NPZ_DIR, 'static', 'statics.npz'))
    lat_c = np.asarray(statics['xlat_coarse'], dtype=np.float64)
    lon_c = np.asarray(statics['xlong_coarse'], dtype=np.float64)
    lat_a = block_mean(np.asarray(statics['xlat_fine'], dtype=np.float64))
    lon_a = block_mean(np.asarray(statics['xlong_fine'], dtype=np.float64))
    idx, w, valid = regrid_weights(lat_c, lon_c, lat_a, lon_a)
    assert valid.all()

    # 25 个整点:07-30 01:00 .. 07-31 01:00(0730 个例 25 h)
    dts = [datetime(2020, 7, 30, 1) + timedelta(hours=i) for i in range(25)]
    acc_a = Acc()   # mainline d04 vs LES1km
    acc_b = Acc()   # product vs LES1km
    acc_c = Acc()   # product vs mainline d04(同管线)
    missing = []
    nz = None
    for dt in dts:
        st = stamp(dt)
        zp = os.path.join(NPZ_DIR, 'agg1km', 'a_lesmyj_{}.npz'.format(st))
        dp = os.path.join(CASE_DUMP, 'd_{}.npz'.format(st))
        if not (os.path.exists(zp) and os.path.exists(dp)):
            missing.append(st)
            continue
        with np.load(zp) as z:
            ou = np.asarray(z['a_u'], dtype=np.float32)
            ov = np.asarray(z['a_v'], dtype=np.float32)
            ow = np.asarray(z['a_w'], dtype=np.float32)
            ou10 = np.asarray(z['a_u10'], dtype=np.float32)
            ov10 = np.asarray(z['a_v10'], dtype=np.float32)
        mu, mv, mw, mu10, mv10, nz = read_mainline_d04(dt)
        pu, pv, pw, pu10, pv10 = read_product(st)
        # 统一管线:去交错已完成 → 重网格到 agg 28×28;A/B = [u, v, w, u10, v10]
        A = [apply_regrid(x, idx, w, (28, 28)) for x in (mu, mv, mw, mu10, mv10)]
        B = [apply_regrid(x, idx, w, (28, 28)) for x in (pu, pv, pw, pu10, pv10)]
        acc_a.add(ou, ov, A[0], A[1], ou10, ov10, A[3], A[4], ow, A[2])
        acc_b.add(ou, ov, B[0], B[1], ou10, ov10, B[3], B[4], ow, B[2])
        acc_c.add(A[0], A[1], B[0], B[1], A[3], A[4], B[3], B[4], A[2], B[2])
        print('  {} 完成'.format(st))

    def pack(acc):
        return {
            'pooled': pooled(acc.s, acc.n),
            'u10': pooled(acc.s10, acc.n10),
            'w': {
                'rmse': r6(np.sqrt(acc.w2 / acc.nw)) if acc.nw else None,
                'bias': r6(acc.wsum / acc.nw) if acc.nw else None,
                'n': acc.nw,
            },
            'per_level_rmse_vec': [
                r6(np.sqrt((L['du2'] + L['dv2']) / acc.lv_n)) for L in acc.lv],
            'n_samples_level': acc.n,
            'n_nonfinite': acc.n_nonfinite,
        }

    out = {
        'generated': datetime.now().strftime('%Y-%m-%dT%H:%M:%S'),
        'quasi_obs_note': 'LES 是模式输出;"准观测"为项目自建口径——LES 是模式,非观测',
        'confounder': 'case-meso(LES 同 run d04)与 mainline-meso 是两次不同的 WRF run,'
                      'run 间差(边值/参数/积分路径)混入本表数字,'
                      '只作参考,不作为判读依据',
        'convention': {
            'stamps': '07-30 01:00..07-31 01:00 共 25 个整点(逐时,瞬时场)',
            'pipeline': '与 81 号同:去交错→regrid_weights 双线性到 agg 28×28;'
                        '层 0..22 层对层(与 81 同,AGL 廓线逐级一致)',
            'product_source': 'results/phase4/case_dump/d_*.npz'
                              '(84 号 dump 的 SR 确定性输出,reg N=1;自建中间产物)',
            'mainline_source': MAINLINE_D04,
            'rmse_vec': 'sqrt(mean(du^2+dv^2)),样本=帧×层×28×28',
        },
        'n_stamps': len(dts) - len(missing),
        'missing_stamps': missing,
        'mainline_d04_nz': nz,
        'comparisons': {
            'a_mainline_d04_vs_les1km': pack(acc_a),
            'b_product27to1_vs_les1km': pack(acc_b),
            'c_product_vs_mainline_d04_same_pipeline': pack(acc_c),
        },
    }
    tmp = args.out + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(jsonable(out), f, indent=1, ensure_ascii=False)
    os.rename(tmp, args.out)
    print('写出: {}'.format(args.out))
    for k in ('a_mainline_d04_vs_les1km', 'b_product27to1_vs_les1km',
              'c_product_vs_mainline_d04_same_pipeline'):
        print('{}: rmse_vec={} rmse_speed={} bias_speed={}'.format(
            k, out['comparisons'][k]['pooled']['rmse_vec'],
            out['comparisons'][k]['pooled']['rmse_speed'],
            out['comparisons'][k]['pooled']['bias_speed']))


if __name__ == '__main__':
    main()
