# -*- coding: utf-8 -*-
"""sidequest_les100m · 81 号:主对照(干净配对)——同一 run 的 meso d04 vs LES1km 准观测。

设计(冻结):
  - 观测侧:agg1km/a_lesmyj_*.npz(80 号产物,9×9 块平均,23 层 + w 24 界面 + 10 m);
  - 预报侧:同 run 的 meso d04 粗端 npz c_lesmyj_*.npz:
      u: x-stagger (40,99,121) → 去交错 → (99,120) 质量点 → regrid_weights 双线性 → (28,28);
      v: y-stagger (40,100,120) → 同管线;w: 原生 (99,120) → 重网格;
      10 m 风:粗端 npz 无 c_u10 → 从该帧所在 d04 wrfout 读 U10/V10(原生质量网格)→ 重网格;
  - 垂直:层对层直比(0..22)。已探查验证:LES agg / statics coarse / mainline d04 的
    平均 AGL 廓线一致(25.1/75.4/.../1130.2 m,同级差 ≤1 m,同一套 eta 层),
    故层对层 = AGL 对 AGL,无插值混杂;每例再从该例 d04 首文件现场复核,两级廓线与
    逐层偏移写入 json 备查;
  - 口径:rmse_vec = sqrt(mean(du^2+dv^2))(主线同式);rmse_speed 在风速标量上;
    bias = mean(预报 − 准观测);
  - 分块:逐层(23)、逐小时块(0713 26 块 / 0730 25 块);
    另报 AGL<1 km 子集(层 0..19)与 10 m 层、w 逐界面;
  - spread:LES1km(准观测)与 d04(重网格后)各自的空间/时间离散度(风速与 u 两口径)
    + LES 100→1 km 块内次网格 std(80 号 meta)对照——回答"d04 是否欠离散"。

输出:results/agg_cmp_main.json(全部数字带键)。
红线:LES 是模式输出;"准观测"为项目自建口径——LES 是模式,非观测。

运行:python sidequest_les100m/scripts/81_cmp_main.py [--limit N]
"""
import argparse
import glob
import json
import os
import sys
from datetime import datetime

import numpy as np
from netCDF4 import Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agg_common import (RESULT_DIR, apply_regrid, block_mean, destag_x,
                        destag_y, regrid_weights)
from les_common import CASES, G, SCHEME, SQ_ROOT, frame_plan, stamp

NPZ_DIR = os.path.join(SQ_ROOT, 'prepare_npz_les100m')
NLEV = 23      # 0..22:AGL<1 km 20 层 + 3 背景层
NWL = 24       # w 界面 0..23
NSUB = 20      # AGL<1 km 层数(层 0..19)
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


def pooled(s, n):
    return {
        'rmse_vec': r6(np.sqrt((s['du2'] + s['dv2']) / n)),
        'rmse_u': r6(np.sqrt(s['du2'] / n)),
        'rmse_v': r6(np.sqrt(s['dv2'] / n)),
        'rmse_speed': r6(np.sqrt(s['dspd2'] / n)),
        'bias_u': r6(s['du'] / n),
        'bias_v': r6(s['dv'] / n),
        'bias_speed': r6(s['dspd'] / n),
    }


class Case:
    """单例流式累积器;spread 所需的 u/spd 场按帧缓存(float32)。"""

    def __init__(self, name):
        self.name = name
        self.s = dict.fromkeys(KEYS, 0.0)
        self.n = 0
        self.sub = dict.fromkeys(KEYS, 0.0)
        self.nsub = 0
        self.s10 = dict.fromkeys(KEYS, 0.0)
        self.n10 = 0
        self.dw2 = 0.0
        self.dw = 0.0
        self.nw = 0
        self.wlv_dw2 = [0.0] * NWL
        self.wlv_dw = [0.0] * NWL
        self.lv = [dict.fromkeys(KEYS, 0.0) for _ in range(NLEV)]
        self.lv_obsstd = [0.0] * NLEV
        self.lv_predstd = [0.0] * NLEV
        self.lv_n = 0
        self.hr = {}
        self.obs_u = []
        self.pred_u = []
        self.obs_spd = []
        self.pred_spd = []
        self.obs_u10 = []
        self.pred_u10 = []
        self.n_nonfinite = 0

    def add_frame(self, ou, ov, pu, pv, ou10, ov10, pu10, pv10, ow, pw, hkey):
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
        owf = np.asarray(ow, dtype=np.float64).reshape(NWL, -1)
        pwf = np.asarray(pw, dtype=np.float64).reshape(NWL, -1)
        self.n_nonfinite += int(
            (~np.isfinite(ou)).sum() + (~np.isfinite(pu)).sum() +
            (~np.isfinite(o10u)).sum() + (~np.isfinite(p10u)).sum() +
            (~np.isfinite(owf)).sum() + (~np.isfinite(pwf)).sum())
        du, dv = pu - ou, pv - ov
        ospd = np.hypot(ou, ov)
        pspd = np.hypot(pu, pv)
        dspd = pspd - ospd
        self.n += ou.size
        accum(self.s, du, dv, dspd)
        sl = slice(0, NSUB)
        self.nsub += ou[sl].size
        accum(self.sub, du[sl], dv[sl], dspd[sl])
        du10, dv10 = p10u - o10u, p10v - o10v
        d10spd = np.hypot(p10u, p10v) - np.hypot(o10u, o10v)
        self.n10 += o10u.size
        accum(self.s10, du10, dv10, d10spd)
        dw = pwf - owf
        self.nw += dw.size
        self.dw2 += float((dw * dw).sum())
        self.dw += float(dw.sum())
        for k in range(NWL):
            self.wlv_dw2[k] += float((dw[k] ** 2).sum())
            self.wlv_dw[k] += float(dw[k].sum())
        h = self.hr.setdefault(hkey, dict.fromkeys(KEYS + ('n',), 0.0))
        accum(h, du, dv, dspd)
        h['n'] += ou.size
        for k in range(NLEV):
            accum(self.lv[k], du[k], dv[k], dspd[k])
            self.lv_obsstd[k] += float(ospd[k].std())
            self.lv_predstd[k] += float(pspd[k].std())
        self.lv_n += ou.shape[1]
        self.obs_u.append(ou.astype(np.float32))
        self.pred_u.append(pu.astype(np.float32))
        self.obs_spd.append(ospd.astype(np.float32))
        self.pred_spd.append(pspd.astype(np.float32))
        self.obs_u10.append(np.hypot(o10u, o10v).astype(np.float32))
        self.pred_u10.append(np.hypot(p10u, p10v).astype(np.float32))


def case_d04_geometry(case):
    """从该例 d04 首文件现场读几何(nz / 平均 AGL 廓线 / HGT 统计)。"""
    p = sorted(glob.glob(os.path.join(CASES[case]['meso'], 'wrfout_d04_*')))[0]
    with Dataset(p) as nc:
        nz = int(nc.variables['U'].shape[1])
        phb = np.asarray(nc.variables['PHB'][0], dtype=np.float64)
        hgt = np.asarray(nc.variables['HGT'][0], dtype=np.float64)
    zif = phb / G - hgt[None]
    zm = 0.5 * (zif[:-1] + zif[1:])
    return {
        'file': os.path.basename(p),
        'nz': nz,
        'zagl_profile_m': [r6(x) for x in zm.mean(axis=(1, 2))[:NLEV]],
        'hgt_mean_m': r6(hgt.mean()),
        'hgt_min_m': r6(hgt.min()),
        'hgt_max_m': r6(hgt.max()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', default=os.path.join(RESULT_DIR, 'agg_cmp_main.json'))
    ap.add_argument('--meta', default=os.path.join(RESULT_DIR,
                                                   'agg_quasiobs_meta.json'))
    args = ap.parse_args()

    plan = frame_plan()
    statics = np.load(os.path.join(NPZ_DIR, 'static', 'statics.npz'))
    lat_c = np.asarray(statics['xlat_coarse'], dtype=np.float64)
    lon_c = np.asarray(statics['xlong_coarse'], dtype=np.float64)
    lat_a = block_mean(np.asarray(statics['xlat_fine'], dtype=np.float64))
    lon_a = block_mean(np.asarray(statics['xlong_fine'], dtype=np.float64))

    with open(args.meta) as f:
        agg_meta = json.load(f)

    idx, w, valid = regrid_weights(lat_c, lon_c, lat_a, lon_a)
    assert valid.all(), 'regrid 有效点缺失: {}/784'.format(int(valid.sum()))

    cases_out = {}
    for case, splits in (('0713', ('train', 'valid')), ('0730', ('test',))):
        frames = []
        for sp in splits:
            frames.extend(plan[sp])
        if args.limit:
            frames = frames[:args.limit]
        assert frames, case
        geo = case_d04_geometry(case)
        zcp = geo['zagl_profile_m']
        zp = agg_meta['cases'][case]['zagl_mass_mean_profile_m'][:NLEV]
        acc = Case(case)
        cur_path, nc = None, None
        try:
            for i, (dt, meso_path, meso_idx, les_path, les_idx) in enumerate(frames):
                st = stamp(dt)
                with np.load(os.path.join(NPZ_DIR, 'agg1km',
                                          'a_lesmyj_{}.npz'.format(st))) as z:
                    ou = np.asarray(z['a_u'], dtype=np.float32)
                    ov = np.asarray(z['a_v'], dtype=np.float32)
                    ow = np.asarray(z['a_w'], dtype=np.float32)
                    ou10 = np.asarray(z['a_u10'], dtype=np.float32)
                    ov10 = np.asarray(z['a_v10'], dtype=np.float32)
                with np.load(os.path.join(NPZ_DIR, 'coarse',
                                          'c_lesmyj_{}.npz'.format(st))) as z:
                    cu = np.asarray(z['c_u'], dtype=np.float32)
                    cv = np.asarray(z['c_v'], dtype=np.float32)
                    cw = np.asarray(z['c_w'], dtype=np.float32)
                if meso_path != cur_path:
                    if nc is not None:
                        nc.close()
                    nc = Dataset(meso_path)
                    cur_path = meso_path
                u10 = np.asarray(nc.variables['U10'][meso_idx], dtype=np.float32)
                v10 = np.asarray(nc.variables['V10'][meso_idx], dtype=np.float32)
                assert cu.shape == (40, 99, 121) and cv.shape == (40, 100, 120) \
                    and cw.shape == (41, 99, 120), (st, cu.shape, cv.shape, cw.shape)
                pu = apply_regrid(destag_x(cu[:NLEV]), idx, w, (28, 28))
                pv = apply_regrid(destag_y(cv[:NLEV]), idx, w, (28, 28))
                pw = apply_regrid(cw[:NWL], idx, w, (28, 28))
                pu10 = apply_regrid(u10, idx, w, (28, 28))
                pv10 = apply_regrid(v10, idx, w, (28, 28))
                acc.add_frame(ou, ov, pu, pv, ou10, ov10, pu10, pv10,
                              ow, pw, dt.strftime('%m%dT%H00'))
                if (i + 1) % 50 == 0:
                    print('  [{}] {}/{}'.format(case, i + 1, len(frames)))
        finally:
            if nc is not None:
                nc.close()

        ospd = np.stack(acc.obs_spd)
        pspd = np.stack(acc.pred_spd)
        ou = np.stack(acc.obs_u)
        pu = np.stack(acc.pred_u)
        o10 = np.stack(acc.obs_u10)
        p10 = np.stack(acc.pred_u10)
        n_f = ospd.shape[0]
        per_level = []
        for k, L in enumerate(acc.lv):
            e = {'level': k, 'obs_zagl_m': r6(zp[k]), 'd04_zagl_m': r6(zcp[k]),
                 'zagl_offset_m': r6(zcp[k] - zp[k])}
            e.update(pooled(L, acc.lv_n))
            e['obs_spatial_std_speed'] = r6(acc.lv_obsstd[k] / n_f)
            e['d04_spatial_std_speed'] = r6(acc.lv_predstd[k] / n_f)
            per_level.append(e)
        cases_out[case] = {
            'n_frames': n_f,
            'n_hours': len(acc.hr),
            'first_stamp': stamp(frames[0][0]),
            'last_stamp': stamp(frames[-1][0]),
            'd04_first_file': geo['file'],
            'd04_nz': geo['nz'],
            'd04_hgt_mean_m': geo['hgt_mean_m'],
            'd04_hgt_range_m': [geo['hgt_min_m'], geo['hgt_max_m']],
            'n_samples_level': acc.n,
            'n_nonfinite': acc.n_nonfinite,
            'obs_zagl_profile_m': [r6(x) for x in zp],
            'd04_zagl_profile_m': zcp,
            'zagl_offset_profile_m': [r6(a - b) for a, b in zip(zcp, zp)],
            'pooled': pooled(acc.s, acc.n),
            'pooled_sub1k': {
                'rmse_vec': r6(np.sqrt((acc.sub['du2'] + acc.sub['dv2']) / acc.nsub)),
                'rmse_speed': r6(np.sqrt(acc.sub['dspd2'] / acc.nsub)),
                'bias_speed': r6(acc.sub['dspd'] / acc.nsub),
            },
            'u10': pooled(acc.s10, acc.n10),
            'w': {
                'rmse': r6(np.sqrt(acc.dw2 / acc.nw)),
                'bias': r6(acc.dw / acc.nw),
                'n': acc.nw,
                'per_level_rmse': [r6(np.sqrt(x / (acc.nw / NWL)))
                                   for x in acc.wlv_dw2],
            },
            'per_level': per_level,
            'per_hour': [{
                'hour': hk,
                'rmse_vec': r6(np.sqrt((h['du2'] + h['dv2']) / h['n'])),
                'rmse_speed': r6(np.sqrt(h['dspd2'] / h['n'])),
                'bias_speed': r6(h['dspd'] / h['n']),
                'n': h['n'],
            } for hk, h in sorted(acc.hr.items())],
            'spread': {
                'obs_spatial_std_speed': r6(ospd.std(axis=2).mean()),
                'd04_spatial_std_speed': r6(pspd.std(axis=2).mean()),
                'ratio_d04_over_obs_spatial': r6(
                    pspd.std(axis=2).mean() / ospd.std(axis=2).mean()),
                'obs_temporal_std_speed': r6(ospd.std(axis=0).mean()),
                'd04_temporal_std_speed': r6(pspd.std(axis=0).mean()),
                'ratio_d04_over_obs_temporal': r6(
                    pspd.std(axis=0).mean() / ospd.std(axis=0).mean()),
                'obs_spatial_std_u': r6(ou.std(axis=2).mean()),
                'd04_spatial_std_u': r6(pu.std(axis=2).mean()),
                'ratio_d04_over_obs_spatial_u': r6(
                    pu.std(axis=2).mean() / ou.std(axis=2).mean()),
                'obs_temporal_std_u': r6(ou.std(axis=0).mean()),
                'd04_temporal_std_u': r6(pu.std(axis=0).mean()),
                'ratio_d04_over_obs_temporal_u': r6(
                    pu.std(axis=0).mean() / ou.std(axis=0).mean()),
                'u10_obs_spatial_std_speed': r6(o10.std(axis=1).mean()),
                'u10_d04_spatial_std_speed': r6(p10.std(axis=1).mean()),
                'u10_ratio_d04_over_obs': r6(
                    p10.std(axis=1).mean() / o10.std(axis=1).mean()),
                'note': '空间 std=每(帧,层)在 28×28 上 std,再对帧×层平均;'
                        '时间 std=每(层,点)跨帧 std,再平均;'
                        'LES 100→1 km 块内次网格 std 见 agg_quasiobs_meta.json'
                        '(subgrid_std_u_per_level_mps / subgrid_std_u10_mps)',
            },
        }
        print('[{}] rmse_vec={} rmse_speed={} bias_speed={} spread空间比={} '
              'u10_rmse_vec={}'.format(
                  case, cases_out[case]['pooled']['rmse_vec'],
                  cases_out[case]['pooled']['rmse_speed'],
                  cases_out[case]['pooled']['bias_speed'],
                  cases_out[case]['spread']['ratio_d04_over_obs_spatial'],
                  cases_out[case]['u10']['rmse_vec']))

    out = {
        'generated': datetime.now().strftime('%Y-%m-%dT%H:%M:%S'),
        'scheme': SCHEME,
        'quasi_obs_note': 'LES 是模式输出;"准观测"为项目自建口径——LES 是模式,非观测',
        'convention': {
            'rmse_vec': 'sqrt(mean(du^2+dv^2)),样本=帧×层×28×28(主线同式)',
            'rmse_speed': 'sqrt(mean((spd_d04-spd_les)^2)),spd=sqrt(u^2+v^2)',
            'bias': 'mean(d04 - les1km)',
            'levels': '层 0..22(AGL<1 km 20 层+3 背景层);层对层直比;'
                      '双方平均 AGL 廓线逐级一致(偏差 ≤1 m,同一套 eta 层),'
                      '无 AGL 插值;每例 d04 廓线现场复核(键 d04_zagl_profile_m)',
            'd04_pipeline': '去交错到质量点→regrid_weights 双线性重网格到 agg 28×28'
                            '(prep 10 号工具;聚合点到 d04 最近节点 KD-tree 距离 ≤2 m)',
            'u10_source': 'd04 wrfout U10/V10(粗端 npz 无 c_u10;自建读取口径)',
            'w': '界面 0..23,c_w 原生质量网格重网格后逐界面对比',
            'sub1k': '层 0..19(AGL<1 km)',
            'sample_counts': 'n_samples_level=帧×23×784;n10=帧×784;nw=帧×24×784;'
                             'lv_n(逐层样本)=帧×784',
        },
        'cases': cases_out,
    }
    tmp = args.out + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(jsonable(out), f, indent=1, ensure_ascii=False)
    os.rename(tmp, args.out)
    print('写出: {}'.format(args.out))


if __name__ == '__main__':
    main()
