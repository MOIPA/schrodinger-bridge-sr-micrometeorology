# -*- coding: utf-8 -*-
"""sidequest_les100m · 80 号:LES 100 m → 1 km 聚合"准观测"帧构建(服务器,CPU)。

口径(冻结,写入 meta json):
  1. 9×9 块平均(块 = 999 m ≈ 1 km;252 = 28×9 整除,无边残)→ 28×28;
  2. u/v 先去交错到质量点(相邻交错面平均)再块平均;w 原生质量点水平网格直接块平均;
  3. 几何也聚合:PHB/HGT 9×9 块平均 → z_agl = PHB_agg/g − HGT_agg(主线大纲口径);
     0713 LES 无 HGT → HGT = PHB[0,0]/g 重建(prep 报告已记录的自建项);
  4. 层选择按主线规则在聚合网格上复算:聚合 AGL 平均廓线 <1 km 的层数 + 3 背景层;
     (实测两例均 20 层 <1 km → 层 0..22,共 23 层;w 界面 0..23 共 24);
  5. 10 m 风块平均;时间 = frame_plan 的 10 分钟对齐帧(与 f_/c_ npz 同源同戳);
  6. 附带:块内次网格标准差(100 m → 1 km 聚合抹掉的湍流离散度,u 与 u10)。

输出:
  prepare_npz_les100m/agg1km/a_lesmyj_{stamp}.npz(306 帧,gitignore 内)
    a_u (23,28,28) a_v (23,28,28) a_w (24,28,28) a_u10/a_v10 (28,28)
  results/agg_quasiobs_meta.json(口径 + 几何 + 层廓线 + 自检数字)

红线:LES 是模式输出;"准观测"为项目自建口径——LES 是模式,非观测。

运行:python sidequest_les100m/scripts/80_agg_quasiobs.py [--limit N --overwrite]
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
from agg_common import (AGG_NY, AGG_NX, BLK, OUT_AGG, RESULT_DIR, agg_path,
                        block_mean, block_std, destag_x, destag_y)
from les_common import CASES, G, SCHEME, SPLIT_SPEC, ensure_dir, frame_plan, stamp

G_ = G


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


def case_geometry(case):
    """读该例 LES 首文件静态几何,聚合到 1 km。返回 z_if_agg/z_mass_agg/hgt_agg/信息。"""
    p = sorted(glob.glob(os.path.join(CASES[case]['les'], 'wrfout_d01_*')))[0]
    with Dataset(p) as nc:
        dx = float(nc.DX)
        phb = np.asarray(nc.variables['PHB'][0], dtype=np.float64)
        if 'HGT' in nc.variables:
            hgt = np.asarray(nc.variables['HGT'][0], dtype=np.float64)
            hgt_src = 'HGT(文件原生)'
        else:
            hgt = np.asarray(phb[0], dtype=np.float64) / G_
            hgt_src = 'PHB[0,0]/g 重建(0713 LES 无 HGT 输出;prep 报告自建项)'
    phb_agg = block_mean(phb)
    hgt_agg = block_mean(hgt)
    z_if = phb_agg / G_ - hgt_agg[None]
    z_mass = 0.5 * (z_if[:-1] + z_if[1:])
    return {
        'file': os.path.basename(p),
        'dx_m': dx,
        'hgt_source': hgt_src,
        'hgt_agg': hgt_agg,
        'z_if_agg': z_if,
        'z_mass_agg': z_mass,
        'phb_agg': phb_agg,
    }


def main():
    ap = argparse.ArgumentParser(description="LES 100m -> 1km 聚合准观测帧")
    ap.add_argument('--limit', type=int, default=0, help='每例只处理前 N 帧(调试)')
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--out_meta', default=os.path.join(
        RESULT_DIR, 'agg_quasiobs_meta.json'))
    args = ap.parse_args()
    ensure_dir(OUT_AGG)
    ensure_dir(RESULT_DIR)

    plan = frame_plan()
    statics = np.load(os.path.join(os.path.dirname(OUT_AGG), 'static', 'statics.npz'))
    lat_f = np.asarray(statics['xlat_fine'], dtype=np.float64)
    lon_f = np.asarray(statics['xlong_fine'], dtype=np.float64)
    lat_agg = block_mean(lat_f)
    lon_agg = block_mean(lon_f)

    # 自检 1:块平均恒等(常数场)
    ones_blk = block_mean(np.ones((252, 252), dtype=np.float64))
    chk_const = float(np.abs(ones_blk - 1.0).max())
    assert chk_const < 1e-12, chk_const

    cases_meta = {}
    for case, splits in (('0713', ('train', 'valid')), ('0730', ('test',))):
        geo = case_geometry(case)
        prof = geo['z_mass_agg'].mean(axis=(1, 2))
        n_below = int((prof < 1000.0).sum())
        nlev = n_below + 3           # 主线规则:<1 km 层 + 3 背景层
        nwl = nlev + 1               # w 界面数(层 k 上界面 = k+1)
        print("[{}] {} n_below1000={} nlev={} nwl={} hgt_src={}".format(
            case, geo['file'], n_below, nlev, nwl, geo['hgt_source']))

        frames = []
        for sp in splits:
            frames.extend(plan[sp])
        if args.limit:
            frames = frames[:args.limit]
        assert frames, case

        # 帧内次网格 std 累积(u 各层 + u10)与自检
        sub_u_sum = np.zeros(nlev)
        sub_u10_sum = 0.0
        gmean_maxdiff = 0.0
        repro_maxdiff = 0.0
        for i, (dt, meso_path, meso_idx, les_path, les_idx) in enumerate(frames):
            st = stamp(dt)
            out_path = agg_path(st)
            with np.load(os.path.join(os.path.dirname(OUT_AGG), 'target',
                                      'f_{}_{}.npz'.format(SCHEME, st))) as z:
                fu = np.asarray(z['f_u'], dtype=np.float32)
                fv = np.asarray(z['f_v'], dtype=np.float32)
                fw = np.asarray(z['f_w'], dtype=np.float32)
                fu10 = np.asarray(z['f_u10'], dtype=np.float32)
                fv10 = np.asarray(z['f_v10'], dtype=np.float32)
            u_m = destag_x(fu)              # (40,252,252) 质量点
            v_m = destag_y(fv)
            au = block_mean(u_m[:nlev])     # (nlev,28,28)
            av = block_mean(v_m[:nlev])
            aw = block_mean(fw[:nwl])
            au10 = block_mean(fu10)
            av10 = block_mean(fv10)
            # 自检 2:等尺寸块 → 块均值的全域平均 = 全域平均(相对误差)
            for a, f in ((au, u_m[:nlev]), (av, v_m[:nlev])):
                g0 = float(f.mean())
                g1 = float(a.mean())
                if g0 != 0.0:
                    gmean_maxdiff = max(gmean_maxdiff, abs(g1 - g0) / abs(g0))
            if os.path.exists(out_path) and not args.overwrite:
                # 自检 3:重算与已存聚合帧一致(复现门)
                with np.load(out_path) as z:
                    au_old = np.asarray(z['a_u'], dtype=np.float32)
                assert au_old.shape == au.shape, (st, au_old.shape, au.shape)
                repro_maxdiff = max(repro_maxdiff,
                                    float(np.abs(au_old - au).max()))
            else:
                np.savez_compressed(out_path, a_u=au, a_v=av, a_w=aw,
                                    a_u10=au10, a_v10=av10)
            sub_u_sum += block_std(u_m[:nlev]).mean(axis=(1, 2))
            sub_u10_sum += float(block_std(fu10).mean())
            if (i + 1) % 50 == 0:
                print("  {}/{}".format(i + 1, len(frames)))

        cases_meta[case] = {
            'les_first_file': geo['file'],
            'dx_m': geo['dx_m'],
            'hgt_source': geo['hgt_source'],
            'hgt_agg_min_m': round(float(geo['hgt_agg'].min()), 3),
            'hgt_agg_max_m': round(float(geo['hgt_agg'].max()), 3),
            'hgt_agg_mean_m': round(float(geo['hgt_agg'].mean()), 3),
            'n_frames': len(frames),
            'first_stamp': stamp(frames[0][0]),
            'last_stamp': stamp(frames[-1][0]),
            'levels_below_1000m_on_agg': n_below,
            'n_levels': nlev,
            'n_w_ifaces': nwl,
            'zagl_mass_mean_profile_m': [round(float(x), 2) for x in prof[:nlev]],
            'zagl_iface_mean_profile_m': [
                round(float(x), 2) for x in geo['z_if_agg'].mean(axis=(1, 2))[:nwl]],
            'subgrid_std_u_per_level_mps': [
                round(float(x / len(frames)), 4) for x in sub_u_sum],
            'subgrid_std_u10_mps': round(sub_u10_sum / len(frames), 4),
            'check_block_const_maxabs': chk_const,
            'check_block_global_mean_maxreldiff': gmean_maxdiff,
        }
        print("  帧数 {}({}..{}),subgrid u std L0={:.3f} L22={:.3f} m/s".format(
            len(frames), cases_meta[case]['first_stamp'],
            cases_meta[case]['last_stamp'],
            sub_u_sum[0] / len(frames), sub_u_sum[-1] / len(frames)))

    meta = {
        'generated': datetime.now().strftime('%Y-%m-%dT%H:%M:%S'),
        'scheme': SCHEME,
        'quasi_obs_note': 'LES 是模式输出;本"准观测"为项目自建口径——LES 是模式,非观测',
        'aggregation': {
            'block': '{}x{} 块平均'.format(BLK, BLK),
            'dx_les_m': round(cases_meta['0713']['dx_m'], 3),
            'block_size_m': round(BLK * cases_meta['0713']['dx_m'], 3),
            'block_vs_1km_relerr': round(
                abs(BLK * cases_meta['0713']['dx_m'] - 1000.0) / 1000.0, 6),
            'd04_dx_m': 1000.0,
            'dx_note': 'DX 读自 LES wrfout 文件属性(111.111 m);'
                       '9×DX=999.999 m,与 d04 1 km 相对偏差 1e-6(数值上即 1 km)',
            'grid_in': [252, 252],
            'grid_out': [AGG_NY, AGG_NX],
            'residual_edge': '无(252 = {}×{} 整除,全块完整)'.format(AGG_NY, BLK),
            'stagger': 'u/v 先去交错到质量点(相邻面平均)再块平均;w 原生水平质量网格直接块平均',
            'geometry': 'PHB/HGT 9×9 块平均;z_agl = PHB_agg/g − HGT_agg(大纲口径)',
            'levels_rule': '聚合 AGL 平均廓线 <1 km 层数 + 3 背景层(主线同规则,现场复算)',
            'time_align': 'frame_plan 10 分钟对齐帧,与 f_/c_ npz 同戳',
        },
        'grid': {
            'lat_min': round(float(lat_agg.min()), 6),
            'lat_max': round(float(lat_agg.max()), 6),
            'lon_min': round(float(lon_agg.min()), 6),
            'lon_max': round(float(lon_agg.max()), 6),
            'latlon_source': 'statics xlat_fine/xlong_fine 的 9×9 块平均;'
                             '0730 LES XLAT/XLONG 与 statics 逐点相同(80 号探查复核 max|d|=0)',
        },
        'splits_used': {sp: SPLIT_SPEC[sp] for sp in SPLIT_SPEC},
        'cases': cases_meta,
    }
    tmp = args.out_meta + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(jsonable(meta), f, indent=2, ensure_ascii=False)
    os.rename(tmp, args.out_meta)
    print("写出: {}".format(args.out_meta))
    for case, m in cases_meta.items():
        print("[{}] nlev={} 帧数={} 首层AGL={:.1f} 末层AGL={:.1f}".format(
            case, m['n_levels'], m['n_frames'],
            m['zagl_mass_mean_profile_m'][0], m['zagl_mass_mean_profile_m'][-1]))


if __name__ == '__main__':
    main()
