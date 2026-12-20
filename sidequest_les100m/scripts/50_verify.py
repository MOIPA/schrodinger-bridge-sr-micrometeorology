# -*- coding: utf-8 -*-
"""sidequest_les100m · 50 号:验证门(全部通过才算完成,在服务器运行)。

门 1 时间对齐/配对:train 126、valid 30、test 150,粗端 c_*.npz 与目标 f_*.npz
    一一配对(同 stamp 同存在),数量与预登记一致。
门 2 形状:目标帧 f_u (40,252,253)/f_v (40,253,252)/f_w (41,252,252)/f_u10/f_v10
    (252,252);46 通道 = 层选择 L=0..22 的 23 层 u + 23 层 v(逐帧抽样重建);
    粗端与主线同构(c_u (40,99,121) 等,含 c_coszen_wrf 因 d04 有 COSZEN)。
门 3 nan=0:全部存储数组无 NaN(逐帧全量检查)。
门 4 σ 有限:normalize_config.json 全部 sigma/mu 数值为有限数,零方差通道有记录。
门 5 层规则:AGL<1 km 恰 20 层 + 3 背景层 = 23,两个个例都验
    (0713 用 statics 的 fine 几何;0730 现场读其 PHB/HGT 复算)。
输出 results/verify.json(逐项 pass/fail + 证据)。
"""
import argparse
import json
import math
import os
import sys

import numpy as np
from netCDF4 import Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from les_common import (CASES, OUT_COARSE, OUT_STATIC, OUT_TARGET, OUT_RESULT,
                        SCHEME, ensure_dir, frame_plan, stamp)

G = 9.81
LEVELS = list(range(23))  # 主线层选择:0..22(20 层<1 km + 3 背景层)


def main():
    ap = argparse.ArgumentParser(description="sidequest 验证门")
    ap.add_argument("--target_dir", default=OUT_TARGET)
    ap.add_argument("--coarse_dir", default=OUT_COARSE)
    ap.add_argument("--static_dir", default=OUT_STATIC)
    ap.add_argument("--out_json", default=os.path.join(OUT_RESULT, "verify.json"))
    args = ap.parse_args()
    ensure_dir(OUT_RESULT)

    gates = {}
    ok_all = True

    # ---------------- 门 1:配对与数量 ----------------
    plan = frame_plan()
    pair_report = {}
    for split_name, frames in plan.items():
        missing_c, missing_f = [], []
        for dt, *_ in frames:
            st = stamp(dt)
            cp = os.path.join(args.coarse_dir, "c_{}_{}.npz".format(SCHEME, st))
            fp = os.path.join(args.target_dir, "f_{}_{}.npz".format(SCHEME, st))
            if not os.path.isfile(cp):
                missing_c.append(st)
            if not os.path.isfile(fp):
                missing_f.append(st)
        pair_report[split_name] = {
            'frames': len(frames),
            'first': stamp(frames[0][0]), 'last': stamp(frames[-1][0]),
            'missing_coarse': missing_c, 'missing_target': missing_f,
        }
    expected = {'train': 126, 'valid': 30, 'test': 150}
    g1 = all(pair_report[k]['frames'] == expected[k]
             and not pair_report[k]['missing_coarse']
             and not pair_report[k]['missing_target'] for k in expected)
    gates['gate1_pairing'] = {'pass': g1, 'expected': expected, 'detail': pair_report}
    ok_all &= g1
    print("[门1] 配对: {} {}".format(g1, json.dumps({k: pair_report[k]['frames'] for k in pair_report})))

    # ---------------- 门 2+3:形状 + nan(逐帧全量) ----------------
    shape_expect = {
        'f_u': (40, 252, 253), 'f_v': (40, 253, 252), 'f_w': (41, 252, 252),
        'f_u10': (252, 252), 'f_v10': (252, 252),
        'c_u': (40, 99, 121), 'c_v': (40, 100, 120), 'c_w': (41, 99, 120),
        'c_theta': (40, 99, 120), 'c_ph': (41, 99, 120),
        'c_rmol': (99, 120), 'c_ust': (99, 120), 'c_pblh': (99, 120),
        'c_hfx': (99, 120), 'c_t2': (99, 120), 'c_psfc': (99, 120),
        'c_coszen': (99, 120), 'c_coszen_wrf': (99, 120),
    }
    bad_shape, bad_nan = [], []
    n_checked_f = n_checked_c = 0
    for split_name, frames in plan.items():
        for dt, *_ in frames:
            st = stamp(dt)
            fp = os.path.join(args.target_dir, "f_{}_{}.npz".format(SCHEME, st))
            with np.load(fp) as d:
                for k in ('f_u', 'f_v', 'f_w', 'f_u10', 'f_v10'):
                    if d[k].shape != shape_expect[k]:
                        bad_shape.append((st, k, str(d[k].shape)))
                    if not np.isfinite(d[k]).all():
                        bad_nan.append((st, k))
            n_checked_f += 1
            cp = os.path.join(args.coarse_dir, "c_{}_{}.npz".format(SCHEME, st))
            with np.load(cp) as d:
                for k in shape_expect:
                    if k.startswith('c_'):
                        if k not in d.files:
                            bad_shape.append((st, k, 'MISSING'))
                            continue
                        if d[k].shape != shape_expect[k]:
                            bad_shape.append((st, k, str(d[k].shape)))
                        if not np.isfinite(d[k]).all():
                            bad_nan.append((st, k))
            n_checked_c += 1
    g2 = not bad_shape
    g3 = not bad_nan
    gates['gate2_shapes'] = {'pass': g2, 'checked_frames_fine': n_checked_f,
                             'checked_frames_coarse': n_checked_c,
                             'expected': {k: list(v) for k, v in shape_expect.items()},
                             'violations': bad_shape[:20]}
    gates['gate3_nan'] = {'pass': g3, 'violations': bad_nan[:20]}
    ok_all &= g2 and g3
    print("[门2] 形状: {} (f/c 帧各 {})".format(g2, n_checked_f))
    print("[门3] nan=0: {}".format(g3))

    # 46 通道自证:层选择 0..22 → 23 u + 23 v(抽样 3 帧:各切分首帧)
    ch46 = []
    for split_name, frames in plan.items():
        dt = frames[0][0]
        st = stamp(dt)
        with np.load(os.path.join(args.target_dir, "f_{}_{}.npz".format(SCHEME, st))) as d:
            u = d['f_u'][LEVELS]
            v = d['f_v'][LEVELS]
            ch46.append({'split': split_name, 'stamp': st,
                         'u_sel_shape': list(u.shape), 'v_sel_shape': list(v.shape),
                         'channels_uv': int(u.shape[0] + v.shape[0]),
                         'mass_grid': [u.shape[1], u.shape[2] - 1]})
    g46 = all(c['channels_uv'] == 46 and c['mass_grid'] == [252, 252] for c in ch46)
    gates['gate2b_target_channels'] = {
        'pass': g46,
        'note': '46 通道 = 层选择 0..22(23 层)×(u+v);w/10 m 通道由 Dataset 配置'
                'include_w 决定(主线默认 u+v+u10+v10,预登记同口径);'
                'u 面网格 (252,253) 含交错虚列,质量点 252×252(裁前)',
        'detail': ch46}
    ok_all &= g46
    print("[门2b] 46 通道: {}".format(g46))

    # ---------------- 门 4:σ 有限 ----------------
    nc_path = os.path.join(args.static_dir, "normalize_config.json")
    with open(nc_path) as f:
        norms = json.load(f)
    bad_sigma = []

    def _walk(node, path):
        if isinstance(node, dict):
            if 'sigma' in node or 'mu' in node:
                for key in ('mu', 'sigma'):
                    if key in node:
                        v = node[key]
                        vals = v if isinstance(v, list) else [v]
                        for x in vals:
                            if not (isinstance(x, (int, float)) and math.isfinite(x)):
                                bad_sigma.append(path + '.' + key)
            for k, v in node.items():
                _walk(v, path + '.' + str(k))

    _walk(norms, '')
    g4 = not bad_sigma
    zv = {tag: norms[tag][SCHEME].get('zero_variance_channels', {})
          for tag in ('fine', 'coarse')}
    gates['gate4_sigma_finite'] = {
        'pass': g4, 'violations': bad_sigma[:20],
        'n_fine': norms['fine'][SCHEME]['n_samples'],
        'n_coarse': norms['coarse'][SCHEME]['n_samples'],
        'zero_variance_channels': zv,
        'sigma_uv_fine_first23_last': None,  # 填充见下
    }
    sig_f = norms['fine'][SCHEME]['u']['sigma']
    gates['gate4_sigma_finite']['sigma_uv_fine_first3'] = [round(x, 4) for x in sig_f[:3]]
    gates['gate4_sigma_finite']['sigma_uv_fine_level22'] = round(sig_f[22], 4)
    ok_all &= g4
    print("[门4] σ 有限: {} (n_fine={} n_coarse={})".format(
        g4, norms['fine'][SCHEME]['n_samples'], norms['coarse'][SCHEME]['n_samples']))

    # ---------------- 门 5:层规则(两例) ----------------
    lev_report = {}
    statics = np.load(os.path.join(args.static_dir, "statics.npz"))
    zagl = np.asarray(statics['zagl_mass_fine'], dtype=np.float64)
    prof = zagl.mean(axis=(1, 2))
    lev_report['0713'] = {
        'below_1000m': int((prof < 1000).sum()),
        'below_2000m': int((prof < 2000).sum()),
        'layer22_mean_agl': round(float(prof[22]), 1),
        'note': 'statics(0713 LES 几何,PHB[0,0]/g 重建 HGT)',
    }
    import glob as _glob
    with Dataset(sorted(_glob.glob(os.path.join(CASES['0730']['les'],
                                                "wrfout_d01_*")))[0]) as n:
        phb = np.asarray(n.variables['PHB'][0], dtype=np.float64)
        hgt = np.asarray(n.variables['HGT'][0], dtype=np.float64)
    z_if = phb / G - hgt[None]
    z_m = 0.5 * (z_if[:-1] + z_if[1:])
    prof30 = z_m.mean(axis=(1, 2))
    lev_report['0730'] = {
        'below_1000m': int((prof30 < 1000).sum()),
        'below_2000m': int((prof30 < 2000).sum()),
        'layer22_mean_agl': round(float(prof30[22]), 1),
        'note': '0730 LES 原生 PHB/HGT 现场复算',
    }
    g5 = all(lev_report[c]['below_1000m'] == 20 for c in lev_report)
    g5b = lev_report['0713']['layer22_mean_agl'] < 1200  # 3 背景层应略高于 1 km
    gates['gate5_layers'] = {
        'pass': bool(g5 and g5b), 'expected_below_1000m': 20, 'detail': lev_report,
        'note': '层集合两例一致(均 20 层<1 km、40 层<2 km)→ 23 层选择按训练个例固定,'
                '无跨例差异需要处理;像素级 z_agl 差异见 statics meta.json '
                '(les_case_geometry_diff_0713_vs_0730)',
    }
    ok_all &= bool(g5 and g5b)
    print("[门5] 层规则: {} {}".format(bool(g5 and g5b), json.dumps(lev_report)))

    gates['all_pass'] = bool(ok_all)
    gates['scheme'] = SCHEME
    gates['levels'] = LEVELS
    tmp = args.out_json + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(gates, f, indent=2, ensure_ascii=False)
    os.rename(tmp, args.out_json)
    print("\n写出: {}".format(args.out_json))
    print("全部通过: {}".format(gates['all_pass']))


if __name__ == "__main__":
    main()
