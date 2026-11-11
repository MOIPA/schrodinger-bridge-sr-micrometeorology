# -*- coding: utf-8 -*-
"""阶段 4 · O1′:把 27 km(d01)粗端"隔点抽样"成 54 km,生成同轴第四点所需的
粗端逐时 npz 与 statics。

**自建项标注(必须出现在任何引用本数据的报告里)**
    54 km **没有对应的 WRF 实跑域**(本算例最粗的真实域是 d01 = 27 km)。
    这里的 54 km 节点 = 在 d01 网格上每隔一点取一个节点(节点与 d01 精确重合,
    几何无插值误差),等价于"把粗端信息量减少 4 倍"。
    它与真实的 54 km 模拟**不是一回事**(真实 54 km 有自己的次网格物理与谱),
    因此只能当作"同轴延伸的敏感性点",不能与 3/9/27 km 三个真实嵌套并列宣称。

做法:
  1. 逐时 npz:所有数组按 [..., ::2, ::2] 抽样(mass 150x180->75x90,
     u 150x181->75x91,v 151x180->76x90,w 41x150x180->41x75x90);
  2. statics:细端数组原样复制;粗端数组同样隔点抽样;
     重网格权重表用与 10_extract_statics.py 相同的 regrid_weights() 重建
     (粗端 U/V 的经纬度由质量点中点推出,与 WRF 的 XLAT_U/XLONG_U 一致到米级);
  3. split.json / normalize_config.json 原样复制(按时间划分、与网格无关;
     归一化统计沿用 27 km 粗端的值,差异 <2%,见报告"口径与限制")。

用法(登录节点,CPU 即可):
  python scripts/outline/23_synth_coarse54.py \\
      --src_coarse prepare_npz_outline_coarse_d01 \\
      --src_static prepare_npz_outline_static_d01 \\
      --out_coarse prepare_npz_outline_coarse_d54 \\
      --out_static prepare_npz_outline_static_d54
"""
import argparse
import glob
import importlib.util
import json
import os
import shutil

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

# statics 里"粗端"（随粗网格变化）的键；其余键与细端/几何有关，原样复制
COARSE_2D = ('hgt_coarse', 'xlat_coarse', 'xlong_coarse', 'urban_coarse',
             'water_coarse', 'vegfra_coarse', 'shdmin_coarse', 'shdmax_coarse',
             'logz0_coarse')
COARSE_3D = ('zagl_mass_coarse', 'zagl_iface_coarse', 'frac_coarse')


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def staggered(lat, lon):
    """质量点经纬度 -> U 面 / V 面经纬度(与 WRF 交错定义一致:相邻质量点中点)。"""
    lat_u = np.concatenate([lat[:, :1], 0.5 * (lat[:, :-1] + lat[:, 1:]), lat[:, -1:]], axis=1)
    lon_u = np.concatenate([lon[:, :1], 0.5 * (lon[:, :-1] + lon[:, 1:]), lon[:, -1:]], axis=1)
    lat_v = np.concatenate([lat[:1, :], 0.5 * (lat[:-1, :] + lat[1:, :]), lat[-1:, :]], axis=0)
    lon_v = np.concatenate([lon[:1, :], 0.5 * (lon[:-1, :] + lon[1:, :]), lon[-1:, :]], axis=0)
    return (lat_u, lon_u), (lat_v, lon_v)


def main():
    ap = argparse.ArgumentParser(description="O1′:27 km -> 54 km 粗端合成")
    ap.add_argument('--src_coarse', required=True)
    ap.add_argument('--src_static', required=True)
    ap.add_argument('--out_coarse', required=True)
    ap.add_argument('--out_static', required=True)
    ap.add_argument('--limit', type=int, default=0, help='只处理前 N 个小时(调试用)')
    args = ap.parse_args()

    stat = load_mod('statics_builder', os.path.join(HERE, '10_extract_statics.py'))
    src = dict(np.load(os.path.join(args.src_static, 'statics.npz')))
    os.makedirs(args.out_coarse, exist_ok=True)
    os.makedirs(args.out_static, exist_ok=True)
    rep = {}

    # ---------------- 1) statics:粗端隔点抽样,细端原样 ----------------
    out = {k: v for k, v in src.items() if not (k in COARSE_2D or k in COARSE_3D
                                               or k.startswith('regrid_'))}
    for k in COARSE_2D + COARSE_3D:
        v = src[k]
        out[k] = np.ascontiguousarray(v[..., ::2, ::2])
        rep['shape_' + k] = list(out[k].shape)

    lat_c, lon_c = out['xlat_coarse'].astype(np.float64), out['xlong_coarse'].astype(np.float64)
    lat_f, lon_f = src['xlat_fine'].astype(np.float64), src['xlong_fine'].astype(np.float64)
    (c_lat_u, c_lon_u), (c_lat_v, c_lon_v) = staggered(lat_c, lon_c)
    (f_lat_u, f_lon_u), (f_lat_v, f_lon_v) = staggered(lat_f, lon_f)

    tables = {
        'mass': (lat_c, lon_c, lat_f, lon_f),
        'u': (c_lat_u, c_lon_u, f_lat_u, f_lon_u),
        'v': (c_lat_v, c_lon_v, f_lat_v, f_lon_v),
    }
    # 先把 d01 自身的表用"推导的 U/V 经纬度"重算一遍，与磁盘上的表对照(自检)
    (s_lat_u, s_lon_u), (s_lat_v, s_lon_v) = staggered(
        src['xlat_coarse'].astype(np.float64), src['xlong_coarse'].astype(np.float64))
    chk = {}
    for cls, (clat, clon) in (('u', (s_lat_u, s_lon_u)), ('v', (s_lat_v, s_lon_v))):
        idx, w, valid = stat.regrid_weights(clat, clon,
                                            {'u': f_lat_u, 'v': f_lat_v}[cls],
                                            {'u': f_lon_u, 'v': f_lon_v}[cls])
        same = (idx == src['regrid_idx_' + cls]).all()
        chk[cls] = {'stored_invalid': int((~src['regrid_valid_' + cls]).sum()),
                    'rebuilt_invalid': int((~valid).sum()),
                    'idx_identical_to_stored': bool(same),
                    'w_maxabs_diff': float(np.abs(w - src['regrid_w_' + cls]).max())}
    rep['selfcheck_rebuild_d01_u_v'] = chk

    for cls, (clat, clon, flat_, flon) in tables.items():
        idx, w, valid = stat.regrid_weights(clat, clon, flat_, flon)
        out['regrid_idx_' + cls] = idx
        out['regrid_w_' + cls] = w
        out['regrid_valid_' + cls] = valid
        out['regrid_shape_' + cls] = np.array(clat.shape, dtype=np.int32)
        lat_r = (w * clat.reshape(-1)[idx]).sum(axis=1)
        lon_r = (w * clon.reshape(-1)[idx]).sum(axis=1)
        rep['regrid_' + cls] = {
            'invalid': int((~valid).sum()),
            'lat_err_max_m': float(np.abs(lat_r - flat_.reshape(-1)).max() * 111320.0),
            'lon_err_max_m': float(np.abs(lon_r - flon.reshape(-1)).max() * 111320.0
                                   * np.cos(np.radians(float(np.nanmean(flat_))))),
            'src_shape': list(clat.shape),
        }

    np.savez(os.path.join(args.out_static, 'statics.npz'), **{
        k: (v.astype(np.float32) if v.dtype == np.float64 else v) for k, v in out.items()})
    for f in ('split.json', 'normalize_config.json'):
        p = os.path.join(args.src_static, f)
        if os.path.exists(p):
            shutil.copy2(p, os.path.join(args.out_static, f))

    # ---------------- 2) 逐时 npz:全部隔点抽样 ----------------
    files = sorted(glob.glob(os.path.join(args.src_coarse, '*.npz')))
    if args.limit:
        files = files[:args.limit]
    if not files:
        raise SystemExit('找不到逐时 npz:' + args.src_coarse)
    for p in files:
        with np.load(p) as z:
            d = {k: np.ascontiguousarray(z[k][..., ::2, ::2]) for k in z.files}
        np.savez_compressed(os.path.join(args.out_coarse, os.path.basename(p)), **d)
    rep['n_hourly'] = len(files)
    rep['example_hourly_shapes'] = {k: list(v.shape) for k, v in d.items()}

    with open(os.path.join(args.out_static, 'synth54_meta.json'), 'w', encoding='utf-8') as fh:
        json.dump({'generated_by': 'scripts/outline/23_synth_coarse54.py',
                   'note': '54 km 由 27 km 隔点抽样合成,无对应 WRF 域;仅作同轴敏感性点',
                   'src_coarse': args.src_coarse, 'src_static': args.src_static,
                   'report': rep}, fh, ensure_ascii=False, indent=1)
    print(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
