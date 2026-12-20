# -*- coding: utf-8 -*-
"""sidequest_les100m · 21 号:粗端 meso d04(1 km)帧抽取(在服务器运行)。

对齐主线 scripts/outline/21_extract_coarse.py(键名/形状/命名同构):
  c_{scheme}_{YYYYMMDDTHHMMSS}.npz
  keys: c_u (40,99,121), c_v (40,100,120), c_w (41,99,120),
        c_theta (40,99,120) = T(扰动)+300, c_ph (41,99,120) = PH(扰动位势),
        c_rmol/ust/pblh/hfx/t2/psfc (99,120), c_coszen (99,120) 天文量,
        c_coszen_wrf (99,120) —— meso d04 输出了 COSZEN,按主线"存在即存"逻辑保留
  scheme = lesmyj。

帧计划与 20 号同一 frame_plan()(同一时刻戳,粗/细配对由计划保证)。

运行(登录节点,~2 分钟):
  python sidequest_les100m/scripts/21_extract_coarse.py --workers 8
"""
import argparse
import multiprocessing
import os
import sys

import numpy as np
from netCDF4 import Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from les_common import (N_MASS, N_IFACE, OUT_COARSE, SCHEME, cos_sza_field,
                        ensure_dir, frame_plan, stamp)

SURFACE_VARS = {
    'RMOL': 'c_rmol',
    'UST': 'c_ust',
    'PBLH': 'c_pblh',
    'HFX': 'c_hfx',
    'T2': 'c_t2',
    'PSFC': 'c_psfc',
}


def shapes_for(ny_mass, nx_mass):
    """主线 21 号同款:按文件里的质量点网格推导 C 网格各面形状。"""
    return {
        'u': (N_MASS, ny_mass, nx_mass + 1),
        'v': (N_MASS, ny_mass + 1, nx_mass),
        'w': (N_IFACE, ny_mass, nx_mass),
        'theta': (N_MASS, ny_mass, nx_mass),
        '2d': (ny_mass, nx_mass),
    }


def process_frame(task):
    dt, meso_path, meso_idx, out_dir = task
    out_path = os.path.join(out_dir, "c_{}_{}.npz".format(SCHEME, stamp(dt)))
    if os.path.exists(out_path):
        return 0, 1
    with Dataset(meso_path) as nc:
        u = np.asarray(nc.variables['U'][meso_idx, :N_MASS], dtype=np.float32)
        v = np.asarray(nc.variables['V'][meso_idx, :N_MASS], dtype=np.float32)
        w = np.asarray(nc.variables['W'][meso_idx, :N_IFACE], dtype=np.float32)
        theta = (np.asarray(nc.variables['T'][meso_idx, :N_MASS], dtype=np.float32)
                 + np.float32(300.0))
        ph = np.asarray(nc.variables['PH'][meso_idx, :N_IFACE], dtype=np.float32)
        surf = {}
        for wrf_name, key in SURFACE_VARS.items():
            if wrf_name in nc.variables:
                surf[key] = np.asarray(nc.variables[wrf_name][meso_idx], dtype=np.float32)
        coszen_wrf = None
        if 'COSZEN' in nc.variables:
            coszen_wrf = np.asarray(nc.variables['COSZEN'][meso_idx], dtype=np.float32)
        xlat = np.asarray(nc.variables['XLAT'][0], dtype=np.float64)
        xlong = np.asarray(nc.variables['XLONG'][0], dtype=np.float64)
    shp = shapes_for(theta.shape[-2], theta.shape[-1])
    assert u.shape == shp['u'], "U shape {} != {}".format(u.shape, shp['u'])
    assert v.shape == shp['v'], "V shape {} != {}".format(v.shape, shp['v'])
    assert w.shape == shp['w'], "W shape {} != {}".format(w.shape, shp['w'])
    assert theta.shape == shp['theta'], "T shape {}".format(theta.shape)
    payload = {
        'c_u': u, 'c_v': v, 'c_w': w,
        'c_theta': theta, 'c_ph': ph,
        'c_coszen': cos_sza_field(xlat, xlong, dt),
    }
    for key, arr in surf.items():
        assert arr.shape == shp['2d'], "{} shape {}".format(key, arr.shape)
        payload[key] = arr
    if coszen_wrf is not None:
        assert coszen_wrf.shape == shp['2d']
        payload['c_coszen_wrf'] = coszen_wrf
    np.savez_compressed(out_path, **payload)
    return 1, 0


def main():
    ap = argparse.ArgumentParser(description="meso d04 粗端帧抽取(主线 21 号同构)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out_dir", default=OUT_COARSE)
    ap.add_argument("--splits", default="train,valid,test")
    args = ap.parse_args()

    ensure_dir(args.out_dir)
    plan = frame_plan()
    tasks = []
    for split_name in args.splits.split(','):
        for dt, meso_path, meso_idx, les_path, les_idx in plan[split_name]:
            tasks.append((dt, meso_path, meso_idx, args.out_dir))
    print("计划帧数: {} -> {}".format(len(tasks), args.out_dir))

    n_created = n_skipped = 0
    if args.workers > 1:
        pool = multiprocessing.Pool(args.workers)
        for i, (c, s) in enumerate(pool.imap_unordered(process_frame, tasks, chunksize=1)):
            n_created += c
            n_skipped += s
            if (i + 1) % 100 == 0:
                print("  {}/{}".format(i + 1, len(tasks)))
        pool.close()
        pool.join()
    else:
        for i, t in enumerate(tasks):
            c, s = process_frame(t)
            n_created += c
            n_skipped += s
            if (i + 1) % 100 == 0:
                print("  {}/{}".format(i + 1, len(tasks)))
    print("created {} skipped {}".format(n_created, n_skipped))


if __name__ == "__main__":
    main()
