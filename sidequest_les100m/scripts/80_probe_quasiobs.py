# -*- coding: utf-8 -*-
"""sidequest_les100m · 80 号探查:LES 1 km 聚合(准观测)前置事实核查(服务器)。

核查项(全部写 stdout,不改任何文件):
  1) statics.npz 几何键形状(xlat/xlong fine/coarse,zagl 表);
  2) 0730 LES 首文件 XLAT/XLONG vs statics(prep 报告称逐点相同,复核);
  3) 0730 case d04 首文件 XLAT vs statics xlat_coarse(0713 d04);
  4) mainline d04(meso_202007_myj,07-30)XLAT vs case d04 0730 —— 两 run 网格是否一致;
  5) case d04 文件帧结构(Times 长度/步进);U10/V10 存在性;
  6) LES 两例首文件 PHB/HGT 存在性与形状;
  7) case_dump(27→1 产品)键形状;
  8) 聚合几何预演:PHB/HGT 9×9 块平均 → 聚合 AGL 平均廓线 → <1 km 层数(两例);
  9) mainline d04 是否覆盖 LES 域(KD-tree 最近距离)。

运行:bash -l + module load python/ml-2026.10;python sidequest_les100m/scripts/80_probe_quasiobs.py
"""
import os
import sys

import numpy as np
from netCDF4 import Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from les_common import CASES, G, SQ_ROOT

STATIC = os.path.join(SQ_ROOT, 'prepare_npz_les100m', 'static', 'statics.npz')

MAINLINE_D04 = ("/data/shared/Data_WRFout/case01_Shenzhen/meso_202007_myj/"
                "wrfout_d04_2020-07-30_01:00:00")
CASE_DUMP = ("/data/users/tangziqing/sbr/results/phase4/case_dump/"
             "d_20200730T010000.npz")

BLK = 9  # 9×9 块


def block_mean(a):
    """(…,252,252) -> (…,28,28):9×9 块平均(252=28×9,无边残)。"""
    ny, nx = a.shape[-2], a.shape[-1]
    assert ny % BLK == 0 and nx % BLK == 0, (ny, nx)
    ny2, nx2 = ny // BLK, nx // BLK
    r = a.reshape(a.shape[:-2] + (ny2, BLK, nx2, BLK))
    return r.mean(axis=(-3, -1))


def main():
    st = np.load(STATIC)
    print("== statics keys ==")
    for k in ('xlat_fine', 'xlong_fine', 'xlat_coarse', 'xlong_coarse',
              'zagl_mass_fine', 'zagl_mass_coarse', 'hgt_fine', 'hgt_coarse'):
        print(" ", k, st[k].shape, st[k].dtype)
    lat_f, lon_f = st['xlat_fine'].astype(np.float64), st['xlong_fine'].astype(np.float64)
    lat_c, lon_c = st['xlat_coarse'].astype(np.float64), st['xlong_coarse'].astype(np.float64)

    # ---- 2) 0730 LES 首文件几何 ----
    import glob
    les30 = sorted(glob.glob(os.path.join(CASES['0730']['les'], 'wrfout_d01_*')))[0]
    les13 = sorted(glob.glob(os.path.join(CASES['0713']['les'], 'wrfout_d01_*')))[0]
    print("== LES files ==", os.path.basename(les13), os.path.basename(les30))
    for tag, p in (('0713', les13), ('0730', les30)):
        with Dataset(p) as nc:
            lat = np.asarray(nc.variables['XLAT'][0], dtype=np.float64)
            phb = np.asarray(nc.variables['PHB'][0], dtype=np.float64)
            has_hgt = 'HGT' in nc.variables
            hgt = (np.asarray(nc.variables['HGT'][0], dtype=np.float64)
                   if has_hgt else phb[0] / G)
            nt = nc.variables['PHB'].shape[0]
            dx = float(nc.getncattr('DX'))
            print(" ", tag, "XLAT shape", lat.shape, "PHB", phb.shape,
                  "nframes", nt, "HGT native:", has_hgt, "DX", dx)
            if tag == '0730':
                print("   0730 XLAT vs statics xlat_fine max|d| =",
                      float(np.abs(lat - lat_f).max()))
                print("   0730 XLONG vs statics xlong_fine max|d| =",
                      float(np.abs(np.asarray(nc.variables['XLONG'][0], dtype=np.float64)
                                   - lon_f).max()))
            # ---- 8) 聚合几何预演 ----
            phb_agg = block_mean(phb)
            hgt_agg = block_mean(hgt)
            zif = phb_agg / G - hgt_agg[None]
            zmass = 0.5 * (zif[:-1] + zif[1:])
            prof = zmass.mean(axis=(1, 2))
            n_below = int((prof < 1000.0).sum())
            print("   agg HGT range", float(hgt_agg.min()), float(hgt_agg.max()),
                  "| agg mean-profile[:23] =",
                  [round(float(x), 1) for x in prof[:23]])
            print("   agg levels <1000m:", n_below, "| <2000m:",
                  int((prof < 2000.0).sum()))

    # ---- 3) 4) 5) d04 网格与帧结构 ----
    print("== d04 grids ==")
    d04_30 = sorted(glob.glob(os.path.join(CASES['0730']['meso'], 'wrfout_d04_*')))[0]
    for tag, p in (('case0730', d04_30), ('mainline', MAINLINE_D04)):
        with Dataset(p) as nc:
            lat = np.asarray(nc.variables['XLAT'][0], dtype=np.float64)
            lon = np.asarray(nc.variables['XLONG'][0], dtype=np.float64)
            dx = float(nc.getncattr('DX'))
            u10ok = 'U10' in nc.variables
            print(" ", tag, os.path.basename(p), lat.shape, "DX", dx, "U10:", u10ok)
            print("   vs statics xlat_coarse max|d| =", float(np.abs(lat - lat_c).max()),
                  "| xlong max|d| =", float(np.abs(lon - lon_c).max()))
            if tag == 'mainline':
                print("   mainline vs case0730 xlat max|d| =",
                      float(np.abs(lat - np.asarray(
                          Dataset(d04_30).variables['XLAT'][0], dtype=np.float64)).max()))
            hgt = (np.asarray(nc.variables['HGT'][0], dtype=np.float64)
                   if 'HGT' in nc.variables else None)
            if hgt is not None:
                zc = st['zagl_mass_coarse'].astype(np.float64)
                prof_c = zc.mean(axis=(1, 2))
                print("   d04 own mean-profile[:23] =",
                      [round(float(x), 1) for x in prof_c[:23]],
                      "| <1000m:", int((prof_c < 1000).sum()))
    with Dataset(d04_30) as nc:
        t0 = nc.variables['Times'][:]
        print("  case0730 d04 frames/file =", t0.shape[0])

    # ---- 9) mainline d04 覆盖 LES 域 ----
    from scipy.spatial import cKDTree
    lat_agg = block_mean(lat_f)
    lon_agg = block_mean(lon_f)
    scale = float(np.cos(np.radians(np.mean(lat_c))))
    tree = cKDTree(np.stack([lon_c.reshape(-1) * scale, lat_c.reshape(-1)], axis=-1))
    d, _ = tree.query(np.stack([lon_agg.reshape(-1) * scale, lat_agg.reshape(-1)], axis=-1))
    print("== coverage: agg points vs mainline d04 KD-tree dist max (deg) ==",
          float(d.max()), "-> approx m:", float(d.max()) * 111320.0)

    # ---- 7) case_dump ----
    print("== case_dump ==")
    z = np.load(CASE_DUMP)
    for k in z.files:
        print(" ", k, z[k].shape, z[k].dtype)


if __name__ == '__main__':
    main()
