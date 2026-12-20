# -*- coding: utf-8 -*-
"""sidequest_les100m · 10 号:静态场与几何表(在服务器运行)。

主线 scripts/outline/10_extract_statics.py 的同构改写(逐函数复制,仅改域与几何来源):
  fine  = LES 100 m(0713 训练个例首文件,252×252);HGT 由 PHB[0,0]/g 重建
          (0713 LES 历史流未输出 HGT;WRF 定义最底 w 面基态位势 = 地形高度,
           0730 LES 同时输出 PHB/HGT,实测 |PHB[0,0]/g − HGT| ≤ 4.5e-5 m)
  coarse = meso d04(0713,99×120)
输出 static/statics.npz + meta.json,键名与主线完全一致:
  几何(hgt_fine/zagl_mass_fine[:40]/zagl_iface_fine[:41]/xlat_fine/xlong_fine + coarse 同构,
        0713 LES 无 ZNU/ZNW → znu_fine/znw_fine 缺席,d04 有 → znu_coarse/znw_coarse 存)
  下垫面(frac/urban/water/vegfra/shdmin/shdmax/logz0 × fine/coarse,geog 重网格)
  重网格(regrid_idx_/w_/valid_/shape_ × mass/u/v,粗→细原生交错,逆双线性)
  AGL 表(agl_idx_mass/iface × w,LES z_agl 全 61 层建表,主线同口径)
  dst_shape_mass=(252,252)/dst_shape_u=(252,253)/dst_shape_v=(253,252)/
  dst_shape_w=(252,252)/canvas_shape=(253,253)   ← 画布口径 = 存储网格 + 1(主线语义)

与主线的差异(全部记入 meta['validations'] 与报告):
  1) fine 域 99×120 d04 → 252×252 LES;
  2) 0713/0730 两次 LES 的地形不同(嵌套平滑实现差异):max 369.9 m、mean|Δ| 19.5 m、
     std 41.4 m,|Δ|>100 m 占 3043/63504 像素;z_agl 像素差 level0 ≤0.27 m、
     level22 ≤25.7 m、mean|Δ| 4.65 m —— 单一 statics(取训练个例)对测试帧的
     AGL 表引用误差在主指标层(≤500 m 层 0..10)≤ 8.7 m,予以冻结并记录;
  3) 层集合两例一致(20 层<1 km、40 层<2 km),23 层选择通用。

运行(登录节点,~3 分钟):
  python sidequest_les100m/scripts/10_extract_statics.py
"""
import argparse
import importlib.util
import json
import os
import sys
from datetime import datetime

import numpy as np
from netCDF4 import Dataset
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from les_common import CASES, GEOG_BASE, G, OUT_STATIC, ensure_dir, domain_files

# ---- wps_geog 读取器:主线同源(scripts/outline/wps_geog.py),importlib 按路径载入 ----
_p = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                  'scripts', 'outline', 'wps_geog.py')
_spec = importlib.util.spec_from_file_location('wps_geog_mainline', _p)
_wps = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_wps)
read_geog_region = _wps.read_geog_region

N_MASS, N_IFACE = 40, 41
TARGET_AGL = [10, 30, 50, 70, 100, 150, 200, 300, 500, 700, 1000]

LANDUSE_DIR = "modis_landuse_20class_15s_with_lakes"
GREENFRAC_DIR = "greenfrac_fpar_modis"
JULY = 6  # 0 起算的月份索引

# WRF v4.2.1 VEGPARM.TBL,MODIFIED_IGBP_MODIS_NOAH 段 Z0MIN/Z0MAX(米)(主线同表)
Z0_MIN = {1: 0.50, 2: 0.50, 3: 0.50, 4: 0.50, 5: 0.50, 6: 0.01, 7: 0.01, 8: 0.01,
          9: 0.15, 10: 0.10, 11: 0.30, 12: 0.05, 13: 0.50, 14: 0.05, 15: 0.55,
          16: 0.01, 17: 0.0001, 18: 0.30, 19: 0.15, 20: 0.05, 21: 0.0001}
Z0_MAX = {1: 0.50, 2: 0.50, 3: 0.50, 4: 0.50, 5: 0.50, 6: 0.05, 7: 0.06, 8: 0.05,
          9: 0.15, 10: 0.12, 11: 0.30, 12: 0.15, 13: 0.50, 14: 0.14, 15: 0.70,
          16: 0.01, 17: 0.0001, 18: 0.30, 19: 0.15, 20: 0.10, 21: 0.0001}

# namelist.input_SZ.6d 的 62 个 eta 值(主线常量,用于核对 ZNW)
ETA_NAMELIST = [
    1.00000, 0.99377, 0.98758, 0.98141, 0.97528, 0.96917, 0.96309, 0.95705,
    0.95103, 0.94504, 0.93908, 0.93315, 0.92724, 0.92137, 0.91552, 0.90971,
    0.90392, 0.89816, 0.89243, 0.88672, 0.88105, 0.87540, 0.86978, 0.86418,
    0.85862, 0.85308, 0.84757, 0.84209, 0.83663, 0.83120, 0.82580, 0.82042,
    0.81507, 0.80975, 0.80445, 0.79918, 0.79394, 0.78872, 0.78353, 0.77837,
    0.77323, 0.76811, 0.76230, 0.75451, 0.74355, 0.72829, 0.70778, 0.68126,
    0.64827, 0.60864, 0.56262, 0.51355, 0.46245, 0.41149, 0.36046, 0.30938,
    0.25827, 0.20710, 0.15595, 0.10471, 0.05342, 0.00000,
]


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


# ---------------------------------------------------------------- 网格映射(主线复制)
def _kdtree(lat2d, lon2d):
    slat = np.asarray(lat2d, dtype=np.float64).reshape(-1)
    slon = np.asarray(lon2d, dtype=np.float64).reshape(-1)
    scale = float(np.cos(np.radians(np.mean(slat))))
    return cKDTree(np.stack([slon * scale, slat], axis=-1)), scale


def _invert_bilinear(p00, p10, p01, p11, p, n_iter=6):
    s = np.full(p.shape[:-1], 0.5)
    t = np.full(p.shape[:-1], 0.5)
    for _ in range(n_iter):
        a = (1.0 - s)[..., None]
        b = s[..., None]
        c = (1.0 - t)[..., None]
        d = t[..., None]
        f = a * c * p00 + b * c * p10 + a * d * p01 + b * d * p11 - p
        dfs = c * (p10 - p00) + d * (p11 - p01)
        dft = a * (p01 - p00) + b * (p11 - p10)
        det = dfs[..., 0] * dft[..., 1] - dfs[..., 1] * dft[..., 0]
        det = np.where(np.abs(det) < 1e-12, 1e-12, det)
        ds = (-f[..., 0] * dft[..., 1] + f[..., 1] * dft[..., 0]) / det
        dt = (-dfs[..., 0] * f[..., 1] + dfs[..., 1] * f[..., 0]) / det
        s = s + ds
        t = t + dt
    return s, t


def regrid_weights(src_lat, src_lon, dst_lat, dst_lon):
    nys, nxs = src_lat.shape
    tree, scale = _kdtree(src_lat, src_lon)
    slat = src_lat.reshape(-1).astype(np.float64)
    slon = src_lon.reshape(-1).astype(np.float64)
    dlat = np.asarray(dst_lat, dtype=np.float64).reshape(-1)
    dlon = np.asarray(dst_lon, dtype=np.float64).reshape(-1)
    _, near = tree.query(np.stack([dlon * scale, dlat], axis=-1))
    n_i = (near % nxs).astype(np.int64)
    n_j = (near // nxs).astype(np.int64)
    n_dst = dlat.size
    idx = np.zeros((n_dst, 4), dtype=np.int32)
    w = np.zeros((n_dst, 4), dtype=np.float32)
    valid = np.zeros(n_dst, dtype=bool)
    for dj, di in ((0, 0), (0, -1), (-1, 0), (-1, -1)):
        j0 = n_j + dj
        i0 = n_i + di
        can = (j0 >= 0) & (j0 <= nys - 2) & (i0 >= 0) & (i0 <= nxs - 2) & (~valid)
        if not can.any():
            continue
        base = j0[can] * nxs + i0[can]
        p00 = np.stack([slon[base], slat[base]], axis=-1)
        p10 = np.stack([slon[base + 1], slat[base + 1]], axis=-1)
        p01 = np.stack([slon[base + nxs], slat[base + nxs]], axis=-1)
        p11 = np.stack([slon[base + nxs + 1], slat[base + nxs + 1]], axis=-1)
        p = np.stack([dlon[can], dlat[can]], axis=-1)
        s, t = _invert_bilinear(p00, p10, p01, p11, p)
        ok = (s >= -1e-4) & (s <= 1 + 1e-4) & (t >= -1e-4) & (t <= 1 + 1e-4)
        if not ok.any():
            continue
        sel = np.where(can)[0][ok]
        b = base[ok]
        idx[sel, 0] = b
        idx[sel, 1] = b + 1
        idx[sel, 2] = b + nxs
        idx[sel, 3] = b + nxs + 1
        ss = np.clip(s[ok], 0.0, 1.0)
        tt = np.clip(t[ok], 0.0, 1.0)
        w[sel, 0] = ((1 - ss) * (1 - tt)).astype(np.float32)
        w[sel, 1] = (ss * (1 - tt)).astype(np.float32)
        w[sel, 2] = ((1 - ss) * tt).astype(np.float32)
        w[sel, 3] = (ss * tt).astype(np.float32)
        valid[sel] = True
    if (~valid).any():
        fb = np.where(~valid)[0]
        idx[fb, 0] = n_j[fb] * nxs + n_i[fb]
        w[fb, 0] = 1.0
    return idx, w, valid


# ---------------------------------------------------------------- AGL 插值表(主线复制)
def agl_table(z_agl, targets, use_10m_anchor):
    nlev, ny, nx = z_agl.shape
    lnz = np.log(np.maximum(z_agl.astype(np.float64), 1e-3))
    nt = len(targets)
    idx = np.full((nt, ny, nx), -3, dtype=np.int16)
    w = np.zeros((nt, ny, nx), dtype=np.float32)
    stats = {}
    for ti, h in enumerate(targets):
        if use_10m_anchor and h == 10:
            idx[ti] = -2
            stats[str(h)] = {"below_first": 0, "above_top": 0,
                             "use_10m_channel": int(ny * nx)}
            continue
        k = np.sum(z_agl <= h, axis=0).astype(np.int64) - 1
        below = k < 0
        above = (~below) & (k >= nlev - 1)
        kc = np.clip(k, 0, nlev - 2)
        z1 = np.take_along_axis(lnz, (kc + 1)[None], axis=0)[0]
        z0 = np.take_along_axis(lnz, kc[None], axis=0)[0]
        ww = np.clip((z1 - np.log(h)) / np.maximum(z1 - z0, 1e-12), 0.0, 1.0)
        idx[ti] = kc.astype(np.int16)
        w[ti] = ww.astype(np.float32)
        if below.any():
            if use_10m_anchor:
                wb = (lnz[0] - np.log(float(h))) / (lnz[0] - np.log(10.0))
                idx[ti][below] = -1
                w[ti][below] = np.clip(wb, 0.0, 1.0)[below].astype(np.float32)
        stats[str(h)] = {"below_first": int(below.sum()), "above_top": int(above.sum())}
    return idx, w, stats


# ---------------------------------------------------------------- 地理数据聚合(主线复制)
def fit_index_map(lat2d, lon2d, deg=3):
    x = lon2d.reshape(-1).astype(np.float64)
    y = lat2d.reshape(-1).astype(np.float64)
    ii, jj = np.meshgrid(np.arange(lon2d.shape[1]), np.arange(lat2d.shape[0]))
    ii = ii.reshape(-1).astype(np.float64)
    jj = jj.reshape(-1).astype(np.float64)
    xm, xs = x.mean(), x.std() + 1e-12
    ym, ys = y.mean(), y.std() + 1e-12
    xn, yn = (x - xm) / xs, (y - ym) / ys

    def terms(a, b):
        t = [np.ones_like(a), a, b, a * a, a * b, b * b]
        if deg >= 3:
            t += [a ** 3, a * a * b, a * b * b, b ** 3]
        return np.stack(t, axis=-1)

    A = terms(xn, yn)
    ci = np.linalg.lstsq(A, ii, rcond=None)[0]
    cj = np.linalg.lstsq(A, jj, rcond=None)[0]
    res = max(float(np.abs(A @ ci - ii).max()), float(np.abs(A @ cj - jj).max()))

    def func(glon, glat):
        gx = (np.asarray(glon, dtype=np.float64).reshape(-1) - xm) / xs
        gy = (np.asarray(glat, dtype=np.float64).reshape(-1) - ym) / ys
        B = terms(gx, gy)
        return B @ ci, B @ cj

    return func, res


def pixel_cell_index(lats, lons, imap, ny, nx):
    lon2d, lat2d = np.meshgrid(lons, lats)
    fi, fj = imap(lon2d, lat2d)
    ii = np.floor(fi).astype(np.int64)
    jj = np.floor(fj).astype(np.int64)
    ok = (ii >= 0) & (ii < nx) & (jj >= 0) & (jj < ny)
    return np.where(ok, jj * nx + ii, -1)


def agg_class(cell, vals, ncat, ny, nx):
    ncell = ny * nx
    cls = np.rint(vals).astype(np.int64)
    ok = (cell >= 0) & np.isfinite(vals) & (cls >= 1) & (cls <= ncat)
    comb = (cls[ok] - 1) * ncell + cell[ok]
    return np.bincount(comb, minlength=ncat * ncell).reshape(ncat, ny, nx)


def fill_nearest(arr, lat2d, lon2d):
    orig_shape = np.shape(arr)
    ny, nx = lat2d.shape
    flat = np.array(arr, dtype=np.float64, copy=True).reshape(-1, ny * nx)
    bad = np.isnan(flat).any(axis=0)
    if not bad.any():
        return np.array(arr, dtype=np.float32).reshape(orig_shape), 0
    flat_lat = lat2d.reshape(-1)
    flat_lon = lon2d.reshape(-1)
    scale = float(np.cos(np.radians(np.mean(flat_lat))))
    good = ~bad
    tree = cKDTree(np.stack([flat_lon[good] * scale, flat_lat[good]], axis=-1))
    want = np.where(bad)[0]
    _, near = tree.query(np.stack([flat_lon[want] * scale, flat_lat[want]], axis=-1))
    src = np.where(good)[0][near]
    flat[:, want] = flat[:, src]
    return flat.reshape(orig_shape).astype(np.float32), int(bad.sum())


def agg_cont(cell, vals, ny, nx):
    ncell = ny * nx
    ok = (cell >= 0) & np.isfinite(vals)
    comb = cell[ok]
    ssum = np.bincount(comb, weights=vals[ok], minlength=ncell).reshape(ny, nx)
    scnt = np.bincount(comb, minlength=ncell).reshape(ny, nx).astype(np.float64)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(scnt > 0, ssum / np.maximum(scnt, 1), np.nan)


def noah_z0(dominant, vegfra, shdmin, shdmax):
    z0min_tab = np.array([Z0_MIN[c] for c in range(1, 22)])
    z0max_tab = np.array([Z0_MAX[c] for c in range(1, 22)])
    ok = dominant >= 1
    dc = np.clip(dominant, 1, 21)
    z0min = z0min_tab[dc - 1]
    z0max = z0max_tab[dc - 1]
    interp = np.clip((vegfra - shdmin) / np.maximum(shdmax - shdmin, 1e-6), 0.0, 1.0)
    z0 = np.where(vegfra >= shdmax, z0max,
                  np.where(vegfra <= shdmin, z0min,
                           np.where(shdmax > shdmin, z0min + interp * (z0max - z0min),
                                    0.5 * (z0min + z0max))))
    return np.where(ok, z0, np.nan).astype(np.float32)


# ---------------------------------------------------------------- 读取几何(改:LES HGT 回退)
def load_geom(path):
    """主线 load_geom 同构;LES 0713 无 HGT 时用 PHB[0,0]/g 重建(自建项,见模块 docstring)。"""
    with Dataset(path) as nc:
        phb0 = np.asarray(nc.variables['PHB'][0], dtype=np.float64)
        if 'HGT' in nc.variables:
            hgt = np.asarray(nc.variables['HGT'][0], dtype=np.float64)
            hgt_src = 'HGT(文件原生)'
        else:
            hgt = np.asarray(phb0[0], dtype=np.float64) / G
            hgt_src = 'PHB[0,0]/g(重建,0713 LES 无 HGT 输出)'
        d = {
            'hgt': hgt,
            'phb': phb0,
            'xlat': np.asarray(nc.variables['XLAT'][0], dtype=np.float64),
            'xlong': np.asarray(nc.variables['XLONG'][0], dtype=np.float64),
            'xlat_u': np.asarray(nc.variables['XLAT_U'][0], dtype=np.float64),
            'xlong_u': np.asarray(nc.variables['XLONG_U'][0], dtype=np.float64),
            'xlat_v': np.asarray(nc.variables['XLAT_V'][0], dtype=np.float64),
            'xlong_v': np.asarray(nc.variables['XLONG_V'][0], dtype=np.float64),
            'hgt_source': hgt_src,
        }
        for name in ('ZNU', 'ZNW'):
            d[name.lower()] = (np.asarray(nc.variables[name][0], dtype=np.float64)
                               if name in nc.variables else None)
        d['attrs'] = {}
        for k in ['MAP_PROJ', 'TRUELAT1', 'TRUELAT2', 'STAND_LON', 'DX', 'DY',
                  'CEN_LAT', 'CEN_LON', 'MMINLU']:
            if k in nc.ncattrs():
                v = nc.getncattr(k)
                d['attrs'][k] = v if isinstance(v, str) else float(v)
    z_if = d['phb'] / G - d['hgt'][None, :, :]
    d['z_if'] = z_if
    d['z_mass'] = 0.5 * (z_if[:-1] + z_if[1:])
    return d


def main():
    ap = argparse.ArgumentParser(description="sidequest LES 100m 静态场与几何表(主线 10 号同构)")
    ap.add_argument("--fine_file", default=None, help="LES 文件(默认 0713 首文件)")
    ap.add_argument("--coarse_file", default=None, help="meso d04 文件(默认 0713 训练窗首文件)")
    ap.add_argument("--out_dir", default=OUT_STATIC)
    ap.add_argument("--geog_dir", default=GEOG_BASE)
    args = ap.parse_args()

    import glob as _glob
    fine_file = args.fine_file or sorted(
        _glob.glob(os.path.join(CASES['0713']['les'], "wrfout_d01_*")))[0]
    coarse_file = args.coarse_file or os.path.join(
        CASES['0713']['meso'], "wrfout_d04_2020-07-13_00:00:00")
    ensure_dir(args.out_dir)
    rep = {}
    out = {}

    print("fine   : " + fine_file)
    print("coarse : " + coarse_file)
    fine = load_geom(fine_file)
    coarse = load_geom(coarse_file)
    ny_f, nx_f = fine['hgt'].shape
    ny_c, nx_c = coarse['hgt'].shape
    rep['hgt_source'] = {'fine': fine['hgt_source'], 'coarse': coarse['hgt_source']}

    # ---- HGT 重建口径自证:0730 LES 同时有 PHB/HGT ----
    with Dataset(sorted(_glob.glob(
            os.path.join(CASES['0730']['les'], "wrfout_d01_*")))[0]) as nc:
        _phb = np.asarray(nc.variables['PHB'][0, 0], dtype=np.float64)
        _hgt = np.asarray(nc.variables['HGT'][0], dtype=np.float64)
        rep['hgt_derivation_check_0730'] = {
            'max_abs_diff_m': float(np.abs(_phb / G - _hgt).max()),
            'note': '0713 LES 未输出 HGT,用 PHB[0,0]/g 重建;本项在 0730(两者齐备)'
                    '上验证重建公式,WRF 定义最底 w 面基态位势=地形高度',
        }
        hgt_0730 = _hgt
        znw_0730 = (np.asarray(nc.variables['ZNW'][0], dtype=np.float64)
                    if 'ZNW' in nc.variables else None)

    # ---- 0713 vs 0730 地形/z_agl 差异(单 statics 决策依据) ----
    dterr = fine['hgt'] - hgt_0730
    with Dataset(sorted(_glob.glob(
            os.path.join(CASES['0730']['les'], "wrfout_d01_*")))[0]) as nc:
        _phb30 = np.asarray(nc.variables['PHB'][0], dtype=np.float64)
        _zif30 = _phb30 / G - _hgt[None]
        _zmass30 = 0.5 * (_zif30[:-1] + _zif30[1:])
    dzm = fine['z_mass'][:23] - _zmass30[:23]
    rep['les_case_geometry_diff_0713_vs_0730'] = {
        'terrain_max_abs_m': float(np.abs(dterr).max()),
        'terrain_mean_abs_m': float(np.abs(dterr).mean()),
        'terrain_std_m': float(dterr.std()),
        'pixels_abs_gt_100m': int((np.abs(dterr) > 100).sum()),
        'pixels_total': int(dterr.size),
        'zagl_mass_max_abs_by_level_0_5_10_20_22': [
            round(float(np.abs(dzm[k]).max()), 2) for k in (0, 5, 10, 20, 22)],
        'zagl_mass_mean_abs_m': float(np.abs(dzm).mean()),
        'decision': 'statics 取训练个例 0713;测试帧(0730)共用,AGL 表引用误差'
                    '在主指标层(层 0..10,≤500 m)≤ ~9 m,z_agl level0 ≤0.27 m;'
                    '差异来自两次 WRF run 的地形平滑实现,非域位移(XLAT/XLONG 逐点相等)',
    }

    # ---- 方案地形一致性(主线同款检查,对象换成 meso d04 myj vs ysu) ----
    try:
        with Dataset(sorted(_glob.glob(
                os.path.join(CASES['0713']['ysu_meso'], "wrfout_d04_*")))[0]) as nc:
            hgt_ysu = np.asarray(nc.variables['HGT'][0], dtype=np.float64)
        rep['hgt_scheme_maxdiff_fine_m'] = float(np.abs(hgt_ysu - coarse['hgt']).max())
    except Exception as e:  # noqa: BLE001
        rep['hgt_scheme_check'] = str(e)

    if fine['znw'] is not None:
        rep['eta_znw_maxdiff_vs_namelist_fine'] = float(
            np.abs(fine['znw'] - np.array(ETA_NAMELIST)).max())
    if coarse['znw'] is not None:
        rep['eta_znw_maxdiff_vs_namelist_coarse'] = float(
            np.abs(coarse['znw'] - np.array(ETA_NAMELIST)).max())
    if (coarse['znw'] is not None) and (znw_0730 is not None):
        rep['eta_znw_maxdiff_d04_vs_les0730'] = float(
            np.abs(coarse['znw'] - znw_0730).max())
    rep['z_iface0_abs_max_m'] = float(np.abs(fine['z_if'][0]).max())
    rep['attrs_fine'] = fine['attrs']
    rep['attrs_coarse'] = coarse['attrs']
    assert fine['attrs']['MAP_PROJ'] == coarse['attrs']['MAP_PROJ'] == 3
    proj = {'truelat1': fine['attrs']['TRUELAT1'], 'truelat2': fine['attrs']['TRUELAT2'],
            'stand_lon': fine['attrs']['STAND_LON']}

    # ------------------------------------------------------------ 重网格权重(主线同款)
    imap_f, imap_res_f = fit_index_map(fine['xlat'], fine['xlong'])
    imap_c, imap_res_c = fit_index_map(coarse['xlat'], coarse['xlong'])
    rep['index_map_res_cell'] = {'fine': imap_res_f, 'coarse': imap_res_c}
    classes = {
        'mass': (fine['xlat'], fine['xlong'], coarse['xlat'], coarse['xlong']),
        'u': (fine['xlat_u'], fine['xlong_u'], coarse['xlat_u'], coarse['xlong_u']),
        'v': (fine['xlat_v'], fine['xlong_v'], coarse['xlat_v'], coarse['xlong_v']),
    }
    for cls, (flat, flon, clat, clon) in classes.items():
        idx, w, valid = regrid_weights(clat, clon, flat, flon)
        out['regrid_idx_' + cls] = idx
        out['regrid_w_' + cls] = w
        out['regrid_valid_' + cls] = valid
        out['regrid_shape_' + cls] = np.array(clat.shape, dtype=np.int32)
        lat_r = (w * clat.reshape(-1)[idx]).sum(axis=1).reshape(flat.shape)
        lon_r = (w * clon.reshape(-1)[idx]).sum(axis=1).reshape(flon.shape)
        rep['regrid_' + cls] = {
            'invalid': int((~valid).sum()),
            'lat_err_max_m': float(np.abs(lat_r - flat).max() * 111320.0),
            'lon_err_max_m': float(np.abs(lon_r - flon).max() * 111320.0
                                   * np.cos(np.radians(float(np.nanmean(flat))))),
        }
    print("重网格校验(mass): " + json.dumps(jsonable(rep['regrid_mass'])))

    # ------------------------------------------------------------ AGL 表(主线同款,LES z_agl 全 61 层)
    agl_idx_m, agl_w_m, st_m = agl_table(fine['z_mass'], TARGET_AGL, True)
    agl_idx_i, agl_w_i, st_i = agl_table(fine['z_if'], TARGET_AGL, False)
    out['agl_targets'] = np.array(TARGET_AGL, dtype=np.float32)
    out['agl_idx_mass'] = agl_idx_m
    out['agl_w_mass'] = agl_w_m
    out['agl_idx_iface'] = agl_idx_i
    out['agl_w_iface'] = agl_w_i
    rep['agl_mass'] = st_m
    rep['agl_iface'] = st_i

    # 层选择规则自证(预登记 §2 口径:AGL<1 km 20 层 + 3 背景层 = 23)
    prof = fine['z_mass'].mean(axis=(1, 2))
    rep['level_selection'] = {
        'below_1000m_mean_levels': int((prof < 1000).sum()),
        'below_2000m_mean_levels': int((prof < 2000).sum()),
        'n_mass_stored': N_MASS, 'n_iface_stored': N_IFACE,
        'mean_profile_first23': [round(float(x), 1) for x in prof[:23]],
        'note': 'LES 与 meso d04 同垂直 eta 网格:20 层<1 km、40 层<2 km,'
                '与主线层选择口径(层 0..22)一致',
    }

    # ------------------------------------------------------------ 几何(主线同款)
    out['hgt_fine'] = fine['hgt'].astype(np.float32)
    out['zagl_mass_fine'] = fine['z_mass'][:N_MASS].astype(np.float32)
    out['zagl_iface_fine'] = fine['z_if'][:N_IFACE].astype(np.float32)
    out['xlat_fine'] = fine['xlat'].astype(np.float32)
    out['xlong_fine'] = fine['xlong'].astype(np.float32)
    out['hgt_coarse'] = coarse['hgt'].astype(np.float32)
    out['zagl_mass_coarse'] = coarse['z_mass'][:N_MASS].astype(np.float32)
    out['zagl_iface_coarse'] = coarse['z_if'][:N_IFACE].astype(np.float32)
    out['xlat_coarse'] = coarse['xlat'].astype(np.float32)
    out['xlong_coarse'] = coarse['xlong'].astype(np.float32)
    if fine['znu'] is not None:
        out['znu_fine'] = fine['znu'].astype(np.float32)
        out['znw_fine'] = fine['znw'].astype(np.float32)
    if coarse['znu'] is not None:
        out['znu_coarse'] = coarse['znu'].astype(np.float32)
        out['znw_coarse'] = coarse['znw'].astype(np.float32)

    # ------------------------------------------------------------ 下垫面(主线同款)
    lat_min = min(fine['xlat'].min(), coarse['xlat'].min())
    lat_max = max(fine['xlat'].max(), coarse['xlat'].max())
    lon_min = min(fine['xlong'].min(), coarse['xlong'].min())
    lon_max = max(fine['xlong'].max(), coarse['xlong'].max())

    lu, lats, lons, lu_idx = read_geog_region(
        os.path.join(args.geog_dir, LANDUSE_DIR), lat_min, lat_max, lon_min, lon_max)
    lu = lu[0]
    ncat = int(lu_idx.get('category_max', 21))
    print("landuse 区域 {} 类别 1..{}".format(lu.shape, ncat))
    cell_f = pixel_cell_index(lats, lons, imap_f, ny_f, nx_f)
    cell_c = pixel_cell_index(lats, lons, imap_c, ny_c, nx_c)
    cnt_f = agg_class(cell_f, lu.reshape(-1), ncat, ny_f, nx_f)
    cnt_c = agg_class(cell_c, lu.reshape(-1), ncat, ny_c, nx_c)
    tot_f = cnt_f.sum(axis=0)
    tot_c = cnt_c.sum(axis=0)
    frac_f, n_fill_f = fill_nearest(np.where(tot_f > 0, cnt_f / np.maximum(tot_f, 1), np.nan),
                                    fine['xlat'], fine['xlong'])
    frac_c, n_fill_c = fill_nearest(np.where(tot_c > 0, cnt_c / np.maximum(tot_c, 1), np.nan),
                                    coarse['xlat'], coarse['xlong'])
    rep['landuse'] = {
        'dataset': LANDUSE_DIR, 'ncat': ncat,
        'pixels_per_cell_fine': [int(tot_f.min()), float(np.median(tot_f)), int(tot_f.max())],
        'pixels_per_cell_coarse': [int(tot_c.min()), float(np.median(tot_c)), int(tot_c.max())],
        'frac_sum_min': float(frac_f.sum(axis=0).min()),
        'frac_sum_max': float(frac_f.sum(axis=0).max()),
        'filled_nearest_fine': n_fill_f, 'filled_nearest_coarse': n_fill_c,
    }

    green, glats, glons, gr_idx = read_geog_region(
        os.path.join(args.geog_dir, GREENFRAC_DIR), lat_min, lat_max, lon_min, lon_max)
    print("greenfrac 区域 {} (12 月)".format(green.shape))
    cell_fg = pixel_cell_index(glats, glons, imap_f, ny_f, nx_f)
    cell_cg = pixel_cell_index(glats, glons, imap_c, ny_c, nx_c)
    veg_month_f, veg_month_c = [], []
    fill_gf, fill_gc = 0, 0
    for m in range(12):
        vf, nf_ = fill_nearest(agg_cont(cell_fg, green[m].reshape(-1), ny_f, nx_f),
                               fine['xlat'], fine['xlong'])
        vc, nc_ = fill_nearest(agg_cont(cell_cg, green[m].reshape(-1), ny_c, nx_c),
                               coarse['xlat'], coarse['xlong'])
        veg_month_f.append(vf)
        veg_month_c.append(vc)
        fill_gf += nf_
        fill_gc += nc_
    rep['greenfrac'] = {'filled_nearest_fine_monthly': fill_gf,
                        'filled_nearest_coarse_monthly': fill_gc,
                        'month_mean_region': [round(float(np.nanmean(green[m])), 4)
                                              for m in range(12)]}
    veg_f = veg_month_f[JULY]
    veg_c = veg_month_c[JULY]
    shdmin_f = np.min(np.stack(veg_month_f), axis=0)
    shdmax_f = np.max(np.stack(veg_month_f), axis=0)
    shdmin_c = np.min(np.stack(veg_month_c), axis=0)
    shdmax_c = np.max(np.stack(veg_month_c), axis=0)

    dom_f = np.argmax(frac_f, axis=0) + 1
    dom_c = np.argmax(frac_c, axis=0) + 1
    z0_f = noah_z0(dom_f, veg_f, shdmin_f, shdmax_f)
    z0_c = noah_z0(dom_c, veg_c, shdmin_c, shdmax_c)
    water_f = frac_f[16] + (frac_f[20] if ncat >= 21 else 0.0)
    water_c = frac_c[16] + (frac_c[20] if ncat >= 21 else 0.0)
    land_f = water_f < 0.2
    land_c = water_c < 0.2
    for tag, z0, dom in (('fine', z0_f, dom_f), ('coarse', z0_c, dom_c)):
        rep['z0_' + tag] = {
            'min': float(np.min(z0)), 'mean': float(np.mean(z0)),
            'max': float(np.max(z0)),
            'urban_cells': int((dom == 13).sum()),
            'water_cells': int(((dom == 17) | (dom == 21)).sum()),
        }
    rep['vegfra_july'] = {
        'fine_mean': float(np.mean(veg_f)), 'fine_mean_land': float(np.mean(veg_f[land_f])),
        'fine_water_frac': float(np.mean(water_f)),
        'coarse_mean': float(np.mean(veg_c)),
        'coarse_mean_land': float(np.mean(veg_c[land_c])),
        'coarse_water_frac': float(np.mean(water_c)),
    }

    spots = {'shenzhen': (22.55, 114.06), 'hongkong': (22.32, 114.17),
             'daya_bay_sea': (22.60, 114.55), 'zhuhai': (22.27, 113.58)}
    rep['spot_checks'] = {}
    for name, (la, lo) in spots.items():
        entry = {}
        for tag, imap, ny, nx, dom, z0, vg, wf in (
                ('fine', imap_f, ny_f, nx_f, dom_f, z0_f, veg_f, water_f),
                ('coarse', imap_c, ny_c, nx_c, dom_c, z0_c, veg_c, water_c)):
            fi, fj = imap(np.array([lo]), np.array([la]))
            jj, ii = int(np.floor(fj[0])), int(np.floor(fi[0]))
            if 0 <= jj < ny and 0 <= ii < nx:
                entry[tag] = {'cell': [jj, ii], 'dom_class': int(dom[jj, ii]),
                              'logz0': round(float(np.log(max(z0[jj, ii], 1e-9))), 4),
                              'vegfra': round(float(vg[jj, ii]), 4),
                              'water': round(float(wf[jj, ii]), 4)}
        rep['spot_checks'][name] = entry
    out['frac_fine'] = frac_f.astype(np.float32)
    out['frac_coarse'] = frac_c.astype(np.float32)
    out['urban_fine'] = frac_f[12].astype(np.float32)
    out['water_fine'] = water_f.astype(np.float32)
    out['vegfra_fine'] = veg_f.astype(np.float32)
    out['shdmin_fine'] = shdmin_f.astype(np.float32)
    out['shdmax_fine'] = shdmax_f.astype(np.float32)
    out['logz0_fine'] = np.log(np.maximum(z0_f, 1e-6)).astype(np.float32)
    out['urban_coarse'] = frac_c[12].astype(np.float32)
    out['water_coarse'] = water_c.astype(np.float32)
    out['vegfra_coarse'] = veg_c.astype(np.float32)
    out['shdmin_coarse'] = shdmin_c.astype(np.float32)
    out['shdmax_coarse'] = shdmax_c.astype(np.float32)
    out['logz0_coarse'] = np.log(np.maximum(z0_c, 1e-6)).astype(np.float32)

    # ------------------------------------------------------------ 保存(主线同款 + LES 形状)
    out['dst_shape_mass'] = np.array([ny_f, nx_f], dtype=np.int32)
    out['dst_shape_u'] = np.array([ny_f, nx_f + 1], dtype=np.int32)
    out['dst_shape_v'] = np.array([ny_f + 1, nx_f], dtype=np.int32)
    out['dst_shape_w'] = np.array([ny_f, nx_f], dtype=np.int32)
    out['canvas_shape'] = np.array([ny_f + 1, nx_f + 1], dtype=np.int32)
    npz_path = os.path.join(args.out_dir, "statics.npz")
    np.savez_compressed(npz_path, **out)
    meta = {
        "generated": datetime.now().strftime('%Y-%m-%dT%H:%M:%S'),
        "fine_file": fine_file, "coarse_file": coarse_file,
        "sidequest": "les100m(深圳 1km→100m LES 试点),与主线 10_extract_statics 同构",
        "eta": {
            "e_vert": 62, "p_top_requested": 5000.0,
            "eta_levels": ETA_NAMELIST,
            "source": "namelist.input_SZ.6d eta_levels(主线同源);LES namelist.input_les.1d "
                      "e_vert=62/p_top=5000 与之一致;0713 LES 未输出 ZNU/ZNW,0730 LES "
                      "ZNW 与 d04 ZNW、namelist 三者一致性见 validations",
        },
        "projection": {"map_proj": 3, "map_proj_char": "Mercator",
                       "truelat1": proj['truelat1'], "truelat2": proj['truelat2'],
                       "stand_lon": proj['stand_lon'],
                       "dx_fine": 111.111, "dy_fine": 111.111, "dx_coarse": 1000.0,
                       "note": "重网格不依赖投影公式,最近节点 + 经纬度平面逆双线性(主线同法)"},
        "landuse": {"dataset": LANDUSE_DIR, "mminlu": "MODIFIED_IGBP_MODIS_NOAH",
                    "num_land_cat": 21, "iswater": 17, "isurban": 13, "isice": 15,
                    "islake": 21, "z0_table_source": "WRF v4.2.1 VEGPARM.TBL"},
        "greenfrac": {"dataset": GREENFRAC_DIR, "month": 7, "scale_factor": 0.01},
        "z0_formula": "Noah Z0BRD (module_sf_noahlsv.F): SHDFAC>=SHDMAX -> Z0MAX; "
                      "SHDFAC<=SHDMIN -> Z0MIN; 否则线性插值。SHDFAC = 7 月 VEGFRA, "
                      "SHDMIN/SHDMAX = 12 月最小/最大值。水面为表值。",
        "z0_note_selfbuilt": "粗端/细端 log z0 均为项目自建项:老师未提供数据,由服务器共享 "
                            "WPS 静态地理数据(MODIS 下垫面 + 月植被覆盖度)按 WRF Noah "
                            "Z0BRD 公式离线重建,水面按月均表值",
        "hgt_note_selfbuilt": "0713 LES 的 HGT 由 PHB[0,0]/g 重建(WRF 定义,自建口径),"
                             "0730 上验证误差 ≤ 4.5e-5 m;z_agl 一律 PHB/g − HGT",
        "y0_design": {
            "regrid": "d04 -> LES 原生交错位置双线性权重(regrid_idx_*/regrid_w_*);"
                      "U/V/质量点各自独立",
            "agl_tables": "idx>=0: w*f[idx]+(1-w)*f[idx+1]; idx=-1: 低于首层,与 10 m 通道"
                          "按对数律插值; idx=-2: 目标 10 m 直接取 10 m 通道",
        },
        "n_levels": {"mass_stored": N_MASS, "iface_stored": N_IFACE, "n_levels_total": 61},
        "canvas": {"dst_shape": [ny_f, nx_f], "canvas_shape": [ny_f + 1, nx_f + 1],
                   "note": "画布 = 存储网格 + 1(主线 place() 语义);训练期随机裁剪 "
                           "240×240 是 Dataset 配置(hr_cropped_shape),不属于 statics"},
        "validations": rep,
    }
    meta_path = os.path.join(args.out_dir, "meta.json")
    with open(meta_path, 'w') as f:
        json.dump(jsonable(meta), f, indent=2, ensure_ascii=False)
    print("\n写出: {} ({:.1f} MB), {}".format(
        npz_path, os.path.getsize(npz_path) / 1e6, meta_path))
    print("\n=== 校验汇总(关键项)===")
    for k in ('hgt_derivation_check_0730', 'les_case_geometry_diff_0713_vs_0730',
              'hgt_scheme_maxdiff_fine_m', 'eta_znw_maxdiff_vs_namelist_coarse',
              'eta_znw_maxdiff_d04_vs_les0730', 'z_iface0_abs_max_m',
              'level_selection'):
        print(k, ":", json.dumps(jsonable(rep.get(k)), ensure_ascii=False)[:400])
    print("regrid:", json.dumps({k: rep['regrid_' + k] for k in ('mass', 'u', 'v')}))


if __name__ == "__main__":
    main()
