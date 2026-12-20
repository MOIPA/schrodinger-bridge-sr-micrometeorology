# -*- coding: utf-8 -*-
"""sidequest_les100m · 10 号:数据探针(运行在服务器,只读共享数据)。

回答的问题(全部写 JSON 落 results/):
  1) LES / meso d04 的维度、DX、变量形状、交错结构;
  2) AGL 廓线(PHB/g − HGT,主线同口径):逐层 mean/min/max,统计 <1km / <2km 层数
     (两个个例都算 —— 层集合是否一致的判据);
  3) 文件内 Times 结构(meso d04 每文件 6 帧 10 分钟?LES 每文件 10/60 帧 1 分钟?);
  4) 预登记切分窗内的时间对齐:meso d04 帧时刻 ⊆ LES 帧时刻(逐帧配对可否成立);
  5) ysu 两套的可用性盘点(文件数/时间覆盖,不抽帧)。

运行(登录节点,~2 分钟):
  python sidequest_les100m/scripts/10_probe.py --out sidequest_les100m/results/probe.json
"""
import argparse
import glob
import json
import os
import re
import sys
from datetime import datetime, timedelta

import numpy as np
from netCDF4 import Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from les_common import CASES, G, SPLIT_SPEC, read_times, split_hours

T_RE = re.compile(r"_(\d{4}-\d{2}-\d{2}_\d{2}:\d{2}:\d{2})$")


def fname_time(path):
    m = T_RE.search(os.path.basename(path))
    return m.group(1) if m else None


def agl_report(nc):
    """主线 00_probe_wrf_data.level_report 同口径:PHB/g − HGT。

    LES 输出不含 HGT(逐帧历史流只留了 PHB):按 WRF 定义,最底层 w 面
    (bottom_top_stag=0)的基态位势即地形高度,故 HGT ≡ PHB[:,0]/g(常量)。
    该推导为项目自算口径,与大纲"PHB/g − HGT"规则一致(HGT 本身由 PHB 重建)。
    """
    phb = np.asarray(nc.variables['PHB'][0], dtype=np.float64)
    if 'HGT' in nc.variables:
        hgt = np.asarray(nc.variables['HGT'][0], dtype=np.float64)
        hgt_src = 'HGT'
    else:
        hgt = np.asarray(nc.variables['PHB'][0, 0], dtype=np.float64) / G
        hgt_src = 'PHB[0,0]/g'
    z_if = phb / G - hgt[None, :, :]
    z_m = 0.5 * (z_if[:-1] + z_if[1:])
    prof_m = z_m.mean(axis=(1, 2))
    return {
        "hgt_source": hgt_src,
        "n_mass": int(z_m.shape[0]), "n_iface": int(z_if.shape[0]),
        "mass_mean": [round(float(x), 1) for x in prof_m],
        "mass_min0": round(float(z_m.min()), 1),
        "mass_max22": round(float(z_m[:23].max()), 1),
        "mass_mean_first23": [round(float(x), 1) for x in prof_m[:23]],
        "below_1000m_mean": int((prof_m < 1000).sum()),
        "below_2000m_mean": int((prof_m < 2000).sum()),
        "mass_min_per_lev_first25": [round(float(x), 1) for x in z_m.min(axis=(1, 2))[:25]],
        "mass_max_per_lev_first25": [round(float(x), 1) for x in z_m.max(axis=(1, 2))[:25]],
        "iface_mean_first5": [round(float(x), 1) for x in z_if.mean(axis=(1, 2))[:5]],
        "hgt_stats": {"min": round(float(hgt.min()), 1), "max": round(float(hgt.max()), 1),
                      "mean": round(float(hgt.mean()), 1)},
    }


def grid_report(nc, tag):
    rep = {}
    for k in ('DX', 'DY', 'MAP_PROJ', 'CEN_LAT', 'CEN_LON', 'TRUELAT1', 'TRUELAT2',
              'STAND_LON', 'MMINLU'):
        if k in nc.ncattrs():
            rep[k] = str(nc.getncattr(k))
    dims = {d: int(nc.dimensions[d].size) for d in nc.dimensions}
    rep['dims'] = {k: v for k, v in dims.items()
                   if k in ('Time', 'bottom_top', 'bottom_top_stag', 'south_north',
                            'south_north_stag', 'west_east', 'west_east_stag')}
    shapes = {}
    for v in ('U', 'V', 'W', 'U10', 'V10', 'PHB', 'HGT', 'T', 'PH', 'TH2',
              'RMOL', 'UST', 'PBLH', 'HFX', 'T2', 'PSFC', 'COSZEN', 'XLAT', 'XLONG'):
        if v in nc.variables:
            shapes[v] = list(nc.variables[v].shape)
    rep['var_shapes'] = shapes
    return rep


def scan_times_dir(pattern, per_file_limit=0):
    """列出目录全部文件名时刻 + 抽样文件内的 Times(首/中/尾各 1 个文件)。"""
    files = sorted(glob.glob(pattern))
    ftimes = [fname_time(f) for f in files]
    inner = {}
    for idx in ([0, len(files) // 2, -1] if files else []):
        with Dataset(files[idx]) as nc:
            ts = read_times(nc)
        inner[os.path.basename(files[idx])] = {
            "n_frames": len(ts),
            "first": ts[0].strftime('%Y-%m-%d_%H:%M:%S'),
            "last": ts[-1].strftime('%Y-%m-%d_%H:%M:%S'),
        }
    return files, ftimes, inner


def les_all_frame_times(case, window=None):
    """逐文件读 Times 头(只读 Times 变量,快),返回 [(datetime, path, frame_idx)]。"""
    out = []
    for p in sorted(glob.glob(os.path.join(CASES[case]['les'], "wrfout_d01_*"))):
        with Dataset(p) as nc:
            ts = read_times(nc)
        for i, dt in enumerate(ts):
            if window and not (window[0] <= dt <= window[1]):
                continue
            out.append((dt, p, i))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rep = {"generated": datetime.now().strftime('%Y-%m-%dT%H:%M:%S'), "cases": {}}

    for case in ("0713", "0730"):
        c = CASES[case]
        crep = {}

        # ---- LES 第一个文件:网格 + AGL ----
        les_files = sorted(glob.glob(os.path.join(c['les'], "wrfout_d01_*")))
        with Dataset(les_files[0]) as nc:
            crep['les_grid'] = grid_report(nc, 'les')
            crep['les_agl'] = agl_report(nc)
        crep['les_files'] = {"count": len(les_files),
                             "first": os.path.basename(les_files[0]),
                             "last": os.path.basename(les_files[-1])}

        # ---- meso d04 第一个(切分窗内)文件:网格 + AGL ----
        d04 = sorted(glob.glob(os.path.join(c['meso'], "wrfout_d04_*")))
        spec = SPLIT_SPEC['train'] if case == "0713" else SPLIT_SPEC['test']
        t0 = datetime.strptime(spec['start'], '%Y-%m-%dT%H:%M:%S')
        win0 = (t0, t0 + timedelta(hours=spec['hours']))
        d04_win = [f for f in d04 if fname_time(f)
                   and t0 - timedelta(hours=1) <= datetime.strptime(
                       fname_time(f), '%Y-%m-%d_%H:%M:%S') <= win0[1]]
        with Dataset(d04_win[0]) as nc:
            crep['d04_grid'] = grid_report(nc, 'd04')
            crep['d04_agl'] = agl_report(nc)
        crep['d04_files'] = {"count_total": len(d04), "count_window": len(d04_win),
                             "first": os.path.basename(d04[0]),
                             "last": os.path.basename(d04[-1]),
                             "first_window": os.path.basename(d04_win[0]),
                             "last_window": os.path.basename(d04_win[-1])}

        # ---- d04 帧时刻(切分窗内,全部展开) ----
        d04_times = []
        for f in d04_win:
            with Dataset(f) as nc:
                d04_times += read_times(nc)
        crep['d04_window_frames'] = {
            "count": len(d04_times),
            "first": d04_times[0].strftime('%Y-%m-%dT%H:%M:%S'),
            "last": d04_times[-1].strftime('%Y-%m-%dT%H:%M:%S'),
            "minute_set": sorted({t.minute for t in d04_times}),
        }

        # ---- LES 全帧时刻(窗内) ----
        les_frames = les_all_frame_times(case, win0)
        les_stamps = {dt.strftime('%Y%m%dT%H%M%S') for dt, _, _ in les_frames}
        crep['les_window_frames'] = {
            "count": len(les_frames),
            "first": les_frames[0][0].strftime('%Y-%m-%dT%H:%M:%S'),
            "last": les_frames[-1][0].strftime('%Y-%m-%dT%H:%M:%S'),
            "minute_set": sorted({dt.minute for dt, _, _ in les_frames}),
        }

        # ---- 10 分钟对齐配对校验 ----
        aligned = [dt for dt in d04_times if dt.minute % 10 == 0]
        pairs_ok = [dt for dt in aligned
                    if dt.strftime('%Y%m%dT%H%M%S') in les_stamps]
        missing = [dt for dt in aligned
                   if dt.strftime('%Y%m%dT%H%M%S') not in les_stamps]
        crep['alignment'] = {
            "d04_frames_window": len(d04_times),
            "d04_10min_frames": len(aligned),
            "d04_10min_in_les": len(pairs_ok),
            "d04_10min_missing_in_les": [dt.strftime('%Y-%m-%dT%H:%M:%S')
                                         for dt in missing][:20],
            "expected_by_prereg": SPLIT_SPEC['train']['hours'] * 6
            if case == "0713" else SPLIT_SPEC['test']['hours'] * 6,
        }

        # ---- ysu 盘点(只数文件/时间,不抽帧) ----
        ysu = {}
        for tag, pat in (("les", os.path.join(c['ysu_les'], "wrfout_d01_*")),
                         ("meso_d04", os.path.join(c['ysu_meso'], "wrfout_d04_*"))):
            fl, ft, inner = scan_times_dir(pat)
            if fl:
                ysu[tag] = {"count": len(fl), "first": os.path.basename(fl[0]),
                            "last": os.path.basename(fl[-1]), "inner": inner}
        crep['ysu_inventory'] = ysu
        rep['cases'][case] = crep
        print("[{}] done: les {} files, d04 window {} files, aligned pairs {}".format(
            case, len(les_files), len(d04_win), len(pairs_ok)))

    # ---- 两个个例 LES 层集合对比 ----
    a13 = rep['cases']['0713']['les_agl']
    a30 = rep['cases']['0730']['les_agl']
    rep['level_set_consistency'] = {
        'below_1000m_mean_0713': a13['below_1000m_mean'],
        'below_1000m_mean_0730': a30['below_1000m_mean'],
        'below_2000m_mean_0713': a13['below_2000m_mean'],
        'below_2000m_mean_0730': a30['below_2000m_mean'],
        'mean_profile_max_abs_diff': float(np.max(np.abs(
            np.array(a13['mass_mean']) - np.array(a30['mass_mean'])))),
    }

    out_path = args.out or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "probe.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(rep, f, indent=1, ensure_ascii=False)
    print("写出: " + out_path)
    print(json.dumps(rep['level_set_consistency'], indent=1))
    for case in rep['cases']:
        print(case, "alignment:", json.dumps(rep['cases'][case]['alignment']))
        print(case, "les_agl below1000/2000:",
              rep['cases'][case]['les_agl']['below_1000m_mean'],
              rep['cases'][case]['les_agl']['below_2000m_mean'])
        print(case, "d04_agl below1000/2000:",
              rep['cases'][case]['d04_agl']['below_1000m_mean'],
              rep['cases'][case]['d04_agl']['below_2000m_mean'])


if __name__ == "__main__":
    main()
