# -*- coding: utf-8 -*-
"""sidequest_les100m 公共定义:路径、时间解析、命名约定。

与主线 scripts/outline/outline_common.py 同构(键名/形状/命名全部对齐主线),
仅路径与 scheme 名不同。scheme 命名 = "lesmyj"(与主线 myj/ysu 区分,防撞名)。

数据布局(服务器,均已实查):
  WRF_BASE/case01_Shenzhen/les_20200713/
      les_100m-myj/   157 个 wrfout_d01_*,07-13 00:00 .. 07-14 02:00,
                      文件名步进 10 分钟,每文件 10 帧、帧间隔 1 分钟
      meso-myj/       108 个文件(d01..d04,07-11 .. 07-14),d04 每文件 6 帧(10 分钟)
  WRF_BASE/case01_Shenzhen/les_20200730/
      les_100m-myj/   25 个文件,07-30 01:00 .. 07-31 01:00,每文件 60 帧 1 分钟
      meso-myj/       81 个文件(07-29 .. 07-31),d04 每文件 6 帧(10 分钟)
  ysu(第二阶段复验用,本阶段只盘点):
      les_20200713/les_100m_gld-ysu/(注意目录名是下划线 gld-ysu,与 0730 不同)
      les_20200713/meso-ysu/
      les_20200730/les_100m-ysu/(0730 是连字符)
      les_20200730/meso-ysu/
"""
import os
from datetime import datetime

import numpy as np

WRF_BASE = os.environ.get("WRF_BASE", "/data/shared/Data_WRFout/case01_Shenzhen")
GEOG_BASE = os.environ.get("GEOG_BASE", "/data/shared/wps_geog")

# 服务器工作目录(所有产出落这里)
SQ_ROOT = os.environ.get(
    "SQ_ROOT", "/data/users/tangziqing/sbr/sidequest_les100m")
# 数据 npz 根目录
OUT_ROOT = os.path.join(SQ_ROOT, "prepare_npz_les100m")
OUT_COARSE = os.path.join(OUT_ROOT, "coarse")     # c_lesmyj_*.npz
OUT_TARGET = os.path.join(OUT_ROOT, "target")     # f_lesmyj_*.npz
OUT_STATIC = os.path.join(OUT_ROOT, "static")     # statics.npz / split.json / normalize_config.json
OUT_RESULT = os.path.join(SQ_ROOT, "results")

SCHEME = "lesmyj"    # 与主线 myj/ysu 区分

# 个例 → 数据目录
CASES = {
    "0713": {
        "les": os.path.join(WRF_BASE, "les_20200713", "les_100m-myj"),
        "meso": os.path.join(WRF_BASE, "les_20200713", "meso-myj"),
        "ysu_les": os.path.join(WRF_BASE, "les_20200713", "les_100m_gld-ysu"),
        "ysu_meso": os.path.join(WRF_BASE, "les_20200713", "meso-ysu"),
    },
    "0730": {
        "les": os.path.join(WRF_BASE, "les_20200730", "les_100m-myj"),
        "meso": os.path.join(WRF_BASE, "les_20200730", "meso-myj"),
        "ysu_les": os.path.join(WRF_BASE, "les_20200730", "les_100m-ysu"),
        "ysu_meso": os.path.join(WRF_BASE, "les_20200730", "meso-ysu"),
    },
}

# 预登记 §2 切分(冻结口径):
#   训练 = 07-13 个例前 21 h(07-13 00:00 .. 21:00 含,即 00:00..20:50 帧,21 小时块)
#   验证 = 07-13 21:00 .. 07-14 02:00(5 h)
#   测试 = 07-30 个例 07-30 01:00 .. 07-31 01:00(25 h)
# 帧口径:10 分钟对齐(分钟 ∈ {00,10,20,30,40,50}),每块 6 帧/小时。
# 边界约定:左闭右开按小时块计(训练 21 块 = 00..20 时,验证 5 块 = 21..01 时含跨日,
# 测试 25 块)。块内 6 帧全取。
SPLIT_SPEC = {
    "train": {"case": "0713", "start": "2020-07-13T00:00:00", "hours": 21},
    "valid": {"case": "0713", "start": "2020-07-13T21:00:00", "hours": 5},
    "test": {"case": "0730", "start": "2020-07-30T01:00:00", "hours": 25},
}

G = 9.81

# 存储层口径 = 主线同款:层 0..39(z_agl < 2 km;实测 LES/meso d04 均 40 层 < 2 km,
# 见 results/probe.json)。LES 61 个质量层中只存前 40,与主线 f_/c_ npz 完全同构。
N_MASS = 40
N_IFACE = 41
N_MASS_MAINLINE = 40   # 主线对照常数(相同)
N_IFACE_MAINLINE = 41


def read_times(ncfile):
    """读取 wrfout 内全部时间戳(UTC)。主线 outline_common.read_times 同款。"""
    times = ncfile.variables['Times']
    out = []
    for i in range(times.shape[0]):
        chars = times[i]
        ts = b''.join([c if isinstance(c, bytes) else str(c).encode('utf-8')
                       for c in chars]).decode('utf-8').strip()
        out.append(datetime.strptime(ts, '%Y-%m-%d_%H:%M:%S'))
    return out


def stamp(dt):
    return dt.strftime('%Y%m%dT%H%M%S')


def parse_stamp(name):
    """npz 文件名里的 YYYYMMDDTHHMMSS(主线 40/30 号脚本同款正则)。"""
    import re
    m = re.search(r'_(\d{8}T\d{6})\.npz$', name)
    return m.group(1) if m else None


def cos_sza_field(xlat, xlong, dt_utc):
    """天文 cos(SZA) 场,取 max(cos,0);主线 outline_common.cos_sza_field 同款。"""
    doy = dt_utc.timetuple().tm_yday
    b_rad = np.radians(360.0 / 365.0 * (doy - 81))
    decl_deg = 23.44 * np.sin(b_rad)
    eot_min = 9.87 * np.sin(2 * b_rad) - 7.53 * np.cos(b_rad) - 1.5 * np.sin(b_rad)
    utc_h = dt_utc.hour + dt_utc.minute / 60.0 + dt_utc.second / 3600.0
    lst_h = utc_h + np.asarray(xlong) / 15.0 + eot_min / 60.0
    hour_angle = np.radians(15.0 * (lst_h - 12.0))
    lat_r = np.radians(np.asarray(xlat))
    decl_r = np.radians(decl_deg)
    sin_elev = (np.sin(lat_r) * np.sin(decl_r) +
                np.cos(lat_r) * np.cos(decl_r) * np.cos(hour_angle))
    return np.maximum(sin_elev, 0.0).astype(np.float32)


def ensure_dir(path):
    if not os.path.isdir(path):
        os.makedirs(path)
    return path


def domain_files(case, dom):
    import glob
    return sorted(glob.glob(os.path.join(CASES[case]['meso'],
                                         "wrfout_" + dom + "_*")))


def les_files(case):
    import glob
    return sorted(glob.glob(os.path.join(CASES[case]['les'], "wrfout_d01_*")))


def split_hours():
    """按 SPLIT_SPEC 展开成 {split: [ISO 逐小时起点]}(主线 split.json 'hours' 同口径)。"""
    from datetime import timedelta
    out = {}
    for name, spec in SPLIT_SPEC.items():
        t0 = datetime.strptime(spec['start'], '%Y-%m-%dT%H:%M:%S')
        hours = []
        for k in range(spec['hours']):
            hours.append((t0 + timedelta(hours=k)).strftime('%Y-%m-%dT%H:%M:%S'))
        out[name] = hours
    return out


def hour_key(stamp_str):
    """'YYYYMMDDTHHMMSS' -> 'YYYYMMDDTHH'(40_stats 主线同口径)。"""
    return stamp_str[:11]


def iso_to_hour_key(iso):
    return iso[:4] + iso[5:7] + iso[8:10] + 'T' + iso[11:13]


# ---------------------------------------------------------------- 帧计划(时间对齐)
def _index_frames(case, split_name):
    """展开一个切分窗:逐 10 分钟戳 -> (dt, meso_path, meso_idx, les_path, les_idx)。

    meso d04:文件小时步进,文件名时刻=文件首帧,帧步进 10 分钟 → 帧 k = HH:00+10k 分。
    LES 0713:文件 10 分钟步进,每文件 10 帧帧步进 1 分钟 → 10 分钟对齐帧恒为帧 0。
    LES 0730:文件 1 小时步进,每文件 60 帧帧步进 1 分钟 → 对齐帧 = 分钟/1 分=10k。
    两侧都必须命中,否则抛错(预登记验证门:粗端帧时刻 ⊂ LES 帧时刻,一一配对)。
    """
    from datetime import timedelta
    spec = SPLIT_SPEC[split_name]
    t0 = datetime.strptime(spec['start'], '%Y-%m-%dT%H:%M:%S')
    n_hours = spec['hours']
    case_dirs = CASES[case]

    meso = domain_files(case, 'd04')
    meso_by_hour = {}
    for p in meso:
        key = os.path.basename(p)[len('wrfout_d04_'):-6]  # YYYY-MM-DD_HH(去 ':00:00')
        meso_by_hour[key] = p

    les = les_files(case)
    if case == '0713':
        # 文件名 10 分钟步进:les_by_stamp 完整覆盖
        les_by_stamp = {}
        for p in les:
            b = os.path.basename(p)
            les_by_stamp[b[len('wrfout_d01_'):-3].replace('-', '').replace('_', 'T')] = p
    else:
        les_by_hour = {}
        for p in les:
            key = os.path.basename(p)[len('wrfout_d01_'):-6]  # 去分钟秒 ':00:00'
            les_by_hour[key] = p

    plan = []
    for k in range(n_hours * 6):
        dt = t0 + timedelta(minutes=10 * k)
        hk = dt.strftime('%Y-%m-%d_%H')
        if hk not in meso_by_hour:
            raise RuntimeError("d04 缺小时文件: " + hk)
        meso_idx = dt.minute // 10
        meso_path = meso_by_hour[hk]
        if case == '0713':
            st = dt.strftime('%Y-%m-%d_%H:%M:%S')
            cand = [p for p in les if os.path.basename(p) == 'wrfout_d01_' + st]
            if not cand:
                raise RuntimeError("LES 缺 10 分钟文件: " + st)
            les_path, les_idx = cand[0], 0
        else:
            if hk not in les_by_hour:
                raise RuntimeError("LES 缺小时文件: " + hk)
            les_path = les_by_hour[hk]
            les_idx = dt.minute  # 1 分钟帧步进
        plan.append((dt, meso_path, meso_idx, les_path, les_idx))
    return plan


def frame_plan():
    """{split: [(dt, meso_path, meso_idx, les_path, les_idx), ...]}(切分顺序展开)。"""
    out = {}
    for split_name in ('train', 'valid', 'test'):
        case = SPLIT_SPEC[split_name]['case']
        out[split_name] = _index_frames(case, split_name)
    return out
