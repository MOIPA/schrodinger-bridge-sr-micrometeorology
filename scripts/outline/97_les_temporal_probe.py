# -*- coding: utf-8 -*-
"""97_les_temporal_probe.py — 阶段 5(时间降尺度)的可行性探针。

背景(2026-11-12 核对后的事实,先前有一版记错了,以此为准):
  * meso 那套 WRF 的 d04 **是 10 分钟输出**,只是按小时成文件:
    744 个文件 = 31 天 × 24 h,**每个文件内含 6 个 10 分钟时刻**
    (ncdump -v Times 实测:`10:00,10:10,…,10:50`)。据此 744 × 6 = 4464 帧
    = 31 天 × 144 帧 ;`prepare_npz_outline_fine` 里 8928 个 npz = 2 套参数化 × 4464。
    所以 T5.1 的训练对**可以直接用项目自己的 1 km 细端数据**。
  * LES(`les_20200713/les_100m-myj`,100 m / 252×252,逐分钟、26 h)是另一套数据,
    不是同一真值,只用来旁证"亚小时变率有多大"。

本探针回答的问题(不训练模型):
  在 LES 的 26 h 里,"每小时端点线性插值"漏掉的 10 分钟变率有多大?
  这是 T5.1 的**上界参考**——LES 的亚小时变率比 1 km meso 更丰富,
  所以它给出的是"如果要学,空间有多大",不是本任务的真实下限。

做法:读一个时间窗内的 U10/V10,先在 100 m 网格上按 10×10 块平均到 1 km(粗网格化,
与空间降尺度的目标分辨率对齐),再算:
  1) 不同时滞(|Δ| 平均):1 / 10 / 30 / 60 分钟;
  2) "每小时端点线性插值"在 10 分钟点上的 RMSE(与真实 1 km 场比);
  3) 同一时段的"持续性"(t 时刻值当 t+Δ 的预测)作对照。

用法:
  python scripts/outline/97_les_temporal_probe.py \
      --les_dir /data/shared/Data_WRFout/case01_Shenzhen/les_20200713/les_100m-myj \
      --start 2020-07-13_06:00:00 --hours 6 --block 10 \
      --out_json results/phase5/les_temporal_probe.json
"""
import argparse
import glob
import json
import os
import re

import numpy as np
from netCDF4 import Dataset

T_RE = re.compile(r"wrfout_d01_(\d{4}-\d{2}-\d{2}_\d{2}:\d{2}:\d{2})")


def list_times(les_dir):
    """按文件名排出 (时刻字符串, 路径),文件名里的时刻是文件内第一帧。"""
    out = []
    for p in glob.glob(os.path.join(les_dir, "wrfout_d01_*")):
        m = T_RE.search(os.path.basename(p))
        if m:
            out.append((m.group(1), p))
    out.sort()
    return out


def read_series(les_dir, t0, hours, block):
    """读 [t0, t0+hours) 内所有逐分钟帧的 U10/V10,块平均到 1 km。"""
    files = list_times(les_dir)
    times, paths = zip(*files)
    i0 = times.index(t0)
    i1 = min(len(files), i0 + int(np.ceil(hours * 6)) + 1)  # 每 10 min 一个文件

    frames, stamps = [], []
    for k in range(i0, i1):
        p = files[k][1]
        with Dataset(p) as ds:
            u = np.asarray(ds.variables["U10"][:], dtype=np.float64)   # (Time, ny, nx)
            v = np.asarray(ds.variables["V10"][:], dtype=np.float64)
            tt = [b"".join(c).decode() if isinstance(c[0], bytes) else "".join(c)
                  for c in ds.variables["Times"][:]]
        for j in range(u.shape[0]):
            frames.append((u[j], v[j]))
            stamps.append(str(tt[j]).replace("_", "T"))
    return frames, stamps


def block_mean(a, b):
    ny, nx = a.shape
    ny2, nx2 = ny // b, nx // b
    return a[:ny2 * b, :nx2 * b].reshape(ny2, b, nx2, b).mean(axis=(1, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--les_dir", required=True)
    ap.add_argument("--start", required=True, help="形如 2020-07-13_06:00:00")
    ap.add_argument("--hours", type=int, default=6)
    ap.add_argument("--block", type=int, default=10, help="1 km = 10 × 100 m")
    ap.add_argument("--out_json", default=None)
    a = ap.parse_args()

    frames, stamps = read_series(a.les_dir, a.start, a.hours, a.block)
    print("读到 {} 帧:{} … {}".format(len(frames), stamps[0], stamps[-1]))
    assert len(frames) > 62, "帧数不足"

    us = np.stack([block_mean(f[0], a.block) for f in frames])   # (n, ny, nx) 1 km
    vs = np.stack([block_mean(f[1], a.block) for f in frames])
    spd = np.hypot(us, vs)

    # 1) 时滞幅度:相邻 lag 分钟的平均 |Δ|(按 1 km 格点、全窗平均)
    lags = {}
    for lag in (1, 10, 30, 60):
        d = np.abs(spd[lag:] - spd[:-lag]).mean()
        lags["lag_%dmin" % lag] = float(d)

    # 2) 每小时端点线性插值,在 10 分钟点上的 RMSE;持续性同点对照
    idx = np.arange(0, len(frames) - 61, 60)   # 每小时起点
    li_err, pers_err, truth_std = [], [], []
    for s in idx:
        for k in range(1, 6):                  # 中间 5 个 10 分钟点
            tgt = spd[s + 10 * k]
            li = spd[s] + (spd[s + 60] - spd[s]) * (10 * k / 60.0)
            li_err.append(float(np.sqrt(((li - tgt) ** 2).mean())))
            pers_err.append(float(np.sqrt(((spd[s] - tgt) ** 2).mean())))
            truth_std.append(float(tgt.std()))

    res = {
        "les_dir": a.les_dir, "start": a.start, "hours": a.hours,
        "n_frames": len(frames), "block": a.block,
        "grid_km_after_block": [frames[0][0].shape[0] // a.block,
                                frames[0][0].shape[1] // a.block],
        "mean_lag_abs_delta": lags,
        "linear_interp_rmse": float(np.mean(li_err)),
        "persistence_rmse": float(np.mean(pers_err)),
        "sub_hourly_std": float(np.mean(truth_std)),
        "frac_of_hourly_change": {
            k: float(lags[k] / max(lags["lag_60min"], 1e-12)) for k in lags},
    }
    print(json.dumps(res, ensure_ascii=False, indent=2))
    if a.out_json:
        os.makedirs(os.path.dirname(a.out_json), exist_ok=True)
        with open(a.out_json, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
