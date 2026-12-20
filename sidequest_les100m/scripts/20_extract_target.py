# -*- coding: utf-8 -*-
"""sidequest_les100m · 20 号:LES 100 m 目标帧抽取(在服务器运行)。

对齐主线 scripts/outline/20_extract_fine.py(键名/形状/命名完全同构,仅细端域换成 LES):
  存储层:质量层/U/V 取 index 0..39(z_agl < 2 km,与主线同口径;LES 与 d04 同垂直
  eta 网格,均 20 层 <1 km、40 层 <2 km,见 results/probe.json);
  W 取界面 0..40。
  f_{scheme}_{YYYYMMDDTHHMMSS}.npz
  keys: f_u (40,252,253), f_v (40,253,252), f_w (41,252,252),
        f_u10 (252,252), f_v10 (252,252)
  scheme = lesmyj。

帧计划来自 les_common.frame_plan()(预登记切分 + 10 分钟对齐,粗/细一一配对)。

运行(登录节点,~3 分钟):
  python sidequest_les100m/scripts/20_extract_target.py --workers 8
"""
import argparse
import multiprocessing
import os
import sys

import numpy as np
from netCDF4 import Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from les_common import (N_MASS, N_IFACE, OUT_TARGET, SCHEME, ensure_dir,
                        frame_plan, stamp)

SHAPE_U = (N_MASS, 252, 253)
SHAPE_V = (N_MASS, 253, 252)
SHAPE_W = (N_IFACE, 252, 252)
SHAPE_10 = (252, 252)


def process_frame(task):
    dt, les_path, les_idx, out_dir = task
    out_path = os.path.join(out_dir, "f_{}_{}.npz".format(SCHEME, stamp(dt)))
    if os.path.exists(out_path):
        return 0, 1
    with Dataset(les_path) as nc:
        u = np.asarray(nc.variables['U'][les_idx, :N_MASS], dtype=np.float32)
        v = np.asarray(nc.variables['V'][les_idx, :N_MASS], dtype=np.float32)
        w = np.asarray(nc.variables['W'][les_idx, :N_IFACE], dtype=np.float32)
        u10 = np.asarray(nc.variables['U10'][les_idx], dtype=np.float32)
        v10 = np.asarray(nc.variables['V10'][les_idx], dtype=np.float32)
    assert u.shape == SHAPE_U, "U shape {}".format(u.shape)
    assert v.shape == SHAPE_V, "V shape {}".format(v.shape)
    assert w.shape == SHAPE_W, "W shape {}".format(w.shape)
    assert u10.shape == SHAPE_10 and v10.shape == SHAPE_10
    np.savez_compressed(out_path, f_u=u, f_v=v, f_w=w, f_u10=u10, f_v10=v10)
    return 1, 0


def main():
    ap = argparse.ArgumentParser(description="LES 100m 目标帧抽取(主线 20 号同构)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out_dir", default=OUT_TARGET)
    ap.add_argument("--splits", default="train,valid,test")
    args = ap.parse_args()

    ensure_dir(args.out_dir)
    plan = frame_plan()
    tasks = []
    for split_name in args.splits.split(','):
        for dt, meso_path, meso_idx, les_path, les_idx in plan[split_name]:
            tasks.append((dt, les_path, les_idx, args.out_dir))
    print("计划帧数: {} -> {}".format(len(tasks), args.out_dir))

    n_created = n_skipped = 0
    if args.workers > 1:
        pool = multiprocessing.Pool(args.workers)
        for i, (c, s) in enumerate(pool.imap_unordered(process_frame, tasks, chunksize=1)):
            n_created += c
            n_skipped += s
            if (i + 1) % 50 == 0:
                print("  {}/{}".format(i + 1, len(tasks)))
        pool.close()
        pool.join()
    else:
        for i, t in enumerate(tasks):
            c, s = process_frame(t)
            n_created += c
            n_skipped += s
            if (i + 1) % 50 == 0:
                print("  {}/{}".format(i + 1, len(tasks)))
    print("created {} skipped {}".format(n_created, n_skipped))


if __name__ == "__main__":
    main()
