# -*- coding: utf-8 -*-
"""sidequest_les100m 准观测验证(LES 100 m → 1 km 聚合)公共工具。

80/81/82 号脚本共享:
  - block_mean/block_std:9×9 块平均/块内标准差(252=28×9,无边残);
  - 去交错(destag_x/destag_y);
  - apply_regrid:regrid_weights 权重表施加(prep 10 号工具单一来源,importlib 载入);
  - 聚合帧路径/读取。

口径红线:LES 是模式输出,聚合产物是**项目自建口径的"准观测"参考,非实测**。
"""
import importlib.util
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from les_common import SQ_ROOT

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

BLK = 9                    # 9×9 块;DX=DY=111.111 m → 999 m ≈ 1 km
AGG_NY, AGG_NX = 28, 28    # 252 = 28×9,无边残
OUT_AGG = os.path.join(SQ_ROOT, 'prepare_npz_les100m', 'agg1km')
RESULT_DIR = os.path.join(SQ_ROOT, 'results')

# prep 10 号重网格工具(文件名数字开头 → importlib 按路径载入,单一来源)
_p10 = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    '10_extract_statics.py')
_spec10 = importlib.util.spec_from_file_location('extract_statics_10', _p10)
_mod10 = importlib.util.module_from_spec(_spec10)
_spec10.loader.exec_module(_mod10)
regrid_weights = _mod10.regrid_weights


def block_mean(a):
    """(...,252,252) -> (...,28,28):9×9 块平均。"""
    ny, nx = a.shape[-2], a.shape[-1]
    if ny % BLK or nx % BLK:
        raise ValueError("grid not divisible by block: {}x{}".format(ny, nx))
    r = np.asarray(a).reshape(a.shape[:-2] + (ny // BLK, BLK, nx // BLK, BLK))
    return r.mean(axis=(-3, -1))


def block_std(a):
    """(...,252,252) -> (...,28,28):9×9 块内标准差(块内次网格离散度)。"""
    ny, nx = a.shape[-2], a.shape[-1]
    r = np.asarray(a).reshape(a.shape[:-2] + (ny // BLK, BLK, nx // BLK, BLK))
    return r.std(axis=(-3, -1))


def destag_x(f):
    """x 向去交错:(...,ny,nx+1) -> (...,ny,nx),相邻面平均。"""
    return 0.5 * (f[..., :-1] + f[..., 1:])


def destag_y(f):
    """y 向去交错:(...,ny+1,nx) -> (...,ny,nx),相邻面平均。"""
    return 0.5 * (f[..., :-1, :] + f[..., 1:, :])


def apply_regrid(field, idx, w, dst_shape):
    """(...,ny_src,nx_src) -> (...,ny_dst,nx_dst):施加 regrid_weights 权重表。"""
    f = np.asarray(field)
    flat = f.reshape(f.shape[:-2] + (-1,))
    out = (w * flat[..., idx]).sum(axis=-1)
    return out.reshape(f.shape[:-2] + tuple(dst_shape))


def agg_path(st):
    return os.path.join(OUT_AGG, "a_lesmyj_{}.npz".format(st))


def load_agg(st):
    with np.load(agg_path(st)) as z:
        return {k: np.asarray(z[k], dtype=np.float32) for k in z.files}
