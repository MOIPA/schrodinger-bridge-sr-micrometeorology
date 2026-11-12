# -*- coding: utf-8 -*-
"""61_thin_coarse_eta.py — 阶段 6 T6.2 的"粗端垂直层抽稀"数据生成。

大纲 T6.2:把训练数据人为抽稀(例如 62 层 → 35 层)再插回训练层高,量化性能损失。
本项目的粗端 npz 是 40 层(u/v/θ)/41 层(w),模型只消费前 23 层(AGL 近地层,
`data.target_levels = 0..22`)。所以最小可信的做法是:
  * 在**模型实际消费的 23 层**里,只保留每隔一层的 12 层(模拟"源模式垂直分辨率减半");
  * 用线性插值把这 23 层补回(等价于"插回训练层高"这一步);
  * 23 层以上不动(模型看不到,不影响结论)。

产物目录与原目录**同结构同键名**,只把 c_u/c_v/c_w 的值换掉,其余键逐字节复制,
这样既有模型可以原样吃进去(coarse_dir 指过来即可),不需要改任何代码。

用法:
  python scripts/outline/61_thin_coarse_eta.py \
      --src prepare_npz_outline_coarse_d01 \
      --dst prepare_npz_outline_coarse_d01_thin23 --keep_every 2 --only_test
"""
import argparse
import glob
import json
import os

import numpy as np

ROOT = "/data/users/tangziqing/sbr"
STRIDE_KEYS = ("c_u", "c_v", "c_w")


def thin_levels(arr, n_use, keep_every):
    """把前 n_use 层按 keep_every 抽稀,再沿层线性插回原层高。arr: (K, ...)"""
    K = arr.shape[0]
    n_use = min(n_use, K)
    keep = np.arange(0, n_use, keep_every)
    if keep[-1] != n_use - 1:
        keep = np.append(keep, n_use - 1)
    src = arr[keep]
    idx = np.arange(n_use)
    out = arr.copy()
    # 逐列(np.vectorize 太慢)→ 用"线性权重矩阵"(n_use × len(keep))一次算完
    W = np.zeros((n_use, len(keep)), dtype=np.float32)
    for j, k in enumerate(keep):
        W[k, j] = 1.0
    for i in idx:
        if i in keep:
            continue
        lo = keep[keep < i][-1]
        hi = keep[keep > i][0]
        t = (i - lo) / float(hi - lo)
        W[i, list(keep).index(lo)] = 1.0 - t
        W[i, list(keep).index(hi)] = t
    out[:n_use] = np.tensordot(W, src, axes=(1, 0)).astype(arr.dtype)
    return out, keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="prepare_npz_outline_coarse_d01")
    ap.add_argument("--dst", default="prepare_npz_outline_coarse_d01_thin23")
    ap.add_argument("--n_use", type=int, default=23)
    ap.add_argument("--keep_every", type=int, default=2)
    ap.add_argument("--only_test", action="store_true",
                    help="只处理 split.json 里 test 的 144 h(评估用,省磁盘)")
    a = ap.parse_args()

    src = a.src if os.path.isabs(a.src) else os.path.join(ROOT, a.src)
    dst = a.dst if os.path.isabs(a.dst) else os.path.join(ROOT, a.dst)
    os.makedirs(dst, exist_ok=True)

    stamps = None
    if a.only_test:
        with open(os.path.join(ROOT, "prepare_npz_outline_static/split.json")) as f:
            sp = json.load(f)
        stamps = set(sp["hours"]["test"])
        print("只处理 test 的 {} 个小时".format(len(stamps)))

    files = sorted(glob.glob(os.path.join(src, "c_*.npz")))
    n_done = 0
    meta = {}
    for p in files:
        base = os.path.basename(p)
        if stamps is not None:
            iso = base.split("_", 2)[2].replace(".npz", "")   # 20200716T000000
            iso = "{}-{}-{}T{}:{}:{}".format(iso[0:4], iso[4:6], iso[6:8],
                                             iso[9:11], iso[11:13], iso[13:15])
            if iso not in stamps:
                continue
        with np.load(p) as f:
            d = {k: f[k] for k in f.keys()}
        for k in STRIDE_KEYS:
            if k in d:
                d[k], keep = thin_levels(d[k], a.n_use, a.keep_every)
                meta[k] = [int(min(keep)), int(max(keep)), len(keep)]
        np.savez_compressed(os.path.join(dst, base), **d)
        n_done += 1
    with open(os.path.join(dst, "THIN_META.json"), "w") as f:
        json.dump({"src": src, "n_use": a.n_use, "keep_every": a.keep_every,
                   "kept_levels": meta, "n_files": n_done,
                   "note": "前 n_use 层按 keep_every 抽稀后线性插回;模型只消费前 23 层"},
                  f, ensure_ascii=False, indent=2)
    print("写出 {} 个文件 -> {}".format(n_done, dst))


if __name__ == "__main__":
    raise SystemExit(main())
