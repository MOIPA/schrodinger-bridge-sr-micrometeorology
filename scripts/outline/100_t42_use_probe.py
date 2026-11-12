# -*- coding: utf-8 -*-
"""100_t42_use_probe.py — T4.2 诊断:模型到底有没有用第二个尺度?

做法:把多档臂的额外输入通道(默认 x[:, 95:141],即 d09/d01 的 u/v 共 46 通道)
在评估时**置零**,其余逐位不变,再跑与 84 完全相同的评估链。

读法:
  * 置零后 RMSE 明显变差 ⇒ 模型确实在用第二个尺度;
  * 几乎不变 ⇒ 额外输入是冗余的(与"多档联合没有增益"的结论互相印证)。

用法:
  python scripts/outline/100_t42_use_probe.py --tag p4_multi9_uv --zero 95:141
"""
import argparse
import importlib.util
import json
import os
import sys

import torch

ROOT = "/data/users/tangziqing/sbr"


def load_ev84():
    spec = importlib.util.spec_from_file_location(
        "ev84", os.path.join(ROOT, "scripts/outline/84_ensemble_eval.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--zero", default="95:141", help="要置零的条件通道区间 a:b")
    ap.add_argument("--cfg_root", default="configs/深圳")
    ap.add_argument("--out_dir", default="results/phase4")
    ap.add_argument("--out_suffix", default="_zeroextra")
    ap.add_argument("--split", default="test")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()

    os.chdir(ROOT)
    ev84 = load_ev84()
    lo, hi = [int(v) for v in a.zero.split(":")]
    cfg_path, ck_path = ev84.tag_paths(a.tag, a.cfg_root, None)
    config = ev84.load_dataset_config(cfg_path)
    ev84.set_seeds(config.train.seed)
    device = torch.device(a.device)
    loader = ev84.build_loader(config, a.split)
    static_ctx = ev84.build_static_ctx(config, device)

    inner = ev84.build_predictor("reg", config, device, ck_path, "model", 1, 0,
                                 cfg_path=cfg_path, reg_weights="model")

    def zeroed(batch_idx, y0_pad, x_pad):
        x2 = x_pad.clone()
        x2[:, lo:hi] = 0.0
        return inner(batch_idx, y0_pad, x2)

    ev84.evaluate(a.tag, "reg", config, loader, static_ctx, zeroed,
                  a.out_dir, a.out_suffix, 1, a.split, "model",
                  meta={"config_path": cfg_path, "checkpoint": ck_path,
                        "note": "extra cond channels [{}:{}] zeroed".format(lo, hi)})

    p = os.path.join(a.out_dir, "{}{}_summary.json".format(a.tag, a.out_suffix))
    with open(p, encoding="utf-8") as f:
        s = json.load(f)
    print("=== {} (extra channels [{}:{}] = 0) ===".format(a.tag, lo, hi))
    print(json.dumps({k: s[k] for k in s if "rmse" in k.lower()}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
