# -*- coding: utf-8 -*-
"""98_t51_eval.py — 阶段 5 T5.1 时间降尺度评估(确定性,单次前向)。

评估口径(先冻结,见 docs/阶段报告/阶段5a_T51_时间降尺度.md §2):
  * 只评 test 的同一批 144 个整点窗口 → 5 个 τ → 720 帧;
  * 指标全部在**标准化空间**、整张画布(96×112)上算,不做随机裁剪;
  * 主指标 `rmse_uv`:u/v 各 23 层(共 46 通道)的 RMSE —— 与空间任务里
    "AGL 10–500 m 风矢量"最接近的对应量(层次集合相同);
  * 辅指标:`rmse_w`(w 24 层)、`rmse_10m`(U10/V10 两通道);
  * 基线:y0 = 两端线性插值(T5.2),同一个 τ 上直接可比;
  * 变率:对每个窗口,把 6 帧(真值 / LI / 模型预测各自)排序后逐 10 分钟差分,
    统计增量的空间 RMS —— 回答"模型有没有把 10 分钟变率做出来"。

用法:
  python scripts/outline/98_t51_eval.py \
      --cfg configs/深圳/phase5/config_wind_canvas_p5_t51_li_unet.yml \
      --ckpt_dir results/phase5/p5_t51_li_unet \
      --out results/phase5/p5_t51_li_unet_eval.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.dl_config.config_loader import load_config  # noqa: E402
from src.dl_data.dataloader import make_dataloaders_and_samplers  # noqa: E402

ROOT = "/data/users/tangziqing/sbr"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--ckpt_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()

    cfg = load_config("ExperimentSchrodingerBridgeWindCanvas", a.cfg)
    device = torch.device(a.device if torch.cuda.is_available() else "cpu")

    dl, _ = make_dataloaders_and_samplers(
        root_dir=ROOT, loader_config=cfg.loader, dataset_config=cfg.data,
        world_size=None, rank=None, train_valid_test_kinds=["test"])
    ds = dl["test"].dataset
    ds.eval_no_crop = True
    n_out = len(ds.target_channel_names())
    assert n_out == cfg.model.out_channel

    reg = torch.nn.Module()
    from src.dl_model.regression_wrapper import RegressionModel
    reg = RegressionModel(cfg.model).to(device)
    ckpt = torch.load(os.path.join(a.ckpt_dir, "checkpoint.pth"),
                      map_location=device, weights_only=False)
    sd = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    reg.load_state_dict(sd)
    reg.eval()

    u = cfg.model.out_channel  # 不用于计算,仅提示
    idx_uv = list(range(0, 46))          # u 23 + v 23
    idx_w = list(range(46, 70))          # w 24
    idx_10m = [70, 71]

    acc = {k: {"m": [], "l": []} for k in ("uv", "w", "10m")}
    inc = {"truth": [], "li": [], "model": []}
    per_tau = {t: {"m": [], "l": []} for t in range(1, 6)}

    with torch.no_grad():
        for i in range(len(ds)):
            frames_true, frames_li, frames_mod = [], [], []
            for tau in range(1, 6):
                s = ds.frame(i, tau)
                y = s["y"].to(device).float()
                y0 = s["y0"].to(device).float()
                x = s["x"].to(device).float()
                pred = reg.sample_y1_bare_diffusion(y0, x)[0].clamp(-50, 50)
                frames_true.append(y.cpu())
                frames_li.append(y0.cpu())
                frames_mod.append(pred.cpu())
                for name, sl in (("uv", idx_uv), ("w", idx_w), ("10m", idx_10m)):
                    em = (pred[:, sl] - y[:, sl]).pow(2).mean().sqrt().item()
                    el = (y0[:, sl] - y[:, sl]).pow(2).mean().sqrt().item()
                    acc[name]["m"].append(em)
                    acc[name]["l"].append(el)
                    if name == "uv":
                        per_tau[tau]["m"].append(em)
                        per_tau[tau]["l"].append(el)
            t6 = [ds.frame(i, 0)["y"].cpu()] + frames_true + [ds.frame(i, 6)["y"].cpu()]
            l6 = [ds.frame(i, 0)["y0"].cpu()] + frames_li + [ds.frame(i, 6)["y0"].cpu()]
            m6 = [ds.frame(i, 0)["y0"].cpu()] + frames_mod + [ds.frame(i, 6)["y0"].cpu()]
            for name, seq in (("truth", t6), ("li", l6), ("model", m6)):
                d = [float((seq[k + 1] - seq[k]).pow(2).mean().sqrt()) for k in range(6)]
                inc[name].append(float(np.mean(d)))

    res = {
        "cfg": a.cfg, "ckpt_dir": a.ckpt_dir, "n_windows": len(ds),
        "metric": {
            k: {"rmse_model": float(np.mean(v["m"])), "rmse_li": float(np.mean(v["l"])),
                "gain_pct": float(100.0 * (1.0 - np.mean(v["m"]) / np.mean(v["l"])))}
            for k, v in acc.items()},
        "per_tau_uv": {
            str(t): {"rmse_model": float(np.mean(v["m"])), "rmse_li": float(np.mean(v["l"])),
                     "gain_pct": float(100.0 * (1.0 - np.mean(v["m"]) / np.mean(v["l"])))}
            for t, v in per_tau.items()},
        "tenmin_increment_rms": {k: float(np.mean(v)) for k, v in inc.items()},
    }
    res["tenmin_increment_ratio_vs_truth"] = {
        k: res["tenmin_increment_rms"][k] / res["tenmin_increment_rms"]["truth"]
        for k in ("li", "model")}
    print(json.dumps(res, ensure_ascii=False, indent=2))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
