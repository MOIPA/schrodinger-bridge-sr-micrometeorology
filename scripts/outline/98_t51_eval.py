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
    ds.eval_no_crop = False       # 与空间臂(84)一致:固定中心裁剪 96×112,不随机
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

    # 物理量纲(m/s)换算:每通道乘该层 sigma(见 normalize_config.json 的 fine.<scheme>)
    try:
        fn = ds.fn
        sig_u = np.asarray(fn['u']['sigma'], dtype=np.float64)[ds.L]
        sig_v = np.asarray(fn['v']['sigma'], dtype=np.float64)[ds.L]
        sig_w = np.asarray(fn['w']['sigma'], dtype=np.float64)[ds.WL[:len(ds.WL)]]
        sig_u10 = np.asarray(fn['u10']['sigma'], dtype=np.float64).reshape(-1)
        sig_v10 = np.asarray(fn['v10']['sigma'], dtype=np.float64).reshape(-1)
        SIG = {"uv": np.concatenate([sig_u, sig_v]),
               "w": sig_w,
               "10m": np.array([sig_u10[0], sig_v10[0]])}
        print("[phys] sigma(u) 10-500m:", np.round(sig_u[:3], 2), "...  sigma(w):",
              np.round(sig_w[:3], 2), "sigma(u10)=", round(float(sig_u10[0]), 2))
    except Exception as e:                                    # 换算失败就只报标准化空间
        SIG = None
        print("[phys] 跳过物理量纲换算:", repr(e))

    acc = {k: {"m": [], "l": [], "mp": [], "lp": []} for k in ("uv", "w", "10m")}
    inc = {"truth": [], "li": [], "model": []}
    inc_err = {"li": [], "model": []}
    per_win = []   # 每个窗口的 u/v SSE,供配对块 bootstrap 用
    per_tau = {t: {"m": [], "l": [], "mp": [], "lp": []} for t in range(1, 6)}

    with torch.no_grad():
        for i in range(len(ds)):
            frames_true, frames_li, frames_mod = [], [], []
            for tau in range(1, 6):
                s = ds.frame(i, tau)
                y = s["y"].unsqueeze(0).to(device).float()
                y0 = s["y0"].unsqueeze(0).to(device).float()
                x = s["x"].unsqueeze(0).to(device).float()
                pred = reg.sample_y1_bare_diffusion(y0, x)[0].clamp(-50, 50)
                frames_true.append(y.cpu())
                frames_li.append(y0.cpu())
                frames_mod.append(pred.cpu())
                for name, sl in (("uv", idx_uv), ("w", idx_w), ("10m", idx_10m)):
                    em = (pred[:, sl] - y[:, sl]).pow(2).mean().sqrt().item()
                    el = (y0[:, sl] - y[:, sl]).pow(2).mean().sqrt().item()
                    acc[name]["m"].append(em)
                    acc[name]["l"].append(el)
                    if SIG is not None:
                        sg = torch.from_numpy(SIG[name]).to(pred.device).view(1, -1, 1, 1)
                        e2m = ((pred[:, sl] - y[:, sl]) ** 2 * sg ** 2).mean(dim=(0, 2, 3))
                        e2l = ((y0[:, sl] - y[:, sl]) ** 2 * sg ** 2).mean(dim=(0, 2, 3))
                        acc[name]["mp"].append(float(e2m.mean().sqrt()))
                        acc[name]["lp"].append(float(e2l.mean().sqrt()))
                    if name == "uv":
                        per_tau[tau]["m"].append(em)
                        per_tau[tau]["l"].append(el)
                        if SIG is not None:
                            per_tau[tau]["mp"].append(float(e2m.mean().sqrt()))
                            per_tau[tau]["lp"].append(float(e2l.mean().sqrt()))
            sse_m = float(sum(((frames_mod[k][:, idx_uv] - frames_true[k][:, idx_uv]) ** 2).sum()
                              for k in range(5)))
            sse_l = float(sum(((frames_li[k][:, idx_uv] - frames_true[k][:, idx_uv]) ** 2).sum()
                              for k in range(5)))
            per_win.append({"window": i, "hour": ds.windows[i][0][:10],
                            "sse_model": sse_m, "sse_li": sse_l,
                            "n": int(sum(frames_true[k][:, idx_uv].numel() for k in range(5)))})
            f0, f6 = ds.frame(i, 0), ds.frame(i, 6)
            t6 = [f0["y"].cpu()] + frames_true + [f6["y"].cpu()]
            l6 = [f0["y0"].cpu()] + frames_li + [f6["y0"].cpu()]
            m6 = [f0["y0"].cpu()] + frames_mod + [f6["y0"].cpu()]
            for name, seq in (("truth", t6), ("li", l6), ("model", m6)):
                d = [float((seq[k + 1] - seq[k]).pow(2).mean().sqrt()) for k in range(6)]
                inc[name].append(float(np.mean(d)))
            # 10 分钟增量的**误差**(不是量级):估计增量与真值增量的差
            dt_true = [t6[k + 1] - t6[k] for k in range(6)]
            for name, seq in (("li", l6), ("model", m6)):
                e = [float((seq[k + 1] - seq[k] - dt_true[k]).pow(2).mean().sqrt())
                     for k in range(6)]
                inc_err[name].append(float(np.mean(e)))

    res = {
        "cfg": a.cfg, "ckpt_dir": a.ckpt_dir, "n_windows": len(ds),
        "metric": {
            k: {"rmse_model": float(np.mean(v["m"])), "rmse_li": float(np.mean(v["l"])),
                "gain_pct": float(100.0 * (1.0 - np.mean(v["m"]) / np.mean(v["l"])))}
            for k, v in acc.items()},
        "metric_phys": ({
            k: {"rmse_model": float(np.mean(v["mp"])), "rmse_li": float(np.mean(v["lp"])),
                "gain_pct": float(100.0 * (1.0 - np.mean(v["mp"]) / np.mean(v["lp"])))}
            for k, v in acc.items()} if SIG is not None else None),
        "per_tau_uv": {
            str(t): {"rmse_model": float(np.mean(v["m"])), "rmse_li": float(np.mean(v["l"])),
                     "gain_pct": float(100.0 * (1.0 - np.mean(v["m"]) / np.mean(v["l"])))}
            for t, v in per_tau.items()},
        "per_tau_uv_phys": ({
            str(t): {"rmse_model": float(np.mean(v["mp"])), "rmse_li": float(np.mean(v["lp"])),
                     "gain_pct": float(100.0 * (1.0 - np.mean(v["mp"]) / np.mean(v["lp"])))}
            for t, v in per_tau.items()} if SIG is not None else None),
        "per_window": per_win,
        "tenmin_increment_rms": {k: float(np.mean(v)) for k, v in inc.items()},
        "tenmin_increment_err_rmse": {k: float(np.mean(v)) for k, v in inc_err.items()},
    }
    res["tenmin_increment_err_skill_pct"] = float(
        100.0 * (1.0 - res["tenmin_increment_err_rmse"]["model"]
                 / res["tenmin_increment_err_rmse"]["li"]))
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
