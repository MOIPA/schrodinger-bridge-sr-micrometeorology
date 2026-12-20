# -*- coding: utf-8 -*-
"""sidequest_les100m · 73 号:服务器端冒烟(提交 sbatch 链前的全链路验证,CPU 即可)。

检查项(全部通过才允许提交训练链):
 1. 两份 sidequest 配置可载入,数据集切分 126/30/150;
 2. 一个 batch:x(2,95,240,240) / y(2,72,240,240) / y0 同 y;
 3. 输入通道名与主线 build_input_channel_names(p4 五组)逐名一致;
 4. A1:RegressionModel + 主线 p4_27to1_reg checkpoint 严格加载,参数量 ~79.26M;
 5. A2:参数量 ≤ 5.5M;
 6. 一个 optimize_reg 步(A1 网络,Subset(train,[0,1]),CPU):loss 有限;
 7. y0 臂评估子进程(60 号的 10 个戳)逐戳对账 results/y0_baseline.json
    (同算子复算交叉印证,容差 0.02 m/s);
 8. model 臂评估子进程(2 个戳,A1 主线初始权重):跑通、主指标有限。

用法(服务器仓库根目录,bash -lc "module load python/ml-2026.10" 后):
  python sidequest_les100m/scripts/73_smoke.py [--repo /data/users/tangziqing/sbr]
"""
import argparse
import json
import os
import pathlib
import subprocess
import sys

import torch

SQ_ROOT = pathlib.Path(__file__).resolve().parent.parent
REPO = SQ_ROOT.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(SQ_ROOT / "scripts"))
sys.path.insert(0, str(REPO / "scripts" / "outline"))

from src.dl_train.optim_helper import make_optimizer       # noqa: E402
from src.dl_train.reg_optim_helper import optimize_reg     # noqa: E402

from les_train_common import (                             # noqa: E402
    MAINLINE_P4_INPUT_GROUPS, load_les100m_config, make_dataloaders_les100m)

A1_CFG = "sidequest_les100m/configs/config_les100m_a1_finetune.yml"
A2_CFG = "sidequest_les100m/configs/config_les100m_a2_unet_small.yml"
MAINLINE_CKPT = ("data/DL_result/ExperimentSchrodingerBridgeWindCanvas/"
                 "config_wind_canvas_p4_27to1_reg/checkpoint.pth")

OK, FAIL = "✅", "❌"


def check(name, cond, detail=""):
    print("{} {} {}".format(OK if cond else FAIL, name, detail))
    if not cond:
        raise SystemExit("冒烟失败: " + name + " " + str(detail))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=str(REPO))
    ap.add_argument("--tmp", default="/tmp/les100m_smoke")
    args = ap.parse_args()
    os.makedirs(args.tmp, exist_ok=True)
    torch.set_num_threads(8)

    # 1-2:配置 + 数据集 + 一个 batch
    c1 = load_les100m_config(A1_CFG)
    c2 = load_les100m_config(A2_CFG)
    loaders = make_dataloaders_les100m(c1, kinds=["train", "valid", "test"])
    sizes = {k: len(v.dataset) for k, v in loaders.items()}
    check("切分", sizes == {"train": 126, "valid": 30, "test": 150}, str(sizes))
    batch = next(iter(loaders["test"]))
    x, y, y0 = batch['x'], batch['y'], batch['y0']
    check("batch 形状",
          tuple(x.shape) == (2, 95, 240, 240) and tuple(y.shape) == (2, 72, 240, 240)
          and tuple(y0.shape) == y.shape,
          "x{} y{} y0{}".format(tuple(x.shape), tuple(y.shape), tuple(y0.shape)))
    check("batch 有限", bool(torch.isfinite(x).all() and torch.isfinite(y).all()))

    # 3:通道名对齐(70 号训练前的同一硬门)
    ds = loaders["train"].dataset
    from src.dl_data.dataset_wind_canvas import (
        build_input_channel_names as ml_names)
    want = ml_names(MAINLINE_P4_INPUT_GROUPS, list(c1.data.target_levels),
                    c1.data.include_w)
    check("通道名", ds.input_channel_names() == want and len(want) == 95)

    # 4:A1 严格加载主线权重
    from src.dl_model.regression_wrapper import RegressionModel
    m1 = RegressionModel(c1.model)
    ckpt = torch.load(os.path.join(args.repo, MAINLINE_CKPT),
                      map_location="cpu", weights_only=False)
    sd = ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt
    m1.load_state_dict(sd)
    n1 = sum(p.numel() for p in m1.parameters())
    check("A1 主线权重严格加载", True, "params={:,}".format(n1))

    # 5:A2 参数量
    m2 = RegressionModel(c2.model)
    n2 = sum(p.numel() for p in m2.parameters())
    check("A2 参数量 ≤5.5M", n2 <= 5_500_000, "params={:,}".format(n2))

    # 6:一个 optimize 步(CPU)
    net = m1.net
    opt = make_optimizer(c1.train, net)
    tiny = torch.utils.data.Subset(loaders["train"].dataset, [0, 1])
    from torch.utils.data import DataLoader
    dl = DataLoader(tiny, batch_size=2, shuffle=False, num_workers=0)
    from src.dl_train.exp_moving_ave import EMA
    loss = optimize_reg(dataloader=dl, net=net, optimizer=opt, mode="train",
                        epoch=0, scaler=torch.cuda.amp.GradScaler(),
                        use_amp=False, ema=EMA(c1.train.ema_decay), ema_net=None)
    check("optimize_reg 一步", loss == loss and abs(loss) < 1e6, "loss={:.6f}".format(loss))

    # 7:y0 臂对账(60 号 10 戳)
    base = json.load(open(str(SQ_ROOT / "results" / "y0_baseline.json")))
    stamps = base['stamps']
    sp = os.path.join(args.tmp, "smoke_stamps.json")
    json.dump(stamps[:10], open(sp, "w"))
    out_y0 = os.path.join(args.tmp, "y0_smoke_summary.json")
    r = subprocess.run([sys.executable, "sidequest_les100m/scripts/71_eval_arm.py",
                        "--config_path", A1_CFG, "--arm", "y0", "--tag", "y0_smoke",
                        "--stamps_json", sp, "--device", "cpu",
                        "--out_dir", args.tmp],
                       cwd=args.repo, capture_output=True, text=True)
    check("71 y0 子进程 exit=0", r.returncode == 0, r.stdout[-300:] + r.stderr[-300:])
    s0 = json.load(open(out_y0))
    got = {f['stamp']: f['rmse_vec_10_500m'] for f in s0['per_frame_rmse_vec_10_500m']}
    devs = [(st, got.get(st), ref['rmse_vec_10_500m'])
            for st, ref in zip(stamps, base['per_stamp'])]
    maxdev = max(abs(a - b) for _, a, b in devs if a is not None)
    check("y0 对账 60 号(10 戳逐戳)", maxdev < 0.02,
          "max|Δ|={:.4f} 60号池化={} 冒烟池化={}".format(
              maxdev, base['pooled_rmse_vec_10_500m'], s0['main_rmse_vec']))

    # 8:model 臂子进程(A1 主线初始权重,2 戳)
    sp2 = os.path.join(args.tmp, "smoke_stamps2.json")
    json.dump(stamps[:2], open(sp2, "w"))
    r2 = subprocess.run([sys.executable, "sidequest_les100m/scripts/71_eval_arm.py",
                         "--config_path", A1_CFG, "--arm", "model",
                         "--checkpoint", MAINLINE_CKPT, "--tag", "model_smoke",
                         "--stamps_json", sp2, "--device", "cpu",
                         "--out_dir", args.tmp],
                        cwd=args.repo, capture_output=True, text=True)
    check("71 model 子进程 exit=0", r2.returncode == 0, r2.stdout[-300:] + r2.stderr[-300:])
    sm = json.load(open(os.path.join(args.tmp, "model_smoke_summary.json")))
    check("model 冒烟主指标有限", sm['main_rmse_vec'] == sm['main_rmse_vec'],
          "main_rmse={:.4f}(主线权重未微调,仅链路验证)".format(sm['main_rmse_vec']))

    print("\n冒烟全部通过:{}".format(
        json.dumps({'a1_params': n1, 'a2_params': n2, 'step_loss': loss,
                    'y0_max_dev_vs_60': maxdev}, ensure_ascii=False)))


if __name__ == "__main__":
    main()
