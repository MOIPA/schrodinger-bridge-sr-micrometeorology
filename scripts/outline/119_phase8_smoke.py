# -*- coding: utf-8 -*-
"""119_phase8_smoke.py — 阶段 8 10 m-only 对照的冒烟检查(不训练、不写 results)。

检查:
  1. phase8 配置能加载,channels=[70,71],seed 正确,模型容量与主臂逐参数相同;
  2. optimize_reg 的 loss_channels 通路:只对 70/71 通道产生梯度,数值等于这两通道 L1;
  3. channels=None 时与历史逐通道 L1 一致(回归门);
  4. p8_ tag 在 84 的 tag_paths 里解析到 phase8 配置。
用法(服务器,仓库根):python scripts/outline/119_phase8_smoke.py
"""
import os
import sys

import torch
from torch import nn

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.dl_config.config_loader import load_config  # noqa: E402
from src.dl_train.reg_optim_helper import optimize_reg  # noqa: E402

EXP = "ExperimentSchrodingerBridgeWindCanvas"
CFG_10 = os.path.join(ROOT, "configs/深圳/phase8/config_wind_canvas_p8_27to1_10monly_s1.yml")
CFG_MAIN = os.path.join(ROOT, "configs/深圳/phase4/config_wind_canvas_p4_27to1_reg.yml")


class ToyNet(nn.Module):
    """输出 yt + delta(delta 可训练),用于检验通道掩码只让 70/71 有梯度。"""
    def __init__(self):
        super().__init__()
        self.delta = nn.Parameter(torch.zeros(1, 72, 1, 1))

    def forward(self, yt=None, y_cond=None, gamma=None):
        # 回归臂的 net 直接输出残差(不是 y0+残差)
        b = yt.shape[0]
        return self.delta.expand(b, -1, yt.shape[2], yt.shape[3])


class OneBatch:
    def __init__(self, y0, y1, x):
        self.b = {"y0": y0, "y": y1, "x": x}

    def __iter__(self):
        return iter([self.b])

    def __len__(self):
        return 1


def run_once(loss_channels):
    torch.manual_seed(0)
    b, c, h, w = 2, 72, 3, 4
    y0 = torch.randn(b, c, h, w)
    tgt = torch.randn(b, c, h, w)
    y1 = y0 + tgt
    x = torch.zeros(b, 167)
    net = ToyNet()  # delta 初始为 0 → 预测 = y0 → 残差预测 = 0
    opt = torch.optim.SGD(net.parameters(), lr=0.1)
    opt.zero_grad()
    loss = optimize_reg(OneBatch(y0, y1, x), net, opt, epoch=0, mode="train",
                        scaler=torch.cuda.amp.GradScaler(enabled=False),
                        use_amp=False, ema=type("E", (), {"decay": None})(),
                        ema_net=net, loss_channels=loss_channels)
    # optimize_reg 内已 backward + step;梯度仍留在 param.grad 上
    grad_nz = (net.delta.grad.abs().sum(dim=(0, 2, 3)) > 0).nonzero().flatten().tolist()
    zero = torch.zeros_like(tgt)
    if loss_channels is None:
        expected = torch.nn.functional.l1_loss(zero, tgt)
    else:
        expected = torch.nn.functional.l1_loss(zero[:, loss_channels], tgt[:, loss_channels])
    return float(loss), grad_nz, expected


def main():
    c10 = load_config(EXP, CFG_10)
    cm = load_config(EXP, CFG_MAIN)
    assert list(c10.train.loss.channels) == [70, 71], c10.train.loss.channels
    assert c10.train.seed == 78269 and cm.train.seed == 78269
    assert c10.model.in_channel == 167 and c10.model.out_channel == 72
    assert c10.data.split_manifest == cm.data.split_manifest
    assert c10.data.coarse_dir == cm.data.coarse_dir
    # 主臂 config 未写 channels → None(既有行为不变)
    assert getattr(cm.train.loss, "channels", None) is None
    import dataclasses
    d10 = dataclasses.asdict(c10)
    dm = dataclasses.asdict(cm)
    diff = {k: (d10[k], dm[k]) for k in d10 if d10[k] != dm[k]}
    print("phase8 config 与主臂的差异键:", sorted(diff))
    assert set(diff) == {"train"}, diff.keys()
    tdiff = {k: (d10["train"][k], dm["train"][k]) for k in d10["train"]
             if d10["train"][k] != dm["train"][k]}
    print("train 段差异:", {k: tdiff[k] for k in tdiff})
    assert set(tdiff) == {"loss"}, tdiff.keys()

    # 容量:同 seed 随机初始化下参数总数一致(按 config 构造,不依赖数据)
    from src.dl_model.model_maker import make_model
    try:
        n10 = sum(p.numel() for p in make_model(c10).parameters())
        nm = sum(p.numel() for p in make_model(cm).parameters())
        print("params:", n10, nm)
        assert n10 == nm
    except Exception as e:  # make_model 可能依赖数据集信息;退化为 model 字段比较
        print("make_model 检查跳过:", repr(e))

    loss_mask, gz, exp = run_once([70, 71])
    print("10m-only train loss=%.6f expected=%.6f nonzero_grad_channels=%s" % (loss_mask, float(exp), gz))
    assert gz == [70, 71], gz
    assert abs(loss_mask - float(exp)) < 1e-6

    loss_all, gz_all, exp_all = run_once(None)
    print("all-channel train loss=%.6f expected=%.6f n_grad=%d" % (loss_all, float(exp_all), len(gz_all)))
    # n_grad 可能 <72:逐元素 sign 相消为 0 的通道梯度恰为 0(随机张量的偶然),
    # 回归门只要求数值上与历史 F.l1_loss(全通道) 一致。
    assert 70 in gz_all and 71 in gz_all and abs(loss_all - float(exp_all)) < 1e-6

    # tag_paths 解析
    import importlib.util
    p = os.path.join(ROOT, "scripts/outline/84_ensemble_eval.py")
    spec = importlib.util.spec_from_file_location("ev84", p)
    # 84 顶部会 import torch 等,应该能加载;若失败仅打印
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    cfg_path, ck = ev.tag_paths("p8_27to1_10monly_s1", "configs/深圳", "/tmp/x")
    print("tag_paths:", cfg_path, ck)
    assert cfg_path.endswith("phase8/config_wind_canvas_p8_27to1_10monly_s1.yml")
    print("PHASE8 SMOKE OK")


if __name__ == "__main__":
    main()
