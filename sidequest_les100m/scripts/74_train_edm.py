#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""sidequest_les100m · 74 号:A3 = A1 回归骨干(冻结)+ 残差 EDM 订正头训练。

主线 scripts/train_edm_correction.py 的 sidequest 版(EDM 数学与工程行为逐段对齐):
- 两步法:步 1 = 冻结 A1 骨干 ŷ1_reg = y0 + net(yt=y0, y_cond=x, gamma=1)
  (RegressionModel.sample_y1_bare_diffusion,与 70/71 号训练评估同口径);
  步 2 = EDMCorrector(src/dl_model/edm_correction.py,Karras 2022 预条件 + Heun 采样)
  在残差空间 r = y1 − ŷ1_reg 上学去噪器,ctx = concat([ŷ1_reg, y0, x])(72+72+95=239 通道,与主线同数)。
- σ_d:CLI > resume checkpoint > 在线估计(前 N 个 train batch 残差,std 口径);
  生效值写进 checkpoint('sigma_data'/'edm_config' 键)与 config_resolved.yml。
- 训练:逐 batch σ ~ 截断对数正态(lnσ ~ N(p_mean, p_std²))→ EDM 加权损失
  λ(σ)‖D−r‖² → 梯度裁剪 1.0 → AdamW;valid 用 per-(epoch,step) 固定 generator
  (σ 与噪声可复现);ES 计 valid 损失;无 AMP(use_amp 冻结 false)。
- 产物目录 sidequest_les100m/ckpt/a3_edm/(不在主线 data/DL_result 下):
  checkpoint.pth(含 edm_config/reg 定位)/ model_loss_history.csv /
  config_resolved.yml / train_meta.json / log.txt,周期快照 model_weight_XXXX.pth。

与主线的差异(全部记录,无静默偏离):
1. 数据装载:make_dataloaders_les100m(lesmyj 白名单 + 10 分钟帧 + sidequest manifest);
2. 骨干权重:sidequest A1 ckpt(sidequest_les100m/ckpt/a1_finetune/checkpoint.pth,
   model_state_dict),不是主线 p4_27to1_reg;
3. ctx 通道与主线同为 239(= 2×72 + 95;A1 的 model.in_channel 167 = 95 条件 +
   72 状态 y0,拼网输入,勿混淆),EDM 结构超参逐字段不变;
4. 损失历史写 CSV 用内建 csv(不依赖 pandas)。

用法(服务器仓库根目录):
  python sidequest_les100m/scripts/74_train_edm.py \
      --config_path sidequest_les100m/configs/config_les100m_a3_edm.yml \
      --device cuda:0
"""
import argparse
import copy
import csv
import dataclasses
import datetime
import os
import pathlib
import random
import sys
import tempfile
import time
import traceback
from logging import INFO, FileHandler, StreamHandler, getLogger

import numpy as np
import torch
import yaml

SQ_ROOT = pathlib.Path(__file__).resolve().parent.parent
REPO = SQ_ROOT.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(SQ_ROOT / "scripts"))

from les_train_common import (  # noqa: E402
    load_les100m_config, make_dataloaders_les100m)
from src.dl_model.edm_correction import (  # noqa: E402
    EDMCorrector, EDMCorrectorConfig, sample_log_sigma)
from src.dl_model.regression_wrapper import RegressionModel  # noqa: E402
from src.dl_train.exp_moving_ave import EMA  # noqa: E402
from src.dl_train.optim_helper import make_optimizer  # noqa: E402
from src.utils.average_meter import AverageMeter  # noqa: E402
from src.utils.random_seed_helper import set_seeds  # noqa: E402

logger = getLogger()
logger.addHandler(StreamHandler(sys.stdout))
logger.setLevel(INFO)


def load_a3_config(config_path):
    """读 yml,剥离 edm/reg 顶段后走 load_les100m_config(base 类不接受这两键)。

    返回 (base_config, edm_config, reg_section, full_raw)。
    """
    with open(config_path) as f:
        full_raw = yaml.safe_load(f)
    raw = copy.deepcopy(full_raw)
    edm_raw = raw.pop("edm", None) or {}
    reg_raw = raw.pop("reg", None) or {}
    if not edm_raw:
        raise SystemExit("配置缺 `edm:` 段(A3 必须显式给 EDM 超参)")
    tmp_dir = tempfile.mkdtemp(prefix="a3_edm_cfg_")
    tmp_path = os.path.join(tmp_dir, os.path.basename(config_path))
    with open(tmp_path, "w") as f:
        yaml.safe_dump(raw, f, sort_keys=False, allow_unicode=True)
    try:
        base_config = load_les100m_config(tmp_path)
    finally:
        os.remove(tmp_path)
        os.rmdir(tmp_dir)
    return base_config, EDMCorrectorConfig(**edm_raw), reg_raw, full_raw


def load_backbone(config, ckpt_path, device):
    """建 A1 回归骨干(RegressionModel 包装)并加载 model_state_dict;调用方负责冻结。"""
    reg = RegressionModel(config.model).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = ckpt['model_state_dict'] if isinstance(ckpt, dict) and 'model_state_dict' in ckpt else ckpt
    reg.load_state_dict(sd)
    reg.requires_grad_(False)
    reg.eval()
    if isinstance(ckpt, dict):
        logger.info("A1 骨干加载: epoch={}, best_loss={}".format(
            ckpt.get('epoch'), ckpt.get('best_loss')))
    return reg


def estimate_sigma_d(loader, reg, n_batches, estimator, device):
    """前 N 个 train batch 残差 r = y1 − ŷ1_reg 的全局 std / mean_abs(主线同款)。"""
    chunks = []
    for i, batch in enumerate(loader):
        if i >= n_batches:
            break
        y0 = batch["y0"].to(device, non_blocking=True)
        y1 = batch["y"].to(device, non_blocking=True)
        x = batch["x"].to(device, non_blocking=True)
        with torch.no_grad():
            y1_reg, _ = reg.sample_y1_bare_diffusion(y0=y0, y_cond=x)
        chunks.append((y1 - y1_reg).flatten())
    if not chunks:
        raise RuntimeError("σ_d 估计失败:train loader 为空")
    r = torch.cat(chunks).to(torch.float32)
    mean_abs = r.abs().mean().item()
    std = r.std(unbiased=True).item()
    logger.info("sigma_d estimation over {} batches ({} residual values): "
                "mean_abs={:.6g}, std={:.6g}, estimator={}".format(
                    len(chunks), r.numel(), mean_abs, std, estimator))
    if estimator == "mean_abs":
        return mean_abs
    if estimator == "std":
        return std
    raise ValueError("未知 sigma_d_estimator: " + estimator)


def run_epoch(loader, corrector, reg, optimizer, epoch, mode, ema, ema_net):
    """跑一个 epoch(train/valid),返回平均 EDM 损失;工程行为对齐主线 run_epoch。"""
    loss_meter = AverageMeter()
    device = str(next(corrector.net.parameters()).device)
    if mode == "train":
        corrector.net.train()
    else:
        corrector.net.eval()
    random.seed(epoch)
    np.random.seed(epoch)
    nan_skipped = 0
    for step, batch in enumerate(loader):
        y0 = batch["y0"].to(device, non_blocking=True)
        y1 = batch["y"].to(device, non_blocking=True)
        x = batch["x"].to(device, non_blocking=True)
        with torch.no_grad():                      # 冻结骨干前向(确定性)
            y1_reg, _ = reg.sample_y1_bare_diffusion(y0=y0, y_cond=x)
        r = y1 - y1_reg
        ctx = torch.cat([y1_reg, y0, x], dim=1)
        # valid 固定 per-(epoch,step) generator:σ 与噪声都可复现(主线同款)
        gen = None
        if mode != "train":
            gen = torch.Generator(device="cpu")
            gen.manual_seed(int(epoch) * 1000003 + step)
        sigma = sample_log_sigma(y0.shape[0], corrector.c, device=device, generator=gen)
        noise = None
        if gen is not None:
            noise = torch.randn(r.shape, generator=gen, dtype=torch.float32).to(device)
        if mode == "train":
            optimizer.zero_grad()
            loss = corrector.loss(r, sigma, ctx)
            if not torch.isfinite(loss):
                nan_skipped += 1
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(corrector.net.parameters(), max_norm=1.0)
            optimizer.step()
            if ema.decay is not None and 0.0 < ema.decay < 1.0:
                ema.update_model_average(current_model=corrector.net, ma_model=ema_net)
        else:
            with torch.no_grad():
                loss = corrector.loss(r, sigma, ctx, noise=noise)
        loss_meter.update(loss.item(), n=y0.shape[0])
    if nan_skipped > 0:
        logger.warning("{}: skipped {} batches with NaN/Inf loss".format(mode, nan_skipped))
    logger.info("{} error: avg loss = {:.8f}".format(mode, loss_meter.avg))
    return loss_meter.avg


def main():
    ap = argparse.ArgumentParser(description="les100m A3 EDM 订正头训练(骨干冻结)")
    ap.add_argument("--config_path", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--tag", default="a3_edm", help="产物目录名 sidequest_les100m/ckpt/<tag>")
    ap.add_argument("--sigma_d", type=float, default=None,
                    help="直接指定 σ_d(优先于估计与 resume)")
    ap.add_argument("--sigma_d_estimator", default=None, choices=[None, "std", "mean_abs"])
    ap.add_argument("--sigma_d_est_batches", type=int, default=None)
    ap.add_argument("--max_steps", type=int, default=0,
                    help="冒烟用:每 epoch 只跑前 N 个 batch(0=全部)")
    ap.add_argument("--max_epochs", type=int, default=0,
                    help="冒烟用:覆盖 config 的 epochs(0=用 config 值;ES 与 checkpoint 逻辑不变)")
    args = ap.parse_args()

    device = torch.device(args.device)
    config, edm_config, reg_section, full_raw = load_a3_config(args.config_path)

    # ---- reg 段定位(CLI 无覆盖,全部来自 yml;路径须存在)----
    reg_tag = reg_section.get("reg_tag")
    reg_config_path = reg_section.get("reg_config_path")
    reg_ckpt_path = reg_section.get("reg_checkpoint_path")
    reg_weights = reg_section.get("reg_weights", "model")
    if not (reg_config_path and reg_ckpt_path):
        raise SystemExit("配置 reg: 段缺 reg_config_path / reg_checkpoint_path")
    if not os.path.isfile(reg_config_path):
        raise SystemExit("A1 配置不存在: " + reg_config_path)
    if not os.path.isfile(reg_ckpt_path):
        raise SystemExit("A1 checkpoint 不存在: " + reg_ckpt_path)
    assert reg_weights == "model", "A3 骨干权重口径固定 model_state_dict"

    result_dir = str(SQ_ROOT / "ckpt" / args.tag)
    os.makedirs(result_dir, exist_ok=True)
    logger.addHandler(FileHandler(os.path.join(result_dir, "log.txt")))
    logger.info("A3 EDM 训练: config={}, result_dir={}".format(args.config_path, result_dir))
    logger.info("backbone: tag={}, config={}, ckpt={}, weights={}".format(
        reg_tag, reg_config_path, reg_ckpt_path, reg_weights))

    dict_loaders = make_dataloaders_les100m(config, kinds=["train", "valid"])
    if args.max_steps > 0:
        # 冒烟:截短 loader(包装取前 N 个 batch)
        from itertools import islice
        class _Short:
            def __init__(self, dl, n):
                self._dl, self._n = dl, n
                self.dataset = dl.dataset
            def __iter__(self):
                return islice(iter(self._dl), self._n)
            def __len__(self):
                return min(len(self._dl), self._n)
        dict_loaders = {k: _Short(v, args.max_steps) for k, v in dict_loaders.items()}

    # ---- 通道恒等式(与 A1 同款断言;EDM ctx = 2*n_out + n_in)----
    ds_train = dict_loaders["train"].dataset
    n_in = len(ds_train.input_channel_names())
    n_out = len(ds_train.target_channel_names())
    assert n_out == edm_config.out_channel, (
        "target 通道 {} != edm.out_channel {}".format(n_out, edm_config.out_channel))
    assert 2 * n_out + n_in == edm_config.ctx_channel, (
        "ctx 通道 {} != 2*{}+{}".format(edm_config.ctx_channel, n_out, n_in))
    assert n_out == config.model.out_channel, "A3 base model 段 out_channel 与数据不一致"
    logger.info("channel check: state {} + ctx({}+{}+{}) = ctx_channel {}".format(
        n_out, n_out, n_out, n_in, edm_config.ctx_channel))

    # ---- 冻结 A1 骨干 ----
    set_seeds(config.train.seed)
    reg = load_backbone(config, reg_ckpt_path, device)

    # ---- σ_d 解析(CLI > resume > 在线估计)----
    checkpoint_path = os.path.join(result_dir, "checkpoint.pth")
    resume_ckpt = None
    if os.path.exists(checkpoint_path):
        resume_ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if not (isinstance(resume_ckpt, dict) and "model_state_dict" in resume_ckpt):
            resume_ckpt = None
    if args.sigma_d_estimator is not None:
        edm_config.sigma_d_estimator = args.sigma_d_estimator
    if args.sigma_d_est_batches is not None:
        edm_config.sigma_d_est_batches = args.sigma_d_est_batches

    if args.sigma_d is not None:
        edm_config.sigma_data = float(args.sigma_d)
        logger.info("sigma_d 来源 CLI: {:.6g}".format(edm_config.sigma_data))
    elif resume_ckpt is not None and resume_ckpt.get("sigma_data") is not None:
        edm_config.sigma_data = float(resume_ckpt["sigma_data"])
        logger.info("sigma_d 来源 resume checkpoint: {:.6g}".format(edm_config.sigma_data))
    else:
        edm_config.sigma_data = estimate_sigma_d(
            dict_loaders["train"], reg, edm_config.sigma_d_est_batches,
            edm_config.sigma_d_estimator, device)
        logger.info("sigma_d 来源在线估计({} 口径,前 {} 个 train batch): {:.6g}".format(
            edm_config.sigma_d_estimator, edm_config.sigma_d_est_batches,
            edm_config.sigma_data))

    # ---- 生效配置落盘(评估端据此重建 corrector,σ_d 与训练一致)----
    full_raw["edm"] = dataclasses.asdict(edm_config)
    full_raw["reg"] = {
        "reg_tag": reg_tag, "reg_config_path": reg_config_path,
        "reg_checkpoint_path": reg_ckpt_path, "reg_weights": reg_weights,
    }
    resolved_path = os.path.join(result_dir, "config_resolved.yml")
    with open(resolved_path, "w") as f:
        yaml.safe_dump(full_raw, f, sort_keys=False, allow_unicode=True)
    logger.info("resolved config -> {}".format(resolved_path))

    # ---- 订正网 / 优化器 / EMA ----
    corrector = EDMCorrector(edm_config).to(device)
    ema_net = copy.deepcopy(corrector.net).to(device)
    n_params = sum(p.numel() for p in corrector.net.parameters())
    logger.info("EDMCorrector: {:.3f} M 参数, sigma_d={:.6g}, steps={}, rho={}, "
                "sigma∈[{}, {}], p_mean={}, p_std={}".format(
                    n_params / 1e6, corrector.sigma_d, edm_config.steps,
                    edm_config.rho, edm_config.sigma_min, edm_config.sigma_max,
                    edm_config.p_mean, edm_config.p_std))
    ema = EMA(config.train.ema_decay)
    optimizer = make_optimizer(config.train, corrector.net)

    best_epoch, best_loss, es_cnt, start_epoch = 0, np.inf, 0, 0
    if resume_ckpt is not None:
        logger.info("Checkpoint found at '{}'. Full resume.".format(checkpoint_path))
        corrector.net.load_state_dict(resume_ckpt['model_state_dict'])
        optimizer.load_state_dict(resume_ckpt['optimizer_state_dict'])
        start_epoch = resume_ckpt['epoch']
        best_loss = resume_ckpt['best_loss']
        es_cnt = resume_ckpt.get('es_cnt', 0)
        best_epoch = resume_ckpt.get('best_epoch', start_epoch)
        logger.info("Resuming from epoch {}, best_loss {:.8f}".format(
            start_epoch, best_loss))
    else:
        logger.info("No checkpoint found at '{}'. Training from scratch.".format(
            checkpoint_path))

    logger.info("Train start: {}".format(
        datetime.datetime.now(datetime.timezone.utc).isoformat()) + " UTC")
    set_seeds(config.train.seed + start_epoch)
    n_epochs_eff = args.max_epochs if args.max_epochs > 0 else config.train.epochs
    t0 = time.time()
    all_scores = []
    for epoch in range(start_epoch, n_epochs_eff + 1):
        _t = time.time()
        logger.info("Epoch {} / {}".format(epoch + 1, n_epochs_eff))
        losses = {}
        for mode in ("train", "valid"):
            losses[mode] = run_epoch(
                dict_loaders[mode], corrector, reg, optimizer, epoch, mode, ema, ema_net)
        all_scores.append({"epoch": epoch + 1, "train": losses["train"],
                           "valid": losses["valid"]})
        select = losses["valid"]
        if select < best_loss:
            es_cnt = 0
            best_epoch, best_loss = epoch + 1, select
            logger.info("Best loss updated (train={:.8f}, valid={:.8f})".format(
                losses["train"], losses["valid"]))
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': corrector.net.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_loss': best_loss,
                'es_cnt': es_cnt,
                'best_epoch': best_epoch,
                'ema_model_state_dict': None,
                'sigma_data': corrector.sigma_d,
                'edm_config': dataclasses.asdict(edm_config),
                'reg': dict(full_raw["reg"]),
            }, checkpoint_path)
            logger.info("Checkpoint saved to '{}'".format(checkpoint_path))
        else:
            es_cnt += 1
            logger.info("ES count = {}".format(es_cnt))
            if es_cnt >= config.train.early_stopping_patience:
                break
        if (epoch + 1) % config.train.save_interval == 0:
            p = os.path.join(result_dir, "model_weight_{:04d}.pth".format(epoch + 1))
            torch.save(corrector.net.state_dict(), p)
        with open(os.path.join(result_dir, "model_loss_history.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["epoch", "train", "valid"])
            w.writeheader()
            w.writerows(all_scores)
        logger.info("Elapsed time = {:.1f} sec".format(time.time() - _t))
        logger.info("-" * 10)

    elapsed_min = (time.time() - t0) / 60.0
    meta = {
        "tag": args.tag,
        "config_path": args.config_path,
        "config_resolved": resolved_path,
        "backbone_tag": reg_tag,
        "backbone_config_path": reg_config_path,
        "backbone_checkpoint_path": reg_ckpt_path,
        "backbone_weights": reg_weights,
        "backbone_frozen": True,
        "n_params_edm_net": int(n_params),
        "sigma_data": float(corrector.sigma_d),
        "sigma_d_estimator": edm_config.sigma_d_estimator,
        "sigma_d_est_batches": edm_config.sigma_d_est_batches,
        "n_train_frames": len(dict_loaders["train"].dataset),
        "n_valid_frames": len(dict_loaders["valid"].dataset),
        "lr": float(config.train.learning_rate),
        "epochs_config": int(config.train.epochs),
        "epochs_effective": int(n_epochs_eff),
        "smoke_max_steps": int(args.max_steps),
        "best_epoch": int(best_epoch),
        "best_valid_loss": float(best_loss),
        "early_stopping_patience": int(config.train.early_stopping_patience),
        "total_elapsed_min": round(elapsed_min, 2),
        "note": "EDM 头超参沿用主线 p4_27to1_edm;ctx_channel 239=2*72+95(与主线同数);"
                "σ_d 为 sidequest train 切分在线估计(std 口径,前 8 batch),与主线同 estimator",
    }
    with open(os.path.join(result_dir, "train_meta.json"), "w") as f:
        import json
        json.dump(meta, f, indent=1, ensure_ascii=False)
    logger.info("Train end: {} UTC, best epoch {}, best_loss {:.8f}, {:.1f} min".format(
        datetime.datetime.now(datetime.timezone.utc).isoformat(), best_epoch,
        best_loss, elapsed_min))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.error(e)
        logger.error(traceback.format_exc())
        raise
