"""sidequest_les100m · 70 号:训练臂(A1 微调 / A2 从头训小 UNet)。

外壳逐段复用主线 scripts/train_regression_model.py(产物结构逐键一致:
checkpoint.pth / model_loss_history.csv / 周期快照 / 'Train end: ' 标记)。
差异(报告记录):
- 配置加载/数据集走 sidequest(les_train_common.load_les100m_config +
  make_dataloaders_les100m:lesmyj + 10 分钟帧 + sidequest 目录);
- 实验目录 sidequest_les100m/ckpt/<tag>/(--tag 必填);
- 新增 --init_from:A1 臂从主线 p4_27to1_reg checkpoint 的 model_state_dict
  严格加载初始化(仅权重,optimizer/epoch 全新);
- 通道对齐断言:sidequest 数据集的 input/target 通道名列表与主线
  build_input_channel_names(p4 五组, L=0..22, include_w) 逐名一致后才训练。

用法(服务器仓库根目录):
  python sidequest_les100m/scripts/70_train_arm.py \
      --config_path sidequest_les100m/configs/config_les100m_a1_finetune.yml \
      --tag a1_finetune --device cuda:0 \
      [--init_from data/DL_result/ExperimentSchrodingerBridgeWindCanvas/config_wind_canvas_p4_27to1_reg/checkpoint.pth]
"""

import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent.parent.resolve()))
sys.path.insert(0, str(pathlib.Path(__file__).parent.resolve()))

import argparse
import copy
import datetime
import gc
import os
import time
import traceback
from logging import INFO, FileHandler, StreamHandler, getLogger

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

if os.environ.get("TORCH_SHM_FILE_SYSTEM", "0") == "1":
    torch.multiprocessing.set_sharing_strategy("file_system")

from src.dl_model.model_maker import make_model                    # noqa: E402
from src.dl_train.exp_moving_ave import EMA                        # noqa: E402
from src.dl_train.optim_helper import make_optimizer               # noqa: E402
from src.dl_train.reg_optim_helper import optimize_reg             # noqa: E402
from src.utils.random_seed_helper import set_seeds                # noqa: E402
from src.dl_data.dataset_wind_canvas import (                      # noqa: E402
    build_input_channel_names as mainline_build_input_channel_names)

from les_train_common import (                                    # noqa: E402
    MAINLINE_P4_INPUT_GROUPS, load_les100m_config, make_dataloaders_les100m)

set_seeds(42)

SQ_ROOT = pathlib.Path(__file__).resolve().parent.parent
ROOT_DIR = str(SQ_ROOT.parent)
CKPT_ROOT = SQ_ROOT / "ckpt"

logger = getLogger()
logger.addHandler(StreamHandler(sys.stdout))
logger.setLevel(INFO)

parser = argparse.ArgumentParser()
parser.add_argument("--config_path", type=str, required=True)
parser.add_argument("--tag", type=str, required=True, help="如 a1_finetune / a2_unet_small")
parser.add_argument("--device", type=str, default="cuda:0")
parser.add_argument("--init_from", type=str, default=None,
                    help="A1 臂:主线 checkpoint.pth 路径(仅 model_state_dict 严格加载)")


if __name__ == "__main__":
    try:
        args = parser.parse_args()
        device = args.device

        result_dir_path = str(CKPT_ROOT / args.tag)
        os.makedirs(result_dir_path, exist_ok=True)
        logger.addHandler(FileHandler(f"{result_dir_path}/log.txt"))

        logger.info("\n" + "*" * 50)
        logger.info("les100m train arm: {}".format(args.tag))
        logger.info("*" * 50 + "\n")
        logger.info(f"{args.config_path=} / {args.init_from=}")
        logger.info(f"{result_dir_path=}")

        config = load_les100m_config(args.config_path)
        logger.info(f"\nInput config = {config.to_json_str()}\n")

        dict_loaders = make_dataloaders_les100m(
            config, kinds=["train", "valid"])
        logger.info(f"DEBUG-DICT_LOADERS:{dict_loaders['train'].__len__()}")

        # 通道对齐断言(训练前硬门):
        # 1) 数量:target 72 / 条件 95 / model.in_channel 167(主线同式);
        # 2) 通道名:sidequest 数据集生成名 == 主线 build_input_channel_names
        #    (p4_27to1_reg 的五组 + L=0..22 + include_w=True)逐名一致
        ds_train = dict_loaders["train"].dataset
        n_in = len(ds_train.input_channel_names())
        n_out = len(ds_train.target_channel_names())
        assert n_out == config.model.out_channel, (
            f"target 通道 {n_out} != model.out_channel {config.model.out_channel}")
        assert n_in + n_out == config.model.in_channel, (
            f"状态 {n_out} + 条件 {n_in} != model.in_channel {config.model.in_channel}")
        mainline_names = mainline_build_input_channel_names(
            MAINLINE_P4_INPUT_GROUPS, list(config.data.target_levels),
            config.data.include_w)
        side_names = ds_train.input_channel_names()
        assert side_names == mainline_names, (
            "sidequest 输入通道名与主线 p4_27to1_reg 不一致: "
            f"{[a for a, b in zip(side_names, mainline_names) if a != b][:5]}")
        logger.info(f"channel check: {n_out} (state) + {n_in} (cond) = {n_in + n_out}; "
                    f"通道名与主线 p4 五组逐名一致({len(mainline_names)} 名)")

        set_seeds(config.train.seed)
        net = make_model(config.model).to(device)
        n_params = sum(p.numel() for p in net.parameters())
        logger.info(f"model params = {n_params:,}")
        ema_net = copy.deepcopy(net).to(device)
        assert id(ema_net) != id(net)

        ema = EMA(config.train.ema_decay)
        optimizer = make_optimizer(config.train, net)
        scaler = torch.cuda.amp.GradScaler()

        loss_history_path = f"{result_dir_path}/model_loss_history.csv"
        checkpoint_path = f"{result_dir_path}/checkpoint.pth"

        all_scores = []
        best_epoch = 0
        best_loss = np.inf
        es_cnt = 0
        start_epoch = 0

        # --- Check for existing checkpoint(自身续训优先) ---
        if os.path.exists(checkpoint_path):
            logger.info(f"Checkpoint found at '{checkpoint_path}'. Loading...")
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                logger.info("New format checkpoint detected. Performing full resume.")
                net.load_state_dict(checkpoint['model_state_dict'])
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                start_epoch = checkpoint['epoch']
                best_loss = checkpoint['best_loss']
                es_cnt = checkpoint.get('es_cnt', 0)
                if 'ema_model_state_dict' in checkpoint and checkpoint['ema_model_state_dict'] is not None:
                    ema_net.load_state_dict(checkpoint['ema_model_state_dict'])
                logger.info(f"Resuming from epoch {start_epoch}. Best loss so far: {best_loss:.8f}")
            else:
                logger.warning("Old format checkpoint detected. Loading model weights only.")
                net.load_state_dict(checkpoint)
        elif args.init_from:
            # A1 微调:主线权重初始化(严格加载;optimizer/epoch 全新)
            logger.info(f"init_from '{args.init_from}': loading model_state_dict (strict).")
            ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
            sd = ckpt['model_state_dict'] if isinstance(ckpt, dict) and 'model_state_dict' in ckpt else ckpt
            net.load_state_dict(sd)   # strict=True 默认;键名/形状不一致会直接报错
            logger.info("主线权重严格加载成功(全网络,含 cond_embed/out 层).")
        else:
            logger.info(f"No checkpoint found at '{checkpoint_path}'. Starting training from scratch.")

        logger.info("\n" + "*" * 50)
        logger.info("Train model")
        logger.info("*" * 50 + "\n")
        logger.info(f"Train start: {datetime.datetime.now(datetime.timezone.utc)} UTC")
        logger.info(f"Saving interval = {config.train.save_interval}")
        logger.info(f"EMA decay rate = {ema.decay}")
        logger.info(f"lr = {config.train.learning_rate}, epochs = {config.train.epochs}, "
                    f"ES patience = {config.train.early_stopping_patience}")

        set_seeds(config.train.seed + start_epoch)
        start_time = time.time()

        for epoch in tqdm(range(start_epoch, config.train.epochs + 1)):
            _time = time.time()
            logger.info(f"Epoch {epoch+1} / {config.train.epochs}")

            _sched = getattr(config.train, "lr_schedule", "none") or "none"
            if _sched == "cosine":
                _lr = float(config.train.learning_rate) * 0.5 * (
                    1.0 + np.cos(np.pi * float(epoch) / max(1, config.train.epochs)))
                for _g in optimizer.param_groups:
                    _g["lr"] = _lr
                logger.info(f"lr_schedule=cosine: lr={_lr:.3e}")

            losses = {}
            for mode in (["train", "valid"] if "valid" in dict_loaders else ["train"]):
                loss = optimize_reg(
                    dataloader=dict_loaders[mode],
                    net=net,
                    optimizer=optimizer,
                    mode=mode,
                    epoch=epoch,
                    scaler=scaler,
                    use_amp=config.train.use_amp,
                    ema=ema,
                    ema_net=ema_net,
                )
                losses[mode] = loss
            all_scores.append(losses)

            select_loss = losses.get("valid", losses["train"])
            if select_loss < best_loss:
                es_cnt = 0
                best_epoch = epoch + 1
                best_loss = select_loss
                logger.info(
                    f"Best loss is updated and ES count is reset "
                    f"(train={losses['train']:.8f}, valid={losses.get('valid', float('nan')):.8f})"
                )
                checkpoint = {
                    'epoch': epoch + 1,
                    'model_state_dict': net.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'best_loss': best_loss,
                    'es_cnt': es_cnt,
                    'ema_model_state_dict': ema_net.state_dict() if ema.decay is not None and 0.0 < ema.decay < 1.0 else None,
                }
                torch.save(checkpoint, checkpoint_path)
                logger.info(f"Checkpoint saved to '{checkpoint_path}'")
            else:
                es_cnt += 1
                logger.info(f"ES count = {es_cnt}")
                if es_cnt >= config.train.early_stopping_patience:
                    break

            if (epoch + 1) % config.train.save_interval == 0:
                logger.info(f"Epoch = {(epoch + 1)}. Save a periodic model snapshot.")
                p = f"{result_dir_path}/model_weight_{(epoch + 1):04}.pth"
                torch.save(net.state_dict(), p)
                if ema.decay is not None and 0.0 < ema.decay < 1.0:
                    p = f"{result_dir_path}/ema_model_weight_{(epoch + 1):04}.pth"
                    torch.save(ema_net.state_dict(), p)

            if epoch % 10 == 0:
                pd.DataFrame(all_scores).to_csv(loss_history_path, index=False)

            logger.info(f"Elapsed time = {time.time() - _time} sec")
            logger.info("-" * 10)

        pd.DataFrame(all_scores).to_csv(loss_history_path, index=False)
        end_time = time.time()

        logger.info(
            f"Train end: {datetime.datetime.now(datetime.timezone.utc).isoformat()} UTC"
        )
        logger.info(f"Best epoch: {best_epoch}, best_loss: {best_loss:.8f}")
        logger.info(f"Total elapsed time = {(end_time - start_time) / 60.} min")

        # 训练元信息 json(报告数字溯源用)
        import json
        with open(f"{result_dir_path}/train_meta.json", "w") as f:
            json.dump({
                'tag': args.tag,
                'config_path': args.config_path,
                'init_from': args.init_from,
                'best_epoch': best_epoch,
                'best_loss': best_loss,
                'n_params': int(n_params),
                'epochs_cfg': config.train.epochs,
                'early_stopping_patience': config.train.early_stopping_patience,
                'learning_rate': config.train.learning_rate,
                'batch_size': config.loader.batch_size,
                'seed': config.train.seed,
                'loss_name': config.train.loss.loss_name,
                'n_train_frames': len(dict_loaders['train'].dataset),
                'n_valid_frames': len(dict_loaders['valid'].dataset),
                'train_end_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                'total_elapsed_min': (end_time - start_time) / 60.0,
            }, f, indent=1, ensure_ascii=False)

        del dict_loaders, net, ema_net, ema, optimizer, scaler, all_scores
        gc.collect()
        torch.cuda.empty_cache()

    except Exception as e:
        logger.info("\n" + "*" * 50)
        logger.info("Error")
        logger.info("*" * 50 + "\n")
        logger.error(e)
        logger.error(traceback.format_exc())
        raise
