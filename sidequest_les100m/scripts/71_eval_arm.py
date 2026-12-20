# -*- coding: utf-8 -*-
"""sidequest_les100m · 71 号:臂评估(y0 / A1 / A2)—— AGL 10–500 m 矢量 RMSE 主指标。

主线 scripts/outline/90_agl_eval_phase1.py 的回归臂/基线臂版(累加器、npz/json 键、
AGL 插值、分层掩码全部复用主线 agl_eval_common,单一来源):
- 逐帧 × 11 AGL 层 × 11 分层累加量(n/se2/se1/dspeed/dir/we2)存 perhour.npz,
  供 72 号配对 bootstrap(块=小时);
- summary.json 主键沿用主线:main_rmse_vec / rmse_vec_all_per_level /
  by_stratum_main / n_cells_main(弱/强风分层并报,预登记 §3 通用纪律);
- 逐帧主指标另存 per_frame(A0 三臂读数 / 报告溯源);
- y0 臂:pred = 数据集 y0(粗端重网格,与 60 号基线同算子;无模型);
  model 臂:RegressionModel 包装 UNet(y0 + net(yt=y0, y_cond=x, gamma=1)),
  与训练前向 optimize_reg / 主线 regression_wrapper 完全一致。
- 注意:LES 为模式输出,参考真值为项目自建口径(非观测)。

用法(服务器仓库根目录):
  python sidequest_les100m/scripts/71_eval_arm.py \
      --config_path sidequest_les100m/configs/config_les100m_a1_finetune.yml \
      --arm model --checkpoint sidequest_les100m/ckpt/a1_finetune/checkpoint.pth \
      --tag a1 --device cuda:0
  python sidequest_les100m/scripts/71_eval_arm.py \
      --config_path sidequest_les100m/configs/config_les100m_a1_finetune.yml \
      --arm y0 --tag y0 --device cpu
"""
import argparse
import json
import os
import re
import sys
import pathlib
from datetime import datetime

import numpy as np
import torch

SQ_ROOT = pathlib.Path(__file__).resolve().parent.parent
REPO = SQ_ROOT.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(SQ_ROOT / "scripts"))
sys.path.insert(0, str(REPO / "scripts" / "outline"))

from agl_eval_common import (  # noqa: E402
    STRATA, TARGET_AGL, accum_hour, accum_hour_shear, acc_metrics, agl_fields,
    build_masks, destagger_canvas, load_norm_sigma, load_tables, main_levels_idx,
    new_acc, new_acc_shear, pooled_rmse,
)
from src.dl_model.regression_wrapper import RegressionModel  # noqa: E402
from src.utils.random_seed_helper import set_seeds          # noqa: E402

from les_train_common import (  # noqa: E402
    DatasetWindCanvas, load_les100m_config, make_dataloaders_les100m)

_STAMP = re.compile(r'_(\d{8}T\d{6})\.npz$')


def pad16(t, mult=16):
    """UNet 逐级 2 倍下采样要求各维 16 的倍数;复制填充(主线 90 号同款)。"""
    h, w = t.shape[-2:]
    H = ((h + mult - 1) // mult) * mult
    W = ((w + mult - 1) // mult) * mult
    if H == h and W == w:
        return t
    return torch.nn.functional.pad(t, (0, W - w, 0, H - h), mode='replicate')


def split_denorm(t, levels, sigma):
    """标准化状态张量 (n_ch,ny,nx) -> 物理 (u,v,w,u10,v10)(canvas 上)。"""
    n = len(levels)
    u = t[0:n] * sigma['u']
    v = t[n:2 * n] * sigma['v']
    w = t[2 * n:2 * n + sigma['w'].shape[0]] * sigma['w']
    u10 = t[-2] * sigma['u10']
    v10 = t[-1] * sigma['v10']
    return u, v, w, u10, v10


def main():
    ap = argparse.ArgumentParser(description="les100m 臂评估(AGL 10–500 m 主指标)")
    ap.add_argument("--config_path", required=True)
    ap.add_argument("--arm", required=True, choices=["y0", "model"])
    ap.add_argument("--checkpoint", default=None, help="arm=model 时必填")
    ap.add_argument("--split", default="test", choices=["train", "valid", "test"])
    ap.add_argument("--tag", required=True, help="如 y0 / a1 / a2(输出文件前缀)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out_dir", default=str(SQ_ROOT / "results"))
    ap.add_argument("--limit_frames", type=int, default=0,
                    help="冒烟用:只评前 N 帧(0=全部;写出的 json 会带 n_frames 供辨识)")
    ap.add_argument("--stamps_json", default=None,
                    help="冒烟/复核算子用:只评给定 YYYYMMDDTHHMMSS 列表的帧")
    args = ap.parse_args()

    if args.arm == "model" and not args.checkpoint:
        ap.error("--arm model 需要 --checkpoint")

    config = load_les100m_config(args.config_path)
    device = torch.device(args.device)
    set_seeds(config.train.seed)
    # 评估不做随机裁剪:全画布(253,253)(主线 90 号在 d04 上设 [100,121] 同理)
    config.data.hr_data_shape = [253, 253]
    config.data.hr_cropped_shape = [253, 253]

    dict_loaders = make_dataloaders_les100m(config, kinds=[args.split])
    loader = dict_loaders[args.split]
    base_ds = loader.dataset
    if args.stamps_json:
        want = set(json.load(open(args.stamps_json)))
        paths = [p for p in base_ds.ps
                 if _STAMP.search(os.path.basename(p)).group(1) in want]
        assert len(paths) == len(want), (
            "stamps_json 有 {} 个戳,数据集只匹配到 {} 个".format(len(want), len(paths)))
        from torch.utils.data import DataLoader as _DL
        base_ds = DatasetWindCanvas(file_paths=paths, config=config.data)
        loader = _DL(base_ds, batch_size=config.loader.batch_size, shuffle=False,
                     num_workers=0, pin_memory=False)
    elif args.limit_frames > 0:
        from torch.utils.data import Subset, DataLoader as _DL
        subset = Subset(base_ds, list(range(args.limit_frames)))
        loader = _DL(subset, batch_size=config.loader.batch_size, shuffle=False,
                     num_workers=0, pin_memory=False)
    ds = base_ds
    print("评估 {} {} 臂: {} 帧".format(
        args.split, args.arm, args.limit_frames if args.limit_frames > 0 else len(ds)))

    levels = list(config.data.target_levels)
    from src.dl_data.wind_canvas_statics import CanvasStatics  # noqa: E402
    statics = CanvasStatics(config.data.statics_dir)
    tables = load_tables(statics, levels)
    sigma = load_norm_sigma(os.path.join(config.data.statics_dir, "normalize_config.json"),
                            config.data.scheme, levels)
    urban = np.asarray(statics.d['urban_fine'], dtype=np.float32)
    mask_idx = main_levels_idx()

    model = None
    if args.arm == "model":
        model = RegressionModel(config.model).to(device)
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        sd = ckpt['model_state_dict'] if isinstance(ckpt, dict) and 'model_state_dict' in ckpt else ckpt
        model.load_state_dict(sd)
        model.eval()
        print("checkpoint 加载: {}".format(args.checkpoint))

    n_lev_agl = len(TARGET_AGL)
    hours, accs, accs_y0 = [], [], []
    accs_sh = []
    acc_model, acc_model_w = [], []
    per_frame = []

    done, cursor = 0, 0
    for batch in loader:
        y = batch['y']
        y0 = batch['y0']
        x = batch['x'].to(device)
        y0_dev = y0.to(device)
        if args.arm == "model":
            with torch.no_grad():
                pred, _ = model.sample_y1_bare_diffusion(
                    y0=pad16(y0_dev), y_cond=pad16(x), add_noise=False)
        else:                                   # y0 臂:pred = y0(粗端重网格)
            pred = y0_dev
        pred = pred[:, :, :253, :253].detach().cpu()
        y0u = y0[:, :, :253, :253].detach().cpu()

        for k in range(pred.shape[0]):
            stamp = _STAMP.search(os.path.basename(ds.ps[cursor + k])).group(1)
            with np.load(os.path.join(config.data.coarse_dir,
                                      "c_{}_{}.npz".format(config.data.scheme, stamp))) as f:
                co = {kk: f[kk] for kk in f.keys()}
            coszen = statics.regrid_field(
                np.asarray(co['c_coszen'], dtype=np.float32)[None], 'mass')[0]
            pblh = statics.regrid_field(
                np.asarray(co['c_pblh'], dtype=np.float32)[None], 'mass')[0]

            fields = {}
            srcs = (('truth', y[k]), ('pred', pred[k]), ('y0', y0u[k]))
            for name, tensor in srcs:
                u, v, w, u10, v10 = split_denorm(tensor, levels, sigma)
                m = destagger_canvas(u.numpy(), v.numpy(), w.numpy(),
                                     u10.numpy(), v10.numpy())
                fields[name] = (m, agl_fields(m[0], m[1], m[2], m[3], m[4], tables))
            masks = build_masks(fields['truth'][1][0], fields['truth'][1][1],
                                coszen, pblh, urban)
            acc_h, acc_h_y0 = new_acc(n_lev_agl), new_acc(n_lev_agl)
            accum_hour(acc_h, fields['pred'][1][0], fields['pred'][1][1], fields['pred'][1][2],
                       fields['truth'][1][0], fields['truth'][1][1], fields['truth'][1][2],
                       masks)
            accum_hour(acc_h_y0, fields['y0'][1][0], fields['y0'][1][1], fields['y0'][1][2],
                       fields['truth'][1][0], fields['truth'][1][1], fields['truth'][1][2],
                       masks)
            acc_h_sh = new_acc_shear()
            accum_hour_shear(acc_h_sh, fields['pred'][1][0], fields['pred'][1][1],
                             fields['truth'][1][0], fields['truth'][1][1], masks)
            accs.append(acc_h)
            accs_y0.append(acc_h_y0)
            accs_sh.append(acc_h_sh)
            tu, tv, tw = fields['truth'][0][0], fields['truth'][0][1], fields['truth'][0][2]
            pu, pv, pw = fields['pred'][0][0], fields['pred'][0][1], fields['pred'][0][2]
            ncells = float(tu.shape[1] * tu.shape[2])
            e2 = ((pu - tu) ** 2 + (pv - tv) ** 2).sum(axis=(1, 2))
            we2 = ((pw - tw) ** 2).sum(axis=(1, 2))
            acc_model.append(np.stack([np.full(e2.shape[0], ncells), e2], axis=-1))
            acc_model_w.append(np.stack([np.full(we2.shape[0], ncells), we2], axis=-1))
            hours.append(datetime.strptime(stamp, '%Y%m%dT%H%M%S').strftime('%Y-%m-%dT%H:%M:%S'))
            # 逐帧主指标(AGL 10–500 m 矢量 RMSE,stratum=all)
            fr = pooled_rmse(acc_h, 'all', mask_idx)[0]
            per_frame.append({'stamp': stamp, 'rmse_vec_10_500m': round(fr, 4)})
        cursor += pred.shape[0]
        done += pred.shape[0]
        if done % 30 == 0:
            print("  ... {} 帧".format(done))

    acc = np.stack(accs)
    acc_y0 = np.stack(accs_y0)
    acc_sh = np.stack(accs_sh)
    acc_tot = acc.sum(axis=0)
    metrics = acc_metrics(acc_tot)
    out = {
        'tag': args.tag, 'arm': args.arm, 'split': args.split, 'n_frames': len(hours),
        'config_path': args.config_path, 'checkpoint': args.checkpoint,
        'scheme': config.data.scheme,
        'target_levels': levels, 'agl_targets': TARGET_AGL.tolist(),
        'strata': STRATA, 'speed_bins': [3.0, 7.0],
        'main_rmse_vec': pooled_rmse(acc_tot, 'all', mask_idx)[0],
        'rmse_vec_all_per_level': metrics['rmse_vec'][:, STRATA.index('all')].tolist(),
        'rmse_w_all_per_level': metrics['rmse_w'][:, STRATA.index('all')].tolist(),
        'mae_vec_all_per_level': metrics['mae_vec'][:, STRATA.index('all')].tolist(),
        'speed_bias_all_per_level': metrics['speed_bias'][:, STRATA.index('all')].tolist(),
        'dir_err_all_per_level': metrics['dir_err_deg'][:, STRATA.index('all')].tolist(),
        'by_stratum_main': {s: pooled_rmse(acc_tot, s, mask_idx)[0] for s in STRATA},
        'n_cells_main': {s: pooled_rmse(acc_tot, s, mask_idx)[1] for s in STRATA},
        'per_frame_rmse_vec_10_500m': per_frame,
        'acc_y0_note': 'y0(粗端重网格)逐帧累加量存 npz 的 acc_y0,72 号 bootstrap 聚合',
        'truth_note': 'LES 为模式输出,参考真值为项目自建口径(非观测)',
    }
    os.makedirs(args.out_dir, exist_ok=True)
    npz_path = os.path.join(args.out_dir, "{}_perhour.npz".format(args.tag))
    np.savez_compressed(
        npz_path,
        hours=np.array(hours),
        acc_agl=acc,
        acc_model=np.stack(acc_model),
        acc_model_w=np.stack(acc_model_w),
        acc_y0=acc_y0,
        acc_sh=acc_sh,
    )
    json_path = os.path.join(args.out_dir, "{}_summary.json".format(args.tag))
    with open(json_path, 'w') as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(json.dumps({k: out[k] for k in ('tag', 'arm', 'n_frames', 'main_rmse_vec')},
                     ensure_ascii=False))
    print("写出 {} / {}".format(npz_path, json_path))


if __name__ == "__main__":
    main()
