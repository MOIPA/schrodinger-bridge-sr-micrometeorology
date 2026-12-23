#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""sidequest_les100m · 75 号:A3 = A1 骨干 + 残差 EDM 头 集合评估(测试 150 帧)。

主线 scripts/outline/84_ensemble_eval.py --mode two_step 的 sidequest 版,
CRPS / 秩直方图 / spread 估计器直接 importlib 复用 84 号函数(逐行一致,主线 6c 同源);
A3b(2026-12-23):加 --temp α(采样温度,默认 1.0 = 复现现状)。读码结论:
EDMCorrector 采样为确定性 ODE(Karras Heun 24 步,无逐步注噪),随机性唯一来源 =
初值噪声 r_init = σ_max·ε;温度只把初值噪声乘 α(r_init = α·σ_max·ε),
权重 / σ_d / 步数 / 评估链路全部不变(预登记_A3_离散校准.md §1)。
同一遍循环同时评 A1 确定性臂(det = y1_reg,骨干同一次前向)与 A3 集合臂:
- A3 集合:N=16,EDMCorrector Heun 采样,seed = base_seed + 100003*batch_idx
  (局部 generator,主线 84 同款,不扰动全局 RNG);
- 集合均值场(风速 = sqrt(mean_u² + mean_v²),注意均值后再开方,84 同口径)
  → accum_hour 累加(A3 的 main_rmse_vec,与 71 号三臂同链路同键);
- det 臂:y1_reg(A1 骨干输出,与 71 号 A1 评估同一前向)→ 同链路累加,
  给出 det_main_rmse_vec(应复现 A1 = 2.4523,作交叉校验)与
  acc_maespeed_det(确定性风速 MAE = 单成员 CRPS,主线 6c 确定性臂口径);
- CRPS(风速):crps_sample(fair,Hersbach 2000)逐帧逐层像素均值 → acc_crps;
- spread:成员样本 std(ddof=1),vec = sqrt(var_u+var_v),逐帧像素和 → acc_spread_vec;
- 秩直方图:rank_of_truth(严格小于计数 + 0.5×并列)→ rank_histogram(N+1 桶);
- spread-skill:主指标层按 spread 四分位分 4 箱(84 同款)。
- 注意:LES 为模式输出,参考真值为项目自建口径(非观测)。

用法(服务器仓库根目录;config 用 74 号落盘的 config_resolved.yml,σ_d 与训练一致):
  python sidequest_les100m/scripts/75_ensemble_eval_edm.py \
      --config_path sidequest_les100m/ckpt/a3_edm/config_resolved.yml \
      --checkpoint sidequest_les100m/ckpt/a3_edm/checkpoint.pth \
      --tag a3 --n_ensemble 16 --device cuda:0
"""
import argparse
import copy
import json
import os
import pathlib
import re
import sys
import tempfile
from datetime import datetime

import numpy as np
import torch
import yaml

SQ_ROOT = pathlib.Path(__file__).resolve().parent.parent
REPO = SQ_ROOT.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(SQ_ROOT / "scripts"))
sys.path.insert(0, str(REPO / "scripts" / "outline"))

from agl_eval_common import (  # noqa: E402
    STRATA, TARGET_AGL, accum_hour, acc_metrics, agl_fields, build_masks,
    destagger_canvas, load_norm_sigma, load_tables, main_levels_idx, new_acc,
    pooled_rmse)
from src.dl_data.wind_canvas_statics import CanvasStatics  # noqa: E402
from src.dl_model.edm_correction import EDMCorrector, EDMCorrectorConfig  # noqa: E402
from src.dl_model.regression_wrapper import RegressionModel  # noqa: E402
from src.utils.random_seed_helper import set_seeds  # noqa: E402

from les_train_common import (  # noqa: E402
    DatasetWindCanvas, load_les100m_config, make_dataloaders_les100m)

_STAMP = re.compile(r'_(\d{8}T\d{6})\.npz$')


def _load_84():
    """84 号自检同款:importlib 载入 84_ensemble_eval.py,复用其分布类指标函数。"""
    p = str(REPO / "scripts" / "outline" / "84_ensemble_eval.py")
    import importlib.util
    spec = importlib.util.spec_from_file_location('ensemble_eval_84', p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_a3_eval_config(config_path):
    """读 resolved yml,剥离 edm/reg 顶段(74 号同款)后走 load_les100m_config。

    返回 (base_config, edm_config_raw_dict, reg_section)。
    """
    with open(config_path) as f:
        full_raw = yaml.safe_load(f)
    raw = copy.deepcopy(full_raw)
    edm_raw = raw.pop("edm", None) or {}
    reg_raw = raw.pop("reg", None) or {}
    tmp_dir = tempfile.mkdtemp(prefix="a3_eval_cfg_")
    tmp_path = os.path.join(tmp_dir, os.path.basename(config_path))
    with open(tmp_path, "w") as f:
        yaml.safe_dump(raw, f, sort_keys=False, allow_unicode=True)
    try:
        base_config = load_les100m_config(tmp_path)
    finally:
        os.remove(tmp_path)
        os.rmdir(tmp_dir)
    return base_config, edm_raw, reg_raw


def pad16(t, mult=16):
    """UNet 逐级 2 倍下采样要求各维 16 的倍数;复制填充(主线 90/71 号同款)。"""
    h, w = t.shape[-2:]
    H = ((h + mult - 1) // mult) * mult
    W = ((w + mult - 1) // mult) * mult
    if H == h and W == w:
        return t
    return torch.nn.functional.pad(t, (0, W - w, 0, H - h), mode='replicate')


def split_denorm(t, levels, sigma):
    """标准化状态张量 (n_ch,ny,nx) -> 物理 (u,v,w,u10,v10);t 为 numpy(71 号同式)。"""
    n = len(levels)
    u = t[0:n] * sigma['u']
    v = t[n:2 * n] * sigma['v']
    w = t[2 * n:2 * n + sigma['w'].shape[0]] * sigma['w']
    u10 = t[-2] * sigma['u10']
    v10 = t[-1] * sigma['v10']
    return u, v, w, u10, v10


def fields_from_canvas(canvas, levels, sigma, tables):
    """归一化画布 (C,253,253) numpy -> AGL 11 层 (au,av,aw)(71 号同链路)。"""
    u, v, w, u10, v10 = split_denorm(canvas, levels, sigma)
    m = destagger_canvas(u, v, w, u10, v10)
    return agl_fields(m[0], m[1], m[2], m[3], m[4], tables)


def sample_edm_with_temp(corrector, y0, y1_reg, y_cond, n_samples=1, steps=24,
                         seed=None, temp=1.0):
    """EDMCorrector.sample() 的温度版(A3b,预登记_A3_离散校准.md §1 干预唯一实现点)。

    与主线 src/dl_model/edm_correction.py: EDMCorrector.sample 逐行对应,
    唯一改动:初值噪声乘 temp(r_init = temp·σ_max·ε)。采样为确定性 ODE
    (Karras Heun,无逐步注噪),除初值噪声外无其它随机注入可乘温度;
    temp = 1.0 且同 seed 时与主线 sample() 逐位一致(main() 首 batch 自检)。
    ODE 积分本体直接调用主线 corrector._heun_sample 与 karras_sigma_schedule
    (不改主线 src/,积分实现零分叉)。
    """
    from src.dl_model.edm_correction import karras_sigma_schedule
    device, dtype = corrector._device_dtype()
    y0 = y0.to(device=device, dtype=dtype)
    y1_reg = y1_reg.to(device=device, dtype=dtype)
    y_cond = y_cond.to(device=device, dtype=dtype)
    assert y0.shape == y1_reg.shape, "y0 与 y1_reg 形状必须一致"
    assert y_cond.dim() == 4 and y_cond.shape[0] == y0.shape[0]
    ctx = torch.cat([y1_reg, y0, y_cond], dim=1)
    if ctx.shape[1] != corrector.c.ctx_channel:
        raise ValueError(
            f"ctx 通道 {ctx.shape[1]} != config.ctx_channel {corrector.c.ctx_channel}")

    sigmas = karras_sigma_schedule(
        steps, corrector.c.sigma_min, corrector.c.sigma_max, corrector.c.rho,
        device=device, dtype=dtype)
    generator = None
    if seed is not None:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed))
    outs = []
    for _ in range(int(n_samples)):
        r = torch.randn(y0.shape, generator=generator, dtype=torch.float32)
        r = r.to(device=device, dtype=dtype) * corrector.c.sigma_max * float(temp)
        r = corrector._heun_sample(r, ctx, sigmas)
        outs.append(y1_reg + r)
    return torch.stack(outs, dim=0)


def main():
    ap = argparse.ArgumentParser(description="les100m A3 两步法集合评估(N=16)")
    ap.add_argument("--config_path", required=True,
                    help="74 号落盘的 config_resolved.yml(含 edm/reg 段)")
    ap.add_argument("--checkpoint", required=True, help="74 号 checkpoint.pth")
    ap.add_argument("--split", default="test", choices=["train", "valid", "test"])
    ap.add_argument("--tag", default="a3")
    ap.add_argument("--n_ensemble", type=int, default=16)
    ap.add_argument("--seed", type=int, default=1000,
                    help="采样基础 seed;逐 batch 加 100003(84 号同款)")
    ap.add_argument("--temp", type=float, default=1.0,
                    help="A3b 采样温度 α:初值噪声 ×α(确定性 ODE,无逐步注噪;"
                         "默认 1.0 = 复现现状;预登记_A3_离散校准.md §1)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out_dir", default=str(SQ_ROOT / "results"))
    ap.add_argument("--limit_frames", type=int, default=0,
                    help="冒烟用:只评前 N 帧(0=全部)")
    args = ap.parse_args()

    EV84 = _load_84()
    crps_sample = EV84.crps_sample
    rank_of_truth = EV84.rank_of_truth
    rank_histogram = EV84.rank_histogram

    config, edm_raw, reg_section = load_a3_eval_config(args.config_path)
    device = torch.device(args.device)
    set_seeds(config.train.seed)
    # 评估不做随机裁剪:全画布(253,253)(71 号同款)
    config.data.hr_data_shape = [253, 253]
    config.data.hr_cropped_shape = [253, 253]

    dict_loaders = make_dataloaders_les100m(config, kinds=[args.split])
    loader = dict_loaders[args.split]
    base_ds = loader.dataset
    if args.limit_frames > 0:
        from torch.utils.data import Subset, DataLoader as _DL
        subset = Subset(base_ds, list(range(args.limit_frames)))
        loader = _DL(subset, batch_size=config.loader.batch_size, shuffle=False,
                     num_workers=0, pin_memory=False)
        # ds 保持原始数据集(71 号同款):ds.ps 按原序索引,与 Subset 前 N 索引一一对应
    ds = base_ds
    print("评估 {} A3 两步法: {} 帧, N={}, temp={}".format(
        args.split, args.limit_frames if args.limit_frames > 0 else len(ds),
        args.n_ensemble, args.temp))

    levels = list(config.data.target_levels)
    statics = CanvasStatics(config.data.statics_dir)
    tables = load_tables(statics, levels)
    sigma = load_norm_sigma(os.path.join(config.data.statics_dir, "normalize_config.json"),
                            config.data.scheme, levels)
    urban = np.asarray(statics.d['urban_fine'], dtype=np.float32)
    mask_idx = main_levels_idx()

    # ---- 模型:冻结 A1 骨干 + EDM 订正头(84 号 build_predictor two_step 同款)----
    reg = RegressionModel(config.model).to(device)
    reg_ckpt_path = reg_section.get("reg_checkpoint_path")
    if not reg_ckpt_path or not os.path.isfile(reg_ckpt_path):
        raise SystemExit("reg 段的 A1 checkpoint 不存在: {}".format(reg_ckpt_path))
    reg_ck = torch.load(reg_ckpt_path, map_location=device, weights_only=False)
    reg_sd = reg_ck['model_state_dict'] if isinstance(reg_ck, dict) \
        and 'model_state_dict' in reg_ck else reg_ck
    reg.load_state_dict(reg_sd)
    reg.requires_grad_(False)
    reg.eval()
    print("A1 骨干加载: {}".format(reg_ckpt_path))

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    edm_cfg_raw = ckpt.get('edm_config') if isinstance(ckpt, dict) else None
    if not edm_cfg_raw:
        raise SystemExit("{} 缺 'edm_config' 键,无法重建订正器".format(args.checkpoint))
    edm_cfg = EDMCorrectorConfig(**edm_cfg_raw)
    if edm_cfg.sigma_data is None:
        raise SystemExit("edm_config.sigma_data 为空;训练脚本会写入该值")
    corrector = EDMCorrector(edm_cfg).to(device)
    corrector.net.load_state_dict(ckpt['model_state_dict'])
    corrector.net.eval()
    print("EDM 订正头加载: steps={}, sigma_d={:.6g}, rho={}, sigma∈[{}, {}]".format(
        edm_cfg.steps, corrector.sigma_d, edm_cfg.rho,
        edm_cfg.sigma_min, edm_cfg.sigma_max))

    n_lev_agl = len(TARGET_AGL)
    N = args.n_ensemble
    hours = []
    accs, accs_det = [], []
    mae_det_f, mae_ens_f, crps_f = [], [], []
    spread_vec_f, spread_w_f, rank_f, ss_f = [], [], [], []
    per_frame = []

    done, cursor, bi = 0, 0, 0
    t_start = datetime.now()
    for batch in loader:
        y = batch['y']
        y0 = batch['y0']
        x = batch['x'].to(device)
        y0_dev = y0.to(device)
        with torch.no_grad():
            y1_reg, _ = reg.sample_y1_bare_diffusion(y0=pad16(y0_dev), y_cond=pad16(x))
            if bi == 0:
                # A3b 自检:temp=1.0 温度路径 vs 主线 sample() 逐位一致(α=1 复现现状)
                ref = corrector.sample(
                    y0=pad16(y0_dev), y1_reg=y1_reg, y_cond=pad16(x),
                    n_samples=1, steps=edm_cfg.steps, seed=args.seed)
                chk = sample_edm_with_temp(
                    corrector, pad16(y0_dev), y1_reg, pad16(x),
                    n_samples=1, steps=edm_cfg.steps, seed=args.seed, temp=1.0)
                if torch.equal(ref, chk):
                    print("temp 自检:temp=1.0 与主线 EDMCorrector.sample 逐位一致")
                else:
                    d = float((ref - chk).abs().max())
                    assert d < 1e-5, "temp 自检失败: max|diff|={:.3e}".format(d)
                    print("temp 自检:与主线 sample() 数值一致(max|diff|={:.2e},"
                          "非逐位,设备非确定)".format(d))
            samples = sample_edm_with_temp(
                corrector, y0=pad16(y0_dev), y1_reg=y1_reg, y_cond=pad16(x),
                n_samples=N, steps=edm_cfg.steps,
                seed=args.seed + 100003 * bi, temp=args.temp)
        y1_reg_np = y1_reg[:, :, :253, :253].detach().cpu().numpy()
        samples_np = samples[:, :, :, :253, :253].detach().cpu().numpy()

        for k in range(y1_reg_np.shape[0]):
            stamp = _STAMP.search(os.path.basename(ds.ps[cursor + k])).group(1)
            with np.load(os.path.join(config.data.coarse_dir,
                                      "c_{}_{}.npz".format(config.data.scheme, stamp))) as f:
                co = {kk: f[kk] for kk in f.keys()}
            coszen = statics.regrid_field(
                np.asarray(co['c_coszen'], dtype=np.float32)[None], 'mass')[0]
            pblh = statics.regrid_field(
                np.asarray(co['c_pblh'], dtype=np.float32)[None], 'mass')[0]

            tu, tv, tw = fields_from_canvas(y[k].numpy(), levels, sigma, tables)
            du, dv, dw = fields_from_canvas(y1_reg_np[k], levels, sigma, tables)
            masks = build_masks(tu, tv, coszen, pblh, urban)

            # N 个成员的 AGL 场(逐成员同链路)
            su = np.empty((N, n_lev_agl) + tu.shape[1:], dtype=np.float64)
            sv = np.empty_like(su)
            sw = np.empty_like(su)
            for i in range(N):
                au_i, av_i, aw_i = fields_from_canvas(samples_np[i, k], levels, sigma, tables)
                su[i], sv[i], sw[i] = au_i, av_i, aw_i
            mu, mv, mw = su.mean(axis=0), sv.mean(axis=0), sw.mean(axis=0)

            # 累加器:A3 集合均值 / A1 确定性(同链路)
            acc_h, acc_h_det = new_acc(n_lev_agl), new_acc(n_lev_agl)
            accum_hour(acc_h, mu, mv, mw, tu, tv, tw, masks)
            accum_hour(acc_h_det, du, dv, dw, tu, tv, tw, masks)
            accs.append(acc_h)
            accs_det.append(acc_h_det)

            # 风速类指标(84 号同口径:均值后开方)
            sp_true = np.sqrt(tu ** 2 + tv ** 2)
            sp_mean = np.sqrt(mu ** 2 + mv ** 2)
            sp_det = np.sqrt(du ** 2 + dv ** 2)
            speeds_s = np.sqrt(su ** 2 + sv ** 2)          # (N,11,ny,nx)
            mae_det_f.append(np.abs(sp_det - sp_true).mean(axis=(1, 2)))
            mae_ens_f.append(np.abs(sp_mean - sp_true).mean(axis=(1, 2)))
            crps_f.append(crps_sample(speeds_s, sp_true).mean(axis=(1, 2)))

            # spread(成员 std,ddof=1;84 号同款存逐帧像素和)
            var_u = su.var(axis=0, ddof=1)
            var_v = sv.var(axis=0, ddof=1)
            var_w = sw.var(axis=0, ddof=1)
            spread_vec = np.sqrt(var_u + var_v)
            spread_w = np.sqrt(var_w)
            spread_vec_f.append(spread_vec.sum(axis=(1, 2)))
            spread_w_f.append(spread_w.sum(axis=(1, 2)))

            # 秩直方图(N+1 桶)
            ranks = rank_of_truth(speeds_s, sp_true)
            rank_f.append(rank_histogram(ranks, N, n_lev_agl))

            # spread-skill:主指标层按 spread 四分位 4 箱(84 号同款)
            err2 = (mu - tu) ** 2 + (mv - tv) ** 2
            sp_main = spread_vec[mask_idx]
            err2_main = err2[mask_idx]
            qs = np.quantile(sp_main, [0.25, 0.5, 0.75])
            bins = np.digitize(sp_main, qs)
            ss = np.zeros((4, 3))
            for b in range(4):
                sel = bins == b
                ss[b] = (float(sel.sum()), float((err2_main * sel).sum()),
                         float((sp_main * sel).sum()))
            ss_f.append(ss)

            hours.append(datetime.strptime(stamp, '%Y%m%dT%H%M%S').strftime(
                '%Y-%m-%dT%H:%M:%S'))
            fr = pooled_rmse(acc_h, 'all', mask_idx)[0]
            fr_det = pooled_rmse(acc_h_det, 'all', mask_idx)[0]
            per_frame.append({'stamp': stamp, 'rmse_vec_10_500m': round(fr, 4),
                              'rmse_vec_10_500m_det': round(fr_det, 4)})
        cursor += y1_reg_np.shape[0]
        done += y1_reg_np.shape[0]
        bi += 1
        if done % 10 == 0 or done == len(ds):
            el = (datetime.now() - t_start).total_seconds()
            print("  ... {} 帧, {:.1f} min".format(done, el / 60.0))

    T = len(hours)
    acc = np.stack(accs)                # (T,11,11,6) A3 集合均值
    acc_det = np.stack(accs_det)        # (T,11,11,6) A1 确定性
    acc_tot = acc.sum(axis=0)
    acc_det_tot = acc_det.sum(axis=0)
    metrics = acc_metrics(acc_tot)
    mae_det_arr = np.stack(mae_det_f)   # (T,11)
    mae_ens_arr = np.stack(mae_ens_f)
    crps_arr = np.stack(crps_f)
    spread_vec_arr = np.stack(spread_vec_f)   # (T,11) 像素和
    spread_w_arr = np.stack(spread_w_f)
    rank_arr = np.stack(rank_f)         # (T,11,N+1)
    ss_arr = np.stack(ss_f)             # (T,4,3)

    ny_nx = float(tu.shape[1] * tu.shape[2])
    spread_vec_mean = (spread_vec_arr / ny_nx).mean(axis=0)      # (11,) 像素均值
    spread_w_mean = (spread_w_arr / ny_nx).mean(axis=0)
    main_rmse = pooled_rmse(acc_tot, 'all', mask_idx)[0]
    det_main_rmse = pooled_rmse(acc_det_tot, 'all', mask_idx)[0]
    rank_main = rank_arr[:, mask_idx, :].sum(axis=(0, 1))        # (N+1,) counts
    rank_mean_main = float((rank_main * np.arange(N + 1)).sum() / rank_main.sum())
    rank_ideal_mean = float(N / 2.0)          # 0..16 共 17 桶均匀分布的均值
    rank_expected_count = float(rank_main.sum() / (N + 1))
    ss_tot = ss_arr.sum(axis=0)
    ss_out = []
    for b in range(4):
        n_b, se2_b, sp_b = ss_tot[b]
        ss_out.append({'bin': b + 1, 'n': int(n_b),
                       'rmse_vec': float(np.sqrt(se2_b / n_b)) if n_b else None,
                       'spread_mean': float(sp_b / n_b) if n_b else None})

    out = {
        'tag': args.tag, 'mode': 'two_step', 'arm': 'a3_edm',
        'split': args.split, 'n_frames': T, 'n_ensemble': N,
        'sample_seed': args.seed, 'sample_temp': float(args.temp),
        'sample_protocol':
            'EDM Heun 采样(确定性 ODE,无逐步注噪),seed = {} + 100003*batch_idx'
            '(局部 generator,主线 84 同款);温度 α={}:初值噪声 ×α'
            '(r_init = α·σ_max·ε,预登记_A3_离散校准.md §1)'
            .format(args.seed, args.temp),
        'steps': int(edm_cfg.steps), 'sigma_data': float(corrector.sigma_d),
        'backbone_checkpoint': reg_ckpt_path, 'edm_checkpoint': args.checkpoint,
        'config_path': args.config_path,
        'scheme': config.data.scheme, 'agl_targets': TARGET_AGL.tolist(),
        'main_rmse_vec': main_rmse,
        'det_main_rmse_vec': det_main_rmse,
        'det_rmse_note': 'A1 确定性臂(骨干同一前向)交叉校验,应 ≈ 2.4523(71 号 A1 读数)',
        'rmse_vec_all_per_level': metrics['rmse_vec'][:, STRATA.index('all')].tolist(),
        'rmse_w_all_per_level': metrics['rmse_w'][:, STRATA.index('all')].tolist(),
        'mae_speed_det_main': float(mae_det_arr[:, mask_idx].mean()),
        'mae_speed_ens_main': float(mae_ens_arr[:, mask_idx].mean()),
        'crps_speed_main': float(crps_arr[:, mask_idx].mean()),
        'crps_estimator': 'crps_sample(fair,Hersbach 2000),importlib 复用主线 84 号;'
                          '逐帧逐层像素均值,主指标 9 层(10–500 m)平均',
        'spread_vec_mean_main': float(spread_vec_mean[mask_idx].mean()),
        'spread_w_mean_main': float(spread_w_mean[mask_idx].mean()),
        'spread_rmse_ratio': float(spread_vec_mean[mask_idx].mean() / main_rmse),
        'spread_rmse_ratio_note':
            'spread = 成员样本 std(ddof=1) 的 vec=sqrt(var_u+var_v) 逐像素主层均值;'
            'RMSE = 集合均值矢量 RMSE(pooled sqrt(Σse2/Σn));只报告不设线(预登记 §3)',
        'rank_mean_main': rank_mean_main,
        'rank_ideal_mean': rank_ideal_mean,
        'rank_expected_count_per_bin': rank_expected_count,
        'rank_hist_main_pooled': rank_main.tolist(),
        'rank_n_bins': int(N + 1),
        'rank_note': '真值风速在 N 个成员中的秩(严格小于计数,取值 0..N 共 N+1 桶;'
                     '均匀理想均值 = N/2);直方图主指标 9 层池化',
        'spread_skill_main': ss_out,
        'by_stratum_main': {s: pooled_rmse(acc_tot, s, mask_idx)[0] for s in STRATA},
        'by_stratum_main_det': {s: pooled_rmse(acc_det_tot, s, mask_idx)[0]
                                for s in STRATA},
        'n_cells_main': {s: pooled_rmse(acc_tot, s, mask_idx)[1] for s in STRATA},
        'per_frame': per_frame,
        'truth_note': 'LES 为模式输出,参考真值为项目自建口径(非观测)',
    }
    os.makedirs(args.out_dir, exist_ok=True)
    npz_path = os.path.join(args.out_dir, "{}_perhour.npz".format(args.tag))
    np.savez_compressed(
        npz_path,
        hours=np.array(hours),
        acc_agl=acc,
        acc_det=acc_det,
        acc_maespeed_det=mae_det_arr,
        acc_maespeed_ens=mae_ens_arr,
        acc_crps=crps_arr,
        acc_spread_vec=spread_vec_arr,
        acc_spread_w=spread_w_arr,
        acc_rank=rank_arr,
        acc_ss=ss_arr,
    )
    json_path = os.path.join(args.out_dir, "{}_summary.json".format(args.tag))
    with open(json_path, 'w') as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(json.dumps({k: out[k] for k in (
        'tag', 'n_frames', 'n_ensemble', 'main_rmse_vec', 'det_main_rmse_vec',
        'crps_speed_main', 'mae_speed_det_main', 'spread_rmse_ratio')},
        ensure_ascii=False, indent=1))
    print("写出 {} / {}".format(npz_path, json_path))


if __name__ == "__main__":
    main()
