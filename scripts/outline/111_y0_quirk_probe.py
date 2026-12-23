# -*- coding: utf-8 -*-
"""111_y0_quirk_probe.py — 主线 y0 10 m 归一化 quirk 的量化探针(2026-12-23,自建复核)。

背景(发现于 sidequest_les100m,主线同款):
  `src/dl_data/dataset_wind_canvas.py` `_y0` 的 u10/v10 代理通道 = 粗端最低层风
  ÷ σ_u[0]/σ_v[0](L292-293);而评估链 `90_agl_eval_phase1.py` 的 split_denorm 对
  最后两通道按 σ_u10/σ_v10 反归一化。两边 σ 不一致 ⇒ y0 的 10 m 代理被缩放
  σ_u10/σ_u[0](实测各 statics 均 0.8791)。真值与模型输出不受影响(训练/预测
  两端自洽);受影响的只有"基线 y0"指标与"相对 y0 的增益"。

口径:
  quirk = 复刻主线评估口径(10 m 通道 × σ_u10/σ_v10),必须与已存 perhour.npz
          的 acc_y0 池化值对上(验证门,相对偏差 < 1e-9);
  fixed = 10 m 通道按数据集真实归一化 σ 反算(× σ_u[0]/σ_v[0]),即"粗端物理
          重网格算子"口径(与 sidequest_les100m 的 60 号基线语义一致)。

只重算 y0(不跑模型):迭代 test split,逐帧复用 84 的 agl_fields/build_masks/
accum_hour,把 y0 的 AGL 误差按 (层,分层) 累加两遍。

用法(服务器,仓库根目录):
  python scripts/outline/111_y0_quirk_probe.py \
      --arm p4_27to1_reg=configs/深圳/phase4/config_wind_canvas_p4_27to1_reg.yml,results/phase4 \
      --arm ... --out results/phase4/y0_quirk_probe.json
"""
import argparse
import importlib.util
import json
import os
import re
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from agl_eval_common import (STRATA, TARGET_AGL, acc_metrics,  # noqa: E402
                             accum_hour, agl_fields, build_masks, destagger_canvas,
                             load_norm_sigma, load_tables, main_levels_idx, new_acc,
                             pooled_rmse)
from src.dl_config.config_loader import load_config  # noqa: E402
from src.dl_data.wind_canvas_statics import CanvasStatics  # noqa: E402

EXPERIMENT = "ExperimentSchrodingerBridgeWindCanvas"
_STAMP = re.compile(r'_(\d{8}T\d{6})\.npz$')


def split_denorm_mode(t, levels, sigma, mode):
    """同 90 的 split_denorm,但最后两通道(u10/v10)的 σ 可选。

    mode='u10':× σ_u10/σ_v10(主线现状;对真值/模型输出是正确口径)。
    mode='u0' :× σ_u[0]/σ_v[0](y0 的 10 m 代理在数据集里的真实归一化)。
    """
    n = len(levels)
    u = t[0:n] * sigma['u']
    v = t[n:2 * n] * sigma['v']
    w = t[2 * n:2 * n + sigma['w'].shape[0]] * sigma['w']
    if mode == 'u10':
        u10 = t[-2] * sigma['u10']
        v10 = t[-1] * sigma['v10']
    elif mode == 'u0':
        # sigma['u'] 已是 (n,1,1) 广播形状;取 level0 的标量
        u10 = t[-2] * float(np.asarray(sigma['u']).reshape(-1)[0])
        v10 = t[-1] * float(np.asarray(sigma['v']).reshape(-1)[0])
    else:
        raise ValueError(mode)
    return u, v, w, u10, v10


def probe_arm(tag, cfg_path, res_dir, out_split='test'):
    from src.dl_data.dataloader import make_dataloaders_and_samplers
    config = load_config(EXPERIMENT, cfg_path)
    canvas_shape = [100, 121]
    with np.load(os.path.join(config.data.statics_dir, "statics.npz")) as f:
        if "canvas_shape" in f:
            canvas_shape = [int(v) for v in f["canvas_shape"]]
    config.data.hr_data_shape = list(canvas_shape)
    config.data.hr_cropped_shape = list(canvas_shape)
    dict_loaders, _ = make_dataloaders_and_samplers(
        root_dir=ROOT, loader_config=config.loader, dataset_config=config.data,
        world_size=None, rank=None, train_valid_test_kinds=[out_split])
    ds = dict_loaders[out_split].dataset

    statics = CanvasStatics(config.data.statics_dir)
    levels = list(config.data.target_levels)
    tables = load_tables(statics, levels)
    sigma = load_norm_sigma(os.path.join(config.data.statics_dir, "normalize_config.json"),
                            config.data.scheme, levels)
    urban = np.asarray(statics.d['urban_fine'], dtype=np.float32)
    Hc, Wc = int(canvas_shape[0]), int(canvas_shape[1])
    mass_shape = (Hc - 1, Wc - 1)
    n_lev_agl = len(TARGET_AGL)

    accs_quirk, accs_fix, hours = [], [], []
    n_frames = 0
    for k in range(len(ds)):
        item = ds[k]
        path = ds.ps[k]
        stamp = _STAMP.search(os.path.basename(path)).group(1)
        with np.load(os.path.join(config.data.coarse_dir,
                                  "c_{}_{}.npz".format(config.data.scheme, stamp))) as f:
            co = {kk: f[kk] for kk in f.keys()}
        coszen = statics.regrid_field(
            np.asarray(co['c_coszen'], dtype=np.float32)[None], 'mass')[0]
        pblh = statics.regrid_field(
            np.asarray(co['c_pblh'], dtype=np.float32)[None], 'mass')[0]

        def fields(t, mode):
            u, v, w, u10, v10 = split_denorm_mode(t, levels, sigma, mode)
            m = destagger_canvas(u.numpy(), v.numpy(), w.numpy(),
                                 u10.numpy(), v10.numpy(), mass_shape=mass_shape)
            return agl_fields(m[0], m[1], m[2], m[3], m[4], tables)

        truth = fields(item['y'], 'u10')
        masks = build_masks(truth[0], truth[1], coszen, pblh, urban)
        fq = fields(item['y0'], 'u10')
        ff = fields(item['y0'], 'u0')
        acc_quirk = new_acc(n_lev_agl)
        acc_fix = new_acc(n_lev_agl)
        accum_hour(acc_quirk, fq[0], fq[1], fq[2], truth[0], truth[1], truth[2], masks)
        accum_hour(acc_fix, ff[0], ff[1], ff[2], truth[0], truth[1], truth[2], masks)
        accs_quirk.append(acc_quirk)
        accs_fix.append(acc_fix)
        hours.append(stamp)
        n_frames += 1

    acc_y0_quirk = np.stack(accs_quirk)      # (T, L, S, 6) 逐小时
    acc_y0_fix = np.stack(accs_fix)

    main_idx = main_levels_idx()
    res = {
        'tag': tag, 'config_path': cfg_path, 'split': out_split, 'n_frames': n_frames,
        'sigma': {
            'u0': float(np.asarray(sigma['u']).reshape(-1)[0]),
            'u10': float(sigma['u10']),
            'v0': float(np.asarray(sigma['v']).reshape(-1)[0]),
            'v10': float(sigma['v10']),
        },
    }
    res['sigma']['ratio_u10_u0'] = res['sigma']['u10'] / res['sigma']['u0']
    res['y0_pooled_quirk'] = pooled_rmse(acc_y0_quirk.sum(axis=0), 'all', main_idx)[0]
    res['y0_pooled_fixed'] = pooled_rmse(acc_y0_fix.sum(axis=0), 'all', main_idx)[0]

    # 验证门:quirk 复算必须与已存 acc_y0 一致
    npz_path = os.path.join(res_dir, "{}_perhour.npz".format(tag))
    stored_pooled = None
    if os.path.isfile(npz_path):
        with np.load(npz_path) as z:
            acc_stored = z["acc_y0"].sum(axis=0)
            stored_hours = z["hours"].tolist() if "hours" in z.files else None
            res['val_hour_max_diff'] = (
                float(np.abs(z["acc_y0"] - acc_y0_quirk).max())
                if z["acc_y0"].shape == acc_y0_quirk.shape else None)
            res['val_hours_equal'] = (
                stored_hours == hours if stored_hours is not None else None)
        stored_pooled = pooled_rmse(acc_stored, 'all', main_idx)[0]
    res['y0_pooled_stored'] = stored_pooled
    res['validation_rel_diff'] = (
        None if stored_pooled is None else abs(res['y0_pooled_quirk'] - stored_pooled)
        / max(stored_pooled, 1e-12))

    mq = acc_metrics(acc_y0_quirk.sum(axis=0))['rmse_vec'][:, STRATA.index('all')]
    mf = acc_metrics(acc_y0_fix.sum(axis=0))['rmse_vec'][:, STRATA.index('all')]
    res['y0_per_level_quirk'] = mq.tolist()
    res['y0_per_level_fixed'] = mf.tolist()
    changed = [i for i in range(len(mq)) if not np.isclose(mq[i], mf[i], rtol=0, atol=1e-9)]
    res['affected_levels'] = changed

    # 模型读数与增益(从 summary 读,不重跑模型)
    summary_path = os.path.join(res_dir, "{}_summary.json".format(tag))
    if os.path.isfile(summary_path):
        with open(summary_path) as f:
            s = json.load(f)
        res['model_rmse'] = s.get('main_rmse_vec')
    if res.get('model_rmse'):
        res['gain_quirk_pct'] = (1.0 - res['model_rmse'] / res['y0_pooled_quirk']) * 100.0
        res['gain_fixed_pct'] = (1.0 - res['model_rmse'] / res['y0_pooled_fixed']) * 100.0
        res['ratio_fixed'] = res['model_rmse'] / res['y0_pooled_fixed']

    # 修正版 perhour 副本:把 acc_y0 换成 fixed,其余键原样复制,
    # 供 93/96(cmp_casc 类后处理)在 fix 目录上直接重算增益与 CI。
    if os.path.isfile(npz_path):
        fix_dir = os.path.join(os.path.dirname(res_dir), os.path.basename(res_dir) + "_y0fix")
        os.makedirs(fix_dir, exist_ok=True)
        with np.load(npz_path) as z:
            payload = {k: z[k] for k in z.files if k != "acc_y0"}
        payload['acc_y0'] = acc_y0_fix
        payload['acc_y0_quirk'] = acc_y0_quirk
        fix_path = os.path.join(fix_dir, "{}_perhour.npz".format(tag))
        np.savez_compressed(fix_path, **payload)
        res['y0fix_npz'] = fix_path
    return res


def main():
    ap = argparse.ArgumentParser(description="y0 10 m 归一化 quirk 量化探针")
    ap.add_argument("--arm", action="append", required=True,
                    help="tag=配置路径,结果目录(可重复)")
    ap.add_argument("--out", default="results/phase4/y0_quirk_probe.json")
    ap.add_argument("--split", default="test")
    args = ap.parse_args()

    results = []
    for spec in args.arm:
        tag, rest = spec.split('=', 1)
        cfg_path, res_dir = rest.rsplit(',', 1)
        print("[probe] {} …".format(tag), flush=True)
        results.append(probe_arm(tag.strip(), cfg_path.strip(), res_dir.strip(),
                                 out_split=args.split))
        r = results[-1]
        print("  quirk={:.4f} fixed={:.4f} stored={} val={} affected={}".format(
            r['y0_pooled_quirk'], r['y0_pooled_fixed'],
            ('%.4f' % r['y0_pooled_stored']) if r['y0_pooled_stored'] else 'NA',
            ('%.2e' % r['validation_rel_diff']) if r['validation_rel_diff'] is not None else 'NA',
            r['affected_levels']), flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(results, f, indent=1, ensure_ascii=False)
    print("[probe] 写出 {}".format(args.out))


if __name__ == '__main__':
    main()
