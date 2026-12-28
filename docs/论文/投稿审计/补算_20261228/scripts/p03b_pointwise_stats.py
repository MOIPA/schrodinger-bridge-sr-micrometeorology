# -*- coding: utf-8 -*-
"""P0-3b 逐点概率统计(服务器,GPU):重放 16 成员采样 -> PIT / 分位覆盖率 /
逐小时 CRPS(供日块 bootstrap CI)。

为什么需要它:既有 ensemble.json 只有池化秩直方图与池化 CRPS;
  - 连续视角的 PIT 直方图、
  - 等尾 95% 预测区间的覆盖率(成员分位数,插值),
  - 逐小时 CRPS(才能算块 bootstrap CI),
都要逐点成员重采样。本脚本复用 84_ensemble_eval.py 的全部口径
(pad16 -> 采样 N 次 -> 裁回 -> split_denorm -> destagger -> agl_fields,
主指标层 AGL 10-500 m 前 9 层,144 h 测试段),只换累加器。

与 84 的交叉校验:本脚本的 17 箱秩直方图应与既有
{tag}_ensemble.json 的 rank_hist_main_pooled 逐箱一致(同采样种子时)。

用法(仓库根目录,torch 环境):
  python docs/论文/投稿审计/补算_20261228/scripts/p03b_pointwise_stats.py \
      --mode two_step --tags p3_arch_edm --edm_tags p3_arch_edm \
      --out_dir docs/论文/投稿审计/补算_20261228/out --device cuda:0
  python ... --mode si --tags p3_arch_swin,p2_l1r2_lr2e4,p3_arch_unet_small ...

产物:{out_dir}/p03b_pointwise_{tag}.json
"""
import argparse
import importlib.util
import json
import os
import re
import sys
from datetime import datetime

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'outline'))
sys.path.insert(0, ROOT)

from agl_eval_common import TARGET_AGL, main_levels_idx  # noqa: E402

MAIN = main_levels_idx()
N_ENS = 16
PIT_BINS = 20

_p = os.path.join(ROOT, 'scripts', 'outline', '84_ensemble_eval.py')
_spec = importlib.util.spec_from_file_location('ev84', _p)
ev84 = importlib.util.module_from_spec(_spec)
_argv = list(sys.argv)
sys.argv = [sys.argv[0]]
_spec.loader.exec_module(ev84)
sys.argv = _argv


def analyze_tag(tag, mode, edm_tag, n_ens, device, split, out_dir, seed,
                cfg_root, weights, n_boot):
    cfg_path, ck_path = ev84.tag_paths(tag, cfg_root)
    if mode == 'two_step':
        if not edm_tag:
            raise SystemExit('two_step 需要 --edm_tags')
        _, ck_path = ev84.tag_paths(edm_tag, cfg_root)
        if not os.path.isfile(cfg_path):
            cfg_path = ev84.tag_paths(edm_tag, cfg_root)[0]
    config = ev84.load_dataset_config(cfg_path)
    ev84.set_seeds(config.train.seed)
    loader = ev84.build_loader(config, split)
    static_ctx = ev84.build_static_ctx(config, device)
    predictor = ev84.build_predictor(mode, config, device, ck_path, weights,
                                     n_ens, seed, cfg_path=cfg_path)
    EV90 = ev84.ev90()
    statics = static_ctx['statics']
    tables = static_ctx['tables']
    sigma = static_ctx['sigma']
    ds = loader.dataset
    canvas_shape = getattr(statics, 'canvas_shape', (100, 121))
    Hc, Wc = int(canvas_shape[0]), int(canvas_shape[1])
    mass_shape = (Hc - 1, Wc - 1)
    levels = list(config.data.target_levels)
    n_lev = len(TARGET_AGL)
    _stamp = re.compile(r'_(\d{8}T\d{6})\.npz$')

    hours = []
    rank_hist = np.zeros((n_lev, N_ENS + 1), dtype=np.int64)
    pit_hist = np.zeros((n_lev, PIT_BINS), dtype=np.int64)
    cov = {k: np.zeros((n_lev,), dtype=np.int64)
           for k in ('n', 'in', 'below', 'above', 'in_minmax')}
    crps_hours = []
    cursor = 0
    import torch
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            x = batch['x'].to(device)
            y = batch['y']
            y0 = batch['y0'].to(device)
            samples = predictor(bi, EV90.pad16(y0), EV90.pad16(x))
            samples = samples[:, :, :, :Hc, :Wc].detach().cpu().float().numpy()
            n_s = samples.shape[0]
            if n_s != n_ens:
                raise RuntimeError('样本数 {} != {}'.format(n_s, n_ens))
            for k in range(samples.shape[1]):
                stamp = _stamp.search(os.path.basename(
                    ds.ps[cursor + k])).group(1)
                # 真值风速(AGL 物理空间);destagger_canvas/agl_fields 是
                # 84 命名空间从 agl_eval_common 导入的名字(与 evaluate 同链)
                u, v, w, u10, v10 = EV90.split_denorm(y[k], levels, sigma)
                m = ev84.destagger_canvas(u.numpy(), v.numpy(), w.numpy(),
                                          u10.numpy(), v10.numpy(),
                                          mass_shape=mass_shape)
                tu, tv = ev84.agl_fields(m[0], m[1], m[2], m[3], m[4],
                                         tables)[:2]
                sp_true = np.sqrt(tu ** 2 + tv ** 2)          # (11,99,120)
                su = np.empty((n_s,) + sp_true.shape, dtype=np.float64)
                sv = np.empty_like(su)
                for i in range(n_s):
                    t = torch.from_numpy(samples[i, k])
                    u, v, w, u10, v10 = EV90.split_denorm(t, levels, sigma)
                    m = ev84.destagger_canvas(u.numpy(), v.numpy(), w.numpy(),
                                              u10.numpy(), v10.numpy(),
                                              mass_shape=mass_shape)
                    au, av = ev84.agl_fields(m[0], m[1], m[2], m[3], m[4],
                                             tables)[:2]
                    su[i], sv[i] = au, av
                sp_s = np.sqrt(su ** 2 + sv ** 2)            # (N,11,99,120)
                # 秩 + PIT(秩用 84 的 rank_histogram 口径,可与旧
                # {tag}_ensemble.json 的 rank_hist_main_pooled 逐箱交叉校验)
                rk = ev84.rank_of_truth(sp_s, sp_true)        # (11,99,120)
                rh = ev84.rank_histogram(rk, n_ens, n_lev)    # (11,17)
                rank_hist += rh.astype(np.int64)
                pit = (rk + 0.5) / (N_ENS + 1.0)
                for l in range(n_lev):
                    pit_hist[l] += np.histogram(
                        pit[l], bins=PIT_BINS, range=(0.0, 1.0))[0]
                # 等尾 95% 区间(成员分位,线性插值)
                lo = np.quantile(sp_s, 0.025, axis=0)
                hi = np.quantile(sp_s, 0.975, axis=0)
                smn = sp_s.min(axis=0)
                smx = sp_s.max(axis=0)
                for l in range(n_lev):
                    t_, lo_, hi_ = sp_true[l], lo[l], hi[l]
                    cov['n'][l] += t_.size
                    cov['in'][l] += int(((t_ >= lo_) & (t_ <= hi_)).sum())
                    cov['below'][l] += int((t_ < lo_).sum())
                    cov['above'][l] += int((t_ > hi_).sum())
                    cov['in_minmax'][l] += int(((t_ >= smn[l]) &
                                                (t_ <= smx[l])).sum())
                # 逐小时 CRPS(逐层像素均值)
                crps_hours.append(ev84.crps_sample(sp_s, sp_true)
                                  .mean(axis=(1, 2)))
                hours.append(datetime.strptime(stamp, '%Y%m%dT%H%M%S')
                             .strftime('%Y-%m-%dT%H:%M:%S'))
            cursor += samples.shape[1]
            if cursor % 24 < samples.shape[1]:
                print('  ... {} 帧'.format(cursor), flush=True)

    rh_main = rank_hist[MAIN].sum(axis=0)
    n_main = float(rh_main.sum())
    mean_rank = float((rh_main * np.arange(N_ENS + 1)).sum() / n_main)
    pit_main = pit_hist[MAIN].sum(axis=0)
    cov_main = {k: int(cov[k][MAIN].sum()) for k in cov}
    crps_h = np.stack(crps_hours)                            # (T,11)
    crps_main = float(crps_h[:, MAIN].mean())

    # 日块 bootstrap:CRPS 主层均值 + 覆盖率
    days = np.array([h[:10] for h in hours])
    uniq = sorted(set(days.tolist()))
    day_of = np.searchsorted(np.array(uniq), days)
    rng = np.random.default_rng(0)
    c_draws = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), size=len(uniq))
        idx = np.concatenate([np.where(day_of == d)[0] for d in pick])
        c_draws.append(crps_h[idx][:, MAIN].mean())
    # 覆盖率的 CI 用二项正态近似:每小时 n≈1.07e7、总数 ~1e7,
    # 逐小时聚类的修正远小于该精度,无需块重采样
    p = cov_main['in'] / cov_main['n']
    se = np.sqrt(p * (1 - p) / cov_main['n'])
    out = dict(
        tag=tag, mode=mode, n_ensemble=n_ens, split=split,
        n_hours=len(hours), seed=seed,
        rank=dict(basis='0-based(样本中严格小于真值的个数+0.5x并列)',
                  hist_main=rh_main.tolist(), mean_main=mean_rank,
                  expected_mean=N_ENS / 2.0,
                  cross_check_note='应与既有 {0}_ensemble.json 的 '
                                   'rank_hist_main_pooled 一致(同采样种子 '
                                   '且 predictor 确定性一致时)'.format(tag)),
        pit=dict(definition='(rank+0.5)/(N+1),均匀则平',
                 bins=PIT_BINS, hist_main=pit_main.tolist(),
                 freq_main=(pit_main / pit_main.sum()).tolist()),
        coverage=dict(
            interval='等尾 95% 预测区间(成员经验分位数 2.5%/97.5%,线性插值)',
            n=cov_main['n'], in_interval=cov_main['in'],
            below=cov_main['below'], above=cov_main['above'],
            rate=p,
            ci_normal_approx=[p - 1.96 * se, p + 1.96 * se],
            ci_note='正态近似(n≈{:.3g};逐小时聚类效应远小于该精度)'.format(
                cov_main['n']),
            minmax=dict(in_interval=cov_main['in_minmax'],
                        rate=cov_main['in_minmax'] / cov_main['n'],
                        nominal=N_ENS / (N_ENS + 1))),
        crps=dict(fair='Hersbach 2000,风速,逐层像素均值后主层均值',
                  perhour_main=crps_h[:, MAIN].mean(axis=1).tolist(),
                  perhour_shape=[crps_h.shape[0], len(MAIN)],
                  crps_speed_main=crps_main,
                  dayblock_boot_ci=[float(np.quantile(c_draws, 0.025)),
                                    float(np.quantile(c_draws, 0.975))],
                  n_boot=n_boot),
        hours=hours,
        config_path=cfg_path, checkpoint=ck_path,
    )
    os.makedirs(out_dir, exist_ok=True)
    dst = os.path.join(out_dir, 'p03b_pointwise_{}.json'.format(tag))
    with open(dst, 'w') as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print('写出 {} (mean_rank={:.2f}, cov={:.2%}, crps={:.4f})'.format(
        dst, mean_rank, p, crps_main))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=['si', 'two_step'])
    ap.add_argument('--tags', required=True)
    ap.add_argument('--edm_tags', default=None)
    ap.add_argument('--n_ensemble', type=int, default=16)
    ap.add_argument('--out_dir', default=os.path.join(HERE, '..', 'out'))
    ap.add_argument('--split', default='test')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--weights', default='model')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--cfg_root', default='configs/深圳')
    ap.add_argument('--n_boot', type=int, default=2000)
    args = ap.parse_args()
    tags = [t.strip() for t in args.tags.split(',') if t.strip()]
    edm_tags = [t.strip() for t in (args.edm_tags or '').split(',')
                if t.strip()]
    for ti, tag in enumerate(tags):
        analyze_tag(tag, args.mode,
                    edm_tags[ti] if ti < len(edm_tags) else None,
                    args.n_ensemble, args.device, args.split,
                    os.path.abspath(args.out_dir), args.seed,
                    args.cfg_root, args.weights, args.n_boot)


if __name__ == '__main__':
    main()
