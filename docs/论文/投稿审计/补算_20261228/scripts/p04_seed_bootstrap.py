# -*- coding: utf-8 -*-
"""P0-4 种子方差传播的日块 bootstrap(本地,零 GPU,只读 perhour npz)。

目的:主模型 p3_arch_reg(9 km→1 km,V* + 残差 UNet + 纯 L1)的
  - 逐 seed 主指标(AGL 10-500 m 矢量 RMSE,144 h 测试段);
  - seed 均值 / sd;
  - 同时传播"日块重采样方差"与"seed 间方差"的置信区间:
      每次自助抽样 b:抽 6 个日块(有放回)-> 用同一组日块算每个 seed 的
      池化 RMSE 以及 y0 的池化 RMSE(配对,同日块)-> m_b = seed 均值,
      g_b = 1 - m_b / y0_b。CI = {m_b}, {g_b} 的 2.5/97.5 分位。

y0 口径(2026-12-23 勘误,docs/勘误_y0_10m_归一化.md):
  旧 npz 的 acc_y0 是 quirk 口径(u10/v10 误用 σ_u10 反归一化,
  y0 池化 = 1.1161);修正口径 = 1.1544。
  - --y0_mode npz(正式):逐小时 y0 从 perhour npz 的 acc_y0 读,
    前提 npz 是修复后 84 评估产物(y0fix 副本或修复后重评);
    自动在 results/phase3_arch_y0fix/ 优先、results/phase3_arch/ 兜底;
    并校验池化 y0 ≈ 1.1544(若 ≈1.1161 会显式判 quirk 并拒绝出 CI)。
  - --y0_mode fixed_pooled(本地临时,服务器不可达时):y0 取
    results/phase4/y0_quirk_probe.json 的 y0_pooled_fixed(p3_arch_reg)
    = 1.1544(可追溯);逐 seed 增益与均值精确;CI **blocked**
    (quirk acc_y0 的逐时值不能换算成 fixed —— AGL 10 m 层是
    u10 通道与第一模式层的插值混合,误差场不是纯缩放,见勘误 §1)。

用法:python p04_seed_bootstrap.py [--y0_mode npz|fixed_pooled]
                                    [--n_boot 2000] [--seed 0]
产物:../out/p04_seed_bootstrap.json + p04_seed_bootstrap.md
"""
import argparse
import glob
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..', '..'))
RES = os.path.join(ROOT, 'results', 'phase3_arch')
RES_Y0FIX = os.path.join(ROOT, 'results', 'phase3_arch_y0fix')
PROBE = os.path.join(ROOT, 'results', 'phase4', 'y0_quirk_probe.json')
OUT = os.path.abspath(os.path.join(HERE, '..', 'out'))

MAIN = list(range(9))     # TARGET_AGL[0:9] = 10,30,50,70,100,150,200,300,500 m
STRATA_ALL = 0            # STRATA[0] = 'all'
SE2, N_ = 1, 0            # acc 槽位
Y0_QUIRK = 1.1161         # 勘误前 p3_arch 族池化(acc_y0 quirk)
Y0_FIXED = 1.1544         # 勘误后 p3_arch 族池化(probe json)


def pooled_rmse_from_acc(acc_hours, day_idx):
    """acc_hours (T,11,S,6) 取子集小时 -> 主指标层池化矢量 RMSE。"""
    a = acc_hours[day_idx]
    se = a[:, MAIN, STRATA_ALL, SE2].sum()
    n = a[:, MAIN, STRATA_ALL, N_].sum()
    return float(np.sqrt(se / max(n, 1.0)))


def find_npz(tag):
    """y0fix 副本优先(acc_y0 已修正),否则原目录。返回 (path, y0_fixed)。"""
    for d, fixed in ((RES_Y0FIX, True), (RES, False)):
        p = os.path.join(d, f'{tag}_perhour.npz')
        if os.path.isfile(p):
            return p, fixed
    return None, None


def load_tag(tag):
    p, y0_fixed = find_npz(tag)
    if p is None:
        return None
    z = np.load(p)
    hours = [str(h) for h in z['hours']]
    return dict(tag=tag, npz=p, y0_fixed=y0_fixed,
                hours=hours,
                acc_agl=np.asarray(z['acc_agl'], dtype=np.float64),
                acc_y0=np.asarray(z['acc_y0'], dtype=np.float64))


def load_y0_fixed_pooled():
    with open(PROBE) as f:
        for e in json.load(f):
            if e['tag'] == 'p3_arch_reg':
                return float(e['y0_pooled_fixed']), e['y0fix_npz']
    raise SystemExit('probe json 里没有 p3_arch_reg 条目:' + PROBE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--y0_mode', choices=['npz', 'fixed_pooled'],
                    default='npz',
                    help='npz=正式(逐小时 y0,需修复口径 npz);'
                         'fixed_pooled=本地临时(池化 1.1544,CI blocked)')
    ap.add_argument('--n_boot', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--tags', default=None,
                    help='逗号分隔;默认自动发现 p3_arch_reg 与 p3_arch_reg_sN')
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    if args.tags:
        tags = [t.strip() for t in args.tags.split(',') if t.strip()]
    else:
        cands = []
        for d in (RES, RES_Y0FIX):
            for p in glob.glob(os.path.join(d, 'p3_arch_reg*_perhour.npz')):
                m = re.match(r'p3_arch_reg(_s\d+)?_perhour\.npz$',
                             os.path.basename(p))
                if m:
                    cands.append(m.group(0)[:-len('_perhour.npz')])
        tags = sorted(set(cands),
                      key=lambda t: (0 if t == 'p3_arch_reg' else 1, t))
    if not tags:
        raise SystemExit('没有可用的 p3_arch_reg*_perhour.npz')

    seeds = [s for s in (load_tag(t) for t in tags) if s]
    if not seeds:
        raise SystemExit('tags 都没有 npz:{}'.format(tags))
    hours = seeds[0]['hours']
    for s in seeds[1:]:
        assert s['hours'] == hours, '各 seed 的小时轴必须一致(同测试段)'
    days = np.array([h[:10] for h in hours])
    uniq_days = sorted(set(days.tolist()))
    day_of = np.searchsorted(np.array(uniq_days), days)
    n_days = len(uniq_days)

    full_idx = np.arange(len(hours))
    per_seed = {s['tag']: pooled_rmse_from_acc(s['acc_agl'], full_idx)
                for s in seeds}
    y0_npz_full = pooled_rmse_from_acc(seeds[0]['acc_y0'], full_idx)
    y0_npz_is_fixed = seeds[0]['y0_fixed']

    ci_blocked_reason = None
    if args.y0_mode == 'fixed_pooled':
        y0_full, y0_source = load_y0_fixed_pooled()
        y0_source = ('results/phase4/y0_quirk_probe.json '
                     '(p3_arch_reg.y0_pooled_fixed; 勘误后重算) '
                     '服务器侧修正副本 {}'.format(y0_source))
        ci_blocked_reason = (
            'fixed_pooled 模式没有逐小时修正 y0(服务器不可达,'
            'quirk acc_y0 无法换算成 fixed:AGL 10 m 层是 u10 通道与第一'
            '模式层的插值混合,误差场非纯缩放,见 docs/勘误_y0_10m_归一化.md'
            ' §1)。逐 seed 增益为精确点估计;CI 待服务器恢复后 --y0_mode npz。')
    else:
        y0_full = y0_npz_full
        y0_source = seeds[0]['npz']
        if not y0_npz_is_fixed and abs(y0_full - Y0_QUIRK) < 0.02:
            raise SystemExit(
                '[拒绝出数] seed0 的 acc_y0 池化 = {:.4f} ≈ quirk 口径 '
                '{:.4f},不是修复后的 {:.4f} —— npz 是 12-23 勘误'
                '(docs/勘误_y0_10m_归一化.md)前的评估产物。\n'
                '先把修复口径 npz 放入 results/phase3_arch_y0fix/'
                '(seed0/s2,服务器侧已有或由 run_p0_all.sh 重评),\n'
                '或临时用 --y0_mode fixed_pooled(池化 1.1544 点估计,'
                'CI blocked)。'.format(y0_full, Y0_QUIRK, Y0_FIXED))

    gains = {t: 1.0 - v / y0_full for t, v in per_seed.items()}

    vals_arr = np.array(list(per_seed.values()))
    n_seeds = len(seeds)
    seed_mean = float(vals_arr.mean())
    seed_sd = float(vals_arr.std(ddof=1)) if n_seeds > 1 else None

    if ci_blocked_reason:
        rmse_mean_ci = gain_mean_ci = per_seed_ci = None
        m_draws = g_draws = None
    else:
        rng = np.random.default_rng(args.seed)
        m_draws = np.empty(args.n_boot)
        g_draws = np.empty(args.n_boot)
        per_seed_draws = {t: np.empty(args.n_boot) for t in per_seed}
        for b in range(args.n_boot):
            pick = rng.integers(0, n_days, size=n_days)
            day_idx = np.concatenate([np.where(day_of == d)[0]
                                      for d in pick])
            vals = np.array([pooled_rmse_from_acc(s['acc_agl'], day_idx)
                             for s in seeds])
            y0_b = pooled_rmse_from_acc(seeds[0]['acc_y0'], day_idx)
            m_draws[b] = vals.mean()
            g_draws[b] = 1.0 - vals.mean() / y0_b
            for t, v in zip(per_seed, vals):
                per_seed_draws[t][b] = v
        rmse_mean_ci = [float(np.quantile(m_draws, 0.025)),
                        float(np.quantile(m_draws, 0.975))]
        gain_mean_ci = [float(np.quantile(g_draws, 0.025)),
                        float(np.quantile(g_draws, 0.975))]
        per_seed_ci = {t: [float(np.quantile(d, 0.025)),
                           float(np.quantile(d, 0.975))]
                       for t, d in per_seed_draws.items()}

    out = dict(
        tags=tags,
        y0_mode=args.y0_mode,
        y0_rmse=y0_full,
        y0_source=y0_source,
        y0_erratum='docs/勘误_y0_10m_归一化.md(2026-12-23):'
                   'y0 10 m 通道旧口径 quirk=1.1161,修正=1.1544',
        n_seeds=n_seeds,
        n_hours=len(hours),
        days=uniq_days,
        n_boot=args.n_boot if not ci_blocked_reason else None,
        seed=args.seed,
        per_seed_rmse=per_seed,
        per_seed_gain_vs_y0=gains,
        seed_mean_rmse=seed_mean,
        seed_sd_rmse=seed_sd,
        seed_note=('n_seed={}(<5)的临时读数:sd 估计极不稳定,只作方法验证'
                   '与量级参考'.format(n_seeds) if n_seeds < 3 else '正式读数'),
        ci_method=('日块 bootstrap(n_boot={}) x seed 混合:每次抽 6 日块,'
                   '同一日块算各 seed 与 y0(配对,seed 均值的分布同时含'
                   '日块重采样与 seed 间方差'.format(args.n_boot)
                   if not ci_blocked_reason else None),
        ci_blocked_reason=ci_blocked_reason,
        rmse_mean_ci=rmse_mean_ci,
        gain_mean_ci=gain_mean_ci,
        gain_mean_point=float(1.0 - seed_mean / y0_full),
        per_seed_rmse_ci=per_seed_ci,
        sources=[s['npz'] for s in seeds],
    )
    with open(os.path.join(OUT, 'p04_seed_bootstrap.json'), 'w') as f:
        json.dump(out, f, indent=1, ensure_ascii=False)

    lines = ['# P0-4 种子方差传播 bootstrap(主模型 p3_arch_reg)',
             '',
             'y0 口径 = **{}**(mode={};来源:{})。'.format(
                 '修正后(12-23 勘误)' if args.y0_mode == 'fixed_pooled'
                 else '修正后(逐小时,源自修复口径 npz)',
                 args.y0_mode, y0_source),
             'seed 数 = {}({});日块数 = {}。'.format(
                 n_seeds,
                 '临时:服务器训练不可用' if n_seeds < 3 else '正式',
                 n_days),
             '',
             '| seed | 主指标 RMSE | 增益 vs y0(修正口径) |',
             '|---|---|---|']
    for t in per_seed:
        lines.append('| {} | {:.4f} | {:+.1%} |'.format(
            t, per_seed[t], gains[t]))
    lines += [
        '',
        '- y0(插值基线,修正口径)RMSE = **{:.4f}**'.format(y0_full),
        '- seed 均值 RMSE = **{:.4f}**,sd = {}'.format(
            seed_mean, '—' if seed_sd is None else '{:.4f}'.format(seed_sd)),
        '- 增益点估计(seed 均值)**{:+.1%}**'.format(out['gain_mean_point']),
    ]
    if ci_blocked_reason:
        lines += ['', '**CI blocked**:' + ci_blocked_reason]
    else:
        lines += [
            '- 混合 CI(seed 方差纳入):RMSE **[{:.4f}, {:.4f}]**'.format(
                *rmse_mean_ci),
            '- 增益混合 CI **[{:+.1%}, {:+.1%}]**(n_boot={})'.format(
                gain_mean_ci[0], gain_mean_ci[1], args.n_boot),
        ]
    with open(os.path.join(OUT, 'p04_seed_bootstrap.md'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print('写出 out/p04_seed_bootstrap.{json,md}')


if __name__ == '__main__':
    main()
