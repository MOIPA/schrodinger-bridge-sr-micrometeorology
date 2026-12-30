# -*- coding: utf-8 -*-
"""P0-3 概率评估重算(本地,零 GPU):只读 results/phase3_arch 的既有产物。

对 4 个集合臂(EDM 两步 / SwinIR / SI(p2 基座) / UNet-small)重算:
  1. 0-based 秩统计(真值在 N=16 个样本中的秩;理想均值 N/2 = 8.00);
  2. 秩直方图 / 离散 PIT(秩/N)主指标层(10-500 m,9 层)池化;
  3. 全成员区间覆盖率:min-max 区间,名义覆盖率 (N−1)/(N+1) = 15/17 = 88.24%;
  4. spread/RMSE(逐层,主指标层)与 spread-skill(四分位分组,pool);
  5. 首末箱超额(不对称诊断:欠散应两尾对称超标,单尾超标=分布偏移);
  6. CRPS(fair,Hersbach 2000)主指标层(从 ensemble.json 原样引用,逐小时
     累加量不在本地 npz 中,CI 需服务器重采样,见 REPORT 阻塞节)。

数据源(全部本地、只读):
  results/phase3_arch/{tag}_ensemble.json   rank_hist_per_level(11,17)/
                                            rank_hist_main_pooled(17)/
                                            spread_vec_per_level(11)/
                                            crps_speed_per_level(11)
  results/phase3_arch/{tag}_summary.json    rmse_vec_all_per_level(11)
  results/phase3_arch/{tag}_perhour.npz     acc_ss(T,4,3)/acc_spread_vec(T,11)/
                                            acc_agl(T,11,S,6)/hours(T)
口径:0-based 秩 = 样本中严格小于真值的个数(+0.5x并列),箱 0..16;
      主指标层 = TARGET_AGL 前 9 层(10..500 m);测试段 144 h。

用法:python p03_prob_recheck.py [--n_boot 2000]
产物:../out/p03_prob_recheck.json + p03_prob_recheck.md(表)
"""
import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..', '..'))
RES = os.path.join(ROOT, 'results', 'phase3_arch')
OUT = os.path.abspath(os.path.join(HERE, '..', 'out'))

MODELS = [
    # (显示名, tag, 备注)
    ('EDM 两步', 'p3_arch_edm', 'two_step:回归网 + EDM Heun 采样 N=16'),
    ('SwinIR', 'p3_arch_swin', 'si 框架采样 N=16'),
    ('SI(p2 基座)', 'p2_l1r2_lr2e4_ens16', 'si 框架采样 N=16(out_suffix=_ens16)'),
    ('UNet-small', 'p3_arch_unet_small', 'si 框架采样 N=16'),
]
N_ENS = 16
MAIN = list(range(9))          # TARGET_AGL[0:9] = 10,30,...,500 m
SLOTS = dict(n=0, se2=1, se1=2, dspeed=3, dir_abs=4, we2=5)
STRATA_ALL = 0                 # STRATA[0] = 'all'


def _pooled_hour_rmse_vec(acc_agl):
    """逐小时主指标层矢量 RMSE:acc_agl (T,11,S,6) -> (T,)。"""
    se = acc_agl[:, MAIN, STRATA_ALL, SLOTS['se2']]
    n = acc_agl[:, MAIN, STRATA_ALL, SLOTS['n']]
    return np.sqrt(se.sum(axis=1) / np.maximum(n.sum(axis=1), 1.0))


def _spearman(x, y):
    """Spearman 秩相关(无 scipy;并列取平均秩的简化:直接 argsort 名次)。"""
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    rx -= rx.mean()
    ry -= ry.mean()
    den = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / den) if den > 0 else float('nan')


def analyze(tag):
    ens = json.load(open(os.path.join(RES, f'{tag}_ensemble.json')))
    summ = json.load(open(os.path.join(RES, f'{tag}_summary.json')))
    npz = np.load(os.path.join(RES, f'{tag}_perhour.npz'))

    rh_main = np.asarray(ens['rank_hist_main_pooled'], dtype=np.float64)
    total = rh_main.sum()
    bins = np.arange(N_ENS + 1, dtype=np.float64)
    mean_rank = float((rh_main * bins).sum() / total)
    sd_rank = float(np.sqrt(((bins - mean_rank) ** 2 * rh_main).sum() / total))
    exp_bin = total / (N_ENS + 1)
    dev = rh_main / exp_bin - 1.0                       # 每箱相对超额
    cov_full = 1.0 - (rh_main[0] + rh_main[-1]) / total  # min-max 区间覆盖
    cov_nominal = (N_ENS - 1) / (N_ENS + 1)   # 2026-12-28: 16/17 是单侧越界概率,双侧全区间应是 15/17
    chi2 = float(((rh_main - exp_bin) ** 2 / exp_bin).sum())
    # 不对称指数:两尾超额之比(欠散 -> 两尾同号且量级相近)
    tail_lo = float(dev[0])
    tail_hi = float(dev[-1])
    asym = (rh_main[0] - rh_main[-1]) / max(rh_main[0] + rh_main[-1], 1.0)

    # 离散 PIT:秩 / N -> 0..1,17 箱(与秩直方图同物,给 PIT 视角)
    pit_bins = (bins + 0.0) / N_ENS
    pit_freq = (rh_main / total).tolist()

    # spread / RMSE 逐层(主指标层)
    # spread_vec_per_level 是"逐小时像素和"的跨小时均值(sum over (99,120));
    # 除以该层每小时格点数(= acc_agl[:,l,'all','n'] 的逐小时均值)才得到
    # 逐格点平均 spread,与 rmse_vec_all_per_level(逐格点)同单位可比。
    acc_agl = np.asarray(npz['acc_agl'], dtype=np.float64)
    spread_l = np.asarray(ens['spread_vec_per_level'], dtype=np.float64)
    n_cells_l = acc_agl[:, :, STRATA_ALL, SLOTS['n']].mean(axis=0)   # (11,)
    rmse_l = np.asarray(summ['rmse_vec_all_per_level'], dtype=np.float64)
    ratio_l = spread_l / np.maximum(n_cells_l, 1e-12) / np.maximum(rmse_l, 1e-12)

    # spread-skill:池化 acc_ss (T,4,3) -> (4,3)
    ss = np.asarray(npz['acc_ss'], dtype=np.float64).sum(axis=0)
    ss_bins = [dict(name=['0-25%', '25-50%', '50-75%', '75-100%'][b],
                    n=float(ss[b, 0]),
                    rmse=float(np.sqrt(ss[b, 1] / max(ss[b, 0], 1.0))),
                    spread=float(ss[b, 2] / max(ss[b, 0], 1.0)))
               for b in range(4)]
    # 逐小时:主层平均 spread vs 集合均值主层 RMSE 的 Spearman
    spread_h = np.asarray(npz['acc_spread_vec'], dtype=np.float64)[:, MAIN].mean(axis=1)
    rmse_h = _pooled_hour_rmse_vec(np.asarray(npz['acc_agl'], dtype=np.float64))
    rho = _spearman(spread_h, rmse_h)

    crps_l = np.asarray(ens['crps_speed_per_level'], dtype=np.float64)

    return dict(
        tag=tag,
        n_ensemble=N_ENS,
        n_hours=int(ens['n_hours']),
        main_levels_m=list(MAIN),
        rank=dict(
            basis='0-based:样本中严格小于真值的个数(+0.5x并列)',
            bins=N_ENS + 1,
            total_counts=float(total),
            mean=mean_rank,
            expected_mean=N_ENS / 2.0,
            sd=sd_rank,
            expected_sd=float(np.sqrt(N_ENS * (N_ENS + 2) / 12.0)),
            chi2_stat=chi2,
            chi2_df=N_ENS,
            chi2_note='均匀性卡方( df=16;计数 n≈%.1fM,任何现实偏差都会显著,'
                      '判形状看逐箱相对超额 dev)' % (total / 1e6),
            hist=rh_main.tolist(),
            dev_per_bin=[float(d) for d in dev],
            tail_lo_excess=tail_lo,
            tail_hi_excess=tail_hi,
            asym_index=asym,
            asym_note='(首箱-末箱)/(首箱+末箱);欠散->两尾同号对称,'
                      '单尾超标->分布偏移/有偏',
        ),
        coverage=dict(
            interval='成员 min-max 全区间',
            empirical=float(cov_full),
            nominal=float(cov_nominal),
            note='名义覆盖 = (N−1)/(N+1) = 15/17 = 88.24%(等价分位区间 '
                 '2.5/97.5% 需逐点成员重采样,服务器)'),
        pit=dict(
            definition='离散 PIT = 秩 / N(0..1,17 箱)',
            bin_edges=pit_bins.tolist(),
            freq=pit_freq,
            note='与秩直方图同一统计量;连续 PIT 曲线需逐点成员,见阻塞节'),
        spread_over_rmse=dict(
            per_level=[float(r) for r in ratio_l],
            main_mean=float(ratio_l[MAIN].mean()),
            main_min=float(ratio_l[MAIN].min()),
            main_max=float(ratio_l[MAIN].max()),
            per_level_note='spread_vec_per_level / n_cells_level(逐小时格点数均值)'
                           ' / rmse_vec_all_per_level;spread 原键是像素和,须除格点数'),
        spread_skill=dict(
            bins=ss_bins,
            spearman_hourly=rho,
            note='池化自 perhour.npz 的 acc_ss(T,4,3);'
                 'Spearman 为逐小时(主层平均 spread, 集合均值主层 RMSE)'),
        crps=dict(
            speed_main=float(ens['crps_speed_main']),
            per_level=crps_l.tolist(),
            main_mean=float(crps_l[MAIN].mean()),
            note='fair 估计(Hersbach 2000),ensemble.json 原值引用;'
                 '逐小时值未存本地,CI 需服务器重采样'),
        main_rmse_vec=float(summ['main_rmse_vec']),
        sources=dict(
            ensemble_json=f'results/phase3_arch/{tag}_ensemble.json',
            summary_json=f'results/phase3_arch/{tag}_summary.json',
            perhour_npz=f'results/phase3_arch/{tag}_perhour.npz',
        ),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_boot', type=int, default=2000,
                    help='覆盖率/均值秩的自助 CI 次数(逐箱计数上做重采样)')
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(0)

    results = {}
    for name, tag, note in MODELS:
        r = analyze(tag)
        r['display'] = name
        r['mode_note'] = note
        # 逐箱计数的 bootstrap:均匀多项式重采样 -> 均值秩/覆盖率的 CI
        rh = np.asarray(r['rank']['hist'])
        total = rh.sum()
        p = rh / total
        draws = rng.multinomial(int(total), p, size=args.n_boot).astype(np.float64)
        bins = np.arange(N_ENS + 1, dtype=np.float64)
        mr = (draws * bins).sum(axis=1) / total
        cov = 1.0 - (draws[:, 0] + draws[:, -1]) / total
        r['rank']['mean_ci_boot'] = [float(np.quantile(mr, 0.025)),
                                     float(np.quantile(mr, 0.975))]
        r['coverage']['ci_boot'] = [float(np.quantile(cov, 0.025)),
                                    float(np.quantile(cov, 0.975))]
        r['rank']['boot_note'] = (
            'n_boot=%d,多项式重采样固定经验频率 -> 只反映有限样本,'
            '不反映集合质量' % args.n_boot)
        results[tag] = r

    # ---- 人类可读 md ----
    lines = ['# P0-3 概率评估重算(本地,零 GPU)',
             '',
             '数据源:results/phase3_arch/ 四个集合臂的 ensemble.json /'
             ' summary.json / perhour.npz(144 h 测试段,N=16)。',
             '秩口径:0-based(理想均值 8.00);主指标层 = AGL 10-500 m 前 9 层。',
             '',
             '## 主表(主指标层池化)',
             '',
             '| 模型 | 平均秩(理想 8.00) | 全成员区间覆盖(名义 88.24%) |'
             ' 首箱超额 | 末箱超额 | spread/RMSE(9 层) | 逐时 Spearman |'
             ' CRPS 主层 |',
             '|---|---|---|---|---|---|---|---|']
    for tag, r in results.items():
        lines.append(
            '| {} | {:.2f} | {:.2%} | {:+.0%} | {:+.0%} | {:.2f}-{:.2f}'
            ' (均值 {:.2f}) | {:.2f} | {:.4f} |'.format(
                r['display'], r['rank']['mean'],
                r['coverage']['empirical'],
                r['rank']['tail_lo_excess'], r['rank']['tail_hi_excess'],
                r['spread_over_rmse']['main_min'],
                r['spread_over_rmse']['main_max'],
                r['spread_over_rmse']['main_mean'],
                r['spread_skill']['spearman_hourly'],
                r['crps']['speed_main']))
    lines += ['', '## 每箱相对超额(dev = 观测/期望 - 1,主指标层池化)', '',
              '| 秩箱 | ' + ' | '.join(r['display'] for r in results.values())
              + ' |', '|---|' + '---|' * len(results)]
    for b in range(N_ENS + 1):
        lines.append('| {} | '.format(b) + ' | '.join(
            '{:+.1%}'.format(d) for d in
            [results[t]['rank']['dev_per_bin'][b] for t in results]) + ' |')
    lines += ['', '## spread-skill 四分位组(池化)', '',
              '| 模型 | 组 | spread 均值 | 集合均值 RMSE | n |', '|---|---|---|---|---|']
    for tag, r in results.items():
        for b in r['spread_skill']['bins']:
            lines.append('| {} | {} | {:.3f} | {:.3f} | {:.3g} |'.format(
                r['display'], b['name'], b['spread'], b['rmse'], b['n']))
    lines += ['', '## 判读要点(自动汇总,写进 REPORT 的部分见 REPORT.md)', '']
    for tag, r in results.items():
        lo, hi = r['rank']['tail_lo_excess'], r['rank']['tail_hi_excess']
        both = (lo > 0.05) and (hi > 0.05)
        verdict = ('两尾均超额(spread 不足为主)' if both else
                   ('不对称:首箱 {} / 末箱 {} -> 分布有偏(低侧覆盖不足为主)'
                    .format('{:+.0%}'.format(lo), '{:+.0%}'.format(hi))))
        lines.append('- **{}**:平均秩 {:.2f};覆盖 {:.2%};{}'.format(
            r['display'], r['rank']['mean'], r['coverage']['empirical'], verdict))
    md = '\n'.join(lines) + '\n'
    with open(os.path.join(OUT, 'p03_prob_recheck.md'), 'w') as f:
        f.write(md)
    with open(os.path.join(OUT, 'p03_prob_recheck.json'), 'w') as f:
        json.dump(results, f, indent=1, ensure_ascii=False)
    print(md)
    print('写出 out/p03_prob_recheck.{json,md}')


if __name__ == '__main__':
    main()
