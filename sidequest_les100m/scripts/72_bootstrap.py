# -*- coding: utf-8 -*-
"""sidequest_les100m · 72 号:配对块 bootstrap(预登记 §3 判据的数字来源)。

口径(预登记冻结):
- 块 = 小时(测试期 25 个整小时块,每块 6 个 10 分钟帧);
- 2000 次重采样,seed 0,小时有放回抽样(配对:三臂同一次抽样的小时多重集);
- g = (y0 − A1)/y0(AGL 10–500 m 矢量 RMSE,stratum=all)的 95% CI;
- Δ = RMSE_A1 − RMSE_A2 的 95% CI;
- 判显著 = CI 不含 0(g 看下界>0;Δ 看上界<0 为 A1 显著更优);
- 附弱/强风分层(stratum weak/strong)的 g 点估计与 CI(通用纪律:分层增益并报)。

自校验:bootstrap 侧池化 RMSE 必须与各臂 summary.json 的 main_rmse_vec 一致(1e-9);
A0 独立评估的 y0 逐帧累加量必须与 A1 run 内 acc_y0 一致(同算子复算交叉印证)。
数字全部写 results/bootstrap.json(报告只允许引用 json 键)。
"""
import argparse
import json
import os
import pathlib
import sys

import numpy as np

SQ_ROOT = pathlib.Path(__file__).resolve().parent.parent
REPO = SQ_ROOT.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "outline"))

from agl_eval_common import STRATA, main_levels_idx  # noqa: E402

MAIN_IDX = main_levels_idx()          # AGL 10..500 m 的 9 层下标
SI_ALL = STRATA.index('all')


def hour_sums(npz_path):
    """perhour.npz -> (hours_str, {stratum: per-hour (se2, n)}),按帧分组成小时块。"""
    d = np.load(npz_path, allow_pickle=False)
    hours = [str(h) for h in d['hours']]
    acc = d['acc_agl']                 # (n_frames, 11 lev, 11 strata, 6)
    keys = sorted(set(h[:13] for h in hours))
    out = {}
    for si, s in enumerate(STRATA):
        se2_f = acc[:, MAIN_IDX, si, 1].sum(axis=1)    # 每帧主层 se2 和
        n_f = acc[:, MAIN_IDX, si, 0].sum(axis=1)      # 每帧主层 n 和
        se2_h = np.zeros(len(keys))
        n_h = np.zeros(len(keys))
        kidx = {k: i for i, k in enumerate(keys)}
        for h, s2, n in zip(hours, se2_f, n_f):
            i = kidx[h[:13]]
            se2_h[i] += s2
            n_h[i] += n
        out[s] = (se2_h, n_h)
    return keys, out, acc


def pooled(se2_h, n_h, sel):
    return float(np.sqrt(se2_h[sel].sum() / max(n_h[sel].sum(), 1.0)))


def main():
    ap = argparse.ArgumentParser(description="les100m 配对块 bootstrap")
    ap.add_argument("--results_dir", default=str(SQ_ROOT / "results"))
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rd = args.results_dir

    keys_y0, y0h, acc_y0_np = hour_sums(os.path.join(rd, "y0_perhour.npz"))
    keys_a1, a1h, acc_a1_np = hour_sums(os.path.join(rd, "a1_perhour.npz"))
    keys_a2, a2h, acc_a2_np = hour_sums(os.path.join(rd, "a2_perhour.npz"))
    assert keys_y0 == keys_a1 == keys_a2, "三臂 hours 不一致,无法配对"
    n_blocks = len(keys_y0)

    # 交叉印证:A0 独立 y0 与 A1 run 内 acc_y0(同算子)逐帧一致
    acc_y0_in_a1 = np.load(os.path.join(rd, "a1_perhour.npz"))['acc_y0']
    dev = float(np.abs(acc_y0_np[:, MAIN_IDX, SI_ALL, 1].sum(axis=1)
                       - acc_y0_in_a1[:, MAIN_IDX, SI_ALL, 1].sum(axis=1)).max())
    assert dev < 1e-6, "A0 独立评估与 A1 run 内 y0 累加量不一致 dev={}".format(dev)

    # 与各臂 summary.json 的 main_rmse_vec 对账(数字同源纪律)
    sums = {}
    for tag, hh in (('y0', y0h), ('a1', a1h), ('a2', a2h)):
        s = json.load(open(os.path.join(rd, "{}_summary.json".format(tag))))
        p = pooled(*hh['all'], np.arange(n_blocks))
        assert abs(p - s['main_rmse_vec']) < 1e-9, (
            "{} 池化 RMSE 与 summary 不一致: {} vs {}".format(tag, p, s['main_rmse_vec']))
        sums[tag] = p
    g0 = (sums['y0'] - sums['a1']) / sums['y0']
    d0 = sums['a1'] - sums['a2']

    rng = np.random.default_rng(args.seed)
    nb = args.n_boot
    draws = {'g': np.empty(nb), 'delta': np.empty(nb),
             'rmse_y0': np.empty(nb), 'rmse_a1': np.empty(nb), 'rmse_a2': np.empty(nb),
             'g_weak': np.empty(nb), 'g_strong': np.empty(nb)}
    for b in range(nb):
        sel = rng.integers(0, n_blocks, size=n_blocks)      # 小时有放回,配对同一多重集
        for name, tag in (('rmse_y0', 'y0'), ('rmse_a1', 'a1'), ('rmse_a2', 'a2')):
            draws[name][b] = pooled(*{'y0': y0h, 'a1': a1h, 'a2': a2h}[tag]['all'], sel)
        draws['g'][b] = (draws['rmse_y0'][b] - draws['rmse_a1'][b]) / draws['rmse_y0'][b]
        draws['delta'][b] = draws['rmse_a1'][b] - draws['rmse_a2'][b]
        rw = pooled(y0h['weak'][0], y0h['weak'][1], sel)
        ra1w = pooled(a1h['weak'][0], a1h['weak'][1], sel)
        draws['g_weak'][b] = (rw - ra1w) / rw if rw > 0 else np.nan
        rs = pooled(y0h['strong'][0], y0h['strong'][1], sel)
        ra1s = pooled(a1h['strong'][0], a1h['strong'][1], sel)
        draws['g_strong'][b] = (rs - ra1s) / rs if rs > 0 else np.nan

    def ci(x):
        return [float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))]

    out = {
        'convention': {
            'block': 'hour', 'n_blocks': n_blocks, 'n_boot': nb, 'seed': args.seed,
            'metric': 'pooled vector RMSE (u/v, AGL 10-500 m, stratum=all, physical m/s)',
            'paired': '三臂同一次小时重采样(同一多重集)',
            'levels': 'MAIN_LEVELS 10/30/50/70/100/150/200/300/500 m',
            'truth_note': 'LES 为模式输出,参考真值为项目自建口径(非观测)',
        },
        'point': {
            'rmse_y0': sums['y0'], 'rmse_a1': sums['a1'], 'rmse_a2': sums['a2'],
            'g_y0_vs_a1': g0, 'delta_a1_minus_a2': d0,
        },
        'ci95': {
            'g_y0_vs_a1': ci(draws['g']),
            'delta_a1_minus_a2': ci(draws['delta']),
            'rmse_y0': ci(draws['rmse_y0']),
            'rmse_a1': ci(draws['rmse_a1']),
            'rmse_a2': ci(draws['rmse_a2']),
        },
        'stratified_g_y0_vs_a1': {
            'weak': {'point': (sums['y0'] and pooled(y0h['weak'][0], y0h['weak'][1],
                                                     np.arange(n_blocks))
                                and 0.0) if False else None},
        },
        'cross_checks': {
            'a0_vs_a1run_y0_se2_max_dev': dev,
            'summary_main_rmse_match': True,
        },
    }
    # 分层 g(weak/strong)点估计 + CI
    gw_pt = ((pooled(y0h['weak'][0], y0h['weak'][1], np.arange(n_blocks))
              - pooled(a1h['weak'][0], a1h['weak'][1], np.arange(n_blocks)))
             / pooled(y0h['weak'][0], y0h['weak'][1], np.arange(n_blocks)))
    gs_pt = ((pooled(y0h['strong'][0], y0h['strong'][1], np.arange(n_blocks))
              - pooled(a1h['strong'][0], a1h['strong'][1], np.arange(n_blocks)))
             / pooled(y0h['strong'][0], y0h['strong'][1], np.arange(n_blocks)))
    out['stratified_g_y0_vs_a1'] = {
        'weak': {'point': float(gw_pt), 'ci95': ci(draws['g_weak'])},
        'strong': {'point': float(gs_pt), 'ci95': ci(draws['g_strong'])},
    }
    # 判显著布尔(预登记 §3:CI 不含 0)
    out['significance'] = {
        'g_ci_excludes_zero': bool(out['ci95']['g_y0_vs_a1'][0] > 0
                                   or out['ci95']['g_y0_vs_a1'][1] < 0),
        'g_ci_lower_gt_0': bool(out['ci95']['g_y0_vs_a1'][0] > 0),
        'delta_ci_excludes_zero': bool(out['ci95']['delta_a1_minus_a2'][0] > 0
                                       or out['ci95']['delta_a1_minus_a2'][1] < 0),
        'a1_significantly_better_than_a2': bool(
            out['ci95']['delta_a1_minus_a2'][1] < 0),
    }

    out_path = os.path.join(rd, "bootstrap.json")
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(json.dumps({'point': out['point'], 'ci95': out['ci95'],
                      'significance': out['significance']}, ensure_ascii=False, indent=1))
    print("写出: {}".format(out_path))


if __name__ == "__main__":
    main()
