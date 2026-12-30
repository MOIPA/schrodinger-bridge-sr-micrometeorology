# -*- coding: utf-8 -*-
"""P0-5 集合平均风速偏差(只读既有 results/phase3_arch 产物,零新评估)。

来源:
  {tag}_summary.json -> speed_bias_all_per_level(11 层;11 层均值口径的逐层值)
  {tag}_perhour.npz -> acc_agl(T, 11, 11, 6) 的 [:, :9, 0, 3] / [:, :9, 0, 0]
  这里把 9 个主指标层和格点池化为一个平均风速偏差
      bias = Σ_hours Σ_mainlevels Σ_cells (|pred|-|true|) / Σ n_cells。
  区间为 24 h 移动块 bootstrap(2000 次,seed=0;与 agl_eval_common.paired_delta_ci
  的抽块方式相同:有放回抽 6 个 24 h 起点,环绕取满 144 h)。

写法:
  python p05_speed_bias.py
输出:
  ../out/p05_speed_bias.json + p05_speed_bias.md
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..', '..'))
RES = os.path.join(ROOT, 'results', 'phase3_arch')
OUT = os.path.abspath(os.path.join(HERE, '..', 'out'))

MODELS = [
    ('EDM 两步', 'p3_arch_edm'),
    ('SwinIR', 'p3_arch_swin'),
    ('SI(p2 基座)', 'p2_l1r2_lr2e4_ens16'),
    ('UNet-small', 'p3_arch_unet_small'),
]
N_MAIN = 9
BLOCK = 24
N_BOOT = 2000
SEED = 0


def block_ratio_ci(num, den, block=BLOCK, n_boot=N_BOOT, seed=SEED):
    """24 h 有放回块 bootstrap 的 ratio(mean bias) CI,复刻项目既有抽块方式。"""
    T = len(num)
    n_blocks = int(np.ceil(T / float(block)))
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        starts = rng.integers(0, T, size=n_blocks)
        idx = np.concatenate([(np.arange(s, s + block) % T) for s in starts])[:T]
        vals[b] = num[idx].sum() / max(den[idx].sum(), 1.0)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main():
    out = {}
    for label, tag in MODELS:
        summ = json.load(open(os.path.join(RES, f'{tag}_summary.json')))
        bias_l = np.asarray(summ['speed_bias_all_per_level'], dtype=np.float64)
        z = np.load(os.path.join(RES, f'{tag}_perhour.npz'))
        a = np.asarray(z['acc_agl'], dtype=np.float64)[:, :N_MAIN, 0, :]
        num = a[:, :, 3].sum(axis=1)       # Σ(dspeed) over main levels & cells
        den = a[:, :, 0].sum(axis=1)       # Σ n
        value = float(num.sum() / den.sum())
        lo, hi = block_ratio_ci(num, den)
        out[tag] = dict(display=label, n_hours=int(len(num)),
                        main_levels=N_MAIN, block_hours=BLOCK, n_boot=N_BOOT,
                        seed=SEED, bias_pooled_mps=value,
                        ci95_block_boot=[lo, hi],
                        bias_per_level_mps=bias_l.tolist(),
                        n_positive_levels_main=int((bias_l[:N_MAIN] > 0).sum()),
                        convention=('average speed bias = |pred|-|true|; '
                                    'positive = ensemble wind speed too fast; '
                                    'pool over 144 h, main 9 AGL levels, cells.'))
        print('{:12s} {:+.4f}  CI [{:+.4f},{:+.4f}]  +levels {}/9'.format(
            label, value, lo, hi, int((bias_l[:N_MAIN] > 0).sum())))

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, 'p05_speed_bias.json'), 'w') as f:
        json.dump(out, f, indent=1, ensure_ascii=False)

    lines = ['# P0-5 集合平均风速偏差(本地重算,零 GPU)', '',
             '主指标 9 层(AGL 10–500 m)、144 h 内部探索性验证段、全部格点池化。'
             '偏差 = 集合平均风速 − 真值风速(m/s);正 = 风速偏快。',
             '区间:24 h 移动块 bootstrap,2000 次,seed=0。', '',
             '| 集合 | 平均风速偏差 (m/s) | 95% CI | 9 层中为正 |',
             '|---|---|---|---|']
    for tag, r in out.items():
        lines.append('| {} | {:+.3f} | [{:+.3f},{:+.3f}] | {}/9 |'.format(
            r['display'], r['bias_pooled_mps'], r['ci95_block_boot'][0],
            r['ci95_block_boot'][1], r['n_positive_levels_main']))
    lines += ['', '逐层值可由同名 json 的 `bias_per_level_mps` 读取,原始字段源自 '
              '`results/phase3_arch/{tag}_summary.json → speed_bias_all_per_level`。']
    with open(os.path.join(OUT, 'p05_speed_bias.md'), 'w') as f:
        f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
