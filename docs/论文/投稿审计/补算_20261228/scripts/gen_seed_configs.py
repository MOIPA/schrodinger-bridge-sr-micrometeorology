# -*- coding: utf-8 -*-
"""P0-1 种子配置生成器:从 p3_arch_reg 基座派生 s3/s4/s5(仅改 train.seed)。

与 s2 的派生方式完全一致(diff 只在 train.seed 与注释),保证
"固定最终配置,只改 seed"的红线:架构/数据/输入组/损失/epochs/早停逐键相同。

已有:p3_arch_reg(seed 78269)、p3_arch_reg_s2(78270)。
新增:p3_arch_reg_s3(78271)、s4(78272)、s5(78273)。

用法:python gen_seed_configs.py [--dry]
产物:configs/深圳/phase3_arch/config_wind_canvas_p3_arch_reg_s{3,4,5}.yml
"""
import argparse
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..', '..'))
BASE = os.path.join(ROOT, 'configs', '深圳', 'phase3_arch',
                    'config_wind_canvas_p3_arch_reg.yml')
SEEDS = {'s3': 78271, 's4': 78272, 's5': 78273}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry', action='store_true')
    args = ap.parse_args()
    with open(BASE) as f:
        text = f.read()
    for suffix, seed in SEEDS.items():
        tag = 'p3_arch_reg_{}'.format(suffix)
        out = text.replace(
            '# p3_arch_reg — 阶段 3 架构对比(由 83_gen_arch_configs.py 派生)',
            '# {} — P0-1 多种子重复(审计补算;由 gen_seed_configs.py 从基座派生)'.format(tag), 1)
        out = out.replace('  seed: 78269', '  seed: {}'.format(seed), 1)
        assert 'seed: {}'.format(seed) in out
        dst = os.path.join(os.path.dirname(BASE),
                           'config_wind_canvas_{}.yml'.format(tag))
        if args.dry:
            print('[DRY] 将写 {} (train.seed={})'.format(dst, seed))
            continue
        with open(dst, 'w') as f:
            f.write(out)
        print('写出 {} (train.seed={})'.format(dst, seed))
    print('注意:训练脚本 scripts/train_regression_model.py;'
          '评估 84_ensemble_eval.py --mode reg(与 s2 同口径)。')


if __name__ == '__main__':
    main()
