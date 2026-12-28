# -*- coding: utf-8 -*-
"""P0-4b 四折 CV σ 泄漏量化(服务器,CPU,登录节点可跑)。

审稿指出:四折 CV 的 normalize_config.json 沿用基座(22 天 train)统计,
对每折的留出日存在信息泄漏(阶段4e 报告 §5.1 自认)。本脚本**量化**该泄漏:

  对每折 cvN:
    1. 读 prepare_npz_outline_static_d01_cvN/split.json 的 train 天;
    2. 从 prepare_npz_outline_fine/f_myj_*.npz 与
       prepare_npz_outline_coarse_d01/c_myj_*.npz(实际 coarse 目录从该折
       配置 yml 里解析)重算 fine u/v/w 与 coarse u/v 的逐层 σ
       (规则与 40_stats.py 相同:u/v 共用 σ_k = sqrt(mean(u²+v²)/2));
    3. 与该折目录中 normalize_config.json 的 σ 逐层比,报相对偏差。

判读(写进 REPORT):
  max |Δσ/σ| < 1% -> 泄漏数值上可忽略,重训优先级降低,论文如实披露即可;
  1%-3% -> 边缘,建议补一折重训验证方向;
  > 3%  -> 必须重训四折。

不重训任何模型;只读 npz 与 json。

用法(仓库根目录):
  python docs/论文/投稿审计/补算_20261228/scripts/p0_cv_sigma_quantify.py \
      --out_dir docs/论文/投稿审计/补算_20261228/out
产物:{out_dir}/p0_cv_sigma_quantify.json + .md
"""
import argparse
import glob
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..', '..'))
SCHEME = 'myj'
FOLDS = ['cv1', 'cv2', 'cv3', 'cv4']


def hour_key(s):
    """任意 stamp/split 小时串 -> 'YYYYMMDDTHH'(40_stats 同口径,容忍 ISO)。"""
    d = re.sub(r'\D', '', str(s))
    return d[:8] + 'T' + d[8:10]


class Acc(object):
    """与 40_stats.Acc 同构:逐层 sum/sumsq/count(w 用 mean 减除,u/v 用 q/n)。"""

    def __init__(self, nlev):
        self.s = np.zeros(nlev)
        self.q = np.zeros(nlev)
        self.n = 0.0

    def add(self, arr):
        a = np.asarray(arr, dtype=np.float64)
        flat = a.reshape(a.shape[0], -1) if a.ndim > 2 else a.reshape(1, -1)
        self.s += flat.sum(axis=1)
        self.q += (flat * flat).sum(axis=1)
        self.n += float(np.prod(a.shape[1:]) if a.ndim > 2 else a.size)

    def rms(self):
        return np.sqrt(self.q / max(self.n, 1.0))

    def sd(self):
        mean = self.s / max(self.n, 1.0)
        return np.sqrt(np.maximum(self.q / max(self.n, 1.0) - mean * mean, 0))


def sigma_from_files(files, u_key, v_key, w_key=None):
    """按 40_stats 规则:u/v 共用 σ_k = sqrt((mean u² + mean v²)/2)(各自网格);
    w 独立(减均值)。只吃整点帧(分钟 == 00,与 40_stats 一致)。"""
    au = av = aw = None
    used = 0
    for fp in files:
        m = re.search(r'_(\d{8}T\d{6})\.npz$', os.path.basename(fp))
        if not m or m.group(1)[12:14] != '00':
            continue
        with np.load(fp) as d:
            u = np.asarray(d[u_key], dtype=np.float64)
            if au is None:
                au, av = Acc(u.shape[0]), Acc(u.shape[0])
                aw = Acc(np.asarray(d[w_key]).shape[0]) if w_key else None
            au.add(u)
            av.add(np.asarray(d[v_key], dtype=np.float64))
            if w_key:
                aw.add(np.asarray(d[w_key], dtype=np.float64))
        used += 1
    if used == 0:
        raise SystemExit('没有可用整点帧:{}'.format(files[:3]))
    out = dict(uv=np.sqrt((au.q / au.n + av.q / av.n) / 2.0).tolist(),
               n_files=used)
    if w_key:
        out['w'] = aw.sd().tolist()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--folds', default=','.join(FOLDS))
    ap.add_argument('--fine_dir', default=os.path.join(
        ROOT, 'prepare_npz_outline_fine'))
    ap.add_argument('--cfg_fmt', default=os.path.join(
        ROOT, 'configs', '深圳', 'phase4',
        'config_wind_canvas_p4_cv27to1_f{n}.yml'))
    ap.add_argument('--out_dir', default=os.path.join(HERE, '..', 'out'))
    args = ap.parse_args()
    import yaml
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    results = {}
    for fold in [f.strip() for f in args.folds.split(',') if f.strip()]:
        n = fold[-1]
        statics_dir = os.path.join(
            ROOT, 'prepare_npz_outline_static_d01_{}'.format(fold))
        cfg_path = args.cfg_fmt.format(n=n)
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
        coarse_dir = cfg['data']['coarse_dir']
        with open(os.path.join(statics_dir, 'split.json')) as f:
            split = json.load(f)
        # split.json 的 hours.train 是逐时 stamp 列表(24_make_folds 从基座
        # split 重建,时间戳口径不变);fine/coarse npz 均按同 stamp 命名
        train_stamps = sorted(split['hours']['train'])
        nc = json.load(open(os.path.join(statics_dir,
                                         'normalize_config.json')))
        fine_files = [os.path.join(args.fine_dir,
                                   'f_{}_{}.npz'.format(SCHEME, s))
                      for s in train_stamps]
        fine_files = [f for f in fine_files if os.path.isfile(f)]
        coarse_files = [os.path.join(coarse_dir,
                                     'c_{}_{}.npz'.format(SCHEME, s))
                        for s in train_stamps]
        coarse_files = [f for f in coarse_files if os.path.isfile(f)]
        fine_new = sigma_from_files(fine_files,
                                    dict(u='f_u', v='f_v', w='f_w'))
        co_new = sigma_from_files(coarse_files,
                                  dict(u='c_u', v='c_v', w='c_w'))
        # 既有(泄漏)σ
        fine_old = nc['fine'][SCHEME]['u']['sigma']
        co_old = nc['coarse'][SCHEME]['u']['sigma']
        d_fine = (np.array(fine_new['uv']) / np.array(fine_old) - 1.0)
        d_co = (np.array(co_new['uv']) / np.array(co_old) - 1.0)
        results[fold] = dict(
            n_train_hours=len(train_stamps),
            n_fine_files=fine_new['n_files'],
            n_coarse_files=co_new['n_files'],
            fine_uv_reldev_per_level=d_fine.tolist(),
            fine_uv_reldev_maxabs=float(np.abs(d_fine).max()),
            coarse_uv_reldev_maxabs=float(np.abs(d_co).max()),
            coarse_uv_reldev_per_level=d_co.tolist(),
            note='Δσ/σ 相对偏差,正值=折内 train 的 σ 大于基座 σ',
            sources=dict(statics_dir=statics_dir,
                         fine_dir=args.fine_dir,
                         coarse_dir=coarse_dir,
                         normalize=os.path.join(statics_dir,
                                                'normalize_config.json')))
        print('{}: fine |Δσ/σ|max = {:+.2%}, coarse |Δσ/σ|max = {:+.2%}'
              .format(fold, results[fold]['fine_uv_reldev_maxabs'],
                      results[fold]['coarse_uv_reldev_maxabs']))

    with open(os.path.join(out_dir, 'p0_cv_sigma_quantify.json'), 'w') as f:
        json.dump(results, f, indent=1, ensure_ascii=False)
    lines = ['# P0-4b 四折 CV σ 泄漏量化', '',
             '| 折 | 折内 train 小时数 | fine \\|Δσ/σ\\| max | coarse \\|Δσ/σ\\| max |',
             '|---|---|---|---|']
    for fold, r in results.items():
        lines.append('| {} | {} | {:+.2%} | {:+.2%} |'.format(
            fold, r['n_train_hours'], r['fine_uv_reldev_maxabs'],
            r['coarse_uv_reldev_maxabs']))
    mx = max(max(r['fine_uv_reldev_maxabs'], r['coarse_uv_reldev_maxabs'])
             for r in results.values())
    lines += ['', '全折最大相对偏差 **{:+.2%}**。'.format(mx),
              '判读线:<1% 可忽略(披露即可);1-3% 边缘(建议抽一折重训验证);'
              '>3% 必须四折重训。']
    with open(os.path.join(out_dir, 'p0_cv_sigma_quantify.md'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
