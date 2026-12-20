# -*- coding: utf-8 -*-
"""sidequest_les100m · 40 号:标准化统计(在服务器运行)。

主线 scripts/outline/40_stats.py 同构改写(键结构与计算规则完全一致):
  输出 normalize_config.json:{generated, train_blocks, rules, fine:{lesmyj:...},
  coarse:{lesmyj:...}, static:{...}}
  规则:风 U/V μ=0、σ_k=sqrt(mean(U²+V²)/2) 逐层共用;W μ=0 逐层;
  θ/PH 逐层 standard;rmol=signlog(z1*rmol);ust/pblh log;hfx/t2/psfc standard;
  coszen none;zagl log_global_standard;logz0/hgt/fractions 全域 standard。

与主线的口径差异(报告记录):主线只统计分钟==00 的整点帧(其数据集训练用整点);
本试点的训练切分本身是 10 分钟帧(预登记 21 h×6=126 帧),故统计覆盖全部 126 帧。
"""
import argparse
import json
import os
import sys
from datetime import datetime

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from les_common import (OUT_COARSE, OUT_STATIC, OUT_TARGET, SCHEME, ensure_dir,
                        frame_plan, stamp)

L2 = lambda x: np.sign(x) * np.log1p(np.abs(x))  # noqa: E731
SIG_FLOOR = 1e-6


def guard_zero_sigma(mu, sig):
    """零方差通道按"不平移不缩放"处理(主线 40 号同款)。"""
    mu = np.asarray(mu, dtype=np.float64).copy()
    sig = np.asarray(sig, dtype=np.float64).copy()
    zero = sig < SIG_FLOOR
    mu[zero] = 0.0
    sig[zero] = 1.0
    return mu, sig, np.flatnonzero(zero).tolist()


class Acc(object):
    """流式累加器:按层累加 sum / sumsq / count(主线 40 号同款)。"""

    def __init__(self, nlev=1):
        self.nlev = nlev
        self.s = np.zeros(nlev, dtype=np.float64)
        self.q = np.zeros(nlev, dtype=np.float64)
        self.n = 0.0

    def add(self, arr):
        a = np.asarray(arr, dtype=np.float64)
        if a.ndim == 2:
            self.s[0] += a.sum()
            self.q[0] += (a * a).sum()
        else:
            flat = a.reshape(a.shape[0], -1)
            self.s += flat.sum(axis=1)
            self.q += (flat * flat).sum(axis=1)
        self.n += float(np.prod(a.shape[1:]) if a.ndim > 2 else a.size)

    def result(self):
        n = max(self.n, 1.0)
        mean = self.s / n
        var = np.maximum(self.q / n - mean * mean, 0.0)
        return mean, np.sqrt(var)


def main():
    ap = argparse.ArgumentParser(description="sidequest 标准化统计(主线 40 号同构)")
    ap.add_argument("--target_dir", default=OUT_TARGET)
    ap.add_argument("--coarse_dir", default=OUT_COARSE)
    ap.add_argument("--static_dir", default=OUT_STATIC)
    args = ap.parse_args()

    split_path = os.path.join(args.static_dir, "split.json")
    if not os.path.isfile(split_path):
        raise SystemExit("先运行 30_split.py 生成 " + split_path)
    split = json.load(open(split_path))
    train_blocks = [b for b in split['blocks'] if b['split'] == 'train']
    train_hours = split['hours']['train']
    print("训练块小时数: {}".format(len(train_hours)))

    statics = np.load(os.path.join(args.static_dir, "statics.npz"))
    out = {
        'generated': datetime.now().strftime('%Y-%m-%dT%H:%M:%S'),
        'train_blocks': train_blocks,
        'rules': {
            'wind_uv': 'mu=0 (不平移); sigma_k = sqrt(mean(U^2+V^2)/2), 逐层, U/V 共用',
            'w': 'mu=0; sigma 逐层独立',
            'rmol': 'x = z1*RMOL (z1 = 粗端第一模式层 z_agl); 再 sign(x)*log(1+|x|); 后常规标准化',
            'ust/pblh': '先取自然对数,再常规标准化',
            'theta/ph/hfx/t2/psfc': '常规标准化(θ、PH 逐层)',
            'zagl': '取对数后全层统一标准化(不逐层)',
            'logz0/hgt/fractions': '二维静态场,全域统一',
            'time_encodings/coszen': '不处理',
            'note': '统计量只含训练块;评估与物理约束一律先反标准化回物理单位;'
                    'sidequest 口径:训练切分的全部 10 分钟帧(126 帧)参与统计,'
                    '主线 40 号只统计整点帧(其训练用整点),差异见 prep 报告',
        },
        'fine': {}, 'coarse': {}, 'static': {},
    }

    # ---------------- 静态场(主线同款) ----------------
    for tag, names in (('fine', ['zagl_mass_fine', 'hgt_fine', 'logz0_fine', 'urban_fine',
                                 'water_fine', 'vegfra_fine']),
                       ('coarse', ['zagl_mass_coarse', 'hgt_coarse', 'logz0_coarse',
                                   'urban_coarse', 'water_coarse', 'vegfra_coarse'])):
        for nm in names:
            a = np.asarray(statics[nm], dtype=np.float64)
            if nm.startswith('zagl'):
                a = np.log(a)
                mode = 'log_global_standard'
            else:
                mode = 'standard'
            out['static']['{}_{}'.format(nm, 'log' if nm.startswith('zagl') else 'raw')] = {
                'mode': mode, 'mu': float(a.mean()), 'sigma': float(a.std()),
                'note': '全层统一' if nm.startswith('zagl') else '全域统一',
            }
    print("静态场统计完成")

    # ---------------- scheme=lesmyj 统计 ----------------
    scheme = SCHEME
    print("\n=== scheme {} ===".format(scheme))
    plan = frame_plan()['train']
    fine_acc = {'u': Acc(40), 'v': Acc(40), 'w': Acc(41)}
    fine10 = {k: Acc(1) for k in ('u10', 'v10')}
    co_acc = {'u': Acc(40), 'v': Acc(40), 'w': Acc(41)}
    co_theta, co_ph = Acc(40), Acc(41)
    co_2d = {k: Acc(1) for k in ('rmol_x', 'ust_l', 'pblh_l', 'hfx', 't2', 'psfc', 'coszen')}
    n_fine = n_coarse = 0

    z1_coarse = np.asarray(statics['zagl_mass_coarse'][0], dtype=np.float64)
    for dt, meso_path, meso_idx, les_path, les_idx in plan:
        fpath = os.path.join(args.target_dir, "f_{}_{}.npz".format(scheme, stamp(dt)))
        with np.load(fpath) as d:
            fine_acc['u'].add(d['f_u'])
            fine_acc['v'].add(d['f_v'])
            fine_acc['w'].add(d['f_w'])
            fine10['u10'].add(d['f_u10'])
            fine10['v10'].add(d['f_v10'])
        n_fine += 1
        cpath = os.path.join(args.coarse_dir, "c_{}_{}.npz".format(scheme, stamp(dt)))
        with np.load(cpath) as d:
            co_acc['u'].add(d['c_u'])
            co_acc['v'].add(d['c_v'])
            co_acc['w'].add(d['c_w'])
            co_theta.add(d['c_theta'])
            co_ph.add(d['c_ph'])
            co_2d['rmol_x'].add(L2(z1_coarse * d['c_rmol']))
            co_2d['ust_l'].add(np.log(np.maximum(d['c_ust'], 1e-8)))
            co_2d['pblh_l'].add(np.log(np.maximum(d['c_pblh'], 1e-6)))
            co_2d['hfx'].add(d['c_hfx'])
            co_2d['t2'].add(d['c_t2'])
            co_2d['psfc'].add(d['c_psfc'])
            co_2d['coszen'].add(d['c_coszen'])
        n_coarse += 1
        if n_fine % 40 == 0:
            print("  {}/{}".format(n_fine, len(plan)))
    print("  读取 fine {} 帧, coarse {} 帧".format(n_fine, n_coarse))
    # 漏读硬校验(主线同精神):切分计划帧数必须全部读到
    assert n_fine == len(plan) == 126, "fine 帧数 {} != 126".format(n_fine)
    assert n_coarse == len(plan) == 126, "coarse 帧数 {} != 126".format(n_coarse)
    assert len(train_hours) * 6 == len(plan), "训练小时数 {} 与帧数 {} 不符".format(
        len(train_hours), len(plan))

    s_uv2 = (fine_acc['u'].q / fine_acc['u'].n + fine_acc['v'].q / fine_acc['v'].n) / 2.0
    sig_uv_f = np.sqrt(s_uv2)
    _, sig_w_f = fine_acc['w'].result()
    sig_uv10 = np.sqrt((fine10['u10'].q / fine10['u10'].n
                        + fine10['v10'].q / fine10['v10'].n) / 2.0)
    sig_uv10 = float(np.asarray(sig_uv10).reshape(-1)[0])  # Acc(1) 形状 (1,)

    sig_uv_c = np.sqrt((co_acc['u'].q / co_acc['u'].n
                        + co_acc['v'].q / co_acc['v'].n) / 2.0)
    _, sig_w_c = co_acc['w'].result()
    th_mu, th_sig = co_theta.result()
    ph_mu, ph_sig = co_ph.result()

    zv = {}
    _, sig_uv_f, zv['uv_fine'] = guard_zero_sigma(np.zeros_like(sig_uv_f), sig_uv_f)
    _, sig_w_f, zv['w_fine'] = guard_zero_sigma(np.zeros_like(sig_w_f), sig_w_f)
    _, sig_uv_c, zv['uv_coarse'] = guard_zero_sigma(np.zeros_like(sig_uv_c), sig_uv_c)
    _, sig_w_c, zv['w_coarse'] = guard_zero_sigma(np.zeros_like(sig_w_c), sig_w_c)
    th_mu, th_sig, zv['theta'] = guard_zero_sigma(th_mu, th_sig)
    ph_mu, ph_sig, zv['ph'] = guard_zero_sigma(ph_mu, ph_sig)
    two_d = {}
    for k, acc in co_2d.items():
        mu_k, sg_k, zv_k = guard_zero_sigma(*acc.result())
        two_d[k] = (mu_k, sg_k)
        if zv_k:
            zv[k] = zv_k
    print("  零方差通道(按不平移不缩放处理): " + json.dumps(
        {k: v for k, v in zv.items() if v}))
    zv_hit = {k: v for k, v in zv.items() if v}

    zf = np.asarray(statics['zagl_mass_fine'], dtype=np.float64).mean(axis=(1, 2))
    zc = np.asarray(statics['zagl_mass_coarse'], dtype=np.float64).mean(axis=(1, 2))
    zwf = 0.5 * (np.asarray(statics['zagl_iface_fine'], dtype=np.float64)
                 .mean(axis=(1, 2))[:41])
    zwc = 0.5 * (np.asarray(statics['zagl_iface_coarse'], dtype=np.float64)
                 .mean(axis=(1, 2))[:41])

    out['fine'][scheme] = {
        'u': {'mode': 'zero_mean_rms_shared_with_v', 'mu': 0.0,
              'sigma': sig_uv_f.tolist()},
        'v': {'mode': 'zero_mean_rms_shared_with_u', 'mu': 0.0,
              'sigma': sig_uv_f.tolist()},
        'w': {'mode': 'zero_mean_rms', 'mu': 0.0, 'sigma': sig_w_f.tolist()},
        'u10': {'mode': 'zero_mean_rms_shared_with_v10', 'mu': 0.0,
                'sigma': float(sig_uv10)},
        'v10': {'mode': 'zero_mean_rms_shared_with_u10', 'mu': 0.0,
                'sigma': float(sig_uv10)},
        'n_samples': n_fine,
        'sigma_uv_profile': [
            {'z_agl_m': round(float(z), 1), 'sigma_uv': round(float(s), 4)}
            for z, s in zip(zf, sig_uv_f)],
        'sigma_w_profile': [
            {'z_agl_m': round(float(z), 1), 'sigma_w': round(float(s), 4)}
            for z, s in zip(zwf, sig_w_f)],
        'zero_variance_channels': zv_hit,
    }
    out['coarse'][scheme] = {
        'u': {'mode': 'zero_mean_rms_shared_with_v', 'mu': 0.0,
              'sigma': sig_uv_c.tolist()},
        'v': {'mode': 'zero_mean_rms_shared_with_u', 'mu': 0.0,
              'sigma': sig_uv_c.tolist()},
        'w': {'mode': 'zero_mean_rms', 'mu': 0.0, 'sigma': sig_w_c.tolist()},
        'theta': {'mode': 'standard_per_level', 'mu': th_mu.tolist(),
                  'sigma': th_sig.tolist()},
        'ph': {'mode': 'standard_per_level', 'mu': ph_mu.tolist(),
               'sigma': ph_sig.tolist()},
        'rmol': {'mode': 'signlog_standard', 'pre': 'z1*rmol',
                 'mu': float(two_d['rmol_x'][0][0]),
                 'sigma': float(two_d['rmol_x'][1][0])},
        'ust': {'mode': 'log_standard', 'mu': float(two_d['ust_l'][0][0]),
                'sigma': float(two_d['ust_l'][1][0])},
        'pblh': {'mode': 'log_standard', 'mu': float(two_d['pblh_l'][0][0]),
                 'sigma': float(two_d['pblh_l'][1][0])},
        'hfx': {'mode': 'standard', 'mu': float(two_d['hfx'][0][0]),
                'sigma': float(two_d['hfx'][1][0])},
        't2': {'mode': 'standard', 'mu': float(two_d['t2'][0][0]),
               'sigma': float(two_d['t2'][1][0])},
        'psfc': {'mode': 'standard', 'mu': float(two_d['psfc'][0][0]),
                 'sigma': float(two_d['psfc'][1][0])},
        'coszen': {'mode': 'none',
                   'mu': float(two_d['coszen'][0][0]),
                   'sigma': float(two_d['coszen'][1][0])},
        'n_samples': n_coarse,
        'sigma_uv_profile': [
            {'z_agl_m': round(float(z), 1), 'sigma_uv': round(float(s), 4)}
            for z, s in zip(zc, sig_uv_c)],
        'sigma_w_profile': [
            {'z_agl_m': round(float(z), 1), 'sigma_w': round(float(s), 4)}
            for z, s in zip(zwc, sig_w_c)],
        'zero_variance_channels': zv_hit,
    }
    print("fine sigma_uv[:5] = {} ... [23]={}".format(
        np.round(sig_uv_f[:5], 3).tolist(), round(float(sig_uv_f[22]), 3)))
    print("coarse sigma_uv[:5] = {}".format(np.round(sig_uv_c[:5], 3).tolist()))

    out_path = os.path.join(args.static_dir, "normalize_config.json")
    ensure_dir(args.static_dir)
    tmp = out_path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    os.rename(tmp, out_path)
    print("写出: " + out_path)


if __name__ == "__main__":
    main()
