#!/usr/bin/env python
"""T4.3 口径核查探针:同一张 checkpoint 分别按 reg 口径与 SI 口径前向,量出尺度关系。

背景(为什么需要这个探针):
    `ops/slurm/run_t43.sh` 用 SI 训练脚本(`train_schrodinger_bridge_model.py`)训 aux/w 两臂,
    但 `slurm_common.sh:sub_eval` 给所有 tag 挂的评估是 `84_ensemble_eval.py --mode reg`。
    reg 口径的前向是 `y1 = y0 + net(yt=y0, gamma=1)`(见 src/dl_model/regression_wrapper.py:52);
    而 SI 脚本在 residual_output=True 时,网络见到的输入是插值状态
    `yt = t^2 * r + eps(1-t)*sqrt(t)*noise`(r = y1-y0,`si_folmer_framework.py:48-95`),
    t=1 时 `b_true = 2r`(dot_beta=2t)。两个口径的输入分布与输出尺度都不一样。

    本探针把同一 batch 喂给两条口径,输出:
      - scale   = <pred - y0, r> / <r, r>      理想值 1.0
      - corr    = corr(pred - y0, r)
      - rmse    = RMSE(pred, y1)(标准化空间,与 84 的 norm 口径一致)
    只用于判定"口径错配",不替代 84/90 的 AGL 主指标。

用法:
    python scripts/outline/92_t43_protocol_probe.py --tags p4_27to1_reg,p4_27to1_aux \\
        --split test --device cpu --max_batches 1 --out results/phase4/t43_protocol_probe.json
"""
import argparse
import importlib.util
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'outline'))


def load_84():
    p = os.path.join(ROOT, 'scripts', 'outline', '84_ensemble_eval.py')
    spec = importlib.util.spec_from_file_location('e84_probe', p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rmse(a, b):
    return float(torch.sqrt(torch.mean((a - b) ** 2)))


def scale_corr(pred_r, r):
    """尺度比与相关系数(全通道展平,标准化空间)。"""
    pr = pred_r.reshape(-1).double()
    rr = r.reshape(-1).double()
    denom = float((rr * rr).sum())
    scale = float((pr * rr).sum()) / denom if denom > 0 else float('nan')
    pr_c = pr - pr.mean()
    rr_c = rr - rr.mean()
    corr = float((pr_c * rr_c).sum() / torch.sqrt((pr_c ** 2).sum() * (rr_c ** 2).sum()))
    return scale, corr


def main():
    ap = argparse.ArgumentParser(description="T4.3 reg/SI 口径探针")
    ap.add_argument('--tags', required=True)
    ap.add_argument('--split', default='test', choices=['train', 'valid', 'test'])
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--max_batches', type=int, default=1)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--cfg_root', default='configs/深圳')
    ap.add_argument('--trace_steps', action='store_true',
                    help='逐步打印采样轨迹的尺度(对照 t^2·r),用于判定采样稳定性')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    e84 = load_84()
    ev90 = e84.ev90()
    device = torch.device(args.device)
    rows = []
    for tag in [t.strip() for t in args.tags.split(',') if t.strip()]:
        cfg_path, ck_path = e84.tag_paths(tag, args.cfg_root)
        if not (os.path.isfile(cfg_path) and os.path.isfile(ck_path)):
            print('[跳过] {} 缺配置或 ckpt'.format(tag))
            continue
        config = e84.load_dataset_config(cfg_path)
        loader = e84.build_loader(config, args.split)
        batch = next(iter(loader))
        y0 = batch['y0'].to(device)
        y = batch['y'].to(device)
        x = batch['x'].to(device)
        y0p, yp, xp = ev90.pad16(y0), ev90.pad16(y), ev90.pad16(x)
        r = yp - y0p

        reg = e84.load_reg_model(config, device, ck_path)
        si = ev90.build_si(config, ck_path, device, False)
        B = y0p.shape[0]
        with torch.no_grad():
            ones = torch.ones(B, device=device)
            out_reg = reg.net(yt=y0p, y_cond=xp, gamma=ones)      # reg 口径
            out_si = reg.net(yt=r, y_cond=xp, gamma=ones)          # SI 口径:输入残差
            y_si, _ = si.sample_y1_bare_diffusion(
                y0=y0p, y_cond=xp, add_noise=True)
            y_si_det, _ = si.sample_y1_bare_diffusion(
                y0=y0p, y_cond=xp, add_noise=False)

        trace = None
        if args.trace_steps:
            # 手动重放采样轨迹(与 sample_y1_bare_diffusion 同式,不叠噪声),
            # 记录每步 |yt| 与理论 t^2·|r| 的比值
            trace = []
            yt = torch.zeros_like(y0p)
            with torch.no_grad():
                for step in range(int(si.c.n_timestep) + 1):
                    t = torch.broadcast_to(si.time[step][None, None], size=(B, 1))
                    b = si.net(yt=yt, y_cond=xp, gamma=t)
                    yt = yt + si.dt * b
                    tt = float(si.time[step])
                    est = abs(scale_corr(yt, r)[0])
                    trace.append({'step': step, 't': round(tt, 3),
                                  'abs_yt': float(yt.abs().mean()),
                                  'scale_vs_r': est,
                                  'theory_t2': round(tt * tt, 3)})

        row = {'tag': tag, 'split': args.split, 'n_frames': int(B),
               'config': cfg_path, 'checkpoint': ck_path,
               'si_residual_output': bool(getattr(config.si, 'residual_output', False)),
               'mean_abs_r': float(r.abs().mean()),
               'rmse_persistence': rmse(y0p, yp)}
        for name, pred in (('reg_protocol', y0p + out_reg),
                           ('si_protocol_t1_residual_input', y0p + out_si),
                           ('si_protocol_sample', y_si),
                           ('si_protocol_sample_nonnoise', y_si_det)):
            sc, cc = scale_corr(pred - y0p, r)
            row[name] = {'rmse': rmse(pred, yp), 'scale': sc, 'corr': cc,
                         'mean_abs_pred_r': float((pred - y0p).abs().mean()),
                         'bias': float((pred - yp).mean())}
        rows.append(row)
        if trace:
            row['trace'] = trace
        print(json.dumps(row, ensure_ascii=False, indent=2))
        if trace:
            print('  [trace] ' + ' '.join(
                't=%.1f:%.3f' % (p['t'], p['scale_vs_r']) for p in trace))
        del reg, si
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if args.out:
        os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
        with open(args.out, 'w') as f:
            json.dump({'probe': 't43_protocol', 'rows': rows}, f,
                      ensure_ascii=False, indent=2)
        print('写出 {}'.format(args.out))


if __name__ == '__main__':
    main()
