# -*- coding: utf-8 -*-
"""sidequest_les100m · 60 号:y0 基线量级参考(测试期抽样,在服务器运行)。

口径 = 主线训练管线 y0(Dataset._y0 + agl_eval_common 评估)完全一致:
  y0 = 粗端 meso d04 的 c_u/c_v(层 L=0..22,物理单位)
       → statics 重网格表(逆双线性,原生交错位,'u'/'v' 类)
       → 去交错到 LES 质量点(destagger_native 同式)
       → AGL 插值到 10..500 m 主指标层(60_agl_operator.agl_interp,细端表,
         表 = LES zagl_mass[levels] 建,use_10m_anchor:10 m 层用 U10/V10)
  真值 y = LES f_u/f_v 同流程(层选择→去交错→AGL 插值)。
  RMSE 口径 = accum_hour 的 rmse_vec:du=u0−u,dv=v0−v,e2=du²+dv²,池化
  sqrt(Σe2/Σn) 跨 9 层 × 10 stamp × 252×252 像素(MAIN_LEVELS 前 9 层,stratum=all)。

注意:LES 是模式输出,参考真值为**项目自建口径**(非观测)。
y0 的 AGL 插值使用细端表 —— 与主线一致(y0 在细端垂直坐标架内重网格)。

抽样:测试切分 150 帧中等距抽 10 个 stamp(含首末)。
输出 results/y0_baseline.json。
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from les_common import (OUT_COARSE, OUT_STATIC, OUT_TARGET, OUT_RESULT, SCHEME,
                        ensure_dir, frame_plan, stamp)

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, 'scripts', 'outline'))
sys.path.insert(0, REPO)

from src.dl_data.wind_canvas_statics import CanvasStatics, build_agl_table  # noqa: E402

# 60_agl_operator.py 文件名以数字开头,importlib 载入(主线 agl_eval_common 同法,单一来源)
import importlib.util  # noqa: E402
_p = os.path.join(REPO, 'scripts', 'outline', '60_agl_operator.py')
_spec = importlib.util.spec_from_file_location('agl_operator_60', _p)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
agl_interp = _mod.agl_interp

TARGET_AGL = [10, 30, 50, 70, 100, 150, 200, 300, 500, 700, 1000]
MAIN_LEVELS = [10, 30, 50, 70, 100, 150, 200, 300, 500]  # 主指标 10–500 m(前 9 层)
LEVELS = list(range(23))  # 层选择 0..22(主线同口径)


def main():
    ap = argparse.ArgumentParser(description="sidequest y0 基线(测试期 10 stamp)")
    ap.add_argument("--target_dir", default=OUT_TARGET)
    ap.add_argument("--coarse_dir", default=OUT_COARSE)
    ap.add_argument("--static_dir", default=OUT_STATIC)
    ap.add_argument("--n_stamps", type=int, default=10)
    ap.add_argument("--out_json", default=os.path.join(OUT_RESULT, "y0_baseline.json"))
    args = ap.parse_args()
    ensure_dir(OUT_RESULT)

    stat = CanvasStatics(args.static_dir)

    # AGL 表(评估侧口径:zagl_mass_fine[levels] 23 层,10 m 锚定)
    zagl_m = np.asarray(stat.d['zagl_mass_fine'], dtype=np.float64)[LEVELS]
    idx_m, w_m = build_agl_table(zagl_m, np.array(TARGET_AGL, dtype=np.float64), True)

    plan = frame_plan()['test']
    n = args.n_stamps
    sel = sorted(set(round(i * (len(plan) - 1) / (n - 1)) for i in range(n)))
    while len(sel) < n:  # 去重后不足时向后补
        add = [i for i in range(len(plan)) if i not in sel]
        if not add:
            break
        sel.append(add[len(add) // 2])
        sel = sorted(set(sel))

    per_stamp = []
    acc_e2 = 0.0
    acc_n = 0
    for si in sel:
        dt, *_ = plan[si]
        st = stamp(dt)
        with np.load(os.path.join(args.coarse_dir, "c_{}_{}.npz".format(SCHEME, st))) as f:
            cu = np.asarray(f['c_u'], dtype=np.float32)[LEVELS]
            cv = np.asarray(f['c_v'], dtype=np.float32)[LEVELS]
        with np.load(os.path.join(args.target_dir, "f_{}_{}.npz".format(SCHEME, st))) as f:
            fu = np.asarray(f['f_u'], dtype=np.float32)[LEVELS]
            fv = np.asarray(f['f_v'], dtype=np.float32)[LEVELS]
            u10 = np.asarray(f['f_u10'], dtype=np.float32)
            v10 = np.asarray(f['f_v10'], dtype=np.float32)

        # y0:粗端物理场重网格到细端交错位 → 质量点 → AGL
        u0_f = stat.regrid_field(cu, 'u')          # (23, 252, 253)
        v0_f = stat.regrid_field(cv, 'v')          # (23, 253, 252)
        u0_m = 0.5 * (u0_f[..., :, :-1] + u0_f[..., :, 1:])   # destagger_native 同式
        v0_m = 0.5 * (v0_f[..., :-1, :] + v0_f[..., 1:, :])
        # y0 的 10 m 通道代理:粗端最低层风去交错重网格(主线 _y0 同款)
        u10_0 = stat.regrid_field(0.5 * (cu[0, :, :-1] + cu[0, :, 1:])[None], 'mass')[0]
        v10_0 = stat.regrid_field(0.5 * (cv[0, :-1, :] + cv[0, 1:, :])[None], 'mass')[0]
        au0 = agl_interp(u0_m, idx_m, w_m, field10=u10_0)
        av0 = agl_interp(v0_m, idx_m, w_m, field10=v10_0)

        # 真值:LES 同流程
        u_m = 0.5 * (fu[..., :, :-1] + fu[..., :, 1:])
        v_m = 0.5 * (fv[..., :-1, :] + fv[..., 1:, :])
        au = agl_interp(u_m, idx_m, w_m, field10=u10)
        av = agl_interp(v_m, idx_m, w_m, field10=v10)

        du = au0[:9] - au[:9]   # MAIN_LEVELS 前 9 层(10–500 m)
        dv = av0[:9] - av[:9]
        e2 = (du.astype(np.float64) ** 2 + dv.astype(np.float64) ** 2)
        acc_e2 += float(e2.sum())
        acc_n += int(e2.size)
        spd = np.sqrt(au[:9].astype(np.float64) ** 2 + av[:9].astype(np.float64) ** 2)
        per_stamp.append({
            'stamp': st,
            'rmse_vec_10_500m': round(float(np.sqrt(e2.mean())), 4),
            'truth_mean_speed': round(float(spd.mean()), 3),
        })
        print("  {} rmse={:.3f} m/s truth_speed={:.2f}".format(
            st, float(np.sqrt(e2.mean())), float(spd.mean())))

    pooled = float(np.sqrt(acc_e2 / max(acc_n, 1)))
    out = {
        'scheme': SCHEME,
        'n_stamps': len(per_stamp),
        'stamps': [s['stamp'] for s in per_stamp],
        'pooled_rmse_vec_10_500m': round(pooled, 4),
        'pooled_n': acc_n,
        'per_stamp': per_stamp,
        'convention': {
            'y0': 'c_u/c_v[levels 0..22] 物理单位 → statics regrid(u/v 类,逆双线性)'
                  '→ 质量点去交错 → agl_interp(细端表,10 m 层用粗端最低层风代理,'
                  '主线 _y0 同款)',
            'truth': 'LES f_u/f_v[levels] → 去交错 → agl_interp(细端表,10 m 层用'
                     'LES U10/V10);LES 为模式输出,参考真值为项目自建口径',
            'rmse': 'rmse_vec = sqrt(Σ(du²+dv²)/n),池化 9 层(AGL 10..500 m)'
                    '× {} stamp × 252×252 像素(与主线 accum_hour/pooled_rmse 同口径,'
                    'stratum=all)'.format(len(per_stamp)),
            'agl_table': 'build_agl_table(zagl_mass_fine[0..22], TARGET_AGL, '
                         'use_10m_anchor=True) —— 评估侧 load_tables 同参',
        },
    }
    tmp = args.out_json + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    os.rename(tmp, args.out_json)
    print("写出: {}".format(args.out_json))
    print("池化矢量 RMSE(AGL 10–500 m): {:.4f} m/s (n={})".format(pooled, acc_n))


if __name__ == "__main__":
    main()
