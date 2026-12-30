#!/usr/bin/env python3
"""Phase 10 B2/B3 —— 几何插值基线与 10 m 对数律基线（逐小时、逐 AGL 层）。

只在 test 的 144 个整点运行；不读模型、不训练。输出逐小时 SSE，供
125_phase10_tables.py 汇总为 baselines.csv。
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml

from agl_eval_common import agl_fields, agl_interp, destagger_native, load_tables
from src.dl_data.wind_canvas_statics import CanvasStatics, build_agl_table, TARGET_AGL

ROOT = Path(__file__).resolve().parents[2]
CFG = {
    9: ROOT / "configs/深圳/phase3_arch/config_wind_canvas_p3_arch_reg.yml",
    27: ROOT / "configs/深圳/phase4/config_wind_canvas_p4_27to1_reg.yml",
}
FINE = Path("/data/users/tangziqing/sbr/prepare_npz_outline_fine")
FEROOT = Path("/data/users/tangziqing/sbr")
TARGETS = TARGET_AGL[1:9].astype(float)


def stamp(h):
    return h.replace("-", "").replace(":", "")


def regrid_valid(a, mask, st):
    """带 mask 的 bilinear 重网格：无效像元先置零，再按有效权重归一。"""
    two = a.ndim == 2
    aa = a[None] if two else a
    mm = mask[None] if mask.ndim == 2 else mask
    m = mm.astype(np.float32)
    out = st.regrid_field(aa.astype(np.float32) * m, "mass")
    w = st.regrid_field(m, "mass")
    good = w > 0.999999
    out = np.where(good, out / np.maximum(w, 1e-12), np.nan).astype(np.float32)
    return (out[0], good[0]) if two else (out, good)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0, help="仅调试；0=全部 144 小时")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    split = json.loads((FEROOT / "prepare_npz_outline_static/split.json").read_text())
    hours = list(split["hours"]["test"])
    if a.limit:
        hours = hours[:a.limit]
    print("hours", len(hours), hours[0], hours[-1], flush=True)

    st = {}
    tab = {}
    idxm = {}
    wm = {}
    idxi = {}
    wi = {}
    for km in (9, 27):
        c = yaml.safe_load(CFG[km].read_text())["data"]
        st[km] = CanvasStatics(c["statics_dir"])
        z = np.asarray(st[km].d["zagl_mass_coarse"], dtype=np.float64)
        zi = np.asarray(st[km].d["zagl_iface_coarse"], dtype=np.float64)
        idxm[km], wm[km] = build_agl_table(z, TARGETS, False)
        idxi[km], wi[km] = build_agl_table(zi, TARGETS, False)
        tab[km] = {
            "vm": (z[0] <= TARGETS[:, None, None]) &
                  (TARGETS[:, None, None] <= z[-1]),
            "vi": (zi[0] <= TARGETS[:, None, None]) &
                  (TARGETS[:, None, None] <= zi[-1]),
            "z0": np.exp(np.asarray(st[km].d["logz0_coarse"], dtype=np.float64)),
            "z1": z[0],
        }
        print("km", km, "coarse", z.shape, "valid", tab[km]["vm"].mean(),
              tab[km]["vi"].mean(), flush=True)

    # truth 只需用 p3 的 23 层插值表（两任务细端网格相同）。
    ttab = load_tables(st[9], list(range(23)))
    f2, f3, fz, fsh = [], [], [], []
    pairs = [(TARGETS[k], TARGETS[k + 1], TARGETS[k + 1] - TARGETS[k])
             for k in range(7)]
    for i, h in enumerate(hours):
        fn = FINE / f"f_myj_{stamp(h)}.npz"
        z = np.load(fn)
        tu, tv, tw = agl_fields(
            *destagger_native(z["f_u"], z["f_v"], z["f_w"], z["f_u10"], z["f_v10"]),
            ttab)
        for km in (9, 27):
            c = np.load(FEROOT / ("prepare_npz_outline_coarse" if km == 9
                                  else "prepare_npz_outline_coarse_d01") /
                        f"c_myj_{stamp(h)}.npz")
            cu, cv = np.asarray(c["c_u"]), np.asarray(c["c_v"])
            um = 0.5 * (cu[:, :, :-1] + cu[:, :, 1:])
            vm = 0.5 * (cv[:, :-1, :] + cv[:, 1:, :])
            cw = np.asarray(c["c_w"])

            bu = agl_interp(um, idxm[km], wm[km])
            bv = agl_interp(vm, idxm[km], wm[km])
            bw = agl_interp(cw, idxi[km], wi[km])
            bu, gm = regrid_valid(bu, tab[km]["vm"], st[km])
            bv, _ = regrid_valid(bv, tab[km]["vm"], st[km])
            bw, gi = regrid_valid(bw, tab[km]["vi"], st[km])
            if gm.sum() == 0 or gi.sum() == 0:
                raise RuntimeError("no valid B2")
            n = int(gm.sum())
            su = (bu - tu[1:9]) ** 2 + (bv - tv[1:9]) ** 2
            sw = (bw - tw[1:9]) ** 2
            # 全掩码有效时逐层 n 都是一样；保留每层 n 便于以后审。
            nn = gm.sum(axis=(1, 2)).astype(int)
            for k in range(8):
                f2.append((h, km, TARGETS[k], int(nn[k]),
                           float(np.nansum(su[k])), float(np.nansum(sw[k])),
                           float(gm[k].mean())))
            # B2 层对切变 (V_upper - V_lower)/dz，与 d04 同层切片比较。
            for k, (lo, hi, dz) in enumerate(pairs):
                sh = (((bu[k + 1] - bu[k]) - (tu[1 + k + 1] - tu[1 + k])) ** 2 +
                      ((bv[k + 1] - bv[k]) - (tv[1 + k + 1] - tv[1 + k])) ** 2) / dz ** 2
                fsh.append((h, km, f"{int(lo)}-{int(hi)}", float(dz), int(nn[k]),
                            float(np.nansum(sh))))

            # B3 10 m 对数律，从最低质量层外推。
            z0, z1 = tab[km]["z0"], tab[km]["z1"]
            valid = (z0 > 0) & (z0 < 10) & (z1 > 10)
            fac = np.log(10.0 / z0) / np.log(z1 / z0)
            valid &= (fac > 0) & np.isfinite(fac)
            b3u, g3 = regrid_valid(um[0] * fac, valid, st[km])
            b3v, _ = regrid_valid(vm[0] * fac, valid, st[km])
            if g3.sum() == 0:
                raise RuntimeError("no valid B3")
            n3 = int(g3.sum())
            s3 = ((b3u - tu[0]) ** 2 + (b3v - tv[0]) ** 2)
            f3.append((h, km, n3, float(np.nansum(s3)),
                       float(g3.mean()), float(valid.mean())))
        # 全零预测基线：对 10 m 和 8 个主层都存真值平方和。
        n8 = int(np.prod(tu[1:9].shape[1:]))
        for k in range(8):
            fz.append((h, 10, TARGETS[k], n8,
                       float(np.sum(tu[1 + k] ** 2 + tv[1 + k] ** 2)),
                       float(np.sum(tw[1 + k] ** 2))))
        fz.append((h, 0, 10.0, n8, float(np.sum(tu[0] ** 2 + tv[0] ** 2)),
                   float(np.sum(tw[0] ** 2))))
        if (i + 1) % 24 == 0:
            print("done", i + 1, flush=True)

    with open(a.out / "b2_hourly.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["utc", "km", "agl_m", "n", "sse_uv", "sse_w", "coverage_after"])
        w.writerows(f2)
    with open(a.out / "b3_hourly.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["utc", "km", "n", "sse_uv", "coverage_after", "coverage_src"])
        w.writerows(f3)
    with open(a.out / "b2_shear_hourly.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["utc", "km", "layer_pair", "dz_m", "n", "sse_shear"])
        w.writerows(fsh)
    with open(a.out / "zero_hourly.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["utc", "km", "agl_m", "n", "sse_uv_zero", "sse_w_zero"])
        w.writerows(fz)
    print(json.dumps({"n_hours": len(hours), "b2_rows": len(f2),
                      "b3_rows": len(f3)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
