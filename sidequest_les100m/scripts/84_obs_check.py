# -*- coding: utf-8 -*-
"""sidequest_les100m · 84 号:机场实测扩展(C1 LES / C2 A1)。

预登记:docs/预登记_最小实测检验_扩展.md(冻结于跑数前,主线仓库)。
红线:LES 为模式输出(自建口径,非观测);观测 = NOAA ISD 公开数据(项目自行下载,
非老师提供);单点检验"不显著 = 合法结果"。

C1:LES100m / LES1km 的 10 m 风在机场站 vs 逐时观测(0713 / 0730 两窗口),
    含 d04 真值同点现场补算(0713 窗口,口径同主线 112)。
C2:A1 微调臂 test 窗口的 10 m 输出 vs 观测,并列 A0(d04→LES 双线性 y0)、
    旗舰/d04(取主线 7a per_hour 同小时子集)。
输出:results/obs_check_les.json
"""
import argparse
import csv as _csv
import datetime as dt
import glob
import json
import os
import re
import sys
import pathlib

import numpy as np
import torch

SQ_ROOT = pathlib.Path(__file__).resolve().parent.parent
REPO = SQ_ROOT.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(SQ_ROOT / "scripts"))
sys.path.insert(0, str(REPO / "scripts" / "outline"))

_STAMP = re.compile(r'_(\d{8}T\d{6})\.npz$')
STATION_LAT, STATION_LON = 22.639258, 113.810664


def pad16(t, mult=16):
    """UNet 逐级 2 倍下采样要求 16 倍数;复制填充(71 号原版)。"""
    h, w = t.shape[-2:]
    H = ((h + mult - 1) // mult) * mult
    W = ((w + mult - 1) // mult) * mult
    if H == h and W == w:
        return t
    return torch.nn.functional.pad(t, (0, W - w, 0, H - h), mode='replicate')


def parse_obs(csv_path, tz_shift_h=8):
    """ISD 逐时观测 -> {本地 'YYYY-MM-DDTHH': (spd, dir, u, v)};与主线 112 号同一口径(复制)。"""
    out = {}
    with open(csv_path) as f:
        for r in _csv.DictReader(f):
            try:
                d, dq, _typ, s10, sq = r["WND"].split(",")
                spd = int(s10) / 10.0
            except ValueError:
                continue
            if sq != "1" or spd >= 89.9 or int(r["DATE"][:4]) != 2020:
                continue
            t_loc = dt.datetime.strptime(r["DATE"], "%Y-%m-%dT%H:%M:%S") + dt.timedelta(hours=tz_shift_h)
            key = t_loc.strftime("%Y-%m-%dT%H")
            dd = int(d)
            if dd != 999:
                rad = np.deg2rad(dd)
                out[key] = (spd, dd, -spd * np.sin(rad), -spd * np.cos(rad))
            else:
                out[key] = (spd, None, np.nan, np.nan)
    return out


def mets(pairs):
    """[(pred_u, pred_v, obs_u, obs_v)] -> dict(矢量 RMSE / spd bias / MAE / 相关)。"""
    if not pairs:
        return {"n": 0}
    # 统一 5 元组约定:(key, u, v, obs_u, obs_v)
    pu = np.array([float(p[1]) for p in pairs]); pv = np.array([float(p[2]) for p in pairs])
    ou = np.array([float(p[3]) for p in pairs]); ov = np.array([float(p[4]) for p in pairs])
    m = ~np.isnan(ou)
    ps, os_ = np.hypot(pu, pv), np.hypot(ou, ov)
    r = {"n": int(len(pairs)),
         "rmse_vec": float(np.sqrt(np.mean((pu - ou) ** 2 + (pv - ov) ** 2))),
         "spd_bias": float(np.mean(ps - os_)),
         "spd_mae": float(np.mean(np.abs(ps - os_))),
         "mean_spd_pred": float(np.mean(ps)), "mean_spd_obs": float(np.mean(os_))}
    if m.sum() > 2:
        r["corr_u"] = float(np.corrcoef(pu[m], ou[m])[0, 1])
        r["corr_v"] = float(np.corrcoef(pv[m], ov[m])[0, 1])
    return r


def boot_day(pairs_a, pairs_b, n_boot=2000, seed=0):
    """按日块配对 bootstrap:Δ = RMSE(a) − RMSE(b);返回 (point, lo, hi)。"""
    if not pairs_a:
        return None
    days = sorted(set(k[:10] for k, *_ in pairs_a))
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        pick = [p for d in rng.choice(days, len(days), replace=True)
                for p in ([q for q in pairs_a if q[0][:10] == d])]
        # 以 a 的自举索引同时取 b(同小时配对)
        pu = np.array([p[1] for p in pick]); pv = np.array([p[2] for p in pick])
        bd = {q[0]: q for q in pairs_b}
        qu = np.array([bd[p[0]][1] for p in pick]); qv = np.array([bd[p[0]][2] for p in pick])
        ou = np.array([p[3] for p in pick]); ov = np.array([p[4] for p in pick])
        stats.append(np.sqrt(np.mean((pu - ou) ** 2 + (pv - ov) ** 2))
                     - np.sqrt(np.mean((qu - ou) ** 2 + (qv - ov) ** 2)))
    pu = np.array([p[1] for p in pairs_a]); pv = np.array([p[2] for p in pairs_a])
    qu = np.array([bd[p[0]][1] for p in pairs_a]); qv = np.array([bd[p[0]][2] for p in pairs_a])
    ou = np.array([p[3] for p in pairs_a]); ov = np.array([p[4] for p in pairs_a])
    point = (np.sqrt(np.mean((pu - ou) ** 2 + (pv - ov) ** 2))
             - np.sqrt(np.mean((qu - ou) ** 2 + (qv - ov) ** 2)))
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return {"point": float(point), "ci95": [float(lo), float(hi)], "n_boot": n_boot,
            "blocks": days}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--obs_csv", default="results/obs/sz_baoan_isd_59493_2020.csv")
    ap.add_argument("--main_7a", default="results/phase4/obs_check.json")
    ap.add_argument("--a1_config", default="sidequest_les100m/configs/config_les100m_a1_finetune.yml")
    ap.add_argument("--a1_ckpt", default="sidequest_les100m/ckpt/a1_finetune/checkpoint.pth")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="sidequest_les100m/results/obs_check_les.json")
    args = ap.parse_args()
    os.chdir(REPO)  # 相对路径以主线仓库根为基准

    obs = parse_obs(args.obs_csv)
    st = np.load("sidequest_les100m/prepare_npz_les100m/static/statics.npz", allow_pickle=True)
    lat = np.asarray(st["xlat_fine"], float); lon = np.asarray(st["xlong_fine"], float)
    j, i = np.unravel_index(np.argmin((lat - STATION_LAT) ** 2 + (lon - STATION_LON) ** 2), lat.shape)
    print("机场最近 100 m 格 (y,x)=({},{}) lat/lon={:.4f}/{:.4f}".format(j, i, lat[j, i], lon[j, i]))
    assert (j, i) == (137, 27), "站点格与预登记断言不符:{}".format((j, i))
    aj, ai = j // 9, i // 9

    # ---------- C1:LES100m / LES1km / d04(现场补算 0713) ----------
    def read_les(stamp):
        f = np.load("sidequest_les100m/prepare_npz_les100m/target/f_lesmyj_{}.npz".format(stamp))
        a = np.load("sidequest_les100m/prepare_npz_les100m/agg1km/a_lesmyj_{}.npz".format(stamp))
        return float(f["f_u10"][j, i]), float(f["f_v10"][j, i]), \
               float(a["a_u10"][aj, ai]), float(a["a_v10"][aj, ai])

    # d04 真值同点:主线 meso_202007_myj(与 7a truth 同一 run、同一口径);小时文件单帧
    import netCDF4 as nc
    D04_DIR = os.path.join(os.environ.get(
        "WRF_BASE", "/data/shared/Data_WRFout/case01_Shenzhen"), "meso_202007_myj")
    def read_d04(stamp):
        ymd = "{}-{}-{}".format(stamp[:4], stamp[4:6], stamp[6:8])
        p = os.path.join(D04_DIR, "wrfout_d04_{}_{}:00:00".format(ymd, stamp[9:11]))
        if not os.path.exists(p):
            return None
        with nc.Dataset(p) as ds:
            la = np.asarray(ds.variables["XLAT"][0], float)
            lo = np.asarray(ds.variables["XLONG"][0], float)
            jj, ii = np.unravel_index(np.argmin((la - STATION_LAT) ** 2 + (lo - STATION_LON) ** 2), la.shape)
            return float(ds.variables["U10"][0, jj, ii]), float(ds.variables["V10"][0, jj, ii]), (int(jj), int(ii))

    pairs = {"les100m": [], "les1km": [], "d04": []}
    for p in sorted(glob.glob("sidequest_les100m/prepare_npz_les100m/agg1km/a_lesmyj_*.npz")):
        stamp = _STAMP.search(os.path.basename(p)).group(1)
        if stamp[11:13] != "00":
            continue
        key = "{}-{}-{}T{}".format(stamp[:4], stamp[4:6], stamp[6:8], stamp[9:11])
        if key not in obs:
            continue
        ou, ov = obs[key][2], obs[key][3]
        if ou is None or (isinstance(ou, float) and np.isnan(ou)):
            continue
        u1, v1, u2, v2 = read_les(stamp)
        ou, ov = obs[key][2], obs[key][3]
        pairs["les100m"].append((key, u1, v1, ou, ov))
        pairs["les1km"].append((key, u2, v2, ou, ov))
        d = read_d04(stamp)
        if d is not None:
            pairs["d04"].append((key, d[0], d[1], ou, ov))

    # 0730 窗口的 d04/旗舰/y0:取 7a per_hour 同小时
    m7 = json.load(open(args.main_7a))
    ph = {r["hour"]: r for r in m7["per_hour"]}
    pairs7 = {"d04": [], "p4_27to1_reg": [], "y0_main": []}
    for r in m7["per_hour"]:
        key = r["hour"]
        if key not in obs:
            continue
        ou, ov = obs[key][2], obs[key][3]
        if np.isnan(ou):
            continue
        pairs7["d04"].append((key, r["truth_u"], r["truth_v"], ou, ov))
        pairs7["p4_27to1_reg"].append((key, r["model_u"], r["model_v"], ou, ov))
        pairs7["y0_main"].append((key, r["y0_u"], r["y0_v"], ou, ov))

    def win(name, lst, lo, hi):
        return [p for p in lst if lo <= p[0][:10] <= hi]

    out = {"obs_csv": args.obs_csv, "station": {"lat": STATION_LAT, "lon": STATION_LON,
            "fine_cell": [int(j), int(i)], "agg_cell": [int(aj), int(ai)]}}
    out["c1"] = {}
    for wname, lo, hi in [("w0713", "2020-07-13", "2020-07-14"), ("w0730", "2020-07-30", "2020-07-31")]:
        out["c1"][wname] = {
            "les100m": mets(win(wname, pairs["les100m"], lo, hi)),
            "les1km": mets(win(wname, pairs["les1km"], lo, hi)),
            "d04": mets(win(wname, pairs["d04"], lo, hi) or win(wname, pairs7["d04"], lo, hi)),
        }
    # C1 判读:LES1km vs d04(0730 窗,块=日)
    a = win("w0730", pairs["les1km"], "2020-07-30", "2020-07-31")
    bd = {q[0]: q for q in win("w0730", pairs7["d04"], "2020-07-30", "2020-07-31")}
    a = [p for p in a if p[0] in bd]
    out["c1"]["boot_les1km_vs_d04_w0730"] = boot_day(a, [bd[p[0]] for p in a])

    # ---------- C2:A1 test 窗口 ----------
    from les_train_common import (load_les100m_config, make_dataloaders_les100m)
    from agl_eval_common import load_norm_sigma

    def split_denorm(t, levels, sigma):
        """标准化状态张量 -> 物理 (u,v,w,u10,v10)(canvas 上;71 号原版复制)。"""
        n = len(levels)
        u = t[0:n] * sigma['u']
        v = t[n:2 * n] * sigma['v']
        w = t[2 * n:2 * n + sigma['w'].shape[0]] * sigma['w']
        u10 = t[-2] * sigma['u10']
        v10 = t[-1] * sigma['v10']
        return u, v, w, u10, v10
    from src.dl_model.regression_wrapper import RegressionModel
    from src.utils.random_seed_helper import set_seeds

    config = load_les100m_config(args.a1_config)
    device = torch.device(args.device)
    set_seeds(config.train.seed)
    config.data.hr_data_shape = [253, 253]
    config.data.hr_cropped_shape = [253, 253]
    loader = make_dataloaders_les100m(config, kinds=["test"])["test"]
    ds = loader.dataset
    sigma = load_norm_sigma(os.path.join(config.data.statics_dir, "normalize_config.json"),
                            config.data.scheme, list(config.data.target_levels))
    model = RegressionModel(config.model).to(device)
    ck = torch.load(args.a1_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ck["model_state_dict"] if isinstance(ck, dict) and "model_state_dict" in ck else ck)
    model.eval()

    pairsA = []
    cursor = 0
    for batch in loader:
        y0 = batch["y0"].to(device)
        with torch.no_grad():
            pred, _ = model.sample_y1_bare_diffusion(y0=pad16(y0), y_cond=pad16(batch["x"].to(device)),
                                                     add_noise=False)
        pred = pred.detach().cpu()
        for k in range(pred.shape[0]):
            stamp = _STAMP.search(os.path.basename(ds.ps[cursor + k])).group(1)
            if stamp[11:13] != "00":
                continue
            key = "{}-{}-{}T{}".format(stamp[:4], stamp[4:6], stamp[6:8], stamp[9:11])
            if key not in obs:
                continue
            ou, ov = obs[key][2], obs[key][3]
            if np.isnan(ou):
                continue
            for name, t in (("a1", pred[k]), ("a0_y0", batch["y0"][k])):
                _, _, _, u10, v10 = split_denorm(t, list(config.data.target_levels), sigma)
                u10 = np.asarray(u10)[:252, :252]; v10 = np.asarray(v10)[:252, :252]
                pairsA.append((name, key, float(u10[j, i]), float(v10[j, i]), ou, ov))
        cursor += pred.shape[0]
    out["c2"] = {
        "a1": mets([p[1:] for p in pairsA if p[0] == "a1"]),
        "a0_y0": mets([p[1:] for p in pairsA if p[0] == "a0_y0"]),
        "p4_27to1_reg": mets(win("c2", pairs7["p4_27to1_reg"], "2020-07-30", "2020-07-31")),
        "d04": mets(win("c2", pairs7["d04"], "2020-07-30", "2020-07-31")),
        "les100m": mets(win("c2", pairs["les100m"], "2020-07-30", "2020-07-31")),
        "les1km": mets(win("c2", pairs["les1km"], "2020-07-30", "2020-07-31")),
        "y0_main": mets(win("c2", pairs7["y0_main"], "2020-07-30", "2020-07-31")),
    }
    a1 = [(p[1], p[2], p[3], p[4], p[5]) for p in pairsA if p[0] == "a1"]
    flg = {q[0]: q for q in pairs7["p4_27to1_reg"]}
    both = [p for p in a1 if p[0] in flg]
    out["c2"]["boot_a1_vs_flagship"] = boot_day(both, [flg[p[0]] for p in both])

    with open(args.out, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=float)
    print("written:", args.out)
    print(json.dumps({k: out[k] for k in ("c1", "c2")}, ensure_ascii=False, indent=1, default=float)[:3000])


if __name__ == "__main__":
    main()
