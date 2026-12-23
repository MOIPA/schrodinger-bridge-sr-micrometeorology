"""112_obs_check.py — 最小实测检验(预登记:docs/预登记_最小实测检验.md)

宝安机场站(NOAA ISD 59493099999)逐时 10 m 风观测 vs 三方:
  model(p4_27to1_reg)/ d04 truth / y0 插值基线(勘误后 denorm)。
单格 (i=64, j=30) × 主线 test 6 日逐时配对;块(日)bootstrap 两两差。

红线:观测为项目自下载的 NOAA 公开数据(非老师提供);
y0 的 10 m 反归一化走 split_denorm_y0(2026-12-23 勘误口径)。
"""
import argparse
import csv
import datetime as dt
import importlib.util
import json
import os
import re
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())


def load_84():
    """84_ensemble_eval.py 文件名以数字开头,importlib 载入以复用其取数/预测/反归一化链。"""
    spec = importlib.util.spec_from_file_location(
        "ev84", os.path.join("scripts", "outline", "84_ensemble_eval.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def parse_obs(csv_path, tz_shift_h=8):
    """ISD 逐时观测 -> {本地 'YYYY-MM-DDTHH': (spd, dir, u, v, spd_qc, dir_valid)}。

    WND = '方向,方向QC,类型,速度*10,速度QC';999 方向 = 静风/变向(速度仍有效)。
    时间 UTC -> 本地 = +8 h(气温日循环已独立验证)。
    """
    out = {}
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            try:
                d, dq, _typ, s10, sq = r["WND"].split(",")
                spd = int(s10) / 10.0
            except ValueError:
                continue
            if sq != "1" or spd >= 89.9 or int(r["DATE"][:4]) != 2020:
                continue
            t_utc = dt.datetime.strptime(r["DATE"], "%Y-%m-%dT%H:%M:%S")
            t_loc = t_utc + dt.timedelta(hours=tz_shift_h)
            key = t_loc.strftime("%Y-%m-%dT%H")
            dd = int(d)
            dir_valid = dd != 999
            if dir_valid:
                rad = np.deg2rad(dd)
                u = -spd * np.sin(rad)
                v = -spd * np.cos(rad)
            else:
                u, v = np.nan, np.nan
            out[key] = (spd, dd if dir_valid else None, u, v)
    return out


def main():
    ap = argparse.ArgumentParser(description="宝安站 10 m 风最小实测检验(预登记口径)")
    ap.add_argument("--tag", default="p4_27to1_reg")
    ap.add_argument("--obs_csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--station_lat", type=float, default=22.639258)
    ap.add_argument("--station_lon", type=float, default=113.810664)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ev = load_84()
    EV90 = ev.ev90()
    device = torch.device(args.device)

    cfg_path, ckpt_path = ev.tag_paths(args.tag)
    config = ev.load_dataset_config(cfg_path)
    loader = ev.build_loader(config, "test")
    static_ctx = ev.build_static_ctx(config, device)
    reg = ev.load_reg_model(config, device, ckpt_path)
    predict = ev.predictor_reg(reg)

    statics = static_ctx["statics"]
    sigma = static_ctx["sigma"]
    levels = list(config.data.target_levels)
    canvas_shape = getattr(statics, "canvas_shape", (100, 121))
    Hc, Wc = int(canvas_shape[0]), int(canvas_shape[1])
    mass_shape = (Hc - 1, Wc - 1)

    # 站点 -> 质量网格 (99,120) 最近格
    with np.load(os.path.join(config.data.statics_dir, "statics.npz")) as f:
        xlat = np.asarray(f["xlat_fine"], dtype=np.float64)
        xlong = np.asarray(f["xlong_fine"], dtype=np.float64)
        water = np.asarray(f["water_fine"], dtype=np.float32)
        urban = np.asarray(f["urban_fine"], dtype=np.float32)
    si, sj = np.unravel_index(
        np.argmin((xlat - args.station_lat) ** 2 + (xlong - args.station_lon) ** 2),
        xlat.shape)
    dist_km = float(np.hypot((xlat[si, sj] - args.station_lat) * 111.32,
                             (xlong[si, sj] - args.station_lon)
                             * 111.32 * np.cos(np.deg2rad(args.station_lat))))
    print("station cell (i,j)=({},{}) lat/lon={:.4f}/{:.4f} dist≈{:.2f} km "
          "water={:.2f} urban={:.2f}".format(
              si, sj, xlat[si, sj], xlong[si, sj], dist_km,
              float(water[si, sj]), float(urban[si, sj])))

    obs = parse_obs(args.obs_csv)
    print("obs parsed:", len(obs), "local hours (2020, spd QC=1)")

    stamp_re = re.compile(r"(\d{8}T\d{6})")
    rows = []  # 每小时一条:三方 + obs
    cursor = 0
    ds = loader.dataset
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            x = batch["x"].to(device)
            y = batch["y"]
            y0 = batch["y0"].to(device)
            samples = predict(bi, EV90.pad16(y0), EV90.pad16(x))
            samples = samples[:, :, :, :Hc, :Wc].detach().cpu().float().numpy()
            y0u = y0[:, :, :Hc, :Wc].detach().cpu()
            for k in range(samples.shape[1]):
                stamp = stamp_re.search(os.path.basename(ds.ps[cursor + k])).group(1)
                t = dt.datetime.strptime(stamp, "%Y%m%dT%H%M%S")
                key = t.strftime("%Y-%m-%dT%H")
                if key not in obs:
                    continue
                spd_o, dir_o, u_o, v_o = obs[key]

                def tenm(tensor, fixed_y0=False):
                    if fixed_y0:
                        u, v, w, u10, v10 = ev.split_denorm_y0(tensor, levels, sigma)
                    else:
                        u, v, w, u10, v10 = EV90.split_denorm(tensor, levels, sigma)
                    m = ev.destagger_canvas(u.numpy(), v.numpy(), w.numpy(),
                                            u10.numpy(), v10.numpy(),
                                            mass_shape=mass_shape)
                    return float(m[3][si, sj]), float(m[4][si, sj])

                mu, mv = tenm(torch.from_numpy(samples[0, k]))
                tu, tv = tenm(y[k])
                yu, yv = tenm(y0u[k], fixed_y0=True)
                rows.append({
                    "hour": key, "day": key[:10],
                    "obs_u": float(u_o), "obs_v": float(v_o), "obs_spd": float(spd_o),
                    "obs_dir": dir_o,
                    "model_u": mu, "model_v": mv,
                    "truth_u": tu, "truth_v": tv,
                    "y0_u": yu, "y0_v": yv,
                })
            cursor += samples.shape[1]
    print("matched hours:", len(rows), "of test 144")

    # ---- 指标(预登记 §5/§6)----
    vec_ok = [r for r in rows if r["obs_dir"] is not None]  # 矢量指标需方向

    def se_vec(party):
        return np.array([(r[party + "_u"] - r["obs_u"]) ** 2
                         + (r[party + "_v"] - r["obs_v"]) ** 2 for r in vec_ok])

    def spd(party):
        return np.array([np.hypot(r[party + "_u"], r[party + "_v"]) for r in rows])

    def rmse(party):
        return float(np.sqrt(se_vec(party).mean()))

    parties = ["model", "truth", "y0"]
    out = {
        "pre_registered": "docs/预登记_最小实测检验.md",
        "obs_source": "NOAA ISD 59493099999 (BAOAN INTERNATIONAL, CH), 2020 hourly, "
                      "spd QC=1; UTC+8; 项目自行下载公开数据,非老师提供",
        "station": {"lat": args.station_lat, "lon": args.station_lon,
                    "cell": [int(si), int(sj)],
                    "cell_lat": float(xlat[si, sj]), "cell_lon": float(xlong[si, sj]),
                    "dist_km": dist_km,
                    "water": float(water[si, sj]), "urban": float(urban[si, sj])},
        "tag": args.tag, "ckpt": ckpt_path,
        "n_hours_test": 144, "n_matched": len(rows),
        "n_vec": len(vec_ok),
        "y0_denorm": "split_denorm_y0 (勘误 2026-12-23 口径)",
        "rmse_vec": {p: rmse(p) for p in parties},
        "spd_bias": {p: float((spd(p) - np.array([r["obs_spd"] for r in rows])).mean())
                     for p in parties},
        "spd_mae": {p: float(np.abs(spd(p)
                         - np.array([r["obs_spd"] for r in rows])).mean())
                    for p in parties},
    }

    # 分层:弱 4 日(16-19)vs 强 2 日(30/31)
    strata = {}
    for name, days in (("weak_4d", ("2020-07-16", "2020-07-17", "2020-07-18",
                                    "2020-07-19")),
                       ("strong_2d", ("2020-07-30", "2020-07-31"))):
        sub = [r for r in vec_ok if r["day"] in days]
        sub_rows = [r for r in rows if r["day"] in days]
        if sub:
            strata[name] = {
                "n": len(sub),
                "rmse_vec": {p: float(np.sqrt(np.mean(
                    [(r[p + "_u"] - r["obs_u"]) ** 2 + (r[p + "_v"] - r["obs_v"]) ** 2
                     for r in sub]))) for p in parties},
                "spd_bias": {p: float(np.mean(
                    [np.hypot(r[p + "_u"], r[p + "_v"]) - r["obs_spd"]
                     for r in sub_rows])) for p in parties},
            }
    out["strata"] = strata

    # ---- 块 bootstrap(块 = 日,6 块)----
    days = sorted({r["day"] for r in vec_ok})
    by_day = {d: [r for r in vec_ok if r["day"] == d] for d in days}
    rng = np.random.default_rng(args.seed)
    pairs = {"d1_y0_minus_model": ("y0", "model"),
             "d2_truth_minus_model": ("truth", "model"),
             "d3_y0_minus_truth": ("y0", "truth")}

    def day_rmse(day_list, party):
        errs = [(r[party + "_u"] - r["obs_u"]) ** 2 + (r[party + "_v"] - r["obs_v"]) ** 2
                for r in day_list]
        return np.sqrt(np.mean(errs)) if errs else np.nan

    boot = {}
    n_draws = args.n_boot
    for name, (a, b) in pairs.items():
        diffs = []
        for _ in range(n_draws):
            sel = rng.choice(len(days), size=len(days), replace=True)
            # 块 bootstrap:抽日(有放回),日内逐时 SSE 聚合后开方
            sse_a, sse_b, n_tot = 0.0, 0.0, 0
            for d in sel:
                rr = by_day[days[d]]
                sse_a += sum((r[a + "_u"] - r["obs_u"]) ** 2
                             + (r[a + "_v"] - r["obs_v"]) ** 2 for r in rr)
                sse_b += sum((r[b + "_u"] - r["obs_u"]) ** 2
                             + (r[b + "_v"] - r["obs_v"]) ** 2 for r in rr)
                n_tot += len(rr)
            ra_m = np.sqrt(sse_a / n_tot)
            rb_m = np.sqrt(sse_b / n_tot)
            diffs.append(ra_m - rb_m)
        diffs = np.array(diffs)
        boot[name] = {
            "point": float(day_rmse([r for d in days for r in by_day[d]], a)
                           - day_rmse([r for d in days for r in by_day[d]], b)),
            "ci95": [float(np.percentile(diffs, 2.5)),
                     float(np.percentile(diffs, 97.5))],
            "n_boot": n_draws, "seed": args.seed, "block": "day",
            "note": "Δ = RMSE({}) − RMSE({});CI 不含 0 ⇒ 显著".format(a, b)}
    out["bootstrap"] = boot

    out["per_hour"] = rows
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    slim = {k: v for k, v in out.items() if k != "per_hour"}
    print(json.dumps(slim, indent=1, ensure_ascii=False))
    print("写出", args.out)


if __name__ == "__main__":
    main()
