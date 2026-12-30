"""02_multistation_obs_eval.py — 多在站观测验证(协议: docs/预登记_多站观测验证.md)

在主线 test 6 日上,对可得性审计合格的 NOAA ISD 站,逐时比较
y0 插值 / 确定性模型(p4_27to1_reg) / d04 真值。
与 7a 的 112_obs_check.py 共用同一推理链与 y0 勘误口径,只把单站循环扩为多站。
不重训、不用观测调参。秒级产物写 --out(默认 new/multistation_obs/results/)。

用法(服务器,仓库根):
  python new/multistation_obs/scripts/02_multistation_obs_eval.py --device cpu
"""
import argparse
import collections
import csv
import datetime as dt
import importlib.util
import json
import math
import os
import re
import sys

import numpy as np
import torch

TEST_DAYS = ["2020-07-16", "2020-07-17", "2020-07-18", "2020-07-19",
             "2020-07-30", "2020-07-31"]
TEST_HOURS = [f"{d}T{h:02d}" for d in TEST_DAYS for h in range(24)]


def load_84():
    spec = importlib.util.spec_from_file_location(
        "ev84", os.path.join("scripts", "outline", "84_ensemble_eval.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def wind_parts(row):
    parts = (row.get("WND") or "").split(",")
    if len(parts) < 5:
        return None
    d, dq, typ, s10, sq = parts[:5]
    try:
        s = float(s10) / 10.0
    except ValueError:
        return None
    return {"dir": d, "dir_qc": dq, "type": typ, "spd": s, "spd_qc": sq,
            "dir_valid": d != "999", "spd_valid": sq == "1" and s < 89.9}


def select_hourly(path):
    """预登记 §2: 秒=0, FM-15 优先 FM-12, 同类型取后一条; 返回 {local_hour: wind_parts}."""
    best = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            try:
                t = dt.datetime.strptime(r["DATE"], "%Y-%m-%dT%H:%M:%S") + dt.timedelta(hours=8)
            except (ValueError, TypeError):
                continue
            key = t.strftime("%Y-%m-%dT%H")
            if key not in TEST_HOURS or t.minute != 0 or r.get("REPORT_TYPE") not in ("FM-15", "FM-12"):
                continue
            w = wind_parts(r)
            if w is None:
                continue
            rank = 0 if r["REPORT_TYPE"] == "FM-15" else 1
            if key not in best or rank <= best[key][0]:
                best[key] = (rank, w, r)
    return {k: v[1] for k, v in best.items()}


def uv(spd, direction):
    rad = math.radians(direction)
    return -spd * math.sin(rad), -spd * math.cos(rad)


def rmse_vec(rows, arm):
    if not rows:
        return float("nan")
    e = [(r[arm + "_u"] - r["obs_u"]) ** 2 + (r[arm + "_v"] - r["obs_v"]) ** 2 for r in rows]
    return float(math.sqrt(np.mean(e)))


def speed_stats(rows, arm):
    obs = np.array([r["obs_spd"] for r in rows], dtype=float)
    mod = np.array([math.hypot(r[arm + "_u"], r[arm + "_v"]) for r in rows], dtype=float)
    # 标量指标用全部共享小时(方向无效时也能算风速);行里若没有方向,用 obs_spd 对齐。
    return {"bias": float((mod - obs).mean()), "mae": float(np.abs(mod - obs).mean()),
            "mean_spd": float(mod.mean()), "mean_obs_spd": float(obs.mean())}


def delta(rows, a, b):
    return rmse_vec(rows, a) - rmse_vec(rows, b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="p4_27to1_reg")
    ap.add_argument("--isd_dir", default="new/multistation_obs/data")
    ap.add_argument("--audit", default="new/multistation_obs/results/station_availability_audit.json")
    ap.add_argument("--out", default="new/multistation_obs/results/multistation_obs.json")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    audit = json.load(open(args.audit))
    stations = [s for s in audit["stations"] if s.get("eligible")]
    assert len(stations) >= 2, "eligible stations < 2: stop and report, do not extend window"
    print("eligible stations:", [(s["station_id"], s["name"]) for s in stations])

    obsw = {}
    for s in stations:
        w = select_hourly(os.path.join(args.isd_dir, s["station_id"] + ".csv"))
        obsw[s["station_id"]] = w
    speed_sets = [{k for k, w in obsw[s].items() if w["spd_valid"]} for s in obsw]
    common = sorted(set.intersection(*speed_sets))
    print("common speed hours:", len(common), "expected 143 (7a frame)")
    # 与 7a 的 143 小时帧一致性自查
    if os.path.exists("results/phase4/obs_check.json"):
        old = json.load(open("results/phase4/obs_check.json"))
        oldh = sorted(r["hour"] for r in old["per_hour"])
        assert common == oldh, ("common hours != 7a 143h frame", len(common), len(oldh))

    # 站点 -> 最近 1 km 质量格
    with np.load("results/outline/statics.npz") as f:
        xlat = np.asarray(f["xlat_fine"], dtype=np.float64)
        xlong = np.asarray(f["xlong_fine"], dtype=np.float64)

    cells = {}
    for s in stations:
        i, j = s["nearest_cell_ij"]
        cells[s["station_id"]] = (int(i), int(j))

    ev = load_84()
    EV90 = ev.ev90()
    device = torch.device(args.device)
    cfg_path, ckpt_path = ev.tag_paths(args.tag)
    config = ev.load_dataset_config(cfg_path)
    loader = ev.build_loader(config, "test")
    static_ctx = ev.build_static_ctx(config, device)
    reg = ev.load_reg_model(config, device, ckpt_path)
    predict = ev.predictor_reg(reg)
    sigma = static_ctx["sigma"]
    levels = list(config.data.target_levels)
    ds = loader.dataset
    Hc, Wc = 100, 121
    mass_shape = (Hc - 1, Wc - 1)

    # rows[station][hour] = obs + arms
    rows = {s["station_id"]: {} for s in stations}
    stamp_re = re.compile(r"(\d{8}T\d{6})")
    cursor = 0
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
                if key not in common:
                    continue

                def fields(tensor, is_y0=False):
                    if is_y0:
                        u, v, w, u10, v10 = ev.split_denorm_y0(tensor, levels, sigma)
                    else:
                        u, v, w, u10, v10 = EV90.split_denorm(tensor, levels, sigma)
                    return ev.destagger_canvas(u.numpy(), v.numpy(), w.numpy(),
                                               u10.numpy(), v10.numpy(), mass_shape=mass_shape)

                fm = fields(torch.from_numpy(samples[0, k]))
                ft = fields(y[k])
                fy = fields(y0u[k], is_y0=True)
                for s in stations:
                    sid = s["station_id"]
                    w = obsw[sid][key]
                    i, j = cells[sid]
                    row = {"station": sid, "hour": key, "day": key[:10],
                           "obs_spd": w["spd"], "obs_dir": int(w["dir"]) if w["dir_valid"] else None}
                    if w["dir_valid"]:
                        ou, ov = uv(w["spd"], int(w["dir"]))
                        row["obs_u"], row["obs_v"] = ou, ov
                    else:
                        row["obs_u"], row["obs_v"] = None, None
                    for arm, fld in (("model", fm), ("truth", ft), ("y0", fy)):
                        row[arm + "_u"] = float(fld[3][i, j])
                        row[arm + "_v"] = float(fld[4][i, j])
                    rows[sid][key] = row
            cursor += samples.shape[1]
    print("inference frames:", cursor)

    # 数据集完整性断言:每站共享小时齐全
    for s in stations:
        assert set(rows[s["station_id"]]) == set(common), (s["station_id"], len(rows[s["station_id"]]))
    assert cursor == 144
    assert len(common) == 143

    arms = ["model", "truth", "y0"]
    pair_defs = {"d1_y0_minus_model": ("y0", "model"),
                 "d2_truth_minus_model": ("truth", "model"),
                 "d3_y0_minus_truth": ("y0", "truth")}

    # 每站明细行: 标量用全部 143; 矢量只取方向有效
    by_station = {}
    for s in stations:
        sid = s["station_id"]
        allrows = [rows[sid][k] for k in common]
        vr = [r for r in allrows if r["obs_dir"] is not None]
        by_station[sid] = {"all": allrows, "vec": vr,
                           "n_hours": len(allrows), "n_vec": len(vr)}
        print(sid, "n_hours", len(allrows), "n_vec", len(vr))

    # 逐站点估计
    per = {}
    for s in stations:
        sid = s["station_id"]
        allrows, vr = by_station[sid]["all"], by_station[sid]["vec"]
        rec = {"station_id": sid, "name": s["name"], "icao": s["icao"],
               "cell": [int(s["nearest_cell_ij"][0]), int(s["nearest_cell_ij"][1])],
               "dist_km": s["nearest_cell_dist_km"], "n_hours": len(allrows),
               "n_vec": len(vr), "n_vec_expected": len(vr),
               "rmse_vec": {a: rmse_vec(vr, a) for a in arms},
               "spd_bias": {}, "spd_mae": {}, "mean_spd": {},
               "mean_obs_spd": float(np.mean([r["obs_spd"] for r in allrows])),
               "bootstrap": {}}
        for a in arms:
            st = speed_stats(allrows, a)
            rec["spd_bias"][a] = st["bias"]
            rec["spd_mae"][a] = st["mae"]
            rec["mean_spd"][a] = st["mean_spd"]
        # 描述性相关/方向误差(仅说明,不作判读)
        for a in arms:
            rec.setdefault("corr_u", {})[a] = float(np.corrcoef(
                [r[a + "_u"] for r in vr], [r["obs_u"] for r in vr])[0, 1])
            rec.setdefault("corr_v", {})[a] = float(np.corrcoef(
                [r[a + "_v"] for r in vr], [r["obs_v"] for r in vr])[0, 1])
        per[sid] = rec

    # 汇总点估计
    allvec = [r for s in stations for r in by_station[s["station_id"]]["vec"]]
    allscalar = [r for s in stations for r in by_station[s["station_id"]]["all"]]

    def pooled_rmse(rows, a):
        return rmse_vec(rows, a)

    def eqw(rows_list, a):
        return float(np.mean([rmse_vec(r, a) for r in rows_list]))

    pool = {"n_hours": len(allscalar), "n_vec": len(allvec),
            "n_by_station": {s["station_id"]: by_station[s["station_id"]]["n_vec"] for s in stations},
            "rmse_vec": {a: pooled_rmse(allvec, a) for a in arms},
            "spd_bias": {}, "spd_mae": {}}
    for a in arms:
        st = speed_stats(allscalar, a)
        pool["spd_bias"][a], pool["spd_mae"][a] = st["bias"], st["mae"]
        pool["mean_spd"] = pool.get("mean_spd", {})
        pool["mean_spd"][a] = st["mean_spd"]
    pool["mean_obs_spd"] = float(np.mean([r["obs_spd"] for r in allscalar]))

    eqwrec = {"n_stations": len(stations),
              "rmse_vec": {}, "rmse_vec_min": {}, "rmse_vec_max": {}}
    for a in arms:
        vals = [per[s["station_id"]]["rmse_vec"][a] for s in stations]
        eqwrec["rmse_vec"][a] = float(np.mean(vals))
        eqwrec["rmse_vec_min"][a] = float(np.min(vals))
        eqwrec["rmse_vec_max"][a] = float(np.max(vals))

    # 点估计 Δ
    for sid in per:
        vr = by_station[sid]["vec"]
        for name, (a, b) in pair_defs.items():
            per[sid]["bootstrap"][name] = {"point": float(delta(vr, a, b))}
    for name, (a, b) in pair_defs.items():
        pool.setdefault("bootstrap", {})[name] = {
            "point": float(pooled_rmse(allvec, a) - pooled_rmse(allvec, b))}
        eqwrec.setdefault("bootstrap", {})[name] = {
            "point": float(eqw([by_station[s["station_id"]]["vec"] for s in stations], a)
                           - eqw([by_station[s["station_id"]]["vec"] for s in stations], b))}

    # 日块 bootstrap(同一 replicate 三站共用抽到的日), 2000 次, seed 0
    rng = np.random.default_rng(args.seed)
    days = TEST_DAYS
    by_day = {sid: {d: [r for r in by_station[sid]["vec"] if r["day"] == d] for d in days}
              for sid in by_station}
    draws = {sid: {name: [] for name in pair_defs} for sid in by_station}
    draws["__pool__"] = {name: [] for name in pair_defs}
    draws["__eqw__"] = {name: [] for name in pair_defs}
    n_boot = args.n_boot
    for _ in range(n_boot):
        sel = rng.integers(0, len(days), size=len(days))
        dsel = [days[i] for i in sel]
        rep = {}
        for s in stations:
            sid = s["station_id"]
            rr = [r for d in dsel for r in by_day[sid][d]]
            rep[sid] = rr
            for name, (a, b) in pair_defs.items():
                # 某 replicate 若该站没有矢量时次(概率极低),记 nan; CI 用 nanpercentile
                draws[sid][name].append(delta(rr, a, b) if rr else float("nan"))
        pool_rr = [r for s in stations for r in rep[s["station_id"]]]
        for name, (a, b) in pair_defs.items():
            draws["__pool__"][name].append(
                pooled_rmse(pool_rr, a) - pooled_rmse(pool_rr, b) if pool_rr else float("nan"))
            vals = [rmse_vec(rep[s["station_id"]], a) - rmse_vec(rep[s["station_id"]], b)
                    if rep[s["station_id"]] else float("nan") for s in stations]
            draws["__eqw__"][name].append(float(np.nanmean(vals)))

    def ci(d):
        arr = np.asarray(d, dtype=float)
        return [float(np.nanpercentile(arr, 2.5)), float(np.nanpercentile(arr, 97.5))]

    for sid in per:
        for name in pair_defs:
            per[sid]["bootstrap"][name]["ci95"] = ci(draws[sid][name])
            per[sid]["bootstrap"][name]["n_valid_boot"] = int(np.sum(np.isfinite(draws[sid][name])))
    for name in pair_defs:
        pool["bootstrap"][name]["ci95"] = ci(draws["__pool__"][name])
        pool["bootstrap"][name]["n_valid_boot"] = int(np.sum(np.isfinite(draws["__pool__"][name])))
        eqwrec["bootstrap"][name]["ci95"] = ci(draws["__eqw__"][name])
        eqwrec["bootstrap"][name]["n_valid_boot"] = int(np.sum(np.isfinite(draws["__eqw__"][name])))

    # 完整输出
    out = {
        "pre_registered": "docs/预登记_多站观测验证.md",
        "obs_source": "NOAA ISD hourly PDS 2020, project self-downloaded; not provided by supervisor",
        "source_identity": "airport/weather-station observations, NOT model output; LES not used",
        "tag": args.tag, "ckpt": ckpt_path, "y0_denorm": "split_denorm_y0 (2026-12-23 erratum)",
        "window_local": {"days": TEST_DAYS, "test_hours": 144},
        "n_common_hours": len(common), "common_hours": common,
        "n_stations": len(stations),
        "selection": "availability audit only (see docs/预登记_多站观测验证.md and station_availability_audit.json)",
        "bootstrap": {"block": "day", "n_blocks": 6, "n_boot": n_boot, "seed": args.seed,
                      "draws": "same resampled day set for all stations within a replicate",
                      "ci": "2.5/97.5 percentile"},
        "stations": per, "pooled": pool, "equal_weight": eqwrec,
        "per_hour": [r for s in stations for r in by_station[s["station_id"]]["all"]],
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    slim = {k: v for k, v in out.items() if k not in ("per_hour", "common_hours")}
    print(json.dumps(slim, indent=1, ensure_ascii=False))
    print("写出", args.out)


if __name__ == "__main__":
    main()
