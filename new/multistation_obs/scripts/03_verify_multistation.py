"""03_verify_multistation.py — 对 multistation_obs.json 做独立复算与 7a 对齐核对。

1) 从 per_hour 明细重算逐站/池化/等权 RMSE、bias、MAE 与配对差,必须与 JSON 一致;
2) 用同一预登记日块 bootstrap(2000 次、seed 0)独立重跑,CI 必须一致;
3) 宝安子集与既有 results/phase4/obs_check.json 的逐时/汇总数字必须一致(流水线回归);
4) 导出 report 表格用的 CSV。
"""
import json, math, os
import numpy as np

DAYS = ["2020-07-16", "2020-07-17", "2020-07-18", "2020-07-19", "2020-07-30", "2020-07-31"]
ARMS = ["model", "truth", "y0"]
PAIRS = {"d1_y0_minus_model": ("y0", "model"),
         "d2_truth_minus_model": ("truth", "model"),
         "d3_y0_minus_truth": ("y0", "truth")}
J = "new/multistation_obs/results/multistation_obs.json"


def rmse(rows, a):
    return math.sqrt(np.mean([(r[a + "_u"] - r["obs_u"]) ** 2 +
                              (r[a + "_v"] - r["obs_v"]) ** 2 for r in rows]))


def main():
    d = json.load(open(J))
    ph = d["per_hour"]
    sids = list(d["stations"].keys())
    vec = {s: [r for r in ph if r["station"] == s and r["obs_dir"] is not None] for s in sids}
    allr = {s: [r for r in ph if r["station"] == s] for s in sids}
    maxerr = 0.0
    for s in sids:
        for a in ARMS:
            maxerr = max(maxerr, abs(rmse(vec[s], a) - d["stations"][s]["rmse_vec"][a]))
            st = d["stations"][s]
            maxerr = max(maxerr, abs((np.mean([math.hypot(r[a+"_u"], r[a+"_v"]) for r in allr[s]])
                                      - np.mean([r["obs_spd"] for r in allr[s]])) - st["spd_bias"][a]))
            maxerr = max(maxerr, abs(np.mean([abs(math.hypot(r[a+"_u"], r[a+"_v"]) - r["obs_spd"])
                                              for r in allr[s]]) - st["spd_mae"][a]))
        for name, (a, b) in PAIRS.items():
            maxerr = max(maxerr, abs((rmse(vec[s], a) - rmse(vec[s], b))
                                     - d["stations"][s]["bootstrap"][name]["point"]))
    aall = [r for s in sids for r in vec[s]]
    for a in ARMS:
        maxerr = max(maxerr, abs(rmse(aall, a) - d["pooled"]["rmse_vec"][a]))
    for name, (a, b) in PAIRS.items():
        maxerr = max(maxerr, abs((rmse(aall, a) - rmse(aall, b))
                                 - d["pooled"]["bootstrap"][name]["point"]))
        eq = np.mean([rmse(vec[s], a) - rmse(vec[s], b) for s in sids])
        maxerr = max(maxerr, abs(eq - d["equal_weight"]["bootstrap"][name]["point"]))
    print("max |recomputed - json| =", maxerr)
    assert maxerr < 1e-12

    # independent bootstrap (same protocol/seed)
    rng = np.random.default_rng(d["bootstrap"]["seed"])
    by_day = {s: {day: [r for r in vec[s] if r["day"] == day] for day in DAYS} for s in sids}
    dr = {s: {n: [] for n in PAIRS} for s in sids}
    dr["pool"] = {n: [] for n in PAIRS}
    dr["eqw"] = {n: [] for n in PAIRS}
    for _ in range(d["bootstrap"]["n_boot"]):
        sel = rng.integers(0, 6, size=6)
        dsel = [DAYS[i] for i in sel]
        rep = {s: [r for day in dsel for r in by_day[s][day]] for s in sids}
        for s in sids:
            for n, (a, b) in PAIRS.items():
                dr[s][n].append(rmse(rep[s], a) - rmse(rep[s], b))
        poolr = [r for s in sids for r in rep[s]]
        for n, (a, b) in PAIRS.items():
            dr["pool"][n].append(rmse(poolr, a) - rmse(poolr, b))
            dr["eqw"][n].append(np.mean([rmse(rep[s], a) - rmse(rep[s], b) for s in sids]))
    cimax = 0.0
    for s in sids:
        for n in PAIRS:
            ci = [float(np.percentile(dr[s][n], 2.5)), float(np.percentile(dr[s][n], 97.5))]
            cimax = max(cimax, abs(ci[0] - d["stations"][s]["bootstrap"][n]["ci95"][0]),
                        abs(ci[1] - d["stations"][s]["bootstrap"][n]["ci95"][1]))
    for n in PAIRS:
        for key, tgt in (("pool", d["pooled"]), ("eqw", d["equal_weight"])):
            ci = [float(np.percentile(dr[key][n], 2.5)), float(np.percentile(dr[key][n], 97.5))]
            cimax = max(cimax, abs(ci[0] - tgt["bootstrap"][n]["ci95"][0]),
                        abs(ci[1] - tgt["bootstrap"][n]["ci95"][1]))
    print("max |recomputed bootstrap CI - json| =", cimax)
    assert cimax < 1e-10

    # pipeline regression: Baoan must reproduce 7a exactly
    old = json.load(open("results/phase4/obs_check.json"))
    s = "59493099999"
    for a in ARMS:
        assert abs(rmse(vec[s], a) - old["rmse_vec"][a]) < 1e-12
    maxph = 0.0
    oldby = {r["hour"]: r for r in old["per_hour"]}
    for r in allr[s]:
        q = oldby[r["hour"]]
        for a in ARMS:
            maxph = max(maxph, abs(r[a + "_u"] - q[a + "_u"]), abs(r[a + "_v"] - q[a + "_v"]))
        maxph = max(maxph, abs(r["obs_spd"] - q["obs_spd"]))
    print("Baoan vs 7a: max |per-hour diff| =", maxph)
    assert maxph < 1e-6
    print("7a reproduction: exact summary; per-hour diff at float precision")

    # report CSVs
    keys = ["station_id", "name", "icao", "cell", "dist_km", "n_hours", "n_vec",
            "rmse_model", "rmse_truth", "rmse_y0", "bias_model", "bias_truth", "bias_y0",
            "mae_model", "mae_truth", "mae_y0", "obs_mean", "mean_model", "mean_truth", "mean_y0"]
    lines = [",".join(keys)]
    for s in sids:
        st = d["stations"][s]
        row = [s, st["name"], st["icao"], "{},{}".format(*st["cell"]), st["dist_km"],
               st["n_hours"], st["n_vec"]]
        for a in ARMS:
            row.append(st["rmse_vec"][a])
        for a in ARMS:
            row.append(st["spd_bias"][a])
        for a in ARMS:
            row.append(st["spd_mae"][a])
        row.append(st["mean_obs_spd"])
        for a in ARMS:
            row.append(st["mean_spd"][a])
        lines.append(",".join(map(str, row)))
    out = "new/multistation_obs/results/per_station_metrics.csv"
    open(out, "w").write("\n".join(lines) + "\n")
    print("写出", out)


if __name__ == "__main__":
    main()
