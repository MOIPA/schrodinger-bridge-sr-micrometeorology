"""04_reference_metrics.py — 预登记中仅作描述的参考指标(不用于判读)。

逐站/池化: u/v 相关与平均风向绝对误差(度), 基于 multistation_obs.json 的 per_hour。
平均风向绝对误差按圆周差 min(|Δ|,360−|Δ|) 平均; 低风速下方向本身不稳定, 仅描述。
"""
import json, math
import numpy as np

d = json.load(open("new/multistation_obs/results/multistation_obs.json"))
ph = d["per_hour"]
sids = list(d["stations"].keys())
ars = ("y0", "truth", "model")
out = {"note": "descriptive only, pre-registered reference metrics, not used for inference",
       "sids": sids, "per_station": {}, "pooled": {}}


def wdir(u, v):
    return (math.degrees(math.atan2(-u, -v)) + 360.0) % 360.0


def circ(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


for sid in sids:
    rows = [r for r in ph if r["station"] == sid and r["obs_dir"] is not None]
    rec = {}
    for a in ars:
        u = np.array([r[a + "_u"] for r in rows])
        v = np.array([r[a + "_v"] for r in rows])
        ou = np.array([r["obs_u"] for r in rows])
        ov = np.array([r["obs_v"] for r in rows])
        mde = float(np.mean([circ(wdir(r[a + "_u"], r[a + "_v"]), r["obs_dir"]) for r in rows]))
        rec[a] = {"corr_u": float(np.corrcoef(u, ou)[0, 1]),
                  "corr_v": float(np.corrcoef(v, ov)[0, 1]),
                  "mean_abs_direction_error_deg": mde, "n": len(rows)}
    out["per_station"][sid] = rec

rows = [r for r in ph if r["obs_dir"] is not None]
for a in ars:
    u = np.array([r[a + "_u"] for r in rows]); v = np.array([r[a + "_v"] for r in rows])
    ou = np.array([r["obs_u"] for r in rows]); ov = np.array([r["obs_v"] for r in rows])
    out["pooled"][a] = {"corr_u": float(np.corrcoef(u, ou)[0, 1]),
                        "corr_v": float(np.corrcoef(v, ov)[0, 1]),
                        "mean_abs_direction_error_deg": float(np.mean(
                            [circ(wdir(r[a + "_u"], r[a + "_v"]), r["obs_dir"]) for r in rows])),
                        "n": len(rows)}
with open("new/multistation_obs/results/reference_metrics.json", "w") as f:
    json.dump(out, f, indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
