#!/usr/bin/env python3
"""Phase 10 C1: pre-registered wind-direction-turn weather labels.

Only d02 MYJ is used for the primary diagnosis; d01 MYJ is a sensitivity.
Run before joining any error table. No model or target fields are read.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from agl_eval_common import agl_interp
from src.dl_data.wind_canvas_statics import CanvasStatics, build_agl_table

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "results/phase10/20261230T070756Z"
FEROOT = Path("/data/users/tangziqing/sbr")
SRC = {
    "d02_myj": dict(coarse=FEROOT / "prepare_npz_outline_coarse",
                    static=FEROOT / "prepare_npz_outline_static"),
    "d01_myj": dict(coarse=FEROOT / "prepare_npz_outline_coarse_d01",
                    static=FEROOT / "prepare_npz_outline_static_d01"),
}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def make_blocks(split):
    m = {}
    for b in split["blocks"]:
        for d in pd.date_range(b["start"], b["end"], freq="D"):
            for h in range(24):
                m[d + pd.Timedelta(hours=h)] = b["idx"]
    return m


def prep_source(name):
    c = SRC[name]
    st = CanvasStatics(str(c["static"]))
    z = np.asarray(st.d["zagl_mass_coarse"], dtype=np.float64)
    idx, w = build_agl_table(z, np.array([100.0, 500.0]), False)
    mask = np.asarray(st.d["regrid_valid_mass"]).reshape(st.fine_shapes["mass"]) > 0.5
    return st, idx, w, mask


def field_to_d04(st, a, mask):
    """field at a coarse mass point -> d04; zero invalid cells then weighted mean."""
    o = st.regrid_field(a[None].astype(np.float32), "mass")[0]
    return np.asarray(o, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=RUN)
    args = ap.parse_args()
    split = json.loads((FEROOT / "prepare_npz_outline_static/split.json").read_text())
    s2run = RUN / "split_used.json"
    # We use the split that produced this run (same file hash is recorded below).
    hours = sorted(set(sum((list(v) for v in split["hours"].values()), [])))
    hours = [pd.Timestamp(x) for x in hours]
    split_of = {}
    for k, v in split["hours"].items():
        for x in v:
            split_of[pd.Timestamp(x)] = k
    block_of = make_blocks(split)
    assert len(hours) == 744 and all(h in block_of for h in hours)
    print("hours", len(hours), hours[0], hours[-1], "blocks", len(split["blocks"]))

    allrows = []
    meta = dict(status="weather labels frozen before any error-table join",
                split_sha256=None, script_sha256=sha(Path(__file__)),
                threshold_method="numpy.percentile(train-valid R, 75, method=linear)",
                sources={})
    for name in ("d02_myj", "d01_myj"):
        st, idx, ww, mask = prep_source(name)
        m = mask
        print(name, "mask", int(m.sum()), m.mean())
        rows = []
        for ts in hours:
            stamp = ts.strftime("%Y%m%dT%H%M%S")
            c = np.load(SRC[name]["coarse"] / f"c_myj_{stamp}.npz")
            cu, cv = c["c_u"].astype(np.float32), c["c_v"].astype(np.float32)
            um = 0.5 * (cu[:, :, :-1] + cu[:, :, 1:])
            vm = 0.5 * (cv[:, :-1, :] + cv[:, 1:, :])
            a100 = agl_interp(um, idx, ww)[0]
            a500 = agl_interp(um, idx, ww)[1]
            b100 = agl_interp(vm, idx, ww)[0]
            b500 = agl_interp(vm, idx, ww)[1]
            u100 = field_to_d04(st, a100, mask)[m]
            v100 = field_to_d04(st, b100, mask)[m]
            u500 = field_to_d04(st, a500, mask)[m]
            v500 = field_to_d04(st, b500, mask)[m]
            # scalar fields -> d04 median (median of mapped field, not d02 mean)
            pblh = st.regrid_field(np.asarray(c["c_pblh"], dtype=np.float32)[None], "mass")[0][m]
            hfx = st.regrid_field(np.asarray(c["c_hfx"], dtype=np.float32)[None], "mass")[0][m]
            cosz = st.regrid_field(np.asarray(c["c_coszen"], dtype=np.float32)[None], "mass")[0][m]
            umb, vmb = float(u100.mean()), float(v100.mean())
            um5, vm5 = float(u500.mean()), float(v500.mean())
            spd = float(np.sqrt(u100 * u100 + v100 * v100).mean())
            sh = float(np.hypot(um5 - umb, vm5 - vmb) / 400.0)
            rows.append(dict(utc=ts.strftime("%Y-%m-%dT%H:%M:%S"),
                             source=name, split=split_of[ts],
                             u100=umb, v100=vmb, u500=um5, v500=vm5,
                             V100=float(np.hypot(umb, vmb)),
                             speed_mean=spd, shear=sh,
                             PBLH=float(np.nanmedian(pblh)),
                             HFX=float(np.nanmedian(hfx)),
                             coszen_mean=float(np.nanmean(cosz)),
                             daynight="day" if float(np.nanmean(cosz)) > 0.01 else "night",
                             coverage=float(m.mean()),
                             n=float(m.sum())))
        d = pd.DataFrame(rows)
        d["block"] = [block_of[x] for x in pd.to_datetime(d.utc)]
        # R: only within the same contiguous split block (important at GAP 19->30).
        r, reason = [], []
        byt = {pd.Timestamp(x.utc): x for x in d.itertuples(index=False)}
        for x in d.itertuples(index=False):
            t = pd.Timestamp(x.utc)
            prev = t - pd.Timedelta(hours=3)
            if prev not in byt or byt[prev].block != x.block:
                r.append(np.nan); reason.append("no_same_block_prev3h")
                continue
            q = byt[prev]
            if not (np.isfinite(q.V100) and np.isfinite(x.V100)):
                r.append(np.nan); reason.append("missing")
                continue
            if q.V100 < 2.0 or x.V100 < 2.0:
                r.append(np.nan)
                reason.append("weak_endpoint_lt2")
                continue
            cr = q.u100 * x.v100 - q.v100 * x.u100
            dt = q.u100 * x.u100 + q.v100 * x.v100
            r.append(float(np.degrees(np.arctan2(abs(cr), dt))))
            reason.append("valid")
        d["R"] = r
        d["invalid_reason"] = reason
        tr = d[(d.split == "train") & d.R.notna()]
        assert len(tr) > 0, "no valid R in train"
        th = float(np.percentile(tr.R.to_numpy(), 75, method="linear"))
        d["threshold"] = th
        d["group"] = np.where(d.R.isna(), "NA",
                              np.where(d.R >= th, "high_turn", "usual"))
        d.to_csv(args.out / f"weather_hourly_{name}.csv", index=False)
        print(name, "validR", d.R.notna().sum(), "train valid", len(tr),
              "threshold", th,
              "high", (d.group == "high_turn").sum(),
              "reasons", d.invalid_reason.value_counts().to_dict())
        meta["sources"][name] = dict(
            n_hours=len(d), n_valid_R=int(d.R.notna().sum()),
            n_train_valid=int(len(tr)), threshold_deg=th,
            group_counts={k: int(v) for k, v in d.group.value_counts().items()},
            invalid_reasons={k: int(v) for k, v in d.invalid_reason.value_counts().items()},
            coverage_min=float(d.coverage.min()), n_min=int(d.n.min()),
            hfx_min=float(d.HFX.min()), hfx_max=float(d.HFX.max()),
            pblh_min=float(d.PBLH.min()), pblh_max=float(d.PBLH.max()),
            pblh_nonpositive=int((d.PBLH <= 0).sum()), missing=float(d.isna().sum().sum()),
        )
        allrows.append(d)
    out = pd.concat(allrows, ignore_index=True)
    # Keep same columns order (source column from concat).
    out.to_csv(args.out / "weather_hourly.csv", index=False)
    # Hashes
    meta["split_sha256"] = sha(FEROOT / "prepare_npz_outline_static/split.json")
    meta["weather_hourly_sha256"] = sha(args.out / "weather_hourly.csv")
    (args.out / "weather_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    print(json.dumps(meta["sources"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
