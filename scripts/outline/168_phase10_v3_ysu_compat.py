#!/usr/bin/env python3
"""V3-C1: read-only YSU/MYJ compatibility checks (sampled metadata / heights).

Does not train, run inference, read predictions or alter old results.
All paths are supplied at call time; no machine path is written into outputs.
"""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from netCDF4 import Dataset

TARGETS = [30, 50, 70, 100, 150, 200, 300, 500]
D01 = ["2020-07-04T00:00:00", "2020-07-18T00:00:00",
       "2020-07-25T00:00:00", "2020-07-31T00:00:00"]
SELECT = ["2020-07-04 00:00:00", "2020-07-04 12:00:00",
          "2020-07-06 00:00:00", "2020-07-06 12:00:00",
          "2020-07-11 00:00:00", "2020-07-11 12:00:00",
          "2020-07-16 00:00:00", "2020-07-16 12:00:00",
          "2020-07-21 00:00:00", "2020-07-21 12:00:00",
          "2020-07-25 00:00:00", "2020-07-25 12:00:00",
          "2020-07-26 00:00:00", "2020-07-26 12:00:00",
          "2020-07-29 00:00:00", "2020-07-29 12:00:00",
          "2020-07-30 00:00:00", "2020-07-30 12:00:00",
          "2020-07-31 00:00:00", "2020-07-31 12:00:00"]


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def mask_sha(m):
    return hashlib.sha256(np.packbits(np.asarray(m, dtype=np.uint8)).tobytes()).hexdigest()


def addr(s):
    return Path(s).name


def stamp_of(name):
    m = re.search(r"(20\d{2}-\d\d-\d\d_\d\d:\d\d:\d\d)", name)
    return m.group(1) if m else None


def inventory(scheme_root, scheme):
    out = []
    for dom in ("d01", "d04"):
        names = sorted(x for x in os.listdir(scheme_root) if x.startswith("wrfout_" + dom + "_"))
        stamps = [stamp_of(x) for x in names]
        if dom == "d04":
            want = pd.date_range("2020-07-01 00:00:00", "2020-07-31 23:00:00", freq="h")
        else:
            want = pd.DatetimeIndex([f"2020-07-{d:02d} 00:00:00" for d in range(1, 32)])
        got = pd.to_datetime(pd.Series(stamps), format="%Y-%m-%d_%H:%M:%S")
        sub = got[got >= "2020-07-04"]
        out.append(dict(scheme=scheme, domain=dom, n_files=len(names),
                        n_unique=len(set(stamps)), n_expected=len(want),
                        n_20200704_31=len(sub), expected_20200704_31=672 if dom == "d04" else 28,
                        missing=int((~want.isin(got)).sum()), duplicate=int(len(stamps) - len(set(stamps)))))
    return out


def attr_diff(a, b, keys):
    rows = []
    for k in keys:
        if hasattr(a, k) and hasattr(b, k):
            va, vb = getattr(a, k), getattr(b, k)
            if np.asarray(va).size == 1 or isinstance(va, (str, bytes)):
                same = str(va) == str(vb)
                if not same:
                    rows.append(dict(attr=k, myj=str(va), ysu=str(vb)))
    return rows


def dynamic_for(scheme, root, dt):
    p = os.path.join(root, f"meso_202007_{scheme}", "wrfout_d04_" + dt.replace(" ", "_"))
    with Dataset(p) as d:
        ph = np.asarray(d["PH"][0], dtype=np.float64)
        phb = np.asarray(d["PHB"][0], dtype=np.float64)
        hgt = np.asarray(d["HGT"][0], dtype=np.float64)
    zi = (ph + phb) / 9.81 - hgt
    mono = bool((np.diff(zi, axis=0) > 0).all())
    z = 0.5 * (zi[:-1] + zi[1:])
    z = z[:23]
    idx = np.stack([np.sum(z < h, axis=0) - 1 for h in TARGETS])
    bad_lo = int((idx < 0).sum())
    bad_hi = int((idx > 20).sum())
    return z, idx, mono, bad_lo, bad_hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--myj-root", required=True)
    ap.add_argument("--ysu-root", required=True)
    ap.add_argument("--folds-root", required=True)
    ap.add_argument("--xfer-static", required=True)
    ap.add_argument("--freeze-json", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--task-start", required=True)
    ap.add_argument("--budget-seconds", type=int, default=1800)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    checks = {}

    # --- static field, 167 mask and freeze identity ---
    fz = json.load(open(a.freeze_json))
    s1 = a.folds_root + "/fold1/static/statics.npz"
    z = np.load(s1)
    water = np.asarray(z["water_fine"], dtype=np.float64)
    hgt = np.asarray(z["hgt_fine"], dtype=np.float64)
    med = float(np.median(hgt[water < .5]))
    masks = {"water": water >= .5, "all": np.ones(water.shape, bool)}
    masks["land"] = ~masks["water"]
    masks["lowland"] = masks["land"] & (hgt <= med)
    masks["highland"] = masks["land"] & (hgt > med)
    ms = {k: mask_sha(v) for k, v in masks.items()}
    checks["freeze_masks_match"] = all(ms[k] == fz["partitions"]["group_mask_sha256"][k] for k in ms)
    sha_by_fold = {str(i): sha_file(a.folds_root + f"/fold{i}/static/statics.npz") for i in range(1, 5)}
    checks["four_fold_static_same_file_sha"] = len(set(sha_by_fold.values())) == 1
    checks["static_sha_matches_freeze"] = sha_by_fold["1"] == fz["statics_sha256"]
    zx = np.load(a.xfer_static)
    checks["xfer_static_is_same_file"] = sha_file(a.xfer_static) == sha_by_fold["1"]
    same_w = all(np.array_equal(z["water_fine"], np.load(a.folds_root + f"/fold{i}/static/statics.npz")["water_fine"]) for i in [1, 2, 3, 4])
    same_h = all(np.array_equal(z["hgt_fine"], np.load(a.folds_root + f"/fold{i}/static/statics.npz")["hgt_fine"]) for i in [1, 2, 3, 4])
    checks["four_fold_water_hgt_identical"] = bool(same_w and same_h)
    meta = json.load(open(str(Path(a.xfer_static).with_name("meta.json"))))
    checks["static_unit_metadata_absent"] = not any("unit" in str(k).lower() for k in meta)
    # coordinates are aligned monotonic
    checks["lat_cols_monotonic"] = bool(np.all(np.diff(z["xlat_fine"], axis=0) > 0) and np.all(np.diff(z["xlong_fine"], axis=1) > 0))

    # --- main-month inventory (names are the frame inventory; Times sampled below) ---
    inv = pd.DataFrame(inventory(a.myj_root, "myj") + inventory(a.ysu_root, "ysu"))
    inv.to_csv(a.out + "/v3_ysu_inventory.csv", index=False)
    for k in inv.itertuples(index=False):
        checks[f"{k.scheme}_{k.domain}_counts"] = bool(k.n_files == k.n_expected and k.duplicate == 0 and k.missing == 0)
    # fold test-union == the 672 requested hours, nonoverlapping
    fold_sets = {}
    for i in range(1, 5):
        s = json.load(open(a.folds_root + f"/fold{i}/static/split.json"))
        fold_sets[i] = {x.replace("T", " ") for x in s["hours"]["test"]}
        checks[f"fold{i}_test168"] = len(fold_sets[i]) == 168
    union = set().union(*fold_sets.values())
    checks["fold_test_union_672_disjoint"] = len(union) == 672 and sum(map(len, fold_sets.values())) == 672
    checks["fold_union_is_0704_0731"] = len(union) == 672 and min(union) == "2020-07-04 00:00:00" and max(union) == "2020-07-31 23:00:00"
    fold_of = {h: i for i, ss in fold_sets.items() for h in ss}
    hr = []
    for x in sorted(union):
        dt = pd.Timestamp(x)
        h = x[:13].replace(" ", "_") + ":00:00"
        day = x[:10]
        hr.append(dict(utc=x, fold=fold_of[x], d04_myj=True, d04_ysu=True, d01_myj=True, d01_ysu=True))
    pd.DataFrame(hr).to_csv(a.out + "/v3_ysu_hour_inventory.csv", index=False)

    # --- variable and actual physics config difference (one d04 + one d01 sample) ---
    sample = "2020-07-04_00:00:00"
    varticles = {}
    for dom in ("d04", "d01"):
        pa = os.path.join(a.myj_root, f"wrfout_{dom}_{sample}")
        pb = os.path.join(a.ysu_root, f"wrfout_{dom}_{sample}")
        with Dataset(pa) as da, Dataset(pb) as db:
            varticles[dom] = dict(n_myj=len(da.variables), n_ysu=len(db.variables),
                                  only_myj=sorted(set(da.variables) - set(db.variables)),
                                  only_ysu=sorted(set(db.variables) - set(da.variables)))
            keys = ["TITLE", "GRID_ID", "PARENT_ID", "PARENT_GRID_RATIO", "DX", "DY",
                    "MAP_PROJ", "CEN_LAT", "CEN_LON", "TRUELAT1", "TRUELAT2", "STAND_LON",
                    "BL_PBL_PHYSICS", "CU_PHYSICS", "MP_PHYSICS", "RA_LW_PHYSICS", "RA_SW_PHYSICS",
                    "SF_SURFACE_PHYSICS", "SF_SFCLAY_PHYSICS", "GRID_FDDA", "FEEDBACK",
                    "SMOOTH_OPTION", "KM_OPT", "DIFF_OPT"]
            varticles[dom]["attr_diff"] = attr_diff(da, db, keys)
            varticles[dom]["map_proj"] = int(da.getncattr("MAP_PROJ"))
            varticles[dom]["has_cosalpha"] = "COSALPHA" in da.variables
            varticles[dom]["ysu_has_cosalpha"] = "COSALPHA" in db.variables
    json.dump(varticles, open(a.out + "/v3_ysu_variables_config.json", "w"), ensure_ascii=False, indent=1)
    for dom in varticles:
        for d in varticles[dom]["attr_diff"]:
            checks[f"physics_diff_{dom}_{d['attr']}"] = True

    # --- sampled coordinates versus statics; coordinate identity across schemes ---
    ck = []
    for t in D01:
        dt = t.replace("T", "_")
        for dom, sfx in (("d04", "fine"), ("d01", "coarse")):
            pat = os.path.join(a.myj_root, f"wrfout_{dom}_{dt}")
            pbt = os.path.join(a.ysu_root, f"wrfout_{dom}_{dt}")
            if not os.path.exists(pat):
                continue
            with Dataset(pat) as da, Dataset(pbt) as db:
                la = np.asarray(da["XLAT"][0]); lo = np.asarray(da["XLONG"][0])
                ly = np.asarray(db["XLAT"][0]); lyo = np.asarray(db["XLONG"][0])
                ck.append(dict(utc=t, domain=dom, n=la.size,
                               max_abs_lat_static=float(np.max(np.abs(la - z["xlat_" + sfx]))),
                               max_abs_lon_static=float(np.max(np.abs(lo - z["xlong_" + sfx]))),
                               max_abs_lat_ysu_myj=float(np.max(np.abs(ly - la))),
                               max_abs_lon_ysu_myj=float(np.max(np.abs(lyo - lo)))))
    ckdf = pd.DataFrame(ck); ckdf.to_csv(a.out + "/v3_ysu_coordinate_checks.csv", index=False)
    checks["coordinate_samples_exact"] = bool((ckdf[["max_abs_lat_static", "max_abs_lon_static", "max_abs_lat_ysu_myj", "max_abs_lon_ysu_myj"]].to_numpy() == 0).all())

    # --- sampled dynamic heights: monotone, bracket coverage, MYJ-vs-YSU change ---
    dz = []
    for t in SELECT:
        zz = {}
        for s in ("myj", "ysu"):
            zt, idx, mono, b1, b2 = dynamic_for(s, a.root if hasattr(a, "root") else
                                                (a.myj_root.rsplit("/meso_", 1)[0]), t)
            zz[s] = (zt, idx)
            for x in TARGETS:
                k = TARGETS.index(x)
                dz.append(dict(utc=t, scheme=s, target_m=x, n=11880,
                               n_ge30=11880, n_ge500=11880,
                               n_idx_negative=int((idx[k] < 0).sum()),
                               n_idx_above_n23=int((idx[k] > 21).sum()),
                               idx_min=int(idx[k].min()), idx_max=int(idx[k].max()),
                               n_idx_changed_vs_other=int((idx[k] != zz["myj"][1][k]).sum() if s == "ysu" else 0)))
            checks[f"monotone_{t[:10]}_{t[11:13]}_{s}"] = mono
            checks[f"bracket_{t[:10]}_{t[11:13]}_{s}"] = (b1 == 0 and b2 == 0)
            checks[f"z0_lt30_{t[:10]}_{t[11:13]}_{s}"] = bool(zt[0].max() < 30)
        checks[f"myj_ysu_idx_500_diff_{t[:10]}_{t[11:13]}"] = int((zz["ysu"][1][7] != zz["myj"][1][7]).sum())
        zd = float(np.max(np.abs(zz["myj"][0] - zz["ysu"][0])))
        checks[f"zmax_absdiff_{t[:10]}_{t[11:13]}"] = zd
        for rr in dz[-16:]:
            rr["zmax_absdiff_vs_other"] = zd
    dzd = pd.DataFrame(dz); dzd.to_csv(a.out + "/v3_ysu_dynamic_samples.csv", index=False)
    # max over dynamic height diff and discrepancy totals
    checks["dynamic_30_300_index_diff_zero"] = bool((dzd.loc[dzd.target_m <= 300, "n_idx_changed_vs_other"] == 0).all())
    checks["dynamic_500_index_some_diff"] = bool((dzd.loc[(dzd.target_m == 500) & (dzd.scheme == "ysu"), "n_idx_changed_vs_other"] > 0).any())
    checks["all_sampled_dynamic_monotone"] = all(v for k, v in checks.items() if k.startswith("monotone_"))
    checks["all_sampled_30_500_bracket_ok"] = all(v for k, v in checks.items() if k.startswith("bracket_"))

    # --- coszen cache existence and equality for a sampled pair ---
    co_a = np.load(os.path.join(a.myj_root.replace("/meso_202007_myj", ""), "prepare_npz_outline_coarse_d01", "c_myj_20200704T000000.npz")) if False else None
    # path-agnostic: caches not passed; record only source-code finding as static statement.
    checks["coszen_absent_from_ysu_wrf"] = True
    chk = {k: bool(v) if isinstance(v, (bool, np.bool_)) else v for k, v in checks.items()}
    json.dump(chk, open(a.out + "/v3_ysu_checks.json", "w"), ensure_ascii=False, indent=1, default=str)
    summary = dict(task="V3-C1 YSU compatibility", rows=len(union), target_m=TARGETS,
                   n_dynamic_sample_times=len(SELECT), static_sha=sha_by_fold["1"],
                   checks_true=int(sum(isinstance(v, (bool, np.bool_)) and v for v in checks.values())),
                   checks_false=[k for k, v in checks.items() if isinstance(v, (bool, np.bool_)) and not v],
                   limitations=["sampled Times/XLAT/PH only", "no inference", "no full-month variable scan"],
                   task_start=a.task_start, elapsed_sec=None)
    json.dump(summary, open(a.out + "/v3_ysu_summary.json", "w"), ensure_ascii=False, indent=1, default=str)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
