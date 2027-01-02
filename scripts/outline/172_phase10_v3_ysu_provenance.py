#!/usr/bin/env python3
"""第47轮：YSU 迁移实验的数据来源与执行证据（只读 CPU）。输出只含脱敏统计。"""
import argparse, hashlib, json, time
from pathlib import Path
from collections import Counter
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import yaml
from netCDF4 import Dataset

FOLDS = (1, 2, 3, 4)
REQ04 = ["PH","PHB","HGT","U","V","W","T","PBLH","HFX","T2","PSFC","UST","RMOL","XLAT","XLONG"]
REQ01 = ["U","V","W","T","PH","XLAT","XLONG","PBLH","HFX","UST","RMOL"]
HEAD = ["MAP_PROJ","TRUELAT1","TRUELAT2","STAND_LON","DX","DY","BL_PBL_PHYSICS","SF_SFCLAY_PHYSICS",
        "SF_SURFACE_PHYSICS","GRID_ID","PARENT_ID","PARENT_GRID_RATIO","FEEDBACK","MMINLU","START_DATE","SIMULATION_START_DATE"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def cfgpath(root, ver, f):
    if ver == "R3":
        return (root / "configs/深圳/phase10_round2" / f"fold{f}" /
                f"config_wind_canvas_p4_27to1_reg_p10r2_fold{f}.yml")
    return (root / "configs/深圳/phase10_v2_shear_run/phase4" / f"config_wind_canvas_p4_v2shear27to1_fold{f}.yml")


def tag(ver, f):
    return (f"p4_27to1_reg_p10r2_fold{f}" if ver == "R3" else f"p4_v2shear27to1_fold{f}")


def ckpt_path(root, ver, f):
    return root / "data/DL_result/ExperimentSchrodingerBridgeWindCanvas" / ("config_wind_canvas_" + tag(ver, f)) / "checkpoint.pth"


def times_from_nc(nc):
    a = np.asarray(nc.variables["Times"][:])
    if a.dtype.kind == "S":
        return [b"".join(x).decode() for x in a]
    return ["".join(str(c) for c in x).strip() for x in a]


def get_attr(nc, k):
    return str(nc.getncattr(k)).strip()


def raw_masked(v):
    m = np.ma.getmaskarray(v)
    d = np.ma.getdata(v)
    return d, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round3-root", required=True)
    ap.add_argument("--v2-root", required=True)
    ap.add_argument("--transfer-out", required=True)
    ap.add_argument("--ysu-root", required=True)
    ap.add_argument("--fine-cache", required=True)
    ap.add_argument("--coarse-cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--segments-csv", required=True)
    a = ap.parse_args()
    r3, v2, tr = map(Path, [a.round3_root, a.v2_root, a.transfer_out])
    ysu, finec, coarsec, out = map(Path, [a.ysu_root, a.fine_cache, a.coarse_cache, a.out])
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    B = {}
    t0s = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    # ---- 1. round3 fold hours, segment boundaries, 18-hour union
    fold_hours = {}
    for f in FOLDS:
        z = np.load(r3 / f"results/phase10/round3_20261231T115816Z/fold{f}/test/p4_27to1_reg_p10r2_fold{f}_perhour.npz")
        fold_hours[f] = [str(x) for x in z["hours"].tolist()]
    seg = pd.read_csv(a.segments_csv)
    sel = set()
    for f in FOLDS:
        sel.add(fold_hours[f][0]); sel.add(fold_hours[f][-1])
    for _, row in seg.iloc[1:].iterrows():
        st = pd.Timestamp(str(row["start_utc"]).replace(" ", "T") + ":00")
        sel.add(st.strftime("%Y-%m-%dT%H:%M:%S")); sel.add((st - timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%S"))
    sel = sorted(sel)
    B["selected_union_len_18"] = len(sel) == 18
    B["selected_union_unique"] = len(set(sel)) == 18
    B["fold_hours_168_each"] = all(len(v) == 168 and len(set(v)) == 168 for v in fold_hours.values())
    allh = sorted(sum(fold_hours.values(), []))
    B["holistic_672_unique"] = len(allh) == 672 and len(set(allh)) == 672
    fh = {}
    for f in FOLDS:
        hh = timedelta(hours=1)
        cont = all(pd.Timestamp(fold_hours[f][i+1]) - pd.Timestamp(fold_hours[f][i]) == hh for i in range(167))
        fh[f] = cont
    B["fold_hours_contiguous"] = all(fh.values())
    trows = []
    for u in sel:
        ts = pd.Timestamp(u); hits = [f for f in FOLDS if u in set(fold_hours[f])]
        trows.append(dict(utc=u, fold=hits[0] if len(hits) == 1 else 0, n_fold_hits=len(hits),
                          is_fold_endpoint=u in {fold_hours[f][0] for f in FOLDS} | {fold_hours[f][-1] for f in FOLDS},
                          is_segment_boundary_neighbor=(ts.strftime("%Y-%m-%dT%H:%M:%S") in {pd.Timestamp(str(x).replace(" ", "T")+":00").strftime("%Y-%m-%dT%H:%M:%S") for x in seg.iloc[1:]["start_utc"]} or (ts+timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%S") in {pd.Timestamp(str(x).replace(" ", "T")+":00").strftime("%Y-%m-%dT%H:%M:%S") for x in seg.iloc[1:]["start_utc"]})))
    tsdf = pd.DataFrame(trows)
    B["selected_all_in_a_test_fold"] = bool((tsdf.n_fold_hits == 1).all())
    tsdf.to_csv(out / "v3_ysu_provenance_18hours.csv", index=False)

    # ---- 2. config paths / static / split / norm / weight hashes
    wf = json.loads((Path(__file__).resolve().parents[2] / "results/phase10/v3_height_full_20270102T075500Z/v3_height_full_freeze.json").read_text())
    expected_static = json.loads((tr / "v3_ysu_transfer_freeze.json").read_text())["static_sha256"]
    src_cfg_sha, cfg_rows, norm_rows = {}, [], []
    for f in FOLDS:
        static_dir = None; normp = None; splitp = None
        for ver in ("R3", "V2"):
            p = cfgpath(r3 if ver == "R3" else v2, ver, f)
            c = yaml.safe_load(p.read_text())
            d = c["data"]; m = c.get("model", {})
            cfg_rows.append(dict(fold=f, version=ver, config_sha256=sha(p), scheme=d.get("scheme"),
                                 statics_sha256=sha(Path(d["statics_dir"]) / "statics.npz"),
                                 statics_dir_exists=Path(d["statics_dir"]).is_dir(),
                                 normalize_source_sha256=sha(d["normalize_json"]), split_sha256=sha(d["split_manifest"]),
                                 n_target_levels=len(d.get("target_levels", [])),
                                 include_w=bool(d.get("include_w")),
                                 return_agl_tables=bool(d.get("return_agl_tables", False)),
                                 input_groups_sha256=hashlib.sha256(json.dumps(d.get("input_groups"), sort_keys=True).encode()).hexdigest()))
            if ver == "R3":
                static_dir, normp, splitp = d["statics_dir"], d["normalize_json"], d["split_manifest"]
            else:
                B[f"fold{f}_same_static_path"] = (str(d["statics_dir"]) == str(static_dir))
                B[f"fold{f}_same_norm_path"] = (d["normalize_json"] == normp)
                B[f"fold{f}_same_split_path"] = (d["split_manifest"] == splitp)
        B[f"fold{f}_static_sha_44"] = sha(Path(static_dir) / "statics.npz") == expected_static
        nsrc = json.loads(Path(normp).read_text())
        B[f"fold{f}_norm_source_only_myj"] = (sorted(nsrc["fine"].keys()) == ["myj"] and sorted(nsrc["coarse"].keys()) == ["myj"])
        B[f"fold{f}_split_exists"] = Path(splitp).is_file()
        dpath = tr / f"v3_ysu_transfer_derived_norm_fold{f}.json"
        if dpath.exists():
            d = json.loads(dpath.read_text())
            B[f"fold{f}_derived_only_ysu_added"] = (sorted(d["fine"].keys()) == ["myj","ysu"] and sorted(d["coarse"].keys()) == ["myj","ysu"])
            B[f"fold{f}_derived_ysu_eq_myj"] = (d["fine"]["ysu"] == nsrc["fine"]["myj"] and d["coarse"]["ysu"] == nsrc["coarse"]["myj"])
            B[f"fold{f}_derived_myj_unchanged"] = (d["fine"]["myj"] == nsrc["fine"]["myj"] and d["coarse"]["myj"] == nsrc["coarse"]["myj"])
        else:
            B[f"fold{f}_derived_only_ysu_added"] = False; B[f"fold{f}_derived_ysu_eq_myj"] = False; B[f"fold{f}_derived_myj_unchanged"] = False
        for ver in ("R3", "V2"):
            B[f"fold{f}_{ver}_checkpoint_sha_44"] = sha(ckpt_path(r3 if ver == "R3" else v2, ver, f)) == wf["weights_sha256"][ver][str(f)]
        # freeze and config same target/input order
    cf = pd.DataFrame(cfg_rows)
    cf.to_csv(out / "v3_ysu_provenance_configs.csv", index=False)
    for f in FOLDS:
        cc = cf[cf.fold == f]
        B[f"fold{f}_both_targets_23_same"] = bool((cc.n_target_levels == 23).all() and cc.n_target_levels.nunique() == 1)
    B["all8_configs_scheme_myj"] = bool((cf.scheme == "myj").all())
    B["all8_configs_static_sha44"] = bool((cf.statics_sha256 == expected_static).all())

    # loader selection: actual ysu hourly files chosen for each fold's test window
    for f in FOLDS:
        fs = sorted(finec.glob("f_ysu_*.npz"))
        fs = [p for p in fs if p.name.split("_")[-1][11:13] == "00"]  # minute=00; sort by stamp
        fs = sorted(fs, key=lambda p: p.name)
        # fold windows from fold_hours (full list better than parse)
        want = fold_hours[f]
        names = {u.replace("-", "").replace(":", "").replace("T", "T") for u in want}
        got = [p.name for p in fs if any(w in p.name for w in names)]
        B[f"fold{f}_loader_candidate_168"] = len(got) == 168
        B[f"fold{f}_loader_first"] = got[0].split("_")[-1][:15] if got else ""
        B[f"fold{f}_loader_last"] = got[-1].split("_")[-1][:15] if got else ""
        st46 = json.loads((tr / "v3_ysu_transfer_stats.json").read_text())["loader"]
        B[f"fold{f}_loader_matches46"] = all(st46[f"{vv}{f}"]["n"] == 168 and st46[f"{vv}{f}"]["scheme"] == "ysu" and st46[f"{vv}{f}"]["first"] == got[0] and st46[f"{vv}{f}"]["last"] == got[-1] for vv in ("R3","V2"))

    # ---- 3. 18-hour union: Times, headers, fields, raw->cache differences
    raw_rows = []; hdr_rows = []; check_rows = []; metadata = {}
    for u in sel:
        dt = pd.Timestamp(u); ds_day = dt.strftime("%Y-%m-%d"); hh = dt.strftime("%H"); stamp = dt.strftime("%Y%m%dT%H%M%S")
        p01 = ysu / f"wrfout_d01_{ds_day}_00:00:00"; p04 = ysu / f"wrfout_d04_{ds_day}_{hh}:00:00"
        if not (p01.is_file() and p04.is_file()):
            B["all_18_have_01_and_04"] = False; continue
        with Dataset(p01) as n1, Dataset(p04) as n4:
            t1 = times_from_nc(n1); t4 = times_from_nc(n4)
            e1 = dt.strftime("%Y-%m-%d_%H:00:00"); e4 = e1
            i1 = t1.index(e1) if e1 in t1 else -1; i4 = t4.index(e4) if e4 in t4 else -1
            check_rows.append(dict(utc=u, domain="d01", file=p01.name, n_times=len(t1), target_index=i1,
                                   target_first=(t1[0] if t1 else ""), target_last=(t1[-1] if t1 else ""),
                                   unique=len(set(t1)) == len(t1)))
            check_rows.append(dict(utc=u, domain="d04", file=p04.name, n_times=len(t4), target_index=i4,
                                   target_first=(t4[0] if t4 else ""), target_last=(t4[-1] if t4 else ""),
                                   unique=len(set(t4)) == len(t4)))
            for dom, nc in (("d01", n1), ("d04", n4)):
                row = dict(utc=u, domain=dom)
                for k in HEAD:
                    try: row[k] = get_attr(nc, k)
                    except Exception: row[k] = None
                hdr_rows.append(row)
            # field presence
            md4 = [x for x in REQ04 if x not in n4.variables]; md1 = [x for x in REQ01 if x not in n1.variables]
            if md4: check_rows.append({"utc":u,"domain":"d04_missing","msg":",".join(md4)})
            if md1: check_rows.append({"utc":u,"domain":"d01_missing","msg":",".join(md1)})
            for nm in ("U","V","U10","V10","HGT","PHB","XLAT","XLONG","COSALPHA","SINALPHA","MAPFAC_M"):
                metadata.setdefault(f"{dom}_{nm}", {"present": nm in nc.variables})
                if nm in nc.variables and metadata[f"{dom}_{nm}"].get("units") is None:
                    try: metadata[f"{dom}_{nm}"]["units"] = get_attr(nc.variables[nm], "units")
                    except Exception: metadata[f"{dom}_{nm}"]["units"] = None
                    try: metadata[f"{dom}_{nm}"]["description"] = get_attr(nc.variables[nm], "description")
                    except Exception: metadata[f"{dom}_{nm}"]["description"] = None
            for dname, dnc in (("d01", n1), ("d04", n4)):
                for nm in ("U","V","U10","V10","HGT","PHB","XLAT","XLONG","COSALPHA","SINALPHA","MAPFAC_M"):
                    metadata.setdefault(f"{dname}_{nm}", {"present": nm in dnc.variables})
                    if nm in dnc.variables and metadata[f"{dname}_{nm}"].get("units") is None:
                        try: metadata[f"{dname}_{nm}"]["units"] = get_attr(dnc.variables[nm], "units")
                        except Exception: metadata[f"{dname}_{nm}"]["units"] = None
                        try: metadata[f"{dname}_{nm}"]["description"] = get_attr(dnc.variables[nm], "description")
                        except Exception: metadata[f"{dname}_{nm}"]["description"] = None
            # raw fields at selected frame: compare with npz cache
            z4 = dict(np.load(finec / f"f_ysu_{stamp}.npz")); z1 = dict(np.load(coarsec / f"c_ysu_{stamp}.npz"))
            def cmp(tagv, name, rawv, cache):
                d, m = raw_masked(rawv); d = np.asarray(d, dtype=np.float32); cache = np.asarray(cache, dtype=np.float32)
                n = int(d.size); nn = int(np.isfinite(d).sum()); mm = int(m.sum())
                if d.shape == cache.shape:
                    diff = np.abs(d.astype(np.float64) - cache.astype(np.float64))
                    ma = float(np.nanmax(diff)) if np.isfinite(diff).any() else float("nan")
                    eq = bool(np.array_equal(d, cache, equal_nan=True))
                    neq = int(np.count_nonzero(d != cache))
                else:
                    ma, eq, neq = float("nan"), False, -1
                raw_rows.append(dict(utc=u, domain=tagv, var=name, n=n, n_finite=nn, n_mask=mm, mask_dtype=str(m.dtype),
                                     max_abs_diff=ma, mismatch=neq, bitwise_equal=eq, cache_shape=str(cache.shape),
                                     raw_shape=str(d.shape)))
            cmp("d04", "U", n4.variables["U"][i4, :40], z4["f_u"])
            cmp("d04", "V", n4.variables["V"][i4, :40], z4["f_v"])
            cmp("d04", "U10", n4.variables["U10"][i4], z4["f_u10"])
            cmp("d04", "V10", n4.variables["V10"][i4], z4["f_v10"])
            cmp("d04", "PHB", n4.variables["PHB"][i4], np.zeros((0,))) if False else None
            cmp("d01", "U", n1.variables["U"][i1, :40], z1["c_u"])
            cmp("d01", "V", n1.variables["V"][i1, :40], z1["c_v"])
            # coarse cache has no U10; record raw existence only
    rawdf = pd.DataFrame(raw_rows); checkdf = pd.DataFrame(check_rows); hdrdf = pd.DataFrame(hdr_rows)
    rawdf.to_csv(out / "v3_ysu_provenance_raw_vs_cache.csv", index=False)
    checkdf.to_csv(out / "v3_ysu_provenance_times.csv", index=False)
    hdrdf.to_csv(out / "v3_ysu_provenance_headers.csv", index=False)

    B["times_rows_36"] = len(checkdf) == 36 and (checkdf.domain.isin(["d01","d04"])).sum() == 36
    B["times_all_target_index_found"] = bool((checkdf.target_index >= 0).all())
    B["times_no_duplicate"] = bool(checkdf.unique.all())
    B["raw_rows_108"] = len(rawdf) == 18*6
    B["all_raw_cache_bitwise_equal"] = bool(rawdf.bitwise_equal.all())
    B["all_raw_finite_and_nomask"] = bool(((rawdf.n_finite == rawdf.n).all() and (rawdf.n_mask == 0).all()))
    B["times_d04_target_index0"] = bool((checkdf[checkdf.domain=="d04"].target_index == 0).all())
    B["times_d01_target_index_equals_hour"] = bool((checkdf[checkdf.domain=="d01"].target_index.astype(int).values == np.array([int(x[11:13]) for x in checkdf[checkdf.domain=="d01"].utc])).all())
    for k in HEAD:
        B[f"header_{k}_has_missing"] = not hdrdf[k].isna().any()
    # header variability and values: record unique sets in summary (string shortened)
    hv = {}
    for k in HEAD:
        vals = sorted(set(map(str, hdrdf[k].tolist())))
        hv[k] = vals if len(vals) <= 3 else {"n_unique": len(vals), "values": vals[:2]}
    B["d04_missing_rows"] = int((checkdf.domain == "d04_missing").sum())
    B["d01_missing_rows"] = int((checkdf.domain == "d01_missing").sum())

    # HGT units from metadata if available; if not, read d04 sample to confirm
    with Dataset(ysu / f"wrfout_d04_{sel[0][:10]}_{sel[0][11:13]}:00:00") as nc:
        hgt_units4 = get_attr(nc.variables["HGT"], "units")
        hgt_desc4 = get_attr(nc.variables["HGT"], "description")
    with Dataset(ysu / f"wrfout_d01_{sel[0][:10]}_00:00:00") as nc:
        hgt_units1 = get_attr(nc.variables["HGT"], "units")
        hgt_desc1 = get_attr(nc.variables["HGT"], "description")

    # landuse provenance copied from static metadata summary (no arrays)
    sm = json.loads((Path(__file__).resolve().parents[2] / "results/outline/statics_meta.json").read_text())
    land = sm["landuse"]; proj = sm["projection"]; val = sm["validations"]
    B["landuse_names_present"] = land.get("dataset") == "modis_landuse_20class_15s_with_lakes" and land.get("num_land_cat") == 21
    B["hgt_units_d04_m"] = hgt_units4; B["hgt_units_d01_m"] = hgt_units1
    B["all_checks_boolean_pass"] = all(bool(v) for k, v in B.items() if isinstance(v, (bool, np.bool_)))
    summary = {
        "task": "Round 47 YSU provenance audit", "started_utc": t0s, "elapsed_s": round(time.time()-t0, 2),
        "selected_utc": sel, "checks": B, "hgt": {"d04": [hgt_units4, hgt_desc4], "d01": [hgt_units1, hgt_desc1]},
        "header_values": hv, "variable_metadata": metadata,
        "statics": {"landuse": land, "projection": proj, "validations": val},
        "n_raw_rows": len(rawdf), "n_time_rows": len(checkdf)
    }
    (out / "v3_ysu_provenance_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print("CHECKS", sum(bool(v) for v in B.values() if isinstance(v, (bool, np.bool_))), "/", sum(isinstance(v,(bool,np.bool_)) for v in B.values()))
    print("FALSE", [k for k,v in B.items() if isinstance(v,(bool,np.bool_)) and not bool(v)])
    print("raw rows", len(rawdf), "time rows", len(checkdf), "hgt", hgt_units4, hgt_units1)
    print("headerss", hv)

if __name__ == "__main__":
    main()
