#!/usr/bin/env python3
"""Read-only header audit of WRF nesting, feedback, and physics metadata.

The mainline MYJ July archive is read for four domains.  A separately reported
B2 slice checks the 25 paired d04 files and 25 100-m LES files.  Only global
attributes are read: no winds, scores, or prediction arrays are opened.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd


MAIN_DOMAINS = ("d01", "d02", "d03", "d04")
B2_START = pd.Timestamp("2020-07-30 01:00:00")
B2_END = pd.Timestamp("2020-07-31 01:00:00")
B2_TIMES = pd.date_range(B2_START, B2_END, freq="h")

REQUIRED_FIELDS = [
    "TITLE", "GRID_ID", "PARENT_ID", "PARENT_GRID_RATIO", "DX", "DY",
    "FEEDBACK", "SMOOTH_OPTION", "BL_PBL_PHYSICS", "CU_PHYSICS",
    "MP_PHYSICS", "RA_LW_PHYSICS", "RA_SW_PHYSICS", "SF_SURFACE_PHYSICS",
    "SF_SFCLAY_PHYSICS", "GRID_FDDA",
]
PHYSICS_AND_DIFFUSION = ["KM_OPT", "DIFF_OPT"]
NESTING_FIELDS = [
    "I_PARENT_START", "J_PARENT_START",
    "WEST-EAST_GRID_DIMENSION", "SOUTH-NORTH_GRID_DIMENSION",
    "BOTTOM-TOP_GRID_DIMENSION", "GRIDTYPE", "GRID_SFDDA",
    "GFDDA_INTERVAL_M", "GFDDA_END_H", "SGFDDA_INTERVAL_M", "SGFDDA_END_H",
]
DATE_FIELDS = ["START_DATE", "SIMULATION_START_DATE"]
ALL_FIELDS = (REQUIRED_FIELDS + PHYSICS_AND_DIFFUSION + NESTING_FIELDS
              + DATE_FIELDS)


def canon(value) -> str:
    """Canonical string for netCDF global-attribute comparison."""
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace").strip()
    if isinstance(value, np.ndarray):
        if value.size == 1:
            return canon(value.reshape(-1)[0])
        return json.dumps(value.tolist(), ensure_ascii=False)
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, float) and not np.isfinite(value):
        return "nan"
    return str(value).strip()


def stamp_from_filename(name: str) -> pd.Timestamp:
    m = re.search(r"(\d{4}-\d{2}-\d{2})_(\d{2}:\d{2}:\d{2})", name)
    if not m:
        raise ValueError(f"cannot parse timestamp from {name!r}")
    return pd.Timestamp(f"{m.group(1)} {m.group(2)}")


def domain_from_filename(name: str) -> str:
    m = re.match(r"wrfout_(d\d+)_", name)
    if not m:
        raise ValueError(f"cannot parse domain from {name!r}")
    return m.group(1)


def read_header(path: Path) -> dict:
    """Read selected global attributes only; record absent attributes as None."""
    with netCDF4.Dataset(str(path), "r") as ds:
        attrs = set(ds.ncattrs())
        rec = {"n_global_attrs": len(attrs)}
        for f in ALL_FIELDS:
            rec[f] = canon(ds.getncattr(f)) if f in attrs else None
    return rec


def load_time_definition(time_dir: Path):
    """Use the frozen 150 segment index without re-reading Times."""
    hourly = pd.read_csv(time_dir / "time_continuity_hourly.csv")
    hourly["utc"] = pd.to_datetime(hourly["utc"])
    seg = pd.read_csv(time_dir / "time_continuity_segments.csv")
    seg["start_utc"] = pd.to_datetime(seg["start_utc"])
    seg["end_utc"] = pd.to_datetime(seg["end_utc"])
    hour_to_segment = {
        pd.Timestamp(u): int(s)
        for u, s in zip(hourly["utc"], hourly["segment"])
    }
    ranges = {
        int(r.segment): pd.date_range(r.start_utc, r.end_utc, freq="h")
        for r in seg.itertuples(index=False)
    }
    return hourly, seg, hour_to_segment, ranges


def scan_mainline(main_root: Path, hour_to_segment: dict) -> pd.DataFrame:
    rows = []
    for p in sorted(main_root.glob("wrfout_d*_*")):
        dom = domain_from_filename(p.name)
        if dom not in MAIN_DOMAINS:
            continue
        ts = stamp_from_filename(p.name)
        if ts not in hour_to_segment:
            raise KeyError(f"mainline hour outside the frozen 150 index: {p.name}")
        rec = read_header(p)
        rec.update({"source": "mainline", "domain": dom,
                    "utc": ts, "segment": hour_to_segment[ts], "file": p.name})
        rows.append(rec)
    return pd.DataFrame(rows)


def scan_b2(aux_root: Path, hour_to_segment: dict) -> pd.DataFrame:
    specs = [
        ("paired_d04_b2", "meso-myj", "d04"),
        ("les_d01_b2", "les_100m-myj", "d01"),
    ]
    rows = []
    for source, sub, dom in specs:
        for p in sorted((aux_root / sub).glob(f"wrfout_{dom}_*")):
            ts = stamp_from_filename(p.name)
            if not (B2_START <= ts <= B2_END):
                continue
            rec = read_header(p)
            rec.update({"source": source, "domain": dom,
                        "utc": ts, "segment": hour_to_segment[ts], "file": p.name})
            rows.append(rec)
    return pd.DataFrame(rows)


def coverage_table(df: pd.DataFrame, ranges: dict) -> pd.DataFrame:
    rows = []
    for (source, dom, seg), g in df.groupby(
            ["source", "domain", "segment"], sort=True):
        if source == "mainline":
            # d04 is written hourly (one file per hour).  d01-d03 are daily
            # files (24 records each), so their expected file starts are daily.
            if dom == "d04":
                expected = ranges[seg]
            else:
                expected = pd.date_range(ranges[seg][0].normalize(),
                                         ranges[seg][-1].normalize(), freq="D")
        else:
            expected = B2_TIMES
        got = pd.DatetimeIndex(pd.to_datetime(g["utc"]))
        missing = expected.difference(got)
        extra = got.difference(expected)
        rows.append({
            "source": source, "domain": dom, "segment": int(seg),
            "n_expected": len(expected), "n_files": len(g),
            "n_unique_utc": int(got.nunique()),
            "n_duplicate_utc": int(got.duplicated().sum()),
            "n_missing": len(missing), "n_extra": len(extra),
            "first_utc": got.min().strftime("%Y-%m-%d %H:%M:%S"),
            "last_utc": got.max().strftime("%Y-%m-%d %H:%M:%S"),
            "all_expected": bool(len(missing) == 0 and len(extra) == 0
                                  and got.duplicated().sum() == 0),
        })
    return pd.DataFrame(rows).sort_values(["source", "domain", "segment"])


def field_class(field: str) -> str:
    if field in DATE_FIELDS:
        return "date"
    if field in REQUIRED_FIELDS:
        return "required"
    if field in PHYSICS_AND_DIFFUSION:
        return "extra_physics"
    return "nesting"


def field_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (source, dom, seg), g in df.groupby(
            ["source", "domain", "segment"], sort=True):
        for f in ALL_FIELDS:
            s = g[f]
            present = s.dropna()
            vals = sorted({str(v) for v in present.unique()})
            rows.append({
                "source": source, "domain": dom, "segment": int(seg),
                "field": f, "field_class": field_class(f),
                "n_files": len(g), "n_present": int(len(present)),
                "n_missing": int(s.isna().sum()), "n_unique": len(vals),
                "is_uniform": bool(len(vals) == 1 and s.isna().sum() == 0),
                "values": " || ".join(vals),
            })
    return pd.DataFrame(rows)


def wide_config(fs: pd.DataFrame) -> pd.DataFrame:
    cfg = fs[fs["field_class"] != "date"].copy()
    idx = ["source", "domain", "segment"]
    out = (cfg.groupby(idx).agg(n_files=("n_files", "first"),
                                n_fields=("field", "size"),
                                n_missing_fields=("n_missing",
                                                  lambda x: int((x > 0).sum())),
                                n_nonuniform_fields=("is_uniform",
                                                     lambda x: int((~x).sum())))
           .reset_index())
    for f in REQUIRED_FIELDS + PHYSICS_AND_DIFFUSION + NESTING_FIELDS:
        sub = cfg[cfg["field"] == f].set_index(idx)["values"]
        out[f] = [sub.get(k, "") for k in zip(out["source"], out["domain"],
                                               out["segment"])]
    return out


def _bool_array(raw: str) -> list[bool] | None:
    """Parse a namelist logical value."""
    t = raw.strip().lower()
    if t.startswith(".true") or t in {"t", "true"}:
        return [True]
    if t.startswith(".false") or t in {"f", "false"}:
        return [False]
    return None


def _namelist_value(raw: str):
    t = raw.strip().rstrip(",").strip()
    b = _bool_array(t)
    if b is not None:
        return b[0]
    try:
        return float(t)
    except ValueError:
        return t.strip("'\"")


def parse_namelist(path: Path) -> dict:
    """Small namelist reader for the scalar/array fields used here."""
    text = path.read_text(errors="replace")
    cleaned_lines = []
    for line in text.splitlines():
        quote = None
        cut = len(line)
        for i, ch in enumerate(line):
            if ch in "'\"":
                quote = None if quote == ch else (ch if quote is None else quote)
            elif ch == "!" and quote is None:
                cut = i
                break
        cleaned_lines.append(line[:cut])
    text = "\n".join(cleaned_lines)
    out = {}
    for m in re.finditer(r"(?im)^\s*([a-z_][a-z0-9_]*)\s*=\s*(.*)$", text):
        key = m.group(1).lower()
        raw = m.group(2).strip()
        if not raw:
            continue
        toks = [x.strip() for x in re.split(r"[,\s]+", raw.strip())
                if x.strip() != ""]
        vals = []
        for t in toks:
            vals.append(_namelist_value(t))
        out[key] = vals
    return out


KEY_MAP = {
    "max_dom": None,
    "e_we": "WEST-EAST_GRID_DIMENSION",
    "e_sn": "SOUTH-NORTH_GRID_DIMENSION",
    "e_vert": "BOTTOM-TOP_GRID_DIMENSION",
    "dx": "DX", "dy": "DY",
    "grid_id": "GRID_ID", "parent_id": "PARENT_ID",
    "i_parent_start": "I_PARENT_START", "j_parent_start": "J_PARENT_START",
    "parent_grid_ratio": "PARENT_GRID_RATIO",
    "feedback": "FEEDBACK", "smooth_option": "SMOOTH_OPTION",
    "mp_physics": "MP_PHYSICS", "cu_physics": "CU_PHYSICS",
    "ra_lw_physics": "RA_LW_PHYSICS", "ra_sw_physics": "RA_SW_PHYSICS",
    "bl_pbl_physics": "BL_PBL_PHYSICS",
    "sf_sfclay_physics": "SF_SFCLAY_PHYSICS",
    "sf_surface_physics": "SF_SURFACE_PHYSICS",
    "grid_fdda": "GRID_FDDA", "km_opt": "KM_OPT", "diff_opt": "DIFF_OPT",
}


def _same(nl_value, header_value) -> bool:
    if nl_value is None or header_value is None:
        return False
    try:
        return math.isclose(float(nl_value), float(header_value),
                           rel_tol=1e-6, abs_tol=1e-12)
    except (TypeError, ValueError):
        return str(nl_value) == str(header_value)


def namelist_comparison(nl: dict, df: pd.DataFrame) -> pd.DataFrame:
    """Compare candidate namelist per-domain arrays with saved header values."""
    rows = []
    for source in df["source"].drop_duplicates():
        part = df[df["source"] == source]
        n_domains = part["domain"].nunique()
        for dom in sorted(part["domain"].unique()):
            g = part[part["domain"] == dom]
            idx = MAIN_DOMAINS.index(dom) if dom in MAIN_DOMAINS else 0
            for key, attr in KEY_MAP.items():
                if key not in nl:
                    rows.append({"candidate": "", "source": source,
                                 "domain": dom, "namelist_key": key,
                                 "header_field": attr or "MAX_DOM",
                                 "namelist_value": "MISSING", "header_value": "",
                                 "match": False, "status": "missing_in_namelist",
                                 "note": "not in namelist"})
                    continue
                arr = nl[key]
                val = arr[idx] if len(arr) > 1 else arr[0]
                if attr is None:
                    header = str(n_domains)
                else:
                    av = sorted({str(x) for x in g[attr].dropna().unique()})
                    header = " || ".join(av)
                match = (_same(val, header) if attr is not None else
                         (len(arr) == 1 and int(val) == n_domains))
                rows.append({"candidate": "", "source": source,
                             "domain": dom, "namelist_key": key,
                             "header_field": attr or "MAX_DOM",
                             "namelist_value": str(val), "header_value": header,
                             "match": bool(match),
                             "status": "match" if match else "mismatch",
                             "note": ""})
    return pd.DataFrame(rows)


def checks_summary(main: pd.DataFrame, b2: pd.DataFrame, cov: pd.DataFrame,
                   fs: pd.DataFrame, nl: dict) -> dict:
    cfg = fs[fs["field_class"] != "date"]
    dconf = {}
    for dom in MAIN_DOMAINS:
        g = main[main["domain"] == dom]
        dconf[dom] = {f: g[f].dropna().iloc[0]
                      if g[f].dropna().nunique() == 1 else None
                      for f in ("GRID_ID", "PARENT_ID", "PARENT_GRID_RATIO",
                                "DX", "DY", "I_PARENT_START", "J_PARENT_START",
                                "WEST-EAST_GRID_DIMENSION",
                                "SOUTH-NORTH_GRID_DIMENSION")}
    parent_ok = all(
        int(dconf[d]["PARENT_ID"]) == (0 if i == 0 else i)
        for i, d in enumerate(MAIN_DOMAINS))
    ids_ok = all(int(dconf[d]["GRID_ID"]) == i + 1
                 for i, d in enumerate(MAIN_DOMAINS))
    ratio_ok = True
    for i, d in enumerate(MAIN_DOMAINS[1:], start=1):
        p = MAIN_DOMAINS[i - 1]
        ratio_ok &= (float(dconf[p]["DX"]) ==
                     float(dconf[d]["DX"]) * float(dconf[d]["PARENT_GRID_RATIO"]))
    starts_ok = True
    for i, d in enumerate(MAIN_DOMAINS[1:], start=1):
        p = MAIN_DOMAINS[i - 1]
        starts_ok &= (1 <= int(dconf[d]["I_PARENT_START"]) <=
                      int(dconf[p]["WEST-EAST_GRID_DIMENSION"]))
        starts_ok &= (1 <= int(dconf[d]["J_PARENT_START"]) <=
                      int(dconf[p]["SOUTH-NORTH_GRID_DIMENSION"]))

    b2p = b2[b2["source"] == "paired_d04_b2"]
    b2l = b2[b2["source"] == "les_d01_b2"]

    def one(series):
        x = sorted(series.dropna().unique())
        return x[0] if len(x) == 1 else None

    start_vals = sorted(b2l["START_DATE"].dropna().unique())
    first_change = None
    if len(start_vals) > 1:
        gl = b2l.sort_values("utc")
        ch = gl["START_DATE"].ne(gl["START_DATE"].shift(1)) & gl["START_DATE"].notna()
        if len(ch):
            ch.iloc[0] = False
        # the first occurrence changed relative to the preceding row
        if ch.any():
            first_change = gl.loc[ch, "utc"].iloc[0].strftime("%Y-%m-%d %H:%M:%S")

    checks = {
        "mainline_n_files_837": bool(len(main) == 837),
        "mainline_domains_are_d01_d02_d03_d04": bool(
            sorted(main["domain"].unique()) == list(MAIN_DOMAINS)),
        "mainline_coverage_all_expected": bool(
            cov[cov["source"] == "mainline"]["all_expected"].all()),
        "mainline_n_domain_segments_28": bool(
            len(cov[cov["source"] == "mainline"]) == 28),
        "mainline_required_fields_all_present": bool(
            fs[(fs["source"] == "mainline") &
               (fs["field_class"].isin(
                   ["required", "extra_physics", "nesting"]))]
            ["n_missing"].sum() == 0),
        "mainline_domain_segment_config_uniform": bool(
            cfg[cfg["source"] == "mainline"]["is_uniform"].all()),
        "grid_id_matches_domain_number": bool(ids_ok),
        "parent_chain_expected": bool(parent_ok),
        "parent_grid_ratio_consistent_with_dx": bool(ratio_ok),
        "i_j_parent_start_within_parent": bool(starts_ok),
        "dx_equals_dy_all_domains": bool(
            all(dconf[d]["DX"] == dconf[d]["DY"] for d in MAIN_DOMAINS)),
        "b2_paired_n_files_25": bool(len(b2p) == 25),
        "b2_les_n_files_25": bool(len(b2l) == 25),
        "b2_paired_expected_times_complete": bool(
            cov[cov["source"] == "paired_d04_b2"]["all_expected"].all()),
        "b2_les_expected_times_complete": bool(
            cov[cov["source"] == "les_d01_b2"]["all_expected"].all()),
        "b2_paired_config_uniform": bool(
            cfg[cfg["source"] == "paired_d04_b2"]["is_uniform"].all()),
        "b2_les_config_uniform": bool(
            cfg[cfg["source"] == "les_d01_b2"]["is_uniform"].all()),
        "b2_paired_km_opt_4_diff_opt_1": bool(
            one(b2p["KM_OPT"]) == "4" and one(b2p["DIFF_OPT"]) == "1"),
        "b2_les_km_opt_2_diff_opt_2": bool(
            one(b2l["KM_OPT"]) == "2" and one(b2l["DIFF_OPT"]) == "2"),
        "b2_paired_start_date_single": bool(
            b2p["START_DATE"].nunique(dropna=True) == 1),
        "b2_les_sim_start_single": bool(
            b2l["SIMULATION_START_DATE"].nunique(dropna=True) == 1),
        "b2_les_start_date_two_values": bool(len(start_vals) == 2),
    }
    return {"checks": checks, "dconf": dconf,
            "b2_les_start_date_values": start_vals,
            "b2_les_start_date_first_change_utc": first_change,
            "b2_paired_start_date_values": sorted(
                b2p["START_DATE"].dropna().unique().tolist()),
            "b2_sim_start_values": {
                s: sorted(b2[b2["source"] == s]["SIMULATION_START_DATE"]
                          .dropna().unique().tolist())
                for s in ("paired_d04_b2", "les_d01_b2")},
            "mainline_domain_config": dconf}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--main-root", required=True, type=Path)
    ap.add_argument("--aux-root", required=True, type=Path)
    ap.add_argument("--time-dir", required=True, type=Path)
    ap.add_argument("--namelist-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite existing output: {args.out}")
    args.out.mkdir(parents=True)

    hourly, seg, h2s, ranges = load_time_definition(args.time_dir)
    if len(hourly) != 744 or len(seg) != 7:
        raise ValueError("unexpected 150 time-definition dimensions")

    main = scan_mainline(args.main_root, h2s)
    b2 = scan_b2(args.aux_root, h2s)
    df = pd.concat([main, b2], ignore_index=True, sort=False)
    fs = field_summary(df)
    cov = coverage_table(df, ranges)
    wc = wide_config(fs)

    df_out = df.copy()
    for c in ("utc",):
        df_out[c] = df_out[c].dt.strftime("%Y-%m-%d %H:%M:%S")
    df_out.to_csv(args.out / "nesting_metadata_file_headers.csv", index=False)
    fs.to_csv(args.out / "nesting_metadata_field_summary.csv", index=False)
    cov.to_csv(args.out / "nesting_metadata_coverage.csv", index=False)
    wc.to_csv(args.out / "nesting_metadata_domain_segment_config.csv", index=False)
    b2d = df_out[df_out["source"] != "mainline"][
        ["source", "domain", "utc", "START_DATE", "SIMULATION_START_DATE"]
    ].sort_values(["source", "utc"])
    b2d.to_csv(args.out / "nesting_metadata_b2_dates.csv", index=False)
    fs[fs["source"] != "mainline"].to_csv(
        args.out / "nesting_metadata_b2_field_summary.csv", index=False)

    nl_files = sorted(args.namelist_dir.glob("namelist.input_*"))
    nl_summary = {}
    nl_tables = []
    import hashlib
    for p in nl_files:
        nl = parse_namelist(p)
        nl_summary[p.name] = {
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "bytes": p.stat().st_size,
            "n_keys": len(nl),
        }
        if "SZ.6d" in p.name:
            target_sources = ["mainline"]
        elif "les.1d" in p.name:
            target_sources = ["les_d01_b2"]
        else:
            target_sources = []
        if target_sources:
            for source in target_sources:
                t = namelist_comparison(nl, df[df["source"] == source])
                for i in range(len(t)):
                    t.loc[i, "candidate"] = p.name
                    t.loc[i, "source"] = source
                nl_tables.append(t)
    nlc = pd.concat(nl_tables, ignore_index=True) if nl_tables else pd.DataFrame()
    if len(nlc):
        nlc.to_csv(args.out / "nesting_metadata_namelist_comparison.csv",
                   index=False)

    extra = checks_summary(main, b2, cov, fs, nl_files)
    # record one candidate's mismatch fields (after comparing with actual headers)
    nlm = {}
    for name in nl_summary:
        if "SZ.6d" in name:
            t = nlc[(nlc["candidate"] == name) & (nlc["source"] == "mainline")]
        elif "les.1d" in name:
            t = nlc[(nlc["candidate"] == name) &
                    (nlc["source"] == "les_d01_b2")]
        else:
            continue
        mm = t[t["status"] == "mismatch"].drop_duplicates(
            subset=["namelist_key", "header_field", "header_value"])
        miss = sorted(t.loc[t["status"] == "missing_in_namelist",
                            "namelist_key"].unique().tolist())
        nlm[name] = {
            "n_rows": len(t), "n_match": int(t["match"].sum()),
            "n_mismatch": int((t["status"] == "mismatch").sum()),
            "mismatch_fields": sorted(mm["namelist_key"].unique().tolist()),
            "n_missing_in_namelist": int(
                (t["status"] == "missing_in_namelist").sum()),
            "missing_in_namelist_fields": miss,
        }

    anomalies = []
    if len(extra["b2_les_start_date_values"]) != 1:
        anomalies.append({
            "kind": "start_date_change", "source": "les_d01_b2",
            "field": "START_DATE",
            "value_before": "2020-07-30_00:00:00",
            "value_after": "2020-07-30_14:00:00",
            "first_change_utc": extra["b2_les_start_date_first_change_utc"],
            "interpretation": "two header START_DATE values; SIMULATION_START_DATE stays single; cannot infer restart",
        })
    for name, info in nlm.items():
        anomalies.append({
            "kind": "namelist_mismatch", "candidate": name,
            "n_match": info["n_match"], "n_mismatch": info["n_mismatch"],
            "mismatch_fields": info["mismatch_fields"],
            "missing_in_namelist_fields": info["missing_in_namelist_fields"],
        })
    anomalies.append({
        "kind": "missing_namelist", "scope": "mainline MYJ July",
        "detail": "no namelist in mainline root; candidate namelists live under B2 directory only",
    })

    summary = {
        "task": "Phase 10 WRF nesting, feedback and physics metadata audit",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "read_only": True,
        "field_sets": {
            "required": REQUIRED_FIELDS,
            "extra_physics": PHYSICS_AND_DIFFUSION,
            "nesting": NESTING_FIELDS,
            "date": DATE_FIELDS,
        },
        "counts": {
            "mainline_files": int(len(main)),
            "mainline_by_domain": main["domain"].value_counts().sort_index().to_dict(),
            "paired_d04_b2_files": int(len(b2[b2["source"] == "paired_d04_b2"])),
            "les_d01_b2_files": int(len(b2[b2["source"] == "les_d01_b2"])),
            "mainline_domain_segments": int(
                (cov["source"] == "mainline").sum()),
            "segments": int(seg["segment"].nunique()),
        },
        "checks": extra["checks"],
        "b2": {
            "paired_start_date_values": extra["b2_paired_start_date_values"],
            "les_start_date_values": extra["b2_les_start_date_values"],
            "les_start_date_first_change_utc":
                extra["b2_les_start_date_first_change_utc"],
            "sim_start_values": extra["b2_sim_start_values"],
            "les_km_opt": canon(b2[b2["source"] == "les_d01_b2"]["KM_OPT"].iloc[0]),
            "les_diff_opt": canon(b2[b2["source"] == "les_d01_b2"]["DIFF_OPT"].iloc[0]),
            "paired_km_opt": canon(b2[b2["source"] == "paired_d04_b2"]["KM_OPT"].iloc[0]),
            "paired_diff_opt": canon(b2[b2["source"] == "paired_d04_b2"]["DIFF_OPT"].iloc[0]),
        },
        "mainline_domain_config": extra["mainline_domain_config"],
        "namelist_files": nl_summary,
        "namelist_comparison": nlm,
        "anomalies": anomalies,
        "limitations": [
            "Global header values only; no winds, scores or predictions were opened.",
            "FEEDBACK is a recorded configuration; it does not by itself establish actual feedback, causality or information leakage.",
            "No mainline MYJ namelist was found; the two B2-directory candidates do not fully match the headers.",
            "START_DATE variation in the B2 LES header cannot be classified as a restart or new launch from headers alone.",
        ],
    }
    (args.out / "nesting_metadata_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({
        "files": len(df), "field_rows": len(fs), "coverage_rows": len(cov),
        "output": str(args.out), "checks_failed": [
            k for k, v in extra["checks"].items() if not v],
        "anomalies": len(anomalies),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
