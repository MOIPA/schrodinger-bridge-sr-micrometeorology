#!/usr/bin/env python3
"""Read-only time-continuity audit of the Shenzhen MYJ mainline WRF files.

Only WRF time metadata and the existing third-round test-fold index are read.
No forecast field, score, or prediction is opened, and no model is run.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

try:  # tests exercise the pure helpers without netCDF4
    import netCDF4
except ImportError:  # pragma: no cover
    netCDF4 = None


DOMAINS = ("d01", "d02", "d04")
START = pd.Timestamp("2020-07-01 00:00:00")
END_HOUR = pd.Timestamp("2020-07-31 23:00:00")
END_FRAME = pd.Timestamp("2020-07-31 23:50:00")
EXPECTED_HOURS = pd.date_range(START, END_HOUR, freq="h")
STEP = {"d01": "h", "d02": "h", "d04": "10min"}


def expected_frames(domain: str) -> pd.DatetimeIndex:
    end = END_FRAME if domain == "d04" else END_HOUR
    return pd.date_range(START, end, freq=STEP[domain])


def decode_times(raw) -> pd.DatetimeIndex:
    """Decode a WRF ``Times`` char array, accepting bytes or unicode arrays."""
    a = np.asarray(np.ma.getdata(np.asarray(raw)))
    if a.dtype.kind in "SU":
        if a.ndim == 2:
            vals = [b"".join(row.tolist()).decode("ascii").strip("\x00 ")
                    if a.dtype.kind == "S" else "".join(row.tolist()).strip("\x00 ")
                    for row in a]
        elif a.ndim == 1:
            vals = [a.tobytes().decode("ascii").strip("\x00 ")
                    if a.dtype.kind == "S" else "".join(a.tolist()).strip("\x00 ")]
        else:
            raise ValueError(f"unexpected Times shape: {a.shape}")
    else:
        vals = [str(x) for x in a.ravel()]
    out = pd.to_datetime(vals, format="%Y-%m-%d_%H:%M:%S")
    return pd.DatetimeIndex(out)


def coverage(times, domain: str) -> dict:
    """Compare observed timestamps with the uniform expected time axis."""
    got = pd.DatetimeIndex(pd.to_datetime(list(times)))
    exp = expected_frames(domain)
    return {
        "n_expected": int(len(exp)),
        "n_observed": int(len(got)),
        "n_unique": int(got.nunique()),
        "n_duplicate": int(got.duplicated().sum()),
        "n_missing": int(len(exp.difference(got))),
        "n_extra": int(len(got.difference(exp))),
        "first": got.min().strftime("%Y-%m-%d %H:%M:%S") if len(got) else "",
        "last": got.max().strftime("%Y-%m-%d %H:%M:%S") if len(got) else "",
        "all_expected": bool(len(exp.difference(got)) == 0 and len(got.difference(exp)) == 0),
    }


def _timestamp_from_filename(name: str) -> pd.Timestamp | None:
    try:
        return pd.Timestamp(name.rsplit("_", 2)[1] + " " + name.rsplit("_", 2)[2].replace(".nc", ""))
    except Exception:
        return None


def scan(root: Path, domain: str) -> tuple[pd.DataFrame, list[dict], dict]:
    """Read only Times, ITIMESTEP, XTIME and date attributes for one domain."""
    files = sorted(root.glob(f"wrfout_{domain}_*"))
    if not files:
        raise FileNotFoundError(f"no files for {domain}")
    recs: list[dict] = []
    meta: list[dict] = []
    restart_attrs: set[str] = set()
    restart_vars: set[str] = set()
    for p in files:
        with netCDF4.Dataset(str(p), "r") as ds:
            t = decode_times(ds.variables["Times"][:])
            it = np.asarray(ds.variables["ITIMESTEP"][:]).astype("int64").ravel()
            xt = np.asarray(ds.variables["XTIME"][:]).astype("float64").ravel()
            sim = str(ds.getncattr("SIMULATION_START_DATE")).strip()
            sta = str(ds.getncattr("START_DATE")).strip()
            if len({len(t), len(it), len(xt)}) != 1:
                raise ValueError(f"length mismatch in {p.name}")
            names = list(ds.ncattrs())
            restart_attrs.update(n for n in names if "RESTART" in n.upper())
            restart_vars.update(n for n in ds.variables if "RESTART" in n.upper())
            for k in range(len(t)):
                recs.append({
                    "domain": domain,
                    "utc": t[k],
                    "file": p.name,
                    "it": int(it[k]),
                    "xtime": float(xt[k]),
                    "sim_start": sim,
                    "start_date": sta,
                })
            fn_t = _timestamp_from_filename(p.name)
            meta.append({
                "file": p.name,
                "n_frames": int(len(t)),
                "first": t.min().strftime("%Y-%m-%d %H:%M:%S") if len(t) else "",
                "file_time": fn_t.strftime("%Y-%m-%d %H:%M:%S") if fn_t is not None else "",
                "filename_matches_first": bool(fn_t is not None and len(t) and fn_t == t[0]),
                "has_flag_restart": "FLAG_RESTART" in names,
            })
    df = pd.DataFrame(recs)
    df["utc"] = pd.to_datetime(df["utc"])
    df = df.sort_values("utc").reset_index(drop=True)
    detail = {
        "n_files": len(files),
        "restart_attr_names": sorted(restart_attrs),
        "restart_var_names": sorted(restart_vars),
        "n_flag_restart_files": int(sum(m["has_flag_restart"] for m in meta)),
        "n_filename_mismatch": int(sum(not m["filename_matches_first"] for m in meta)),
        "frames_per_file_values": sorted(set(m["n_frames"] for m in meta)),
        "first_frame": df["utc"].min().strftime("%Y-%m-%d %H:%M:%S"),
        "last_frame": df["utc"].max().strftime("%Y-%m-%d %H:%M:%S"),
    }
    return df, meta, detail


def add_change_flags(h: pd.DataFrame) -> pd.DataFrame:
    """Add per-domain transitions on the hourly selected frames."""
    for d in DOMAINS:
        for c in ("it", "xtime"):
            h[f"{d}_{c}_decrease"] = h[f"{d}_{c}"] < h[f"{d}_{c}"].shift(1)
        for c in ("sim_start", "start_date"):
            h[f"{d}_{c}_change"] = (
                h[f"{d}_{c}"].notna() & h[f"{d}_{c}"].shift(1).notna()
                & (h[f"{d}_{c}"] != h[f"{d}_{c}"].shift(1))
            )
        h[f"{d}_clock_reset"] = (
            h[f"{d}_it_decrease"] | h[f"{d}_xtime_decrease"]
        )
    return h


def transition_rows(h: pd.DataFrame) -> pd.DataFrame:
    """Long table: one row per domain x hour carrying any time-field event."""
    rows = []
    for i in h.index:
        for d in DOMAINS:
            flags = {
                "it_decreased": bool(h.at[i, f"{d}_it_decrease"]),
                "xtime_decreased": bool(h.at[i, f"{d}_xtime_decrease"]),
                "sim_start_changed": bool(h.at[i, f"{d}_sim_start_change"]),
                "start_date_changed": bool(h.at[i, f"{d}_start_date_change"]),
            }
            if not any(flags.values()):
                continue
            if i == 0:
                continue
            kinds = [k for k, v in flags.items() if v]
            if flags["sim_start_changed"] and h.at[i, f"{d}_clock_reset"]:
                kind = "clock_reset_with_sim_start_change"
            elif h.at[i, f"{d}_clock_reset"]:
                kind = "clock_reset_without_sim_start_change"
            else:
                kind = "start_date_change_only"
            rows.append({
                "domain": d, "hour_index": int(i),
                "utc": h.at[i, "utc"],
                "previous_utc": h.at[i - 1, "utc"],
                "sim_start_before": h.at[i - 1, f"{d}_sim_start"],
                "sim_start_after": h.at[i, f"{d}_sim_start"],
                "start_date_before": h.at[i - 1, f"{d}_start_date"],
                "start_date_after": h.at[i, f"{d}_start_date"],
                "it_before": int(h.at[i - 1, f"{d}_it"]),
                "it_after": int(h.at[i, f"{d}_it"]),
                "xtime_before": float(h.at[i - 1, f"{d}_xtime"]),
                "xtime_after": float(h.at[i, f"{d}_xtime"]),
                **flags,
                "clock_reset": bool(h.at[i, f"{d}_clock_reset"]),
                "signal_set": "+".join(kinds),
                "classification": kind,
            })
    return pd.DataFrame(rows)


def fold_map_from_splits(split_dir: Path) -> pd.Series:
    """Third-round test-fold index; no values or scores are read."""
    m: dict[pd.Timestamp, int] = {}
    for f in range(1, 5):
        p = split_dir / f"fold{f}" / "split.json"
        if not p.exists():
            p = split_dir / f"fold{f}" / "static" / "split.json"
        with p.open() as fh:
            d = json.load(fh)
        assert int(d["fold"]) == f
        for s in d["hours"]["test"]:
            ts = pd.Timestamp(s.replace("T", " "))
            if ts in m:
                raise ValueError(f"overlapping test folds at {ts}")
            m[ts] = f
    s = pd.Series(m, dtype="float")
    s.index = pd.DatetimeIndex(s.index)
    return s.reindex(EXPECTED_HOURS)


def segments_from_sim_start(h: pd.DataFrame) -> pd.DataFrame:
    """Segments delimited by a SIMULATION_START_DATE change (d01 as index)."""
    ch = h["d01_sim_start"].ne(h["d01_sim_start"].shift())
    sid = ch.cumsum()
    out = []
    for k, g in h.groupby(sid, sort=True):
        out.append({
            "segment": int(k - 1),
            "sim_start_date": g["d01_sim_start"].iloc[0],
            "start_utc": g["utc"].iloc[0].strftime("%Y-%m-%d %H:%M"),
            "end_utc": g["utc"].iloc[-1].strftime("%Y-%m-%d %H:%M"),
            "n_hours": int(len(g)),
            "start_hour_index": int(g.index[0]),
            "start_is_clock_reset": bool(g["d01_clock_reset"].iloc[0]),
        })
    return pd.DataFrame(out)


def build(root: Path, split_dir: Path) -> tuple[pd.DataFrame, dict, dict[str, pd.DataFrame]]:
    """Return hourly table, summary, and supplemental tables."""
    frames = {}
    detail = {}
    for d in DOMAINS:
        f, _meta, det = scan(root, d)
        frames[d] = f
        detail[d] = det

    # Selected-frame tables: the loader/evaluator keeps only minute :00.
    selected = {
        d: frames[d][frames[d]["utc"].dt.minute == 0]
        .set_index("utc").reindex(EXPECTED_HOURS)
        for d in DOMAINS
    }
    if any(len(selected[d]) != len(EXPECTED_HOURS) for d in DOMAINS):
        raise ValueError("hourly selection does not have 744 rows")

    h = pd.DataFrame({
        "utc": EXPECTED_HOURS,
        "hour_index": np.arange(len(EXPECTED_HOURS)),
    })
    for d in DOMAINS:
        s = selected[d]
        h[f"{d}_present"] = s["it"].notna().to_numpy()
        h[f"{d}_it"] = s["it"].to_numpy(dtype="float64")
        h[f"{d}_xtime"] = s["xtime"].to_numpy()
        h[f"{d}_sim_start"] = s["sim_start"].to_numpy()
        h[f"{d}_start_date"] = s["start_date"].to_numpy()
    for d in ("d01", "d02"):
        h[f"{d}_n_records_this_hour"] = (
            frames[d].groupby("utc").size().reindex(EXPECTED_HOURS).to_numpy()
        )
    f4 = frames["d04"].assign(
        hour=frames["d04"]["utc"].dt.floor("h"),
        minute=frames["d04"]["utc"].dt.minute,
    )
    h["d04_n_records_this_hour"] = (
        f4.groupby("hour").size().reindex(EXPECTED_HOURS).to_numpy()
    )
    h["d04_minute_pattern"] = (
        f4.groupby("hour")["minute"].apply(lambda x: ",".join(map(str, sorted(x))))
        .reindex(EXPECTED_HOURS).to_numpy()
    )
    h["d04_selected_frame"] = h["utc"].dt.strftime("%Y-%m-%d %H:%M:%S")
    h["d04_n_selected_minute0"] = (
        frames["d04"][frames["d04"]["utc"].dt.minute == 0]
        .groupby("utc").size().reindex(EXPECTED_HOURS).fillna(0).to_numpy(dtype=int)
    )
    h = add_change_flags(h)
    h["segment"] = (
        h["d01_sim_start"].ne(h["d01_sim_start"].shift()).cumsum().astype(int) - 1
    )
    fm = fold_map_from_splits(split_dir)
    h["test_fold"] = fm.to_numpy()

    tr = transition_rows(h)
    seg = segments_from_sim_start(h)

    # Coverage and structural checks per domain, on all frames not only hours.
    dom_rows = []
    for d in DOMAINS:
        c = coverage(frames[d]["utc"], d)
        f = frames[d]
        # all-frame transition counts
        it_down = int((f["it"].diff() < 0).sum())
        xt_down = int((f["xtime"].diff() < 0).sum())
        # frame spacing
        diffs = f["utc"].diff().dropna().dt.total_seconds() / 60.0
        dom_rows.append({
            "domain": d, "n_files": detail[d]["n_files"],
            **c,
            "records_per_file": "|".join(map(str, detail[d]["frames_per_file_values"])),
            "n_filename_mismatch": detail[d]["n_filename_mismatch"],
            "n_flag_restart_files": detail[d]["n_flag_restart_files"],
            "n_it_decrease_all_frames": it_down,
            "n_xtime_decrease_all_frames": xt_down,
            "n_it_decrease_hourly": int(h[f"{d}_it_decrease"].sum()),
            "n_xtime_decrease_hourly": int(h[f"{d}_xtime_decrease"].sum()),
            "n_clock_reset_hourly": int(h[f"{d}_clock_reset"].sum()),
            "n_sim_start_change": int(h[f"{d}_sim_start_change"].sum()),
            "n_start_date_change": int(h[f"{d}_start_date_change"].sum()),
        })
    domdf = pd.DataFrame(dom_rows)

    folds = []
    any_event = np.zeros(len(h), dtype=bool)
    for d in DOMAINS:
        any_event |= h[f"{d}_clock_reset"].to_numpy()
    for f in range(1, 5):
        ts = h["utc"].dt.strftime("%Y-%m-%d %H:%M:%S")
        testmask = h["test_fold"].eq(f).to_numpy()
        ev = h.loc[testmask & any_event, "utc"].dt.strftime("%Y-%m-%d %H:%M").tolist()
        folds.append({
            "fold": f, "test_start": h.loc[testmask, "utc"].min().strftime("%Y-%m-%d %H:%M"),
            "test_end": h.loc[testmask, "utc"].max().strftime("%Y-%m-%d %H:%M"),
            "n_test_hours": int(testmask.sum()),
            "n_clock_reset_boundaries": int((testmask & any_event).sum()),
            "clock_reset_boundaries": "|".join(ev),
            "n_segments_covered": int(h.loc[testmask, "segment"].nunique()),
            "segments_covered": "|".join(map(str, sorted(h.loc[testmask, "segment"].unique()))),
        })
    folddf = pd.DataFrame(folds)

    # Consistency checks across all domains and against the test index.
    def eq_dom_safe(col: str) -> bool:
        a = h[f"d01_{col}"].to_numpy(dtype=object)
        b = h[f"d02_{col}"].to_numpy(dtype=object)
        c = h[f"d04_{col}"].to_numpy(dtype=object)
        return bool(all(
            bool(((x == y) | (pd.isna(x) & pd.isna(y))).all())
            for x, y in ((a, b), (a, c))
        ))

    checks = {
        "all_domains_744_hours_present": bool(all(h[f"{d}_present"].all() for d in DOMAINS)),
        "d01_d02_hourly_xtime_equal": bool((h["d01_xtime"] == h["d02_xtime"]).all()),
        "d04_xtime_matches_d01_within_0p1_min": bool(
            (h["d04_xtime"] - h["d01_xtime"]).abs().le(0.1).all()
        ),
        "d01_d02_d04_hourly_sim_start_equal": eq_dom_safe("sim_start"),
        "d01_d02_d04_hourly_start_date_equal": eq_dom_safe("start_date"),
        "d01_d02_d04_it_decrease_flags_equal": eq_dom_safe("it_decrease"),
        "d01_d02_d04_xtime_decrease_flags_equal": eq_dom_safe("xtime_decrease"),
        "d01_d02_d04_clock_reset_flags_equal": eq_dom_safe("clock_reset"),
        "d01_d02_d04_sim_start_change_flags_equal": eq_dom_safe("sim_start_change"),
        "d01_d02_d04_start_date_change_flags_equal": eq_dom_safe("start_date_change"),
        "d01_d02_one_hourly_record_each_hour": bool(
            h["d01_n_records_this_hour"].eq(1).all()
            and h["d02_n_records_this_hour"].eq(1).all()
        ),
        "d04_six_records_each_hour": bool(h["d04_n_records_this_hour"].eq(6).all()),
        "d04_all_six_ten_minute_frames_each_hour": bool(
            h["d04_minute_pattern"].eq("0,10,20,30,40,50").all()
        ),
        "d04_exactly_one_minute0_frame_each_hour": bool(h["d04_n_selected_minute0"].eq(1).all()),
        "test_fold_exactly_one_or_zero_per_hour": bool(h["test_fold"].notna().sum() == 672),
        "test_fold_has_168_hours_each": bool(
            all(h["test_fold"].eq(f).sum() == 168 for f in range(1, 5))
        ),
    }

    boundaries = h.loc[h["d01_sim_start_change"], ["hour_index", "utc"]].copy()
    b_list = []
    for i in boundaries["hour_index"].astype(int):
        rec = {
            "hour_index": int(i),
            "utc": h.at[i, "utc"].strftime("%Y-%m-%d %H:%M"),
            "sim_start_before": h.at[i - 1, "d01_sim_start"],
            "sim_start_after": h.at[i, "d01_sim_start"],
            "it_before": int(h.at[i - 1, "d01_it"]),
            "it_after": int(h.at[i, "d01_it"]),
            "xtime_before": float(h.at[i - 1, "d01_xtime"]),
            "xtime_after": float(h.at[i, "d01_xtime"]),
            "clock_reset": bool(h.at[i, "d01_clock_reset"]),
        }
        b_list.append(rec)

    n_files_dir = list(root.iterdir())
    nm = [p.name for p in n_files_dir if "namelist" in p.name.lower()]
    rst = [p.name for p in n_files_dir if p.name.lower().startswith("wrfrst")]

    summary = {
        "task": "Phase 10 mainline MYJ 2020-07 WRF time-continuity audit",
        "branch": "experiment/phase10-time-continuity",
        "base_commit": "c0ce71c",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "read_only": True,
        "no_model_run": True,
        "expected_hours": int(len(EXPECTED_HOURS)),
        "domains": detail,
        "checks": checks,
        "coverage": {
            d: {k: v for k, v in coverage(frames[d]["utc"], d).items()}
            for d in DOMAINS
        },
        "boundaries": b_list,
        "counts": {
            "clock_reset_hours_d01": int(h["d01_clock_reset"].sum()),
            "sim_start_change_hours": int(h["d01_sim_start_change"].sum()),
            "start_date_change_hours": int(h["d01_start_date_change"].sum()),
            "start_date_change_without_clock_reset": int(
                (h["d01_start_date_change"] & ~h["d01_clock_reset"]).sum()
            ),
            "start_date_change_with_clock_reset": int(
                (h["d01_start_date_change"] & h["d01_clock_reset"]).sum()
            ),
            "time_gap_hours": int(len(EXPECTED_HOURS) - h["d01_present"].sum()),
            "duplicate_hours": int(h["utc"].duplicated().sum()),
            "n_segments_sim_start": int(len(seg)),
            "d04_minus_d01_xtime_max_abs_min": float(
                (h["d04_xtime"] - h["d01_xtime"]).abs().max()
            ),
            "hours_with_d04_xtime_fractional": int(
                ((h["d04_xtime"] - h["d01_xtime"]).abs() > 1e-9).sum()
            ),
        },
        "restart_evidence": {
            "flag_restart_attr_files": int(sum(detail[d]["n_flag_restart_files"] for d in DOMAINS)),
            "restart_named_attr_names": sorted(set().union(*[set(detail[d]["restart_attr_names"]) for d in DOMAINS])),
            "restart_named_var_names": sorted(set().union(*[set(detail[d]["restart_var_names"]) for d in DOMAINS])),
            "namelist_files_in_wrf_dir": nm,
            "wrfrst_files_in_wrf_dir": rst,
            "note": "absence of a history-file flag does not prove no restart; classification is not asserted",
        },
        "event_categories": (
            tr["classification"].value_counts().to_dict() if len(tr) else {}
        ),
        "segments": seg.to_dict("records"),
        "test_folds": folddf.to_dict("records"),
    }

    # JSON-friendly conversion of numpy scalars in nested records.
    def clean(x):
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items()}
        if isinstance(x, list):
            return [clean(v) for v in x]
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, (np.floating,)):
            return float(x)
        if isinstance(x, (np.bool_,)):
            return bool(x)
        return x
    summary = clean(summary)

    return h, summary, {"transitions": tr, "domains": domdf, "folds": folddf, "segments": seg}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wrf-dir", required=True, type=Path)
    ap.add_argument("--split-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite existing output: {args.out.name}")
    args.out.mkdir(parents=True)
    h, summary, tabs = build(args.wrf_dir, args.split_dir)
    h.to_csv(args.out / "time_continuity_hourly.csv", index=False)
    tabs["transitions"].to_csv(args.out / "time_continuity_transitions.csv", index=False)
    tabs["domains"].to_csv(args.out / "time_continuity_domains.csv", index=False)
    tabs["folds"].to_csv(args.out / "time_continuity_test_folds.csv", index=False)
    tabs["segments"].to_csv(args.out / "time_continuity_segments.csv", index=False)
    with (args.out / "time_continuity_summary.json").open("w") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    print(json.dumps({"checks": summary["checks"], "counts": summary["counts"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
