#!/usr/bin/env python3
"""Read-only provenance audit of archived PBLH/HFX for the two MYJ domains.

This script does not import the production weather or statics pipeline.  It
re-implements the relevant arithmetic from the stored weights, then compares
the result with the archived weather-hourly CSV.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

try:  # The local unit tests only inspect the small de-identified outputs.
    from netCDF4 import Dataset, default_fillvals
except ImportError:  # pragma: no cover - the server has netCDF4
    Dataset = None
    default_fillvals = {"f4": 9.969209968386869e36}


DOMAINS = ("d01", "d02")
CHECK_VARS = (
    "PBLH", "HFX", "UST", "T2", "Q2", "PSFC", "T", "QVAPOR",
    "P", "PB", "PH", "PHB", "HGT",
)
FILL_ATTRS = (
    "_FillValue", "missing_value", "valid_range", "scale_factor", "add_offset",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def decode_times(raw) -> list[pd.Timestamp]:
    """Decode the WRF Times character matrix without trusting the file name."""
    arr = np.asarray(raw)
    out = []
    for row in arr:
        if arr.dtype.kind == "S":
            text = b"".join(bytes(x) for x in row).decode("ascii")
        elif arr.dtype.kind == "U":
            text = "".join(str(x) for x in row)
        else:
            raise TypeError(f"unsupported Times dtype: {arr.dtype}")
        out.append(pd.Timestamp(text.strip("\x00 ").replace("_", " ")))
    return out


def _attr_text(var, name: str):
    if name not in var.ncattrs():
        return None
    val = var.getncattr(name)
    if isinstance(val, np.ndarray):
        return json.dumps(val.tolist())
    if isinstance(val, (np.generic,)):
        return val.item()
    return val


def audit_slice(var, record: int) -> dict:
    """Return raw/mask/fill statistics for one (time, record) slice."""
    x = var[record]
    data = np.asarray(x)
    mask = np.ma.getmaskarray(x)
    finite = np.isfinite(data)
    dff = float(default_fillvals["f4"])
    return {
        "dims": "x".join(str(d) for d in data.shape),
        "dtype": str(var.dtype),
        "n_values": int(data.size),
        "n_masked": int(mask.sum()),
        "n_nonfinite": int((~finite).sum()),
        "n_default_fill": int(np.count_nonzero(data == dff)),
        "min": float(np.nanmin(data)) if np.any(finite) else None,
        "max": float(np.nanmax(data)) if np.any(finite) else None,
    }


def variable_attrs(var) -> dict:
    attrs = {name: _attr_text(var, name) for name in FILL_ATTRS}
    attrs["has__FillValue"] = attrs["_FillValue"] is not None
    attrs["has_missing_value"] = attrs["missing_value"] is not None
    attrs["has_valid_range"] = attrs["valid_range"] is not None
    attrs["has_scale_factor"] = attrs["scale_factor"] is not None
    attrs["has_add_offset"] = attrs["add_offset"] is not None
    attrs["units"] = _attr_text(var, "units")
    attrs["description"] = _attr_text(var, "description")
    return attrs


def select_hours(fold_table: Path) -> pd.DataFrame:
    folds = pd.read_csv(fold_table)
    selected = []
    for row in folds.itertuples(index=False):
        t0 = pd.Timestamp(row.test_start)
        for hour in (0, 12):
            selected.append({
                "utc": t0 + pd.Timedelta(hours=hour),
                "fold": int(row.fold),
                "selection_reason": "fold_first_day",
            })
    for date in ("2020-07-30", "2020-07-31"):
        for hour in (0, 12):
            ts = pd.Timestamp(f"{date} {hour:02d}:00:00")
            hit = folds[(pd.to_datetime(folds["test_start"]) <= ts)
                        & (ts <= pd.to_datetime(folds["test_end"]))]
            if len(hit) != 1:
                raise ValueError(f"cannot assign fold for {ts}")
            selected.append({
                "utc": ts, "fold": int(hit.iloc[0]["fold"]),
                "selection_reason": "tail_fixed",
            })
    out = pd.DataFrame(selected).sort_values("utc").reset_index(drop=True)
    if out["utc"].duplicated().any() or len(out) != 12:
        raise ValueError("the selection must contain exactly 12 unique UTC times")
    return out


def footprint(weights: dict) -> tuple[list[dict], dict]:
    """Describe, in grid-index space, which source cells feed the 99x120 grid."""
    idx = np.asarray(weights["regrid_idx_mass"]).astype(np.int64)
    w = np.asarray(weights["regrid_w_mass"], dtype=np.float64)
    src_shape = tuple(int(v) for v in weights["regrid_shape_mass"])
    n_y, n_x = src_shape
    rows, cols = np.divmod(idx, n_x)
    used = np.unique(idx)
    nz = w > 0
    used_nz = np.unique(idx[nz])
    r_nz, c_nz = np.divmod(used_nz, n_x)
    counts = nz.sum(axis=1)
    quad_ok = False
    if idx.shape[1] == 4:
        quad_ok = bool(np.all(
            (rows.max(axis=1) - rows.min(axis=1) <= 1)
            & (cols.max(axis=1) - cols.min(axis=1) <= 1)
        ))
    stats = {
        "source_shape": list(src_shape),
        "dest_shape": [99, 120],
        "n_source_cells": n_y * n_x,
        "n_dest_cells": int(idx.shape[0]),
        "n_unique_source_indices": int(used.size),
        "n_unique_source_indices_nonzero": int(used_nz.size),
        "row_min_nonzero": int(r_nz.min()),
        "row_max_nonzero": int(r_nz.max()),
        "col_min_nonzero": int(c_nz.min()),
        "col_max_nonzero": int(c_nz.max()),
        "bbox_rows": int(r_nz.max() - r_nz.min() + 1),
        "bbox_cols": int(c_nz.max() - c_nz.min() + 1),
        "count_one": int((counts == 1).sum()),
        "count_two": int((counts == 2).sum()),
        "count_three": int((counts == 3).sum()),
        "count_four": int((counts == 4).sum()),
        "weight_sum_min": float(w.sum(axis=1).min()),
        "weight_sum_max": float(w.sum(axis=1).max()),
        "weight_sum_max_abs_err": float(np.abs(w.sum(axis=1) - 1.0).max()),
        "weight_min_nonzero": float(w[nz].min()),
        "weight_max": float(w.max()),
        "all_quads_2x2": quad_ok,
        "n_duplicate_indices_per_dest": int(
            sum(len(np.unique(idx[i])) != len(idx[i]) for i in range(len(idx)))
        ),
        "valid_mask_true": int(np.asarray(weights["regrid_valid_mass"]).sum()),
        "valid_mask_total": int(np.asarray(weights["regrid_valid_mass"]).size),
        "valid_mask_all_true": bool(np.asarray(weights["regrid_valid_mass"]).all()),
    }
    return ([{"source": None, **stats}], stats)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wrf-root", type=Path, required=True)
    ap.add_argument("--archive-dir", type=Path, required=True)
    ap.add_argument("--fold-table", type=Path, required=True)
    for d in DOMAINS:
        ap.add_argument(f"--coarse-{d}", type=Path, required=True)
        ap.add_argument(f"--static-{d}", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(f"refusing to overwrite {args.out}")

    chk = select_hours(args.fold_table)
    chk["utc"] = chk["utc"].dt.strftime("%Y-%m-%d %H:%M:%S")
    chk["fold"] = chk["fold"].astype(int)
    output = {"selected_hours": chk.to_dict("records")}

    daily = {}
    for d in DOMAINS:
        weather = pd.read_csv(args.archive_dir / f"weather_hourly_{d}_myj.csv")
        weather["utc"] = pd.to_datetime(weather["utc"])
        daily[d] = weather.set_index("utc")
        if not daily[d].index.is_unique:
            raise ValueError(f"duplicate archive UTC in {d}")

    per_hour: list[dict] = []
    avail_rows: list[dict] = []
    check_rows: list[dict] = []
    footprint_rows: list[dict] = []
    detail: dict = {}
    for d in DOMAINS:
        static = np.load(getattr(args, f"static_{d}"))
        fp_rows, fp_stats = footprint({
            "regrid_idx_mass": static["regrid_idx_mass"],
            "regrid_w_mass": static["regrid_w_mass"],
            "regrid_shape_mass": static["regrid_shape_mass"],
            "regrid_valid_mass": static["regrid_valid_mass"],
        })
        for r in fp_rows:
            r["domain"] = d
            footprint_rows.append(r)
        detail[f"footprint_{d}"] = fp_stats

        for hrow in chk.itertuples(index=False):
            ts = pd.Timestamp(hrow.utc)
            stamp = ts.strftime("%Y%m%dT%H%M%S")
            # WRF for this case writes one 24-record file per UTC day, named at
            # 00:00:00.  The actual record is found from Times below.
            wrf_name = f"wrfout_{d}_{ts.strftime('%Y-%m-%d')}_00:00:00"
            wp = args.wrf_root / wrf_name
            npz_name = f"c_myj_{stamp}.npz"
            cp = getattr(args, f"coarse_{d}") / npz_name
            arc = daily[d].loc[ts]

            row = {
                "domain": d,
                "source": f"{d}_myj",
                "utc": str(ts),
                "fold": int(hrow.fold),
                "selection_reason": hrow.selection_reason,
                "wrf_file": wrf_name,
                "coarse_file": npz_name,
            }
            if not wp.exists() or not cp.exists():
                row["missing_file"] = True
                per_hour.append(row)
                continue

            with Dataset(wp) as ds:
                times = decode_times(ds.variables["Times"][:])
                hits = [i for i, x in enumerate(times) if x == ts]
                if len(hits) != 1:
                    raise ValueError(f"{d}: Times did not select one record for {ts}")
                rec = hits[0]
                row.update({
                    "n_records": len(times),
                    "record_index": rec,
                    "record_matches_calendar_hour": bool(rec == ts.hour),
                    "times_min": str(min(times)),
                    "times_max": str(max(times)),
                })
                for v in CHECK_VARS:
                    if v not in ds.variables:
                        avail_rows.append({
                            "domain": d, "variable": v, "utc": str(ts),
                            "present": False,
                        })
                        continue
                    var = ds.variables[v]
                    s = audit_slice(var, rec)
                    at = variable_attrs(var)
                    avail_rows.append({
                        "domain": d, "variable": v, "utc": str(ts),
                        "present": True, **at, **s,
                    })
                raw_pblh = np.asarray(ds.variables["PBLH"][rec], dtype=np.float32)
                raw_hfx = np.asarray(ds.variables["HFX"][rec], dtype=np.float32)
                raw_ust = np.asarray(ds.variables["UST"][rec], dtype=np.float32)
                hgt = np.asarray(ds.variables["HGT"][rec], dtype=np.float32)

            with np.load(cp) as co:
                for k in ("c_pblh", "c_hfx", "c_ust"):
                    if k not in co.files:
                        raise KeyError(f"{npz_name}: missing {k}")
                c_pblh = np.asarray(co["c_pblh"], dtype=np.float32)
                c_hfx = np.asarray(co["c_hfx"], dtype=np.float32)
                c_ust = np.asarray(co["c_ust"], dtype=np.float32)

            idx = np.asarray(static["regrid_idx_mass"]).astype(np.int64)
            w = np.asarray(static["regrid_w_mass"], dtype=np.float64)
            mask = np.asarray(static["regrid_valid_mass"]).reshape(99, 120) > 0.5
            p64 = (c_pblh.ravel().astype(np.float64)[idx] * w).sum(axis=1).reshape(99, 120)
            h64 = (c_hfx.ravel().astype(np.float64)[idx] * w).sum(axis=1).reshape(99, 120)
            p_med = float(np.nanmedian(p64[mask]))
            h_med = float(np.nanmedian(h64[mask]))
            p32_val = float(np.float32(p_med))
            h32_val = float(np.float32(h_med))
            p_native = np.nanmedian(
                (c_pblh.ravel()[idx] * w.astype(np.float32)).sum(axis=1).reshape(99, 120)[mask]
            )
            h_native = np.nanmedian(
                (c_hfx.ravel()[idx] * w.astype(np.float32)).sum(axis=1).reshape(99, 120)[mask]
            )
            p_mean = float(np.nanmean(p64[mask]))
            h_mean = float(np.nanmean(h64[mask]))
            n_valid = int(np.isfinite(p64[mask]).sum())

            row.update({
                "archive_PBLH": float(arc["PBLH"]),
                "recomputed_PBLH": p_med,
                "abs_diff_PBLH": abs(p_med - float(arc["PBLH"])),
                "rel_diff_PBLH": abs(p_med - float(arc["PBLH"])) / abs(float(arc["PBLH"])),
                "archive_HFX": float(arc["HFX"]),
                "recomputed_HFX": h_med,
                "abs_diff_HFX": abs(h_med - float(arc["HFX"])),
                "rel_diff_HFX": abs(h_med - float(arc["HFX"])) / abs(float(arc["HFX"])),
                "archive_n": float(arc["n"]),
                "archive_coverage": float(arc["coverage"]),
                "n_mask_true": int(mask.sum()),
                "n_valid": n_valid,
                "n_missing": int(mask.size - n_valid),
                "spatial_mean_PBLH": p_mean,
                "spatial_mean_HFX": h_mean,
                "mean_minus_median_PBLH": p_mean - p_med,
                "mean_minus_median_HFX": h_mean - h_med,
                "wrf_pblh_min": float(np.nanmin(raw_pblh)),
                "wrf_pblh_max": float(np.nanmax(raw_pblh)),
                "wrf_hfx_min": float(np.nanmin(raw_hfx)),
                "wrf_hfx_max": float(np.nanmax(raw_hfx)),
                "npz_c_pblh_min": float(np.nanmin(c_pblh)),
                "npz_c_pblh_max": float(np.nanmax(c_pblh)),
                "npz_c_hfx_min": float(np.nanmin(c_hfx)),
                "npz_c_hfx_max": float(np.nanmax(c_hfx)),
                "src_vs_npz_PBLH_max_abs": float(np.nanmax(np.abs(raw_pblh.astype(np.float64) - c_pblh.astype(np.float64)))),
                "src_vs_npz_HFX_max_abs": float(np.nanmax(np.abs(raw_hfx.astype(np.float64) - c_hfx.astype(np.float64)))),
                "src_vs_npz_UST_max_abs": float(np.nanmax(np.abs(raw_ust.astype(np.float64) - c_ust.astype(np.float64)))),
                "HGT_min": float(np.nanmin(hgt)),
                "HGT_max": float(np.nanmax(hgt)),
                "recomputed_PBLH_float32": p32_val,
                "recomputed_HFX_float32": h32_val,
                "abs_diff_to_float32_PBLH": abs(p32_val - float(arc["PBLH"])),
                "abs_diff_to_float32_HFX": abs(h32_val - float(arc["HFX"])),
                "native32_PBLH": float(p_native),
                "native32_HFX": float(h_native),
                "abs_diff_native32_PBLH": abs(float(p_native) - float(arc["PBLH"])),
                "abs_diff_native32_HFX": abs(float(h_native) - float(arc["HFX"])),
            })
            per_hour.append(row)

    per_hour_df = pd.DataFrame(per_hour)
    sparse = per_hour_df.isna().sum().to_dict()
    checks = {
        "n_selected_hours": 12,
        "n_domains": 2,
        "n_hour_rows": int(len(per_hour_df)),
        "all_hour_rows_have_both_archive_and_recompute": bool(
            per_hour_df["abs_diff_PBLH"].notna().all()
            and per_hour_df["abs_diff_HFX"].notna().all()
        ),
        "no_missing_files": bool(per_hour_df["missing_file"].isna().all())
        if "missing_file" in per_hour_df
        else True,
        "all_times_selected_exactly_one_record": bool(
            per_hour_df["record_index"].notna().all()
        ),
        "all_record_index_matches_calendar_hour": bool(
            per_hour_df["record_matches_calendar_hour"].astype(bool).all()
        ),
        "max_abs_diff_PBLH": float(per_hour_df["abs_diff_PBLH"].max()),
        "max_abs_diff_HFX": float(per_hour_df["abs_diff_HFX"].max()),
        "max_abs_diff_to_float32_PBLH": float(per_hour_df["abs_diff_to_float32_PBLH"].max()),
        "max_abs_diff_to_float32_HFX": float(per_hour_df["abs_diff_to_float32_HFX"].max()),
        "max_rel_diff_PBLH": float(per_hour_df["rel_diff_PBLH"].max()),
        "max_rel_diff_HFX": float(per_hour_df["rel_diff_HFX"].max()),
        "max_abs_diff_native32_PBLH": float(per_hour_df["abs_diff_native32_PBLH"].max()),
        "max_abs_diff_native32_HFX": float(per_hour_df["abs_diff_native32_HFX"].max()),
        "max_src_vs_npz_PBLH": float(per_hour_df["src_vs_npz_PBLH_max_abs"].max()),
        "max_src_vs_npz_HFX": float(per_hour_df["src_vs_npz_HFX_max_abs"].max()),
        "max_src_vs_npz_UST": float(per_hour_df["src_vs_npz_UST_max_abs"].max()),
        "n_valid_values": sorted(per_hour_df["n_valid"].dropna().astype(int).unique().tolist()),
        "all_n_valid_11880": bool((per_hour_df["n_valid"] == 11880).all()),
        "all_nMissing_0": bool((per_hour_df["n_missing"] == 0).all()),
        "all_coverage_1": bool(np.allclose(per_hour_df["archive_coverage"], 1.0)),
        "all_archive_n_11880": bool((per_hour_df["archive_n"] == 11880).all()),
        "min_mean_minus_median_PBLH": float(per_hour_df["mean_minus_median_PBLH"].min()),
        "max_mean_minus_median_PBLH": float(per_hour_df["mean_minus_median_PBLH"].max()),
        "min_mean_minus_median_HFX": float(per_hour_df["mean_minus_median_HFX"].min()),
        "max_mean_minus_median_HFX": float(per_hour_df["mean_minus_median_HFX"].max()),
    }
    checks["float64_weight_path_all_within_1e-4"] = bool(
        checks["max_abs_diff_PBLH"] < 1e-4
        and checks["max_abs_diff_HFX"] < 1e-4
    )
    checks["native_float32_path_all_within_1e-12"] = bool(
        checks["max_abs_diff_native32_PBLH"] < 1e-12
        and checks["max_abs_diff_native32_HFX"] < 1e-12
    )
    checks["all_src_finite"] = bool(
        (per_hour_df["src_vs_npz_PBLH_max_abs"].notna()).all()
        and (per_hour_df["wrf_pblh_min"].notna()).all()
    )
    checks["all_src_vs_npz_exact"] = bool(
        checks["max_src_vs_npz_PBLH"] == 0.0
        and checks["max_src_vs_npz_HFX"] == 0.0
        and checks["max_src_vs_npz_UST"] == 0.0
    )

    av = pd.DataFrame(avail_rows)
    if len(av):
        present = av[av["present"]].copy()
        group_cols = ["domain", "variable"]
        agg = present.groupby(group_cols, dropna=False).agg(
            n_time_checked=("utc", "nunique"),
            n_values_checked=("n_values", "sum"),
            n_masked_total=("n_masked", "sum"),
            n_nonfinite_total=("n_nonfinite", "sum"),
            n_default_fill_total=("n_default_fill", "sum"),
            units=("units", "first"),
            description=("description", "first"),
            dims=("dims", "first"),
            dtype=("dtype", "first"),
            min=("min", "min"),
            max=("max", "max"),
            has__FillValue=("has__FillValue", "max"),
            has_missing_value=("has_missing_value", "max"),
            has_valid_range=("has_valid_range", "max"),
            has_scale_factor=("has_scale_factor", "max"),
            has_add_offset=("has_add_offset", "max"),
        ).reset_index()
    else:
        agg = pd.DataFrame()
    checks["variables_missing_any_time"] = sorted(
        set(av.loc[~av["present"], "variable"].astype(str)) if len(av) else []
    )
    checks["all_13_header_variables_present_both_domains_all_12_times"] = bool(
        len(av) and av["present"].all() and len(agg) == 26
    )
    if len(agg):
        checks["all_units_equal_between_domains"] = bool(
            (agg.groupby("variable")["units"].nunique() == 1).all()
        )
        checks["nonzero_auto_mask_total"] = int(agg["n_masked_total"].sum())
        checks["nonzero_nonfinite_total"] = int(agg["n_nonfinite_total"].sum())
        checks["nonzero_default_fill_total"] = int(agg["n_default_fill_total"].sum())
        checks["any_fill_or_scale_attrs"] = bool(
            agg[["has__FillValue", "has_missing_value", "has_valid_range",
                 "has_scale_factor", "has_add_offset"]].any().any()
        )

    footprint_df = pd.DataFrame(footprint_rows)
    args.out.mkdir(parents=True, exist_ok=False)
    per_hour_df.to_csv(args.out / "v2_pbl_source_recompute_12h.csv", index=False)
    av.to_csv(args.out / "v2_pbl_source_variable_availability_by_time.csv", index=False)
    agg.to_csv(args.out / "v2_pbl_source_variable_availability_summary.csv", index=False)
    footprint_df.to_csv(args.out / "v2_pbl_source_regrid_footprint.csv", index=False)
    chk.to_csv(args.out / "v2_pbl_source_selected_hours.csv", index=False)
    (args.out / "v2_pbl_source_checks.json").write_text(
        json.dumps({"checks": checks, "detail": detail}, ensure_ascii=False, indent=2, default=str)
        + "\n", encoding="utf-8"
    )
    print(json.dumps(checks, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
