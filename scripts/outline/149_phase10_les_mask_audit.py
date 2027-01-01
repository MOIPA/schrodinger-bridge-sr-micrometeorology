#!/usr/bin/env python3
"""Read-only mask/fill audit of the data slices used by Phase 10 B2.

This script does not train, infer, or recompute the B2 result.  It reads the
source netCDF slices named by 147's actual read calls, plus the cached
mainline diagnostics / fine and coarse fields, and records:

* values seen through netCDF4's automatic mask/scale decoding;
* whether ``np.asarray`` would discard a non-empty mask;
* explicit ``_FillValue``, ``missing_value``, library default fill,
  valid-range violations, and scale/offset presence.

All comparisons to fill sentinels are made on the undecoded (raw) data.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:  # tests can exercise the pure summary helpers without netCDF4
    import netCDF4
except ImportError:  # pragma: no cover
    netCDF4 = None


HOURS = pd.date_range("2020-07-30 01:00", periods=25, freq="h")
STAMPS = HOURS.strftime("%Y%m%dT%H%M%S")
TAG = "p4_27to1_reg_p10r2_fold4_{}"

STRATA = [
    "all", "day", "night", "urban", "rural", "weak", "mid", "strong",
    "pbl_low", "pbl_ent", "pbl_high",
]
FIELDS = ["truth_u", "truth_v", "y0_u", "y0_v", "mean_u", "mean_v"]
FINE_KEYS = ["f_u", "f_v", "f_u10", "f_v10"]
COARSE_KEYS = ["c_u", "c_v"]

ALL_VARIABLES = [
    "U", "V", "U10", "V10", "PHB", "HGT", "XLAT", "XLONG",
    "COSALPHA", "SINALPHA", "Times", "ITIMESTEP",
]
MASK_ATTRS = (
    "_FillValue", "missing_value", "valid_range", "valid_min", "valid_max",
    "scale_factor", "add_offset",
)


def _jsonable(x: Any) -> Any:
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.integer, np.floating)):
        return x.item()
    if isinstance(x, (bytes, np.bytes_)):
        return x.decode("ascii", errors="replace")
    return x


def _attrs(var: Any) -> dict:
    """Return the mask/fill/scale attributes actually on a netCDF variable."""
    have = set(var.ncattrs())
    return {k: var.getncattr(k) for k in MASK_ATTRS if k in have}


def _float_range(x: np.ndarray) -> tuple[float, float]:
    if x.size == 0:
        return (float("nan"), float("nan"))
    return (float(np.nanmin(x)), float(np.nanmax(x)))


def _eq_count(raw: np.ndarray, value: Any) -> int:
    """Count exact equality with a fill sentinel in raw units."""
    try:
        v = np.asarray(value)
        if v.size == 0:
            return 0
        if v.dtype.kind == "f" and np.isnan(v).any():
            n = int(np.isnan(raw).sum()) if raw.dtype.kind == "f" else 0
        else:
            v = v.astype(raw.dtype, copy=False)
            n = int(np.count_nonzero(raw == v))
        return n
    except (TypeError, ValueError, OverflowError):
        return 0


def _default_fill(dtype: np.dtype) -> Any | None:
    """netCDF library default fill value for a numpy dtype (not an attr)."""
    if netCDF4 is None:
        return None
    key = None
    if dtype.kind == "f":
        key = {4: "f4", 8: "f8"}.get(dtype.itemsize)
    elif dtype.kind == "i":
        key = {1: "i1", 2: "i2", 4: "i4", 8: "i8"}.get(dtype.itemsize)
    elif dtype.kind == "u":
        key = {1: "u1", 2: "u2", 4: "u4", 8: "u8"}.get(dtype.itemsize)
    return None if key is None else netCDF4.default_fillvals.get(key)


def _outside_valid_range(raw: np.ndarray, attrs: dict) -> int:
    if "valid_range" in attrs:
        vr = np.asarray(attrs["valid_range"]).reshape(-1)
        if vr.size < 2:
            return 0
        lo, hi = vr[0].item(), vr[1].item()
    else:
        lo = attrs.get("valid_min")
        hi = attrs.get("valid_max")
        if lo is None or hi is None:
            return 0
    return int(np.count_nonzero((raw < lo) | (raw > hi)))


def _numeric_stats(a: np.ndarray) -> dict:
    """Min/max and non-finite counts for a numeric ndarray."""
    out = {
        "n_nonfinite": None, "min": None, "max": None,
    }
    if a.size == 0:
        return out
    if a.dtype.kind in "fiu":
        fin = np.isfinite(a)
        out["n_nonfinite"] = int(np.count_nonzero(~fin))
        if fin.any():
            out["min"] = float(np.min(a[fin]))
            out["max"] = float(np.max(a[fin]))
    return out


def summarize_slice(
    auto: Any,
    raw: np.ndarray,
    attrs: dict,
    *,
    default_fill: Any | None = None,
) -> dict:
    """Summarize one netCDF slice after automatic decoding plus its raw data.

    ``auto`` is exactly the object returned by the variable slice with
    netCDF4's default auto mask/scale behavior.  ``raw`` is the array read
    with ``set_auto_maskandscale(False)`` (or the data underneath ``auto``
    when there are no scale attributes).
    """
    data = np.ma.getdata(auto)
    mask = np.ma.getmaskarray(auto) if np.ma.isMaskedArray(auto) else np.zeros(data.shape, bool)
    total = int(data.size)
    numeric = data.dtype.kind in "fiu"
    rec: dict[str, Any] = {
        "n_total": total,
        "n_auto_masked": int(np.count_nonzero(mask)),
    }

    if numeric:
        fin = np.isfinite(data)
        rec["n_auto_unmasked_nonfinite"] = int(np.count_nonzero(~fin & ~mask))
        rec["n_auto_data_nonfinite"] = int(np.count_nonzero(~fin))
        rec["n_masked_but_finite"] = int(np.count_nonzero(mask & fin))
        # This is what 147's np.asarray(...) sees after a mask was dropped.
        rec["n_asarray_nonfinite"] = int(np.count_nonzero(~np.isfinite(np.asarray(auto))))
        lo, hi = _float_range(np.asarray(auto))
        rec["decoded_min"], rec["decoded_max"] = lo, hi
    else:
        rec["n_auto_unmasked_nonfinite"] = None
        rec["n_auto_data_nonfinite"] = None
        rec["n_masked_but_finite"] = None
        rec["n_asarray_nonfinite"] = None
        rec["decoded_min"] = rec["decoded_max"] = None

    rec["n_explicit_fill"] = _eq_count(raw, attrs["_FillValue"]) if "_FillValue" in attrs else 0
    rec["n_missing_value"] = _eq_count(raw, attrs["missing_value"]) if "missing_value" in attrs else 0
    rec["n_default_fill"] = _eq_count(raw, default_fill) if default_fill is not None else 0
    rec["n_outside_valid_range"] = _outside_valid_range(raw, attrs)
    rec["has_scale_offset"] = bool({"scale_factor", "add_offset"} & set(attrs))
    rec["has_valid_range"] = bool({"valid_range", "valid_min", "valid_max"} & set(attrs))

    if numeric:
        rr = np.asarray(raw)
        rec["n_raw_nonfinite"] = int(np.count_nonzero(~np.isfinite(rr)))
        rec["raw_min"], rec["raw_max"] = _float_range(rr)
    else:
        rec["n_raw_nonfinite"] = None
        rec["raw_min"] = rec["raw_max"] = None

    anomaly_keys = (
        "n_auto_masked", "n_auto_unmasked_nonfinite", "n_asarray_nonfinite",
        "n_explicit_fill", "n_missing_value", "n_default_fill",
        "n_outside_valid_range",
    )
    rec["clean"] = all((rec[k] or 0) == 0 for k in anomaly_keys)
    return rec


def _slice_specs(source: str) -> list[tuple[str, tuple, str, str, bool]]:
    """(variable, selector, label, consumer, in_147_path) for one source.

    The common entries are read by geometry_hourly().  paired_d04 is also read
    by load_paired_d04() and les_100m by load_les_daily().  The four raw main
    U/V slices are extra coverage only: 147 does not read raw mainline U/V.
    """
    s: list[tuple[str, tuple, str, str, bool]] = [
        ("Times", (slice(None),), "Times[:]", "geometry_hourly.read_times", True),
        ("ITIMESTEP", (0,), "ITIMESTEP[0]", "geometry_hourly.itimestep", True),
        ("XLAT", (0,), "XLAT[0]", "geometry_hourly.lat0; first-hour comparison", True),
        ("XLONG", (0,), "XLONG[0]", "geometry_hourly.lon0; first-hour comparison", True),
        ("XLAT", (slice(None),), "XLAT[:]", "geometry_hourly.lat_drift_all_records", True),
        ("XLONG", (slice(None),), "XLONG[:]", "geometry_hourly.lon_drift_all_records", True),
        ("HGT", (0,), "HGT[0]", "geometry_hourly; height interpolation", True),
        ("PHB", (0,), "PHB[0]", "geometry_hourly; height interpolation", True),
    ]
    if source == "main_d04":
        # Not read by 147 (mainline U/V etc. come from the fold4 diag cache).
        s += [
            ("U", (0, slice(None, 40)), "U[0,:40]", "not read by 147; extra coverage", False),
            ("V", (0, slice(None, 40)), "V[0,:40]", "not read by 147; extra coverage", False),
            ("U10", (0,), "U10[0]", "not read by 147; extra coverage", False),
            ("V10", (0,), "V10[0]", "not read by 147; extra coverage", False),
        ]
    else:
        if source == "paired_d04":
            u = ("U", (0, slice(None, 40)), "U[0,:40]", "load_paired_d04", True)
            v = ("V", (0, slice(None, 40)), "V[0,:40]", "load_paired_d04", True)
        else:
            u = ("U", (0,), "U[0]", "load_les_daily", True)
            v = ("V", (0,), "V[0]", "load_les_daily", True)
        s += [
            u, v,
            ("U10", (0,), "U10[0]", "load_*; interpolation anchor", True),
            ("V10", (0,), "V10[0]", "load_*; interpolation anchor", True),
            ("COSALPHA", (slice(None),), "COSALPHA[:]", "geometry_hourly angle drift", True),
            ("SINALPHA", (slice(None),), "SINALPHA[:]", "geometry_hourly angle drift", True),
        ]
    return s


def _file_path(root: Path, source: str, stamp: str) -> Path:
    d = HOURS[HOURS.strftime("%Y%m%dT%H%M%S") == stamp][0]
    if source == "les_100m":
        return root / f"wrfout_d01_{d:%Y-%m-%d_%H:00:00}"
    return root / f"wrfout_d04_{d:%Y-%m-%d_%H:00:00}"


def scan_source_netcdf(source: str, root: Path, out: list[dict]) -> None:
    if netCDF4 is None:
        raise RuntimeError("netCDF4 is required for the audit")
    for stamp in STAMPS:
        p = _file_path(root, source, stamp)
        with netCDF4.Dataset(p) as ds:
            for varname, sel, label, consumer, in147 in _slice_specs(source):
                if varname not in ds.variables:
                    # Record a missing-variable row; the scope catalogue also
                    # records it.  This covers optional angle variables.
                    out.append({
                        "source": source, "stamp": stamp, "variable": varname,
                        "slice": label, "consumer": consumer, "in_147_path": in147,
                        "status": "missing_variable",
                    })
                    continue
                v = ds.variables[varname]
                attrs = _attrs(v)
                auto = v[sel]
                raw = np.ma.getdata(auto) if not attrs else None
                if attrs:
                    # Read undecoded raw values where any fill/scale metadata
                    # exists; this avoids comparing scaled values to raw
                    # fill sentinels.
                    ds.set_auto_maskandscale(False)
                    raw = ds.variables[varname][sel]
                    ds.set_auto_maskandscale(True)
                rec = summarize_slice(
                    auto, raw, attrs,
                    default_fill=_default_fill(np.dtype(v.dtype)),
                )
                rec.update({
                    "source": source, "stamp": stamp, "variable": varname,
                    "slice": label, "consumer": consumer, "in_147_path": in147,
                    "status": "ok", "auto_dtype": str(auto.dtype),
                    "raw_dtype": str(raw.dtype),
                })
                out.append(rec)


def time_coverage(source: str, root: Path) -> list[dict]:
    rows = []
    step = 1 if source == "les_100m" else 10
    for stamp in STAMPS:
        p = _file_path(root, source, stamp)
        with netCDF4.Dataset(p) as ds:
            raw = np.asarray(ds.variables["Times"][:])
        got = [b"".join(r.tolist()).decode("ascii").strip() for r in raw]
        start = HOURS[list(STAMPS).index(stamp)]
        want = [(start + pd.Timedelta(minutes=step * i)).strftime("%Y-%m-%d_%H:%M:%S")
                for i in range(len(got))]
        rows.append({
            "source": source, "stamp": stamp, "n_records": len(got),
            "first": got[0] if got else "", "last": got[-1] if got else "",
            "expected_first": want[0] if want else "",
            "expected_last": want[-1] if want else "",
            "all_expected": bool(got == want),
            "has_duplicates": bool(len(set(got)) != len(got)),
        })
    return rows


def _cached_field_stats(prefix: str, stamp: str, field: str, a: np.ndarray) -> dict:
    a = np.asarray(a)
    st = _numeric_stats(a)
    default = _default_fill(a.dtype)
    return {
        "cache": prefix, "stamp": stamp, "field": field,
        "shape": "x".join(map(str, a.shape)), "dtype": str(a.dtype),
        "n_total": int(a.size),
        "n_nonfinite": st["n_nonfinite"],
        "n_default_fill": int(_eq_count(a, default)) if default is not None else 0,
        "min": st["min"], "max": st["max"],
    }


def audit_cached_main(b_run: Path) -> tuple[list[dict], list[dict]]:
    rows, mrows = [], []
    for stamp in STAMPS:
        p = b_run / "fold4" / "diag" / (TAG.format(stamp) + ".npz")
        with np.load(p, allow_pickle=False) as z:
            for k in FIELDS:
                a = z[k]
                for scope, b in (("all11", a), ("used8", a[1:9])):
                    r = _cached_field_stats("b_diag_fold4_" + scope, stamp, k, b)
                    rows.append(r)
            m = np.asarray(z["masks"])
            if m.shape[0] != len(STRATA):
                raise AssertionError((stamp, m.shape))
            for i, name in enumerate(STRATA):
                for scope, mm in (("all11", m[i]), ("used8", m[i, 1:9])):
                    mrows.append({
                        "stamp": stamp, "stratum": name, "stratum_index": i,
                        "scope": scope, "n_total": int(mm.size),
                        "n_true": int(mm.sum()), "all_true": bool(mm.all()),
                    })
    return rows, mrows


def audit_cached_fields(root: Path, prefix: str, pattern: str,
                        keys: list[str]) -> list[dict]:
    rows = []
    for stamp in STAMPS:
        p = root / (pattern.format(stamp) + ".npz")
        with np.load(p, allow_pickle=False) as z:
            for k in keys:
                rows.append(_cached_field_stats(prefix, stamp, k, z[k]))
    return rows


def _variable_catalog(
    roots: dict[str, Path],
) -> tuple[list[dict], dict[str, list[str]]]:
    """Attributes in the first-hour file for every requested variable."""
    recs, missing = [], {}
    for source, root in roots.items():
        p = _file_path(root, source, STAMPS[0])
        if netCDF4 is None:
            raise RuntimeError("netCDF4 is required for the audit")
        with netCDF4.Dataset(p) as ds:
            for varname in ALL_VARIABLES:
                present = varname in ds.variables
                rec = {"source": source, "variable": varname, "present": present}
                if present:
                    v = ds.variables[varname]
                    attrs = _attrs(v)
                    rec.update({
                        "dtype": str(v.dtype), "dimensions": "x".join(v.dimensions),
                        "shape": "x".join(map(str, v.shape)),
                        "units": str(getattr(v, "units", "")),
                        "n_attrs": len(v.ncattrs()),
                        "mask_attrs_json": json.dumps(
                            {k: _jsonable(x) for k, x in attrs.items()},
                            ensure_ascii=False, sort_keys=True),
                        "has_FillValue": "_FillValue" in attrs,
                        "has_missing_value": "missing_value" in attrs,
                        "has_valid_range": bool(
                            {"valid_range", "valid_min", "valid_max"} & set(attrs)),
                        "has_scale_offset": bool(
                            {"scale_factor", "add_offset"} & set(attrs)),
                        "default_fill": _jsonable(_default_fill(np.dtype(v.dtype))),
                    })
                else:
                    rec.update({
                        "dtype": "", "dimensions": "", "shape": "", "units": "",
                        "n_attrs": 0, "mask_attrs_json": "{}",
                        "has_FillValue": False, "has_missing_value": False,
                        "has_valid_range": False, "has_scale_offset": False,
                        "default_fill": "",
                    })
                    missing.setdefault(source, []).append(varname)
                recs.append(rec)
    return recs, missing


def _aggregate(slices: pd.DataFrame) -> dict:
    out: dict[str, Any] = {
        "n_slice_rows": int(len(slices)),
        "n_missing_variable_rows": int((slices.status != "ok").sum()),
        "n_actual_147_slice_rows": int(slices.in_147_path.sum()),
        "total_values_scanned": int(slices.n_total.fillna(0).sum()),
        "total_values_scanned_in_147_path": int(
            slices.loc[slices.in_147_path, "n_total"].fillna(0).sum()),
    }
    keys = [
        "n_auto_masked", "n_auto_unmasked_nonfinite", "n_asarray_nonfinite",
        "n_masked_but_finite", "n_explicit_fill", "n_missing_value",
        "n_default_fill", "n_outside_valid_range", "n_raw_nonfinite",
    ]
    for k in keys:
        out["total_" + k] = int(slices[k].fillna(0).sum())
    ok = slices[slices.status == "ok"]
    out["n_clean_slices"] = int(ok.clean.sum())
    out["n_dirty_slices"] = int((~ok.clean).sum())
    out["all_ok_slices_clean"] = bool(ok.clean.all())
    out["n_slices_with_auto_mask"] = int((ok.n_auto_masked > 0).sum())
    out["n_slices_with_explicit_or_default_fill"] = int(
        ((ok.n_explicit_fill > 0) | (ok.n_missing_value > 0) | (ok.n_default_fill > 0)).sum())
    out["n_slices_with_scale_offset"] = int(ok.has_scale_offset.sum())
    out["n_slices_with_valid_range"] = int(ok.has_valid_range.sum())
    out["n_sources_checked"] = int(slices.source.nunique())
    out["n_stamps_checked"] = int(slices.stamp.nunique())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--main-wrf-dir", type=Path, required=True)
    ap.add_argument("--paired-wrf-dir", type=Path, required=True)
    ap.add_argument("--les-dir", type=Path, required=True)
    ap.add_argument("--b-run", type=Path, required=True)
    ap.add_argument("--fine-dir", type=Path, required=True)
    ap.add_argument("--coarse-cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    out = a.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refusing to overwrite non-empty output: {out}")
    out.mkdir(parents=True, exist_ok=True)

    roots = {
        "main_d04": a.main_wrf_dir,
        "paired_d04": a.paired_wrf_dir,
        "les_100m": a.les_dir,
    }
    slices: list[dict] = []
    for source, root in roots.items():
        scan_source_netcdf(source, root, slices)
    slices_df = pd.DataFrame(slices)
    slices_df.to_csv(out / "mask_audit_slices.csv", index=False)

    catalog, missing = _variable_catalog(roots)
    catalog_df = pd.DataFrame(catalog)
    catalog_df.to_csv(out / "mask_audit_variables.csv", index=False)

    times = []
    for source, root in roots.items():
        times.extend(time_coverage(source, root))
    times_df = pd.DataFrame(times)
    times_df.to_csv(out / "mask_audit_times.csv", index=False)

    cached, masks = audit_cached_main(a.b_run)
    cached_df = pd.DataFrame(cached)
    cached_df.to_csv(out / "mask_audit_cached_fields.csv", index=False)
    masks_df = pd.DataFrame(masks)
    masks_df.to_csv(out / "mask_audit_cached_masks.csv", index=False)

    extra = []
    extra.extend(audit_cached_fields(a.fine_dir, "fine_cache", "f_myj_{}", FINE_KEYS))
    extra.extend(audit_cached_fields(a.coarse_cache,
                                      "coarse_cache", "c_lesmyj_{}", COARSE_KEYS))
    extra_df = pd.DataFrame(extra)
    extra_df.to_csv(out / "mask_audit_cached_aux.csv", index=False)

    agg = _aggregate(slices_df)
    summary = {
        "kind": "phase10_les_mask_audit",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_hours": 25,
        "hours": [str(h) for h in HOURS],
        "source_names": list(roots),
        "missing_variables_by_source": missing,
        **agg,
        "time_coverage": {
            "n_file_rows": int(len(times_df)),
            "all_expected": bool(times_df.all_expected.all()),
            "n_records": int(times_df.n_records.sum()),
            "n_duplicate_files": int(times_df.has_duplicates.sum()),
        },
        "cached_main": {
            "n_field_rows": int(len(cached_df)),
            "n_nonfinite": int(cached_df.n_nonfinite.fillna(0).sum()),
            "n_default_fill": int(cached_df.n_default_fill.sum()),
            "all_primary_values_finite": bool(cached_df.n_nonfinite.fillna(0).sum() == 0),
        },
        "cached_aux": {
            "n_field_rows": int(len(extra_df)),
            "n_nonfinite": int(extra_df.n_nonfinite.fillna(0).sum()),
            "n_default_fill": int(extra_df.n_default_fill.sum()),
        },
        "mask_strata": {
            "n_rows": int(len(masks_df)),
            "names": STRATA,
            "used8_all_true": bool(masks_df[masks_df.scope == "used8"].all_true.all()),
            "all11_all_true": bool(masks_df[masks_df.scope == "all11"].all_true.all()),
        },
        "notes": [
            "Every fill/valid-range comparison is on raw (undecoded) values.",
            "Mask counts come from netCDF4's default automatic mask/scale path.",
            "np.asarray_nonfinite is the isfinite path used by 147 after mask loss.",
            "The masks array in the fold4 diag cache is a stratification mask, not a QC mask.",
            "NetCDF variables carry no _FillValue/missing_value/valid_range/scale attributes here.",
        ],
    }
    (out / "mask_audit_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n")

    print(json.dumps({k: v for k, v in summary.items()
                      if k not in ("hours",)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
