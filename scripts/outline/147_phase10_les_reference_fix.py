#!/usr/bin/env python3
"""Phase 10 B2 CPU correction: WRF Mercator geometry, shared 28x28 mask, five references.

Read-only over the original simulations and existing diagnostics.  This is a
numerical re-analysis, not a new inference or a new scientific experiment.
Only aggregate tables are written; no grid fields, geometry weights or private
paths are written to the committed result directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.dl_data.wind_canvas_statics import build_agl_table  # noqa: E402


G = 9.81
R_EARTH = 6370000.0
TARGETS = np.asarray([30, 50, 70, 100, 150, 200, 300, 500], dtype=np.float64)
PAIRS = [(int(TARGETS[i]), int(TARGETS[i + 1])) for i in range(7)]
DZ = np.diff(TARGETS)
HOURS = pd.date_range("2020-07-30 01:00", periods=25, freq="h")
STAMPS = HOURS.strftime("%Y%m%dT%H%M%S")
TAG = "p4_27to1_reg_p10r2_fold4_{}"
REFS_COMMON = ("main_common", "paired_common", "les_agg")
REFS_FULL = ("main_full", "paired_full")
REF_ORDER = ("main_full", "main_common", "paired_common", "paired_full", "les_agg")


def block_mean(a, k=9):
    """(..., 252, 252) -> (..., 28, 28), arithmetic mean of each full 9x9 block."""
    a = np.asarray(a)
    ny, nx = a.shape[-2:]
    if ny % k or nx % k:
        raise ValueError((ny, nx))
    r = a.reshape(a.shape[:-2] + (ny // k, k, nx // k, k))
    return r.mean(axis=(-3, -1))


def destag_x(f):
    return 0.5 * (f[..., :-1] + f[..., 1:])


def destag_y(f):
    return 0.5 * (f[..., :-1, :] + f[..., 1:, :])


def agl_interp64(field, idx, w, field10):
    """float64 AGL interpolation, same convention as scripts/outline/60."""
    nlev, ny, nx = field.shape
    nt = idx.shape[0]
    jj, ii = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    out = np.zeros((nt, ny, nx), dtype=np.float64)
    for t in range(nt):
        k = np.clip(idx[t], 0, nlev - 2)
        wt = np.asarray(w[t], dtype=np.float64)
        val = wt * field[k, jj, ii] + (1.0 - wt) * field[k + 1, jj, ii]
        m1 = idx[t] == -1
        if m1.any():
            val = np.where(m1, wt * field[0, jj, ii] + (1.0 - wt) * field10[jj, ii], val)
        m2 = idx[t] == -2
        if m2.any():
            val = np.where(m2, field10[jj, ii], val)
        out[t] = val
    return out


def vec_stats(eu, ev):
    eu = np.asarray(eu, dtype=np.float64)
    ev = np.asarray(ev, dtype=np.float64)
    n = int(eu.size)
    sse = float(np.sum(eu * eu + ev * ev))
    mu, mv = float(eu.mean()), float(ev.mean())
    deamean = float(np.sum((eu - mu) ** 2 + (ev - mv) ** 2))
    return n, sse, mu, mv, deamean


def std_field(u, v):
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    return float(np.sqrt(np.mean((u - u.mean()) ** 2 + (v - v.mean()) ** 2)))


def read_times(nc):
    raw = nc.variables["Times"][:]
    return [b"".join(raw[i]).decode("ascii").strip() for i in range(raw.shape[0])]


def mercator_xy(lat, lon, lat_ts, lon0):
    """WRF MAP_PROJ=3 Mercator plane (metres), using TRUELAT1 and STAND_LON."""
    lat = np.asarray(lat, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    s = np.cos(np.deg2rad(float(lat_ts)))
    x = R_EARTH * s * (np.deg2rad(lon) - np.deg2rad(float(lon0)))
    y = R_EARTH * s * np.log(np.tan(np.pi / 4 + np.deg2rad(lat) / 2))
    return x, y


def geometry_hourly(wrf_dir, prefix, step_min, source):
    """Verify every hourly input without assuming a static geometry table."""
    rows = []
    all_it = []
    for dt, stamp in zip(HOURS, STAMPS):
        p = Path(wrf_dir) / f"{prefix}{dt:%Y-%m-%d_%H:00:00}"
        if not p.exists():
            raise FileNotFoundError(p)
        with netCDF4.Dataset(p) as nc:
            ts = read_times(nc)
            expected = pd.date_range(dt, periods=len(ts), freq=f"{step_min}min")
            parsed = pd.to_datetime(pd.Series(ts), format="%Y-%m-%d_%H:%M:%S")
            time_exact = bool(len(ts) == len(expected) and (parsed.values == expected.values).all())
            it = int(nc.variables["ITIMESTEP"][0])
            all_it.append(it)
            lat = np.asarray(nc.variables["XLAT"][0], dtype=np.float64)
            lon = np.asarray(nc.variables["XLONG"][0], dtype=np.float64)
            # keep memory tiny: only first field for ranges, all time for drift
            lat_drift = float(np.max(np.abs(np.asarray(nc.variables["XLAT"][:], np.float32) - lat)))
            lon_drift = float(np.max(np.abs(np.asarray(nc.variables["XLONG"][:], np.float32) - lon)))
            hgt = np.asarray(nc.variables["HGT"][0], dtype=np.float64)
            phb = np.asarray(nc.variables["PHB"][0], dtype=np.float64)
            z = phb / G - hgt
            zm = 0.5 * (z[:-1] + z[1:])[:40]
            has_angle = ("COSALPHA" in nc.variables and "SINALPHA" in nc.variables)
            if has_angle:
                ca = np.asarray(nc.variables["COSALPHA"][:], np.float64)
                sa = np.asarray(nc.variables["SINALPHA"][:], np.float64)
                ca_min, ca_max = float(ca.min()), float(ca.max())
                sa_min, sa_max = float(sa.min()), float(sa.max())
            else:
                ca_min = ca_max = sa_min = sa_max = np.nan
            rows.append(dict(
                source=source, utc=dt.strftime("%Y-%m-%d %H:%M"), n_times=len(ts),
                time_first=ts[0], time_last=ts[-1], time_exact=time_exact,
                itimestep=it, xlat_min=float(lat.min()), xlat_max=float(lat.max()),
                xlong_min=float(lon.min()), xlong_max=float(lon.max()),
                xlat_drift_max_missing=lat_drift, xlong_drift_max_missing=lon_drift,
                cosalpha_min=ca_min, cosalpha_max=ca_max,
                sinalpha_min=sa_min, sinalpha_max=sa_max,
                hgt_min=float(hgt.min()), hgt_max=float(hgt.max()),
                zmass30_min=float(zm.min()), zmass30_max=float(zm.max()),
                has_angle_vars=has_angle,
            ))
    out = pd.DataFrame(rows)
    if not out.time_exact.all():
        raise AssertionError(f"non-exact times in {source}")
    if np.any(np.diff(all_it) <= 0):
        raise AssertionError(f"ITIMESTEP decrease/reset in {source}: {all_it}")
    return out


def grid_weights(lat, lon, qlat, qlon, attrs):
    """Correct four-point bilinear weights in the WRF Mercator plane.

    qlat/qlon are already the projected-coordinate means of 9x9 LES blocks.
    Returns per-block indices and weights, never writes full weights.
    """
    if int(attrs["MAP_PROJ"]) != 3:
        raise AssertionError("MAP_PROJ is not 3")
    if abs(float(attrs["TRUELAT1"]) - float(attrs["TRUELAT2"])) > 1e-6:
        raise AssertionError("TRUELAT1 != TRUELAT2 for Mercator")
    lat_ts = float(attrs["TRUELAT1"])
    lon0 = float(attrs["STAND_LON"])
    xg, yg = mercator_xy(lat, lon, lat_ts, lon0)
    xq, yq = mercator_xy(qlat, qlon, lat_ts, lon0)
    xq, yq = xq.ravel(), yq.ravel()
    dx = float(np.mean(np.diff(xg[0, :])))
    dy = float(np.mean(np.diff(yg[:, 0])))
    if np.ptp(np.diff(xg[0, :])) > 5.0 or np.ptp(np.diff(yg[:, 0])) > 5.0:
        raise AssertionError("projection grid is not regular within 5 m")
    col = (xq - xg[0, 0]) / dx
    row = (yq - yg[0, 0]) / dy
    if col.min() < 0 or row.min() < 0 or col.max() > xg.shape[1] - 1 or row.max() > xg.shape[0] - 1:
        raise AssertionError("block centre outside mainline grid")
    j0 = np.floor(col).astype(np.int64)
    i0 = np.floor(row).astype(np.int64)
    j0 = np.clip(j0, 0, xg.shape[1] - 2)
    i0 = np.clip(i0, 0, xg.shape[0] - 2)
    fx = col - j0
    fy = row - i0
    idx = np.stack([i0 * xg.shape[1] + j0, i0 * xg.shape[1] + j0 + 1,
                    (i0 + 1) * xg.shape[1] + j0, (i0 + 1) * xg.shape[1] + j0 + 1], axis=1)
    w = np.stack([(1 - fy) * (1 - fx), (1 - fy) * fx, fy * (1 - fx), fy * fx], axis=1)
    xf = xg.ravel(); yf = yg.ravel()
    rec_x = np.sum(w * xf[idx], axis=1)
    rec_y = np.sum(w * yf[idx], axis=1)
    dist, near = cKDTree(np.c_[xf, yf]).query(np.c_[xq, yq], k=1)

    def interp(fld):
        return np.sum(w * fld.ravel()[idx], axis=1)

    linx = interp(xg); liny = interp(yg)
    const = interp(np.ones_like(xg))
    mixed = interp(xg * yg)
    checks = dict(
        map_proj=int(attrs["MAP_PROJ"]), true_lat_1=lat_ts, true_lat_2=float(attrs["TRUELAT2"]),
        stand_lon=lon0, dx_mean_m=dx, dx_ptp_m=float(np.ptp(np.diff(xg[0, :]))),
        dy_mean_m=dy, dy_ptp_m=float(np.ptp(np.diff(yg[:, 0]))),
        n_block=784, weight_sum_min=float(w.sum(1).min()), weight_sum_max=float(w.sum(1).max()),
        weight_min=float(w.min()), weight_max=float(w.max()),
        rec_x_max_abs_m=float(np.max(np.abs(rec_x - xq))),
        rec_y_max_abs_m=float(np.max(np.abs(rec_y - yq))),
        rec_xy_max_norm_m=float(np.max(np.hypot(rec_x - xq, rec_y - yq))),
        const_test_max_abs=float(np.max(np.abs(const - 1.0))),
        linear_x_test_max_abs_m=float(np.max(np.abs(linx - xq))),
        linear_y_test_max_abs_m=float(np.max(np.abs(liny - yq))),
        xy_mixed_test_max_abs_m2=float(np.max(np.abs(mixed - xq * yq))),
        xy_mixed_test_max_rel=float(np.max(np.abs(mixed - xq * yq)) / np.max(np.abs(xq * yq))),
        nearest_dist_min_m=float(dist.min()), nearest_dist_median_m=float(np.median(dist)),
        nearest_dist_max_m=float(dist.max()), nearest_unique=int(len(np.unique(near))),
        col_min=float(col.min()), col_max=float(col.max()),
        row_min=float(row.min()), row_max=float(row.max()),
        block_center_col_mean=float(col.mean()), block_center_row_mean=float(row.mean()),
    )
    return dict(idx=idx, w=w, nearest=near, nearest_dist=dist, checks=checks,
                x=xg, y=yg, xq=xq, yq=yq, col=col, row=row)


def apply_weights_simple(a, wt):
    """a: (8, ny, nx) -> (8, 28, 28), simpler and explicit."""
    a = np.asarray(a, dtype=np.float64)
    flat = a.reshape(a.shape[0], -1)[:, wt["idx"]]
    return np.einsum("qc,kqc->kq", wt["w"], flat).reshape(a.shape[0], 28, 28)


def load_main_diag(run):
    d = run / "fold4" / "diag"
    keys = ("truth_u", "truth_v", "y0_u", "y0_v", "mean_u", "mean_v")
    out = {k: [] for k in keys}
    masks = []
    for s in STAMPS:
        p = d / (TAG.format(s) + ".npz")
        if not p.exists():
            raise FileNotFoundError(p)
        with np.load(p, allow_pickle=False) as z:
            for k in keys:
                a = np.asarray(z[k][1:9], dtype=np.float64)
                if not np.isfinite(a).all():
                    raise AssertionError(k)
                out[k].append(a)
            masks.append(np.asarray(z["masks"][0][1:9], dtype=bool))
    out = {k: np.stack(v) for k, v in out.items()}
    out["mask"] = np.stack(masks)
    return out


def load_paired_d04(paired_dir, side_static_path, coarse_cache_dir):
    """Rebuild paired d04 AGL fields from 0730 wrfout and check the cached fields."""
    side = np.load(side_static_path)
    tu, tv, ug, vg = [], [], [], []
    zdev = 0.0
    cdev_u = 0.0
    cdev_v = 0.0
    nbelow = 0
    for dt, s in zip(HOURS, STAMPS):
        p = Path(paired_dir) / f"wrfout_d04_{dt:%Y-%m-%d_%H:00:00}"
        with netCDF4.Dataset(p) as nc:
            u = np.asarray(nc.variables["U"][0, :40], dtype=np.float64)
            v = np.asarray(nc.variables["V"][0, :40], dtype=np.float64)
            u10 = np.asarray(nc.variables["U10"][0], dtype=np.float64)
            v10 = np.asarray(nc.variables["V10"][0], dtype=np.float64)
            phb = np.asarray(nc.variables["PHB"][0], dtype=np.float64)
            hgt = np.asarray(nc.variables["HGT"][0], dtype=np.float64)
        z = phb / G - hgt
        zm = 0.5 * (z[:-1] + z[1:])[:40]
        zdev = max(zdev, float(np.max(np.abs(zm - np.asarray(side["zagl_mass_coarse"], np.float64)))))
        idx, w = build_agl_table(zm, TARGETS)
        nbelow += int((idx < 0).sum())
        uu = agl_interp64(destag_x(u), idx, np.asarray(w, np.float64), u10)
        vv = agl_interp64(destag_y(v), idx, np.asarray(w, np.float64), v10)
        tu.append(uu); tv.append(vv)
        with np.load(Path(coarse_cache_dir) / f"c_lesmyj_{s}.npz", allow_pickle=False) as zc:
            cdev_u = max(cdev_u, float(np.max(np.abs(zc["c_u"].astype(np.float64) - u))))
            cdev_v = max(cdev_v, float(np.max(np.abs(zc["c_v"].astype(np.float64) - v))))
    return (np.stack(tu), np.stack(tv), dict(
        side_zagl_max_abs_diff_m=zdev, cache_raw_u_max_abs_diff=float(cdev_u),
        cache_raw_v_max_abs_diff=float(cdev_v), n_below_anchor=int(nbelow)))


def load_les_daily(les_dir, side_static_path):
    side = np.load(side_static_path)
    tu, tv = [], []
    zdev40 = 0.0
    zdev11 = 0.0
    nbelow = 0
    for dt in HOURS:
        p = Path(les_dir) / f"wrfout_d01_{dt:%Y-%m-%d_%H:00:00}"
        with netCDF4.Dataset(p) as nc:
            u = np.asarray(nc.variables["U"][0], dtype=np.float64)
            v = np.asarray(nc.variables["V"][0], dtype=np.float64)
            u10 = np.asarray(nc.variables["U10"][0], dtype=np.float64)
            v10 = np.asarray(nc.variables["V10"][0], dtype=np.float64)
            phb = np.asarray(nc.variables["PHB"][0], dtype=np.float64)
            hgt = np.asarray(nc.variables["HGT"][0], dtype=np.float64)
        z = phb / G - hgt
        zm = 0.5 * (z[:-1] + z[1:])[:40]
        zdev40 = max(zdev40, float(np.max(np.abs(zm - np.asarray(side["zagl_mass_fine"], np.float64)))))
        zdev11 = max(zdev11, float(np.max(np.abs(zm[:11] - np.asarray(side["zagl_mass_fine"][:11], np.float64)))))
        idx, w = build_agl_table(zm, TARGETS)
        nbelow += int((idx < 0).sum())
        uu = agl_interp64(destag_x(u), idx, np.asarray(w, np.float64), u10)
        vv = agl_interp64(destag_y(v), idx, np.asarray(w, np.float64), v10)
        tu.append(block_mean(uu)); tv.append(block_mean(vv))
    return (np.stack(tu), np.stack(tv), dict(
        side_zagl_full40_max_abs_diff_m=zdev40, side_zagl_first11_max_abs_diff_m=zdev11,
        n_below_anchor=int(nbelow)))


def mainline_agl_check(statics_path, fine_dir, main_diag):
    st = np.load(statics_path)
    idx, w = build_agl_table(np.asarray(st["zagl_mass_fine"], np.float64), TARGETS)
    idx_ok = bool(np.array_equal(idx.astype(np.int16), st["agl_idx_mass"][1:9].astype(np.int16)))
    wdiff = float(np.max(np.abs(np.asarray(w, np.float64) - np.asarray(st["agl_w_mass"][1:9], np.float64))))
    mx = 0.0
    for dt, s in zip(HOURS, STAMPS):
        with np.load(Path(fine_dir) / f"f_myj_{s}.npz", allow_pickle=False) as f:
            tu = agl_interp64(destag_x(np.asarray(f["f_u"], np.float64)), idx,
                              np.asarray(w, np.float64), np.asarray(f["f_u10"], np.float64))
            tv = agl_interp64(destag_y(np.asarray(f["f_v"], np.float64)), idx,
                              np.asarray(w, np.float64), np.asarray(f["f_v10"], np.float64))
        i = list(STAMPS).index(s)
        mx = max(mx, float(np.max(np.abs(tu - main_diag["truth_u"][i]))),
                 float(np.max(np.abs(tv - main_diag["truth_v"][i]))))
    return dict(idx_match=idx_ok, w_max_abs=wdiff, truth_recompute_max_abs=mx,
                n_checks=25 * 8 * 2 * 99 * 120)


def level_rows(ref, d, common_mask=None):
    tu, tv, bu, bv, mu, mv = (d[k] for k in ("tu", "tv", "bu", "bv", "mu", "mv"))
    mask = common_mask if common_mask is not None else d["mask"]
    rows = []
    for t in range(25):
        utc = HOURS[t].strftime("%Y-%m-%d %H:%M")
        for i in range(8):
            m = mask[t, i]
            n = int(m.sum())
            if n == 0:
                continue
            ebu = (bu[t, i] - tu[t, i])[m].astype(np.float64)
            ebv = (bv[t, i] - tv[t, i])[m].astype(np.float64)
            emu = (mu[t, i] - tu[t, i])[m].astype(np.float64)
            emv = (mv[t, i] - tv[t, i])[m].astype(np.float64)
            nb, sb, mub, mvb, db = vec_stats(ebu, ebv)
            nm, sm, mum, mvm, dm = vec_stats(emu, emv)
            rows.append(dict(
                reference=ref, utc=utc, level=int(TARGETS[i]), n=n,
                b0_sse=sb, model_sse=sm, D_wind=(sb - sm) / n,
                G_wind=100 * (1 - np.sqrt(sm / sb)),
                b0_mean_err_u=mub, b0_mean_err_v=mvb,
                model_mean_err_u=mum, model_mean_err_v=mvm,
                b0_deamean_sse=db, model_deamean_sse=dm,
                D_spatial_wind=(db - dm) / n,
                truth_field_std=std_field(tu[t, i][m], tv[t, i][m]),
                b0_field_std=std_field(bu[t, i][m], bv[t, i][m]),
                model_field_std=std_field(mu[t, i][m], mv[t, i][m]),
            ))
    return rows


def pair_rows(ref, d, common_mask=None):
    tu, tv, bu, bv, mu, mv = (d[k] for k in ("tu", "tv", "bu", "bv", "mu", "mv"))
    mask = common_mask if common_mask is not None else d["mask"]
    rows = []
    for t in range(25):
        utc = HOURS[t].strftime("%Y-%m-%d %H:%M")
        for j, (lo, hi) in enumerate(PAIRS):
            m = mask[t, j] & mask[t, j + 1]
            n = int(m.sum())
            if n == 0:
                continue
            dz = float(DZ[j])
            stu = (tu[t, j + 1] - tu[t, j])[m] / dz
            stv = (tv[t, j + 1] - tv[t, j])[m] / dz
            sbu = (bu[t, j + 1] - bu[t, j])[m] / dz
            sbv = (bv[t, j + 1] - bv[t, j])[m] / dz
            smu = (mu[t, j + 1] - mu[t, j])[m] / dz
            smv = (mv[t, j + 1] - mv[t, j])[m] / dz
            ebu, ebv = sbu - stu, sbv - stv
            emu, emv = smu - stu, smv - stv
            nb, sb, mub, mvb, db = vec_stats(ebu, ebv)
            nm, sm, mum, mvm, dm = vec_stats(emu, emv)
            rows.append(dict(
                reference=ref, utc=utc, pair=f"{lo}-{hi}", dz=dz, n=n,
                b0_shear_sse=sb, model_shear_sse=sm,
                D_shear=(sb - sm) / n, G_shear=100 * (1 - np.sqrt(sm / sb)),
                b0_mean_err_u=mub, b0_mean_err_v=mvb,
                model_mean_err_u=mum, model_mean_err_v=mvm,
                b0_deamean_sse=db, model_deamean_sse=dm,
                D_spatial_shear=(db - dm) / n,
                truth_field_std=std_field(stu, stv),
                b0_field_std=std_field(sbu, sbv),
                model_field_std=std_field(smu, smv),
            ))
    return rows


def make_summaries(level, pair):
    lv = level.copy(); pr = pair.copy()
    lsum = lv.groupby(["reference", "level"], sort=False).agg(
        n_hours=("n", "size"), n_cells=("n", "sum"), b0_sse=("b0_sse", "sum"),
        model_sse=("model_sse", "sum"), b0_deamean_sse=("b0_deamean_sse", "sum"),
        model_deamean_sse=("model_deamean_sse", "sum")).reset_index()
    lsum["G_wind"] = 100 * (1 - np.sqrt(lsum.model_sse / lsum.b0_sse))
    lsum["D_wind"] = (lsum.b0_sse - lsum.model_sse) / lsum.n_cells
    lsum["D_spatial_wind"] = (lsum.b0_deamean_sse - lsum.model_deamean_sse) / lsum.n_cells
    psum = pr.groupby(["reference", "pair"], sort=False).agg(
        n_hours=("n", "size"), n_cells=("n", "sum"), b0_shear_sse=("b0_shear_sse", "sum"),
        model_shear_sse=("model_shear_sse", "sum"),
        b0_deamean_sse=("b0_deamean_sse", "sum"),
        model_deamean_sse=("model_deamean_sse", "sum")).reset_index()
    psum["G_shear"] = 100 * (1 - np.sqrt(psum.model_shear_sse / psum.b0_shear_sse))
    psum["D_shear"] = (psum.b0_shear_sse - psum.model_shear_sse) / psum.n_cells
    psum["D_spatial_shear"] = (psum.b0_deamean_sse - psum.model_deamean_sse) / psum.n_cells

    bands_w = {"30-100": (0, 3), "100-500": (3, 8), "30-500": (0, 8)}
    pool_w = []
    for name, g in lv.groupby("reference", sort=False):
        for band, (a, b) in bands_w.items():
            q = g[g.level.isin(TARGETS[a:b])]
            sb, sm = float(q.b0_sse.sum()), float(q.model_sse.sum())
            pool_w.append(dict(reference=name, band=band, n_levels=b - a, n_hours=25,
                               n_obs=int(q.n.sum()), b0_sse=sb, model_sse=sm,
                               G_wind=100 * (1 - np.sqrt(sm / sb)),
                               D_wind=(sb - sm) / int(q.n.sum())))
    bands_s = {"30-100": (0, 3), "100-500": (3, 7), "30-500": (0, 7)}
    pool_s = []
    for name, g in pr.groupby("reference", sort=False):
        for band, (a, b) in bands_s.items():
            q = g[g.pair.isin([f"{lo}-{hi}" for lo, hi in PAIRS[a:b]])]
            sb, sm = float(q.b0_shear_sse.sum()), float(q.model_shear_sse.sum())
            pool_s.append(dict(reference=name, band=band, n_pairs=b - a, n_hours=25,
                               n_cells=int(q.n.sum()), b0_shear_sse=sb,
                               model_shear_sse=sm,
                               G_shear=100 * (1 - np.sqrt(sm / sb)),
                               D_shear=(sb - sm) / int(q.n.sum())))
    return lsum, psum, pd.DataFrame(pool_w), pd.DataFrame(pool_s)


def counts_table(pair, level):
    df = level[["reference", "utc", "level", "n", "D_wind", "b0_sse", "model_sse"]]
    lookup = df.set_index(["reference", "utc", "level"]).to_dict("index")
    counts = []
    for name in REF_ORDER:
        for j, (lo, hi) in enumerate(PAIRS):
            pr = pair[(pair.reference == name) & (pair.pair == f"{lo}-{hi}")]
            both = both1 = shearb = shearb1 = 0
            for _, r in pr.iterrows():
                lk = lookup[(name, r.utc, lo)]; uk = lookup[(name, r.utc, hi)]
                hl = lk["D_wind"] > 0; hu = uk["D_wind"] > 0
                h1l = lk["D_wind"] > 0.01 * lk["b0_sse"] / lk["n"]
                h1u = uk["D_wind"] > 0.01 * uk["b0_sse"] / uk["n"]
                hs = r.D_shear < 0
                hs1 = r.D_shear < -0.01 * r.b0_shear_sse / r.n
                both += int(hl and hu); both1 += int(h1l and h1u)
                shearb += int(hl and hu and hs); shearb1 += int(h1l and h1u and hs1)
            counts.append(dict(
                reference=name, pair=f"{lo}-{hi}", n_hours=len(pr), n_obs=int(pr.n.sum()),
                n_both_improve=both, n_both_improve_and_shear_worsen=shearb,
                n_both_improve_1pct=both1,
                n_both_improve_1pct_and_shear_worsen_1pct=shearb1))
    c = pd.DataFrame(counts)
    agg = c.groupby("reference", sort=False)[
        ["n_hours", "n_obs", "n_both_improve", "n_both_improve_and_shear_worsen",
         "n_both_improve_1pct", "n_both_improve_1pct_and_shear_worsen_1pct"]].sum().reset_index()
    return c, agg


def pool_counts(level, pair):
    """1% relative-MSE threshold on the pooled 25-h quantity, by band."""
    out = []
    for name in REF_ORDER:
        for b, (a, e) in {"30-100": (0, 3), "100-500": (3, 8), "30-500": (0, 8)}.items():
            g = level[(level.reference == name) & level.level.isin(TARGETS[a:e])]
            byh = g.groupby("utc")[["b0_sse", "model_sse"]].sum()
            dh = (byh.b0_sse - byh.model_sse) / 1.0
            out.append(dict(reference=name, quantity="wind", band=b, n_hours=len(byh),
                            n_hours_D_gt0=int((dh > 0).sum()),
                            n_hours_D_gt1pct=int((dh > 0.01 * byh.b0_sse).sum())))
        for b, (a, e) in {"30-100": (0, 3), "100-500": (3, 7), "30-500": (0, 7)}.items():
            g = pair[(pair.reference == name) &
                     pair.pair.isin([f"{lo}-{hi}" for lo, hi in PAIRS[a:e]])]
            byh = g.groupby("utc")[["b0_shear_sse", "model_shear_sse"]].sum()
            dh = byh.b0_shear_sse - byh.model_shear_sse
            out.append(dict(reference=name, quantity="shear", band=b, n_hours=len(byh),
                            n_hours_D_gt0=int((dh > 0).sum()),
                            n_hours_D_gt1pct=int((dh > 0.01 * byh.b0_shear_sse).sum())))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True, help="old B RUN (fold4 diag)")
    ap.add_argument("--fine-dir", type=Path, required=True)
    ap.add_argument("--main-wrf-dir", type=Path, required=True)
    ap.add_argument("--paired-wrf-dir", type=Path, required=True)
    ap.add_argument("--les-dir", type=Path, required=True)
    ap.add_argument("--main-statics", type=Path, required=True)
    ap.add_argument("--side-statics", type=Path, required=True)
    ap.add_argument("--coarse-cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--old-ref-dir", type=Path, default=None)
    a = ap.parse_args()
    out = a.out.resolve(); out.mkdir(parents=True, exist_ok=True)

    # --- metadata / geometry sweeps -------------------------------------
    geo = pd.concat([
        geometry_hourly(a.main_wrf_dir, "wrfout_d04_", 10, "main_d04"),
        geometry_hourly(a.paired_wrf_dir, "wrfout_d04_", 10, "paired_d04"),
        geometry_hourly(a.les_dir, "wrfout_d01_", 1, "les_100m"),
    ], ignore_index=True)
    geo.to_csv(out / "les_reference_fix_geometry_hourly.csv", index=False)

    with netCDF4.Dataset(Path(a.les_dir) / f"wrfout_d01_{HOURS[0]:%Y-%m-%d_%H:00:00}") as nc:
        lat_l = np.asarray(nc.variables["XLAT"][0], np.float64)
        lon_l = np.asarray(nc.variables["XLONG"][0], np.float64)
        attrs_l = {k: getattr(nc, k) for k in ("MAP_PROJ", "TRUELAT1", "TRUELAT2", "STAND_LON")}
    with netCDF4.Dataset(Path(a.main_wrf_dir) / f"wrfout_d04_{HOURS[0]:%Y-%m-%d_%H:00:00}") as nc:
        lat_m = np.asarray(nc.variables["XLAT"][0], np.float64)
        lon_m = np.asarray(nc.variables["XLONG"][0], np.float64)
        attrs_m = {k: getattr(nc, k) for k in ("MAP_PROJ", "TRUELAT1", "TRUELAT2", "STAND_LON")}
    with netCDF4.Dataset(Path(a.paired_wrf_dir) / f"wrfout_d04_{HOURS[0]:%Y-%m-%d_%H:00:00}") as nc:
        lat_p = np.asarray(nc.variables["XLAT"][0], np.float64)
        lon_p = np.asarray(nc.variables["XLONG"][0], np.float64)
        attrs_p = {k: getattr(nc, k) for k in ("MAP_PROJ", "TRUELAT1", "TRUELAT2", "STAND_LON")}
    same = dict(main_paired_lat_equal=bool(np.array_equal(lat_m, lat_p)),
                main_paired_lon_equal=bool(np.array_equal(lon_m, lon_p)),
                main_paired_lat_max_abs=float(np.max(np.abs(lat_m - lat_p))),
                main_paired_lon_max_abs=float(np.max(np.abs(lon_m - lon_p))),
                main_paired_attrs_equal=bool(attrs_m == attrs_p))

    # block centres: mean in the Mercator plane, not mean lat/lon
    x_l, y_l = mercator_xy(lat_l, lon_l, attrs_l["TRUELAT1"], attrs_l["STAND_LON"])
    xb, yb = block_mean(x_l), block_mean(y_l)
    # inverse Mercator (same radius / true latitude as forward)
    s = np.cos(np.deg2rad(float(attrs_l["TRUELAT1"])))
    qlon = np.rad2deg(xb / (R_EARTH * s)) + float(attrs_l["STAND_LON"])
    qlat = np.rad2deg(2 * np.arctan(np.exp(yb / (R_EARTH * s))) - np.pi / 2)
    qlat_old_arith = block_mean(lat_l); qlon_old_arith = block_mean(lon_l)

    wm = grid_weights(lat_m, lon_m, qlat, qlon, attrs_m)
    wp = grid_weights(lat_p, lon_p, qlat, qlon, attrs_p)
    if not (np.array_equal(wm["idx"], wp["idx"]) and np.allclose(wm["w"], wp["w"], atol=1e-12, rtol=0)):
        raise AssertionError("main and paired bilinear weights differ")
    w = wm
    checks_geo = dict(wm["checks"])
    checks_geo.update(same)
    checks_geo.update(dict(
        block_centre_lat_min=float(qlat.min()), block_centre_lat_max=float(qlat.max()),
        block_centre_lon_min=float(qlon.min()), block_centre_lon_max=float(qlon.max()),
        block_centre_latlon_mean_old_min=float(qlat_old_arith.min()),
        block_centre_latlon_mean_old_max=float(qlat_old_arith.max()),
        block_centre_latlon_mean_old_lon_min=float(qlon_old_arith.min()),
        block_centre_latlon_mean_old_lon_max=float(qlon_old_arith.max()),
        block_centre_proj_vs_latlon_mean_max_m=float(np.max(np.hypot(
            (qlon - qlon_old_arith) * np.cos(np.deg2rad(qlat)) * np.pi / 180 * R_EARTH,
            (qlat - qlat_old_arith) * np.pi / 180 * R_EARTH))),
        main_lat_min=float(lat_m.min()), main_lat_max=float(lat_m.max()),
        main_lon_min=float(lon_m.min()), main_lon_max=float(lon_m.max()),
        geometry_regularity_ptp_limit_m=5.0,
        note="Mainline has no COSALPHA/SINALPHA variables; paired d04 shares its XLAT/XLONG exactly and has COSALPHA=1, SINALPHA=-0.0. MAP_PROJ=3 is north-up Mercator; no rotation is applied."
    ))
    (out / "les_reference_fix_geometry_checks.json").write_text(
        json.dumps(checks_geo, ensure_ascii=False, indent=2) + "\n")

    # --- mainline diagnostics -------------------------------------------
    main_diag = load_main_diag(a.run)
    if not main_diag["mask"].all():
        raise AssertionError("mainline mask0 is not all valid")
    aglchk = mainline_agl_check(a.main_statics, a.fine_dir, main_diag)
    if not aglchk["idx_match"] or aglchk["truth_recompute_max_abs"] > 1e-4:
        raise AssertionError(aglchk)

    # --- paired d04 rebuilt from 0730 wrfout, and LES --------------------
    ptu, ptv, pmeta = load_paired_d04(a.paired_wrf_dir, a.side_statics, a.coarse_cache)
    ltu, ltv, lmeta = load_les_daily(a.les_dir, a.side_statics)

    # --- common fields: fixed mainline B0 / prediction ------------------
    mc = {k: np.stack([apply_weights_simple(main_diag[k][t], w) for t in range(25)])
          for k in ("truth_u", "truth_v", "y0_u", "y0_v", "mean_u", "mean_v")}
    pc = {k: np.stack([apply_weights_simple(ptu[t] if k == "truth_u" else ptv[t], w)
                       for t in range(25)]) for k in ("truth_u", "truth_v")}
    common_mask = np.isfinite(mc["truth_u"]) & np.isfinite(mc["truth_v"]) & \
        np.isfinite(mc["y0_u"]) & np.isfinite(mc["y0_v"]) & \
        np.isfinite(mc["mean_u"]) & np.isfinite(mc["mean_v"]) & \
        np.isfinite(pc["truth_u"]) & np.isfinite(pc["truth_v"]) & \
        np.isfinite(ltu) & np.isfinite(ltv)
    if common_mask.shape != (25, 8, 28, 28):
        raise AssertionError(common_mask.shape)
    mask_sha = hashlib.sha256(np.packbits(common_mask, axis=None).tobytes()).hexdigest()

    common = {
        "main_common": dict(tu=mc["truth_u"], tv=mc["truth_v"], bu=mc["y0_u"], bv=mc["y0_v"],
                            mu=mc["mean_u"], mv=mc["mean_v"], mask=common_mask),
        "paired_common": dict(tu=pc["truth_u"], tv=pc["truth_v"], bu=mc["y0_u"], bv=mc["y0_v"],
                              mu=mc["mean_u"], mv=mc["mean_v"], mask=common_mask),
        "les_agg": dict(tu=ltu, tv=ltv, bu=mc["y0_u"], bv=mc["y0_v"],
                        mu=mc["mean_u"], mv=mc["mean_v"], mask=common_mask),
    }
    full_mask = main_diag["mask"] & np.isfinite(ptu) & np.isfinite(ptv)
    full = {
        "main_full": dict(tu=main_diag["truth_u"], tv=main_diag["truth_v"],
                          bu=main_diag["y0_u"], bv=main_diag["y0_v"],
                          mu=main_diag["mean_u"], mv=main_diag["mean_v"],
                          mask=main_diag["mask"]),
        "paired_full": dict(tu=ptu, tv=ptv, bu=main_diag["y0_u"], bv=main_diag["y0_v"],
                            mu=main_diag["mean_u"], mv=main_diag["mean_v"], mask=full_mask),
    }
    refs = {**full, **common}

    level = pd.DataFrame([r for n in REF_ORDER for r in level_rows(
        n, refs[n], common_mask if n in REFS_COMMON else refs[n]["mask"])])
    pair = pd.DataFrame([r for n in REF_ORDER for r in pair_rows(
        n, refs[n], common_mask if n in REFS_COMMON else refs[n]["mask"])])
    lsum, psum, pool_w, pool_s = make_summaries(level, pair)
    cnt_pair, cnt_all = counts_table(pair, level)
    pcounts = pool_counts(level, pair)

    # intended files separate the 28x28 common references from the full-domain controls
    level.to_csv(out / "les_reference_fix_hourly_level.csv", index=False)
    pair.to_csv(out / "les_reference_fix_hourly_pair.csv", index=False)
    lsum.to_csv(out / "les_reference_fix_level_summary.csv", index=False)
    psum.to_csv(out / "les_reference_fix_pair_summary.csv", index=False)
    pool_w.to_csv(out / "les_reference_fix_pool_summary_wind.csv", index=False)
    pool_s.to_csv(out / "les_reference_fix_pool_summary.csv", index=False)
    cnt_pair.to_csv(out / "les_reference_fix_counts_by_pair.csv", index=False)
    cnt_all.to_csv(out / "les_reference_fix_counts_overall.csv", index=False)
    pcounts.to_csv(out / "les_reference_fix_pool_counts.csv", index=False)
    level[level.reference.isin(REFS_COMMON)].to_csv(
        out / "les_reference_fix_common_hourly_level.csv", index=False)
    pair[pair.reference.isin(REFS_COMMON)].to_csv(
        out / "les_reference_fix_common_hourly_pair.csv", index=False)
    level[level.reference.isin(REFS_FULL)].to_csv(
        out / "les_reference_fix_full_hourly_level.csv", index=False)
    pair[pair.reference.isin(REFS_FULL)].to_csv(
        out / "les_reference_fix_full_hourly_pair.csv", index=False)

    # coverage: actual valid / expected (not n_min/n_max)
    cov = []
    for name in REF_ORDER:
        sz = 784 if name in REFS_COMMON else 11880
        for i, lev in enumerate(TARGETS):
            nvalid = int(level[(level.reference == name) & (level.level == lev)].n.sum())
            cov.append(dict(reference=name, level=int(lev), n_expected=sz * 25,
                            n_valid=nvalid, coverage=nvalid / (sz * 25),
                            n_hours_expected=25,
                            n_hours_present=int((level[(level.reference == name) & (level.level == lev)].n > 0).sum())))
    cov = pd.DataFrame(cov)
    cov.to_csv(out / "les_reference_fix_coverage.csv", index=False)

    # save a tiny mask summary only (no weights / grid data)
    n_per_hl = common_mask.reshape(25, 8, -1).sum(axis=2)
    pd.DataFrame({"utc": np.repeat([h.strftime("%Y-%m-%d %H:%M") for h in HOURS], 8),
                  "level": np.tile(TARGETS.astype(int), 25),
                  "n_common_valid": n_per_hl.ravel(), "n_expected": 784,
                  "coverage": (n_per_hl.ravel() / 784)}).to_csv(
        out / "les_reference_fix_common_mask_counts.csv", index=False)

    # compare with old B aggregate G and counts (old paired name maps to paired_full)
    old_map = {"main_full": "main_full", "main_common": "main_common",
               "paired_full": "paired_d04", "les_agg": "les_agg"}
    cmp = {}
    if a.old_ref_dir is not None:
        # Old B only saved the shear pool table; rebuild the old wind pool from
        # its level_summary (same unweighted SSE ratio as the new pool table).
        old_l = pd.read_csv(a.old_ref_dir / "les_reference_level_summary.csv")
        old_l["level"] = old_l["level"].astype(float)
        old_s = pd.read_csv(a.old_ref_dir / "les_reference_pool_summary.csv")
        level_bands = {"30-100": TARGETS[:3], "100-500": TARGETS[3:],
                       "30-500": TARGETS}
        rows = []
        for new, old in old_map.items():
            for band in ("30-100", "100-500", "30-500"):
                oq = old_l[(old_l.reference == old) &
                           old_l.level.isin(level_bands[band])]
                old_gw = 100 * (1 - np.sqrt(oq.model_sse.sum() / oq.b0_sse.sum()))
                nw = pool_w[(pool_w.reference == new) & (pool_w.band == band)].iloc[0]
                os_ = old_s[(old_s.reference == old) & (old_s.band == band)].iloc[0]
                ns_ = pool_s[(pool_s.reference == new) & (pool_s.band == band)].iloc[0]
                rows.append(dict(reference_new=new, reference_old=old, band=band,
                                 old_G_wind=float(old_gw), new_G_wind=float(nw.G_wind),
                                 delta_wind_pp=float(nw.G_wind - old_gw),
                                 old_G_shear=float(os_.G_shear),
                                 new_G_shear=float(ns_.G_shear),
                                 delta_shear_pp=float(ns_.G_shear - os_.G_shear)))
        pd.DataFrame(rows).to_csv(out / "les_reference_fix_old_vs_new_pool.csv", index=False)
        cmp["rows"] = len(rows)
        cmp["old_wind_source"] = "rebuilt from old level_summary (old B saved no wind pool table)"

    checks = dict(
        n_hours=25, hours=[h.strftime("%Y-%m-%d %H:%M") for h in HOURS],
        n_expected_common=25 * 8 * 784, n_expected_full=25 * 8 * 11880,
        n_valid_common=int(common_mask.sum()), n_valid_full=int(full_mask.sum()),
        common_mask_sha256=mask_sha, common_mask_all_valid=bool(common_mask.all()),
        common_mask_same_across_three_refs=True,
        common_mask_expected=b"all references use the same common_mask array",
        geometry=checks_geo,
        mainline_agl=aglchk,
        paired_geometry=pmeta, les_geometry=lmeta,
        n_min_main_full=int(level[level.reference == "main_full"].n.min()),
        n_min_main_common=int(level[level.reference == "main_common"].n.min()),
        n_min_paired_common=int(level[level.reference == "paired_common"].n.min()),
        n_min_paired_full=int(level[level.reference == "paired_full"].n.min()),
        n_min_les_agg=int(level[level.reference == "les_agg"].n.min()),
        n_rows_level=int(len(level)), n_rows_pair=int(len(pair)),
        old_compare=cmp,
        all_levels_valid=bool(cov.coverage.eq(1).all()),
        all_float64="all differencing, squaring and accumulation are Python float64",
    )
    (out / "les_reference_fix_checks.json").write_text(
        json.dumps(checks, ensure_ascii=False, indent=2, default=str) + "\n")
    print("wrote", out)
    print("levels", len(level), "pairs", len(pair), "pool_w", len(pool_w),
          "pool_s", len(pool_s), "counts", len(cnt_pair))
    print(pool_w.to_string(index=False))
    print(pool_s.to_string(index=False))


if __name__ == "__main__":
    main()
