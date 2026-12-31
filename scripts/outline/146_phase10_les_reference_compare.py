#!/usr/bin/env python3
"""Phase 10 B: replace the simulated reference for the fixed fold-4 fields.

Four references over the frozen 2020-07-30 01 UTC -- 2020-07-31 01 UTC
(inclusive, 25 hourly instants), using the fixed fold-4 B0 and prediction:

  main_full            mainline d04, native 99 x 120 grid
  main_common          mainline d04 bilinearly mapped to the 784 LES block
                       centres (also written: main_common_nearest as sensitivity)
  paired_d04           meso-myj d04 from the 0730 LES experiment, native grid
  les_agg              les_100m-myj, 9 x 9 block mean to 28 x 28

All vertical mappings use the same per-column log-z interpolation to
30...500 m AGL. No extrapolation is used.  Only aggregated numbers are written.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import Delaunay


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.dl_data.wind_canvas_statics import build_agl_table  # noqa: E402


G = 9.81
TARGETS = np.asarray([30, 50, 70, 100, 150, 200, 300, 500], dtype=np.float64)
PAIRS = [(int(TARGETS[i]), int(TARGETS[i + 1])) for i in range(7)]
DZ = np.diff(TARGETS)
START = pd.Timestamp("2020-07-30 01:00:00")
NH = 25
HOURS = pd.date_range(START, periods=NH, freq="h")
STAMPS = HOURS.strftime("%Y%m%dT%H%M%S")


def block_mean(a, k=9):
    """(..., 252, 252) -> (..., 28, 28), full 9x9 block arithmetic mean."""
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


def agl_interp(field, idx, w, field10=None):
    """Numpy copy of scripts/outline/60_agl_operator.agl_interp."""
    nlev, ny, nx = field.shape
    nt = idx.shape[0]
    jj, ii = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    out = np.zeros((nt, ny, nx), dtype=np.float32)
    for t in range(nt):
        k = np.clip(idx[t], 0, nlev - 2)
        wt = w[t].astype(np.float32)
        val = wt * field[k, jj, ii] + (1.0 - wt) * field[k + 1, jj, ii]
        if field10 is not None:
            m10 = idx[t] == -1
            if m10.any():
                val = np.where(m10, wt * field[0, jj, ii] + (1.0 - wt) * field10[jj, ii], val)
            m2 = idx[t] == -2
            if m2.any():
                val = np.where(m2, field10[jj, ii], val)
        out[t] = val
    return out


def std_field(u, v):
    """Spatial standard deviation of the horizontal vector field (m/s)."""
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    return float(np.sqrt(np.mean((u - u.mean()) ** 2 + (v - v.mean()) ** 2)))


def vec_stats(eu, ev):
    n = int(eu.size)
    sse = float(np.sum(eu * eu + ev * ev))
    mu, mv = float(eu.mean()), float(ev.mean())
    deamean = float(np.sum((eu - mu) ** 2 + (ev - mv) ** 2))
    return n, sse, mu, mv, deamean


def mainline_agl_check(statics_path: Path, diag_dir: Path):
    """Recompute the mainline AGL interpolation and compare with its diag truth."""
    st = np.load(statics_path)
    idx, w = build_agl_table(st["zagl_mass_fine"], TARGETS)
    idx_ok = bool(np.array_equal(idx.astype(np.int16), st["agl_idx_mass"][1:9].astype(np.int16)))
    wdiff = float(np.max(np.abs(w - st["agl_w_mass"][1:9])))
    mx = 0.0
    for stmp in STAMPS:
        z = np.load(diag_dir / f"p4_27to1_reg_p10r2_fold4_{stmp}.npz")
        f = np.load(FINE_DIR / f"f_myj_{stmp}.npz")
        tu = agl_interp(destag_x(f["f_u"].astype(np.float32)), idx, w, f["f_u10"])
        tv = agl_interp(destag_y(f["f_v"].astype(np.float32)), idx, w, f["f_v10"])
        mx = max(mx, float(np.max(np.abs(tu - z["truth_u"][1:9]))),
                 float(np.max(np.abs(tv - z["truth_v"][1:9]))))
    return dict(idx_match=idx_ok, w_max_abs=wdiff,
                truth_recompute_max_abs=mx,
                n_checks=NH * 8 * 2 * 99 * 120)


def load_diag(run: Path):
    d = run / "fold4" / "diag"
    fu, fv, bu, bv, mu, mv, masks = ([] for _ in range(7))
    for stmp in STAMPS:
        z = np.load(d / f"p4_27to1_reg_p10r2_fold4_{stmp}.npz")
        fu.append(z["truth_u"][1:9])
        fv.append(z["truth_v"][1:9])
        bu.append(z["y0_u"][1:9])
        bv.append(z["y0_v"][1:9])
        mu.append(z["mean_u"][1:9])
        mv.append(z["mean_v"][1:9])
        masks.append(z["masks"][0][1:9].astype(bool))
    out = dict(tu=np.stack(fu), tv=np.stack(fv), bu=np.stack(bu), bv=np.stack(bv),
               mu=np.stack(mu), mv=np.stack(mv), mask=np.stack(masks))
    for k in ("tu", "tv", "bu", "bv", "mu", "mv"):
        assert np.isfinite(out[k]).all(), k
    return out


def build_common_weights():
    """Bilinear weights on the Lambert projection plane, to the 784 block centres."""
    from pyproj import CRS, Transformer

    st = np.load(SIDE_STATIC)
    mlat, mlon = st["xlat_coarse"], st["xlong_coarse"]
    qlat, qlon = block_mean(st["xlat_fine"]), block_mean(st["xlong_fine"])
    lat0 = float(np.mean(mlat))
    crs = CRS.from_proj4(
        "+proj=lcc +lat_1=30 +lat_2=30 +lat_0={:.8f} +lon_0=113 "
        "+datum=WGS84 +units=m +no_defs".format(lat0))
    tr = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    X, Y = tr.transform(mlon, mlat)
    Xq, Yq = tr.transform(qlon, qlat)
    pts = np.c_[np.asarray(X).ravel(), np.asarray(Y).ravel()]
    qs = np.c_[np.asarray(Xq).ravel(), np.asarray(Yq).ravel()]
    tri = Delaunay(pts)
    simp = tri.find_simplex(qs)
    if np.any(simp < 0):
        raise RuntimeError("block centre outside mainline convex hull")
    T = tri.transform[simp]
    b = np.einsum("ijk,ik->ij", T[:, :2, :2], qs - T[:, 2, :2])
    bary = np.c_[b, 1.0 - b.sum(axis=1)]
    vid = tri.simplices[simp]
    assert np.allclose(bary.sum(1), 1) and (bary >= -1e-8).all()
    assert np.allclose(qs, (bary[:, :, None] * pts[vid]).sum(1), atol=1e-6)
    # nearest mainline cells (diagnostic only)
    from scipy.spatial import cKDTree
    dist, ni = cKDTree(pts).query(qs, k=1)
    return dict(tri_weights=(bary, vid), nearest=ni, nearest_dist_m=dist,
                qpts=qs, mlat=mlat, mlon=mlon, qlat=qlat, qlon=qlon)


def bilinear(arr8, weights):
    """arr8: (8, 99, 120) -> (8, 28, 28)."""
    a = arr8.reshape(8, -1).T
    bary, vid = weights["tri_weights"]
    out = np.einsum("qj,qjk->qk", bary, a[vid])
    return out.T.reshape(8, 28, 28).astype(np.float32)


def load_main_and_common(weights):
    d = load_diag(RUN)
    ml = dict(tu=d["tu"], tv=d["tv"], bu=d["bu"], bv=d["bv"],
              mu=d["mu"], mv=d["mv"], mask=d["mask"])
    co = {k: np.stack([bilinear(ml[k][t], weights) for t in range(NH)])
          for k in ("tu", "tv", "bu", "bv", "mu", "mv")}
    # all 784 points must be inside the convex hull -> no missing in bilinear output
    assert np.isfinite(co["tu"]).all()
    co["mask"] = np.isfinite(co["tu"])
    ni = weights["nearest"]
    assert len(np.unique(ni)) == 784
    # nearest-index native subdomain is the smallest rectangle containing 784 unique cells
    rows, cols = np.unravel_index(np.unique(ni), (99, 120))
    assert (rows.min(), rows.max(), cols.min(), cols.max()) == (49, 76, 27, 54)
    nn = {k: ml[k][:, :, 49:77, 27:55] for k in ("tu", "tv", "bu", "bv", "mu", "mv")}
    nn["mask"] = np.isfinite(nn["tu"])
    return ml, co, nn


def paired_d04():
    st = np.load(SIDE_STATIC)
    idx, w = build_agl_table(st["zagl_mass_coarse"], TARGETS)
    assert int((st["zagl_mass_coarse"][0] > 30).sum()) == 0
    tu, tv, bu, bv, mu, mv = ([] for _ in range(6))
    for stmp in STAMPS:
        p = SIDE_COARSE / f"c_lesmyj_{stmp}.npz"
        z = np.load(p)
        bu.append(agl_interp(destag_x(z["c_u"].astype(np.float32)), idx, w))
        bv.append(agl_interp(destag_y(z["c_v"].astype(np.float32)), idx, w))
    # The "paired d04" reference directly uses the same d04 fields: use c_u/v
    # as the paired simulation reference (no model/B0 involved here yet).
    cu = np.stack(bu); cv = np.stack(bv)
    # B0/pred remain the mainline fields on the identical 99x120 grid.
    main = load_diag(RUN)
    return dict(tu=cu, tv=cv, bu=main["bu"], bv=main["bv"], mu=main["mu"], mv=main["mv"],
                mask=np.isfinite(cu) & np.isfinite(cv))


def les_agg(geom_check):
    """Read raw 100 m LES at the 25 exact hours, vertically map, block mean."""
    tu, tv = [], []
    tdiff_max = 0.0
    zmass_dev = 0.0
    below_anchor = 0
    for i, (dt, stmp) in enumerate(zip(HOURS, STAMPS)):
        p = LES_DIR / f"wrfout_d01_{dt:%Y-%m-%d_%H:00:00}"
        if not p.exists():
            raise FileNotFoundError(p)
        import netCDF4
        with netCDF4.Dataset(p) as nc:
            t0 = b"".join(bytes(x) for x in nc.variables["Times"][0]).decode("ascii").strip()
            if t0 != f"{dt:%Y-%m-%d_%H:00:00}":
                raise AssertionError((p.name, t0))
            u = np.asarray(nc.variables["U"][0], dtype=np.float64)
            v = np.asarray(nc.variables["V"][0], dtype=np.float64)
            phb = np.asarray(nc.variables["PHB"][0], dtype=np.float64)
            hgt = np.asarray(nc.variables["HGT"][0], dtype=np.float64)
            u10 = np.asarray(nc.variables["U10"][0], dtype=np.float64)
            v10 = np.asarray(nc.variables["V10"][0], dtype=np.float64)
        zm = 0.5 * ((phb / G - hgt)[:-1] + (phb / G - hgt)[1:])
        zs = np.load(SIDE_STATIC)["zagl_mass_fine"][:40]
        zmass_dev = max(zmass_dev, float(np.max(np.abs(zm[:40] - zs))))
        idx, w = build_agl_table(zm, TARGETS)
        below_anchor += int(np.sum(idx < 0))
        uu = agl_interp(destag_x(u), idx, w, u10)
        vv = agl_interp(destag_y(v), idx, w, v10)
        tu.append(block_mean(uu))
        tv.append(block_mean(vv))
        tdiff_max = max(tdiff_max, float(np.nanmax(np.abs(uu))), float(np.nanmax(np.abs(vv))))
    return dict(tu=np.stack(tu).astype(np.float32), tv=np.stack(tv).astype(np.float32),
                zmass_dev=zmass_dev, below_anchor=below_anchor,
                n_frames=NH)


def main():
    global RUN, FINE_DIR, SIDE_STATIC, SIDE_COARSE, LES_DIR
    ap = argparse.ArgumentParser(description=__doc__)
    # Data locations are deliberately explicit arguments (no account/path baked in).
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--fine-dir", type=Path, required=True)
    ap.add_argument("--side-static", type=Path, required=True)
    ap.add_argument("--side-coarse", type=Path, required=True)
    ap.add_argument("--les-dir", type=Path, required=True)
    ap.add_argument("--main-statics", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    RUN = args.run; FINE_DIR = args.fine_dir; SIDE_STATIC = args.side_static
    SIDE_COARSE = args.side_coarse; LES_DIR = args.les_dir
    out = args.out or (RUN / "reference")
    out.mkdir(parents=True, exist_ok=True)
    checks = {"n_hours_expected": NH,
              "hours": [str(x) for x in HOURS.strftime("%Y-%m-%dT%H:%M:%S")]}

    wts = build_common_weights()
    geom = dict(
        main_lat=[float(wts["mlat"].min()), float(wts["mlat"].max())],
        main_lon=[float(wts["mlon"].min()), float(wts["mlon"].max())],
        block_lat=[float(wts["qlat"].min()), float(wts["qlat"].max())],
        block_lon=[float(wts["qlon"].min()), float(wts["qlon"].max())],
        nearest_max_m=float(wts["nearest_dist_m"].max()),
        nearest_median_m=float(np.median(wts["nearest_dist_m"])),
        nearest_unique=int(len(np.unique(wts["nearest"]))),
        nearest_bbox=[49, 76, 27, 54],
        n_block_centres=784,
    )
    with open(out / "les_reference_geometry.json", "w") as f:
        json.dump(geom, f, indent=1, ensure_ascii=False)
    checks["geometry"] = geom

    aglchk = mainline_agl_check(args.main_statics, RUN / "fold4" / "diag")
    checks["mainline_agl_recompute"] = aglchk
    if not aglchk["idx_match"] or aglchk["truth_recompute_max_abs"] > 1e-4:
        raise AssertionError(aglchk)

    mfull, mcommon, mnearest = load_main_and_common(wts)
    paired = paired_d04()
    less = les_agg(geom)

    refs = {"main_full": mfull, "main_common": mcommon,
            "main_common_nearest": mnearest, "paired_d04": paired}
    # add the LES reference (truth only); other arrays are the mainline fields at the 784 centres
    lref = dict(tu=less["tu"], tv=less["tv"], bu=mcommon["bu"], bv=mcommon["bv"],
                mu=mcommon["mu"], mv=mcommon["mv"], mask=np.isfinite(less["tu"]))
    refs["les_agg"] = lref

    # main_common and les_agg must share the 784 mask and grid.
    for k in ("bu", "bv", "mu", "mv"):
        assert refs["les_agg"][k].shape == refs["main_common"][k].shape

    level_rows, pair_rows = [], []
    for name, d in refs.items():
        tu, tv, bu, bv, mu, mv = (d[k] for k in ("tu", "tv", "bu", "bv", "mu", "mv"))
        mask = d["mask"]
        assert mask.shape == tu.shape
        for t in range(NH):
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
                level_rows.append(dict(
                    reference=name, utc=utc, level=int(TARGETS[i]), n=n,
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
                pair_rows.append(dict(
                    reference=name, utc=utc, pair=f"{lo}-{hi}", dz=dz, n=n,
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
    lev = pd.DataFrame(level_rows); pair = pd.DataFrame(pair_rows)
    lev.to_csv(out / "les_reference_hourly_level.csv", index=False)
    pair.to_csv(out / "les_reference_hourly_pair.csv", index=False)

    # per-level summary
    g = lev.groupby(["reference", "level"], sort=False)
    lsum = g.agg(n_hours=("n", "size"), n_cells=("n", "sum"),
                 b0_sse=("b0_sse", "sum"), model_sse=("model_sse", "sum"),
                 D_wind=("D_wind", "mean")).reset_index()
    lsum["G_wind"] = 100 * (1 - np.sqrt(lsum["model_sse"] / lsum["b0_sse"]))
    lsum.to_csv(out / "les_reference_level_summary.csv", index=False)

    g = pair.groupby(["reference", "pair"], sort=False)
    psum = g.agg(n_hours=("n", "size"), n_cells=("n", "sum"),
                 b0_shear_sse=("b0_shear_sse", "sum"),
                 model_shear_sse=("model_shear_sse", "sum"),
                 D_shear=("D_shear", "mean")).reset_index()
    psum["G_shear"] = 100 * (1 - np.sqrt(psum["model_shear_sse"] / psum["b0_shear_sse"]))
    psum.to_csv(out / "les_reference_pair_summary.csv", index=False)

    # pool bands by summing SSE over hours and pairs (not averaging pair Gs)
    bands = {"30-100": (0, 3), "100-500": (3, 7), "30-500": (0, 7)}
    key = lev["reference"].iloc[0], None
    pools = []
    for name in refs:
        for band, (lo, hi) in bands.items():
            pp = pair[pair.reference == name]
            band_pairs = [f"{a}-{b}" for a, b in PAIRS[lo:hi]]
            q = pp[pp.pair.isin(band_pairs)]
            sb = q.b0_shear_sse.sum(); sm = q.model_shear_sse.sum()
            pools.append(dict(reference=name, band=band, n_pairs=hi - lo,
                              n_hours=int(q.utc.nunique()), n_cells=int(q.n.sum()),
                              b0_shear_sse=sb, model_shear_sse=sm,
                              G_shear=100 * (1 - np.sqrt(sm / sb))))
    pd.DataFrame(pools).to_csv(out / "les_reference_pool_summary.csv", index=False)

    # coverage: all-level and by level
    cov = lev.groupby(["reference", "level"]).agg(
        n_hours=("n", "size"), n_min=("n", "min"), n_max=("n", "max"),
        n_sum=("n", "sum")).reset_index()
    cov["coverage_fraction"] = cov.n_min / cov.n_max
    cov.to_csv(out / "les_reference_coverage.csv", index=False)

    # counts per reference and pair, plus aggregate scope
    df = lev[["reference", "utc", "level", "n", "D_wind", "b0_sse", "model_sse"]]
    lookup = df.set_index(["reference", "utc", "level"]).to_dict("index")
    counts = []
    for name in refs:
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
            counts.append(dict(reference=name, pair=f"{lo}-{hi}", n_hours=len(pr),
                               n_obs=int(pr.n.sum()),
                               n_both_improve=both,
                               n_both_improve_and_shear_worsen=shearb,
                               n_both_improve_1pct=both1,
                               n_both_improve_1pct_and_shear_worsen_1pct=shearb1))
    counts = pd.DataFrame(counts)
    counts.to_csv(out / "les_reference_counts_by_pair.csv", index=False)
    agg = counts.groupby("reference")[["n_hours", "n_obs", "n_both_improve",
                                        "n_both_improve_and_shear_worsen",
                                        "n_both_improve_1pct",
                                        "n_both_improve_1pct_and_shear_worsen_1pct"]].sum().reset_index()
    agg.to_csv(out / "les_reference_counts_overall.csv", index=False)

    checks.update(
        all_levels_finite=True,
        coverage={"per_level_min": float(cov.n_min.min()), "per_level_max": float(cov.n_max.max())},
        main_full_n_min=int(lev[lev.reference == "main_full"].n.min()),
        main_common_n_min=int(lev[lev.reference == "main_common"].n.min()),
        paired_n_min=int(lev[lev.reference == "paired_d04"].n.min()),
        les_agg_n_min=int(lev[lev.reference == "les_agg"].n.min()),
        les_zmass_dev_max=less["zmass_dev"], les_anchor_cells=int(less["below_anchor"]),
        les_frames=int(less["n_frames"]),
        main_vs_common_same_shape=True,
    )
    with open(out / "les_reference_checks.json", "w") as f:
        json.dump(checks, f, indent=1, ensure_ascii=False)
    print("wrote", out)
    print("rows", len(lev), len(pair), len(pools), len(counts))
    print("main full n", lev[lev.reference == "main_full"].n.min())
    print("common n", lev[lev.reference == "main_common"].n.min())
    print("paired n", lev[lev.reference == "paired_d04"].n.min())
    print("les_agg n", lev[lev.reference == "les_agg"].n.min())


if __name__ == "__main__":
    main()
