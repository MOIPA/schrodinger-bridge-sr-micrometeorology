#!/usr/bin/env python3
"""Phase 10A supplement: by-level speed-strata decomposition and leave-one-day-out.

Reads the same frozen per-hour accumulators as 121_window_audit.py and writes only
new supplementary CSV/JSON files inside the Phase 10A run directory.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FILES = {
    (9, 78269): "phase3_arch/p3_arch_reg",
    (9, 78270): "phase3_arch/p3_arch_reg_s2",
    (27, 78269): "phase4/p4_27to1_reg",
    (27, 78270): "phase6/p4_27to1_reg_s2",
}
DAYS = [16, 17, 18, 19, 30, 31]
HOURS = np.array([f"2020-07-{d:02d}T{h:02d}:00:00" for d in DAYS for h in range(24)])
LEVELS = list(range(1, 9))  # 30..500 m; level 0 is 10 m and is NOT included
AGL = [30, 50, 70, 100, 150, 200, 300, 500]
BINS = ["weak", "mid", "strong"]
SPEED_STRATA = slice(5, 8)


def load(path):
    with np.load(path, allow_pickle=False) as z:
        if not np.array_equal(z["hours"], HOURS):
            raise ValueError(f"{path}: hours mismatch")
        pred, base = (z[k].astype(float) for k in ("acc_agl", "acc_y0"))
    if pred.shape != (144, 11, 11, 6) or base.shape != pred.shape:
        raise ValueError(f"{path}: unexpected shape")
    if not np.isfinite(pred).all() or not np.isfinite(base).all():
        raise ValueError(f"{path}: non-finite accumulator")
    # Fields 2-4 are signed (MAE, speed bias, direction error); only counts and
    # the vector-SSE/vertical-SSE columns are non-negative.
    for arr in (pred, base):
        if (arr[..., [0, 1, 5]] < 0).any():
            raise ValueError(f"{path}: negative count or SSE accumulator")
    if not np.array_equal(pred[..., 0], base[..., 0]):
        raise ValueError(f"{path}: pred/base counts differ")
    if not np.array_equal(pred[:, :, 0, 0], np.full_like(pred[:, :, 0, 0], 99 * 120)):
        raise ValueError(f"{path}: all-cell count != 99*120")
    return pred, base


def block_sum(arr, hours_mask, level_slice):
    return arr[hours_mask][:, level_slice].sum(axis=(0, 1))


def decomp(p, d, q, e):
    mix = (p - q) * (d + e) / 2
    within = (p + q) * (d - e) / 2
    return float(mix.sum()), float(within.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a-dir", type=Path, required=True,
                    help="existing Phase 10A run/A directory")
    ap.add_argument("--out", type=Path, default=None,
                    help="output directory (default: A dir)")
    args = ap.parse_args()
    out = args.out or args.a_dir
    out.mkdir(parents=True, exist_ok=True)
    if not (args.a_dir / "windows.csv").is_file():
        raise SystemExit("--a-dir must already contain 121 outputs")

    level_rows, day_rows = [], []
    for (km, seed), prefix in FILES.items():
        path = ROOT / "results" / (prefix + "_perhour.npz")
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        pred, base = load(path)

        for iz, agl in zip(LEVELS, AGL):
            # ---- by level, speed class: exact A minus B decomposition ----
            pa, qa, da, ea = {}, {}, {}, {}
            hours_a = np.zeros(3, dtype=int)
            hours_b = np.zeros(3, dtype=int)
            for bi in range(3):
                for wname, wmask, htmp in (
                    ("A", np.arange(0, 96), hours_a), ("B", np.arange(96, 144), hours_b)
                ):
                    n = pred[wmask, iz, 5 + bi, 0].sum()
                    sy = base[wmask, iz, 5 + bi, 1].sum()
                    sp = pred[wmask, iz, 5 + bi, 1].sum()
                    if n <= 0:
                        raise ValueError(f"empty speed stratum {km} {seed} {agl} {BINS[bi]} {wname}")
                    d = (sy - sp) / n
                    p = n / pred[wmask, iz, SPEED_STRATA, 0].sum()
                    (pa if wname == "A" else qa)[bi] = p
                    (da if wname == "A" else ea)[bi] = d
                    htmp[bi] = int((pred[wmask, iz, 5 + bi, 0] > 0).sum())
            for bi, name in enumerate(BINS):
                mix, within = decomp(np.array([pa[bi]]), np.array([da[bi]]),
                                     np.array([qa[bi]]), np.array([ea[bi]]))
                n_a = int(pred[0:96, iz, 5 + bi, 0].sum())
                n_b = int(pred[96:144, iz, 5 + bi, 0].sum())
                level_rows.append(dict(
                    km=km, seed=seed, agl_m=agl, speed_class=name,
                    hours_A=int(hours_a[bi]), hours_B=int(hours_b[bi]),
                    n_A=n_a, n_B=n_b,
                    share_A=f"{pa[bi]:.8f}", share_B=f"{qa[bi]:.8f}",
                    saved_A=f"{da[bi]:.8f}", saved_B=f"{ea[bi]:.8f}",
                    composition=f"{mix:.8f}", within=f"{within:.8f}",
                ))

        # ---- leave one calendar day out (from whichever window contains it) ----
        for band_name, sl in (("30-500", slice(1, 9)),
                              ("30-200", slice(1, 7)),
                              ("300+500", slice(7, 9))):
            for drop in DAYS:
                keep = np.ones(144, dtype=bool)
                keep[(drop - 16) * 24:(drop - 16 + 1) * 24] = False
                # for days 16..19 the removed hours are in A; for 30..31 in B
                mask_a = keep & (np.arange(144) < 96)
                mask_b = keep & (np.arange(144) >= 96)
                n_a = pred[mask_a, sl, 5:8, 0].sum(axis=(0, 1))
                n_b = pred[mask_b, sl, 5:8, 0].sum(axis=(0, 1))
                if (n_a <= 0).any() or (n_b <= 0).any():
                    raise ValueError(f"empty leave-day stratum {km} {seed} {band_name} drop {drop}")
                p = n_a / n_a.sum(); q = n_b / n_b.sum()
                sa = base[mask_a, sl, 5:8, 1].sum(axis=(0, 1))
                sp = pred[mask_a, sl, 5:8, 1].sum(axis=(0, 1))
                sb = base[mask_b, sl, 5:8, 1].sum(axis=(0, 1))
                sq = pred[mask_b, sl, 5:8, 1].sum(axis=(0, 1))
                d = (sa - sp) / n_a; e = (sb - sq) / n_b
                mix, within = decomp(p, d, q, e)
                day_rows.append(dict(
                    km=km, seed=seed, agl_m=band_name, left_out_day=f"2020-07-{drop:02d}",
                    hours_A=int(mask_a.sum()), hours_B=int(mask_b.sum()),
                    D_A=f"{d @ p:.8f}", D_B=f"{e @ q:.8f}",
                    D_A_minus_D_B=f"{d @ p - e @ q:.8f}",
                    composition=f"{mix:.8f}", within=f"{within:.8f}",
                    closure=f"{mix + within - (d @ p - e @ q):.3e}",
                ))

    def write_csv(name, rows):
        with (out / name).open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
            w.writeheader(); w.writerows(rows)

    write_csv("a3_level_speed_decomposition.csv", level_rows)
    write_csv("a3_leave_one_day.csv", day_rows)

    # machine-readable summary + the definitions actually used
    summ = {
        "source": "same per-hour accumulators as 121_window_audit.py",
        "levels_agl_m": AGL,
        "speed_classes": BINS,
        "definition": "p*n class share; d=(SSE_y0-SSE_pred)/n; exact D_A-D_B=sum((p-q)(d+e)/2)+sum((p+q)(d-e)/2)",
        "leave_one_day_definition": "drop that UTC date's 24 h from its own window; bands as in 121; no significance inference",
        "files": {
            "a3_level_speed_decomposition.csv": len(level_rows),
            "a3_leave_one_day.csv": len(day_rows),
        },
        "closure_max_abs": max(abs(float(r["closure"])) for r in day_rows),
        "note": "A/B descriptive only; grid points are not independent replicates; rare strata are shown with n but not used for standalone claims",
    }
    (out / "a3_summary.json").write_text(json.dumps(summ, indent=2) + "\n", encoding="utf-8")

    print(f"wrote {len(level_rows)} level-speed rows, {len(day_rows)} leave-day rows")
    # quick positivity check for the headline band, main seed, both km
    for km in (9, 27):
        rr = [r for r in day_rows if r["km"] == km and r["seed"] == 78269
              and r["agl_m"] == "30-500"]
        vals = [float(r["D_A_minus_D_B"]) for r in rr]
        print(km, "leave-day D_A-D_B range", min(vals), max(vals))


if __name__ == "__main__":
    main()
