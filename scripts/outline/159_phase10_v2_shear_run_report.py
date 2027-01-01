#!/usr/bin/env python3
"""Round 37: tables for the frozen four-fold v2-shear-loss run.

Reads only the just-written aggregate outputs plus the round-3 aggregates
(for the paired comparison).  It does not read raw fields, retrain, or score
anything again.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "results/phase10/v2_shear_run_20270101T101755Z"
OLD = ROOT / "results/phase10/round3_20261231T115816Z"
CFG = ROOT / "configs/深圳/phase10_v2_shear_run/phase4"
D1 = ROOT / "results/phase10/round2_20261230T095638Z/d1"
TAG = "p4_v2shear27to1_fold{}"
PAIRS = np.array([(10, 30), (30, 50), (50, 70), (70, 100), (100, 150),
                  (150, 200), (200, 300), (300, 500)], dtype=int)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_perhour(run: Path, fold: int) -> dict[str, np.ndarray]:
    paths = list((run / f"fold{fold}/test").glob("*_perhour.npz"))
    if len(paths) != 1:
        raise FileNotFoundError(f"expected one perhour npz, got {len(paths)}")
    p = paths[0]
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def skill(sse, n, sse0) -> float:
    """Percentage RMSE reduction relative to the fixed interpolation baseline."""
    return 100.0 * (1.0 - math.sqrt(float(sse) / float(n)) /
                    math.sqrt(float(sse0) / float(n)))


def vec_sums(z: dict[str, np.ndarray], h=None):
    def at(a):
        return a if h is None else a[h]
    return (at(z["acc_agl"])[:, 1:9, 0, 1].sum(),
            at(z["acc_agl"])[:, 1:9, 0, 0].sum(),
            at(z["acc_y0"])[:, 1:9, 0, 1].sum())


def shear_sums(z: dict[str, np.ndarray], pair: int, h=None):
    i = pair + 1  # pair 0 = 10-30 m is excluded from the v2 loss
    def at(a):
        return a if h is None else a[h]
    return (at(z["acc_sh"])[:, i, 0, 1].sum(),
            at(z["acc_sh"])[:, i, 0, 0].sum(),
            at(z["acc_sh_y0"])[:, i, 0, 1].sum())


def parse_train_log(path: Path) -> dict:
    s = path.read_text()
    start = re.search(r"Train start: (.*?) UTC", s).group(1)
    end = re.search(r"Train end: (.*?) UTC", s).group(1)
    minutes = float(re.search(r"Total elapsed time = ([\d.]+) min", s).group(1))
    rss = int(re.search(r"Maximum resident set size \(kbytes\): (\d+)", s).group(1))
    def iso(x: str) -> str:
        # train.log start has a space separator, the end line has a T.
        return datetime.fromisoformat(x.replace(" ", "T")).isoformat()
    return {"start_utc": iso(start), "end_utc": iso(end),
            "wall_minutes": minutes, "max_rss_MiB": rss / 1024.0}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, default=RUN)
    ap.add_argument("--old", type=Path, default=OLD)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--boot-seed", type=int, default=42)
    args = ap.parse_args()
    run, old = args.run.resolve(), args.old.resolve()

    checks: list[dict] = []
    def ck(name: str, ok: bool, **extra):
        checks.append({"name": name, "pass": bool(ok), **extra})
        if not ok:
            raise AssertionError(name)

    rows = []
    pair_rows = []
    boot_vec: list[float] = []
    boot_shear: list[float] = []
    per_fold = {}

    # small fixed arrays for the day-block bootstrap (7 blocks x 24 h)
    boot_cols = {}
    for f in (1, 2, 3, 4):
        nz, oz = load_perhour(run, f), load_perhour(old, f)
        n = len(nz["hours"])
        ck(f"fold{f}: 168 hours", n == 168)
        ck(f"fold{f}: hours equal round3",
           np.array_equal(nz["hours"], oz["hours"]))
        ck(f"fold{f}: hours equal frozen split",
           list(pd.to_datetime(nz["hours"]).tz_localize(None))
           == list(pd.to_datetime(json.loads(
               (D1 / f"folds/fold{f}/split.json").read_text())["hours"]["test"])))
        for key in ("acc_agl", "acc_y0", "acc_sh", "acc_sh_y0"):
            ck(f"fold{f}: {key} finite", bool(np.isfinite(nz[key]).all()))
            ck(f"fold{f}: {key} n=11880",
               bool((nz[key][:, :, 0, 0] == 11880).all()))
        ck(f"fold{f}: y0 and shear baseline unchanged",
           np.array_equal(nz["acc_y0"], oz["acc_y0"])
           and np.array_equal(nz["acc_sh_y0"], oz["acc_sh_y0"]))

        s = json.loads((run / f"fold{f}/test" /
                        f"{TAG.format(f)}_summary.json").read_text())
        ck(f"fold{f}: summary n_hours", s["n_hours"] == 168 and s["split"] == "test")
        bc = json.loads(next((run / f"fold{f}/test").glob(
            "budget_checks_*.json")).read_text())
        closure = max(float(x) for x in bc["max_abs_closure"].values())
        ck(f"fold{f}: budget counts",
           bc["n_hours"] == 168 and bc["n_budget_rows"] == 1344
           and bc["n_region_rows"] == 4032 and bc["n_profile_rows"] == 13104)
        ck(f"fold{f}: budget closure < 1e-12", closure < 1e-12,
           max_abs_closure=closure)
        ck(f"fold{f}: 8-level n_obs == 168*8*11880",
           int(nz["acc_agl"][:, 1:9, 0, 0].sum()) == 168 * 8 * 11880)
        hist = pd.read_csv(run / f"fold{f}/model_loss_history.csv")
        log = parse_train_log(run / f"fold{f}/train.log")
        best_epoch = int(hist["valid"].idxmin()) + 1
        best_loss = float(hist["valid"].min())
        ck(f"fold{f}: loss history finite / <=150",
           bool(np.isfinite(hist[["train", "valid"]].to_numpy()).all())
           and 0 < len(hist) <= 150)
        ck(f"fold{f}: best epoch == 1 + argmin(valid)",
           best_epoch == int(hist["valid"].idxmin()) + 1)
        ck(f"fold{f}: logged best matches history",
           f"Best epoch: {best_epoch}," in (run / f"fold{f}/train.log").read_text())

        vals = {}
        for label, sl in (("vec", slice(1, 9)), ("shear7", slice(1, 8))):
            if label == "vec":
                def get(z):
                    return z["acc_agl"][:, sl, 0, 1].sum(), z["acc_agl"][:, sl, 0, 0].sum(), z["acc_y0"][:, sl, 0, 1].sum()
            else:
                def get(z):
                    return z["acc_sh"][:, sl, 0, 1].sum(), z["acc_sh"][:, sl, 0, 0].sum(), z["acc_sh_y0"][:, sl, 0, 1].sum()
            a, nn, a0 = get(nz); b, nnb, b0 = get(oz)
            old_g = skill(b, nnb, b0); new_g = skill(a, nn, a0)
            vals[label] = (old_g, new_g, new_g - old_g)
        a8, n8, a08 = (nz["acc_sh"][:, :, 0, 1].sum(),
                       nz["acc_sh"][:, :, 0, 0].sum(),
                       nz["acc_sh_y0"][:, :, 0, 1].sum())
        b8, nbb8, b08 = (oz["acc_sh"][:, :, 0, 1].sum(),
                         oz["acc_sh"][:, :, 0, 0].sum(),
                         oz["acc_sh_y0"][:, :, 0, 1].sum())
        shear8_old = skill(b8, nbb8, b08); shear8_new = skill(a8, n8, a08)

        vec_a, vec_n, vec_a0 = vec_sums(nz); vec_b, vec_nb, vec_b0 = vec_sums(oz)
        sh_a, sh_n, sh_a0 = (nz["acc_sh"][:, 1:8, 0, 1].sum(),
                             nz["acc_sh"][:, 1:8, 0, 0].sum(),
                             nz["acc_sh_y0"][:, 1:8, 0, 1].sum())
        sh_b, sh_nb, sh_b0 = (oz["acc_sh"][:, 1:8, 0, 1].sum(),
                              oz["acc_sh"][:, 1:8, 0, 0].sum(),
                              oz["acc_sh_y0"][:, 1:8, 0, 1].sum())
        rows.append({
            "fold": f, "n_hours": n,
            "best_epoch": best_epoch, "best_valid_loss": best_loss,
            "last_epoch": len(hist), "train_minutes": log["wall_minutes"],
            "max_rss_MiB": log["max_rss_MiB"],
            "vec_G_old_pct": vals["vec"][0], "vec_G_new_pct": vals["vec"][1],
            "vec_delta_pp": vals["vec"][2],
            "shear7_G_old_pct": vals["shear7"][0],
            "shear7_G_new_pct": vals["shear7"][1],
            "shear7_delta_pp": vals["shear7"][2],
            "shear8_G_old_pct": shear8_old, "shear8_G_new_pct": shear8_new,
            "shear8_delta_pp": shear8_new - shear8_old,
            "vec_rmse_old": math.sqrt(vec_b / vec_nb),
            "vec_rmse_new": math.sqrt(vec_a / vec_n),
            "vec_y0_rmse": math.sqrt(vec_a0 / vec_n),
            "shear7_rmse_old": math.sqrt(sh_b / sh_nb),
            "shear7_rmse_new": math.sqrt(sh_a / sh_n),
            "shear7_y0_rmse": math.sqrt(sh_a0 / sh_n),
            "train_start_utc": log["start_utc"], "train_end_utc": log["end_utc"],
            "checkpoint_sha256": (
                run / "training.sha256").read_text().splitlines()[f - 1][:64],
        })
        per_fold[f] = {"vec": vals["vec"], "shear7": vals["shear7"]}

        for p in range(8):
            ar, an, ar0 = (nz["acc_sh"][:, p, 0, 1].sum(),
                           nz["acc_sh"][:, p, 0, 0].sum(),
                           nz["acc_sh_y0"][:, p, 0, 1].sum())
            br, bn, br0 = (oz["acc_sh"][:, p, 0, 1].sum(),
                           oz["acc_sh"][:, p, 0, 0].sum(),
                           oz["acc_sh_y0"][:, p, 0, 1].sum())
            pair_rows.append({
                "fold": f, "pair_index": p,
                "pair": f"{PAIRS[p,0]}-{PAIRS[p,1]}",
                "in_v2_shear_loss": bool(1 <= p <= 7),
                "rmse_old": math.sqrt(br / bn), "rmse_new": math.sqrt(ar / an),
                "y0_rmse": math.sqrt(ar0 / an),
                "G_old_pct": skill(br, bn, br0),
                "G_new_pct": skill(ar, an, ar0),
                "delta_pp": skill(ar, an, ar0) - skill(br, bn, br0),
            })

        # Reshape to 7 day blocks of 24 hours; used by the bootstrap below.
        def block_sums(ss, nn, ss0):
            return (np.asarray(ss).reshape(7, 24).sum(1),
                    np.asarray(nn).reshape(7, 24).sum(1),
                    np.asarray(ss0).reshape(7, 24).sum(1))
        boot_cols[f] = {
            "vec": (block_sums(nz["acc_agl"][:, 1:9, 0, 1].sum(1),
                               nz["acc_agl"][:, 1:9, 0, 0].sum(1),
                               nz["acc_y0"][:, 1:9, 0, 1].sum(1)),
                    block_sums(oz["acc_agl"][:, 1:9, 0, 1].sum(1),
                               oz["acc_agl"][:, 1:9, 0, 0].sum(1),
                               oz["acc_y0"][:, 1:9, 0, 1].sum(1))),
            "shear7": (block_sums(nz["acc_sh"][:, 1:8, 0, 1].sum(1),
                                   nz["acc_sh"][:, 1:8, 0, 0].sum(1),
                                   nz["acc_sh_y0"][:, 1:8, 0, 1].sum(1)),
                        block_sums(oz["acc_sh"][:, 1:8, 0, 1].sum(1),
                                   oz["acc_sh"][:, 1:8, 0, 0].sum(1),
                                   oz["acc_sh_y0"][:, 1:8, 0, 1].sum(1))),
        }

    fm = pd.DataFrame(rows)
    fm.to_csv(run / "v2_shear_run_fold_metrics.csv", index=False)
    pd.DataFrame(pair_rows).to_csv(run / "v2_shear_run_pairs.csv", index=False)

    # -- block bootstrap (independent within-fold 24 h blocks, averaged over folds)
    rng = np.random.default_rng(args.boot_seed)
    for _ in range(args.n_boot):
        dv, ds = [], []
        for f in (1, 2, 3, 4):
            pick = rng.integers(0, 7, 7)
            for label, target in (("vec", dv), ("shear7", ds)):
                newb, oldb = boot_cols[f][label]
                def take(blocks):
                    s, n, s0 = blocks
                    return s[pick].sum(), n[pick].sum(), s0[pick].sum()
                a, nn, a0 = take(newb); b, nb, b0 = take(oldb)
                target.append(skill(a, nn, a0) - skill(b, nb, b0))
        boot_vec.append(float(np.mean(dv))); boot_shear.append(float(np.mean(ds)))

    def ci(v):
        a = np.asarray(v)
        return {"mean": float(a.mean()),
                "ci95": [float(x) for x in np.percentile(a, [2.5, 97.5])],
                "p_le_zero": float((a <= 0).mean())}

    boot = {
        "method": "independent 24 h day-block bootstrap within each fold; resample 7 of 7 blocks per fold; average over 4 folds",
        "n_boot": args.n_boot, "seed": args.boot_seed, "block_hours": 24,
        "observed": {
            "vec_delta_pp": float(fm.vec_delta_pp.mean()),
            "shear7_delta_pp": float(fm.shear7_delta_pp.mean()),
        },
        "vec_delta_pp": ci(boot_vec),
        "shear7_delta_pp": ci(boot_shear),
    }
    (run / "v2_shear_run_bootstrap.json").write_text(
        json.dumps(boot, indent=2, ensure_ascii=False) + "\n")

    # -- training summary (same schema as round 3)
    ts = fm[["fold", "train_start_utc", "train_end_utc", "train_minutes",
             "best_epoch", "best_valid_loss", "last_epoch",
             "checkpoint_sha256", "max_rss_MiB"]].copy()
    ts.columns = ["fold", "start_utc", "end_utc", "wall_minutes", "best_epoch",
                  "best_loss", "last_epoch", "checkpoint_sha256", "max_rss_MiB"]
    ts["peak_gpu_memory_MiB"] = "NA_not_logged"
    ts.to_csv(run / "training_summary.csv", index=False)

    # -- loss curve figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), constrained_layout=True)
    curve_rows = []
    for ax, f in zip(axes.ravel(), (1, 2, 3, 4)):
        h = pd.read_csv(run / f"fold{f}/model_loss_history.csv")
        h = h.reset_index(drop=True); h.insert(0, "epoch", np.arange(1, len(h) + 1))
        ax.plot(h.epoch, h.train, lw=1.2, label="train")
        ax.plot(h.epoch, h.valid, lw=1.2, label="valid")
        be = int(h.valid.idxmin()) + 1
        ax.axvline(be, color="0.5", ls="--", lw=1)
        ax.set_title(f"fold {f}  (best epoch {be}, valid {h.valid.min():.6f})")
        ax.set_xlabel("epoch"); ax.set_ylabel("L1 loss")
        ax.legend(frameon=False, fontsize=8)
        h["fold"] = f
        curve_rows.append(h[["fold", "epoch", "train", "valid"]])
    (run / "figures").mkdir(exist_ok=True)
    fig.savefig(run / "figures/v2_shear_run_loss_curves.png", dpi=160)
    plt.close(fig)
    pd.concat(curve_rows).to_csv(run / "figures/v2_shear_run_loss_curves.csv", index=False)

    means = {k: float(fm[k].mean()) for k in fm.columns
             if fm[k].dtype.kind in "fi"}
    summary = {
        "n_folds": 4, "n_hours_per_fold": 168,
        "definitions": {
            "vec": "30-500 m, 8 AGL levels, u/v components, all valid region",
            "shear7": "7 adjacent pairs 30-50 ... 300-500 m (indices 1:8)",
            "shear8": "also includes 10-30 m (not in the v2 auxiliary loss)",
            "G": "100 * (1 - RMSE_model / RMSE_interpolation)",
        },
        "fold_means": means,
        "bootstrap": boot,
        "all_checks_pass": all(c["pass"] for c in checks),
        "n_checks": len(checks),
    }
    (run / "v2_shear_run_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    (run / "v2_shear_run_checks.json").write_text(
        json.dumps({"n_checks": len(checks), "all_pass": all(c["pass"] for c in checks),
                    "checks": checks}, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary["fold_means"], indent=2))
    print(json.dumps(boot, indent=2))
    print("checks:", len(checks), all(c["pass"] for c in checks))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
