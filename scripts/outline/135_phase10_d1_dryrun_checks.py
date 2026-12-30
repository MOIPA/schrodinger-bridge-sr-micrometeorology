#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Consolidate D1 dry-run checks from the generated manifests (no training)."""
import hashlib
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "results/phase10/round2_20261230T095638Z"
D1 = RUN / "d1"
CONFIG = ROOT / "configs/深圳/phase4/config_wind_canvas_p4_27to1_reg.yml"
NEW_CFG = ROOT / "configs/深圳/phase10_round2"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    fh = pd.read_csv(D1 / "fold_hours.csv", parse_dates=["utc"])
    roles = (fh.groupby(["fold", "source", "role"]).size()
             .rename("n").reset_index())
    roles.to_csv(D1 / "fold_role_counts.csv", index=False)

    out = {}
    out["all_fold_role_sums_744"] = bool((roles.groupby(["fold", "source"]).n.sum() == 744).all())
    out["d01_d02_role_counts_identical"] = bool(
        roles.pivot_table(index=["fold", "role"], columns="source", values="n").nunique(axis=1).eq(1).all())
    out["role_counts_per_source"] = {
        f"fold{int(f)}_{role}": int(v)
        for (f, source, role), v in roles.set_index(["fold", "source", "role"])["n"].items()
        if source == "d02_myj"}

    t = fh[fh.source == "d02_myj"]
    tests = {int(f): set(g.loc[g.role == "test", "utc"]) for f, g in t.groupby("fold")}
    out["test_hours_each_fold"] = {str(k): len(v) for k, v in tests.items()}
    out["test_sets_disjoint"] = all(not (tests[i] & tests[j]) for i in tests for j in tests if i < j)
    out["test_union_hours"] = len(set().union(*tests.values()))
    out["test_range"] = [str(min(set().union(*tests.values()))), str(max(set().union(*tests.values())))]

    gaps = pd.read_csv(D1 / "time_gaps.csv")
    gapcols = ["train-valid", "train-test", "valid-test"]
    out["min_time_gaps_hours"] = {c: float(gaps[c].min()) for c in gapcols}
    out["all_gaps_gt_24h"] = bool((gaps[gapcols] > 24).all().all())

    # Independent recomputation of the gap from the timestamps (d02 only).
    import numpy as np
    rec = []
    for f, g in t.groupby("fold"):
        times = {r: np.sort(g.loc[g.role == r, "utc"].values)
                 for r in ("train", "valid", "test")}
        def gap(a, b):
            d = np.abs((times[a][:, None] - times[b][None, :]).astype("timedelta64[h]").astype(int))
            return int(d.min())
        rec.append({"fold": int(f), "train-valid": gap("train", "valid"),
                    "train-test": gap("train", "test"), "valid-test": gap("valid", "test")})
    out["min_gaps_recomputed"] = rec

    thr = pd.read_csv(D1 / "thresholds.csv")
    out["thresholds_rows"] = len(thr)
    out["threshold_columns"] = thr.columns.tolist()
    out["fold_threshold_summary"] = [
        {"fold": int(r.fold), "source": r.source, "n_valid_R": int(r.n_valid_R),
         "n_train_valid": int(r.n_train_valid), "threshold_deg": float(r.threshold_deg),
         "train_V100_median": float(r.train_V100_median)}
        for r in thr.itertuples()]

    norm = {}
    for f in range(1, 5):
        a = json.loads((D1 / f"folds/fold{f}/normalize_config.json").read_text())
        norm[str(f)] = {
            "fine_n": a["fine"]["myj"]["n_samples"],
            "coarse_n": a["coarse"]["myj"]["n_samples"],
        }
        log = (D1 / f"folds/fold{f}/stats.log").read_text()
        m = re.search(r"读取 fine (\d+) 帧, coarse (\d+) 小时", log)
        assert m, f
        assert int(m.group(1)) == norm[str(f)]["fine_n"], (f, "fine")
        assert int(m.group(2)) == norm[str(f)]["coarse_n"], (f, "coarse")
    out["normalization"] = norm

    old = json.loads(Path("/tmp/old_normalize_d01.json").read_text())
    diffs = {}
    for f in range(1, 5):
        a = json.loads((D1 / f"folds/fold{f}/normalize_config.json").read_text())
        for key in ("fine", "coarse"):
            x = np.array(a[key]["myj"]["sigma_uv_profile"])
            y = np.array(old[key]["myj"]["sigma_uv_profile"])
            diffs.setdefault(key, []).append(float(np.max(np.abs(x - y) / y)))
    out["normalization_changed_vs_old_528h_max_rel_sigma"] = diffs
    out["old_normalize_n"] = int(old["fine"]["myj"]["n_samples"])

    m = pd.read_csv(D1 / "matches_with_ids.csv")
    out["match_rows"] = len(m)
    out["matched_rows"] = int(m.matched.sum())
    out["matches_by_source"] = m.groupby("source").matched.agg(["size", "sum"]).to_dict("index")
    out["scope_rows"] = m.scope.value_counts().to_dict()

    # config boundary checks
    base = CONFIG.read_text()
    out["configs"] = []
    for f in range(1, 5):
        p = NEW_CFG / f"fold{f}" / f"config_wind_canvas_p4_27to1_reg_p10r2_fold{f}.yml"
        s = p.read_text()
        assert s.count(f"fold{f}/static") == 3, p
        out["configs"].append({
            "fold": f, "file": str(p.relative_to(ROOT)),
            "sha256": sha(p),
            "statics_dir": f"/data/users/tangziqing/sbr/phase10_round2/folds/fold{f}/static",
            "unique_stem": p.stem,
        })

    out["input_hashes"] = {
        "p3_arch_reg_checkpoint_sha256": "b3aaa701eee151db25a9c37960497374d783be8046660789e0344d7fd9b234d0",
        "p4_27to1_reg_checkpoint_sha256": "6279dc67299ae866214a97a1a96896e549f4ec927e20b532e7c78e8b989d2419",
        "statics_npz_sha256": "b00b865fc163260dff97fbc94e5abd5658848892cb69c73696ab189c38c602d3",
        "base_config_sha256": sha(CONFIG),
    }
    # local split and normalize hashes (record one row per fold)
    hashes = []
    for f in range(1, 5):
        for name in ("split.json", "normalize_config.json"):
            p = D1 / f"folds/fold{f}/{name}"
            hashes.append({"fold": f, "name": name, "sha256": sha(p), "bytes": p.stat().st_size})
    (D1 / "fold_file_hashes.csv").write_text(
        "fold,name,sha256,bytes\n" + "\n".join(
            f'{h["fold"]},{h["name"]},{h["sha256"]},{h["bytes"]}' for h in hashes) + "\n")
    out["fold_file_hashes_file"] = "fold_file_hashes.csv"

    # machine-readable shapes captured from server (actual .npz inspection, no target values used)
    out["array_shapes"] = {}
    for line in (D1 / "array_shapes.json").read_text().splitlines():
        if line.strip():
            name, payload = line.split(" ", 1)
            out["array_shapes"][name] = json.loads(payload)

    out["conclusion"] = {
        "pass": all(out[k] for k in ("all_fold_role_sums_744", "d01_d02_role_counts_identical",
                                     "test_sets_disjoint", "all_gaps_gt_24h")),
        "d1_long_training_started": False,
        "independent_months_found": 0,
    }
    (D1 / "dry_run_checks.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps(out["conclusion"], ensure_ascii=False))


if __name__ == "__main__":
    main()
