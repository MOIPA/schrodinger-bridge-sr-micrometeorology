#!/usr/bin/env python3
"""Validate the round-3 aggregate outputs and write validation_summary.json + manifest.json."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def rel(p: Path) -> str:
    return str(p.resolve().relative_to(ROOT))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/phase10/round3_20261231T115816Z")
    args = ap.parse_args()
    run = (ROOT / args.run).resolve()
    res = run / "results"

    fm = pd.read_csv(res / "fold_metrics.csv")
    f = fm[fm.scope == "fold"].sort_values("fold").reset_index(drop=True)
    d = fm[fm.scope == "day"].sort_values(["fold", "utc_date"]).reset_index(drop=True)
    hourly = pd.read_csv(res / "hourly_metrics.csv")
    turn = pd.read_csv(res / "turn.csv")
    turn_d02 = turn[turn.label_source == "d02_myj"]
    tsum = pd.read_csv(res / "turn_summary.csv")
    ps = pd.read_csv(res / "pairs_summary.csv")
    shear = pd.read_csv(res / "shear.csv")
    i5 = pd.read_csv(res / "interior5_metrics.csv")
    tm = pd.read_csv(res / "tenm_metrics.csv")
    pc = pd.read_csv(res / "profile_shear_check.csv")

    checks = []

    def ck(name, ok, **kw):
        checks.append(dict(name=name, pass_=bool(ok), **kw))
        if not ok:
            raise AssertionError(name)

    ck("fold_metrics 4 fold rows", len(f) == 4 and f.fold.tolist() == [1, 2, 3, 4])
    ck("fold_metrics 28 day rows", len(d) == 28 and (d.n_hours == 24).all())
    ck("each fold n_hours=168", (f.n_hours == 168).all())
    ck("n_obs = 11880 * 8 * n_hours", int((f.n_obs == f.n_hours * 11880 * 8).sum()) == 4)
    ck("fold G positive", (f.G_pct > 0).all(),
       min=float(f.G_pct.min()), max=float(f.G_pct.max()), mean=float(f.G_pct.mean()))
    ck("28 day G positive", (d.G_pct > 0).all(),
       min=float(d.G_pct.min()), max=float(d.G_pct.max()))
    ck("28 day D_spatial positive", (d.D_spatial > 0).all(),
       min=float(d.D_spatial.min()))
    ck("decomposition closure 1", ((f.D_uniform + f.D_spatial) - f.D).abs().max() < 1e-8)
    ck("decomposition closure 2", ((f.D_speed + f.D_turning) - f.D).abs().max() < 1e-8)
    ck("hourly_metrics 672 rows", len(hourly) == 672)
    ck("turn n_valid and n_high totals", int(turn_d02.n_valid.sum()) == 633 and int(turn_d02.n_high_turn.sum()) == 154,
       n_valid=int(turn_d02.n_valid.sum()), n_high=int(turn_d02.n_high_turn.sum()))
    ck("turn_summary has 3 rows", len(tsum) == 3)
    ck("pairs_summary has 5 subsets", len(ps) == 5)
    ck("shear has 340 rows", len(shear) == 340)
    ck("interior5 32 rows / tenm 4 rows", len(i5) == 32 and len(tm) == 4)
    ck("profile_shear_check 56 rows", len(pc) == 56)

    closures = []
    for k in range(1, 5):
        p = run / f"fold{k}" / "test"
        q = next(p.glob("budget_checks_*.json"))
        j = json.loads(q.read_text())
        closures.extend(j["max_abs_closure"].values())
        ck(f"fold{k} budget_checks counts", j["n_hours"] == 168 and j["n_budget_rows"] == 1344)
    ck("all closure max < 1e-12", max(closures) < 1e-12, max_abs_closure=max(closures))

    sc = json.loads((res / "shear_checks.json").read_text())
    ck("shear direct check passed", sc.get("passed") is True,
       n_cases=sc.get("n_cases"), max_abs_diff=sc.get("max_abs_diff"), tolerance_abs=sc.get("tolerance_abs"))
    notes = json.loads((res / "round3_results_notes.json").read_text())
    ck("profile shear check", notes["profile_shear_check_max_rel_diff"] < 1e-12,
       max_rel_diff=notes["profile_shear_check_max_rel_diff"])

    out = dict(
        run=args.run,
        checks=[{k: v for k, v in c.items() if k != "pass_"} | {"pass": c["pass_"]} for c in checks],
        overall_pass=all(c["pass_"] for c in checks),
        generated_utc=datetime.now(timezone.utc).isoformat(),
    )
    (run / "validation_summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")

    # ---- explicit public file list (aggregate files only) ----------------
    top = [
        "REPORT.md", "commands.sh", "training_summary.csv", "validation_summary.json",
        "code.txt", "checkpoints.sha256", "training.sha256",
        "resources_before_train.txt", "loaders.json", "loaders_train.json",
    ]
    files = [run / x for x in top]
    for pat in [
        "results/*.csv", "results/*.json", "figures/*",
        "fold*/model_loss_history.csv", "fold*/test/*.csv",
        "fold*/test/*.json", "fold*/test/*.npz",
    ]:
        files.extend(sorted(run.glob(pat)))
    for x in [
        "scripts/outline/139_phase10_round3_results.py",
        "scripts/outline/140_phase10_round3_direct_shear.py",
        "scripts/outline/141_phase10_round3_diag.sh",
        "scripts/outline/142_phase10_round3_figures.py",
        "scripts/outline/143_phase10_round3_package.py",
        "docs/phase10/round3_freeze.md",
    ]:
        files.append(ROOT / x)
    files = sorted({p.resolve() for p in files if p.is_file()})
    # never allow raw truth frames or logs
    for p in files:
        assert "/directcheck/diag/" not in str(p) and p.suffix != ".log", p

    branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=ROOT, text=True).strip()
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    manifest = dict(
        task="phase10 round3: 27->1 km seed 78269 four-fold internal validation",
        branch=branch,
        head_at_manifest=head,
        base_commit="c5c855d6e099084cc1d09a44468226f591a69bba",
        freeze_commit=(run / "code.txt").read_text().strip(),
        run_relative=args.run,
        generated_utc=datetime.now(timezone.utc).isoformat(),
        n_files=len(files),
        manifest_self_excluded=True,
        files=[dict(path=rel(p), bytes=p.stat().st_size, sha256=sha256(p)) for p in files],
        excluded=["fold*/directcheck/diag/*.npz", "*.log", "weights", "raw WRF fields", "static grids"],
    )
    (run / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"validation checks: {len(checks)}/{len(checks)} pass; manifest: {len(files)} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
