#!/usr/bin/env bash
# Phase 10 round 3 — 27→1 km, seed 78269, four day-blocked folds.
# Run from the repository root.  No credentials or server paths are stored here.
set -euo pipefail

RUN=${RUN:-results/phase10/round3_20261231T115816Z}
PYTHON=${PYTHON:-/opt/hpc/miniforge/envs/ml-2026.10/bin/python}
DEVICE=${DEVICE:-cuda:0}
export PYTHON DEVICE

# --- on the server ---------------------------------------------------------
# check logs the frozen commit and the four fold readers; train does all four
# folds; eval is run only after all four checkpoints exist.
bash scripts/outline/138_phase10_d1.sh check "$RUN"
bash scripts/outline/138_phase10_d1.sh train "$RUN"
test "$(wc -l < "$RUN/checkpoints.sha256")" -eq 4
bash scripts/outline/138_phase10_d1.sh eval "$RUN"

# Direct shear check: first UTC test hour of every fold, inner product of the
# two error fields against the accumulator-derived value.  Server only.
bash scripts/outline/141_phase10_round3_diag.sh "$RUN"

# --- after the aggregated run directory is available locally ----------------
"$PYTHON" scripts/outline/139_phase10_round3_results.py --run "$RUN"
"$PYTHON" scripts/outline/140_phase10_round3_direct_shear.py --run "$RUN"
"$PYTHON" scripts/outline/142_phase10_round3_figures.py
"$PYTHON" scripts/outline/143_phase10_round3_package.py --run "$RUN"

# 138 runs the four-fold check/train/eval entry point (the freeze-commit was
# b013e4425bc71116303a141bf9f7ec07a67829c4).  We do NOT upload train.log,
# eval.log, checkpoints/weights, static grids, or any per-grid truth frames.
