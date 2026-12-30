#!/usr/bin/env bash
# Phase 10 first-round reproduction (A, B, C only; D/E intentionally absent).
# No credentials, no remote hostnames. Run inside the server-side repo checkout,
# or adapt REPO to the local checkout after the data are mounted.
set -euo pipefail

REPO="${REPO:-/data/users/tangziqing/sbr-phase10}"
RUN="${RUN:-$REPO/results/phase10/20261230T070756Z}"
PY="${PY:-/opt/hpc/miniforge/envs/ml-2026.10/bin/python}"

cd "$REPO"
mkdir -p "$RUN"
git rev-parse HEAD | tee "$RUN/commit.txt"

# A: window audit (121); CPU. Also re-run the numeric unit test.
"$PY" scripts/outline/121_window_audit.py --out "$RUN/A" | tee "$RUN/A.log"

# B: 30--500 m, 8 common AGL levels.  mode=reg, deterministic, n_ensemble=1.
# Main seed 78269 (two spans); the two "s2" tags are the 78270 check.
"$PY" scripts/outline/84_ensemble_eval.py --mode reg \
  --tags p3_arch_reg,p4_27to1_reg --split test --device cuda:0 \
  --weights model --n_ensemble 1 \
  --phase10_budget_dir "$RUN/B/main" --out_dir "$RUN/B/main" \
  | tee "$RUN/B/main.log"
"$PY" scripts/outline/84_ensemble_eval.py --mode reg \
  --tags p3_arch_reg_s2,p4_27to1_reg_s2 --split test --device cuda:0 \
  --weights model --n_ensemble 1 \
  --phase10_budget_dir "$RUN/B/main_s2" --out_dir "$RUN/B/main_s2" \
  | tee "$RUN/B/main_s2.log"

# B1: mean per-level model error from the 528-h train segment (not test).
"$PY" scripts/outline/84_ensemble_eval.py --mode reg \
  --tags p3_arch_reg,p4_27to1_reg --split train --device cuda:0 \
  --weights model --n_ensemble 1 \
  --out_dir "$RUN/B1/train" --phase10_budget_dir "$RUN/B1/train" \
  | tee "$RUN/B1/train/train.log"

# B2 (mass-weighted geometric interpolation), B3 (10 m log profile), shear,
# zero and the tidy B tables.  The run number is fixed in 125--129.
"$PY" scripts/outline/124_phase10_baselines.py --out "$RUN"
"$PY" scripts/outline/125_phase10_tables.py

# C1: weather labels, pre-registered threshold and the contrast.
"$PY" scripts/outline/126_phase10_weather.py --out "$RUN"
"$PY" scripts/outline/127_phase10_contrasts.py

# Bundle tables, checks and the three figures (same sources, no re-drawing by hand).
"$PY" scripts/outline/128_phase10_bundle.py
"$PY" scripts/outline/129_phase10_figures.py

# Deliverables in $RUN: REPORT.md, manifest.json, checks.csv, commands.sh;
# figures fig1_weather_reward.png, fig2_error_budget.png, fig3_height_reference.png.
# D/E are NOT called by this script.  For a future independent month, first
# freeze the protocol in freeze.md, then run 121 and the B/C entries above
# against the new run directory.
