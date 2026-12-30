#!/usr/bin/env bash
# Phase 10 round 2 — D0 + D1 preflight (reproduction commands; no four-fold training).
# Run from the repository root on the GPU server. Paths below are those of this RUN.
set -euo pipefail
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export RUN="$PWD/results/phase10/round2_20261230T095638Z"
export PY=/opt/hpc/miniforge/envs/ml-2026.10/bin/python

# ---- D0: frozen inference, same 144 h test frames as round 1 ----
$PY tests/test_phase10_review.py > "$RUN/tests.log" 2>&1
$PY scripts/outline/131_phase10_support.py --out "$RUN/feasibility" \
  > "$RUN/feasibility.log" 2>&1
$PY scripts/outline/130_phase10_review.py --out "$RUN/before" \
  > "$RUN/before.log" 2>&1
/usr/bin/time -v $PY scripts/outline/84_ensemble_eval.py --mode reg \
  --tags p3_arch_reg,p4_27to1_reg --split test --device cuda:0 \
  --weights model --n_ensemble 1 --phase10_budget_dir "$RUN/b0" \
  --out_dir "$RUN/b0" > "$RUN/b0.log" 2>&1
$PY scripts/outline/130_phase10_review.py --out "$RUN/review" --b0-dir "$RUN/b0" \
  > "$RUN/review.log" 2>&1

# D0 single-frame shear independent reconstruction (two stamps × two tags).
$PY scripts/outline/84_ensemble_eval.py --mode reg --tags p3_arch_reg,p4_27to1_reg \
  --split test --device cuda:0 --weights model --n_ensemble 1 \
  --only_stamps 20200717T060000,20200731T060000 \
  --phase10_validate_dir "$RUN/validate_fields" --out_dir "$RUN/validate_eval" \
  > "$RUN/validate_eval.log" 2>&1

$PY scripts/outline/132_phase10_d0_validation.py --run "$RUN" \
  > "$RUN/validation.log" 2>&1

# ---- D1: per-fold splits, thresholds, matches, B1 (coarse weather only) ----
$PY scripts/outline/133_phase10_d1_preflight.py --run "$RUN" \
  > "$RUN/d1_preflight.log" 2>&1
$PY scripts/outline/134_phase10_d1_configs.py

# The split files were staged to the server as:
#   /data/users/tangziqing/sbr/phase10_round2/folds/fold{N}/static/split.json
# and the same static grids were copied beside them as statics.npz:
#   cp /data/users/tangziqing/sbr/prepare_npz_outline_static_d01/statics.npz \
#      /data/users/tangziqing/sbr/phase10_round2/folds/fold{N}/static/statics.npz
# The four derived ymls were copied to:
#   /data/users/tangziqing/sbr-phase10-round2/configs/深圳/phase10_round2/
# No old normalize_config.json was copied: each fold re-estimates on its train hours.
for N in 1 2 3 4; do
  $PY scripts/outline/40_stats.py \
    --fine_dir /data/users/tangziqing/sbr/prepare_npz_outline_fine \
    --coarse_dir /data/users/tangziqing/sbr/prepare_npz_outline_coarse_d01 \
    --static_dir /data/users/tangziqing/sbr/phase10_round2/folds/fold${N}/static \
    --schemes myj > /data/users/tangziqing/sbr/phase10_round2/folds/fold${N}/stats.log 2>&1
done

$PY scripts/outline/135_phase10_d1_dryrun_checks.py

# NOT RUN in this round: four-fold training / independent-month / E.
# $PY scripts/train_regression_model.py --config_path \
#   configs/深圳/phase10_round2/fold1/config_wind_canvas_p4_27to1_reg_p10r2_fold1.yml \
#   --device cuda:0
