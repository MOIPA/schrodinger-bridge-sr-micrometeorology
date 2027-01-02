#!/usr/bin/env bash
# Reproduce the round-36 repair checks for the Phase 10 v2 shear auxiliary loss.
# Caller supplies all input roots; no server path is stored here.
set -euo pipefail

: "${SBR_DATA_ROOT:?set SBR_DATA_ROOT to the root containing DL_data/ and fold statics}"
: "${V2_SHEAR_OUT:?set V2_SHEAR_OUT to a new or reusable output directory}"
: "${V2_SHEAR_FIX_CONTROL_OUT:?set V2_SHEAR_FIX_CONTROL_OUT}"
: "${V2_SHEAR_FIX_GPU_OUT:?set V2_SHEAR_FIX_GPU_OUT to a JSON output path}"
: "${PYTHON:=python3}"

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
"$PYTHON" -m unittest tests.test_phase10_v2_shear_loss -q
"$PYTHON" scripts/outline/153_phase10_v2_shear_cpu_check.py \
  --data-root "$SBR_DATA_ROOT" \
  --out-dir "$V2_SHEAR_OUT" \
  --random-crop-seeds 0,1,2
"$PYTHON" scripts/outline/154_phase10_v2_shear_control.py \
  --data-root "$SBR_DATA_ROOT" \
  --out-dir "$V2_SHEAR_FIX_CONTROL_OUT" \
  --n-batches 3

# GPU smoke is optional and should only run on an idle, authorised GPU.
# It never calls optimizer.step() and is meant to be wrapped by e.g.
# `timeout 300s`.  It uses one GPU (CUDA_VISIBLE_DEVICES=0).
if [[ "${RUN_GPU_SMOKE:-0}" == "1" ]]; then
  timeout 300s "$PYTHON" scripts/outline/155_phase10_v2_shear_gpu_smoke.py \
    --data-root "$SBR_DATA_ROOT" \
    --out "$V2_SHEAR_FIX_GPU_OUT" \
    --device cuda:0 --use-amp
fi

# ---- Round 37: frozen v2-shear auxiliary-loss four-fold run ---------------
# Run from the repository root with an empty/new output directory.
# The original run used commit 541c5db as FROZEN_COMMIT.  Data paths are
# supplied by the execution environment and are deliberately not stored here.
: "${V2_SHEAR_RUN_OUT:?set V2_SHEAR_RUN_OUT to a new run directory}"
: "${FROZEN_COMMIT:=541c5db22e88990ca40096634ea29b340b5b1b5a}"
: "${PYTHON:=python3}"
: "${DEVICE:=cuda:0}"

"$PYTHON" -m unittest tests.test_phase10_v2_shear_loss -q
bash scripts/outline/157_phase10_v2_shear_run.sh check "$V2_SHEAR_RUN_OUT"
bash scripts/outline/157_phase10_v2_shear_run.sh train "$V2_SHEAR_RUN_OUT"
bash scripts/outline/157_phase10_v2_shear_run.sh eval "$V2_SHEAR_RUN_OUT"
"$PYTHON" scripts/outline/159_phase10_v2_shear_run_report.py \
  --run "$V2_SHEAR_RUN_OUT"

# ---- Round 38: archived V3 shear diagnostics (CPU, read-only) ------------
# No training, inference, or model updates.  The output directory is a new
# sibling of the frozen round-3 and round-37 result directories.
: "${V3_DIAG_OUT:?set V3_DIAG_OUT to a new output directory}"

"$PYTHON" -m unittest tests.test_phase10_v3_diagnostics -q
"$PYTHON" scripts/outline/161_phase10_v3_diagnostics.py --out "$V3_DIAG_OUT"

# ---- Round 39: V3-04 endpoint-error decomposition (CPU, read-only) --------
# No training, inference, or model updates.  The two input runs are frozen.
: "${V3_ENDPOINT_OUT:?set V3_ENDPOINT_OUT to a new output directory}"

"$PYTHON" -m unittest tests.test_phase10_v3_endpoint -q
"$PYTHON" scripts/outline/162_phase10_v3_endpoint.py --out "$V3_ENDPOINT_OUT"

# ---- Round 40: correct B0 endpoint source (CPU, read-only) ---------------
# The inputs are the frozen round-3 and round-37 archives; round-39 outputs
# stay untouched.  Output goes to a new sibling directory.
: "${V3_ENDPOINT_FIX_OUT:?set V3_ENDPOINT_FIX_OUT to a new output directory}"

"$PYTHON" -m unittest tests.test_phase10_v3_endpoint tests.test_phase10_v3_endpoint_fix -q
"$PYTHON" scripts/outline/163_phase10_v3_endpoint_fix.py --out "$V3_ENDPOINT_FIX_OUT"
