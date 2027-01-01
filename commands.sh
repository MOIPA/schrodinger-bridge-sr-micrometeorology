#!/usr/bin/env bash
# Reproduce the Phase 10 v2 single vertical-shear auxiliary-loss CPU check.
# Caller supplies all input roots; no server path is stored here.
set -euo pipefail

: "${SBR_DATA_ROOT:?set SBR_DATA_ROOT to the root containing DL_data/ and fold statics}"
: "${V2_SHEAR_OUT:?set V2_SHEAR_OUT to a new or reusable output directory}"
: "${PYTHON:=python3}"

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
"$PYTHON" -m unittest tests.test_phase10_v2_shear_loss -q
"$PYTHON" scripts/outline/153_phase10_v2_shear_cpu_check.py \
  --data-root "$SBR_DATA_ROOT" \
  --out-dir "$V2_SHEAR_OUT" \
  --random-crop-seeds 0,1,2
