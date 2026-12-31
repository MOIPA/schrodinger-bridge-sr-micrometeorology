#!/usr/bin/env bash
# Phase 10 B correction (B2): CPU-only reanalysis with WRF Mercator four-point
# weights and a common 28x28 mask. No training and no inference.
# Run from the repository root. Data paths are injected as environment
# variables and are intentionally not stored in this file.
set -euo pipefail

: "${PYTHON:=/opt/hpc/miniforge/envs/ml-2026.10/bin/python}"
: "${OUT:=results/phase10/les_reference_fix_20261231T165500Z}"
: "${B_RUN:?set B_RUN to the old B RUN}"
: "${ROUND3_RUN:?set ROUND3_RUN to the round-3 RUN}"
: "${FINE_DIR:?set FINE_DIR}"
: "${MAIN_WRF_DIR:?set MAIN_WRF_DIR}"
: "${PAIRED_WRF_DIR:?set PAIRED_WRF_DIR}"
: "${LES_DIR:?set LES_DIR}"
: "${MAIN_STATICS:?set MAIN_STATICS}"
: "${SIDE_STATICS:?set SIDE_STATICS}"
: "${COARSE_CACHE:?set COARSE_CACHE}"

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

# 147: geometry/time/height checks -> common mask -> hourly tables, wind
# and shear pools, 1% threshold counts, and old/new comparison.
"$PYTHON" scripts/outline/147_phase10_les_reference_fix.py \
  --run "$B_RUN" --fine-dir "$FINE_DIR" \
  --main-wrf-dir "$MAIN_WRF_DIR" --paired-wrf-dir "$PAIRED_WRF_DIR" \
  --les-dir "$LES_DIR" \
  --main-statics "$MAIN_STATICS" --side-statics "$SIDE_STATICS" \
  --coarse-cache "$COARSE_CACHE" \
  --out "$OUT" --old-ref-dir "$B_RUN/reference"

# 148: re-audit the 145 cosine labels with the frozen |a-b|<1e-8 criterion
# and check acc_sh / acc_sh_y0 without overwriting old files.
"$PYTHON" scripts/outline/148_phase10_les_reference_identity_shear.py \
  --b-run "$B_RUN" --round3-run "$ROUND3_RUN" \
  --identity-dir "$B_RUN/identity" --out "$OUT/identity_reaudit"

# README-only regression checks (no network, no field files).
"$PYTHON" -m pytest -q tests/test_phase10_les_reference_fix.py
