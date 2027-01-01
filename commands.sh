#!/usr/bin/env bash
# Reproduce the Phase 10 v2 `weather_hourly` PBLH/HFX source-chain audit.
# All input roots are supplied by the caller; no server path is stored here.
set -euo pipefail

: "${WRF_ROOT:?set WRF_ROOT to the mainline MYJ wrfout directory}"
: "${ARCHIVE_DIR:?set ARCHIVE_DIR to the weather_hourly archive directory}"
: "${FOLD_TABLE:?set FOLD_TABLE to the round-2 test-fold CSV}"
: "${COARSE_D01:?set COARSE_D01 to the d01 coarse c_*.npz directory}"
: "${COARSE_D02:?set COARSE_D02 to the d02 coarse c_*.npz directory}"
: "${STATIC_D01:?set STATIC_D01 to the d01 statics.npz}"
: "${STATIC_D02:?set STATIC_D02 to the d02 statics.npz}"
: "${V2_PBL_OUT:?set V2_PBL_OUT to a new, absent output directory}"
: "${PYTHON:=python3}"

"$PYTHON" scripts/outline/152_phase10_v2_pbl_source_audit.py \
  --wrf-root "$WRF_ROOT" \
  --archive-dir "$ARCHIVE_DIR" \
  --fold-table "$FOLD_TABLE" \
  --coarse-d01 "$COARSE_D01" \
  --coarse-d02 "$COARSE_D02" \
  --static-d01 "$STATIC_D01" \
  --static-d02 "$STATIC_D02" \
  --out "$V2_PBL_OUT"

"$PYTHON" -m unittest -q tests.test_phase10_v2_pbl_source_audit
