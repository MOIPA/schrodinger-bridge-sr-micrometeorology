#!/usr/bin/env bash
# Reproduce the Phase 10 B2 read-only mask audit.  Input roots are supplied by
# the caller; no server path is stored in this repository.
set -euo pipefail

: "${MAIN_WRF_DIR:?set MAIN_WRF_DIR to the main d04 wrfout directory}"
: "${PAIRED_WRF_DIR:?set PAIRED_WRF_DIR to the paired d04 wrfout directory}"
: "${LES_DIR:?set LES_DIR to the LES d01 wrfout directory}"
: "${B_RUN:?set B_RUN to the old B2 result directory}"
: "${FINE_DIR:?set FINE_DIR to the cached fine fields directory}"
: "${COARSE_CACHE:?set COARSE_CACHE to the cached coarse fields directory}"
: "${AUDIT_OUT:?set AUDIT_OUT to a new, empty or absent output directory}"
: "${PYTHON:=python3}"

"$PYTHON" scripts/outline/149_phase10_les_mask_audit.py \
  --main-wrf-dir "$MAIN_WRF_DIR" \
  --paired-wrf-dir "$PAIRED_WRF_DIR" \
  --les-dir "$LES_DIR" \
  --b-run "$B_RUN" \
  --fine-dir "$FINE_DIR" \
  --coarse-cache "$COARSE_CACHE" \
  --out "$AUDIT_OUT"

"$PYTHON" -m pytest -q tests/test_phase10_les_mask_audit.py
