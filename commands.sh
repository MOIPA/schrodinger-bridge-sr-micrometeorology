#!/usr/bin/env bash
# Reproduce the Phase 10 mainline MYJ time-continuity audit. Input roots are
# supplied by the caller; no server path is stored in this repository.
set -euo pipefail

: "${WRF_ROOT:?set WRF_ROOT to the mainline wrfout directory (d01/d02/d04)}"
: "${SPLIT_ROOT:?set SPLIT_ROOT to the round-3 fold directory}"
: "${TC_OUT:?set TC_OUT to a new, absent output directory}"
: "${PYTHON:=python3}"

"$PYTHON" scripts/outline/150_phase10_time_continuity_audit.py \
  --wrf-dir "$WRF_ROOT" \
  --split-dir "$SPLIT_ROOT" \
  --out "$TC_OUT"

"$PYTHON" -m pytest -q tests/test_phase10_time_continuity_audit.py
