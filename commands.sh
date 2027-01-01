#!/usr/bin/env bash
# Reproduce the Phase 10 nesting / feedback / physics metadata audit.
# Input roots are supplied by the caller; no server path is stored here.
set -euo pipefail

: "${MAIN_ROOT:?set MAIN_ROOT to the mainline MYJ wrfout directory}"
: "${AUX_ROOT:?set AUX_ROOT to the B2 les_20200730 directory}"
: "${TC_DIR:?set TC_DIR to the time_continuity output directory (reused periods)}"
: "${NEST_OUT:?set NEST_OUT to a new, absent output directory}"
: "${NAMELIST_DIR:=${AUX_ROOT}}"
: "${PYTHON:=python3}"

"$PYTHON" scripts/outline/151_phase10_nesting_metadata_audit.py \
  --main-root "$MAIN_ROOT" \
  --aux-root "$AUX_ROOT" \
  --time-dir "$TC_DIR" \
  --namelist-dir "$NAMELIST_DIR" \
  --out "$NEST_OUT"

"$PYTHON" -m unittest -q tests.test_phase10_nesting_metadata_audit
