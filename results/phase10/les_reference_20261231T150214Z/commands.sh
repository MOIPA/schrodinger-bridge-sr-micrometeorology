#!/usr/bin/env bash
# Phase 10 B: same model, alternate simulated reference (25 h, fold 4).
# Run from the repository root with the frozen environment.
set -euo pipefail

: "${PYTHON:=/opt/hpc/miniforge/envs/ml-2026.10/bin/python}"
: "${DEVICE:=cuda:0}"
: "${RUN:=results/phase10/les_reference_20261231T150214Z}"
: "${OLD_RUN:=results/phase10/round3_20261231T115816Z}"

# Read-only data directories (set these before running; not committed):
#   FINE_DIR   : fine-grid f_myj npz files for the fourth-fold test hours
#   SIDE_STATIC: sidequest 0730 statics.npz
#   SIDE_COARSE: sidequest c_lesmyj npz directory
#   LES_DIR    : 0730 les_100m-myj wrfout directory
#   MAIN_STATICS: fourth-fold statics.npz
: "${FINE_DIR:?set FINE_DIR}"
: "${SIDE_STATIC:?set SIDE_STATIC}"
: "${SIDE_COARSE:?set SIDE_COARSE}"
: "${LES_DIR:?set LES_DIR}"
: "${MAIN_STATICS:?set MAIN_STATICS}"

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

# 1. Controlled inference (folds 1-3: first 2-hour batch only; fold 4: full 168 h).
for f in 1 2 3 4; do
  dest="$RUN/fold$f"
  mkdir -p "$dest"
  args=()
  if [ "$f" != 4 ]; then args+=(--max_frames 2); fi
  "$PYTHON" scripts/outline/84_ensemble_eval.py \
    --mode reg --tags "p4_27to1_reg_p10r2_fold$f" --split test \
    --device "$DEVICE" --weights model --n_ensemble 1 \
    --out_dir "$dest" --phase10_validate_dir "$dest/diag" "${args[@]}"
done

# 2. Identity / numerical audit (frozen thresholds; no loosening).
"$PYTHON" scripts/outline/145_phase10_les_reference_identity.py \
  --old-run "$OLD_RUN" --new-run "$RUN" --out "$RUN/identity"

# 3. Reference substitution and G/count tables.
"$PYTHON" scripts/outline/146_phase10_les_reference_compare.py \
  --run "$RUN" --fine-dir "$FINE_DIR" \
  --side-static "$SIDE_STATIC" --side-coarse "$SIDE_COARSE" --les-dir "$LES_DIR" \
  --main-statics "$MAIN_STATICS" --out "$RUN/reference"
