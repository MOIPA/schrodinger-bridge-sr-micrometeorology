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

# ---- Round 41: V3-B1 vertical-interpolation coefficient audit (CPU) -------
# Read-only.  Input roots point at the frozen round-3 diagnostic archive and
# the round-37 structural-v2 archive.  Output is a new sibling directory.
: "${V3_AGL_AUDIT_OUT:?set V3_AGL_AUDIT_OUT to a new output directory}"
: "${V3_AGL_AUDIT_STATICS:?set V3_AGL_AUDIT_STATICS to the four-fold statics root}"
: "${V3_AGL_AUDIT_WRF:?set V3_AGL_AUDIT_WRF to the d04 wrfout root}"
: "${V3_AGL_AUDIT_ROUND3:?set V3_AGL_AUDIT_ROUND3 to the frozen round-3 archive}"
: "${V3_AGL_AUDIT_V2:?set V3_AGL_AUDIT_V2 to the frozen round-37 archive}"

"$PYTHON" -m unittest tests.test_phase10_v3_agl_audit -q
"$PYTHON" scripts/outline/164_phase10_v3_agl_audit.py \
  --round3 "$V3_AGL_AUDIT_ROUND3" \
  --v2 "$V3_AGL_AUDIT_V2" \
  --statics-dir "$V3_AGL_AUDIT_STATICS" \
  --wrf-root "$V3_AGL_AUDIT_WRF" \
  --out "$V3_AGL_AUDIT_OUT"

# ---- Round 42: V3-B2 static/dynamic-height paired scoring ------------------
# GPU scoring of the selected original test batches; no training or weight
# update.  All inputs are supplied by environment variables (no server path in
# this file).  Outputs are aggregate per-hour SSE and summaries only.
: "${V3_HEIGHT_SCORE_OUT:?set V3_HEIGHT_SCORE_OUT to a new output directory}"
: "${V3_HEIGHT_SCORE_ROUND3:?set V3_HEIGHT_SCORE_ROUND3 to the frozen round-3 run root}"
: "${V3_HEIGHT_SCORE_V2:?set V3_HEIGHT_SCORE_V2 to the frozen round-37 run root}"
: "${V3_HEIGHT_SCORE_WRF:?set V3_HEIGHT_SCORE_WRF to the MYJ d04 wrfout root}"
: "${V3_HEIGHT_SCORE_A164:?set V3_HEIGHT_SCORE_A164 to the round-41 dynamic-height archive}"

"$PYTHON" -m unittest tests.test_phase10_v3_height_score -q
"$PYTHON" scripts/outline/165_phase10_v3_height_score.py \
  --round3-root "$V3_HEIGHT_SCORE_ROUND3" \
  --v2-root "$V3_HEIGHT_SCORE_V2" \
  --wrf-root "$V3_HEIGHT_SCORE_WRF" \
  --a164-dir "$V3_HEIGHT_SCORE_A164" \
  --out "$V3_HEIGHT_SCORE_OUT"

# ---- Round 43: V3-B3 full 672-hour static/dynamic-height paired scoring ----
# One GPU pass only; no training and no weight update.  All inputs are env vars.
: "${V3_HEIGHT_FULL_OUT:?set V3_HEIGHT_FULL_OUT to a new output directory}"
: "${V3_HEIGHT_FULL_ROUND3:?set V3_HEIGHT_FULL_ROUND3 to the frozen round-3 run root}"
: "${V3_HEIGHT_FULL_V2:?set V3_HEIGHT_FULL_V2 to the frozen round-37 run root}"
: "${V3_HEIGHT_FULL_WRF:?set V3_HEIGHT_FULL_WRF to the MYJ d04 wrfout root}"
: "${V3_HEIGHT_FULL_CACHE:?set V3_HEIGHT_FULL_CACHE to a new dynamic-height cache path}"
"$PYTHON" -m unittest tests.test_phase10_v3_height_full -q
"$PYTHON" scripts/outline/166_phase10_v3_height_full.py \
  --round3-root "$V3_HEIGHT_FULL_ROUND3" --v2-root "$V3_HEIGHT_FULL_V2" \
  --wrf-root "$V3_HEIGHT_FULL_WRF" --out "$V3_HEIGHT_FULL_OUT" \
  --dyn-cache "$V3_HEIGHT_FULL_CACHE" --task-start 2027-01-02T07:53:17Z \
  --budget-seconds 1800
# After a successful inference pass, CPU-only re-analysis from the saved CSVs:
# "$PYTHON" scripts/outline/166_phase10_v3_height_full.py ... --resume-csv

# ---- Round 44: V3-B4 fixed-partition (water / lowland / highland) diagnostics ----
# CPU analysis of frozen predictions; GPU forward only, no training.  Paths are
# supplied via environment variables (nothing private is stored here).
: "${V3_SPATIAL_OUT:?set V3_SPATIAL_OUT to a new output directory}"
: "${V3_SPATIAL_ROUND3:?set V3_SPATIAL_ROUND3 to the frozen round-3 root}"
: "${V3_SPATIAL_V2:?set V3_SPATIAL_V2 to the frozen round-37 root}"
: "${V3_SPATIAL_ROUND43:?set V3_SPATIAL_ROUND43 to the round-43 results dir}"
: "${V3_SPATIAL_STATICS:?set V3_SPATIAL_STATICS to fold1 statics.npz}"
: "${V3_SPATIAL_DYN:?set V3_SPATIAL_DYN to the round-43 dynamic AGL cache}"
"$PYTHON" -m unittest tests.test_phase10_v3_spatial -q
"$PYTHON" scripts/outline/167_phase10_v3_spatial.py \
  --round3-root "$V3_SPATIAL_ROUND3" --v2-root "$V3_SPATIAL_V2" \
  --round43-results "$V3_SPATIAL_ROUND43" --statics-npz "$V3_SPATIAL_STATICS" \
  --dyn-cache "$V3_SPATIAL_DYN" --out "$V3_SPATIAL_OUT" \
  --task-start 2027-01-02T08:20:55Z --budget-seconds 1800

# ---- Round 45: V3-C1 YSU/MYJ compatibility (read-only CPU) ----
: "${V3_YSU_MYJ_ROOT:?set to MYJ main-month wrfout dir}"
: "${V3_YSU_YSU_ROOT:?set to YSU main-month wrfout dir}"
: "${V3_YSU_FOLDS:?set to phase10_round2/folds root}"
: "${V3_YSU_XFER_STATIC:?set to xfer_ysu statics.npz}"
: "${V3_YSU_FREEZE:?set to v3_spatial_partition_freeze.json}"
: "${V3_YSU_COARSE:?set to prepare_npz_outline_coarse_d01}"
: "${V3_YSU_FINE:?set to prepare_npz_outline_fine}"
: "${V3_YSU_XFER_NORM:?set to xfer_ysu normalize_config.json}"
: "${V3_YSU_FOLD_NORM:?set to fold1 normalize_config.json}"
: "${V3_YSU_XFER_SPLIT:?set to xfer_ysu split.json}"
: "${V3_YSU_OUT:?set to a new output directory}"
"$PYTHON" -m unittest tests.test_phase10_v3_ysu_compat -q
"$PYTHON" scripts/outline/168_phase10_v3_ysu_compat.py \
  --myj-root "$V3_YSU_MYJ_ROOT" --ysu-root "$V3_YSU_YSU_ROOT" \
  --folds-root "$V3_YSU_FOLDS" --xfer-static "$V3_YSU_XFER_STATIC" \
  --freeze-json "$V3_YSU_FREEZE" --out "$V3_YSU_OUT" \
  --task-start 2027-01-02T08:38:33Z
"$PYTHON" scripts/outline/169_phase10_v3_ysu_cache_checks.py \
  --coarse-dir "$V3_YSU_COARSE" --fine-dir "$V3_YSU_FINE" \
  --xfer-normalize "$V3_YSU_XFER_NORM" --fold-normalize "$V3_YSU_FOLD_NORM" \
  --xfer-split "$V3_YSU_XFER_SPLIT" --folds-root "$V3_YSU_FOLDS" \
  --out "$V3_YSU_OUT"

# Round 47 YSU provenance audit (read-only CPU; see report for arguments)
# python scripts/outline/172_phase10_v3_ysu_provenance.py --round3-root <R3> --v2-root <V2> \
#   --transfer-out <round46/results/.../v3_ysu_transfer_20270102T085900Z> \
#   --ysu-root <YSU wrfout> --fine-cache <prepare_npz_outline_fine> --coarse-cache <prepare_npz_outline_coarse_d01> \
#   --segments-csv <round32 segments.csv> --out <new results dir>
# python -m unittest -q tests.test_phase10_v3_ysu_provenance

# Round 48 YSU boundary provenance fill (read-only CPU; 8 missing hours)
# python scripts/outline/173_phase10_v3_ysu_boundaries.py --times-csv <round46 times.csv> \
#   --prov-summary <round47 summary.json> --ysu-root <YSU wrfout> --fine-cache <...> \
#   --coarse-cache <...> --out <new results dir>
# python -m unittest -q tests.test_phase10_v3_ysu_boundaries
