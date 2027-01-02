#!/bin/sh
# Run from the round-46 worktree (data/DL_data points to the common dataset root).
python -u scripts/outline/170_phase10_v3_ysu_transfer.py \
  --myj-root .../meso_202007_myj --ysu-root .../meso_202007_ysu \
  --round3-root .../sbr-phase10-round3 --v2-root .../sbr/phase10_v2_shear_run \
  --folds-root .../sbr/phase10_round2/folds \
  --out results/phase10/v3_ysu_transfer_20270102T085900Z
python scripts/outline/171_phase10_v3_ysu_transfer_qualification.py \
  --out results/phase10/v3_ysu_transfer_20270102T085900Z
python -m unittest tests.test_phase10_v3_ysu_transfer -q
