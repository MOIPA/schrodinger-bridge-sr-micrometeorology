#!/usr/bin/env bash
# Round 37 only: frozen round-3 code; paths differ from round 3 only in configs,
# tags, names and the new output directory. Run from the repository root.
set -euo pipefail
mode=${1:?choose check, train or eval}
run=${2:?supply a new run directory for check, then reuse the same directory}
py=${PYTHON:-python}
exp=ExperimentSchrodingerBridgeWindCanvas
cfg_root=configs/深圳/phase10_v2_shear_run
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
device=${DEVICE:-cuda:0}
test -f scripts/outline/156_phase10_v2_shear_run_check.py

check_frozen_hashes() {
    "$py" - <<'PY'
import hashlib, json
from pathlib import Path
m = json.loads(Path("docs/phase10/v2_shear_run_freeze.json").read_text())
for r in m["files"]:
    p = Path(r["path"])
    if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != r["sha256"]:
        raise SystemExit("frozen file differs: " + str(p))
PY
}

if [[ "$mode" == check ]]; then
    mkdir "$run"
    check_frozen_hashes
    printf '%s\n' "${FROZEN_COMMIT:?set FROZEN_COMMIT to the frozen commit SHA}" | tee "$run/code.txt"
    "$py" -m unittest tests.test_phase10_v2_shear_loss -q
    "$py" scripts/outline/156_phase10_v2_shear_run_check.py --out "$run/loaders.json"
    exit 0
fi
[[ "$mode" == train || "$mode" == eval ]] || exit 2
test -s "$run/loaders.json"
check_frozen_hashes
[[ ${FROZEN_COMMIT:-$(cat "$run/code.txt")} == $(cat "$run/code.txt") ]] || { echo 'Frozen commit env changed after check'; exit 1; }

if [[ "$mode" == train ]]; then
    "$py" scripts/outline/156_phase10_v2_shear_run_check.py --out "$run/loaders_train.json"
    cmp "$run/loaders.json" "$run/loaders_train.json"
elif [[ "$mode" == eval ]]; then
    test -s "$run/checkpoints.sha256"
    sha256sum --check "$run/checkpoints.sha256"
fi

for f in 1 2 3 4; do
    tag=p4_v2shear27to1_fold$f
    stem=config_wind_canvas_$tag
    cfg="$cfg_root/phase4/$stem.yml"
    weights="data/DL_result/$exp/$stem"
    dest="$run/fold$f"
    if [[ "$mode" == train ]]; then
        [[ ! -e "$weights" ]] || { echo "Refusing automatic resume: $weights"; exit 1; }
        mkdir "$dest"
        /usr/bin/time -v "$py" scripts/train_regression_model.py \
            --experiment_name "$exp" --config_path "$cfg" --device "$device" \
            2>&1 | tee "$dest/train.log"
        grep -q 'Train end:' "$dest/train.log"
        test -s "$weights/checkpoint.pth"
        cp "$weights/model_loss_history.csv" "$dest/"
        "$py" - "$dest/model_loss_history.csv" "$weights/checkpoint.pth" <<'PY'
import sys
import torch
import numpy as np
import pandas as pd
a = pd.read_csv(sys.argv[1])
ck = torch.load(sys.argv[2], map_location="cpu", weights_only=True)
if not (0 < len(a) <= 150 and np.isfinite(a[["train", "valid"]]).all().all()):
    raise ValueError("Invalid loss curve")
if not (int(ck["epoch"]) == int(a.valid.idxmin()) + 1 and
        np.isclose(ck["best_loss"], a.valid.min(), atol=1e-10, rtol=1e-7)):
    raise ValueError("Checkpoint is not the best validation epoch")
PY
        sha256sum "$weights/checkpoint.pth" >> "$run/training.sha256"
    else
        mkdir "$dest/test"
        /usr/bin/time -v "$py" scripts/outline/84_ensemble_eval.py --mode reg \
            --tags "$tag" --cfg_root "$cfg_root" --split test --device "$device" \
            --weights model --n_ensemble 1 --phase10_budget_dir "$dest/test" \
            --out_dir "$dest/test" 2>&1 | tee "$dest/eval.log"
        "$py" - "$dest/test" "$tag" "$f" <<'PY'
import json
import sys
from pathlib import Path
import numpy as np
out, tag, fold = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
ts = json.loads(Path(f"results/phase10/round2_20261230T095638Z/d1/folds/fold{fold}/split.json").read_text())["hours"]["test"]
if len(ts) != 168:
    raise ValueError(fold)
with np.load(out / f"{tag}_perhour.npz", allow_pickle=False) as z:
    np.testing.assert_array_equal(z["hours"], ts)
    for k in ("acc_sh", "acc_sh_y0", "acc_agl", "acc_y0"):
        np.testing.assert_array_equal(z[k][:, :, 0, 0], 11880)
        if not np.isfinite(z[k][:, :, 0, 1]).all():
            raise ValueError(k)
PY
    fi
done
if [[ "$mode" == train ]]; then
    cp "$run/training.sha256" "$run/checkpoints.sha256"
fi
