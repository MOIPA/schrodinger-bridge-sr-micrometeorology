#!/usr/bin/env bash
# Server only. Each phase requires a separate explicit invocation from the repo root.
set -euo pipefail
mode=${1:?choose check, train or eval}
run=${2:?supply a new run directory for check, then reuse the same directory}
py=${PYTHON:-python}
exp=ExperimentSchrodingerBridgeWindCanvas
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
device=${DEVICE:-cuda:0}
test -f scripts/outline/137_phase10_server_check.py
if [[ "$mode" == check ]]; then
    mkdir "$run"
    git rev-parse HEAD > "$run/code.txt"
    "$py" tests/test_phase10_round2.py
    "$py" scripts/outline/137_phase10_server_check.py --out "$run/loaders.json"
    exit 0
fi
[[ "$mode" == train || "$mode" == eval ]] || exit 2
test -s "$run/loaders.json"
[[ $(git rev-parse HEAD) == "$(cat "$run/code.txt")" ]] || { echo 'Code changed after check'; exit 1; }
if [[ "$mode" == train ]]; then
    # Recheck all four folds including stale result directories before allocating GPU time.
    "$py" scripts/outline/137_phase10_server_check.py --out "$run/loaders_train.json"
    cmp "$run/loaders.json" "$run/loaders_train.json"
else
    test -s "$run/checkpoints.sha256"
    sha256sum --check "$run/checkpoints.sha256"
fi
for f in 1 2 3 4; do
    tag=p4_27to1_reg_p10r2_fold$f
    stem=config_wind_canvas_$tag
    cfg="configs/深圳/phase10_round2/fold$f/$stem.yml"
    weights="data/DL_result/$exp/$stem"
    dest="$run/fold$f"
    if [[ "$mode" == train ]]; then
        [[ ! -e "$weights" ]] || { echo "Refusing automatic resume: $weights"; exit 1; }
        mkdir "$dest"
        /usr/bin/time -v "$py" scripts/train_regression_model.py --experiment_name "$exp" \
            --config_path "$cfg" --device "$device" 2>&1 | tee "$dest/train.log"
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
if not (0 < len(a) <= 150 and np.isfinite(a[["train","valid"]]).all().all()):
    raise ValueError("Invalid loss curve")
if not (int(ck["epoch"]) == int(a.valid.idxmin())+1 and
        np.isclose(ck["best_loss"],a.valid.min(),atol=1e-10,rtol=1e-7)):
    raise ValueError("Checkpoint is not the best validation epoch")
PY
        sha256sum "$weights/checkpoint.pth" >> "$run/training.sha256"
    else
        mkdir "$dest/test"
        /usr/bin/time -v "$py" scripts/outline/84_ensemble_eval.py --mode reg --tags "$tag" \
            --split test --device "$device" --weights model --n_ensemble 1 \
            --phase10_budget_dir "$dest/test" --out_dir "$dest/test" 2>&1 | tee "$dest/eval.log"
        "$py" - "$dest/test" "$tag" "$f" <<'PY'
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
out,tag,fold=Path(sys.argv[1]),sys.argv[2],sys.argv[3]
d1=Path("results/phase10/round2_20261230T095638Z/d1")
ts=json.loads((d1/f"folds/fold{fold}/split.json").read_text())["hours"]["test"]
if len(ts)!=168:
    raise ValueError(fold)
with np.load(out/f"{tag}_perhour.npz", allow_pickle=False) as z:
    np.testing.assert_array_equal(z["hours"],ts)
    for k in ("acc_sh","acc_sh_y0","acc_agl","acc_y0"):
        np.testing.assert_array_equal(z[k][:, :, 0, 0],11880)
        if not np.isfinite(z[k][:,:,0,1]).all():
            raise ValueError(k)
for prefix,n in [("budget_hourly",11880),("budget_interior5",9790)]:
    b=pd.read_csv(out/f"{prefix}_{tag}.csv").sort_values(["utc","agl_m"])
    np.testing.assert_array_equal(b.utc,np.repeat(ts,8))
    np.testing.assert_array_equal(b.agl_m,np.tile([30,50,70,100,150,200,300,500],168))
    for k,v in [("km",27),("seed",78269),("n",n)]:
        np.testing.assert_array_equal(b[k],v)
    np.testing.assert_allclose(b.saved_total,b.saved_spatial+b.saved_uniform,atol=1e-9)
PY
    fi
done
if [[ "$mode" == train ]]; then
    cp "$run/training.sha256" "$run/checkpoints.sha256"
fi
