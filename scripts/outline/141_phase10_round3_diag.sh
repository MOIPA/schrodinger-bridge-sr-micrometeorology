#!/usr/bin/env bash
# Server only, after the full four-fold eval has completed.
# Dump the first UTC test hour per fold and run the direct inner-product check.
set -euo pipefail
run=${1:?supply the round3 RUN directory}
py=${PYTHON:-python}
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
for f in 1 2 3 4; do
  tag=p4_27to1_reg_p10r2_fold$f
  stamp=$("$py" - "$f" <<'PY'
import sys, pandas as pd
f=int(sys.argv[1])
h=pd.read_csv('results/phase10/round2_20261230T095638Z/d1/fold_hours.csv',parse_dates=['utc'])
s=h[(h.fold==f)&(h.source=='d02_myj')&(h.role=='test')].utc.min()
print(s.strftime('%Y%m%dT%H%M%S'))
PY
)
  dest="$run/fold$f/directcheck"
  mkdir -p "$dest/diag"
  "$py" scripts/outline/84_ensemble_eval.py --mode reg --tags "$tag" \
      --split test --device cuda:0 --weights model --n_ensemble 1 \
      --only_stamps "$stamp" --phase10_validate_dir "$dest/diag" \
      --out_dir "$dest"
done
"$py" scripts/outline/140_phase10_round3_direct_shear.py --run "$run"
