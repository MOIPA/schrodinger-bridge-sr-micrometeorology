# Round-36 CPU fixed-crop / random-crop rerun

Generated 2027-01-01 UTC from the repaired V2 shear auxiliary loss.
This is the round-35 `153_phase10_v2_shear_cpu_check.py` rerun; the four
fixed-crop rows plus the 12 random crops are bit-identical to the round-35
result files.  Prediction is the zero-residual baseline `y0` (not a model);
CPU only, no training and no test split.

- `v2_shear_cpu_samples.csv`: 4 fold fixed crops.
- `v2_shear_cpu_pairs.csv`: 28 fold×pair rows.
- `v2_shear_cpu_crop_consistency.csv`: 12 random-crop checks.
- `v2_shear_cpu_checks.json`: aggregate assertions.
