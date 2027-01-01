# Round-36 old/new loader equivalence

Generated 2027-01-01 UTC by
`scripts/outline/154_phase10_v2_shear_control.py`.

It compares fold 1–4 train dataset items from two independently built
datasets (`return_agl_tables=False/True`) and, for fold 1, three shuffled
DataLoader batches.  The common tensors x/y/y0/rho are equal; the only new
keys are the four AGL tables and `v2_shear_uv_valid`.  CPU only; no model,
no test split.

- `v2_shear_fix_control_items.csv`: 8 item comparisons (4 folds × 2 seeds).
- `v2_shear_fix_control_order.csv`: 3 batch-order equality checks.
- `v2_shear_fix_control_checks.json`: aggregate result.
