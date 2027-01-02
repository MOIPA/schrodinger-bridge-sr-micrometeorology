# V3-C1 YSU compatibility audit outputs

Read-only CPU audit, 2027-01-02. Start-to-finish within the 30 min budget.
Authoritative narrative: `docs/phase10/v3_ysu_compat_report.md`.
- `v3_ysu_checks.json`: 147 Boolean checks (all true) for schemas, masks, inventory and sampled heights.
- `v3_ysu_inventory.csv`: full month file counts by scheme/domain.
- `v3_ysu_hour_inventory.csv`: 672-hour fold/test inventory.
- `v3_ysu_variables_config.json`: variable-set and actual-physics-attribute differences.
- `v3_ysu_coordinate_checks.csv`: sampled XLAT/XLONG versus statics and YSU-vs-MYJ.
- `v3_ysu_dynamic_samples.csv`: 20 times × 2 schemes × 8 heights dynamic-height index audit.
- `v3_ysu_cache_checks.json`, `v3_ysu_cache_samples.csv`: old-cache / coszen / split checks.
- `v3_ysu_manifest.json`: SHA-256 and sizes for output files.

This is a diagnostic audit only: no training, no inference, no GPUs; no old RUN modified.
