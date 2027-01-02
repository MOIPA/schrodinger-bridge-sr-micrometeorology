# Round 44 V3-B4 fixed-partition spatial diagnostics

This directory is the machine-readable deliverable for the fixed-partition,
same-prediction diagnostic. Main files: `v3_spatial_summary.csv` (2100 rows),
`v3_spatial_effects.csv` (700 rows), and the three hourly SSE tables. The
authoritative description is `REPORT.md` in this directory.

The partition thresholds were fixed before scored comparisons: water =
`water_fine >= 0.5`; land is split at its own `hgt_fine` median 45.9559440612793 m.
These `water_fine` / `hgt_fine` fields are project-built static derivatives, not
data supplied by the advisor. The dynamic AGL table is a post-hoc scoring table;
it was not used for training or model selection.

`v3_spatial_checks.json` has 106 true boolean checks. `v3_spatial_meta.json` records
672 forward calls, zero weight updates, elapsed 84.33 s, budget 1800 s. The 43
denominator correction is in the report (§4): 7,939,813 / 63,866,880 = 12.4318%.
