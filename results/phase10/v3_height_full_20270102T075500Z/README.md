# Round 43 — V3-B3 full 672-hour static vs dynamic height paired scoring

Read-only scoring with fixed checkpoints (R3 and V2) and fixed predictions; no
training, no optimizer step, no weight update.  All 672 test hours of the
round-3 split are scored twice with the archived static AGL table and the
round-41 dynamic (PH+PHB) table, so this removes the 12-hour selection limit
of round 42.  B0, R3 and V2 are all re-interpolated with the same table within
each comparison.

## Headline

- 500 m wind is **worse** with the dynamic table: R3 0.902610 -> 0.913057
  m s-1 (+1.157%), V2 0.909289 -> 0.919680 (+1.143%).  All four folds have
  positive changes for both models.
- 300-500 m shear is **better**: R3 0.004742 -> 0.004638 s-1 (-2.191%),
  V2 0.004726 -> 0.004630 (-2.041%); all four folds negative.
- The 7 adjacent pairs over 30-500 m improve: R3 -3.556%, V2 -3.915%.
- Wind over all 8 levels is slightly worse (+0.645% / +0.648%) and direct
  30-70 m shear is almost unchanged (+0.0138% / +0.0135%).  The answer is not
  "dynamic heights are uniformly better".
- Across folds, 500 m wind change is 0.476/0.881/1.330/1.688% (R3) and
  0.528/1.144/0.892/1.715% (V2); 300-500 m shear is -3.668/-1.972/-2.163/
  -1.274% (R3) and -3.554/-2.110/-1.891/-1.022% (V2).
- 500 m lower-bound index changes from 9 (static) to 8 (dynamic) in all 672
  hours; the 30/50/70 m bracketing levels stay the same.  No `idx=-1`, no
  missing/masked/default-fill values, weight-sum error is 0, and all 46
  checks are true.

## Verification and boundaries

- All 672 test hours (4 x 168; 11,880 valid mass points per level), 7 adjacent
  shear pairs and 8 wind heights.  `v3_height_full_checks.json` has 46 true
  booleans.
- The 12 hours of round 42 are reproduced exactly (max abs RMSE difference 0
  for wind, shear and direct 30-70 m); the whole-month static-table scores
  reproduce the round-3 archive to 6.7e-16 (wind) and 1.0e-16 (shear).
- One successful GPU inference pass produced 672 calls; its last progress
  line is at 362 s (includes CPU preflight).  Later fixes re-used CSV and did
  not re-run models.  `v3_height_full_meta.json` was overwritten by those
  CPU-only `--resume-csv` runs (elapsed ~19.5 s, peak GPU allocation 0); use
  `v3_height_full_runtime.json` for the de-identified timing statement.
- Limit: this is a post-hoc paired scoring sensitivity on the same test
  month, not a reanalysis, not a new validation set, and has no confidence
  interval/significance test.  Dynamic heights are project-built from WRF
  PH+PHB/HGT, not independent observations.  See `REPORT.md` for all scopes,
  qualification/reversal counts and limits.
- `v3_height_full_summary.csv` and `effects.csv` contain no duplicate
  scope/metric rows.

## Files

`v3_height_full_hourly_wind.csv`, `v3_height_full_hourly_shear.csv`,
`v3_height_full_direct30-70.csv` (all 672h), `v3_height_full_effects.csv`
(7 scopes x 17 metrics), `v3_height_full_qualification*.csv`,
`v3_height_full_geometry.csv`, `v3_height_full_static_archive_check.csv`,
`v3_height_full_summary.csv`, `v3_height_full_checks.json`,
`v3_height_full_freeze.json`, `v3_height_full_runtime.json`, `REPORT.md`.
The raw driver log is not published because it contains machine paths.
