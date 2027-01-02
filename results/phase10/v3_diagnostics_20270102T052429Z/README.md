# Round 38 — V3 archived shear diagnostics

CPU-only, post-hoc re-analysis of the four frozen folds from round 3 and round 37.
Base commit: `23e9aa061d3f8172a9d1688c3abf557c37bd5d78`; no training, inference,
model update, or new data were used.

## Headline

- The all-period 30–500 m shear gain G rises from 15.499% to 19.546%
  (ΔG = +4.048 pp; RMSE relative to the old model −4.79%). The effect is
  concentrated near the surface: 70–500 m +1.681 pp, 100–500 m +1.101 pp,
  and 200–500 m only +0.172 pp.
- All four folds improve on the primary band (+4.747 / +4.710 / +4.979 /
  +2.378 pp). This is the same test set already seen in earlier rounds, so it
  is descriptive, not independent validation or a significance claim.
- The quantile grid uses thresholds 0/1/5%. At 0%, the “both wind endpoints
  and shear improve” share rises from 86.12% to 88.05%; 82 of 4704
  hour × level-pair cells leave the joint-improvement quadrant and 173 enter.
- The old→new shear-SSE drop decomposes into approximately 76.8%
  magnitude-difference and 23.2% direction-alignment. This is an algebraic
  identity on the archive, not a causal attribution.

## Files

| File | Content |
|---|---|
| `REPORT.md` | Full report (same as `docs/phase10/v3_diagnostics_report.md`) |
| `v3_shear_metrics.csv` | All scope × band and scope × pair metrics |
| `v3_quadrants.csv` | Four-quadrant counts/shares at thresholds 0/1/5% |
| `v3_quadrant_transitions.csv` | Old→new transition matrix |
| `v3_threshold_ties_neutral.csv` | Tie and neutral counts |
| `v3_shear_decomp_hourly.csv` | 4704 hourly shear-SSE decompositions |
| `v3_shear_decomp_summary.csv` | B0/old/new totals and closure |
| `v3_shear_decomp_bands.csv` | Decomposition by band and fold |
| `v3_summary.json`, `v3_checks.json` | Summary plus 21 automatic checks (all true) |
| `manifest.json` | SHA-256 manifest for this round |

The read-only inventory subagent summary is in
`docs/phase10/v3_data_inventory_subagent.md`. The round-38 section at the end of
`commands.sh` records the CPU reproduction commands.
