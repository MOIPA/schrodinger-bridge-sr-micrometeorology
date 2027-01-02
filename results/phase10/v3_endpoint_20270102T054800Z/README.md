# Round 39 — V3-04 endpoint-error decomposition

CPU-only, post-hoc re-analysis of the same frozen 672 test hours used in rounds
3, 37 and 38. Base commit: `ab19e86`; no training, inference, model update, or
new data were used.

## Headline

- Endpoint-error amplitude/alignment decomposition is distinct from the round-38
  shear-vector magnitude split. For all 30–500 m and 672 h, old−new SSE
  `Q/amplitude/alignment = 210.295222 / −4.177209 / 214.472431` s⁻². The
  alignment term accounts for the bulk of the decline while the amplitude term
  is slightly worse.
- The amplitude term is negative in three of four folds (positive only fold3);
  the last-two-day 70–500 m values are all negative. This is a descriptive
  algebraic decomposition, not an independent validation or a mechanism claim.
- At a 0% MSE threshold, 4,444 hour×pair cells are in the common endpoint-
  improvement set; the old joint→strict-reversal count falls 482→312 overall
  and 429→306 inside the common set. The ambiguous round-38 `wind_only` label
  is split into shear-neutral and strict-reversal cells.
- V2's common denominators/n_obs reconcile exactly (max RMSE difference
  2.22e−16); no 10–30 m pair is used.

## Files

| File | Content |
|---|---|
| `REPORT.md` | Full report (same as `docs/phase10/v3_endpoint_report.md`) |
| `v3_endpoint_hourly.csv` | 4,704 hour × level-pair endpoint terms and cosines |
| `v3_endpoint_scopes.csv` | 7 scopes × 11 members (4 bands + 7 pairs) |
| `v3_endpoint_common_qualification.csv` | endpoint qualification / common set / categories |
| `v3_endpoint_common_transitions.csv` | old→new common-set transition counts |
| `v3_endpoint_strict_categories.csv` | full-set joint / neutral / strict-reversal counts |
| `v3_endpoint_cos_summary.csv` | ranges, zero denominators, out-of-range, closure |
| `v3_endpoint_v2_denominator.csv` | V2 common denominator and RMSE reconciliation |
| `v3_endpoint_checks.json`, `v3_endpoint_summary.json` | 33 checks (all true) plus summary |
| `manifest.json` | SHA-256 manifest for this round |

The round-39 block at the end of `commands.sh` records the CPU reproduction
commands. All outputs are aggregate tables; no raw model fields are included.
