# Round 40 — V3-04 B0 endpoint-source correction

CPU-only, local, post-hoc re-analysis of the same frozen 672 test hours used in
rounds 3, 37, 38 and 39. Base commit: `0d74fb8`. No server access, training,
inference, tuning, or new data.

## Headline

- Round 39 passed `acc_agl` (old-model endpoint SSE) into B0 while using
  `acc_sh_y0` for B0 shear. That pair was invalid. Round 40 uses `acc_y0` for
  B0 endpoints; all round-39 B0-derived values are withdrawn (old files are
  retained unchanged for audit).
- Corrected all-period 30–500 m B0: `vec_mse=3149.550981 s^-2`,
  `amplitude=168.752722 s^-2`, `alignment=2980.798260 s^-2`. B0 cosine range
  is now 0.223723–0.999304 (round-39 wrong range: −0.457827–0.998908).
- Old/new model columns and all qualification, transition and strict-category
  counts are exactly unchanged. At threshold 0 the common set is still 4,444;
  joint 4,015→4,138 and strict reversal 429→306.
- `*_vec_mse` / `*_amplitude` / `*_alignment` are accumulated **SSE** (unit
  s^-2), not per-point means. New `*_rms_lower/_rms_upper` and
  `*_per_point` columns give n-normalised values. See `v3_endpoint_schema.json`.
- 39 checks all true; 7 new tests + 11 prior tests pass. An independent
  recomputation from the raw `acc_y0`/`acc_sh_y0` arrays covers all 4,704 rows,
  77 scopes and 7 cosine summaries (maximum difference 4.55e−13; all pass).

## Files

| File | Content |
|---|---|
| `REPORT.md` | Full report (= `docs/phase10/v3_endpoint_fix_report.md`) |
| `v3_endpoint_hourly.csv` | 4,704 rows: corrected B0, old/new terms, normalised columns, row checks |
| `v3_endpoint_scopes.csv` | 77 scope×member rows (7 scopes × 11 members) |
| `v3_endpoint_common_qualification.csv` | endpoint qualification / common set / categories |
| `v3_endpoint_common_transitions.csv` | old→new common-set transition counts |
| `v3_endpoint_strict_categories.csv` | full-set joint / neutral / strict-reversal counts |
| `v3_endpoint_cos_summary.csv` | corrected B0 and unchanged old/new cosine ranges |
| `v3_endpoint_v2_denominator.csv` | V2 common denominator and RMSE reconciliation |
| `v3_endpoint_checks.json` | 39 automated checks (all true) |
| `v3_endpoint_fix_independent_checks.json` | independent recomputation from raw endpoint arrays |
| `v3_endpoint_summary.json` | definitions, corrected summary, round-40 correction block |
| `v3_endpoint_schema.json` | column units and SSE-vs-MSE clarification |
| `manifest.json` | SHA-256 manifest for this round |

Round 39 records are not modified. Its B0 endpoint decomposition, B0 cosine and
derived summaries are withdrawn; its old/new columns and qualification counts
remain valid. Reproduction commands are at the end of `commands.sh`.
