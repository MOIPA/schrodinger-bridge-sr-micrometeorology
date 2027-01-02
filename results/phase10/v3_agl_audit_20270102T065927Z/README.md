# Round 41 — V3-B1 vertical-interpolation coefficient audit

CPU-only, read-only audit of the frozen 672-hour test set (four day-blocked
folds, 168 h each). It reconstructs the static AGL tables used by the old and
auxiliary models, compares adjacent-height gradient weights, probes the
`idx=-1` (below-first-mass-level) branch with a synthetic log-z profile, and
reconstructs dynamic mass-level heights at 12 requested times from the
original MYJ d04 fields. The operator and every historical run are unchanged.
No training, inference, GPU, or new prediction was used.

## Headline

- 30–50 m and 50–70 m gradient coefficient vectors share source layers 0 and 1
  in all 11,880 columns and are positively proportional: max normalised L2
  residual 1.49e−16, ratio median 1.5181806 versus analytic
  ln(50/30)/ln(70/50)=1.5181806050. The other adjacent pairs are not
  one-dimensional.
- The eight actual 30–500 m targets have no `idx=-1` rows; `idx=-2` occurs only
  for the 10 m anchor. The suspicious weight direction in the `idx=-1` branch
  is therefore a **latent** issue, not an activated one (synthetic z0=50 m,
  h=30 m: returned 2.8134 instead of ln 30=3.4012).
- Static heights come from the same four-fold `statics.npz` (identical file
  SHA-256), built from PHB only (not PH); evaluation uses its first 23 mass
  levels. At the 12 requested 00/12 UTC times, dynamically reconstructed
  heights from PH+PHB are higher by 34.22–40.87 m on average. Only the 500 m
  bracket changes (static idx=9 → dynamic idx=8, 12/12 times); 30–300 m
  indices do not change, but their weights change. The 30–70 m ratio still
  holds in every time. These dynamic heights were **not** used by the models.
- All 27 automated checks pass; 12 new unit tests pass.

## Files

| File | Content |
|---|---|
| `REPORT.md` | Full report (identical to `docs/phase10/v3_agl_audit_report.md`) |
| `v3_agl_heights.csv` | 11 target heights: index, weight range, source support, valid counts |
| `v3_agl_by_fold.csv` | 4 folds × 11 heights valid-count summary (168 h per fold) |
| `v3_agl_pairs.csv` | 7 adjacent-pair norms (30–500 m) |
| `v3_agl_gradient_comparisons.csv` | 6 adjacent-gradient comparisons, residual quantiles, theory ratio |
| `v3_agl_synthetic_logz.json` | z0=50 m synthetic log-z `idx=-1` probe (`.csv` copy also present) |
| `v3_agl_dynamic_times.csv` | 12 times: XTIME, dates, missing/mask flags, index changes, ratio applicability |
| `v3_agl_dynamic_heights.csv` | 12 × 8 heights: static/dynamic idx, weights, height changes |
| `v3_agl_dynamic_levels.csv` | 12 × 23 native-level static/dynamic height comparison |
| `v3_agl_checks.json` | 27 automated checks, all true |
| `v3_agl_audit_summary.json` | Definitions, key aggregate values, checks block |
| `manifest.json` | SHA-256 manifest for every committed file of this round |

## Reproduction

Environment variables and the exact command are at the end of `commands.sh`.
The four relevant inputs are frozen: round-3 archives, round-37 auxiliary
archive, the four-fold static `statics.npz` files, and the main MYJ d04
wrfout root. No raw fields, per-grid weights, configs, logs or credentials are
stored here.

The static AGL fields and the 10 m anchor are **project-built** quantities,
not supplied by the thesis advisor. The 12-time PH/PHB dynamic heights are an
independent diagnostic reconstruction, also project-built, and are not the
table used by the models.
