# Round 42 — V3-B2 static vs dynamic height, fixed 12-hour paired scoring

Read-only GPU scoring (allowed for this round), no training and no weight
updates.  One forward pass per selected original batch gives a **shared**
native-grid prediction; it is scored twice with the archived static AGL table
and the round-41 dynamic (PH+PHB derived) table.  Methods: B0 (original y0
interpolation), R3 (round-3 regression model), V2 (round-37 shear-auxiliary
model).  Twelve UTC hours: 2020-07-04/11/18/25/30/31 at 00 and 12 UTC,
i.e. fold1/2/3/4/4/4.  Only complete original test batches containing the
selected hour were used (`batch_size=2`); the companion +1 h was not scored.
No retraining, no test-time adaptation, no changed historical run.

## Headline

- **500 m wind gets worse under dynamic height for both models**:
  R3 RMSE +0.020109 m s-1 (relative +2.2281%), V2 +0.018070 m s-1 (+1.9546%) (static table → dynamic table).
- **300–500 m shear gets slightly better**: R3 −6.038e-5 s-1 (relative −1.2701%), V2 −5.958e-5 s-1 (−1.2414%)
  (RMSE difference); this is a very small change.
- Relative to R3, V2 improves 7-pair adjacent shear by 4.40% (static) or
  4.83% (dynamic), but the 500 m wind is 2.44%/2.17% worse, and the
  300–500 m shear pair is 0.96%/0.99% worse.  The shear gain is concentrated
  in the low pairs, including the coupled 30–50 and 50–70 m pairs.
- Static-table SSE exactly reproduces the archived perhour SSE (max abs diff
  0.0).  Every score has n=11880 and there are no zero denominators,
  `idx=-1`, or non-finite fields.  Dynamic indexing changes the 500 m
  bracket; the lower layers keep their bracket.
- Limits: 12 fixed (non-random) hours, fold4 over-represented (6/12), no
  independent observation, no significance test, and no retraining under the
  dynamic table.  This is a paired scoring sensitivity experiment, not a
  reanalysis or a causal claim.

See `REPORT.md` for the complete methods, table, per-fold results and
limitations.  `v3_height_score_checks.json` contains the machine checks.
All paths for inputs are supplied by environment variables in `commands.sh`
and are not stored in the repository.

Elapsed GPU time: final reported run 44.47 s; four successful driver runs
(the first three revealed/fixed driver-side aggregation-only issues) total
188.3 s (3.1 min), below the 30 min budget.  No optimizer step, no gradient,
no weight file was written.
