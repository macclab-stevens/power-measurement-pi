protocol_commit 58d64e524279359f3f97f787b9f9abdea850008f plan docs/superpowers/plans/2026-12-03-r7-ingest.md

v7 label vocabulary (Ruling 52): the known phase labels here are `qc.R7_KNOWN`, which extends R6's by the run-time mission phases `mission:<i>:<kind>` and the end-of-run marker `done` (a harness event that run.py writes in every cell; a trace sample falls inside its interval in 1 of 254 v7 cells by coincidence). R6's own QC, tables and frozen outputs do not use the extension.

# QC report

254 cells; included 254, primary 254, excluded 0. Rules are applied by `analytics/qc.py` with the bounds below (`analytics/config.toml`, `[qc]`). Per-cell values: `qc_cells.csv`.

## Bounds

- `q1_ctx_frac_flag` = 0.03
- `q2_max_residual_ms` = 1.0
- `q3_slip_frac_flag` = 0.01
- `q5_pv_rel_flag` = 0.02
- `q6_sample_ratio_lo` = 0.98
- `q6_sample_ratio_hi` = 1.02

## Rule counts (cells triggering each rule)

Q1flag, Q3flag, Q4unparsed, Q5flag only annotate. Q2 and Q6 exclude (`include` False). Q4 keeps the cell but it is not `primary`.

|  | v7 | all |
|---|---|---|
| Q1flag | 0 | 0 |
| Q2 | 0 | 0 |
| Q3flag | 46 | 46 |
| Q4 | 0 | 0 |
| Q4unparsed | 0 | 0 |
| Q5flag | 0 | 0 |
| Q6 | 0 | 0 |
| include | 254 | 254 |
| primary | 254 | 254 |
| cells | 254 | 254 |

## Excluded cells (Q2 or Q6)

None.

## Q4 cells (kept, not primary): 0

None.

## Distribution of the QC measures

Finite values only; `n` counts them.

|  | n | min | p50 | p95 | max |
|---|---|---|---|---|---|
| max_residual_ms | 254 | 0.0887097 | 0.159237 | 0.254478 | 0.650008 |
| slip_scored_frac | 228 | 0 | 0 | 0.0497407 | 0.264301 |
| ctx_read_frac_scored | 228 | 0 | 0.0106365 | 0.0132785 | 0.0167305 |
| pv_median_rel | 254 | 0 | 0 | 0 | 0 |
| sample_ratio | 254 | 0.998813 | 0.999987 | 1.00009 | 1.00499 |

## Phase labels in the traces

31 distinct raw labels in 14 families. Outside the known vocabulary: none.

| label | cells | distinct raw labels |
|---|---|---|
| baseline_A | 254 | 1 |
| baseline_B | 254 | 1 |
| decode | 128 | 1 |
| done | 1 | 1 |
| first:* | 254 | 3 |
| forward | 100 | 1 |
| idle | 254 | 1 |
| load_weights | 254 | 1 |
| mission:* | 26 | 16 |
| prefill | 128 | 1 |
| serve | 226 | 1 |
| sync:end | 254 | 1 |
| sync:start | 254 | 1 |
| warmup | 254 | 1 |
