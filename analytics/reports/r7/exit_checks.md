protocol_commit 58d64e524279359f3f97f787b9f9abdea850008f plan docs/superpowers/plans/2026-12-03-r7-ingest.md

# R7 ingest exit summary (protocol P3, P4, P5)

pins OK (check_pins() OK: the four v7 files and host/r7_exclusions.json match the pinned sha256); `peripheral_power.csv` equals a fresh recomputation by `peripheral.build_table` (Ruling 65 drift guard).

- R7 Mode A table sha256 `de51917289dd37049f6ea7c64be3cbf47902a3562e933712a0ac0f352a27281a` (`mode_a_configs_r7.csv`, as the runlog and phase3_exit.md carry it)
- `lm_model.json` sha256 `54926f52e71efbaebfdfaf9acbb83294cac9c6b9989749b590ce6c41cb2619bf`
- `peripheral_power.csv` sha256 `07b46b08d2d087fa393491a005f6ce2f044d694556cebaa71eafbd5fb664dad0`

## Criteria

Copied from `phase3_exit.csv`, `phase4_exit.csv` and `phase5_exit.csv` (statuses are never recomputed here). A criterion is met when its unrounded value is <= its bound; a criterion that cannot be computed is not evaluable and counts as not met.

| ID | Phase | Criterion | Statistic | Value | Bound | Status | n | Evidence |
|---|---|---|---|---|---|---|---|---|
| P3-a | 3 | int8 energy, S-LOMO | MdAPE AUTO_R6 | 15.2574 % | 10.0 % | not met | 36 | P3-a (protocol P3 Metrics); run 1 8472e701d4aa4c398fa03270d6163a87; AUTO_R6 on the int8 rows of run 1; n 36 (expected 36); worst row mbv3l\|torchvision:mobilenet_v3_large_int8s\|int8\|224\|1\|4\|2400\|nov2026\|hooks=off |
| P3-b | 3 | ViT power worst, S-LOMO | MaxAPE M4Physics | 13.8481 % | 8.0 % | not met | 28 | P3-b (protocol P3 Metrics); run 2 e3c798173fb94955918ac5bd4379dae7; M4Physics on the ViT set rows of run 2; n 28 (expected 28); worst row vitb16\|vitb16\|fp32\|384\|1\|4\|2400\|nov2026\|hooks=off |
| P4-a | 4 | decode per token, leave-one-LM-out | MdAPE max(ms, mJ per token) L1 | 12.4573 % | 10.0 % | not met | 50 | P4-a (protocol P4 Metrics); lm_lomo.csv variant L1; decode ms per token 12.4573 %, mJ per token 10.6387 %; both must be <= 10.0 % |
| P4-b | 4 | prefill per token, leave-one-LM-out | MdAPE max(ms, mJ per token) L1 | 6.1097 % | 15.0 % | met | 50 | P4-b (protocol P4 Metrics); lm_lomo.csv variant L1; prefill ms per token 6.1097 %, mJ per token 4.9725 %; both must be <= 15.0 % |
| P4-c | 4 | calibrated (repeat-latency surrogate) LLM energy per token | MdAPE max(decode, prefill) L1 | 3.2295 % | 5.0 % | met | 100 | P4-c (protocol P4 Metrics); lm_calibrated.csv; calibrated (repeat-latency surrogate); decode 1.4248 %, prefill 3.2295 %; each must be <= 5.0 %; 100 pairs per phase; 0 configuration(s) with fewer than two cells not evaluable |
| P5-a | 5 | camera and radio steady power reproducible across repeats | worst-unit (max - min) / mean of the two repeats' steady power | 2.2057 % | 3.0 % | met | 10 | P5-a (protocol P5 Metric); peripheral_cells.csv, peripheral_power.csv; worst unit radio idle 0 Mbit/s @ 2400 MHz; 10 of 10 units reproducible |
| P5-b | 5 | one mission-3 profile uses both camera and radio | deferred |  |  | deferred | 0 | P5-b (protocol P5); mission 3 (Phase 7) |

## Consequences of a miss

- P3-a not met: the R6 bundle stays the quote model; int8 stays refused (Ruling 34); the number goes to the Phase 7 freeze decision, which is the user's; no model iteration on these rows here
- P3-b not met: the R6 bundle (AUTO_R6, fp32 only) stays the quote model and Ruling 34 keeps refusing int8 and fp16; the number and the worst rows go to the Phase 7 freeze decision, which is the user's; no model iteration on these rows here
- P4-a not met: blind LLM quotes stay refused (Ruling 33), whatever the result; the number goes to the Phase 7 freeze decision; confirming blind LLM quotes is the LLM holdout's job (Phase 7)

## Feature notes

The R7 table's `params`, `log_params` and `weight_bytes` are whole-model counts (Ruling 55 with 55b and 55c) and its int8 share is on whole-model MACs (Ruling S6/9). `phase3_exit.md` has the section "Feature notes" that states both; read P3-a and P3-b with it.

## Exploratory outputs

Each is labelled exploratory, never in a fit or a gated statistic.
- `lm_exploratory.csv` (exploratory): Phase 4: the 21 kept hot-class r7lm cells (Ruling 43), the Ruling 47 / 48 side-by-sides, the probe cell and the bf16 configurations; none enters a fit or a statistic
- `duty_check.csv` (exploratory): Phase 5: the six r7p duty cells priced with the mission-predict defaults and compared with their measured energy (Ruling 30: sequential duty cycles, one repeat each)
- `peripheral_cells.csv, column rel_range_dynamic` (exploratory): Phase 5: the dynamic-power spread (P - baseline_W): a few tenths of a watt, so its relative spread is large

## Open items

- LM timing runs: no LM `timing.py` records exist, so P4-c is a surrogate (calibrated (repeat-latency surrogate)); the offset between LM timing runs and trace latency is unmeasured.
- P5-b (one mission-3 profile uses both camera and radio) is deferred to Phase 7, mission 3.
