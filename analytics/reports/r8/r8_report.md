prereg_commit 8529abced68cea05044164388493d86e3a865a07 plan docs/superpowers/plans/2026-12-06-r8-implementation.md

**Protocol deviation:** Collection was expedited at the user's request (recorded 2026-12-07T16:43:28.816234+00:00). The frozen models, predictions, thresholds and scoring code were preserved. P7-2 timing separation was not met for affected rows. The numerical gate results below do not establish compliance with the original 24-hour timing-separation protocol. See `schedule_deviation.json` and the score files' `p7_2_status` columns.

**User acceptance: BATTERY_READY_LLM accepted** (recorded 2026-12-08T03:33:32.211959+00:00). Explicit user acceptance of the R8 LLM result despite the G-band width miss. Original frozen score passed: false. The original gate table below is retained. See `user_acceptance.json`.

# R8 final report

Predictions frozen at tag `r8-frozen` (commit 53a5ada50f3cd8c2fed2d2e16b4b8ed5601c6911), margin M = 0.25; holdout 2 is scored once by `lockbox7.py score` and `lmhold2.py score`, the flags by `cli.py battery-ready --round r8`.

## 1. Exit outcomes and rules

Margin M = 0.25 (frozen manifest); tag `r8-frozen`, predictions frozen at 2026-12-07 13:41:15 UTC.

| criterion | statistic | value (%) | bound (%) | n | status | fallback or note |
|---|---|---|---|---|---|---|
| P3-b | nested S-LOMO mean_P_W max APE (vit, swin, maxvit) | 9.38 | 8.00 | 52 | not met | fallback: vit_supported = false (ViT families stay capped at wide) |
| P3-a_cal | nested S-LOMO mean_P_W max APE (int8-static, int8-dynamic) | 8.94 | 8.00 | 53 | not met | fallback: int8_cal_enabled = false (timed int8 quotes refused) |
| P3-a | min(MdAPE(M1Ridge_a1_E2E), MdAPE(M4L_x_nested_RQP)) on int8 | 17.95 | 10.00 | 53 | not met | fallback: int8_blind_enabled = false (blind int8 refused) |
| P4-a | nested LOMO max(decode_ms MdAPE, decode_mJ MdAPE) | 4.12 | 10.00 | 75 | met | fallback: llm_blind_candidate = false (blind LLM refused) |
| P4-b | nested LOMO max(prefill_ms MdAPE, prefill_mJ MdAPE) | 4.12 | 15.00 | 75 | met | fallback: llm_blind_candidate = false (blind LLM refused) |
| P4-c | MdAPE max(decode, prefill) over cell pairs | 1.81 | 5.00 | 150 | met | calibrated (repeat-latency surrogate); fallback: llm_calibrated_enabled = false (calibrated generate phases refused) |
| S-seen | nested LOCO LOO conformal coverage (K = multi-config models) | 93.91 | 90.00 | 27 | met | fallback: seen_band = max (conformal level 1.0, widens only; C1) |
| S-peak | 100 * empirical peak coverage at PEAK_Q = 0.975 | 96.16 | 94.00 | 1589 | met | fallback: peak_q = 0.985 (one refit and one recheck; miss recorded) |
| S-soak | leave-one-long-run-out max /pred - truth/ / truth (%) | 6.04 | 3.00 | 3 | not met | fallback: soak_enabled = false (D3 = B: > 1800 s tiered wide) |

**Frozen rules (`rules.json`)**

| rule | value |
|---|---|
| capped_families | ["vit", "swin", "maxvit"] |
| fp16_enabled | False |
| int8_blind_enabled | False |
| int8_cal_enabled | False |
| llm_blind_candidate | True |
| llm_calibrated_enabled | True |
| margin | 0.25 |
| peak_q | 0.975 |
| schema | r8-rules-1 |
| seen_band | conformal |
| soak_enabled | False |
| statuses | {"P3-a": "not met", "P3-a_cal": "not met", "P3-b": "not met", "P4-a": "met", "P4-b": "met", "P4-c": "met", "S-peak": "met", "S-seen": "met", "S-soak": "not met"} |
| train_precisions | ["fp32"] |
| vit_supported | False |


## 2. Composition measured

| source | role | block | cells |
|---|---|---|---|
| r8a | training | Block 1a (vision fill) | 48 |
| r8lm | training | Block 1b (LM stems) | 26 |
| r8soak | training | Block 1c (soak cells) | 2 |
| r8p | training | Block 1d (peripheral fill) | 10 |
| lockbox7 | holdout 2 | holdout 2: vision configurations | 48 |
| mission4 | holdout 2 | holdout 2: missions | 15 |
| lmhold2 | holdout 2 | holdout 2: LLM configurations | 29 |

Excluded cells (`host/r8_exclusions.json`, optional): none.


## 3. Gate table

| flag | gate | result | value and threshold |
|---|---|---|---|
| BATTERY_READY_CALIBRATED | G-cal | met | worst 6.6 % vs <= 12.50 % (n 20); P7-2 status of the rows: not met 30 |
| BATTERY_READY_CALIBRATED | G-band | met | coverage 83 % (>= 80 %), median half-width 6.5 % (<= 8.3 %) (n 18); P7-2 status of the rows: not met 18 |
| BATTERY_READY_CALIBRATED | G-peak | met | coverage 97 % (>= 90 %) (n 58); P7-2 status of the rows: not met 58 |
| BATTERY_READY_CORE | G-blind | met | worst 17.1 % vs <= 25.00 % (n 10); P7-2 status of the rows: not applicable 10 |
| BATTERY_READY_CORE | G-band | not met | coverage 100 % (>= 80 %), median half-width 12.0 % (<= 8.3 %) (n 9); P7-2 status of the rows: not applicable 9 |
| BATTERY_READY_CORE | G-peak | not met | coverage 69 % (>= 90 %) (n 29); P7-2 status of the rows: not applicable 29 |
| BATTERY_READY_VIT | G-blind | not evaluable | not evaluable: no gated spec blind-supported rows of group vit |
| BATTERY_READY_VIT | G-band | not evaluable | not evaluable: no gated spec blind-supported rows of group vit |
| BATTERY_READY_VIT | G-peak | not evaluable | not evaluable: no gated spec blind-supported rows of group vit |
| BATTERY_READY_LLM | G-blind | met | worst 9.7 % vs <= 25.00 % (n 10); P7-2 status of the rows: not applicable 20 |
| BATTERY_READY_LLM | G-band | not met | coverage 100 % (>= 80 %), median half-width 8.4 % (<= 8.3 %) (n 9); P7-2 status of the rows: not applicable 9 |
| BATTERY_READY_LLM | G-peak | met | coverage 100 % (>= 90 %) (n 29); P7-2 status of the rows: not applicable 29 |

- BATTERY_READY_CALIBRATED: **true**
- BATTERY_READY_CORE: **false**
- BATTERY_READY_VIT: **false**
- BATTERY_READY_LLM: **false**

Score sets present: lmhold2, lockbox7. Margin M = 0.25.


## 4. Refusals and what they avoided

| kind | reason | rows | median ape of the unrestricted prediction (%) | max ape of the unrestricted prediction (%) |
|---|---|---|---|---|
| energy | blind int8 is disabled (P3-a not met) | 4 | 57.3 | 86.1 |
| energy | calibrated int8 is disabled (P3-a_cal not met) | 4 | 3.5 | 4.4 |


## 5. Calibrated vs blind per family

| quote | group | family | configurations | median ape (%) | worst ape (%) |
|---|---|---|---|---|---|
| calibrated (timed) | core | convnext | 1 | 3.3 | 3.3 |
| calibrated (timed) | core | mobile | 2 | 2.6 | 3.2 |
| calibrated (timed) | core | regnet | 1 | 1.8 | 1.8 |
| calibrated (timed) | core | resnet | 3 | 2.4 | 2.8 |
| calibrated (timed) | core | vgg | 1 | 2.9 | 2.9 |
| calibrated (timed) | core | yolo | 2 | 2.2 | 2.9 |
| calibrated (timed) | llm | n/a | 10 | 1.6 | 6.6 |
| blind-supported (spec) | core | convnext | 1 | 3.6 | 3.6 |
| blind-supported (spec) | core | mobile | 2 | 10.2 | 10.5 |
| blind-supported (spec) | core | regnet | 1 | 8.8 | 8.8 |
| blind-supported (spec) | core | resnet | 3 | 3.1 | 9.3 |
| blind-supported (spec) | core | vgg | 1 | 17.1 | 17.1 |
| blind-supported (spec) | core | yolo | 2 | 3.3 | 4.0 |
| blind-supported (spec) | llm | n/a | 10 | 3.0 | 9.7 |


## 6. Seen-model band: K = models (R8) against K = 5 (R7)

Both rounds use the same quantity: the log-scale conformal half-width q (`mode_a.conformal_halfwidth`); the band is prediction x exp(-/+ q).

| regime | energy q (log) | energy band upper edge | latency q (log) | K | source |
|---|---|---|---|---|---|
| R8: K = models (nested LOCO, conformal) | 0.1973 | 21.8 % | n/a | 27 | lockbox7_frozen.json seen_r8; exit_checks.csv S-seen |
| R7: K = 5 folds | 1.044 | 184.0 % | 1.036 | 5 folds | reports/r7/frozen/lockbox6_frozen.json seen_model |

S-seen leave-one-model-out coverage of the R8 band: 93.9 % over 27 models (rules `seen_band`: conformal).


## 7. LM band at K = stems

| round | band | band_q | source of the band | K | file |
|---|---|---|---|---|---|
| R8 | 0.1603 | 0.1597 | lomo | 10 stems | lmhold2_frozen.json lm_model; lm_r8_model.json |
| R7 | 0.2649 | n/a | lomo | n/a | reports/r7/lm_model.json |


## 8. Soak outcome

**D3 = B** (`soak_enabled` false in the frozen rules): missions over 30 min are flagged, not corrected (the soak model is not applied; those quotes are tiered wide).

S-soak: leave-one-long-run-out max error 6.04 % against the bound 3.00 % (n 3), status not met.


## 9. Open items

- Block 1d peripheral fill: measured as training data before tag `r8-frozen` and used by the frozen peripheral table (`peripheral_power_r8.csv`); 10 cells in 5 units:

| unit | clock (MHz) | P (W) | cells | reproducible |
|---|---|---|---|---|
| camera fps5 | 2000 | 4.477 | 2 | True |
| radio idle | 1500 | 4.019 | 2 | False |
| radio idle | 2000 | 4.500 | 2 | True |
| radio tx5 | 1500 | 4.301 | 2 | True |
| radio tx5 | 2000 | 4.816 | 2 | True |

- The original BATTERY_READY_LLM G-band criterion stays at M/3 (user decision D5); any later user acceptance is recorded separately.
- ViT is capped: `capped_families` = vit, swin, maxvit; `vit_supported` = false.
- int8 is refused: `int8_blind_enabled` false, `int8_cal_enabled` false.
