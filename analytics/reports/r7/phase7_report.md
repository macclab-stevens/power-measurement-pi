prereg_commit 2852555457d39d77853e3e071fb1389ca639de7b plan docs/superpowers/plans/2026-12-04-r7-phase7.md protocol_commit 58d64e524279359f3f97f787b9f9abdea850008f

# R7 Phase 7 report: lockbox 6, mission holdout 3 and the LLM holdout

The confirmatory result is the re-measurement in `rerun/` (lockbox 6: "confirmatory: frozen models, frozen predictions, unchanged code"; LLM holdout: "confirmatory: frozen models, frozen predictions, unchanged code"). The first run is [FAULTY RIG](FAULTY_RIG.md) and appears below only as exploratory comparison.

## Rules outcome (Ruling 109)

### Rail checks (threshold `< 0.25` A)

| time | label | 3V3_SYS (A) | below fault threshold |
|---|---|---|---|
| 2026-12-06T00:31:56-05:00 | before camcheck | 0.15126920 | yes |
| 2026-12-06T00:35:03-05:00 | before l6 | 0.14443760 | yes |
| 2026-12-06T01:11:52-05:00 | before lmh | 0.14443760 | yes |
| 2026-12-06T03:13:58-05:00 | before lmgen | 0.15126920 | yes |
| 2026-12-06T03:36:44-05:00 | before m3 | 0.14541360 | yes |
| 2026-12-06T05:51:47-05:00 | after the last group | 0.14248580 | yes |
| 2026-12-06T05:53:33-05:00 | before m3-radio | 0.14541360 | yes |
| 2026-12-06T06:21:51-05:00 | after the last group | 0.14346170 | yes |

### Group outcomes

| group | cells | ok | failed |
|---|---|---|---|
| camcheck | 2 | 2 | 0 |
| l6 | 40 | 40 | 0 |
| lmh | 24 | 24 | 0 |
| lmgen | 3 | 3 | 0 |
| m3 | 6 | 6 | 0 |
| m3-radio | 3 | 3 | 0 |

### Camcheck

| role | cell_id | P_phase_W | passes | achieved_fps | baseline_W |
|---|---|---|---|---|---|
| new | r7p_camera_fps15_2400_m2_r00 | 5.065 | True | 15.003 | 4.865 |
| new | r7p_camera_fps15_2400_m2_r01 | 5.006 | True | 15.002 | 4.794 |
| train | r7p_camera_fps15_2400_r00 | 4.963 | True | 15.003 | 4.746 |
| train | r7p_camera_fps15_2400_r01 | 4.936 | True | 15.002 | 4.709 |

mean new 5.035 W, mean training 4.949 W, rel 1.73 % (threshold 3.00 %): equivalent

Ruling 109 rule 5: equivalent iff both new cells pass the P5 filters and |mean P_phase_W new / mean training - 1| <= 3 %

Because the camcheck verdict is `equivalent`, M3A is gated as frozen.

## Battery-ready flags (confirmatory)

| flag | gate | result | value |
|---|---|---|---|
| BATTERY_READY_CALIBRATED | G-cal | FAIL | worst 15.5 % vs <= 12.50 % (n 21); P7-2 status of the rows: nominal 33 |
| BATTERY_READY_CALIBRATED | G-band | PASS | coverage 100 % (>= 80 %), median half-width 2.6 % (<= 8.3 %) (n 9); P7-2 status of the rows: nominal 9 |
| BATTERY_READY_CALIBRATED | G-peak | FAIL | coverage 82 % (>= 90 %) (n 51); P7-2 status of the rows: nominal 51 |
| BATTERY_READY_CALIBRATED | flag | false |  |
| BATTERY_READY_CORE | G-blind | PASS | worst 22.4 % vs <= 25.00 % (n 6) |
| BATTERY_READY_CORE | G-band | FAIL | coverage 100 % (>= 80 %), median half-width 20.3 % (<= 8.3 %) (n 6) |
| BATTERY_READY_CORE | G-peak | FAIL | coverage 89 % (>= 90 %) (n 18) |
| BATTERY_READY_CORE | flag | false |  |
| BATTERY_READY_VIT | G-blind | FAIL | not evaluable: no gated spec blind-supported rows of group vit |
| BATTERY_READY_VIT | G-band | FAIL | not evaluable: no gated spec blind-supported rows of group vit |
| BATTERY_READY_VIT | G-peak | FAIL | not evaluable: no gated spec blind-supported rows of group vit |
| BATTERY_READY_VIT | flag | false |  |
| BATTERY_READY_LLM | G-blind | FAIL | not evaluable: no gated spec blind-supported rows of group llm |
| BATTERY_READY_LLM | G-band | FAIL | not evaluable: no gated spec blind-supported rows of group llm |
| BATTERY_READY_LLM | G-peak | FAIL | not evaluable: no gated spec blind-supported rows of group llm |
| BATTERY_READY_LLM | flag | false |  |

### First run (FAULTY RIG, not confirmatory)

| flag | gate | result | value |
|---|---|---|---|
| BATTERY_READY_CALIBRATED | G-cal | FAIL | worst 18.9 % vs <= 12.50 % (n 21); P7-2 status of the rows: nominal 33 |
| BATTERY_READY_CALIBRATED | G-band | FAIL | NaN or missing in covered (not evaluable for those rows) |
| BATTERY_READY_CALIBRATED | G-peak | FAIL | NaN or missing in covered (not evaluable for those rows) |
| BATTERY_READY_CALIBRATED | flag | false |  |
| BATTERY_READY_CORE | G-blind | PASS | worst 21.2 % vs <= 25.00 % (n 6) |
| BATTERY_READY_CORE | G-band | FAIL | NaN or missing in covered (not evaluable for those rows) |
| BATTERY_READY_CORE | G-peak | FAIL | NaN or missing in covered (not evaluable for those rows) |
| BATTERY_READY_CORE | flag | false |  |
| BATTERY_READY_VIT | G-blind | FAIL | not evaluable: no gated spec blind-supported rows of group vit |
| BATTERY_READY_VIT | G-band | FAIL | not evaluable: no gated spec blind-supported rows of group vit |
| BATTERY_READY_VIT | G-peak | FAIL | not evaluable: no gated spec blind-supported rows of group vit |
| BATTERY_READY_VIT | flag | false |  |
| BATTERY_READY_LLM | G-blind | FAIL | not evaluable: no gated spec blind-supported rows of group llm |
| BATTERY_READY_LLM | G-band | FAIL | not evaluable: no gated spec blind-supported rows of group llm |
| BATTERY_READY_LLM | G-peak | FAIL | not evaluable: no gated spec blind-supported rows of group llm |
| BATTERY_READY_LLM | flag | false |  |

## Composition actually measured

### Lockbox 6

| id | model | imgsz | quant | cpu_mhz | family | seen_family | group | n_cells | spec tier | timed tier |
|---|---|---|---|---|---|---|---|---|---|---|
| L01 | resnet101 | 224 | fp32 | 2000 | resnet | True | core | 2 | blind-supported | calibrated |
| L02 | regnety16 | 224 | fp32 | 2400 | regnet | True | core | 2 | blind-supported | calibrated |
| L03 | effb3 | 300 | fp32 | 1500 | mobile | True | core | 2 | blind-supported | calibrated |
| L04 | wresnet50 | 224 | fp32 | 2400 | resnet | True | core | 2 | blind-supported | calibrated |
| L05 | yolo12s | 512 | fp32 | 2400 | yolo | True | core | 2 | blind-supported | calibrated |
| L06 | resnet50 | 288 | fp32 | 2000 | resnet | True | core | 2 | blind-supported | calibrated |
| L07 | resnext101 | 224 | int8-static | 2400 | resnet | True | core | 2 | refuse | refuse |
| L08 | shufv2x20 | 224 | int8-static | 1500 | mobile | True | core | 2 | refuse | refuse |
| L09 | alexnet | 224 | fp32 | 2400 | alexnet | False | core | 2 | wide | calibrated |
| L10 | alexnet | 224 | int8-dynamic | 2000 | alexnet | False | core | 2 | refuse | refuse |
| L11 | vgg16 | 224 | fp32 | 1500 | vgg | False | core | 2 | wide | calibrated |
| L12 | vgg11 | 224 | int8-dynamic | 2400 | vgg | False | core | 2 | refuse | refuse |
| L13 | inceptionv3 | 299 | fp32 | 2000 | inception | False | core | 2 | wide | calibrated |
| L14 | inceptionv3 | 299 | int8-static | 2400 | inception | False | core | 2 | refuse | refuse |
| L15 | swinv2s | 224 | fp32 | 2000 | swin | True | vit | 2 | wide | wide |
| L16 | swinb | 224 | fp32 | 1500 | swin | True | vit | 2 | wide | wide |
| L17 | vitb16 | 320 | fp32 | 2400 | vit | True | vit | 2 | wide | wide |
| L18 | maxvitt | 288 | fp32 | 2000 | maxvit | True | vit | 2 | wide | wide |
| L19 | vitb32 | 288 | int8-dynamic | 2400 | vit | True | vit | 2 | refuse | refuse |
| L20 | swint | 256 | int8-dynamic | 1500 | swin | True | vit | 2 | refuse | refuse |

### Lockbox 6 counts (group × quant)

| group | fp32 | int8-dynamic | int8-static |
|---|---|---|---|
| core | 9 | 2 | 3 |
| vit | 4 | 2 | 0 |

Unseen families (`seen_family == False`): 3 (alexnet, inception, vgg).

### LLM holdout

| id | model | quant | seq | gen | cpu_mhz | n_cells | spec prefill tier | spec decode tier | timed prefill tier | timed decode tier |
|---|---|---|---|---|---|---|---|---|---|---|
| H01 | danube3-500m | fp32 | 256 | 32 | 2400 | 2 | blind-supported | blind-supported | calibrated | calibrated |
| H02 | danube3-500m | int8-dynamic | 256 | 32 | 2400 | 2 | blind-supported | blind-supported | calibrated | calibrated |
| H03 | danube3-500m | fp32 | 128 | 32 | 2000 | 2 | blind-supported | blind-supported | calibrated | calibrated |
| H04 | llama-160m | fp32 | 256 | 32 | 2400 | 2 | blind-supported | blind-supported | calibrated | calibrated |
| H05 | llama-160m | int8-dynamic | 256 | 32 | 2400 | 2 | blind-supported | blind-supported | calibrated | calibrated |
| H06 | llama-160m | int8-dynamic | 128 | 32 | 2000 | 2 | blind-supported | blind-supported | calibrated | calibrated |
| H07 | qwen3-0.6b | fp32 | 256 | 32 | 2400 | 2 | wide | wide | calibrated | calibrated |
| H08 | qwen3-0.6b | int8-dynamic | 256 | 32 | 2400 | 2 | wide | wide | calibrated | calibrated |
| H09 | qwen3-0.6b | int8-dynamic | 128 | 32 | 2000 | 2 | wide | wide | calibrated | calibrated |
| H10 | gemma-3-1b | fp32 | 256 | 32 | 2400 | 2 | blind-supported | blind-supported | calibrated | calibrated |
| H11 | gemma-3-1b | int8-dynamic | 256 | 32 | 2400 | 2 | blind-supported | blind-supported | calibrated | calibrated |
| H12 | gemma-3-1b | fp32 | 128 | 32 | 2000 | 2 | blind-supported | blind-supported | calibrated | calibrated |

### Missions

| holdout | mission | cells | spec tier | spec role | timed tier | timed role |
|---|---|---|---|---|---|---|
| lmgen | G1 | 1 | blind-supported | exploratory | calibrated | gated |
| lmgen | G2 | 1 | blind-supported | exploratory | calibrated | gated |
| lmgen | G3 | 1 | blind-supported | exploratory | calibrated | gated |
| mission3 | M3A | 3 | blind-supported | gated | calibrated | gated |
| mission3 | M3B | 3 | wide | exploratory | wide | exploratory |
| mission3 | M3C | 3 | blind-supported | gated | calibrated | gated |

## Energy accuracy (confirmatory)

### Lockbox 6

| request | tier | phase | rows | gated | median APE (%) | max APE (%) | coverage (%) |
|---|---|---|---|---|---|---|---|
| spec | blind-supported | infer | 6 | 6 | 9.1 | 22.4 | 100.0 |
| spec | refuse | infer | 7 | 0 |  |  |  |
| spec | wide | infer | 7 | 0 | 22.0 | 68.5 | 71.4 |
| timed | calibrated | infer | 9 | 9 | 1.5 | 15.5 | 88.9 |
| timed | refuse | infer | 7 | 0 |  |  |  |
| timed | wide | infer | 4 | 0 | 3.9 | 13.4 | 100.0 |

### LLM holdout

| request | tier | phase | rows | gated | median APE (%) | max APE (%) | coverage (%) |
|---|---|---|---|---|---|---|---|
| spec | blind-supported | decode | 9 | 0 | 7.9 | 44.6 | 88.9 |
| spec | blind-supported | prefill | 9 | 0 | 8.9 | 20.8 | 100.0 |
| spec | wide | decode | 3 | 0 | 6.0 | 19.1 | 100.0 |
| spec | wide | prefill | 3 | 0 | 6.4 | 12.9 | 100.0 |
| timed | calibrated | decode | 12 | 12 | 1.5 | 7.0 | 100.0 |
| timed | calibrated | prefill | 12 | 12 | 4.1 | 13.6 | 100.0 |

### Calibrated vs blind per family (Lockbox 6)

| family | spec blind n | spec blind median APE (%) | spec blind max APE (%) | timed cal n | timed cal median APE (%) | timed cal max APE (%) |
|---|---|---|---|---|---|---|
| alexnet | 0 |  |  | 1 | 15.5 | 15.5 |
| inception | 0 |  |  | 1 | 1.0 | 1.0 |
| maxvit | 0 |  |  | 0 |  |  |
| mobile | 1 | 7.4 | 7.4 | 1 | 2.1 | 2.1 |
| regnet | 1 | 22.4 | 22.4 | 1 | 1.0 | 1.0 |
| resnet | 3 | 10.7 | 14.6 | 3 | 1.5 | 3.2 |
| swin | 0 |  |  | 0 |  |  |
| vgg | 0 |  |  | 1 | 0.0 | 0.0 |
| vit | 0 |  |  | 0 |  |  |
| yolo | 1 | 4.9 | 4.9 | 1 | 4.0 | 4.0 |

### Calibrated vs blind per model and phase (LLM holdout)

| model | phase | spec blind n | spec blind median APE (%) | spec blind max APE (%) | timed cal n | timed cal median APE (%) | timed cal max APE (%) |
|---|---|---|---|---|---|---|---|
| danube3-500m | decode | 3 | 7.9 | 17.7 | 3 | 1.5 | 1.6 |
| danube3-500m | prefill | 3 | 8.9 | 9.7 | 3 | 4.0 | 12.9 |
| gemma-3-1b | decode | 3 | 5.1 | 17.6 | 3 | 1.9 | 7.0 |
| gemma-3-1b | prefill | 3 | 5.8 | 6.8 | 3 | 4.6 | 13.6 |
| llama-160m | decode | 3 | 35.8 | 44.6 | 3 | 2.1 | 3.5 |
| llama-160m | prefill | 3 | 18.5 | 20.8 | 3 | 1.9 | 11.2 |
| qwen3-0.6b | decode | 0 |  |  | 3 | 0.7 | 1.5 |
| qwen3-0.6b | prefill | 0 |  |  | 3 | 3.3 | 12.9 |

### Missions

| holdout | mission | request | tier | role | cells | median APE (%) | max APE (%) | coverage (%) | median half-width (%) |
|---|---|---|---|---|---|---|---|---|---|
| lmgen | G1 | spec | blind-supported | exploratory | 1 | 3.7 | 3.7 | 100.0 | 12.1 |
| lmgen | G1 | timed | calibrated | gated | 1 | 0.4 | 0.4 | 100.0 | 11.5 |
| lmgen | G2 | spec | blind-supported | exploratory | 1 | 1.2 | 1.2 | 100.0 | 16.2 |
| lmgen | G2 | timed | calibrated | gated | 1 | 0.2 | 0.2 | 100.0 | 16.3 |
| lmgen | G3 | spec | blind-supported | exploratory | 1 | 5.5 | 5.5 | 100.0 | 18.6 |
| lmgen | G3 | timed | calibrated | gated | 1 | 1.8 | 1.8 | 100.0 | 18.3 |
| mission3 | M3A | spec | blind-supported | gated | 3 | 0.2 | 0.3 | 100.0 | 5.7 |
| mission3 | M3A | timed | calibrated | gated | 3 | 0.1 | 0.2 | 100.0 | 2.6 |
| mission3 | M3B | spec | wide | exploratory | 3 | 0.2 | 0.5 | 100.0 | 18.5 |
| mission3 | M3B | timed | wide | exploratory | 3 | 0.9 | 1.2 | 100.0 | 3.4 |
| mission3 | M3C | spec | blind-supported | gated | 3 | 0.3 | 0.4 | 100.0 | 34.9 |
| mission3 | M3C | timed | calibrated | gated | 3 | 0.2 | 0.2 | 100.0 | 2.5 |

## Peaks (confirmatory)

| holdout | group | request | tier | rows | gated | gated coverage (%) |
|---|---|---|---|---|---|---|
| lmgen | llm | spec | blind-supported | 3 | 0 |  |
| lmgen | llm | timed | calibrated | 3 | 3 | 100.0 |
| lmhold | llm | spec | blind-supported | 18 | 0 |  |
| lmhold | llm | spec | wide | 6 | 0 |  |
| lmhold | llm | timed | calibrated | 24 | 24 | 66.7 |
| lockbox6 | core | spec | blind-supported | 12 | 12 | 83.3 |
| lockbox6 | core | spec | refuse | 10 | 0 |  |
| lockbox6 | core | spec | wide | 6 | 0 |  |
| lockbox6 | core | timed | calibrated | 18 | 18 | 94.4 |
| lockbox6 | core | timed | refuse | 10 | 0 |  |
| lockbox6 | vit | spec | refuse | 4 | 0 |  |
| lockbox6 | vit | spec | wide | 8 | 0 |  |
| lockbox6 | vit | timed | refuse | 4 | 0 |  |
| lockbox6 | vit | timed | wide | 8 | 0 |  |
| mission3 | core | spec | blind-supported | 6 | 6 | 100.0 |
| mission3 | core | timed | calibrated | 6 | 6 | 100.0 |
| mission3 | vit | spec | wide | 3 | 0 |  |
| mission3 | vit | timed | wide | 3 | 0 |  |

### Gated peak misses

| cell_id | id | request | tier | pred_peak_W | meas_peak_W | over (%) |
|---|---|---|---|---|---|---|
| lmhold_danube3-500m_fp32_s256_2400_m2_r00 | H01 | timed | calibrated | 16.766 | 17.076 | 1.85 |
| lmhold_danube3-500m_fp32_s256_2400_m2_r01 | H01 | timed | calibrated | 16.766 | 17.128 | 2.16 |
| lmhold_llama-160m_fp32_s256_2400_m2_r00 | H04 | timed | calibrated | 16.762 | 16.895 | 0.79 |
| lmhold_llama-160m_fp32_s256_2400_m2_r01 | H04 | timed | calibrated | 16.762 | 16.892 | 0.77 |
| lmhold_qwen3-0.6b_fp32_s256_2400_m2_r00 | H07 | timed | calibrated | 16.755 | 17.408 | 3.90 |
| lmhold_qwen3-0.6b_fp32_s256_2400_m2_r01 | H07 | timed | calibrated | 16.755 | 17.657 | 5.38 |
| lmhold_gemma-3-1b_fp32_s256_2400_m2_r00 | H10 | timed | calibrated | 16.773 | 17.526 | 4.49 |
| lmhold_gemma-3-1b_fp32_s256_2400_m2_r01 | H10 | timed | calibrated | 16.773 | 17.505 | 4.37 |
| lockbox6_regnety16_224_t4_2400_m2_r00 | L02 | spec | blind-supported | 13.834 | 13.926 | 0.67 |
| lockbox6_regnety16_224_t4_2400_m2_r01 | L02 | spec | blind-supported | 13.834 | 14.004 | 1.23 |
| lockbox6_regnety16_224_t4_2400_m2_r01 | L02 | timed | calibrated | 13.992 | 14.004 | 0.08 |

## Refusals and what they avoided (exploratory)

### Lockbox 6

| request | refused | median unrestricted APE (%) | max unrestricted APE (%) |
|---|---|---|---|
| spec | 7 | 14.7 | 38.1 |
| timed | 7 | 5.3 | 17.9 |

| id | request | reason | truth | pred_unrestricted | ape_unrestricted (%) |
|---|---|---|---|---|---|
| L07 | spec | precision int8-static is not a training precision of the frozen bundle (refuse; tiers.tier_of) | 4803 | 4165 | 13.3 |
| L07 | timed | precision int8-static is not a training precision of the frozen bundle (refuse; tiers.tier_of) | 4803 | 4816 | 0.3 |
| L08 | spec | precision int8-static is not a training precision of the frozen bundle (refuse; tiers.tier_of) | 310.2 | 319.8 | 3.1 |
| L08 | timed | precision int8-static is not a training precision of the frozen bundle (refuse; tiers.tier_of) | 310.2 | 311 | 0.3 |
| L10 | spec | precision int8-dynamic is not a training precision of the frozen bundle (refuse; tiers.tier_of) | 360.6 | 264.8 | 26.6 |
| L10 | timed | precision int8-dynamic is not a training precision of the frozen bundle (refuse; tiers.tier_of) | 360.6 | 313 | 13.2 |
| L12 | spec | precision int8-dynamic is not a training precision of the frozen bundle (refuse; tiers.tier_of) | 2894 | 1792 | 38.1 |
| L12 | timed | precision int8-dynamic is not a training precision of the frozen bundle (refuse; tiers.tier_of) | 2894 | 2375 | 17.9 |
| L14 | spec | precision int8-static is not a training precision of the frozen bundle (refuse; tiers.tier_of) | 1698 | 1529 | 10.0 |
| L14 | timed | precision int8-static is not a training precision of the frozen bundle (refuse; tiers.tier_of) | 1698 | 1788 | 5.3 |
| L19 | spec | precision int8-dynamic is not a training precision of the frozen bundle (refuse; tiers.tier_of) | 2949 | 3383 | 14.7 |
| L19 | timed | precision int8-dynamic is not a training precision of the frozen bundle (refuse; tiers.tier_of) | 2949 | 2880 | 2.3 |
| L20 | spec | precision int8-dynamic is not a training precision of the frozen bundle (refuse; tiers.tier_of) | 3038 | 1888 | 37.9 |
| L20 | timed | precision int8-dynamic is not a training precision of the frozen bundle (refuse; tiers.tier_of) | 3038 | 2872 | 5.5 |

### LLM holdout

_none_

## Wide-band coverage (exploratory)

| holdout | request | rows | covered | coverage (%) |
|---|---|---|---|---|
| lockbox6 | spec | 7 | 5/7 | 71.4 |
| lockbox6 | timed | 4 | 4/4 | 100.0 |
| lmhold | spec | 6 | 6/6 | 100.0 |

## Cross-day timing spread

| pair | dir1 | dir2 | n | median spread (%) | p90 spread (%) | max spread (%) |
|---|---|---|---|---|---|---|
| 0 | r6retime_d1 | repro_pinned_d2 | 10 | 0.41 | 0.75 | 0.91 |
| 1 | repro_ondemand_d1 | repro_ondemand_d2 | 8 | 2.35 | 4.35 | 4.86 |

### P7 timing calibration

| method | scale | offset_ms | rel (%) | transfer_rel (%) | n |
|---|---|---|---|---|---|
| affine-lomo | 1.012 | 0.9325 | 4.35 | 5.99 | 88 |

### Calibration cross-day summary

| dirs | n | p90 (%) |
|---|---|---|
| r6retime_d1, repro_pinned_d2 | 10 | 0.75 |
| repro_ondemand_d1, repro_ondemand_d2 | 8 | 4.35 |

## LM timing calibration

Method: `affine-lolo`

| mode | scale | offset_ms | rel (%) | n | lolo_median (%) | lolo_max (%) |
|---|---|---|---|---|---|---|
| prefill | 1.007 | 1.192 | 1.10 | 30 | 0.38 | 1.85 |
| decode | 1.005 | 4.042 | 1.75 | 30 | 0.68 | 2.80 |

## The camera fault: first run vs re-measurement (exploratory)

### Energy

| holdout | distinct (id, phase) | median truth change (%) | min truth change (%) | max truth change (%) |
|---|---|---|---|---|
| lockbox6 | 20 | -9.31 | -15.79 | -6.39 |
| lmhold | 24 | -8.42 | -11.87 | -5.92 |

| holdout | request | tier | phase | gated in C | median APE F → C (%) | max APE F → C (%) | coverage F → C (%) |
|---|---|---|---|---|---|---|---|
| lockbox6 | spec | blind-supported | infer | 6 | 12.3 → 9.1 | 21.2 → 22.4 | 100.0 → 100.0 |
| lockbox6 | timed | calibrated | infer | 9 | 9.2 → 1.5 | 14.7 → 15.5 | 22.2 → 88.9 |
| lmhold | timed | calibrated | decode | 12 | 9.4 → 1.5 | 14.6 → 7.0 | 100.0 → 100.0 |
| lmhold | timed | calibrated | prefill | 12 | 12.0 → 4.1 | 18.9 → 13.6 | 100.0 → 100.0 |

### Missions

| holdout | mission | request | truth change (%) | APE median F → C (%) | covered F → C (%) |
|---|---|---|---|---|---|
| lmgen | G1 | spec | -11.63 | 8.4 → 3.7 | 100.0 → 100.0 |
| lmgen | G1 | timed | -11.63 | 12.0 → 0.4 | 0.0 → 100.0 |
| lmgen | G2 | spec | -12.29 | 13.4 → 1.2 | 100.0 → 100.0 |
| lmgen | G2 | timed | -12.29 | 12.5 → 0.2 | 100.0 → 100.0 |
| lmgen | G3 | spec | -10.84 | 5.9 → 5.5 | 100.0 → 100.0 |
| lmgen | G3 | timed | -10.84 | 9.2 → 1.8 | 100.0 → 100.0 |
| mission3 | M3A | spec | — | — → 0.2 | — → 100.0 |
| mission3 | M3A | timed | — | — → 0.1 | — → 100.0 |
| mission3 | M3B | spec | -14.27 | 14.5 → 0.2 | 100.0 → 100.0 |
| mission3 | M3B | timed | -14.27 | 15.1 → 0.9 | 0.0 → 100.0 |
| mission3 | M3C | spec | -15.26 | 15.0 → 0.3 | 100.0 → 100.0 |
| mission3 | M3C | timed | -15.26 | 15.4 → 0.2 | 0.0 → 100.0 |

### Peaks

| holdout | request | gated rows (C) | with a first-run match | misses F → C (matched) | median peak change (%, matched) | min peak change (%, matched) | max peak change (%, matched) |
|---|---|---|---|---|---|---|---|
| lmgen | spec | 0 | 0 | — | — | — | — |
| lmgen | timed | 3 | 3 | 1 → 0 | -6.26 | -6.38 | -4.98 |
| lmhold | spec | 0 | 0 | — | — | — | — |
| lmhold | timed | 24 | 24 | 22 → 8 | -6.37 | -14.21 | -4.00 |
| lockbox6 | spec | 12 | 12 | 2 → 2 | -6.82 | -11.43 | -5.30 |
| lockbox6 | timed | 18 | 18 | 4 → 1 | -7.18 | -11.43 | -5.30 |
| mission3 | spec | 6 | 3 | 3 → 0 | -32.29 | -33.55 | -31.65 |
| mission3 | timed | 6 | 3 | 3 → 0 | -32.29 | -33.55 | -31.65 |

## Open items

Written by the controller after the confirmatory re-score. It contains no numbers: the figures are in the sections above and in `rerun/`.

1. **No battery-ready flag holds.** Each failed gate points to a different fix. Any change made from these rows is exploratory until a fresh holdout confirms it.
   - **G-cal (calibrated):** one CNN at the top clock is over-predicted, and outside its band. The fp32 LLM prefill rows at the top clock are under-predicted. Every other calibrated row passes.
   - **G-peak (calibrated and core):** the misses are small overshoots, all on the hottest loads: fp32 LLMs at the top clock, and one RegNet. Until a revised peak model is confirmed, size the converter and the battery's C-rate with headroom above the envelope.
   - **G-band (core):** fails on band **width**, not coverage. Every blind mission row is covered, but the M3C band is wide. Band calibration is the lever, not the point prediction.
   - **VIT and LLM:** not evaluable. The frozen tier rules leave no gated, blind-supported row in either group. A future holdout needs such rows, or the gate definition must change. That is a protocol decision for the user.
2. **Spent holdouts.** Lockbox 6, mission holdout 3 and the LLM holdout are spent. From now on they are exploratory only, like lockboxes 1–5 and missions P and Q.
3. **int8 is refused.** Every int8 lockbox-6 row is refused, because int8 is not a training precision of the frozen bundle. To quote int8, train a bundle that includes the int8 rows, then confirm it on a fresh holdout. The refusals table shows what the unrestricted predictions would have scored (exploratory).
4. **Swap phase.** In the mission phase-kind table, swap is the least accurate phase kind. Its share of mission energy is small.
5. **Report wording (Ruling 111).** The fixed header text of `lockbox6.md` and `lmhold.md` describes sealed, pre-freeze cells. Correct it in the next round's code, once changing the scoring code is allowed again.
6. **Rig health.** Every cell now runs only behind the 3.3 V rail gate (stages `rail` and `rig_fault`), which is deployed on both lab machines. A failing peripheral therefore stops a run before it is measured, instead of contaminating it.
7. **Recorder.** The Monsoon recorder must be restarted before its sample counter stalls, around 2026-12-11. The user will do this.
8. **Scope of every quote.** Quotes hold for this Pi 5 unit only. Converter efficiency and usable battery capacity remain assumptions until a converter and battery are measured.
