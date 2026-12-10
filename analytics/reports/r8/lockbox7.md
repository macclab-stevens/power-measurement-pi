prereg_commit 8529abced68cea05044164388493d86e3a865a07 plan docs/superpowers/plans/2026-12-06-r8-implementation.md

# Lockbox 7 and mission holdout 4 (R8), scored once

**confirmatory: frozen models, frozen predictions, unchanged code.** Vision (lockbox7) and missions M4A-M4L (mission4): holdout cells measured after the freeze (tag r8-frozen, commit 53a5ada50f3cd8c2fed2d2e16b4b8ed5601c6911); predictions frozen at 2026-12-07 13:41:15 UTC. M = 0.25.
Excluded by `host/r8_exclusions.json`: none. Dropped (not QC-primary, alignment, P5 filters): none.
Exclusions file sha256: absent. Excluded cells and reasons: none.

## Truth (mean energy per image over the scorable cells)

| base_model | imgsz | quant | cpu_mhz | config_key | n_cells | energy_mJ | latency_ms | mean_P_W |
|---|---|---|---|---|---|---|---|---|
| convnexts | 224 | fp32 | 1500 | convnexts|convnexts|fp32|224|1|4|1500|nov2026|hooks=off | 2 | 2692 | 411.6 | 6.54 |
| regnety16 | 224 | fp32 | 1500 | regnety16|regnety16|fp32|224|1|4|1500|nov2026|hooks=off | 2 | 960.3 | 159.9 | 6.005 |
| swinv2b | 224 | fp32 | 1500 | swinv2b|swinv2b|fp32|224|1|4|1500|nov2026|hooks=off | 2 | 6007 | 946 | 6.35 |
| vitb16 | 320 | fp32 | 1500 | vitb16|vitb16|fp32|320|1|4|1500|nov2026|hooks=off | 2 | 9126 | 1311 | 6.958 |
| vitl16 | 224 | fp32 | 1500 | vitl16|vitl16|fp32|224|1|4|1500|nov2026|hooks=off | 2 | 1.695e+04 | 2462 | 6.882 |
| yolo12s | 512 | fp32 | 1500 | yolo12s|yolo12s|fp32|512|1|4|1500|nov2026|hooks=off | 2 | 3790 | 625.9 | 6.055 |
| maxvitt | 256 | fp32 | 2000 | maxvitt|maxvitt|fp32|256|1|4|2000|nov2026|hooks=off | 2 | 5418 | 650.9 | 8.324 |
| resnet50 | 288 | int8-static | 2000 | resnet50|torchvision:resnet50_int8s|int8|288|1|4|2000|nov2026|hooks=off | 2 | 1889 | 252.3 | 7.488 |
| resnext101x64 | 224 | fp32 | 2000 | resnext101x64|resnext101x64|fp32|224|1|4|2000|nov2026|hooks=off | 2 | 7530 | 837.4 | 8.993 |
| swins | 288 | int8-dynamic | 2000 | swins|torchvision:swin_s_int8d|int8|288|1|4|2000|nov2026|hooks=off | 2 | 7127 | 866.8 | 8.222 |
| swinv2b | 256 | fp32 | 2000 | swinv2b|swinv2b|fp32|256|1|4|2000|nov2026|hooks=off | 2 | 8365 | 908.4 | 9.208 |
| swinv2s | 256 | fp32 | 2000 | swinv2s|swinv2s|fp32|256|1|4|2000|nov2026|hooks=off | 2 | 5113 | 565.9 | 9.035 |
| vgg19 | 224 | fp32 | 2000 | vgg19|vgg19|fp32|224|1|4|2000|nov2026|hooks=off | 2 | 7575 | 847.9 | 8.934 |
| vitb32 | 320 | int8-dynamic | 2000 | vitb32|torchvision:vit_b_32_int8d|int8|320|1|4|2000|nov2026|hooks=off | 2 | 3183 | 382 | 8.333 |
| wresnet101 | 224 | fp32 | 2000 | wresnet101|wresnet101|fp32|224|1|4|2000|nov2026|hooks=off | 2 | 7905 | 860.6 | 9.185 |
| yolov8m | 512 | fp32 | 2000 | yolov8m|yolov8m|fp32|512|1|4|2000|nov2026|hooks=off | 2 | 8689 | 920.3 | 9.442 |
| effb3 | 300 | fp32 | 2400 | effb3|effb3|fp32|300|1|4|2400|nov2026|hooks=off | 2 | 3011 | 314.4 | 9.575 |
| mnasnet13 | 224 | fp32 | 2400 | mnasnet13|mnasnet13|fp32|224|1|4|2400|nov2026|hooks=off | 2 | 820.5 | 86.34 | 9.503 |
| resnet152 | 224 | fp32 | 2400 | resnet152|resnet152|fp32|224|1|4|2400|nov2026|hooks=off | 2 | 5466 | 522.9 | 10.45 |
| shufv2x15 | 224 | int8-static | 2400 | shufv2x15|torchvision:shufflenet_v2_x1_5_int8s|int8|224|1|4|2400|nov2026|hooks=off | 2 | 225.3 | 25.64 | 8.789 |
| swinv2b | 224 | fp32 | 2400 | swinv2b|swinv2b|fp32|224|1|4|2400|nov2026|hooks=off | 2 | 8263 | 743.6 | 11.11 |
| swinv2s | 224 | fp32 | 2400 | swinv2s|swinv2s|fp32|224|1|4|2400|nov2026|hooks=off | 2 | 4994 | 455.7 | 10.96 |
| swinv2t | 224 | fp32 | 2400 | swinv2t|swinv2t|fp32|224|1|4|2400|nov2026|hooks=off | 2 | 2772 | 260.5 | 10.64 |
| vitl16 | 224 | fp32 | 2400 | vitl16|vitl16|fp32|224|1|4|2400|nov2026|hooks=off | 2 | 2.452e+04 | 1915 | 12.81 |

## Energy, per request and tier (percent in APE)

| request | tier | rows | gated | median_ape | max_ape | coverage |
|---|---|---|---|---|---|---|
| spec | blind-supported | 10 | 10 | 6.4 | 17.1 | 100.0 |
| spec | refuse | 4 | 0 |  |  |  |
| spec | wide | 10 | 0 | 4.4 | 23.3 | 100.0 |
| timed | calibrated | 10 | 10 | 2.6 | 3.3 | 100.0 |
| timed | refuse | 4 | 0 |  |  |  |
| timed | wide | 10 | 0 | 1.4 | 5.3 | 100.0 |

## Missions, per request and tier

| request | tier | rows | gated | median_ape | max_ape | coverage |
|---|---|---|---|---|---|---|
| spec | blind-supported | 9 | 9 | 1.5 | 3.5 | 100.0 |
| spec | wide | 6 | 0 | 4.0 | 6.4 | 100.0 |
| timed | calibrated | 9 | 9 | 0.7 | 7.3 | 66.7 |
| timed | wide | 6 | 0 | 0.7 | 2.2 | 100.0 |

## Peaks, per request and tier (coverage = measured peak inside the envelope)

| request | tier | rows | coverage |
|---|---|---|---|
| spec | blind-supported | 29 | 69.0 |
| spec | refuse | 8 | 100.0 |
| spec | wide | 26 | 100.0 |
| timed | calibrated | 29 | 93.1 |
| timed | refuse | 8 | 100.0 |
| timed | wide | 26 | 100.0 |

## Refusals (frozen reason; exploratory APE of the unrestricted prediction: what the refusal avoided)

| kind | id | cell_id | request | tier | reason | truth | pred_unrestricted | ape_unrestricted |
|---|---|---|---|---|---|---|---|---|
| energy | I01 |  | spec | refuse | blind int8 is disabled (P3-a not met) | 225.3 | 419.4 | 86.1 |
| energy | I01 |  | timed | refuse | calibrated int8 is disabled (P3-a_cal not met) | 225.3 | 218.4 | 3.1 |
| energy | I02 |  | spec | refuse | blind int8 is disabled (P3-a not met) | 1889 | 3455 | 82.9 |
| energy | I02 |  | timed | refuse | calibrated int8 is disabled (P3-a_cal not met) | 1889 | 1940 | 2.7 |
| energy | I03 |  | spec | refuse | blind int8 is disabled (P3-a not met) | 7127 | 6509 | 8.7 |
| energy | I03 |  | timed | refuse | calibrated int8 is disabled (P3-a_cal not met) | 7127 | 7438 | 4.4 |
| energy | I04 |  | spec | refuse | blind int8 is disabled (P3-a not met) | 3183 | 4194 | 31.8 |
| energy | I04 |  | timed | refuse | calibrated int8 is disabled (P3-a_cal not met) | 3183 | 3306 | 3.9 |

## Wide-tier band coverage (exploratory, never gated)

20 of 20 wide rows have the truth inside the widened band.

## P7-2 status of the gated rows (24 h between the timing record and the first holdout-2 cell; carried, nothing excluded)

- not applicable: 19 rows
- not met: 19 rows

## Phase-kind errors (mission cells; percent)

### spec request

| kind | n | median_ape | median_err_pct | truth_J | pred_J | total_err_pct |
|---|---|---|---|---|---|---|
| camera | 132 | 6.6 | -6.603 | 9973 | 9317 | -6.577 |
| idle | 30 | 2.2 | -2.186 | 1.902e+04 | 1.865e+04 | -1.938 |
| infer | 132 | 8.0 | 7.998 | 6.6e+04 | 7.039e+04 | 6.654 |
| radio | 132 | 1.6 | -1.57 | 1.349e+04 | 1.333e+04 | -1.228 |
| swap | 15 | 31.2 | -31.16 | 103.3 | 77.32 | -25.18 |

### timed request

| kind | n | median_ape | median_err_pct | truth_J | pred_J | total_err_pct |
|---|---|---|---|---|---|---|
| camera | 132 | 6.6 | -6.603 | 9973 | 9317 | -6.577 |
| idle | 30 | 2.2 | -2.186 | 1.902e+04 | 1.865e+04 | -1.938 |
| infer | 132 | 0.7 | 0.2914 | 6.6e+04 | 6.573e+04 | -0.3982 |
| radio | 132 | 1.6 | -1.57 | 1.349e+04 | 1.333e+04 | -1.228 |
| swap | 15 | 31.2 | -31.16 | 103.3 | 77.32 | -25.18 |


## Flags from lockbox 7 alone (the LLM holdout is a separate report; `cli.py battery-ready --round r8` reads every score file)

| flag | ready | gate | passed | value |
|---|---|---|---|---|
| BATTERY_READY_CALIBRATED | False | G-cal | False | not evaluable: lmhold2 not scored |
| BATTERY_READY_CALIBRATED | False | G-band | False | not evaluable: lmhold2 not scored |
| BATTERY_READY_CALIBRATED | False | G-peak | False | not evaluable: lmhold2 not scored |
| BATTERY_READY_CORE | False | G-blind | True | worst 17.1 % vs <= 25.00 % (n 10); P7-2 status of the rows: not applicable 10 |
| BATTERY_READY_CORE | False | G-band | False | coverage 100 % (>= 80 %), median half-width 12.0 % (<= 8.3 %) (n 9); P7-2 status of the rows: not applicable 9 |
| BATTERY_READY_CORE | False | G-peak | False | coverage 69 % (>= 90 %) (n 29); P7-2 status of the rows: not applicable 29 |
| BATTERY_READY_VIT | False | G-blind | False | not evaluable: no gated spec blind-supported rows of group vit |
| BATTERY_READY_VIT | False | G-band | False | not evaluable: no gated spec blind-supported rows of group vit |
| BATTERY_READY_VIT | False | G-peak | False | not evaluable: no gated spec blind-supported rows of group vit |
| BATTERY_READY_LLM | False | G-blind | False | not evaluable: lmhold2 not scored |
| BATTERY_READY_LLM | False | G-band | False | not evaluable: lmhold2 not scored |
| BATTERY_READY_LLM | False | G-peak | False | not evaluable: lmhold2 not scored |
