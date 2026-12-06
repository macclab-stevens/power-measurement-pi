prereg_commit 2852555457d39d77853e3e071fb1389ca639de7b plan docs/superpowers/plans/2026-12-04-r7-phase7.md protocol_commit 58d64e524279359f3f97f787b9f9abdea850008f

# Lockbox 6 and mission holdout 3 (R7 Phase 7), scored once

**confirmatory: frozen models, frozen predictions, unchanged code.** Predictions frozen at 2026-12-05 08:10:53 EST; the holdout cells were measured sealed before the freeze (Ruling 82, by the user's decision; sealed manifest sha256 `240e9540f0f5173d6f7bc600d77621c43b40d224f5372acee3a7e1ab6e283224`); 0 cells started before the freeze. M = 0.25. Excluded by `host/p7_exclusions.json`: none. Dropped (not QC-primary, alignment, P5 filters): none.

## Truth (mean energy per image over the scorable cells)

| base_model | imgsz | quant | config_key | n_cells | energy_mJ | latency_ms | mean_P_W |
|---|---|---|---|---|---|---|---|
| alexnet | 224 | fp32 | alexnet|alexnet|fp32|224|1|4|2400|nov2026|hooks=off | 2 | 1285 | 139.4 | 9.214 |
| alexnet | 224 | int8-dynamic | alexnet|torchvision:alexnet_int8d|int8|224|1|4|2000|nov2026|hooks=off | 2 | 360.6 | 41.09 | 8.777 |
| effb3 | 300 | fp32 | effb3|effb3|fp32|300|1|4|1500|nov2026|hooks=off | 2 | 2192 | 366.5 | 5.98 |
| inceptionv3 | 299 | fp32 | inceptionv3|inceptionv3|fp32|299|1|4|2000|nov2026|hooks=off | 2 | 2448 | 278.4 | 8.791 |
| inceptionv3 | 299 | int8-static | inceptionv3|torchvision:inception_v3_int8s|int8|299|1|4|2400|nov2026|hooks=off | 2 | 1698 | 185.9 | 9.132 |
| maxvitt | 288 | fp32 | maxvitt|maxvitt|fp32|288|1|4|2000|nov2026|hooks=off | 2 | 6564 | 779.8 | 8.417 |
| regnety16 | 224 | fp32 | regnety16|regnety16|fp32|224|1|4|2400|nov2026|hooks=off | 2 | 1250 | 121.7 | 10.27 |
| resnet101 | 224 | fp32 | resnet101|resnet101|fp32|224|1|4|2000|nov2026|hooks=off | 2 | 3504 | 402.7 | 8.701 |
| resnet50 | 288 | fp32 | resnet50|resnet50|fp32|288|1|4|2000|nov2026|hooks=off | 2 | 3380 | 395.3 | 8.549 |
| resnext101 | 224 | int8-static | resnext101|torchvision:resnext101_32x8d_int8s|int8|224|1|4|2400|nov2026|hooks=off | 2 | 4803 | 512.3 | 9.375 |
| shufv2x20 | 224 | int8-static | shufv2x20|torchvision:shufflenet_v2_x2_0_int8s|int8|224|1|4|1500|nov2026|hooks=off | 2 | 310.2 | 57.82 | 5.366 |
| swinb | 224 | fp32 | swinb|swinb|fp32|224|1|4|1500|nov2026|hooks=off | 2 | 5279 | 820.5 | 6.434 |
| swint | 256 | int8-dynamic | swint|torchvision:swin_t_int8d|int8|256|1|4|1500|nov2026|hooks=off | 2 | 3038 | 522.5 | 5.815 |
| swinv2s | 224 | fp32 | swinv2s|swinv2s|fp32|224|1|4|2000|nov2026|hooks=off | 2 | 4539 | 505 | 8.988 |
| vgg11 | 224 | int8-dynamic | vgg11|torchvision:vgg11_int8d|int8|224|1|4|2400|nov2026|hooks=off | 2 | 2894 | 253.1 | 11.43 |
| vgg16 | 224 | fp32 | vgg16|vgg16|fp32|224|1|4|1500|nov2026|hooks=off | 2 | 5314 | 842.5 | 6.307 |
| vitb16 | 320 | fp32 | vitb16|vitb16|fp32|320|1|4|2400|nov2026|hooks=off | 2 | 1.294e+04 | 962.1 | 13.45 |
| vitb32 | 288 | int8-dynamic | vitb32|torchvision:vit_b_32_int8d|int8|288|1|4|2400|nov2026|hooks=off | 2 | 2949 | 286.7 | 10.29 |
| wresnet50 | 224 | fp32 | wresnet50|wresnet50|fp32|224|1|4|2400|nov2026|hooks=off | 2 | 4934 | 446.5 | 11.05 |
| yolo12s | 512 | fp32 | yolo12s|yolo12s|fp32|512|1|4|2400|nov2026|hooks=off | 2 | 5119 | 500.1 | 10.24 |

## Energy, per request and tier (percent in APE)

| request | tier | rows | gated | median_ape | max_ape | coverage |
|---|---|---|---|---|---|---|
| spec | blind-supported | 6 | 6 | 9.1 | 22.4 | 100.0 |
| spec | refuse | 7 | 0 |  |  |  |
| spec | wide | 7 | 0 | 22.0 | 68.5 | 71.4 |
| timed | calibrated | 9 | 9 | 1.5 | 15.5 | 88.9 |
| timed | refuse | 7 | 0 |  |  |  |
| timed | wide | 4 | 0 | 3.9 | 13.4 | 100.0 |

## Missions, per request and tier

| request | tier | rows | gated | median_ape | max_ape | coverage |
|---|---|---|---|---|---|---|
| spec | blind-supported | 6 | 6 | 0.3 | 0.4 | 100.0 |
| spec | wide | 3 | 0 | 0.2 | 0.5 | 100.0 |
| timed | calibrated | 6 | 6 | 0.2 | 0.2 | 100.0 |
| timed | wide | 3 | 0 | 0.9 | 1.2 | 100.0 |

## Peaks, per request and tier (coverage = measured peak inside the envelope)

| request | tier | rows | coverage |
|---|---|---|---|
| spec | blind-supported | 18 | 88.9 |
| spec | refuse | 14 | 100.0 |
| spec | wide | 17 | 100.0 |
| timed | calibrated | 24 | 95.8 |
| timed | refuse | 14 | 85.7 |
| timed | wide | 11 | 100.0 |

## Refusals (frozen reason; exploratory APE of the unrestricted prediction: what the refusal avoided)

| kind | id | cell_id | request | tier | reason | truth | pred_unrestricted | ape_unrestricted |
|---|---|---|---|---|---|---|---|---|
| energy | L08 |  | spec | refuse | precision int8-static is not a training precision of the frozen bundle (refuse; tiers.tier_of) | 310.2 | 319.8 | 3.1 |
| energy | L20 |  | spec | refuse | precision int8-dynamic is not a training precision of the frozen bundle (refuse; tiers.tier_of) | 3038 | 1888 | 37.9 |
| energy | L10 |  | spec | refuse | precision int8-dynamic is not a training precision of the frozen bundle (refuse; tiers.tier_of) | 360.6 | 264.8 | 26.6 |
| energy | L07 |  | spec | refuse | precision int8-static is not a training precision of the frozen bundle (refuse; tiers.tier_of) | 4803 | 4165 | 13.3 |
| energy | L12 |  | spec | refuse | precision int8-dynamic is not a training precision of the frozen bundle (refuse; tiers.tier_of) | 2894 | 1792 | 38.1 |
| energy | L14 |  | spec | refuse | precision int8-static is not a training precision of the frozen bundle (refuse; tiers.tier_of) | 1698 | 1529 | 10.0 |
| energy | L19 |  | spec | refuse | precision int8-dynamic is not a training precision of the frozen bundle (refuse; tiers.tier_of) | 2949 | 3383 | 14.7 |
| energy | L08 |  | timed | refuse | precision int8-static is not a training precision of the frozen bundle (refuse; tiers.tier_of) | 310.2 | 311 | 0.3 |
| energy | L20 |  | timed | refuse | precision int8-dynamic is not a training precision of the frozen bundle (refuse; tiers.tier_of) | 3038 | 2872 | 5.5 |
| energy | L10 |  | timed | refuse | precision int8-dynamic is not a training precision of the frozen bundle (refuse; tiers.tier_of) | 360.6 | 313 | 13.2 |
| energy | L07 |  | timed | refuse | precision int8-static is not a training precision of the frozen bundle (refuse; tiers.tier_of) | 4803 | 4816 | 0.3 |
| energy | L12 |  | timed | refuse | precision int8-dynamic is not a training precision of the frozen bundle (refuse; tiers.tier_of) | 2894 | 2375 | 17.9 |
| energy | L14 |  | timed | refuse | precision int8-static is not a training precision of the frozen bundle (refuse; tiers.tier_of) | 1698 | 1788 | 5.3 |
| energy | L19 |  | timed | refuse | precision int8-dynamic is not a training precision of the frozen bundle (refuse; tiers.tier_of) | 2949 | 2880 | 2.3 |

## Wide-tier band coverage (exploratory, never gated)

9 of 11 wide rows have the truth inside the widened band.

## P5-b (a mission-3 profile uses both the camera and the radio)

met: 3 scorable M3A cell(s).

## Phase-kind errors (mission cells; percent)

### spec request

| kind | n | median_ape | median_err_pct | truth_J | pred_J | total_err_pct |
|---|---|---|---|---|---|---|
| camera | 15 | 3.5 | -3.462 | 2734 | 2642 | -3.364 |
| idle | 90 | 0.7 | -0.7475 | 2.901e+04 | 2.876e+04 | -0.8665 |
| infer | 90 | 2.0 | 2.034 | 1.078e+04 | 1.095e+04 | 1.602 |
| radio | 15 | 1.1 | 1.114 | 2728 | 2771 | 1.563 |
| swap | 18 | 21.6 | -16.76 | 142.9 | 113.8 | -20.36 |

### timed request

| kind | n | median_ape | median_err_pct | truth_J | pred_J | total_err_pct |
|---|---|---|---|---|---|---|
| camera | 15 | 3.5 | -3.462 | 2734 | 2642 | -3.364 |
| idle | 90 | 0.7 | -0.7475 | 2.901e+04 | 2.876e+04 | -0.8665 |
| infer | 90 | 1.3 | 0.09744 | 1.078e+04 | 1.071e+04 | -0.5947 |
| radio | 15 | 1.1 | 1.114 | 2728 | 2771 | 1.563 |
| swap | 18 | 21.6 | -16.76 | 142.9 | 113.8 | -20.36 |


## Flags from lockbox 6 alone (the LLM holdout is not part of this report; `cli.py battery-ready --round r7` reads every score file)

| flag | ready | gate | passed | value |
|---|---|---|---|---|
| BATTERY_READY_CALIBRATED | False | G-cal | False | not evaluable: lmhold not scored |
| BATTERY_READY_CALIBRATED | False | G-band | False | not evaluable: lmhold not scored |
| BATTERY_READY_CALIBRATED | False | G-peak | False | not evaluable: lmhold not scored |
| BATTERY_READY_CORE | False | G-blind | True | worst 22.4 % vs <= 25.00 % (n 6) |
| BATTERY_READY_CORE | False | G-band | False | coverage 100 % (>= 80 %), median half-width 20.3 % (<= 8.3 %) (n 6) |
| BATTERY_READY_CORE | False | G-peak | False | coverage 89 % (>= 90 %) (n 18) |
| BATTERY_READY_VIT | False | G-blind | False | not evaluable: no gated spec blind-supported rows of group vit |
| BATTERY_READY_VIT | False | G-band | False | not evaluable: no gated spec blind-supported rows of group vit |
| BATTERY_READY_VIT | False | G-peak | False | not evaluable: no gated spec blind-supported rows of group vit |
| BATTERY_READY_LLM | False | G-blind | False | not evaluable: lmhold not scored |
| BATTERY_READY_LLM | False | G-band | False | not evaluable: lmhold not scored |
| BATTERY_READY_LLM | False | G-peak | False | not evaluable: lmhold not scored |
