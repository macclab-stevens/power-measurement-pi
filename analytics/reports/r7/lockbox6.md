prereg_commit 2852555457d39d77853e3e071fb1389ca639de7b plan docs/superpowers/plans/2026-12-04-r7-phase7.md protocol_commit 58d64e524279359f3f97f787b9f9abdea850008f

# Lockbox 6 and mission holdout 3 (R7 Phase 7), scored once

**confirmatory: frozen models, frozen predictions, unchanged code.** Predictions frozen at 2026-12-05 08:10:53 EST; the holdout cells were measured sealed before the freeze (Ruling 82, by the user's decision; sealed manifest sha256 `240e9540f0f5173d6f7bc600d77621c43b40d224f5372acee3a7e1ab6e283224`); 46 cells started before the freeze. M = 0.25. Excluded by `host/p7_exclusions.json`: none. Dropped (not QC-primary, alignment, P5 filters): none.

## Truth (mean energy per image over the scorable cells)

| base_model | imgsz | quant | config_key | n_cells | energy_mJ | latency_ms | mean_P_W |
|---|---|---|---|---|---|---|---|
| alexnet | 224 | fp32 | alexnet|alexnet|fp32|224|1|4|2400|nov2026|hooks=off | 2 | 1418 | 140.2 | 10.11 |
| alexnet | 224 | int8-dynamic | alexnet|torchvision:alexnet_int8d|int8|224|1|4|2000|nov2026|hooks=off | 2 | 397.4 | 41.13 | 9.662 |
| effb3 | 300 | fp32 | effb3|effb3|fp32|300|1|4|1500|nov2026|hooks=off | 2 | 2516 | 367.2 | 6.852 |
| inceptionv3 | 299 | fp32 | inceptionv3|inceptionv3|fp32|299|1|4|2000|nov2026|hooks=off | 2 | 2703 | 278.8 | 9.695 |
| inceptionv3 | 299 | int8-static | inceptionv3|torchvision:inception_v3_int8s|int8|299|1|4|2400|nov2026|hooks=off | 2 | 1867 | 186.7 | 10 |
| maxvitt | 288 | fp32 | maxvitt|maxvitt|fp32|288|1|4|2000|nov2026|hooks=off | 2 | 7317 | 784.6 | 9.325 |
| regnety16 | 224 | fp32 | regnety16|regnety16|fp32|224|1|4|2400|nov2026|hooks=off | 2 | 1363 | 122 | 11.17 |
| resnet101 | 224 | fp32 | resnet101|resnet101|fp32|224|1|4|2000|nov2026|hooks=off | 2 | 3870 | 402 | 9.626 |
| resnet50 | 288 | fp32 | resnet50|resnet50|fp32|288|1|4|2000|nov2026|hooks=off | 2 | 3738 | 396.6 | 9.424 |
| resnext101 | 224 | int8-static | resnext101|torchvision:resnext101_32x8d_int8s|int8|224|1|4|2400|nov2026|hooks=off | 2 | 5265 | 512.7 | 10.27 |
| shufv2x20 | 224 | int8-static | shufv2x20|torchvision:shufflenet_v2_x2_0_int8s|int8|224|1|4|1500|nov2026|hooks=off | 2 | 368.4 | 59.58 | 6.184 |
| swinb | 224 | fp32 | swinb|swinb|fp32|224|1|4|1500|nov2026|hooks=off | 2 | 6022 | 826.3 | 7.289 |
| swint | 256 | int8-dynamic | swint|torchvision:swin_t_int8d|int8|256|1|4|1500|nov2026|hooks=off | 2 | 3468 | 522.8 | 6.633 |
| swinv2s | 224 | fp32 | swinv2s|swinv2s|fp32|224|1|4|2000|nov2026|hooks=off | 2 | 4952 | 501.5 | 9.873 |
| vgg11 | 224 | int8-dynamic | vgg11|torchvision:vgg11_int8d|int8|224|1|4|2400|nov2026|hooks=off | 2 | 3141 | 255.3 | 12.3 |
| vgg16 | 224 | fp32 | vgg16|vgg16|fp32|224|1|4|1500|nov2026|hooks=off | 2 | 6069 | 843.6 | 7.194 |
| vitb16 | 320 | fp32 | vitb16|vitb16|fp32|320|1|4|2400|nov2026|hooks=off | 2 | 1.382e+04 | 965.7 | 14.32 |
| vitb32 | 288 | int8-dynamic | vitb32|torchvision:vit_b_32_int8d|int8|288|1|4|2400|nov2026|hooks=off | 2 | 3199 | 289 | 11.07 |
| wresnet50 | 224 | fp32 | wresnet50|wresnet50|fp32|224|1|4|2400|nov2026|hooks=off | 2 | 5346 | 447.6 | 11.94 |
| yolo12s | 512 | fp32 | yolo12s|yolo12s|fp32|512|1|4|2400|nov2026|hooks=off | 2 | 5558 | 502.1 | 11.07 |

## Energy, per request and tier (percent in APE)

| request | tier | rows | gated | median_ape | max_ape | coverage |
|---|---|---|---|---|---|---|
| spec | blind-supported | 6 | 6 | 12.3 | 21.2 | 100.0 |
| spec | refuse | 7 | 0 |  |  |  |
| spec | wide | 7 | 0 | 20.3 | 71.5 | 71.4 |
| timed | calibrated | 9 | 9 | 9.2 | 14.7 | 22.2 |
| timed | refuse | 7 | 0 |  |  |  |
| timed | wide | 4 | 0 | 12.3 | 19.0 | 100.0 |

## Missions, per request and tier

| request | tier | rows | gated | median_ape | max_ape | coverage |
|---|---|---|---|---|---|---|
| spec | blind-supported | 3 | 3 | 15.0 | 15.2 | 100.0 |
| spec | wide | 3 | 0 | 14.5 | 14.7 | 100.0 |
| timed | calibrated | 3 | 3 | 15.4 | 15.7 | 0.0 |
| timed | wide | 3 | 0 | 15.1 | 15.2 | 0.0 |

## Peaks, per request and tier (coverage = measured peak inside the envelope)

| request | tier | rows | coverage |
|---|---|---|---|
| spec | blind-supported | 16 | 66.7 |
| spec | refuse | 14 | 57.1 |
| spec | wide | 17 | 100.0 |
| timed | calibrated | 22 | 66.7 |
| timed | refuse | 14 | 64.3 |
| timed | wide | 11 | 100.0 |

## Refusals (frozen reason; exploratory APE of the unrestricted prediction: what the refusal avoided)

| kind | id | cell_id | request | tier | reason | truth | pred_unrestricted | ape_unrestricted |
|---|---|---|---|---|---|---|---|---|
| energy | L08 |  | spec | refuse | precision int8-static is not a training precision of the frozen bundle (refuse; tiers.tier_of) | 368.4 | 319.8 | 13.2 |
| energy | L20 |  | spec | refuse | precision int8-dynamic is not a training precision of the frozen bundle (refuse; tiers.tier_of) | 3468 | 1888 | 45.6 |
| energy | L10 |  | spec | refuse | precision int8-dynamic is not a training precision of the frozen bundle (refuse; tiers.tier_of) | 397.4 | 264.8 | 33.4 |
| energy | L07 |  | spec | refuse | precision int8-static is not a training precision of the frozen bundle (refuse; tiers.tier_of) | 5265 | 4165 | 20.9 |
| energy | L12 |  | spec | refuse | precision int8-dynamic is not a training precision of the frozen bundle (refuse; tiers.tier_of) | 3141 | 1792 | 42.9 |
| energy | L14 |  | spec | refuse | precision int8-static is not a training precision of the frozen bundle (refuse; tiers.tier_of) | 1867 | 1529 | 18.1 |
| energy | L19 |  | spec | refuse | precision int8-dynamic is not a training precision of the frozen bundle (refuse; tiers.tier_of) | 3199 | 3383 | 5.8 |
| energy | L08 |  | timed | refuse | precision int8-static is not a training precision of the frozen bundle (refuse; tiers.tier_of) | 368.4 | 311 | 15.6 |
| energy | L20 |  | timed | refuse | precision int8-dynamic is not a training precision of the frozen bundle (refuse; tiers.tier_of) | 3468 | 2872 | 17.2 |
| energy | L10 |  | timed | refuse | precision int8-dynamic is not a training precision of the frozen bundle (refuse; tiers.tier_of) | 397.4 | 313 | 21.2 |
| energy | L07 |  | timed | refuse | precision int8-static is not a training precision of the frozen bundle (refuse; tiers.tier_of) | 5265 | 4816 | 8.5 |
| energy | L12 |  | timed | refuse | precision int8-dynamic is not a training precision of the frozen bundle (refuse; tiers.tier_of) | 3141 | 2375 | 24.4 |
| energy | L14 |  | timed | refuse | precision int8-static is not a training precision of the frozen bundle (refuse; tiers.tier_of) | 1867 | 1788 | 4.2 |
| energy | L19 |  | timed | refuse | precision int8-dynamic is not a training precision of the frozen bundle (refuse; tiers.tier_of) | 3199 | 2880 | 10.0 |

## Wide-tier band coverage (exploratory, never gated)

9 of 11 wide rows have the truth inside the widened band.

## P5-b (a mission-3 profile uses both the camera and the radio)

not met: 0 scorable M3A cell(s).

## Phase-kind errors (mission cells; percent)

### spec request

| kind | n | median_ape | median_err_pct | truth_J | pred_J | total_err_pct |
|---|---|---|---|---|---|---|
| idle | 84 | 16.3 | -16.25 | 3.235e+04 | 2.705e+04 | -16.38 |
| infer | 78 | 10.2 | -10.15 | 1.108e+04 | 1.005e+04 | -9.301 |
| swap | 15 | 23.8 | -23.84 | 155.6 | 107.7 | -30.76 |

### timed request

| kind | n | median_ape | median_err_pct | truth_J | pred_J | total_err_pct |
|---|---|---|---|---|---|---|
| idle | 84 | 16.3 | -16.25 | 3.235e+04 | 2.705e+04 | -16.38 |
| infer | 78 | 11.1 | -11.06 | 1.108e+04 | 9804 | -11.51 |
| swap | 15 | 23.8 | -23.84 | 155.6 | 107.7 | -30.76 |


## Flags from lockbox 6 alone (the LLM holdout is not part of this report; `cli.py battery-ready --round r7` reads every score file)

| flag | ready | gate | passed | value |
|---|---|---|---|---|
| BATTERY_READY_CALIBRATED | False | G-cal | False | not evaluable: lmhold not scored |
| BATTERY_READY_CALIBRATED | False | G-band | False | not evaluable: lmhold not scored |
| BATTERY_READY_CALIBRATED | False | G-peak | False | not evaluable: lmhold not scored |
| BATTERY_READY_CORE | False | G-blind | True | worst 21.2 % vs <= 25.00 % (n 6) |
| BATTERY_READY_CORE | False | G-band | False | NaN or missing in covered (not evaluable for those rows) |
| BATTERY_READY_CORE | False | G-peak | False | NaN or missing in covered (not evaluable for those rows) |
| BATTERY_READY_VIT | False | G-blind | False | not evaluable: no gated spec blind-supported rows of group vit |
| BATTERY_READY_VIT | False | G-band | False | not evaluable: no gated spec blind-supported rows of group vit |
| BATTERY_READY_VIT | False | G-peak | False | not evaluable: no gated spec blind-supported rows of group vit |
| BATTERY_READY_LLM | False | G-blind | False | not evaluable: lmhold not scored |
| BATTERY_READY_LLM | False | G-band | False | not evaluable: lmhold not scored |
| BATTERY_READY_LLM | False | G-peak | False | not evaluable: lmhold not scored |
