prereg_commit 2852555457d39d77853e3e071fb1389ca639de7b plan docs/superpowers/plans/2026-12-04-r7-phase7.md protocol_commit 58d64e524279359f3f97f787b9f9abdea850008f

# LLM holdout and generate missions G1-G3 (R7 Phase 7), scored once

**confirmatory: frozen models, frozen predictions, unchanged code.** Predictions frozen at 2026-12-05T13:11:12+00:00; the holdout cells were measured sealed before the freeze (Ruling 82; sealed manifest sha256 `240e9540f0f5173d6f7bc600d77621c43b40d224f5372acee3a7e1ab6e283224`); every one of the 27 scored cells has the run_meta.json sha256 of its sealed entry (Ruling 102); 0 cells started before the freeze. M = 0.25. Excluded by `host/p7_exclusions.json`: none. Dropped (not QC-primary, alignment): none.

## Truth (mean mJ per token over the scorable cells of a configuration)

| model | quant | seq | gen | cpu_mhz | threads | prefill_mJ_per_token | decode_mJ_per_token | n_cells |
|---|---|---|---|---|---|---|---|---|
| danube3-500m | fp32 | 128 | 32 | 2000 | 4 | 167.7 | 8182 | 2 |
| danube3-500m | fp32 | 256 | 32 | 2400 | 4 | 170.7 | 9589 | 2 |
| danube3-500m | int8-dynamic | 256 | 32 | 2400 | 4 | 152.5 | 1716 | 2 |
| gemma-3-1b | fp32 | 128 | 32 | 2000 | 4 | 335.7 | 1.631e+04 | 2 |
| gemma-3-1b | fp32 | 256 | 32 | 2400 | 4 | 345.9 | 1.918e+04 | 2 |
| gemma-3-1b | int8-dynamic | 256 | 32 | 2400 | 4 | 321.8 | 3255 | 2 |
| llama-160m | fp32 | 256 | 32 | 2400 | 4 | 47.93 | 2769 | 2 |
| llama-160m | int8-dynamic | 128 | 32 | 2000 | 4 | 45.67 | 599.9 | 2 |
| llama-160m | int8-dynamic | 256 | 32 | 2400 | 4 | 48.23 | 678 | 2 |
| qwen3-0.6b | fp32 | 256 | 32 | 2400 | 4 | 228.5 | 1.271e+04 | 2 |
| qwen3-0.6b | int8-dynamic | 128 | 32 | 2000 | 4 | 193.7 | 2261 | 2 |
| qwen3-0.6b | int8-dynamic | 256 | 32 | 2400 | 4 | 208.6 | 2512 | 2 |

## Energy, per request, tier and phase (percent in APE)

| request | tier | phase | rows | gated | median_ape | max_ape | coverage |
|---|---|---|---|---|---|---|---|
| spec | blind-supported | decode | 9 | 0 | 7.9 | 44.6 | 88.9 |
| spec | blind-supported | prefill | 9 | 0 | 8.9 | 20.8 | 100.0 |
| spec | wide | decode | 3 | 0 | 6.0 | 19.1 | 100.0 |
| spec | wide | prefill | 3 | 0 | 6.4 | 12.9 | 100.0 |
| timed | calibrated | decode | 12 | 12 | 1.5 | 7.0 | 100.0 |
| timed | calibrated | prefill | 12 | 12 | 4.1 | 13.6 | 100.0 |

## Missions G1-G3, per request and tier (the calibrated band is the LM LOMO band, Ruling 97)

| request | tier | rows | gated | median_ape | max_ape | coverage |
|---|---|---|---|---|---|---|
| spec | blind-supported | 3 | 0 | 3.7 | 5.5 | 100.0 |
| timed | calibrated | 3 | 3 | 0.4 | 1.8 | 100.0 |

## Peaks, per request and tier (coverage = measured peak inside the envelope)

| request | tier | rows | coverage |
|---|---|---|---|
| spec | blind-supported | 21 | 71.4 |
| spec | wide | 6 | 66.7 |
| timed | calibrated | 27 | 70.4 |

## Exploratory energy rows (never part of a gate; ape of the frozen number and of the unrestricted one)

| id | model | quant | request | phase | tier | truth | pred | ape | pred_unrestricted | ape_unrestricted |
|---|---|---|---|---|---|---|---|---|---|---|
| H01 | danube3-500m | fp32 | spec | prefill | blind-supported | 170.7 | 155.6 | 8.9 | 155.6 | 8.9 |
| H01 | danube3-500m | fp32 | spec | decode | blind-supported | 9589 | 7890 | 17.7 | 7890 | 17.7 |
| H02 | danube3-500m | int8-dynamic | spec | prefill | blind-supported | 152.5 | 154.6 | 1.4 | 154.6 | 1.4 |
| H02 | danube3-500m | int8-dynamic | spec | decode | blind-supported | 1716 | 1851 | 7.9 | 1851 | 7.9 |
| H03 | danube3-500m | fp32 | spec | prefill | blind-supported | 167.7 | 151.4 | 9.7 | 151.4 | 9.7 |
| H03 | danube3-500m | fp32 | spec | decode | blind-supported | 8182 | 7727 | 5.6 | 7727 | 5.6 |
| H04 | llama-160m | fp32 | spec | prefill | blind-supported | 47.93 | 52.86 | 10.3 | 52.86 | 10.3 |
| H04 | llama-160m | fp32 | spec | decode | blind-supported | 2769 | 2902 | 4.8 | 2902 | 4.8 |
| H05 | llama-160m | int8-dynamic | spec | prefill | blind-supported | 48.23 | 58.24 | 20.8 | 58.24 | 20.8 |
| H05 | llama-160m | int8-dynamic | spec | decode | blind-supported | 678 | 980.5 | 44.6 | 980.5 | 44.6 |
| H06 | llama-160m | int8-dynamic | spec | prefill | blind-supported | 45.67 | 54.1 | 18.5 | 54.1 | 18.5 |
| H06 | llama-160m | int8-dynamic | spec | decode | blind-supported | 599.9 | 814.9 | 35.8 | 814.9 | 35.8 |
| H07 | qwen3-0.6b | fp32 | spec | prefill | wide | 228.5 | 199 | 12.9 | 199 | 12.9 |
| H07 | qwen3-0.6b | fp32 | spec | decode | wide | 1.271e+04 | 1.028e+04 | 19.1 | 1.028e+04 | 19.1 |
| H08 | qwen3-0.6b | int8-dynamic | spec | prefill | wide | 208.6 | 195.2 | 6.4 | 195.2 | 6.4 |
| H08 | qwen3-0.6b | int8-dynamic | spec | decode | wide | 2512 | 2472 | 1.6 | 2472 | 1.6 |
| H09 | qwen3-0.6b | int8-dynamic | spec | prefill | wide | 193.7 | 187.1 | 3.4 | 187.1 | 3.4 |
| H09 | qwen3-0.6b | int8-dynamic | spec | decode | wide | 2261 | 2125 | 6.0 | 2125 | 6.0 |
| H10 | gemma-3-1b | fp32 | spec | prefill | blind-supported | 345.9 | 322.2 | 6.8 | 322.2 | 6.8 |
| H10 | gemma-3-1b | fp32 | spec | decode | blind-supported | 1.918e+04 | 1.58e+04 | 17.6 | 1.58e+04 | 17.6 |
| H11 | gemma-3-1b | int8-dynamic | spec | prefill | blind-supported | 321.8 | 310.8 | 3.4 | 310.8 | 3.4 |
| H11 | gemma-3-1b | int8-dynamic | spec | decode | blind-supported | 3255 | 3088 | 5.1 | 3088 | 5.1 |
| H12 | gemma-3-1b | fp32 | spec | prefill | blind-supported | 335.7 | 316.2 | 5.8 | 316.2 | 5.8 |
| H12 | gemma-3-1b | fp32 | spec | decode | blind-supported | 1.631e+04 | 1.58e+04 | 3.1 | 1.58e+04 | 3.1 |

## Refusals (frozen reason; exploratory ape of the unrestricted prediction)

_none_

## P7-2 status of the gated rows (Ruling 94: carried, nothing excluded)

- nominal: 27 rows

## BATTERY_READY_LLM from this holdout alone (the other flags need lockbox 6: `cli.py battery-ready --round r7`)

| gate | passed | value |
|---|---|---|
| G-blind | False | not evaluable: no gated spec blind-supported rows of group llm |
| G-band | False | not evaluable: no gated spec blind-supported rows of group llm |
| G-peak | False | not evaluable: no gated spec blind-supported rows of group llm |
