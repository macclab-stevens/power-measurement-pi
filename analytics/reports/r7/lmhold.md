prereg_commit 2852555457d39d77853e3e071fb1389ca639de7b plan docs/superpowers/plans/2026-12-04-r7-phase7.md protocol_commit 58d64e524279359f3f97f787b9f9abdea850008f

# LLM holdout and generate missions G1-G3 (R7 Phase 7), scored once

**confirmatory: frozen models, frozen predictions, unchanged code.** Predictions frozen at 2026-12-05T13:11:12+00:00; the holdout cells were measured sealed before the freeze (Ruling 82; sealed manifest sha256 `240e9540f0f5173d6f7bc600d77621c43b40d224f5372acee3a7e1ab6e283224`); every one of the 27 scored cells has the run_meta.json sha256 of its sealed entry (Ruling 102); 27 cells started before the freeze. M = 0.25. Excluded by `host/p7_exclusions.json`: none. Dropped (not QC-primary, alignment): none.

## Truth (mean mJ per token over the scorable cells of a configuration)

| model | quant | seq | gen | cpu_mhz | threads | prefill_mJ_per_token | decode_mJ_per_token | n_cells |
|---|---|---|---|---|---|---|---|---|
| danube3-500m | fp32 | 128 | 32 | 2000 | 4 | 182.9 | 9066 | 2 |
| danube3-500m | fp32 | 256 | 32 | 2400 | 4 | 181.9 | 1.04e+04 | 2 |
| danube3-500m | int8-dynamic | 256 | 32 | 2400 | 4 | 165.6 | 1890 | 2 |
| gemma-3-1b | fp32 | 128 | 32 | 2000 | 4 | 365.7 | 1.813e+04 | 2 |
| gemma-3-1b | fp32 | 256 | 32 | 2400 | 4 | 368.3 | 2.103e+04 | 2 |
| gemma-3-1b | int8-dynamic | 256 | 32 | 2400 | 4 | 349 | 3548 | 2 |
| llama-160m | fp32 | 256 | 32 | 2400 | 4 | 51.29 | 3034 | 2 |
| llama-160m | int8-dynamic | 128 | 32 | 2000 | 4 | 51.02 | 680.7 | 2 |
| llama-160m | int8-dynamic | 256 | 32 | 2400 | 4 | 52.73 | 755.2 | 2 |
| qwen3-0.6b | fp32 | 256 | 32 | 2400 | 4 | 242.8 | 1.382e+04 | 2 |
| qwen3-0.6b | int8-dynamic | 128 | 32 | 2000 | 4 | 215.3 | 2530 | 2 |
| qwen3-0.6b | int8-dynamic | 256 | 32 | 2400 | 4 | 227.5 | 2767 | 2 |

## Energy, per request, tier and phase (percent in APE)

| request | tier | phase | rows | gated | median_ape | max_ape | coverage |
|---|---|---|---|---|---|---|---|
| spec | blind-supported | decode | 9 | 0 | 14.8 | 29.8 | 77.8 |
| spec | blind-supported | prefill | 9 | 0 | 10.9 | 17.2 | 100.0 |
| spec | wide | decode | 3 | 0 | 16.0 | 25.6 | 66.7 |
| spec | wide | prefill | 3 | 0 | 14.2 | 18.1 | 100.0 |
| timed | calibrated | decode | 12 | 12 | 9.4 | 14.6 | 100.0 |
| timed | calibrated | prefill | 12 | 12 | 12.0 | 18.9 | 100.0 |

## Missions G1-G3, per request and tier (the calibrated band is the LM LOMO band, Ruling 97)

| request | tier | rows | gated | median_ape | max_ape | coverage |
|---|---|---|---|---|---|---|
| spec | blind-supported | 3 | 0 | 8.4 | 13.4 | 100.0 |
| timed | calibrated | 3 | 3 | 12.0 | 12.5 | 66.7 |

## Peaks, per request and tier (coverage = measured peak inside the envelope)

| request | tier | rows | coverage |
|---|---|---|---|
| spec | blind-supported | 21 | 19.0 |
| spec | wide | 6 | 0.0 |
| timed | calibrated | 27 | 14.8 |

## Exploratory energy rows (never part of a gate; ape of the frozen number and of the unrestricted one)

| id | model | quant | request | phase | tier | truth | pred | ape | pred_unrestricted | ape_unrestricted |
|---|---|---|---|---|---|---|---|---|---|---|
| H01 | danube3-500m | fp32 | spec | prefill | blind-supported | 181.9 | 155.6 | 14.5 | 155.6 | 14.5 |
| H01 | danube3-500m | fp32 | spec | decode | blind-supported | 1.04e+04 | 7890 | 24.1 | 7890 | 24.1 |
| H02 | danube3-500m | int8-dynamic | spec | prefill | blind-supported | 165.6 | 154.6 | 6.7 | 154.6 | 6.7 |
| H02 | danube3-500m | int8-dynamic | spec | decode | blind-supported | 1890 | 1851 | 2.1 | 1851 | 2.1 |
| H03 | danube3-500m | fp32 | spec | prefill | blind-supported | 182.9 | 151.4 | 17.2 | 151.4 | 17.2 |
| H03 | danube3-500m | fp32 | spec | decode | blind-supported | 9066 | 7727 | 14.8 | 7727 | 14.8 |
| H04 | llama-160m | fp32 | spec | prefill | blind-supported | 51.29 | 52.86 | 3.1 | 52.86 | 3.1 |
| H04 | llama-160m | fp32 | spec | decode | blind-supported | 3034 | 2902 | 4.3 | 2902 | 4.3 |
| H05 | llama-160m | int8-dynamic | spec | prefill | blind-supported | 52.73 | 58.24 | 10.5 | 58.24 | 10.5 |
| H05 | llama-160m | int8-dynamic | spec | decode | blind-supported | 755.2 | 980.5 | 29.8 | 980.5 | 29.8 |
| H06 | llama-160m | int8-dynamic | spec | prefill | blind-supported | 51.02 | 54.1 | 6.1 | 54.1 | 6.1 |
| H06 | llama-160m | int8-dynamic | spec | decode | blind-supported | 680.7 | 814.9 | 19.7 | 814.9 | 19.7 |
| H07 | qwen3-0.6b | fp32 | spec | prefill | wide | 242.8 | 199 | 18.1 | 199 | 18.1 |
| H07 | qwen3-0.6b | fp32 | spec | decode | wide | 1.382e+04 | 1.028e+04 | 25.6 | 1.028e+04 | 25.6 |
| H08 | qwen3-0.6b | int8-dynamic | spec | prefill | wide | 227.5 | 195.2 | 14.2 | 195.2 | 14.2 |
| H08 | qwen3-0.6b | int8-dynamic | spec | decode | wide | 2767 | 2472 | 10.7 | 2472 | 10.7 |
| H09 | qwen3-0.6b | int8-dynamic | spec | prefill | wide | 215.3 | 187.1 | 13.1 | 187.1 | 13.1 |
| H09 | qwen3-0.6b | int8-dynamic | spec | decode | wide | 2530 | 2125 | 16.0 | 2125 | 16.0 |
| H10 | gemma-3-1b | fp32 | spec | prefill | blind-supported | 368.3 | 322.2 | 12.5 | 322.2 | 12.5 |
| H10 | gemma-3-1b | fp32 | spec | decode | blind-supported | 2.103e+04 | 1.58e+04 | 24.9 | 1.58e+04 | 24.9 |
| H11 | gemma-3-1b | int8-dynamic | spec | prefill | blind-supported | 349 | 310.8 | 10.9 | 310.8 | 10.9 |
| H11 | gemma-3-1b | int8-dynamic | spec | decode | blind-supported | 3548 | 3088 | 13.0 | 3088 | 13.0 |
| H12 | gemma-3-1b | fp32 | spec | prefill | blind-supported | 365.7 | 316.2 | 13.5 | 316.2 | 13.5 |
| H12 | gemma-3-1b | fp32 | spec | decode | blind-supported | 1.813e+04 | 1.58e+04 | 12.9 | 1.58e+04 | 12.9 |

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
