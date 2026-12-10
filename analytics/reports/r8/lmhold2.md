prereg_commit 8529abced68cea05044164388493d86e3a865a07 plan docs/superpowers/plans/2026-12-06-r8-implementation.md

# LLM holdout 2 and generate missions G4-G6 (R8), scored once

**confirmatory: frozen models, frozen predictions, unchanged code.** 29 scored cells of lmhold2: holdout cells measured after the freeze (tag r8-frozen, commit 53a5ada50f3cd8c2fed2d2e16b4b8ed5601c6911); predictions frozen at 2026-12-07 13:41:15 UTC. M = 0.25.
Excluded by `host/r8_exclusions.json`: none. Dropped (not QC-primary, alignment): none.
Exclusions file sha256: absent. Excluded cells and reasons: none.

## Truth (mean mJ per token over the scorable cells of a configuration)

| model | quant | seq | gen | cpu_mhz | threads | prefill_mJ_per_token | decode_mJ_per_token | n_cells |
|---|---|---|---|---|---|---|---|---|
| gemma3-550m | fp32 | 256 | 32 | 2400 | 4 | 195.6 | 1.051e+04 | 2 |
| gemma3-550m | int8-dynamic | 128 | 32 | 2000 | 4 | 175.1 | 1923 | 2 |
| llama-250m | fp32 | 256 | 32 | 2400 | 4 | 88.12 | 5044 | 2 |
| llama-250m | int8-dynamic | 128 | 32 | 2000 | 4 | 82.31 | 1078 | 2 |
| qwen2-700m | fp32 | 128 | 32 | 2000 | 4 | 233.6 | 1.161e+04 | 2 |
| qwen2-700m | fp32 | 256 | 32 | 2400 | 4 | 235.2 | 1.358e+04 | 2 |
| qwen2-700m | int8-dynamic | 256 | 32 | 1500 | 4 | 198.6 | 2146 | 2 |
| qwen3-430m | fp32 | 128 | 32 | 1500 | 4 | 120.4 | 5691 | 2 |
| qwen3-430m | fp32 | 256 | 32 | 2000 | 4 | 136.7 | 7436 | 2 |
| qwen3-430m | int8-dynamic | 256 | 32 | 2400 | 4 | 152.2 | 1850 | 2 |

## Energy, per request, tier and phase (percent in APE)

| request | tier | phase | rows | gated | median_ape | max_ape | coverage |
|---|---|---|---|---|---|---|---|
| spec | blind-supported | decode | 10 | 10 | 2.9 | 4.5 | 100.0 |
| spec | blind-supported | prefill | 10 | 10 | 3.4 | 9.7 | 100.0 |
| timed | calibrated | decode | 10 | 10 | 1.4 | 5.5 | 100.0 |
| timed | calibrated | prefill | 10 | 10 | 1.6 | 6.6 | 100.0 |

## Missions G4-G6, per request and tier (the band is the LM LOMO band)

| request | tier | rows | gated | median_ape | max_ape | coverage |
|---|---|---|---|---|---|---|
| spec | blind-supported | 9 | 9 | 1.6 | 4.5 | 100.0 |
| timed | calibrated | 9 | 9 | 1.8 | 2.7 | 100.0 |

## Peaks, per request and tier (coverage = measured peak inside the envelope)

| request | tier | rows | coverage |
|---|---|---|---|
| spec | blind-supported | 29 | 100.0 |
| timed | calibrated | 29 | 100.0 |

## Exploratory energy rows (never part of a gate; ape of the frozen number and of the unrestricted one)

_none_

## Refusals (frozen reason; exploratory ape of the unrestricted prediction)

_none_

## P7-2 status of the gated rows (24 h between the latest LM timing record and the first lmhold2 cell; carried, nothing excluded)

- not applicable: 29 rows
- not met: 29 rows

## BATTERY_READY_LLM from this holdout alone (the other flags need lockbox 7: `cli.py battery-ready --round r8`)

| gate | passed | value |
|---|---|---|
| G-blind | True | worst 9.7 % vs <= 25.00 % (n 10); P7-2 status of the rows: not applicable 20 |
| G-band | False | coverage 100 % (>= 80 %), median half-width 8.4 % (<= 8.3 %) (n 9); P7-2 status of the rows: not applicable 9 |
| G-peak | True | coverage 100 % (>= 90 %) (n 29); P7-2 status of the rows: not applicable 29 |
