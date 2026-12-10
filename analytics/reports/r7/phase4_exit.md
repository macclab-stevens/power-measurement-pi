protocol_commit 58d64e524279359f3f97f787b9f9abdea850008f plan docs/superpowers/plans/2026-12-03-r7-ingest.md

# Phase 4 exit report (protocol P4): LLMs

pins OK (`check_pins()`). Files: `lm_table.csv` (52 record configurations, with `role`), `lm_lomo.csv` (both variants), `lm_calibrated.csv` (the P4-c pairs), `lm_model.json`, `lm_exploratory.csv` (exploratory), `phase4_exit.csv`.

`lm_table.csv` sha256 `c49cac31de7741a1e12387f480869a0417bd942636ae3926d9e9f0f57184a3a3`. Rows: the P0 record LM cells that are QC-primary; 104 cells, 52 configurations (50 gated, 2 bf16). Record cells dropped as not QC-primary: 0.

## The three criteria

Picked variant **L1**, leave-one-LM-out on the 50 gated configurations (fp32 and int8-dynamic, threads 4). A criterion is met when its unrounded value is <= its bound. Blind LLM quotes stay refused (Ruling 33) whatever the result.

| criterion_id | criterion | statistic | value_pct | bound_pct | status | n |
|---|---|---|---|---|---|---|
| P4-a | decode per token, leave-one-LM-out | MdAPE max(ms, mJ per token) L1 | 12.4573 | 10.0000 | not met | 50 |
| P4-b | prefill per token, leave-one-LM-out | MdAPE max(ms, mJ per token) L1 | 6.1097 | 15.0000 | met | 50 |
| P4-c | calibrated (repeat-latency surrogate) LLM energy per token | MdAPE max(decode, prefill) L1 | 3.2295 | 5.0000 | met | 100 |

- P4-a: 12.4573 % against 10.0 %, **not met**. decode ms per token 12.4573 %, mJ per token 10.6387 %; both must be <= 10.0 %
- P4-b: 6.1097 % against 15.0 %, **met**. prefill ms per token 6.1097 %, mJ per token 4.9725 %; both must be <= 15.0 %
- P4-c: 3.2295 % against 5.0 %, **met**. calibrated (repeat-latency surrogate); decode 1.4248 %, prefill 3.2295 %; each must be <= 5.0 %; 100 pairs per phase; 0 configuration(s) with fewer than two cells not evaluable

P4-c is the calibrated (repeat-latency surrogate): no LM `timing.py` record exists, and the offset between LM timing runs and trace latency is unmeasured. Its latency is the other repeat's trace latency.

## The two variants (leave-one-LM-out, gated rows)

| variant | params | pick_score | decode_ms_md | decode_mJ_md | prefill_ms_md | prefill_mJ_md | decode_mJ_max | prefill_mJ_max |
|---|---|---|---|---|---|---|---|---|
| L0 | {"alpha": 1.0} | 14.991 | 20.793 | 20.129 | 10.937 | 9.853 | 40.573 | 57.717 |
| L1 | {"alpha": 1.0, "per_quant": true} | 7.806 | 12.457 | 10.639 | 6.110 | 4.973 | 43.107 | 61.073 |

Pick rule: the lower mean of (decode energy MdAPE, prefill energy MdAPE); L1 wins only when lower by more than 0.1 point, a tie gives L0. L0 14.9909, L1 7.8056, difference +7.1852: **L1**.

## The picked variant L1: errors

| set | phase | target | n | mdape_pct | maxape_pct |
|---|---|---|---|---|---|
| leave-one-LM-out | decode | ms | 50 | 12.46 | 42.93 |
| leave-one-LM-out | decode | P | 50 | 1.11 | 6.76 |
| leave-one-LM-out | decode | mJ | 50 | 10.64 | 43.11 |
| leave-one-LM-out | prefill | ms | 50 | 6.11 | 65.93 |
| leave-one-LM-out | prefill | P | 50 | 3.21 | 20.89 |
| leave-one-LM-out | prefill | mJ | 50 | 4.97 | 61.07 |
| in-sample | decode | ms | 50 | 8.39 | 28.70 |
| in-sample | decode | P | 50 | 1.10 | 5.74 |
| in-sample | decode | mJ | 50 | 8.34 | 28.24 |
| in-sample | prefill | ms | 50 | 5.70 | 63.96 |
| in-sample | prefill | P | 50 | 3.10 | 20.47 |
| in-sample | prefill | mJ | 50 | 4.74 | 58.62 |

## Band

`band` 0.264878 (90th percentile of the leave-one-LM-out energy APE over both phases), `band_source` "lomo". The in-sample band is not used.

## Coefficients of the final fit (all 50 gated configurations)

```
a[fp32] 9.92115e-07
b[fp32] 3.13817e-06
c[fp32] 66.2492
a[int8-dynamic] 6.35434e-07
b[int8-dynamic] 2.19138e-06
c[int8-dynamic] 50.0655
d[fp32] 6.40191e-08
e[fp32] 0
f[fp32] 0.798814
d[int8-dynamic] 7.0532e-08
e[int8-dynamic] 0
f[int8-dynamic] 1.75633
```

## Breakdown by quant (leave-one-LM-out, L1; MdAPE and MaxAPE in percent)

| quant | n | decode_ms_md | decode_mJ_md | decode_P_md | decode_mJ_max | prefill_ms_md | prefill_mJ_md | prefill_P_md | prefill_mJ_max |
|---|---|---|---|---|---|---|---|---|---|
| fp32 | 25 | 14.36 | 14.93 | 0.61 | 43.11 | 11.94 | 8.73 | 6.48 | 61.07 |
| int8-dynamic | 25 | 8.86 | 6.03 | 2.59 | 16.48 | 3.56 | 2.82 | 2.50 | 12.41 |

## Breakdown by seq (leave-one-LM-out, L1; MdAPE and MaxAPE in percent)

| seq | n | decode_ms_md | decode_mJ_md | decode_P_md | decode_mJ_max | prefill_ms_md | prefill_mJ_md | prefill_P_md | prefill_mJ_max |
|---|---|---|---|---|---|---|---|---|---|
| 32 | 10 | 13.52 | 12.03 | 1.67 | 26.39 | 39.77 | 33.33 | 11.02 | 61.07 |
| 128 | 30 | 11.85 | 10.60 | 1.01 | 43.11 | 3.56 | 3.81 | 2.43 | 25.39 |
| 512 | 10 | 11.83 | 11.36 | 1.10 | 28.12 | 10.07 | 4.49 | 9.14 | 25.41 |

## Breakdown by cpu_mhz (leave-one-LM-out, L1; MdAPE and MaxAPE in percent)

| cpu_mhz | n | decode_ms_md | decode_mJ_md | decode_P_md | decode_mJ_max | prefill_ms_md | prefill_mJ_md | prefill_P_md | prefill_mJ_max |
|---|---|---|---|---|---|---|---|---|---|
| 1500 | 10 | 16.72 | 14.53 | 1.52 | 43.11 | 4.11 | 2.94 | 1.60 | 19.40 |
| 2000 | 10 | 7.23 | 5.70 | 1.01 | 24.75 | 2.75 | 2.38 | 2.06 | 16.65 |
| 2400 | 30 | 12.63 | 11.42 | 1.10 | 28.12 | 8.09 | 5.99 | 5.98 | 61.07 |

## P4-c pairs by quant (calibrated (repeat-latency surrogate))

| quant | phase | n | mdape_pct | maxape_pct |
|---|---|---|---|---|
| fp32 | decode | 50 | 0.92 | 3.50 |
| fp32 | prefill | 50 | 6.32 | 21.76 |
| int8-dynamic | decode | 50 | 2.62 | 7.48 |
| int8-dynamic | prefill | 50 | 2.40 | 8.70 |

## P4-c pairs by seq (calibrated (repeat-latency surrogate))

| seq | phase | n | mdape_pct | maxape_pct |
|---|---|---|---|---|
| 32 | decode | 20 | 1.37 | 6.73 |
| 32 | prefill | 20 | 11.02 | 19.67 |
| 128 | decode | 60 | 1.47 | 6.28 |
| 128 | prefill | 60 | 2.35 | 8.61 |
| 512 | decode | 20 | 1.25 | 7.48 |
| 512 | prefill | 20 | 9.15 | 21.76 |

## P4-c pairs by cpu_mhz (calibrated (repeat-latency surrogate))

| cpu_mhz | phase | n | mdape_pct | maxape_pct |
|---|---|---|---|---|
| 1500 | decode | 20 | 1.25 | 5.32 |
| 1500 | prefill | 20 | 1.76 | 4.43 |
| 2000 | decode | 20 | 2.51 | 4.85 |
| 2000 | prefill | 20 | 2.04 | 8.15 |
| 2400 | decode | 60 | 1.31 | 7.48 |
| 2400 | prefill | 60 | 6.26 | 21.76 |

## Per held-out LM (median energy APE, percent)

| model | ape_decode_mJ | ape_prefill_mJ |
|---|---|---|
| gemma-3-270m | 10.19 | 4.19 |
| qwen2.5-0.5b | 3.89 | 2.07 |
| smollm2-135m | 12.32 | 6.52 |
| smollm2-360m | 14.89 | 6.83 |
| tinyllama-1.1b | 9.68 | 4.90 |

## Exploratory: bf16 configurations (measured against the picked gated fit)

n/a under L1 (bf16 is not a fitted quant).

## Exploratory comparisons (`lm_exploratory.csv`; none enters a fit or a statistic)

- hot-r7lm-vs-r7lmh: 21 cell(s); median relative difference of the per-token measures decode_mJ_per_token +0.72 %, decode_ms_per_token +0.06 %, prefill_mJ_per_token +0.75 %, prefill_ms_per_token -0.09 %; largest |difference| 3.58 %.
- r01-vs-r02: 1 cell(s); median relative difference of the per-token measures decode_mJ_per_token +0.57 %, decode_ms_per_token +1.68 %, prefill_mJ_per_token -0.86 %, prefill_ms_per_token +0.08 %; largest |difference| 1.68 %.
- r7lmh-r01-vs-r7lmhn: 1 cell(s); median relative difference of the per-token measures decode_mJ_per_token -0.92 %, decode_ms_per_token -0.22 %, prefill_mJ_per_token -1.56 %, prefill_ms_per_token -1.13 %; largest |difference| 1.56 %.
- probe-vs-record: 1 cell(s); median relative difference of the per-token measures decode_mJ_per_token -0.36 %, decode_ms_per_token +0.89 %, prefill_mJ_per_token +0.05 %, prefill_ms_per_token -0.17 %; largest |difference| 0.89 %.
- bf16-prediction: picked fit L1: n/a under L1
