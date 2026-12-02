# Lockbox 4 and the mission holdout (R5), scored once

**confirmatory: frozen models, frozen predictions, unchanged code.** Predictions frozen at 2026-12-01 22:27:45 EST (`lockbox4_predictions.csv` sha256 `2b27c1603cf1054c`, `mission_predictions.csv` sha256 `18ca6ae8c88534b0`), before any lockbox-4 or mission cell. Configurations: shufv2x15:224@2000 (seen family, similar to shufv2 / shufv2x05), regnety800:224@1500 (seen family, similar to regnetx400), vitl32:224@2400 (seen family, similar to vitb16 / vitb32), densenet121:224@2400 (unseen family, similar to none (new family)), googlenet:224@2000 (unseen family, similar to none (new family)), squeezenet11:224@1500 (unseen family, similar to none (new family)); hooks off, 4 threads, fp32. Interval of record: base-model conformal (`inside_90`). Percent columns are percent.

## Truth

| base_model | imgsz | config_key | n_cells | energy_mJ | latency_ms | mean_P_W |
|---|---|---|---|---|---|---|
| densenet121 | 224 | densenet121|densenet121|fp32|224|1|4|2400|nov2026|hooks=off | 3 | 1920 | 188.8 | 10.17 |
| googlenet | 224 | googlenet|googlenet|fp32|224|1|4|2000|nov2026|hooks=off | 3 | 874.7 | 104.4 | 8.38 |
| regnety800 | 224 | regnety800|regnety800|fp32|224|1|4|1500|nov2026|hooks=off | 3 | 633.4 | 105.8 | 5.984 |
| shufv2x15 | 224 | shufv2x15|shufv2x15|fp32|224|1|4|2000|nov2026|hooks=off | 3 | 364.2 | 46.14 | 7.894 |
| squeezenet11 | 224 | squeezenet11|squeezenet11|fp32|224|1|4|1500|nov2026|hooks=off | 3 | 258.5 | 44.57 | 5.799 |
| vitl32 | 224 | vitl32|vitl32|fp32|224|1|4|2400|nov2026|hooks=off | 3 | 9809 | 938.1 | 10.46 |

## Mode A, every candidate (AUTO is the primary)

| target | candidate | n | mdape | mape | maxape | inside_90 | width |
|---|---|---|---|---|---|---|---|
| energy_mJ | B0Median | 6 | 235.9 | 334.6 | 854.7 | 100.0 | 106.9 |
| energy_mJ | B1MacsProportional | 6 | 24.1 | 24.7 | 46.1 | 100.0 | 10.27 |
| energy_mJ | B2NearestModel | 6 | 36.5 | 51.9 | 121.1 | 83.3 | 3.509 |
| energy_mJ | B3LogLinear | 6 | 39.1 | 45.5 | 83.1 | 83.3 | 3.613 |
| energy_mJ | M1Ridge | 6 | 5.4 | 11.6 | 32.1 | 66.7 | 1.514 |
| energy_mJ | M2Trees | 6 | 35.1 | 31.9 | 51.5 | 66.7 | 2.226 |
| energy_mJ | M3Factored | 6 | 8.8 | 11.9 | 24.8 | 66.7 | 1.416 |
| energy_mJ | M4Physics | 6 | 9.3 | 14.6 | 42.7 | 83.3 | 1.718 |
| energy_mJ | M5Pooled | 6 | 9.4 | 14.4 | 40.8 | 83.3 | 1.646 |
| energy_mJ | AUTO | 6 | 5.4 | 11.6 | 32.1 | 66.7 | 1.514 |
| latency_ms | B0Median | 6 | 173.9 | 256.5 | 545.7 | 100.0 | 83.37 |
| latency_ms | B1MacsProportional | 6 | 23.6 | 24.9 | 50.3 | 100.0 | 10.96 |
| latency_ms | B2NearestModel | 6 | 44.1 | 56.7 | 128.0 | 83.3 | 4.344 |
| latency_ms | B3LogLinear | 6 | 43.1 | 47.7 | 88.6 | 83.3 | 3.915 |
| latency_ms | M1Ridge | 6 | 8.6 | 13.4 | 29.5 | 66.7 | 1.634 |
| latency_ms | M2Trees | 6 | 40.1 | 36.6 | 66.5 | 83.3 | 2.7 |
| latency_ms | M4Physics | 6 | 8.0 | 15.9 | 50.2 | 83.3 | 1.794 |
| latency_ms | M5Pooled | 6 | 8.2 | 15.6 | 48.1 | 83.3 | 1.988 |
| latency_ms | AUTO | 6 | 8.6 | 13.4 | 29.5 | 66.7 | 1.634 |
| mean_P_W | B0Median | 6 | 15.6 | 28.0 | 62.1 | 66.7 | 2.433 |
| mean_P_W | B1MacsProportional | 6 | 3.0 | 4.0 | 8.8 | 100.0 | 1.373 |
| mean_P_W | B2NearestModel | 6 | 4.6 | 6.8 | 21.5 | 83.3 | 1.255 |
| mean_P_W | B3LogLinear | 6 | 2.8 | 4.0 | 13.4 | 83.3 | 1.183 |
| mean_P_W | M1Ridge | 6 | 2.6 | 3.9 | 9.6 | 100.0 | 1.23 |
| mean_P_W | M2Trees | 6 | 2.5 | 3.6 | 8.5 | 83.3 | 1.167 |
| mean_P_W | M4Physics | 6 | 3.8 | 5.1 | 15.0 | 83.3 | 1.137 |
| mean_P_W | M5Pooled | 6 | 3.8 | 5.0 | 14.1 | 83.3 | 1.154 |
| mean_P_W | AUTO | 6 | 3.8 | 5.1 | 15.0 | 83.3 | 1.137 |

## Mode A per configuration (AUTO)

| model | seen_family | imgsz | target | pred | lo90 | hi90 | truth | ape | inside | novelty | flagged |
|---|---|---|---|---|---|---|---|---|---|---|---|
| shufv2x15 | True | 224 | energy_mJ | 350.4 | 284.8 | 431.1 | 364.2 | 3.8 | True | 1.262 | False |
| regnety800 | True | 224 | energy_mJ | 662.9 | 538.7 | 815.6 | 633.4 | 4.7 | True | 0.5646 | False |
| vitl32 | True | 224 | energy_mJ | 7745 | 6294 | 9529 | 9809 | 21.0 | False | 1.212 | False |
| densenet121 | False | 224 | energy_mJ | 1885 | 1532 | 2319 | 1920 | 1.8 | True | 1.073 | False |
| googlenet | False | 224 | energy_mJ | 820.2 | 666.6 | 1009 | 874.7 | 6.2 | True | 2.636 | False |
| squeezenet11 | False | 224 | energy_mJ | 175.6 | 142.7 | 216.1 | 258.5 | 32.1 | False | 2.495 | False |
| shufv2x15 | True | 224 | latency_ms | 46.43 | 36.33 | 59.35 | 46.14 | 0.6 | True | 1.262 | False |
| regnety800 | True | 224 | latency_ms | 116.4 | 91.09 | 148.8 | 105.8 | 10.0 | True | 0.5646 | False |
| vitl32 | True | 224 | latency_ms | 661.8 | 517.8 | 845.8 | 938.1 | 29.5 | False | 1.212 | False |
| densenet121 | False | 224 | latency_ms | 175.1 | 137 | 223.8 | 188.8 | 7.3 | True | 1.073 | False |
| googlenet | False | 224 | latency_ms | 99.55 | 77.89 | 127.2 | 104.4 | 4.6 | True | 2.636 | False |
| squeezenet11 | False | 224 | latency_ms | 32 | 25.03 | 40.9 | 44.57 | 28.2 | False | 2.495 | False |
| shufv2x15 | True | 224 | mean_P_W | 8.238 | 7.727 | 8.783 | 7.894 | 4.4 | True | 1.262 | False |
| regnety800 | True | 224 | mean_P_W | 5.942 | 5.573 | 6.335 | 5.984 | 0.7 | True | 0.5646 | False |
| vitl32 | True | 224 | mean_P_W | 12.02 | 11.28 | 12.82 | 10.46 | 15.0 | False | 1.212 | False |
| densenet121 | False | 224 | mean_P_W | 10.31 | 9.669 | 10.99 | 10.17 | 1.4 | True | 1.073 | False |
| googlenet | False | 224 | mean_P_W | 8.905 | 8.352 | 9.494 | 8.38 | 6.3 | True | 2.636 | False |
| squeezenet11 | False | 224 | mean_P_W | 5.984 | 5.612 | 6.379 | 5.799 | 3.2 | True | 2.495 | False |

## AUTO, seen and unseen families

| target | group | n | n_models | mdape | maxape | inside_90 | n_flagged | all_flagged |
|---|---|---|---|---|---|---|---|---|
| energy_mJ | seen | 3 | 3 | 4.7 | 21.0 | 66.7 | 0 | False |
| energy_mJ | unseen | 3 | 3 | 6.2 | 32.1 | 66.7 | 0 | False |
| latency_ms | seen | 3 | 3 | 10.0 | 29.5 | 66.7 | 0 | False |
| latency_ms | unseen | 3 | 3 | 7.3 | 28.2 | 66.7 | 0 | False |
| mean_P_W | seen | 3 | 3 | 4.4 | 15.0 | 66.7 | 0 | False |
| mean_P_W | unseen | 3 | 3 | 3.2 | 6.3 | 100.0 | 0 | False |

## Deployment calculator (serve phase, predicted duration)

| cell_id | measured_J | predicted_J_oh0 | ape_oh0 | predicted_J_est | ape_est |
|---|---|---|---|---|---|
| lockbox4_densenet121_224_t4_2400_r00 | 29.08 | 28.66 | 1.4 | 28.65 | 1.5 |
| lockbox4_densenet121_224_t4_2400_r01 | 29.07 | 28.66 | 1.4 | 28.65 | 1.4 |
| lockbox4_densenet121_224_t4_2400_r02 | 28.52 | 28.66 | 0.5 | 28.65 | 0.5 |
| lockbox4_googlenet_224_t4_2000_r00 | 17.78 | 17.23 | 3.1 | 17.23 | 3.1 |
| lockbox4_googlenet_224_t4_2000_r01 | 17.5 | 17.23 | 1.5 | 17.23 | 1.5 |
| lockbox4_googlenet_224_t4_2000_r02 | 17.58 | 17.23 | 2.0 | 17.23 | 2.0 |
| lockbox4_regnety800_224_t4_1500_r00 | 14.21 | 14.51 | 2.1 | 14.51 | 2.1 |
| lockbox4_regnety800_224_t4_1500_r01 | 14.1 | 14.51 | 2.9 | 14.51 | 2.9 |
| lockbox4_regnety800_224_t4_1500_r02 | 14.02 | 14.51 | 3.5 | 14.51 | 3.5 |
| lockbox4_shufv2x15_224_t4_2000_r00 | 12.48 | 12.53 | 0.4 | 12.53 | 0.4 |
| lockbox4_shufv2x15_224_t4_2000_r01 | 12.57 | 12.53 | 0.3 | 12.53 | 0.4 |
| lockbox4_shufv2x15_224_t4_2000_r02 | 12.52 | 12.53 | 0.1 | 12.53 | 0.1 |
| lockbox4_squeezenet11_224_t4_1500_r00 | 10.3 | 9.636 | 6.5 | 9.632 | 6.5 |
| lockbox4_squeezenet11_224_t4_1500_r01 | 10.31 | 9.636 | 6.6 | 9.632 | 6.6 |
| lockbox4_squeezenet11_224_t4_1500_r02 | 10.41 | 9.636 | 7.4 | 9.632 | 7.4 |
| lockbox4_vitl32_224_t4_2400_r00 | 110.4 | 87.25 | 21.0 | 87.25 | 21.0 |
| lockbox4_vitl32_224_t4_2400_r01 | 108.9 | 87.25 | 19.9 | 87.25 | 19.9 |
| lockbox4_vitl32_224_t4_2400_r02 | 107 | 87.25 | 18.5 | 87.25 | 18.5 |

## Missions: total energy per cell

| cell_id | profile | truth_J | pred_J | lo_J | hi_J | abs_err_J | ape | inside | half_width_J | rel_half_width | truth_s | pred_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mission_P1_2400_r00 | P1 | 1448 | 1553 | 1381 | 1789 | 104.9 | 7.2 | True | 203.9 | 13.1 | 245.1 | 261 |
| mission_P1_2400_r01 | P1 | 1438 | 1553 | 1381 | 1789 | 114.9 | 8.0 | True | 203.9 | 13.1 | 244.8 | 261 |
| mission_P1_2400_r02 | P1 | 1442 | 1553 | 1381 | 1789 | 110.8 | 7.7 | True | 203.9 | 13.1 | 245.1 | 261 |
| mission_P2_2400_r00 | P2 | 775.7 | 808.1 | 783.3 | 839.7 | 32.36 | 4.2 | False | 28.17 | 3.5 | 157.7 | 158.7 |
| mission_P2_2400_r01 | P2 | 775.2 | 808.1 | 783.3 | 839.7 | 32.88 | 4.2 | False | 28.17 | 3.5 | 157.6 | 158.7 |
| mission_P2_2400_r02 | P2 | 775.2 | 808.1 | 783.3 | 839.7 | 32.91 | 4.2 | False | 28.17 | 3.5 | 157.6 | 158.7 |
| mission_P3_2400_r00 | P3 | 457.4 | 473.3 | 435.3 | 525.4 | 15.93 | 3.5 | True | 45.04 | 9.5 | 77.26 | 79 |
| mission_P3_2400_r01 | P3 | 454.4 | 473.3 | 435.3 | 525.4 | 18.94 | 4.2 | True | 45.04 | 9.5 | 77.12 | 79 |
| mission_P3_2400_r02 | P3 | 451.7 | 473.3 | 435.3 | 525.4 | 21.64 | 4.8 | True | 45.04 | 9.5 | 77.16 | 79 |

## Missions: summary (half-width and error relative to the energy; G4 is hw_over_err)

| group | n | mdape | maxape | coverage | median_half_width | median_abs_error | hw_over_err | median_half_width_J | median_abs_error_J |
|---|---|---|---|---|---|---|---|---|---|
| all | 9 | 4.2 | 8.0 | 66.7 | 9.5 | 4.2 | 2.242 | 45.04 | 32.88 |
| P1 | 3 | 7.7 | 8.0 | 100.0 | 13.1 | 7.7 | 1.708 | 203.9 | 110.8 |
| P2 | 3 | 4.2 | 4.2 | 0.0 | 3.5 | 4.2 | 0.8218 | 28.17 | 32.88 |
| P3 | 3 | 4.2 | 4.8 | 100.0 | 9.5 | 4.2 | 2.282 | 45.04 | 18.94 |

## Missions: error by phase kind

| kind | n | median_ape | median_err_pct | truth_J | pred_J | total_err_pct |
|---|---|---|---|---|---|---|
| idle | 39 | 2.7 | 2.719 | 3559 | 3662 | 2.883 |
| infer | 39 | 0.8 | -0.6751 | 4413 | 4456 | 0.9527 |
| load | 12 | 508.4 | 508.4 | 44.28 | 384.9 | 769.2 |
