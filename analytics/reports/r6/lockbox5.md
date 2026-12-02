# Lockbox 5 and mission holdout 2 (R6), scored once

**confirmatory: frozen models, frozen predictions, unchanged code.** Predictions frozen at 2026-12-02 03:02:56 EST (`lockbox5_predictions.csv` sha256 `7ef363a7308128a7`, `mission2_predictions.csv` sha256 `5e226f8311eba569`), before any lockbox-5 or mission-2 cell. Predictor of record: AUTO_R6. Configurations: yolov8l:640@2000 (seen family, extrapolated, similar to yolov8n / s / m (larger in MACs than any training model)), mnasnet05:224@2400 (seen family, similar to mnasnet10), squeezenet10:224@2000 (seen family, similar to squeezenet11), resnext50:224@1500 (seen family, similar to resnet50 (grouped convolutions are new)), effv2s:224@2400 (seen family, similar to effb0 / b1 / b2 (fused-MBConv is new)), swinv2t:224@2000 (seen family, similar to swint / swins); hooks off, 4 threads, fp32. Interval of record: base-model conformal (`inside_90`). Percent columns are percent.

## Truth

| base_model | imgsz | config_key | n_cells | energy_mJ | latency_ms | mean_P_W |
|---|---|---|---|---|---|---|
| effv2s | 224 | effv2s|effv2s|fp32|224|1|4|2400|nov2026|hooks=off | 3 | 2127 | 205.3 | 10.36 |
| mnasnet05 | 224 | mnasnet05|mnasnet05|fp32|224|1|4|2400|nov2026|hooks=off | 3 | 316.6 | 33.87 | 9.348 |
| resnext50 | 224 | resnext50|resnext50|fp32|224|1|4|1500|nov2026|hooks=off | 3 | 2076 | 339.3 | 6.119 |
| squeezenet10 | 224 | squeezenet10|squeezenet10|fp32|224|1|4|2000|nov2026|hooks=off | 3 | 543.2 | 66.43 | 8.178 |
| swinv2t | 224 | swinv2t|swinv2t|fp32|224|1|4|2000|nov2026|hooks=off | 3 | 2482 | 285.4 | 8.694 |
| yolov8l | 640 | yolov8l|yolov8l|fp32|640|1|4|2000|nov2026|hooks=off | 3 | 2.677e+04 | 2802 | 9.554 |

## Mode A, every candidate (AUTO_R6 is the primary)

| target | candidate | n | mdape | mape | maxape | inside_90 | width |
|---|---|---|---|---|---|---|---|
| energy_mJ | B0Median | 6 | 53.0 | 185.9 | 654.0 | 83.3 | 87.91 |
| energy_mJ | B1MacsProportional | 6 | 23.9 | 37.6 | 100.0 | 83.3 | 10.08 |
| energy_mJ | B2NearestModel | 6 | 12.9 | 18.4 | 45.9 | 100.0 | 3.516 |
| energy_mJ | B3LogLinear | 6 | 15.7 | 23.8 | 69.8 | 100.0 | 3.755 |
| energy_mJ | M1Ridge | 6 | 17.7 | 17.0 | 35.5 | 83.3 | 1.803 |
| energy_mJ | M2Trees | 6 | 12.4 | 10.7 | 22.5 | 100.0 | 2.642 |
| energy_mJ | M3Factored | 6 | 20.1 | 18.8 | 34.7 | 83.3 | 1.8 |
| energy_mJ | M4Physics | 6 | 3.7 | 5.1 | 10.1 | 100.0 | 1.781 |
| energy_mJ | M5Pooled | 6 | 5.7 | 6.0 | 10.9 | 100.0 | 1.949 |
| energy_mJ | AUTO | 6 | 17.7 | 17.0 | 35.5 | 83.3 | 1.803 |
| energy_mJ | AUTO_R6 | 6 | 9.5 | 14.2 | 35.5 | 83.3 | 1.803 |
| latency_ms | B0Median | 6 | 63.5 | 200.0 | 730.8 | 66.7 | 61.79 |
| latency_ms | B1MacsProportional | 6 | 22.5 | 43.1 | 123.2 | 83.3 | 10.96 |
| latency_ms | B2NearestModel | 6 | 14.1 | 20.2 | 50.3 | 100.0 | 4.432 |
| latency_ms | B3LogLinear | 6 | 14.7 | 23.4 | 80.0 | 100.0 | 4.266 |
| latency_ms | M1Ridge | 6 | 16.8 | 18.6 | 38.1 | 83.3 | 2.209 |
| latency_ms | M2Trees | 6 | 11.2 | 9.9 | 22.1 | 100.0 | 2.4 |
| latency_ms | M4Physics | 6 | 6.1 | 5.5 | 10.0 | 100.0 | 2.224 |
| latency_ms | M5Pooled | 6 | 7.6 | 6.4 | 11.6 | 100.0 | 1.869 |
| latency_ms | AUTO | 6 | 16.8 | 18.6 | 38.1 | 83.3 | 2.209 |
| latency_ms | AUTO_R6 | 6 | 12.6 | 16.5 | 38.1 | 83.3 | 2.209 |
| mean_P_W | B0Median | 6 | 8.7 | 14.6 | 53.4 | 100.0 | 2.574 |
| mean_P_W | B1MacsProportional | 6 | 3.6 | 4.5 | 10.4 | 100.0 | 1.37 |
| mean_P_W | B2NearestModel | 6 | 2.1 | 2.8 | 8.9 | 100.0 | 1.271 |
| mean_P_W | B3LogLinear | 6 | 3.5 | 3.7 | 5.7 | 100.0 | 1.179 |
| mean_P_W | M1Ridge | 6 | 3.0 | 3.7 | 8.9 | 100.0 | 1.187 |
| mean_P_W | M2Trees | 6 | 1.7 | 2.5 | 5.3 | 100.0 | 1.186 |
| mean_P_W | M4Physics | 6 | 1.3 | 2.1 | 4.9 | 100.0 | 1.195 |
| mean_P_W | M5Pooled | 6 | 1.8 | 1.9 | 3.7 | 100.0 | 1.175 |
| mean_P_W | AUTO | 6 | 1.7 | 2.5 | 5.3 | 100.0 | 1.186 |
| mean_P_W | AUTO_R6 | 6 | 3.6 | 3.2 | 5.3 | 100.0 | 1.186 |

## Mode A per configuration (AUTO_R6)

| model | seen_family | extrapolated | imgsz | target | pred | lo90 | hi90 | truth | ape | inside | novelty | flagged |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| yolov8l | True | True | 640 | energy_mJ | 2.63e+04 | 1.971e+04 | 3.51e+04 | 2.677e+04 | 1.8 | True | 0.7181 | False |
| mnasnet05 | True | False | 224 | energy_mJ | 319.1 | 237.7 | 428.5 | 316.6 | 0.8 | True | 2.545 | False |
| squeezenet10 | True | False | 224 | energy_mJ | 350.2 | 260.8 | 470.3 | 543.2 | 35.5 | False | 1.046 | False |
| resnext50 | True | False | 224 | energy_mJ | 2029 | 1511 | 2725 | 2076 | 2.3 | True | 0.17 | False |
| effv2s | True | False | 224 | energy_mJ | 2728 | 2032 | 3663 | 2127 | 28.3 | True | 1.221 | False |
| swinv2t | True | False | 224 | energy_mJ | 2898 | 2158 | 3892 | 2482 | 16.8 | True | 0.9418 | False |
| yolov8l | True | True | 640 | latency_ms | 2895 | 1941 | 4317 | 2802 | 3.3 | True | 0.7181 | False |
| mnasnet05 | True | False | 224 | latency_ms | 33.07 | 22.25 | 49.16 | 33.87 | 2.4 | True | 2.545 | False |
| squeezenet10 | True | False | 224 | latency_ms | 41.15 | 27.69 | 61.16 | 66.43 | 38.1 | False | 1.046 | False |
| resnext50 | True | False | 224 | latency_ms | 314.1 | 211.4 | 466.8 | 339.3 | 7.4 | True | 0.17 | False |
| effv2s | True | False | 224 | latency_ms | 267.5 | 180 | 397.5 | 205.3 | 30.3 | True | 1.221 | False |
| swinv2t | True | False | 224 | latency_ms | 336.1 | 226.2 | 499.6 | 285.4 | 17.8 | True | 0.9418 | False |
| yolov8l | True | True | 640 | mean_P_W | 9.086 | 8.31 | 9.933 | 9.554 | 4.9 | True | 0.7181 | False |
| mnasnet05 | True | False | 224 | mean_P_W | 9.239 | 8.482 | 10.06 | 9.348 | 1.2 | True | 2.545 | False |
| squeezenet10 | True | False | 224 | mean_P_W | 8.614 | 7.908 | 9.382 | 8.178 | 5.3 | True | 1.046 | False |
| resnext50 | True | False | 224 | mean_P_W | 6.147 | 5.643 | 6.695 | 6.119 | 0.5 | True | 0.17 | False |
| effv2s | True | False | 224 | mean_P_W | 10.12 | 9.292 | 11.02 | 10.36 | 2.3 | True | 1.221 | False |
| swinv2t | True | False | 224 | mean_P_W | 9.145 | 8.396 | 9.961 | 8.694 | 5.2 | True | 0.9418 | False |

## AUTO_R6, seen and unseen families, and the extrapolated configurations

| target | group | n | n_models | mdape | maxape | inside_90 | n_flagged | all_flagged |
|---|---|---|---|---|---|---|---|---|
| energy_mJ | seen | 6 | 6 | 9.5 | 35.5 | 83.3 | 0 | False |
| latency_ms | seen | 6 | 6 | 12.6 | 38.1 | 83.3 | 0 | False |
| mean_P_W | seen | 6 | 6 | 3.6 | 5.3 | 100.0 | 0 | False |
| energy_mJ | extrapolated | 1 | 1 | 1.8 | 1.8 | 100.0 | 0 | False |
| latency_ms | extrapolated | 1 | 1 | 3.3 | 3.3 | 100.0 | 0 | False |
| mean_P_W | extrapolated | 1 | 1 | 4.9 | 4.9 | 100.0 | 0 | False |

## Extrapolated rows (outside the training MACs range): the guard's M4Physics against AUTO

| model | target | pred | truth | ape | auto_ape | inside |
|---|---|---|---|---|---|---|
| yolov8l | energy_mJ | 2.63e+04 | 2.677e+04 | 1.8 | 18.6 | True |
| yolov8l | latency_ms | 2895 | 2802 | 3.3 | 15.8 | True |
| yolov8l | mean_P_W | 9.086 | 9.554 | 4.9 | 0.7 | True |

## Deployment calculator (serve phase, predicted duration)

| cell_id | measured_J | predicted_J_oh0 | ape_oh0 | predicted_J_est | ape_est |
|---|---|---|---|---|---|
| lockbox5_effv2s_224_t4_2400_r00 | 31.59 | 37.09 | 17.4 | 37.09 | 17.4 |
| lockbox5_effv2s_224_t4_2400_r01 | 30.64 | 37.09 | 21.1 | 37.09 | 21.0 |
| lockbox5_effv2s_224_t4_2400_r02 | 30.7 | 37.09 | 20.8 | 37.09 | 20.8 |
| lockbox5_mnasnet05_224_t4_2400_r00 | 12.64 | 13 | 2.8 | 12.99 | 2.8 |
| lockbox5_mnasnet05_224_t4_2400_r01 | 12.67 | 13 | 2.6 | 12.99 | 2.5 |
| lockbox5_mnasnet05_224_t4_2400_r02 | 12.84 | 13 | 1.3 | 12.99 | 1.2 |
| lockbox5_resnext50_224_t4_1500_r00 | 28.77 | 28.17 | 2.1 | 28.17 | 2.1 |
| lockbox5_resnext50_224_t4_1500_r01 | 29.29 | 28.17 | 3.8 | 28.17 | 3.8 |
| lockbox5_resnext50_224_t4_1500_r02 | 28.34 | 28.17 | 0.6 | 28.17 | 0.6 |
| lockbox5_squeezenet10_224_t4_2000_r00 | 14.23 | 12.53 | 11.9 | 12.53 | 12.0 |
| lockbox5_squeezenet10_224_t4_2000_r01 | 14.35 | 12.53 | 12.7 | 12.53 | 12.7 |
| lockbox5_squeezenet10_224_t4_2000_r02 | 14.4 | 12.53 | 13.0 | 12.53 | 13.0 |
| lockbox5_swinv2t_224_t4_2000_r00 | 33.47 | 38.01 | 13.6 | 38.01 | 13.6 |
| lockbox5_swinv2t_224_t4_2000_r01 | 33.61 | 38.01 | 13.1 | 38.01 | 13.1 |
| lockbox5_swinv2t_224_t4_2000_r02 | 33.46 | 38.01 | 13.6 | 38.01 | 13.6 |
| lockbox5_yolov8l_640_t4_2000_r00 | 280.5 | 272 | 3.0 | 272 | 3.0 |
| lockbox5_yolov8l_640_t4_2000_r01 | 277.3 | 272 | 1.9 | 272 | 1.9 |
| lockbox5_yolov8l_640_t4_2000_r02 | 276.6 | 272 | 1.6 | 272 | 1.6 |

## Missions: total energy per cell

| cell_id | profile | truth_J | pred_J | lo_J | hi_J | abs_err_J | ape | inside | half_width_J | rel_half_width | truth_s | pred_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mission2_Q1_2400_r00 | Q1 | 2371 | 2399 | 2208 | 2697 | 28.25 | 1.2 | True | 244.2 | 10.2 | 418.9 | 422.1 |
| mission2_Q1_2400_r01 | Q1 | 2351 | 2399 | 2208 | 2697 | 47.73 | 2.0 | True | 244.2 | 10.2 | 418.9 | 422.1 |
| mission2_Q1_2400_r02 | Q1 | 2366 | 2399 | 2208 | 2697 | 33.42 | 1.4 | True | 244.2 | 10.2 | 419.1 | 422.1 |
| mission2_Q2_2400_r00 | Q2 | 1001 | 1030 | 993.3 | 1086 | 29.41 | 2.9 | True | 46.3 | 4.5 | 200.9 | 200.4 |
| mission2_Q2_2400_r01 | Q2 | 996.1 | 1030 | 993.3 | 1086 | 34.32 | 3.4 | True | 46.3 | 4.5 | 200.8 | 200.4 |
| mission2_Q2_2400_r02 | Q2 | 1003 | 1030 | 993.3 | 1086 | 27.24 | 2.7 | True | 46.3 | 4.5 | 200.8 | 200.4 |
| mission2_Q3_2000_r00 | Q3 | 1154 | 1158 | 1122 | 1212 | 4.042 | 0.4 | True | 44.83 | 3.9 | 253.1 | 253.4 |
| mission2_Q3_2000_r01 | Q3 | 1153 | 1158 | 1122 | 1212 | 4.793 | 0.4 | True | 44.83 | 3.9 | 253.1 | 253.4 |
| mission2_Q3_2000_r02 | Q3 | 1153 | 1158 | 1122 | 1212 | 5.507 | 0.5 | True | 44.83 | 3.9 | 253.2 | 253.4 |

## Missions: summary by profile (half-width and error relative to the energy; G4 is hw_over_err)

| group | n | mdape | maxape | coverage | median_half_width | median_abs_error | hw_over_err | median_half_width_J | median_abs_error_J |
|---|---|---|---|---|---|---|---|---|---|
| all | 9 | 1.4 | 3.4 | 100.0 | 4.5 | 1.4 | 3.18 | 46.3 | 28.25 |
| Q1 | 3 | 1.4 | 2.0 | 100.0 | 10.2 | 1.4 | 7.206 | 244.2 | 33.42 |
| Q2 | 3 | 2.9 | 3.4 | 100.0 | 4.5 | 2.9 | 1.53 | 46.3 | 29.41 |
| Q3 | 3 | 0.4 | 0.5 | 100.0 | 3.9 | 0.4 | 9.315 | 44.83 | 4.793 |

## Missions: error by phase kind (idle, swap, infer)

| kind | n | median_ape | median_err_pct | truth_J | pred_J | total_err_pct |
|---|---|---|---|---|---|---|
| idle | 45 | 0.4 | 0.2116 | 8934 | 8966 | 0.3579 |
| infer | 42 | 3.8 | 3.846 | 4539 | 4721 | 4.01 |
| swap | 18 | 13.7 | -6.174 | 74.94 | 75.67 | 0.9768 |
