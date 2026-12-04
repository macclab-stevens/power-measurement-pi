protocol_commit 58d64e524279359f3f97f787b9f9abdea850008f plan docs/superpowers/plans/2026-12-03-r7-ingest.md

# Phase 3 exit report (protocol P3): int8, fp16 and ViT input sizes

pins OK (`check_pins()`: the four v7 files and host/r7_exclusions.json match the pinned sha256).

table sha256 `de51917289dd37049f6ea7c64be3cbf47902a3562e933712a0ac0f352a27281a` (`mode_a_configs_r7.csv`)

| run | split | target | grids | run_id | wall_s |
|---|---|---|---|---|---|
| 1 | S-LOMO | energy_mJ | r7 | 8472e701d4aa4c398fa03270d6163a87 | 3997.6 |
| 2 | S-LOMO | mean_P_W | r7 | e3c798173fb94955918ac5bd4379dae7 | 1674.4 |
| 3 | S-LVO | energy_mJ | r7 | 479ba8a734a3432faac3e7a5718fd279 | 360.5 |
| 4 | S-LVO | mean_P_W | r7 | aa8ff0669bad4583b834d092765c4685 | 147.9 |
| 5 | S-LOMO | latency_ms | r7 | 1f0c9c17134f49dcb55c4419863a9fa4 | 1215.9 |
| 6 | S-LVO | latency_ms | r7 | 8da2aea7ae834aa0a9d3e557a36926e5 | 143.9 |
| 7 | S-LOMO | energy_mJ | r6 | f0220d9a41074bf682c1400312af54ec | 3714.7 |
| 8 | S-LOMO | mean_P_W | r6 | 351a82d0672942cebeab149f393ab7f2 | 1337.2 |

## Feature notes (rulings before any fit)

- `params` (and `log_params`, `weight_bytes`) are whole-model counts: the parameters the inference forward reads (Ruling 55, with 55b and 55c; `static_params_r7.csv`, `params_basis="total"`). The layer table's count is kept as `params_layer`.
- The int8 share `quant_mac_share` is the quantized layers' fraction of whole-model MACs (Ruling S6/9, `share_basis="total"`).

## The two criteria

Met when the unrounded value is <= the bound. A miss changes nothing in the quote path (protocol P3 On a miss).

| criterion_id | criterion | statistic | value_pct | bound_pct | status | n | evidence |
|---|---|---|---|---|---|---|---|
| P3-a | int8 energy, S-LOMO | MdAPE AUTO_R6 | 15.2574 | 10.0000 | not met | 36 | run 1 8472e701d4aa4c398fa03270d6163a87 |
| P3-b | ViT power worst, S-LOMO | MaxAPE M4Physics | 13.8481 | 8.0000 | not met | 28 | run 2 e3c798173fb94955918ac5bd4379dae7 |

- P3-a: MdAPE AUTO_R6 15.2574 % against 10.0 %, **not met**, n 36. AUTO_R6 on the int8 rows of run 1; n 36 (expected 36); worst row mbv3l|torchvision:mobilenet_v3_large_int8s|int8|224|1|4|2400|nov2026|hooks=off
- P3-b: MaxAPE M4Physics 13.8481 % against 8.0 %, **not met**, n 28. M4Physics on the ViT set rows of run 2; n 28 (expected 28); worst row vitb16|vitb16|fp32|384|1|4|2400|nov2026|hooks=off

## Per precision, per split (AUTO_R6 and M4Physics, r7 grids)

### S-LOMO energy_mJ (run 1)

| candidate | group | n | mdape_pct | maxape_pct | worst_config |
|---|---|---|---|---|---|
| AUTO_R6 | all | 153 | 9.48 | 107.85 | mbv3l|torchvision:mobilenet_v3_large_int8s|int8|224|1|4|2400|nov2026|hooks=off |
| AUTO_R6 | fp32 | 113 | 8.40 | 45.16 | swint|swint|fp32|288|1|4|1500|nov2026|hooks=off |
| AUTO_R6 | fp16 | 4 | 24.83 | 76.48 | resnet18|torchvision:resnet18_fp16|fp16|224|1|4|2400|nov2026|hooks=off |
| AUTO_R6 | int8 | 36 | 15.26 | 107.85 | mbv3l|torchvision:mobilenet_v3_large_int8s|int8|224|1|4|2400|nov2026|hooks=off |
| M4Physics | all | 153 | 18.87 | 213.24 | resnet18|torchvision:resnet18_fp16|fp16|224|1|4|2400|nov2026|hooks=off |
| M4Physics | fp32 | 113 | 15.60 | 117.04 | vitb16|vitb16|fp32|384|1|4|1500|nov2026|hooks=off |
| M4Physics | fp16 | 4 | 45.12 | 213.24 | resnet18|torchvision:resnet18_fp16|fp16|224|1|4|2400|nov2026|hooks=off |
| M4Physics | int8 | 36 | 23.73 | 208.21 | mbv2|torchvision:mobilenet_v2_int8s|int8|224|1|4|1500|nov2026|hooks=off |

### S-LOMO mean_P_W (run 2)

| candidate | group | n | mdape_pct | maxape_pct | worst_config |
|---|---|---|---|---|---|
| AUTO_R6 | all | 153 | 2.42 | 36.66 | yolo11n|yolo11n|fp32|960|1|1|2400|nov2026|hooks=off |
| AUTO_R6 | fp32 | 113 | 2.20 | 36.66 | yolo11n|yolo11n|fp32|960|1|1|2400|nov2026|hooks=off |
| AUTO_R6 | fp16 | 4 | 2.56 | 4.22 | resnet18|torchvision:resnet18_fp16|fp16|224|1|4|2400|nov2026|hooks=off |
| AUTO_R6 | int8 | 36 | 2.91 | 8.24 | mbv3l|torchvision:mobilenet_v3_large_int8s|int8|224|1|4|2400|nov2026|hooks=off |
| M4Physics | all | 153 | 2.10 | 13.85 | vitb16|vitb16|fp32|384|1|4|2400|nov2026|hooks=off |
| M4Physics | fp32 | 113 | 2.35 | 13.85 | vitb16|vitb16|fp32|384|1|4|2400|nov2026|hooks=off |
| M4Physics | fp16 | 4 | 1.35 | 2.09 | resnet18|torchvision:resnet18_fp16|fp16|224|1|4|2400|nov2026|hooks=off |
| M4Physics | int8 | 36 | 1.77 | 5.54 | vitb16|torchvision:vit_b_16_int8d|int8|224|1|4|2400|nov2026|hooks=off |

### S-LOMO latency_ms (run 5)

| candidate | group | n | mdape_pct | maxape_pct | worst_config |
|---|---|---|---|---|---|
| AUTO_R6 | all | 153 | 9.46 | 96.56 | mbv2|torchvision:mobilenet_v2_int8s|int8|224|1|4|2400|nov2026|hooks=off |
| AUTO_R6 | fp32 | 113 | 8.50 | 36.89 | mbv2|mbv2|fp32|224|1|4|2400|nov2026|hooks=off |
| AUTO_R6 | fp16 | 4 | 25.37 | 72.76 | resnet18|torchvision:resnet18_fp16|fp16|224|1|4|2400|nov2026|hooks=off |
| AUTO_R6 | int8 | 36 | 14.31 | 96.56 | mbv2|torchvision:mobilenet_v2_int8s|int8|224|1|4|2400|nov2026|hooks=off |
| M4Physics | all | 153 | 20.62 | 217.14 | mbv2|torchvision:mobilenet_v2_int8s|int8|224|1|4|2400|nov2026|hooks=off |
| M4Physics | fp32 | 113 | 18.02 | 135.87 | vitb16|vitb16|fp32|384|1|4|1500|nov2026|hooks=off |
| M4Physics | fp16 | 4 | 45.12 | 206.83 | resnet18|torchvision:resnet18_fp16|fp16|224|1|4|2400|nov2026|hooks=off |
| M4Physics | int8 | 36 | 25.30 | 217.14 | mbv2|torchvision:mobilenet_v2_int8s|int8|224|1|4|2400|nov2026|hooks=off |

### S-LVO energy_mJ (run 3)

| candidate | group | n | mdape_pct | maxape_pct | worst_config |
|---|---|---|---|---|---|
| AUTO_R6 | all | 40 | 20.10 | 150.17 | mbv2|torchvision:mobilenet_v2_int8s|int8|224|1|4|2400|nov2026|hooks=off |
| AUTO_R6 | fp16 | 4 | 38.22 | 54.97 | resnet18|torchvision:resnet18_fp16|fp16|224|1|4|2400|nov2026|hooks=off |
| AUTO_R6 | int8 | 36 | 19.41 | 150.17 | mbv2|torchvision:mobilenet_v2_int8s|int8|224|1|4|2400|nov2026|hooks=off |
| M4Physics | all | 40 | 24.17 | 213.29 | resnet18|torchvision:resnet18_fp16|fp16|224|1|4|2400|nov2026|hooks=off |
| M4Physics | fp16 | 4 | 44.00 | 213.29 | resnet18|torchvision:resnet18_fp16|fp16|224|1|4|2400|nov2026|hooks=off |
| M4Physics | int8 | 36 | 22.95 | 206.31 | mbv2|torchvision:mobilenet_v2_int8s|int8|224|1|4|1500|nov2026|hooks=off |

### S-LVO mean_P_W (run 4)

| candidate | group | n | mdape_pct | maxape_pct | worst_config |
|---|---|---|---|---|---|
| AUTO_R6 | all | 40 | 2.07 | 8.52 | vitb16|torchvision:vit_b_16_int8d|int8|224|1|4|2400|nov2026|hooks=off |
| AUTO_R6 | fp16 | 4 | 2.73 | 5.07 | resnet18|torchvision:resnet18_fp16|fp16|224|1|4|2400|nov2026|hooks=off |
| AUTO_R6 | int8 | 36 | 2.07 | 8.52 | vitb16|torchvision:vit_b_16_int8d|int8|224|1|4|2400|nov2026|hooks=off |
| M4Physics | all | 40 | 1.70 | 4.63 | yolov8s|yolov8s_int8s|int8|640|1|4|2000|nov2026|hooks=off |
| M4Physics | fp16 | 4 | 1.23 | 1.87 | resnet18|torchvision:resnet18_fp16|fp16|224|1|4|2400|nov2026|hooks=off |
| M4Physics | int8 | 36 | 2.18 | 4.63 | yolov8s|yolov8s_int8s|int8|640|1|4|2000|nov2026|hooks=off |

### S-LVO latency_ms (run 6)

| candidate | group | n | mdape_pct | maxape_pct | worst_config |
|---|---|---|---|---|---|
| AUTO_R6 | all | 40 | 18.72 | 152.79 | mbv2|torchvision:mobilenet_v2_int8s|int8|224|1|4|2400|nov2026|hooks=off |
| AUTO_R6 | fp16 | 4 | 35.60 | 44.96 | resnet18|torchvision:resnet18_fp16|fp16|224|1|4|2400|nov2026|hooks=off |
| AUTO_R6 | int8 | 36 | 17.62 | 152.79 | mbv2|torchvision:mobilenet_v2_int8s|int8|224|1|4|2400|nov2026|hooks=off |
| M4Physics | all | 40 | 25.20 | 216.41 | mbv2|torchvision:mobilenet_v2_int8s|int8|224|1|4|2400|nov2026|hooks=off |
| M4Physics | fp16 | 4 | 43.96 | 207.57 | resnet18|torchvision:resnet18_fp16|fp16|224|1|4|2400|nov2026|hooks=off |
| M4Physics | int8 | 36 | 24.54 | 216.41 | mbv2|torchvision:mobilenet_v2_int8s|int8|224|1|4|2400|nov2026|hooks=off |

## Further breakdowns (int8 kind, row origin, ViT sets, new sizes)

### run 1 (energy_mJ)

| candidate | group | n | mdape_pct | maxape_pct | worst_config |
|---|---|---|---|---|---|
| AUTO_R6 | int8-static | 28 | 14.05 | 107.85 | mbv3l|torchvision:mobilenet_v3_large_int8s|int8|224|1|4|2400|nov2026|hooks=off |
| AUTO_R6 | int8-dynamic | 8 | 16.86 | 35.36 | vitb16|torchvision:vit_b_16_int8d|int8|224|1|4|1500|nov2026|hooks=off |
| AUTO_R6 | origin R6 | 103 | 8.58 | 38.02 | swint|swint|fp32|224|1|4|1500|nov2026|hooks=off |
| AUTO_R6 | origin v7 | 50 | 15.09 | 107.85 | mbv3l|torchvision:mobilenet_v3_large_int8s|int8|224|1|4|2400|nov2026|hooks=off |
| AUTO_R6 | ViT set | 28 | 14.73 | 45.16 | swint|swint|fp32|288|1|4|1500|nov2026|hooks=off |
| AUTO_R6 | vit-only | 15 | 9.41 | 35.36 | vitb16|torchvision:vit_b_16_int8d|int8|224|1|4|1500|nov2026|hooks=off |
| AUTO_R6 | new sizes | 6 | 13.99 | 45.16 | swint|swint|fp32|288|1|4|1500|nov2026|hooks=off |
| M4Physics | int8-static | 28 | 21.74 | 208.21 | mbv2|torchvision:mobilenet_v2_int8s|int8|224|1|4|1500|nov2026|hooks=off |
| M4Physics | int8-dynamic | 8 | 31.12 | 38.19 | vitb32|torchvision:vit_b_32_int8d|int8|224|1|4|2400|nov2026|hooks=off |
| M4Physics | origin R6 | 103 | 17.82 | 95.74 | vitb16|vitb16|fp32|224|1|4|1500|nov2026|hooks=off |
| M4Physics | origin v7 | 50 | 22.15 | 213.24 | resnet18|torchvision:resnet18_fp16|fp16|224|1|4|2400|nov2026|hooks=off |
| M4Physics | ViT set | 28 | 29.65 | 117.04 | vitb16|vitb16|fp32|384|1|4|1500|nov2026|hooks=off |
| M4Physics | vit-only | 15 | 38.19 | 117.04 | vitb16|vitb16|fp32|384|1|4|1500|nov2026|hooks=off |
| M4Physics | new sizes | 6 | 68.33 | 117.04 | vitb16|vitb16|fp32|384|1|4|1500|nov2026|hooks=off |

### run 2 (mean_P_W)

| candidate | group | n | mdape_pct | maxape_pct | worst_config |
|---|---|---|---|---|---|
| AUTO_R6 | int8-static | 28 | 3.04 | 8.24 | mbv3l|torchvision:mobilenet_v3_large_int8s|int8|224|1|4|2400|nov2026|hooks=off |
| AUTO_R6 | int8-dynamic | 8 | 1.50 | 6.50 | vitb16|torchvision:vit_b_16_int8d|int8|224|1|4|2400|nov2026|hooks=off |
| AUTO_R6 | origin R6 | 103 | 1.96 | 36.66 | yolo11n|yolo11n|fp32|960|1|1|2400|nov2026|hooks=off |
| AUTO_R6 | origin v7 | 50 | 3.52 | 15.69 | vitb16|vitb16|fp32|384|1|4|2400|nov2026|hooks=off |
| AUTO_R6 | ViT set | 28 | 5.25 | 15.69 | vitb16|vitb16|fp32|384|1|4|2400|nov2026|hooks=off |
| AUTO_R6 | vit-only | 15 | 6.92 | 15.69 | vitb16|vitb16|fp32|384|1|4|2400|nov2026|hooks=off |
| AUTO_R6 | new sizes | 6 | 9.53 | 15.69 | vitb16|vitb16|fp32|384|1|4|2400|nov2026|hooks=off |
| M4Physics | int8-static | 28 | 2.07 | 5.29 | googlenet|torchvision:googlenet_int8s|int8|224|1|4|2400|nov2026|hooks=off |
| M4Physics | int8-dynamic | 8 | 1.02 | 5.54 | vitb16|torchvision:vit_b_16_int8d|int8|224|1|4|2400|nov2026|hooks=off |
| M4Physics | origin R6 | 103 | 2.35 | 11.66 | vitl32|vitl32|fp32|224|1|4|2400|nov2026|hooks=off |
| M4Physics | origin v7 | 50 | 1.77 | 13.85 | vitb16|vitb16|fp32|384|1|4|2400|nov2026|hooks=off |
| M4Physics | ViT set | 28 | 2.91 | 13.85 | vitb16|vitb16|fp32|384|1|4|2400|nov2026|hooks=off |
| M4Physics | vit-only | 15 | 6.75 | 13.85 | vitb16|vitb16|fp32|384|1|4|2400|nov2026|hooks=off |
| M4Physics | new sizes | 6 | 7.37 | 13.85 | vitb16|vitb16|fp32|384|1|4|2400|nov2026|hooks=off |

## Losers: every candidate on the criterion rows

### P3-a: run 1, group int8 (sorted by mdape_pct)

| candidate | n | mdape_pct | maxape_pct | worst_config |
|---|---|---|---|---|
| M3Factored | 36 | 13.76 | 111.35 | mbv3l|torchvision:mobilenet_v3_large_int8s|int8|224|1|4|2400|nov2026|hooks=off |
| M1Ridge | 36 | 15.26 | 107.85 | mbv3l|torchvision:mobilenet_v3_large_int8s|int8|224|1|4|2400|nov2026|hooks=off |
| AUTO | 36 | 15.26 | 107.85 | mbv3l|torchvision:mobilenet_v3_large_int8s|int8|224|1|4|2400|nov2026|hooks=off |
| STACK | 36 | 15.26 | 127.32 | mbv2|torchvision:mobilenet_v2_int8s|int8|224|1|4|2400|nov2026|hooks=off |
| AUTO_R4 | 36 | 15.26 | 127.32 | mbv2|torchvision:mobilenet_v2_int8s|int8|224|1|4|2400|nov2026|hooks=off |
| AUTO_R6 | 36 | 15.26 | 107.85 | mbv3l|torchvision:mobilenet_v3_large_int8s|int8|224|1|4|2400|nov2026|hooks=off |
| ENS | 36 | 17.47 | 150.69 | mbv2|torchvision:mobilenet_v2_int8s|int8|224|1|4|2400|nov2026|hooks=off |
| M2Trees | 36 | 19.05 | 106.63 | resnet18|torchvision:resnet18_int8s|int8|224|1|4|2000|nov2026|hooks=off |
| B2NearestModel | 36 | 21.14 | 57.78 | mbv2|torchvision:mobilenet_v2_int8s|int8|224|1|4|2000|nov2026|hooks=off |
| M5Pooled | 36 | 21.26 | 239.27 | mbv2|torchvision:mobilenet_v2_int8s|int8|224|1|4|2400|nov2026|hooks=off |
| M4Physics | 36 | 23.73 | 208.21 | mbv2|torchvision:mobilenet_v2_int8s|int8|224|1|4|1500|nov2026|hooks=off |
| B1MacsProportional | 36 | 40.56 | 153.92 | resnet50|torchvision:resnet50_int8s|int8|224|1|4|2400|nov2026|hooks=off |
| B3LogLinear | 36 | 41.02 | 106.42 | resnet18|torchvision:resnet18_int8s|int8|224|1|4|2400|nov2026|hooks=off |
| B0Median | 36 | 67.77 | 1299.14 | mbv2|torchvision:mobilenet_v2_int8s|int8|224|1|4|1500|nov2026|hooks=off |

### P3-b: run 2, group ViT set (sorted by maxape_pct)

| candidate | n | mdape_pct | maxape_pct | worst_config |
|---|---|---|---|---|
| M1Ridge | 28 | 2.79 | 12.12 | vitb16|vitb16|fp32|384|1|4|2400|nov2026|hooks=off |
| STACK | 28 | 2.21 | 12.55 | vitb16|vitb16|fp32|384|1|4|2400|nov2026|hooks=off |
| ENS | 28 | 2.93 | 12.99 | vitb16|vitb16|fp32|384|1|4|2400|nov2026|hooks=off |
| M4Physics | 28 | 2.91 | 13.85 | vitb16|vitb16|fp32|384|1|4|2400|nov2026|hooks=off |
| B3LogLinear | 28 | 2.94 | 15.69 | vitb16|vitb16|fp32|384|1|4|2400|nov2026|hooks=off |
| M2Trees | 28 | 4.41 | 15.69 | vitb16|vitb16|fp32|384|1|4|2400|nov2026|hooks=off |
| AUTO | 28 | 5.25 | 15.69 | vitb16|vitb16|fp32|384|1|4|2400|nov2026|hooks=off |
| AUTO_R4 | 28 | 4.95 | 15.69 | vitb16|vitb16|fp32|384|1|4|2400|nov2026|hooks=off |
| AUTO_R6 | 28 | 5.25 | 15.69 | vitb16|vitb16|fp32|384|1|4|2400|nov2026|hooks=off |
| M5Pooled | 28 | 4.79 | 20.44 | vitb16|vitb16|fp32|384|1|4|2400|nov2026|hooks=off |
| B2NearestModel | 28 | 8.54 | 21.54 | vitb16|vitb16|fp32|384|1|4|2400|nov2026|hooks=off |
| B1MacsProportional | 28 | 5.57 | 26.87 | vitb16|vitb16|fp32|384|1|4|2400|nov2026|hooks=off |
| B0Median | 28 | 23.53 | 55.22 | swint|torchvision:swin_t_int8d|int8|224|1|4|1500|nov2026|hooks=off |

### Every candidate, all rows, runs 1-8

| run | split | target | grids | candidate | n | mdape_pct | maxape_pct |
|---|---|---|---|---|---|---|---|
| 1 | S-LOMO | energy_mJ | r7 | STACK | 153 | 9.41 | 127.32 |
| 1 | S-LOMO | energy_mJ | r7 | M1Ridge | 153 | 9.48 | 107.85 |
| 1 | S-LOMO | energy_mJ | r7 | AUTO_R4 | 153 | 9.48 | 127.32 |
| 1 | S-LOMO | energy_mJ | r7 | AUTO_R6 | 153 | 9.48 | 107.85 |
| 1 | S-LOMO | energy_mJ | r7 | AUTO | 153 | 9.76 | 107.85 |
| 1 | S-LOMO | energy_mJ | r7 | M3Factored | 153 | 11.17 | 111.35 |
| 1 | S-LOMO | energy_mJ | r7 | ENS | 153 | 11.79 | 150.69 |
| 1 | S-LOMO | energy_mJ | r7 | M2Trees | 153 | 14.82 | 127.02 |
| 1 | S-LOMO | energy_mJ | r7 | M5Pooled | 153 | 15.04 | 239.27 |
| 1 | S-LOMO | energy_mJ | r7 | M4Physics | 153 | 18.87 | 213.24 |
| 1 | S-LOMO | energy_mJ | r7 | B2NearestModel | 153 | 23.99 | 458.37 |
| 1 | S-LOMO | energy_mJ | r7 | B3LogLinear | 153 | 25.83 | 310.58 |
| 1 | S-LOMO | energy_mJ | r7 | B1MacsProportional | 153 | 36.50 | 171.71 |
| 1 | S-LOMO | energy_mJ | r7 | B0Median | 153 | 69.72 | 1299.14 |
| 2 | S-LOMO | mean_P_W | r7 | ENS | 153 | 1.77 | 12.99 |
| 2 | S-LOMO | mean_P_W | r7 | STACK | 153 | 1.88 | 12.55 |
| 2 | S-LOMO | mean_P_W | r7 | M4Physics | 153 | 2.10 | 13.85 |
| 2 | S-LOMO | mean_P_W | r7 | M1Ridge | 153 | 2.18 | 12.12 |
| 2 | S-LOMO | mean_P_W | r7 | M2Trees | 153 | 2.24 | 36.66 |
| 2 | S-LOMO | mean_P_W | r7 | AUTO_R4 | 153 | 2.25 | 36.66 |
| 2 | S-LOMO | mean_P_W | r7 | M5Pooled | 153 | 2.38 | 20.44 |
| 2 | S-LOMO | mean_P_W | r7 | AUTO_R6 | 153 | 2.42 | 36.66 |
| 2 | S-LOMO | mean_P_W | r7 | AUTO | 153 | 2.43 | 36.66 |
| 2 | S-LOMO | mean_P_W | r7 | B3LogLinear | 153 | 2.57 | 15.69 |
| 2 | S-LOMO | mean_P_W | r7 | B2NearestModel | 153 | 3.25 | 39.87 |
| 2 | S-LOMO | mean_P_W | r7 | B1MacsProportional | 153 | 5.92 | 38.65 |
| 2 | S-LOMO | mean_P_W | r7 | B0Median | 153 | 14.56 | 74.55 |
| 3 | S-LVO | energy_mJ | r7 | M2Trees | 40 | 16.83 | 148.90 |
| 3 | S-LVO | energy_mJ | r7 | STACK | 40 | 17.48 | 164.98 |
| 3 | S-LVO | energy_mJ | r7 | M5Pooled | 40 | 17.97 | 235.44 |
| 3 | S-LVO | energy_mJ | r7 | M1Ridge | 40 | 18.28 | 152.96 |
| 3 | S-LVO | energy_mJ | r7 | ENS | 40 | 19.85 | 177.58 |
| 3 | S-LVO | energy_mJ | r7 | AUTO | 40 | 20.10 | 150.17 |
| 3 | S-LVO | energy_mJ | r7 | AUTO_R4 | 40 | 20.10 | 150.17 |
| 3 | S-LVO | energy_mJ | r7 | AUTO_R6 | 40 | 20.10 | 150.17 |
| 3 | S-LVO | energy_mJ | r7 | M3Factored | 40 | 20.87 | 150.17 |
| 3 | S-LVO | energy_mJ | r7 | B2NearestModel | 40 | 24.00 | 458.37 |
| 3 | S-LVO | energy_mJ | r7 | M4Physics | 40 | 24.17 | 213.29 |
| 3 | S-LVO | energy_mJ | r7 | B3LogLinear | 40 | 41.50 | 308.43 |
| 3 | S-LVO | energy_mJ | r7 | B1MacsProportional | 40 | 41.90 | 169.52 |
| 3 | S-LVO | energy_mJ | r7 | B0Median | 40 | 69.08 | 1270.80 |
| 4 | S-LVO | mean_P_W | r7 | B2NearestModel | 40 | 1.43 | 8.90 |
| 4 | S-LVO | mean_P_W | r7 | M4Physics | 40 | 1.70 | 4.63 |
| 4 | S-LVO | mean_P_W | r7 | ENS | 40 | 1.81 | 4.62 |
| 4 | S-LVO | mean_P_W | r7 | STACK | 40 | 1.92 | 4.62 |
| 4 | S-LVO | mean_P_W | r7 | AUTO | 40 | 2.07 | 8.52 |
| 4 | S-LVO | mean_P_W | r7 | AUTO_R6 | 40 | 2.07 | 8.52 |
| 4 | S-LVO | mean_P_W | r7 | M1Ridge | 40 | 2.08 | 5.34 |
| 4 | S-LVO | mean_P_W | r7 | B3LogLinear | 40 | 2.13 | 8.10 |
| 4 | S-LVO | mean_P_W | r7 | M2Trees | 40 | 2.19 | 8.52 |
| 4 | S-LVO | mean_P_W | r7 | AUTO_R4 | 40 | 2.40 | 8.52 |
| 4 | S-LVO | mean_P_W | r7 | M5Pooled | 40 | 3.61 | 8.53 |
| 4 | S-LVO | mean_P_W | r7 | B1MacsProportional | 40 | 7.30 | 22.24 |
| 4 | S-LVO | mean_P_W | r7 | B0Median | 40 | 15.70 | 74.29 |
| 5 | S-LOMO | latency_ms | r7 | AUTO_R6 | 153 | 9.46 | 96.56 |
| 5 | S-LOMO | latency_ms | r7 | M1Ridge | 153 | 9.64 | 96.56 |
| 5 | S-LOMO | latency_ms | r7 | STACK | 153 | 9.64 | 96.56 |
| 5 | S-LOMO | latency_ms | r7 | AUTO | 153 | 9.64 | 96.56 |
| 5 | S-LOMO | latency_ms | r7 | AUTO_R4 | 153 | 9.64 | 96.56 |
| 5 | S-LOMO | latency_ms | r7 | ENS | 153 | 13.16 | 149.68 |
| 5 | S-LOMO | latency_ms | r7 | M2Trees | 153 | 13.51 | 61.96 |
| 5 | S-LOMO | latency_ms | r7 | M5Pooled | 153 | 16.26 | 242.66 |
| 5 | S-LOMO | latency_ms | r7 | M4Physics | 153 | 20.62 | 217.14 |
| 5 | S-LOMO | latency_ms | r7 | B3LogLinear | 153 | 25.17 | 312.82 |
| 5 | S-LOMO | latency_ms | r7 | B2NearestModel | 153 | 28.25 | 503.75 |
| 5 | S-LOMO | latency_ms | r7 | B1MacsProportional | 153 | 42.59 | 183.08 |
| 5 | S-LOMO | latency_ms | r7 | B0Median | 153 | 70.86 | 1341.55 |
| 6 | S-LVO | latency_ms | r7 | M5Pooled | 40 | 17.23 | 238.80 |
| 6 | S-LVO | latency_ms | r7 | M1Ridge | 40 | 17.94 | 149.56 |
| 6 | S-LVO | latency_ms | r7 | STACK | 40 | 17.94 | 149.56 |
| 6 | S-LVO | latency_ms | r7 | M2Trees | 40 | 18.72 | 152.79 |
| 6 | S-LVO | latency_ms | r7 | AUTO | 40 | 18.72 | 152.79 |
| 6 | S-LVO | latency_ms | r7 | AUTO_R4 | 40 | 18.72 | 152.79 |
| 6 | S-LVO | latency_ms | r7 | AUTO_R6 | 40 | 18.72 | 152.79 |
| 6 | S-LVO | latency_ms | r7 | ENS | 40 | 20.17 | 181.00 |
| 6 | S-LVO | latency_ms | r7 | B2NearestModel | 40 | 21.93 | 503.75 |
| 6 | S-LVO | latency_ms | r7 | M4Physics | 40 | 25.20 | 216.41 |
| 6 | S-LVO | latency_ms | r7 | B3LogLinear | 40 | 39.16 | 310.61 |
| 6 | S-LVO | latency_ms | r7 | B1MacsProportional | 40 | 41.45 | 171.10 |
| 6 | S-LVO | latency_ms | r7 | B0Median | 40 | 66.06 | 1275.32 |
| 7 | S-LOMO | energy_mJ | r6 | M1Ridge | 153 | 9.48 | 107.85 |
| 7 | S-LOMO | energy_mJ | r6 | STACK | 153 | 9.48 | 129.26 |
| 7 | S-LOMO | energy_mJ | r6 | AUTO_R6 | 153 | 9.48 | 107.85 |
| 7 | S-LOMO | energy_mJ | r6 | AUTO | 153 | 9.76 | 107.85 |
| 7 | S-LOMO | energy_mJ | r6 | AUTO_R4 | 153 | 9.76 | 129.26 |
| 7 | S-LOMO | energy_mJ | r6 | M3Factored | 153 | 11.17 | 111.35 |
| 7 | S-LOMO | energy_mJ | r6 | ENS | 153 | 12.17 | 154.98 |
| 7 | S-LOMO | energy_mJ | r6 | M2Trees | 153 | 14.82 | 127.02 |
| 7 | S-LOMO | energy_mJ | r6 | M5Pooled | 153 | 15.04 | 239.27 |
| 7 | S-LOMO | energy_mJ | r6 | M4Physics | 153 | 18.69 | 226.04 |
| 7 | S-LOMO | energy_mJ | r6 | B2NearestModel | 153 | 23.99 | 458.37 |
| 7 | S-LOMO | energy_mJ | r6 | B3LogLinear | 153 | 25.83 | 310.58 |
| 7 | S-LOMO | energy_mJ | r6 | B1MacsProportional | 153 | 36.50 | 171.71 |
| 7 | S-LOMO | energy_mJ | r6 | B0Median | 153 | 69.72 | 1299.14 |
| 8 | S-LOMO | mean_P_W | r6 | ENS | 153 | 1.80 | 14.13 |
| 8 | S-LOMO | mean_P_W | r6 | STACK | 153 | 1.92 | 13.13 |
| 8 | S-LOMO | mean_P_W | r6 | AUTO_R4 | 153 | 2.17 | 36.66 |
| 8 | S-LOMO | mean_P_W | r6 | M1Ridge | 153 | 2.18 | 12.12 |
| 8 | S-LOMO | mean_P_W | r6 | M2Trees | 153 | 2.24 | 36.66 |
| 8 | S-LOMO | mean_P_W | r6 | M4Physics | 153 | 2.34 | 16.08 |
| 8 | S-LOMO | mean_P_W | r6 | M5Pooled | 153 | 2.38 | 20.44 |
| 8 | S-LOMO | mean_P_W | r6 | AUTO | 153 | 2.43 | 36.66 |
| 8 | S-LOMO | mean_P_W | r6 | AUTO_R6 | 153 | 2.45 | 36.66 |
| 8 | S-LOMO | mean_P_W | r6 | B3LogLinear | 153 | 2.57 | 15.69 |
| 8 | S-LOMO | mean_P_W | r6 | B2NearestModel | 153 | 3.25 | 39.87 |
| 8 | S-LOMO | mean_P_W | r6 | B1MacsProportional | 153 | 5.92 | 38.65 |
| 8 | S-LOMO | mean_P_W | r6 | B0Median | 153 | 14.56 | 74.55 |

## mem_terms picks (M4Physics power part, outer folds that chose mem_terms True)

| run | split | target | grids | folds_true | folds |
|---|---|---|---|---|---|
| 1 | S-LOMO | energy_mJ | r7 | 35 | 35 |
| 2 | S-LOMO | mean_P_W | r7 | 35 | 35 |
| 3 | S-LVO | energy_mJ | r7 | 19 | 19 |
| 4 | S-LVO | mean_P_W | r7 | 19 | 19 |
| 7 | S-LOMO | energy_mJ | r6 | 0 | 35 |
| 8 | S-LOMO | mean_P_W | r6 | 0 | 35 |

## r7 grids against r6 grids (S-LOMO)

### AUTO_R6, energy_mJ: run 1 (r7) against run 7 (r6)

| group | n | mdape_r7 | mdape_r6 | maxape_r7 | maxape_r6 |
|---|---|---|---|---|---|
| all | 153 | 9.48 | 9.48 | 107.85 | 107.85 |
| fp32 | 113 | 8.40 | 8.40 | 45.16 | 45.16 |
| fp16 | 4 | 24.83 | 24.83 | 76.48 | 76.48 |
| int8 | 36 | 15.26 | 15.26 | 107.85 | 107.85 |
| ViT set | 28 | 14.73 | 14.73 | 45.16 | 45.16 |
| vit-only | 15 | 9.41 | 9.41 | 35.36 | 35.36 |
| new sizes | 6 | 13.99 | 13.99 | 45.16 | 45.16 |

### M4Physics, mean_P_W: run 2 (r7) against run 8 (r6)

| group | n | mdape_r7 | mdape_r6 | maxape_r7 | maxape_r6 |
|---|---|---|---|---|---|
| all | 153 | 2.10 | 2.34 | 13.85 | 16.08 |
| fp32 | 113 | 2.35 | 2.14 | 13.85 | 16.08 |
| fp16 | 4 | 1.35 | 2.77 | 2.09 | 6.27 |
| int8 | 36 | 1.77 | 3.20 | 5.54 | 10.49 |
| ViT set | 28 | 2.91 | 4.89 | 13.85 | 16.08 |
| vit-only | 15 | 6.75 | 8.39 | 13.85 | 16.08 |
| new sizes | 6 | 7.37 | 7.60 | 13.85 | 16.08 |

### M4Physics, energy_mJ: run 1 (r7) against run 7 (r6)

| group | n | mdape_r7 | mdape_r6 | maxape_r7 | maxape_r6 |
|---|---|---|---|---|---|
| all | 153 | 18.87 | 18.69 | 213.24 | 226.04 |
| fp32 | 113 | 15.60 | 16.56 | 117.04 | 115.71 |
| fp16 | 4 | 45.12 | 46.17 | 213.24 | 226.04 |
| int8 | 36 | 23.73 | 25.59 | 208.21 | 215.39 |
| ViT set | 28 | 29.65 | 30.78 | 117.04 | 115.71 |
| vit-only | 15 | 38.19 | 33.07 | 117.04 | 115.71 |
| new sizes | 6 | 68.33 | 64.84 | 117.04 | 115.71 |

### AUTO_R6, mean_P_W: run 2 (r7) against run 8 (r6)

| group | n | mdape_r7 | mdape_r6 | maxape_r7 | maxape_r6 |
|---|---|---|---|---|---|
| all | 153 | 2.42 | 2.45 | 36.66 | 36.66 |
| fp32 | 113 | 2.20 | 2.40 | 36.66 | 36.66 |
| fp16 | 4 | 2.56 | 2.56 | 4.22 | 4.22 |
| int8 | 36 | 2.91 | 2.91 | 8.24 | 8.24 |
| ViT set | 28 | 5.25 | 5.25 | 15.69 | 15.69 |
| vit-only | 15 | 6.92 | 6.92 | 15.69 | 15.69 |
| new sizes | 6 | 9.53 | 9.53 | 15.69 | 15.69 |

## Worst rows

### P3-a

| config_key | y_true | y_pred | ape_pct |
|---|---|---|---|
| mbv3l|torchvision:mobilenet_v3_large_int8s|int8|224|1|4|2400|nov2026|hooks=off | 169.6 | 352.4 | 107.8 |
| mbv2|torchvision:mobilenet_v2_int8s|int8|224|1|4|2400|nov2026|hooks=off | 155.7 | 320.9 | 106.1 |
| mbv2|torchvision:mobilenet_v2_int8s|int8|224|1|4|2000|nov2026|hooks=off | 154.3 | 287.7 | 86.49 |
| mbv3l|torchvision:mobilenet_v3_large_int8s|int8|224|1|4|2000|nov2026|hooks=off | 176.4 | 317 | 79.68 |
| mbv2|torchvision:mobilenet_v2_int8s|int8|224|1|4|1500|nov2026|hooks=off | 147.5 | 249.1 | 68.88 |
| mbv3l|torchvision:mobilenet_v3_large_int8s|int8|224|1|4|1500|nov2026|hooks=off | 163.8 | 275.7 | 68.31 |
| yolo12n|yolo12n_int8s|int8|640|1|4|2000|nov2026|hooks=off | 2896 | 1488 | 48.61 |
| yolo12n|yolo12n_int8s|int8|640|1|4|2400|nov2026|hooks=off | 3038 | 1651 | 45.65 |

### P3-b

| config_key | y_true | y_pred | ape_pct |
|---|---|---|---|
| vitb16|vitb16|fp32|384|1|4|2400|nov2026|hooks=off | 13.48 | 11.61 | 13.85 |
| vitl32|vitl32|fp32|224|1|4|2400|nov2026|hooks=off | 10.46 | 11.67 | 11.66 |
| vitb16|vitb16|fp32|288|1|4|2400|nov2026|hooks=off | 12.95 | 11.49 | 11.33 |
| vitb16|vitb16|fp32|224|1|4|2400|nov2026|hooks=off | 12.71 | 11.38 | 10.45 |
| vitb16|vitb16|fp32|224|1|4|2000|nov2026|hooks=off | 10.12 | 9.289 | 8.198 |
| vitb32|vitb32|fp32|224|1|4|2400|nov2026|hooks=off | 10.4 | 11.25 | 8.191 |
| vitb16|vitb16|fp32|384|1|4|1500|nov2026|hooks=off | 7.082 | 6.516 | 7.982 |
| maxvitt|maxvitt|fp32|224|1|4|2000|nov2026|hooks=off | 8.253 | 8.817 | 6.843 |

