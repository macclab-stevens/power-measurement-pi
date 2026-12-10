| Workload | 2400 MHz | 2000 MHz | 1500 MHz |
|---|---|---|---|
| Idle baseline | N/A | N/A | N/A |
| resnet18 inference (224 × 224) | 78.72 ± 0.55 | 87.18 ± 0.67 | 103.05 ± 0.39 |
| yolov8n inference (640 × 640) | 262.19 ± 1.53 | 286.96 ± 0.53 | 341.24 ± 7.57 |
| yolo11n inference (640 × 640) | 290.42 ± 1.12 | 316.47 ± 1.77 | 363.36 ± 0.34 |
| efficientnet_b0 inference (224 × 224) | 104.66 ± 1.05 | 112.15 ± 0.45 | 131.66 ± 2.93 |
| mobilenet_v3_small inference (224 × 224) | 31.49 ± 0.29 | 35.40 ± 0.09 | 43.04 ± 0.51 |
| MiniGPT, sequence 16 prefill | 1.72 ± 0.05 | 1.97 ± 0.01 | 2.49 ± 0.04 |
| MiniGPT, sequence 16 decode | 1.40 ± 0.02 | 1.65 ± 0.03 | 2.09 ± 0.02 |
| MiniGPT, sequence 64 prefill | 1.97 ± 0.05 | 2.25 ± 0.04 | 2.77 ± 0.02 |
| MiniGPT, sequence 64 decode | 1.45 ± 0.03 | 1.69 ± 0.04 | 2.16 ± 0.03 |
| MiniGPT, sequence 128 prefill | 2.37 ± 0.03 | 2.72 ± 0.04 | 3.38 ± 0.06 |
| MiniGPT, sequence 128 decode | 1.40 ± 0.02 | 1.66 ± 0.03 | 2.16 ± 0.02 |
| resnet18 training (SGD) | 864.84 ± 2.34 | 934.18 ± 2.67 | 1073.47 ± 8.00 |
| resnet18 training (Adam) | 941.90 ± 3.30 | 1003.77 ± 4.67 | 1142.49 ± 1.29 |
| mobilenet_v3_small training (SGD) | 175.38 ± 1.28 | 194.22 ± 1.45 | 229.90 ± 1.77 |
| mobilenet_v3_small training (Adam) | 190.78 ± 1.24 | 210.76 ± 2.24 | 248.64 ± 1.56 |
| MiniGPT training (sequence 64, SGD) | 10.98 ± 0.15 | 12.24 ± 0.14 | 14.72 ± 0.01 |
| MiniGPT training (sequence 64, Adam) | 12.36 ± 0.20 | 13.65 ± 0.03 | 16.48 ± 0.06 |
