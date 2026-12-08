# R11: operation-family regression experiment

Completed 2026-12-08. All planned acquisition, fixed-method fits, grouped development evaluation and prospective standalone scoring are complete. This is a research comparison; R9 remains the baseline and production acceptance flags are unchanged.

Operation grouping improved typical network energy accuracy: the nonlinear experts reached 4.57–5.71% median error across the three predetermined architecture splits, versus 7.14–8.53% for the baseline. Worst errors worsened to50.97–57.04%, versus22.71–25.64%. The family-held-out worst error reached67.64%. Therefore this candidate should not replace the baseline. The separate prospective SwiGLU tree model passed its limited block-latency criteria with5.37% median and11.53% worst error; it does not validate complete LLM energy prediction.

## What was tested

The model groups operations across networks, predicts each group's per-call latency from operation geometry and requested clock, multiplies by call count, and sums the costs. It then applies a task-specific geometric correction learned only from proper-training whole-network observations. This correction absorbs unmodeled preprocessing, postprocessing and dispatch/backend mismatch; it is not an independent overhead measurement. Energy is composed as predicted latency × independently predicted whole-network power. Operation energy was not measured.

| Method | Training targets | Regression | Prediction |
| --- | --- | --- | --- |
| Baseline | Proper-fit whole-network observations | Unchanged R9 fixed physical + residual GP, refit within each fold | Direct latency, power and energy regressors |
| op_physics | Individually labeled Pi operation timing proxies | Separate positive regularized physics regression per supported operation group | Sum per-call costs × calls + dispatch; training-only task scale; common R9 predicted power |
| op_trees | Same operation rows | Fixed 64-tree ExtraTrees log correction to each physics expert, leaf8, correction clipped to ×¼…×4 | Same composition and calibration |

The physics design includes per-call FLOPs, bytes, output-work proxy, dispatch work, clock-dependent and clock-independent terms. The tree features additionally include tensor dimensions, GEMM reduction length, kernel area, groups, arithmetic intensity and operation name. Metadata-only views have no byte-movement term in physics. TensorList cat bytes and opaque-operation geometry remain incomplete proxies. Fused attention is kept distinct from ordinary matrix multiplication. Features do not include measured CPU durations, profiled totals, architecture identity or held-out Pi timings.

Every group with fewer than 3 independent training architectures or 30 rows uses a shared positive physics fallback. It is flagged rather than omitted or given zero cost. Inference graphs come exclusively from NUC structural CSVs with timing columns discarded. Top-level aten selection excludes aten descendants of another aten event, avoiding parent/child double counting. The standalone SwiGLU expert predicts the entire composite block in its separate domain and is never added on top of its constituent GEMMs in a network graph.

## Data and scientific scope

- Whole-network development: 369 previously observed Monsoon cells, 148 configurations, 55 architectures; FP32, batch1, threads4. These include all R10 observations, whose labels were already known before R11. No R11 result on them is an independent prospective confirmation.
- Operation supervision: 14,787 rows (including88 synthetic dispatch rows) from 88 clean-timed/profiled Pi runs across 35 vision architectures. Each operation's inclusive duration is multiplied by its own profile's unprofiled/profiled ratio to define a normalized timing proxy; dispatch closes the total. This assumes profiler perturbation can be proportionally allocated. It does not establish isolated per-kernel physical time.
- The 20 architectures without operation labels are: alexnet, convnextbase, densenet169, effb3, effb4, effv2s, inceptionv3, mnasnet05, regnety16, resnet101, resnext50, squeezenet10, swinb, swinv2b, swinv2s, swinv2t, vgg16, wresnet50, yolov8l, yolov8x. They still contribute proper-fit whole-network task calibration and baseline training where allowed; they never manufacture operator labels.
- Evaluation: three predetermined five-fold architecture splits plus 14 leave-family-out checks. Every held-out architecture excludes every image size, clock, repeat, profile and whole-network observation from proper fit. R9 power, latency and energy models are all refit inside each fold. The family map is fixed in `development_manifest.json`; the broad mobile group includes multiple lightweight CNN lineages.
- No outer scores select hyperparameters or candidates. Architecture-balanced relative-error fitting limits long-network/repeat dominance. All methods, raw sums, failures and splits are retained. Six new leakage/accounting/fallback tests and existing dependency tests passed: 100 tests total.
- No new uncertainty interval or battery-sizing coverage claim is made. The independent evidence below concerns only isolated SwiGLU block latency, not whole-network energy or battery capacity.

## Operation coverage

| op_class | rows | profiles | architectures | target_ms |
| --- | --- | --- | --- | --- |
| act | 1452 | 88 | 35 | 2328.03 |
| attention | 7 | 7 | 3 | 1290.18 |
| conv_1x1 | 1759 | 72 | 28 | 11454.13 |
| conv_dw | 398 | 53 | 19 | 1275.66 |
| conv_kxk | 874 | 88 | 35 | 12780.08 |
| dispatch | 88 | 88 | 35 | 1458.11 |
| elementwise | 2706 | 88 | 35 | 539.89 |
| matmul | 335 | 75 | 31 | 4560.58 |
| matmul_opaque | 3 | 3 | 1 | 265.95 |
| memory_cat | 96 | 58 | 20 | 760.27 |
| memory_copy | 1089 | 88 | 35 | 194.45 |
| memory_view | 3417 | 88 | 35 | 82.08 |
| norm | 1183 | 87 | 34 | 1714.96 |
| other | 1165 | 88 | 35 | 357.13 |
| pool_global | 144 | 36 | 19 | 28.57 |
| pool_window | 71 | 48 | 16 | 195.72 |

Rows and profiles are repeated measurements, not independent architectures. Attention and opaque operations have particularly weak support. See `architecture_inventory.csv` for every model, task, condition count and profile count; `shards/*.json` records support, calibration scales and proper-fit architecture identities for each fold.

## Whole-network energy errors (%)

| evaluation | seed | method | MdAPE | P90 | worst_APE | worst_under | bias |
| --- | --- | --- | --- | --- | --- | --- | --- |
| architecture | 20261208 | baseline | 7.14 | 14.03 | 23.44 | 23.44 | -1.68 |
| architecture | 20261208 | op_physics | 5.66 | 18.11 | 43.24 | 26.85 | -1.22 |
| architecture | 20261208 | op_trees | 4.70 | 12.99 | 50.97 | 27.11 | -0.55 |
| architecture | 20261209 | baseline | 8.53 | 16.14 | 25.64 | 25.64 | -1.80 |
| architecture | 20261209 | op_physics | 6.64 | 17.32 | 50.02 | 25.65 | -1.81 |
| architecture | 20261209 | op_trees | 5.71 | 13.95 | 57.04 | 28.21 | -1.16 |
| architecture | 20261210 | baseline | 7.25 | 14.07 | 22.71 | 22.71 | -2.13 |
| architecture | 20261210 | op_physics | 6.01 | 16.04 | 40.79 | 25.47 | -1.52 |
| architecture | 20261210 | op_trees | 4.57 | 13.78 | 53.54 | 22.82 | -1.53 |
| family | 0 | baseline | 8.16 | 17.31 | 24.91 | 22.00 | -1.19 |
| family | 0 | op_physics | 8.98 | 21.41 | 53.66 | 26.33 | -2.38 |
| family | 0 | op_trees | 7.88 | 19.13 | 67.64 | 28.23 | 0.23 |

Each row scores all 369 cells in one complete split. `worst_under` is the largest percentage by which predicted energy falls below observed energy. `bias` is the mean signed percentage error,100×mean(predicted/observed−1). Cells have unequal repeats; `configuration_level_summary.csv` and `model_summary.csv` also report configuration- and architecture-level results. Raw sums without the task correction are retained in the full CSV.

![Energy error across fixed splits](energy_accuracy.png)

## Whole-network latency errors (%)

| evaluation | seed | method | MdAPE | P90 | worst_APE | worst_under | bias |
| --- | --- | --- | --- | --- | --- | --- | --- |
| architecture | 20261208 | baseline | 8.20 | 20.48 | 45.21 | 35.34 | -1.21 |
| architecture | 20261208 | op_physics | 6.36 | 19.57 | 41.45 | 29.32 | -1.21 |
| architecture | 20261208 | op_trees | 4.77 | 13.99 | 49.08 | 26.61 | -0.61 |
| architecture | 20261209 | baseline | 8.80 | 24.28 | 53.00 | 34.02 | -0.86 |
| architecture | 20261209 | op_physics | 6.39 | 19.91 | 47.89 | 29.73 | -1.33 |
| architecture | 20261209 | op_trees | 4.89 | 14.10 | 54.81 | 27.49 | -0.80 |
| architecture | 20261210 | baseline | 8.10 | 22.54 | 40.48 | 35.05 | -0.81 |
| architecture | 20261210 | op_physics | 6.53 | 17.60 | 39.53 | 28.49 | -0.92 |
| architecture | 20261210 | op_trees | 3.62 | 13.49 | 52.17 | 22.54 | -1.04 |
| family | 0 | baseline | 9.79 | 27.47 | 47.12 | 35.64 | 0.34 |
| family | 0 | op_physics | 9.67 | 24.34 | 55.45 | 28.64 | -1.93 |
| family | 0 | op_trees | 7.17 | 18.28 | 69.59 | 27.64 | 0.53 |

Raw operation-sum latency before learned task calibration:

| evaluation | seed | method | MdAPE | P90 | worst_APE | worst_under | bias |
| --- | --- | --- | --- | --- | --- | --- | --- |
| architecture | 20261208 | op_physics_raw | 22.17 | 33.32 | 41.49 | 41.49 | -21.96 |
| architecture | 20261208 | op_trees_raw | 7.83 | 17.30 | 40.87 | 29.64 | -6.52 |
| architecture | 20261209 | op_physics_raw | 21.68 | 33.61 | 42.13 | 42.13 | -21.68 |
| architecture | 20261209 | op_trees_raw | 8.62 | 17.08 | 46.36 | 30.92 | -6.49 |
| architecture | 20261210 | op_physics_raw | 21.88 | 32.38 | 41.41 | 41.41 | -21.43 |
| architecture | 20261210 | op_trees_raw | 6.94 | 17.64 | 43.50 | 25.93 | -6.57 |
| family | 0 | op_physics_raw | 22.26 | 35.04 | 44.08 | 44.08 | -20.49 |
| family | 0 | op_trees_raw | 10.12 | 21.00 | 60.01 | 31.15 | -5.06 |

Power is shared between the two candidates and the baseline comparison, so candidate energy changes are driven by latency composition. Baseline direct energy regression is separately retained; it need not equal its independently predicted latency × power. Mean power results are in `development_summary.csv`.

Task-level energy, first predetermined architecture split:

| task | method | MdAPE | P90 | worst_APE | worst_under | bias |
| --- | --- | --- | --- | --- | --- | --- |
| classification | baseline | 6.88 | 13.88 | 20.14 | 20.14 | 0.54 |
| classification | op_physics | 5.68 | 18.99 | 43.24 | 26.85 | -1.34 |
| classification | op_trees | 6.37 | 14.58 | 50.97 | 27.11 | -0.64 |
| detection | baseline | 8.46 | 14.12 | 23.44 | 23.44 | -7.32 |
| detection | op_physics | 5.58 | 10.58 | 17.57 | 17.57 | -0.89 |
| detection | op_trees | 2.79 | 6.30 | 14.08 | 7.30 | -0.34 |

Worst energy cases, first predetermined architecture split (three retained per method):

| method | base_model | imgsz | cpu_mhz | truth | prediction | signed_error_pct |
| --- | --- | --- | --- | --- | --- | --- |
| op_trees | shufv2x05 | 224 | 2400 | 177.02 | 267.25 | 50.97 |
| op_trees | shufv2x05 | 224 | 2400 | 179.78 | 267.25 | 48.65 |
| op_physics | shufv2x05 | 224 | 2400 | 177.02 | 253.57 | 43.24 |
| op_physics | shufv2x05 | 224 | 2400 | 179.78 | 253.57 | 41.04 |
| op_trees | shufv2x05 | 224 | 1500 | 145.99 | 204.12 | 39.82 |
| op_physics | shufv2x05 | 224 | 1500 | 145.99 | 195.63 | 34.00 |
| baseline | yolo12n | 320 | 1500 | 777.18 | 595.03 | -23.44 |
| baseline | yolo12n | 320 | 1500 | 770.55 | 595.03 | -22.78 |
| baseline | yolo12n | 320 | 2000 | 902.33 | 708.42 | -21.49 |

The complete top-ten cell tails for every split/method/target are in `worst_cases.csv`, and every model/size/clock is in `configuration_summary.csv`. Median accuracy alone is insufficient evidence for battery sizing. Family-held-out tree energy P90 also worsens to19.13% versus17.31% for the baseline, despite its slightly better7.88% median versus8.16%.

Small ShuffleNetV2-x0.5 and MobileNetV3 have large overpredictions even with zero class-fallback share: supported operation categories alone do not ensure correct shape/backend transfer. In the first split's held-out operation proxies, ShuffleNet's summed dispatch prediction is21.44ms versus9.58ms observed across two profiles; MobileNetV3 dispatch is30.44ms versus19.18ms across four profiles. MobileNetV3 activation cost is10.46ms versus4.10ms. These diagnostics identify overhead and activation transfer as contributors rather than proving a single cause of the Monsoon energy error. No model was retuned after these diagnostics.

## Held-out operation prediction errors

The table below is the first predetermined architecture split (seed20261208); every seed and the family sensitivity remain in `operation_summary.csv`. These scores use the held-out Pi geometry only to match individual operation labels for scoring. Whole-network inference above uses NUC structure exclusively. Normalized absolute error is Σ|predicted−observed| / Σobserved, summed over the operation rows; it exposes substantial errors even if their total partly cancels during composition. Values can exceed100%.

| method | op_class | architectures | fallback_rows | normalized_abs_error_pct | signed_bias_pct |
| --- | --- | --- | --- | --- | --- |
| op_physics | act | 35 | 0 | 64.63 | -64.10 |
| op_physics | attention | 3 | 7 | 28.37 | -28.37 |
| op_physics | conv_1x1 | 28 | 0 | 27.40 | -24.19 |
| op_physics | conv_dw | 19 | 0 | 34.35 | -30.05 |
| op_physics | conv_kxk | 35 | 0 | 18.82 | -17.13 |
| op_physics | dispatch | 35 | 0 | 34.12 | -23.99 |
| op_physics | elementwise | 35 | 0 | 33.41 | -27.96 |
| op_physics | matmul | 31 | 0 | 16.70 | -11.96 |
| op_physics | matmul_opaque | 1 | 3 | 99.96 | -99.96 |
| op_physics | memory_cat | 20 | 0 | 70.85 | -70.13 |
| op_physics | memory_copy | 35 | 0 | 86.90 | -84.60 |
| op_physics | memory_view | 35 | 0 | 94.68 | -94.51 |
| op_physics | norm | 34 | 0 | 29.14 | -26.15 |
| op_physics | other | 35 | 0 | 98.85 | -98.76 |
| op_physics | pool_global | 19 | 0 | 14.86 | -4.10 |
| op_physics | pool_window | 16 | 0 | 79.33 | -75.40 |
| op_trees | act | 35 | 0 | 7.04 | -2.69 |
| op_trees | attention | 3 | 7 | 28.37 | -28.37 |
| op_trees | conv_1x1 | 28 | 0 | 7.75 | -0.24 |
| op_trees | conv_dw | 19 | 0 | 22.39 | -8.52 |
| op_trees | conv_kxk | 35 | 0 | 7.64 | -3.34 |
| op_trees | dispatch | 35 | 0 | 29.78 | -3.14 |
| op_trees | elementwise | 35 | 0 | 13.96 | -4.33 |
| op_trees | matmul | 31 | 0 | 13.50 | -6.01 |
| op_trees | matmul_opaque | 1 | 3 | 99.96 | -99.96 |
| op_trees | memory_cat | 20 | 0 | 46.34 | -43.87 |
| op_trees | memory_copy | 35 | 0 | 67.21 | -53.83 |
| op_trees | memory_view | 35 | 0 | 79.99 | -79.80 |
| op_trees | norm | 34 | 0 | 9.27 | -2.46 |
| op_trees | other | 35 | 0 | 96.19 | -96.04 |
| op_trees | pool_global | 19 | 0 | 13.75 | -1.22 |
| op_trees | pool_window | 16 | 0 | 53.03 | -34.18 |

The opaque-matmul shared fallback stays positive but underpredicts its class by99.96% in the first split. Positivity prevents zero-cost omission; it does not establish meaningful support or a conservative bound. Across all declared evaluations, the maximum predicted fallback share is58.16%. This is a share of predicted cost and can understate the true unsupported workload when fallback itself underpredicts. `fallback_summary.csv` and the per-configuration table retain these flags; `operation_by_model.csv` shows every operation group separately for every profiled architecture.

## Fresh standalone SwiGLU measurement and test

The block is `down(SiLU(gate(x)) * up(x))`: three bias-free FP32 dense products, one SiLU and one multiply, executed exactly once each under CPU inference mode with four threads. Input and weight initialization are outside timing; intermediate/output allocation is inside timing. The block is warmed three times, then timed for 5–50 repeats until at least0.2s, with all sample durations retained. Random weights measure computation rather than pretrained-model semantic accuracy. All sampled endpoints had full fan, zero throttle bits, requested clocks within25MHz and temperature below80°C. There were 144 records and 0 refusals; maximum observed endpoint temperature was 61.1°C.

| group | model | hidden | intermediate | round_records | max_temperature_C |
| --- | --- | --- | --- | --- | --- |
| test | danube3-500m | 1536 | 4096 | 18 | 47.40 |
| test | smollm2-360m | 960 | 2560 | 18 | 48.50 |
| train | llama-160m | 768 | 3072 | 18 | 58.95 |
| train | llama-250m | 896 | 2304 | 18 | 60.60 |
| train | qwen2-700m | 1152 | 4608 | 18 | 60.05 |
| train | qwen3-0.25b | 640 | 2048 | 18 | 61.15 |
| train | qwen3-0.6b | 1024 | 3072 | 18 | 60.05 |
| train | smollm2-135m | 576 | 1536 | 18 | 60.60 |

Training had six independent geometries, 54 token/clock conditions and108 round records. Reserved testing had two independent geometries, 18 conditions and36 round records. Token counts were1/32/128; clocks1500/2000/2400MHz. SmolLM2-360M hidden960/intermediate2560 is within the training dimension ranges; Danube3-500M hidden1536/intermediate4096 extrapolates hidden dimension beyond the training maximum1152. These are geometry cases with overlapping model families, not a family-disjoint LLM test.

Both prediction artifacts were frozen in commit `1a9c213` before reserved test acquisition; raw test records bind the freeze hash. Exclusive scoring checks exact keys, source/protocol hashes, finite samples and recorded quality checks. The acquisition uses a separate target domain; these measurements are not pooled with the normalized vision operation labels. SwiGLU FLOP, byte and output features are analytic work proxies, not hardware-counter measurements.

| method | n | MdAPE | P90 | worst_APE | worst_under | bias | limited_gate_pass |
| --- | --- | --- | --- | --- | --- | --- | --- |
| op_physics | 36 | 11.33 | 18.88 | 26.28 | 26.28 | -10.73 | False |
| op_trees | 36 | 5.37 | 10.19 | 11.53 | 11.53 | -3.93 | True |

The preregistered limited gate requires MdAPE≤10%, P90≤20%, worst APE≤30% and worst underprediction≤20%, all on the pooled36 test records. Rounds are repeatability checks; two geometries do not establish reliable broad tail coverage. Per-reserved-model results:

| method | base_model | n | MdAPE | P90 | worst_APE | worst_under | bias |
| --- | --- | --- | --- | --- | --- | --- | --- |
| op_physics | danube3-500m | 18 | 17.23 | 22.77 | 26.28 | 26.28 | -15.27 |
| op_physics | smollm2-360m | 18 | 5.75 | 16.54 | 18.92 | 18.92 | -6.20 |
| op_trees | danube3-500m | 18 | 8.94 | 10.75 | 11.53 | 11.53 | -7.90 |
| op_trees | smollm2-360m | 18 | 2.38 | 5.86 | 7.27 | 7.27 | 0.03 |

![Frozen SwiGLU predictions against observations](swiglu_accuracy.png)

## Decision and next step

Do not replace the current baseline on this evidence. Operation grouping is a valid model construction, but success must include unseen-shape and unseen-family tails, not just an aggregate median. Use the complete tables to identify groups with missing geometries, backend differences and large residuals. A subsequent candidate would need more targeted shape/clock measurements and a newly reserved whole-network evaluation after its model is frozen. The present standalone test cannot be used again as untouched confirmation.

No production model, historical acceptance flag, R8/R9/R10 result or LLM override was changed. The independent 6.1 Sol adversarial review checked the raw scores, hashes, all29 split exclusions and acquisition/scoring barriers; it found no score-altering bug and agreed to retain the baseline. Details are in `adversarial_review.md`. The Pi has no remaining R11 job; it is idle at the last1500MHz pin with WiFi disabled. The continuous Monsoon recorder was left running.

## Reproduction and artifacts

The frozen fit driver is `python r11_study.py run --workers 3`, run from `analytics` with the existing analytics environment. It completed all29 fits but its final concatenation stopped on three expected empty operation-score shards for families with no Pi operator labels. `python scripts/r11_collect.py` verifies those expected absences and concatenates the completed predictions without fitting. This recovery is documented in `execution_notes.md`; the original frozen fitting source remains unchanged. Acquisition/freezing/scoring stages are deliberately distinct; the freeze refuses overwrites and scoring uses an exclusive marker. Preserve existing artifacts rather than rerunning into the frozen output paths. Reporting only: `python scripts/r11_report.py`.

- Source and protocol: `r11_models.py`, `r11_study.py`, `tools/r11_swiglu.py`, `protocol.json`, `protocol_clarifications.md`.
- Inputs, splits and source hashes: `development_manifest.json`, `development_source_freeze.json`, `swiglu_freeze.json`, `swiglu_score.json`.
- Full development predictions: `development_predictions.csv`, `operation_predictions.csv`, `shards/`.
- Tables: `development_summary.csv`, `configuration_level_summary.csv`, `task_summary.csv`, `model_summary.csv`, `configuration_summary.csv`, `operation_summary.csv`, `operation_by_model.csv`, `calibration_scales.csv`, `fallback_summary.csv`, `worst_cases.csv`, `operation_support.csv`, `architecture_inventory.csv`.
- Standalone data/provenance: raw `~/pi-power-data/r11-swiglu/train.jsonl` and `test.jsonl`; `swiglu_measurement_summary.csv`, `swiglu_frozen_predictions.csv`, `swiglu_test_predictions.csv`, `swiglu_configuration_summary.csv`, `swiglu_model_summary.csv`, `swiglu_test_summary.csv`.

The gated form follows [GLU Variants Improve Transformer (Shazeer,2020)](https://arxiv.org/abs/2002.05202). PyTorch documents that [profiler options can introduce overhead](https://docs.pytorch.org/docs/2.14/profiler.html), reinforcing the scope of the normalized timing targets used here.
