# R10 operator feature fix and fresh measurement evaluation

On the 20-run fresh measurement holdout, candidate median energy prediction error **did not improve** (5.23% baseline versus 12.53% candidate). Worst cell energy underprediction **did not improve** (14.54% versus 15.70%). The primary development evaluation still has a 55.02% worst energy error. The coverage-fallback analysis is exploratory. These results do not establish general battery readiness. Every result below is retained; no candidate was retuned on these measurements.

**Decision: retain the baseline; do not promote the candidate.** Fresh energy interval coverage also fell from 100% to 60%. Runtime generalization is the main regression: median latency error rose from 6.45% to 12.77%, while mean-power error was 1.67% versus 1.76%. The class-coverage fallback is inactive on this test cohort and does not repair these fresh-test failures.

A next candidate should retain a generic compute/memory runtime anchor and use operator information for regularized corrections, with explicit checks for unsupported operations and geometry extrapolation. These 20 measurements are now observed; a future model may use them for development, but needs a new frozen evaluation before claiming an independent improvement.

## What changed

The measurement harness now preserves operator input shapes by grouping profiler averages by shape. A regression test verifies that different matrix geometries remain separate. The clean scored frames remain outside the profiled frame. The candidate adds structural operation classes, geometry, calls, movement and pooling features from NUC op graphs, with a regularized nonnegative runtime anchor, a static-feature runtime GP and a separate mean-power GP. Predicted energy equals predicted runtime times predicted mean power. NUC and Pi profiling times, measured counters and test labels are excluded from blind features.

Structural byte estimates cover explicitly represented top-level operators; backend packing and some TensorList traffic remain implicit. Peak input bytes are a working-set descriptor, not a measured live-memory maximum.

Torchvision classifiers execute random weights from their constructors, as in the earlier study; YOLO executes the recorded weight artifacts. This measures computation and power, not application prediction accuracy.

## Protocol and data

The registered protocol preceded acquisition and fitting. Development has 349 measured cells: 307 archived cells plus 42 new diagnostic cells (two randomized rounds across seven model/input combinations and three clocks). The fresh measurement holdout has five architectures, ten configurations and 20 cells: ConvNeXt Base, DenseNet169, EfficientNet B4, SwinV2 Base and YOLOv8x. All use FP32, batch 1 and four threads.

The development block fills 3 previously missing configurations (6 cells); the other 36 cells are repeats on a new day. new_data_configuration_summary.csv lists all 21 conditions, identifies newly filled cells and compares each repeat condition with its archived energy, latency and power.

Development required 44 acquisition attempts for 42 accepted cells. Two alignment-QC failures passed the standard second attempt; thresholds were unchanged. All 20 holdout cells passed on their first attempt. File transfers and the final recheck matched all 820 raw-file SHA-256 entries.

Final fitting used 269 cells from 39 architectures; 77 cells from ten entire architectures were reserved for calibration. Historical DenseNet121 data were excluded from fitting and calibration, making DenseNet169 a family-unseen test for these final estimators. SwinV2 Base has earlier R8 exposure: its new measurements are held out from this fit, but it is not a never-before-seen study architecture. None of its old measurements entered R10 fitting.

Inner architecture-grouped selection compared GP length scales 3 and 6, with fixed noise 0.1 and fixed runtime regularization 0.1. It selected length 6. All scaling and residual normalization were fitted on proper training data. No calibration or holdout measurements selected parameters.

The baseline is the unchanged R9 fixed physical-plus-GP algorithm refitted on exactly the same R10 proper-fit partition. Its matched results differ from the archived full-data R9 scores. The baseline latency column is implied predicted energy / predicted power, not a separately trained latency estimator. Peak centers use the same unchanged R9 hierarchy in both pipelines.

Predictions and intervals were frozen at 2026-12-08T15:22:59.378908+00:00 before any holdout acquisition. The holdout scorer checks all frozen hashes and measurement times, creates an exclusive score marker and reads the held-out labels once. Split membership, selection scores, source/data hashes and all acquisition outcome records are retained.

## Fresh measurement point results

| Method | Target | Median APE (%) | P90 APE (%) | Worst config APE (%) | Worst cell APE (%) | Worst cell under (%) |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | energy_mJ | 5.23 | 12.54 | 14.41 | 14.54 | 14.54 |
| baseline | latency_ms | 6.45 | 16.47 | 17.63 | 17.79 | 17.79 |
| baseline | mean_P_W | 1.67 | 4.83 | 5.20 | 5.73 | 2.41 |
| baseline | peak_W_max_1ms | 5.44 | 14.42 | 24.19 | 24.98 | 13.71 |
| candidate | energy_mJ | 12.53 | 18.79 | 19.90 | 19.96 | 15.70 |
| candidate | latency_ms | 12.77 | 20.63 | 21.95 | 22.35 | 19.79 |
| candidate | mean_P_W | 1.76 | 4.51 | 5.29 | 5.95 | 2.33 |
| candidate | peak_W_max_1ms | 5.44 | 14.42 | 24.19 | 24.98 | 13.71 |

APE is relative to observed values. Configuration metrics average repeated cells; cell-level maxima are retained in summary.csv. With only five held-out architectures, tail estimates remain limited.

![Fresh measurement error distributions](accuracy.png)

## Each held out energy configuration

| Task | Model | Input | MHz | Observed mJ | Baseline mJ | Candidate mJ | Baseline error (%) | Candidate error (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Image classification: CNN | convnextbase | 224 | 1500 | 4635.07 | 3967.07 | 3913.11 | -14.41 | -15.58 |
| Image classification: CNN | convnextbase | 224 | 2400 | 6414.20 | 5623.03 | 5435.16 | -12.33 | -15.26 |
| Image classification: CNN | densenet169 | 224 | 1500 | 1834.71 | 1964.72 | 2177.18 | 7.09 | 18.67 |
| Image classification: CNN | densenet169 | 224 | 2400 | 2384.60 | 2532.43 | 2859.02 | 6.20 | 19.90 |
| Image classification: CNN | effb4 | 320 | 1500 | 3126.75 | 3259.69 | 3472.98 | 4.25 | 11.07 |
| Image classification: CNN | effb4 | 320 | 2400 | 4363.09 | 4219.78 | 4580.36 | -3.28 | 4.98 |
| Image classification: transformer/hybrid | swinv2b | 224 | 1500 | 5960.55 | 6029.69 | 5126.86 | 1.16 | -13.99 |
| Image classification: transformer/hybrid | swinv2b | 224 | 2400 | 8137.95 | 8224.46 | 7403.22 | 1.06 | -9.03 |
| Object detection | yolov8x | 640 | 1500 | 31445.60 | 34541.26 | 32629.74 | 9.84 | 3.77 |
| Object detection | yolov8x | 640 | 2400 | 43718.76 | 44787.40 | 42588.98 | 2.44 | -2.58 |

Negative signed error means underprediction. The exact configuration, task/model summaries and separate runtime, power and peak results are in config_summary.csv, task_summary.csv and model_summary.csv.

## Structural extrapolation in the test design

| Model | Input | Family in fit | MACs / family maximum | Weights / family maximum |
| --- | --- | --- | --- | --- |
| swinv2b | 224 | True | 1.76 | 1.77 |
| effb4 | 320 | True | 1.08 | 0.90 |
| densenet169 | 224 | False | n/a | n/a |
| yolov8x | 640 | True | 1.56 | 1.56 |
| convnextbase | 224 | True | 1.69 | 3.10 |

Ratios above 1 indicate extrapolation beyond the proper-fit family maximum. DenseNet has no family reference in this fit. The full descriptor ranges are in design_descriptor_ranges.csv. These are descriptive flags, not calibrated novelty probabilities, and they do not alter the frozen forecasts. Complete coarse operator-class coverage does not imply that all tensor geometries or memory regimes have been observed.

## Uncertainty and battery sizing

| Method | Target | Two-sided cell coverage (%) | Upper cell coverage (%) | Complete-architecture upper coverage (%) | Median half-width / peak slack (%) |
| --- | --- | --- | --- | --- | --- |
| baseline | energy_mJ | 100.00 | 100.00 | 100.00 | 17.41 |
| baseline | mean_P_W | 85.00 | 100.00 | 100.00 | 4.28 |
| baseline | peak_W_max_1ms | 100.00 | 100.00 | 100.00 | 24.14 |
| candidate | energy_mJ | 60.00 | 80.00 | 80.00 | 16.25 |
| candidate | mean_P_W | 85.00 | 100.00 | 100.00 | 4.48 |
| candidate | peak_W_max_1ms | 100.00 | 100.00 | 100.00 | 24.14 |

Non-peak intervals use symmetric log residuals with group-maximum split conformal calibration. With ten calibration architectures, the nominal 90% finite-sample rank uses the largest calibration group score. Peak bounds are one-sided, so their two-sided coverage is the upper coverage. The last column shows half-width relative to predicted energy/power for non-peak rows, and upper-bound excess relative to observed peak power for peak rows; these quantities are distinct. Both pipelines use the same calibration groups and construction. These calibration architectures are historical and were part of prior exploratory work: reserving them now prevents R10 fitting leakage, but does not make calibration fresh independent evidence. Architecture shift and temporal dependence also limit a simple exchangeability interpretation. Coverage here is empirical; no conditional or whole-family guarantee is asserted.

Targets are Monsoon-side supply energy and power, including the measurement path. These measurements cover individual inference configurations, not complete camera/radio/idle missions or usable battery/converter capacity. A lower median error alone does not establish battery readiness. Original R8 flags, frozen scores and separate user acceptance of LLM are unchanged.

## Retrospective development evaluation

| Method | Target | Median APE (%) | P90 APE (%) | Worst APE (%) | Worst under (%) |
| --- | --- | --- | --- | --- | --- |
| baseline | energy_mJ | 8.19 | 19.51 | 45.08 | 29.05 |
| baseline | latency_ms | 8.77 | 21.76 | 60.15 | 32.65 |
| baseline | mean_P_W | 1.68 | 6.14 | 12.88 | 12.88 |
| baseline | peak_W_max_1ms | 3.62 | 9.34 | 15.13 | 13.71 |
| candidate | energy_mJ | 4.70 | 17.80 | 55.02 | 55.02 |
| candidate | latency_ms | 4.26 | 20.93 | 55.91 | 55.91 |
| candidate | mean_P_W | 1.74 | 6.42 | 12.99 | 12.99 |
| candidate | peak_W_max_1ms | 3.62 | 9.34 | 15.13 | 13.71 |

These five outer architecture folds exclude each test architecture from fitting and inner selection. The ten calibration architectures stay separate. The prior corpus informed feature design, so this table is development evidence. It must not be presented as an untouched independent test. R10 uses one fixed five-fold architecture partition; it does not repeat the earlier R9 multi-seed stability audit.

## Exploratory operator coverage fallback

The development ViT regression has a structural explanation: outer fold 2 contains no attention-class training calls, because ViT-B16 is reserved for calibration and ViT-B32/L32 are held out together. The corresponding nonnegative operator coefficient is zero; novel attention work is therefore undercharged.

A separate post hoc rule uses the complete baseline prediction when any coarse operator class is absent from training. This requires no new fit or architecture-specific constants. It was designed after reviewing development errors and is exploratory; the primary frozen results above remain unchanged.

| Development policy | Target | Median APE (%) | Worst APE (%) | Worst under (%) |
| --- | --- | --- | --- | --- |
| Matched baseline | energy_mJ | 8.19 | 45.08 | 29.05 |
| Matched baseline | latency_ms | 8.77 | 60.15 | 32.65 |
| Matched baseline | mean_P_W | 1.68 | 12.88 | 12.88 |
| Exploratory coverage fallback | energy_mJ | 4.26 | 44.11 | 13.83 |
| Exploratory coverage fallback | latency_ms | 3.90 | 41.03 | 12.17 |
| Exploratory coverage fallback | mean_P_W | 1.74 | 12.99 | 12.99 |

The final fit contains all operator classes, so the rule is inactive for all 20 frozen holdout rows (0 routed). Their original predictions and intervals are unchanged. The fresh cohort therefore does not independently validate the fallback branch. This coarse rule also does not detect every new kernel or tensor-shape regime. Selecting between separately calibrated pipelines does not automatically preserve coverage of their mixture; that needs additional assessment.

## Artifacts and reproducibility

protocol.json and host/manifests_r10 define the study. structural_manifest.json and graphs/ contain structural inputs; development_inputs.json and holdout_inputs.json record raw measurement hashes. split_audit.json, selection.json, model_freeze.json, frozen_predictions.csv, calibration.csv and models.joblib preserve the fit and freeze. development_predictions.csv and holdout_predictions.csv retain individual cell predictions. The two packaged datasets retain acquisition results and QC outcomes.

scripts/r10_verify_frozen.py replays all frozen predictions without reading test measurements. When using models.joblib in a new process, call r10_models.register_families() before prediction, as the frozen training entry point and replay utility do.

The predictor remains a research artifact. Harness deployment was used to collect measurements; no automatic production predictor or acceptance flag was enabled.
