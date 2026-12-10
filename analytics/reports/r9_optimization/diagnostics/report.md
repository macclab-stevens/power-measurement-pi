# Architecture tail error diagnostic report

The largest unseen-architecture errors are structured runtime and power biases. The next useful candidate is an operation-aware runtime model with better geometry, movement and frequency-response descriptors. Simply increasing predictor complexity is not supported by this diagnostic pass.

This is a post hoc development analysis of the existing fixed candidate, not a new optimization or independent test. All 614 reconstructed energy/power cell predictions exactly match the saved results. The corpus contains 307 measured cells, 135 configurations and 50 FP32 vision architectures (batch 1, four threads). Model parameters, earlier reports, acceptance decisions and raw measurements are unchanged.

![Architecture energy bias and operator profiles](diagnostics.png)

## Priority cases

| Model | Input | MHz | Energy error (%) | Power error (%) | Runtime anchor error (%) | Repeat energy CV (%) |
| --- | --- | --- | --- | --- | --- | --- |
| googlenet | 224 | 1500 | -18.84 | 1.63 | -19.75 | 2.06 |
| maxvitt | 288 | 2400 | -10.57 | 6.79 | -17.13 | 1.00 |
| yolo12n | 320 | 2400 | -16.85 | 0.30 | -19.16 | 1.46 |
| convnextt | 320 | 2400 | 4.57 | -9.45 | 13.45 | 0.18 |

Negative errors mean underprediction relative to observed values. Repeated measurements are averaged within a configuration. Repeat CV describes available cells, all on one day for these cases; it is not a confidence interval. Errors exceed repeat CV in these cases, supporting a systematic-bias hypothesis without establishing its cause.

**GoogLeNet:** the physical runtime anchor is 19.7–20.9% low at all three clocks. The energy GP multiplier is 0.992–1.000, so the residual correction barely repairs that bias. Power is 1.6–4.8% high; runtime underprediction is the main component to investigate.

**YOLO12n:** at input 320/2400 MHz, the runtime anchor is 19.2% low while final power is only 0.30% high. At input 640 both runtime and power contribute to underprediction, and the runtime scaling mismatch becomes visible. The nearest training architecture in the existing standardized static features is YOLO11n. A close static neighbor therefore does not by itself establish low prediction risk.

**MaxViT-T:** runtime-anchor underprediction increases with clock and input size, reaching 17.1% at 288/2400 MHz. Power overprediction partly offsets it. The fixed GP energy correction remains near 1.00.

**ConvNeXt-T:** the runtime anchor is 12.4–16.0% high while final power is 4.9–9.4% low. Their cancellation makes total energy look better than the separate component predictions. Mean-power and peak requirements must continue to be evaluated separately.

## Operator evidence and its limits

| Model | Pooling (%) | Copy/conversion (%) | Matrix multiply (%) |
| --- | --- | --- | --- |
| googlenet | 15.56 | 9.44 | 2.39 |
| yolo12n | 0.00 | 19.59 | 8.25 |
| maxvitt | 0.35 | 21.82 | 32.67 |
| convnextt | 0.01 | 4.98 | 68.81 |

Values are medians across configurations after averaging repeated profiles. Columns need not sum to 100%. These are shares of self CPU time in profiled frame 0; they are not shares of steady energy or clean runtime.

GoogLeNet has substantial pooling and copy time. YOLO12n and MaxViT-T have substantial copy/conversion time. ConvNeXt-T is dominated by matrix multiplication in these profiles. These observations identify candidate descriptors; they do not prove that a particular operator caused the prediction error.

**All 17,472 saved vision operator rows have empty input_shapes.** The harness records shapes but exports `prof.key_averages()` without grouping by input shape (`src/run.py`, `_op_rows`). Operator names, calls and self times survive; tensor geometry cannot be recovered from these tables alone. A future shape-grouped structural export should preserve exact operator geometry and validate that shapes are populated. Any profiling time remains outside clean scoring frames, and downstream readers need to handle multiple rows per operator.

## Frequency response

| Model | Input | Clock increase (x) | Measured speedup (x) | Anchor speedup (x) |
| --- | --- | --- | --- | --- |
| googlenet | 224 | 1.60 | 1.33 | 1.35 |
| maxvitt | 224 | 1.60 | 1.21 | 1.31 |
| maxvitt | 288 | 1.60 | 1.18 | 1.32 |
| yolo12n | 640 | 1.60 | 1.23 | 1.32 |

Each row compares 1500 with 2400 MHz. The anchor already includes clock-independent weight/activation terms as well as costs proportional to 1/f. The proposed change is to refine those terms by operator and working set, not to add the first memory floor. MaxViT and YOLO12n show weaker measured speedup than the current anchor predicts. Counter ratios are consistent with a changing execution regime, but do not isolate memory bandwidth, cache effects or parallelism as a unique cause.

## Measurement condition checks

All 307 cells have counter windows and sampled steady-state frequencies matching the requested clock on all four CPUs. No sampled active throttle flags or steady sysfs undervoltage alarms were found. Steady temperature maxima range from 42.45 to 76.55 C. Counter windows cover 95.73–99.96% of retained frame duration; the minimum recorded event running fraction is 99%.

Counter intervals are already corrected to the Pi clock. Only intervals within the retained steady-mode envelope are used; intervals overlapping slip-excluded frames are removed. Historical throttle bits are kept separate from active flags. These finite-rate samples do not rule out unsampled transients or establish a hardware cause.

## One sided energy bounds

The existing grouped bound misses 1 upper observation out of 307 held-out cells. The missed cell is yolo12n, 320/2400 MHz: observed 975.09 mJ versus upper bound 965.51 mJ. The configuration mean is covered narrowly, showing why averaging repeats can hide a cell-level miss. These reused development cells are not independent evidence of a future failure probability.

Report one-sided underprediction and bound coverage at cell, configuration and entire-architecture levels, alongside interval width. Complete mission sizing must additionally include idle, camera/radio, load/generation schedules and usable battery/converter assumptions. A point error threshold alone is insufficient.

## LLM phases remain separate

| Request | Phase | Configurations | Median absolute error (%) | Worst underprediction (%) | Worst-underprediction model |
| --- | --- | --- | --- | --- | --- |
| spec | decode | 10 | 2.95 | 3.90 | gemma3-550m |
| spec | prefill | 10 | 3.36 | 9.67 | gemma3-550m |
| timed | decode | 10 | 1.39 | 1.18 | qwen2-700m |
| timed | prefill | 10 | 1.57 | 6.57 | qwen2-700m |

These are the original R8 holdout predictions, not R9 vision-optimization scores. Blind spec rows retain their original refusal/gating status; the numerical values are informative diagnostics, not newly enabled quotes. Timed rows use the existing calibration route. The user acceptance of LLM remains recorded separately from the unchanged frozen gate result. Prefill/decode and FP32/INT8 configurations remain separate in `llm_phase_diagnostics.csv`.

## Recommended bounded next experiment

Keep the current fixed physical-plus-GP model as baseline. Test one operation-aware runtime/power candidate with geometry/movement descriptors and regularized frequency response, scoring latency, mean power and energy separately. Retain a common physical energy relationship while checking uncertainty and component regressions. Do not add architecture-specific correction constants inferred from the cases above.

Choose parameters only within grouped inner training. Retrospective architecture, family and later-day results remain development evidence because these data have already informed the feature design. Freeze the chosen features, parameters, uncertainty rule and success criteria before collecting a new independent evaluation. Compare tail underprediction and bound width at matched coverage; do not accept median gains that hide a worsening family-held-out power/peak result.

The proposed targeted diagnostic collection is **42 power cells on a new day**, if two repeats are used for each condition below. It is not started and would be development data on familiar architectures. A separate frozen test needs architectures/families outside the data used to choose this candidate.

| Workload and input | Clocks (MHz) | Proposed cells |
| --- | --- | --- |
| GoogLeNet 224 | 1500;2000;2400 | 6 |
| YOLO12n 320;640 | 1500;2000;2400 | 12 |
| MaxViT-T 224;288 | 1500;2000;2400 | 12 |
| ConvNeXt-T 224;320 | 1500;2000;2400 | 12 |

## Model and configuration evidence

Every architecture is listed below. All rows use FP32, batch 1 and four threads; size/clock lists do not imply that every Cartesian combination was measured. Full exact settings and component/counter/repeat diagnostics are in `config_diagnostics.csv`; operator details are in `operator_configs.csv`.

| Task | Model | Inputs | MHz | Configs | Cells | Energy median APE (%) | Worst energy under (%) | Worst power APE (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CNN | alexnet | 224 | 2400 | 1 | 2 | 13.80 | 13.80 | 1.18 |
| CNN | convnexts | 224 | 2000;2400 | 2 | 5 | 5.29 | 0.00 | 6.06 |
| CNN | convnextt | 224;320 | 1500;2000;2400 | 5 | 11 | 7.11 | 0.00 | 9.45 |
| CNN | densenet121 | 224 | 2400 | 1 | 3 | 9.22 | 0.00 | 1.97 |
| CNN | effb0 | 224;320 | 1500;2000;2400 | 4 | 9 | 2.62 | 8.41 | 2.88 |
| CNN | effb1 | 224 | 2400 | 1 | 3 | 0.43 | 0.00 | 0.93 |
| CNN | effb2 | 224 | 2400 | 1 | 3 | 1.23 | 0.00 | 0.33 |
| CNN | effb3 | 300 | 1500 | 1 | 2 | 2.95 | 2.95 | 0.27 |
| CNN | effv2s | 224 | 2400 | 1 | 3 | 0.95 | 0.00 | 0.47 |
| CNN | googlenet | 224 | 1500;2000;2400 | 3 | 7 | 17.38 | 18.84 | 4.77 |
| CNN | inceptionv3 | 299 | 2000 | 1 | 2 | 4.92 | 4.92 | 0.27 |
| CNN | mbv2 | 224 | 1500;2000;2400 | 3 | 7 | 7.75 | 0.00 | 1.55 |
| CNN | mbv3 | 224;320 | 1500;2000;2400 | 4 | 9 | 12.44 | 0.00 | 1.14 |
| CNN | mbv3l | 224 | 1500;2000;2400 | 3 | 7 | 6.27 | 0.00 | 0.46 |
| CNN | mnasnet05 | 224 | 2400 | 1 | 3 | 13.98 | 0.00 | 0.52 |
| CNN | mnasnet10 | 224 | 2000 | 1 | 2 | 9.01 | 0.00 | 0.20 |
| CNN | regnetx400 | 224 | 1500;2000;2400 | 3 | 6 | 4.37 | 6.46 | 3.64 |
| CNN | regnety16 | 224 | 2400 | 1 | 2 | 7.72 | 0.00 | 0.59 |
| CNN | regnety800 | 224 | 1500;2000;2400 | 3 | 7 | 1.17 | 0.20 | 1.17 |
| CNN | resnet101 | 224 | 2000 | 1 | 2 | 4.57 | 0.00 | 0.09 |
| CNN | resnet18 | 224;320 | 1500;2000;2400 | 4 | 9 | 10.77 | 0.00 | 2.00 |
| CNN | resnet34 | 224 | 2400 | 1 | 3 | 12.56 | 0.00 | 2.94 |
| CNN | resnet50 | 224;288 | 1500;2000;2400 | 4 | 9 | 2.49 | 2.19 | 3.43 |
| CNN | resnext50 | 224 | 1500 | 1 | 3 | 5.92 | 5.92 | 0.34 |
| CNN | shufv2 | 224 | 1500;2000;2400 | 3 | 7 | 12.36 | 12.58 | 1.71 |
| CNN | shufv2x05 | 224 | 1500;2400 | 2 | 4 | 7.60 | 9.52 | 1.05 |
| CNN | shufv2x15 | 224 | 2000 | 1 | 3 | 2.40 | 0.00 | 1.32 |
| CNN | squeezenet10 | 224 | 2000 | 1 | 3 | 12.09 | 12.09 | 0.29 |
| CNN | squeezenet11 | 224 | 1500;2000;2400 | 3 | 7 | 3.37 | 6.44 | 2.56 |
| CNN | vgg16 | 224 | 1500 | 1 | 2 | 0.02 | 0.02 | 2.10 |
| CNN | wresnet50 | 224 | 2400 | 1 | 2 | 4.09 | 0.00 | 0.18 |
| Transformer/hybrid | maxvitt | 224;288 | 1500;2000;2400 | 6 | 13 | 5.16 | 10.57 | 6.79 |
| Transformer/hybrid | swinb | 224 | 1500 | 1 | 2 | 5.72 | 5.72 | 0.39 |
| Transformer/hybrid | swins | 224 | 1500;2000;2400 | 3 | 7 | 0.32 | 1.35 | 0.95 |
| Transformer/hybrid | swint | 224;288 | 1500;2000;2400 | 6 | 14 | 2.32 | 4.03 | 4.28 |
| Transformer/hybrid | swinv2s | 224 | 2000 | 1 | 2 | 3.03 | 0.00 | 0.76 |
| Transformer/hybrid | swinv2t | 224 | 2000 | 1 | 3 | 0.86 | 0.00 | 1.93 |
| Transformer/hybrid | vitb16 | 224;288;320;384 | 1500;2000;2400 | 9 | 19 | 5.86 | 0.00 | 4.63 |
| Transformer/hybrid | vitb32 | 224;288 | 1500;2000;2400 | 4 | 9 | 1.46 | 3.53 | 2.94 |
| Transformer/hybrid | vitl32 | 224 | 2400 | 1 | 3 | 8.32 | 8.32 | 1.37 |
| Detection | yolo11m | 320;480;640;960 | 1500;2000;2400 | 6 | 12 | 6.01 | 10.84 | 1.58 |
| Detection | yolo11n | 320;480;640;960 | 1500;2000;2400 | 6 | 13 | 5.72 | 9.18 | 1.87 |
| Detection | yolo11s | 320;480;640;960 | 1500;2000;2400 | 6 | 13 | 8.70 | 9.98 | 1.81 |
| Detection | yolo12m | 640 | 2400 | 1 | 3 | 13.51 | 13.51 | 0.80 |
| Detection | yolo12n | 320;640 | 1500;2000;2400 | 4 | 9 | 13.42 | 16.85 | 3.87 |
| Detection | yolo12s | 512;640 | 1500;2000;2400 | 4 | 10 | 7.97 | 10.98 | 1.31 |
| Detection | yolov8l | 640 | 2000 | 1 | 3 | 3.59 | 0.00 | 2.35 |
| Detection | yolov8m | 640 | 1500;2000;2400 | 3 | 6 | 7.20 | 0.00 | 4.81 |
| Detection | yolov8n | 320;480;640;960 | 1500;2000;2400 | 6 | 13 | 1.24 | 4.58 | 2.59 |
| Detection | yolov8s | 640 | 1500;2000;2400 | 3 | 6 | 1.16 | 0.00 | 1.77 |

Reproduce with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/architecture_diagnostics.py` then `.venv/bin/python scripts/architecture_diagnostic_report.py` from `analytics/`. `provenance.json` records raw input and source hashes and prediction-reconstruction checks.
