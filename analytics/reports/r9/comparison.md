# R9 probabilistic predictor comparison

**Development evidence only.** This study uses previously observed post-fix R8 training data. It does not create a new confirmatory battery-ready result. Frozen R8 scores and the user-accepted LLM result are unchanged.

## Data and protocol

The benchmark contains 307 cells, 135 configurations and 50 architectures. Scope: FP32 vision, batch 1, four threads, pinned 1500/2000/2400 MHz. Core and ViT/Swin/MaxViT are reported separately as well as together. No LLM or peripheral predictor was retrained.

Only cell IDs named by the committed R8 training table are eligible. Pre-fix data and R8 final-test sources (lockbox7, mission4, lmhold2) are absent. The corrected-camera mirror supplies the absorbed R7 holdouts. Each raw metadata/trace input and the derivation cache are fingerprinted in `input_manifest.json`.

A configuration is averaged only within the proper-fit partition. Targets are individual measured-cell observations; repeats do not become independent calibration groups. All inputs to prediction are static architecture/configuration descriptors; no measured runtime, power, energy or performance counters enter the candidate features.

The R8 baseline is its existing model form refitted inside each split on exactly the same proper-fit data as the candidates. Its previously fitted full-data coefficients and uncertainty bands are not reused. These benchmark errors therefore are not the published R8 holdout errors.

Outer splits: 5 architecture-group folds, 5 known-architecture configuration folds, and 3 chronological challenges. Full memberships are in `split_audit.json`. The chronological challenge fits on earlier days, calibrates on the preceding available day, and tests on a later day. These are UTC measurement-day blocks, not independent recorder restarts or a guaranteed 24-hour gap.

| UTC measurement day | Cells |
|---|---|
| 2026-11-25 | 171 |
| 2026-12-02 | 54 |
| 2026-12-03 | 28 |
| 2026-12-06 | 26 |
| 2026-12-07 | 28 |


Primary rules were committed at `a8217cd`, and the analysis implementation at `1deccc1`, before fitting. Three inner architecture-group folds choose only among the registered small grids using proper-fit data. Calibration and outer-test targets never choose parameters. The 90% interval calibration uses the finite-sample rank on group-maximum scores; insufficient groups produce an unbounded interval. These rules do not establish conditional coverage for every architecture, and temporal-shift results are descriptive.

The first GP used a fixed unit-amplitude kernel on log residuals and produced overly wide intervals. After seeing that primary result, a follow-up was recorded and committed at `55d74e1`: center and scale the GP using proper-fit residuals only (`normalize_y=True`). Kernel grids, folds and selection objective stayed fixed. Primary and follow-up predictions are both retained; the follow-up is not independent confirmation.

## Energy and power results

Errors below compare configuration-average predictions with configuration-average observations. Coverage is computed against individual cells. Width is relative to the predicted center. Cell coverage is descriptive; architecture-balanced coverage and cluster-bootstrap bounds are also available in `summary.csv`. Complete-group coverage counts a held-out architecture (or a held-out configuration in the other tests) only if every measured cell in that group is covered. This is the stronger event that the group-maximum calibration scores target; 90% cell coverage need not imply 90% complete-architecture coverage.

### Unseen architectures

**Energy per image**

| Method | Median error (%) | P90 error (%) | Worst error (%) | Cell coverage (%) | Complete-group coverage (%) | Median relative half-width (%) |
|---|---|---|---|---|---|---|
| Conformal quantile regression | 8.14 | 23.67 | 65.07 | 95.77 | 92.00 | 37.20 |
| GP residual (primary) | 6.83 | 21.35 | 65.51 | 99.35 | 98.00 | 76.52 |
| GP residual (scaling follow-up) | 7.88 | 22.73 | 65.33 | 94.46 | 88.00 | 47.72 |
| R8 refit baseline | 8.26 | 23.85 | 65.27 | 95.77 | 94.00 | 31.32 |


**Mean power**

| Method | Median error (%) | P90 error (%) | Worst error (%) | Cell coverage (%) | Complete-group coverage (%) | Median relative half-width (%) |
|---|---|---|---|---|---|---|
| Conformal quantile regression | 1.51 | 4.60 | 10.24 | 91.86 | 84.00 | 5.53 |
| GP residual (primary) | 1.20 | 4.40 | 8.34 | 100.00 | 100.00 | 76.52 |
| GP residual (scaling follow-up) | 1.37 | 5.03 | 10.02 | 91.53 | 88.00 | 5.16 |
| R8 refit baseline | 1.58 | 5.21 | 11.31 | 89.25 | 86.00 | 5.75 |


### New configurations of known architectures

**Energy per image**

| Method | Median error (%) | P90 error (%) | Worst error (%) | Cell coverage (%) | Complete-group coverage (%) | Median relative half-width (%) |
|---|---|---|---|---|---|---|
| Conformal quantile regression | 3.95 | 14.16 | 28.24 | 94.76 | 93.75 | 19.80 |
| GP residual (primary) | 3.54 | 12.75 | 28.19 | 100.00 | 100.00 | 58.52 |
| GP residual (scaling follow-up) | 5.00 | 13.89 | 30.45 | 95.97 | 95.54 | 17.56 |
| R8 refit baseline | 7.08 | 17.91 | 33.53 | 94.76 | 93.75 | 29.77 |


**Mean power**

| Method | Median error (%) | P90 error (%) | Worst error (%) | Cell coverage (%) | Complete-group coverage (%) | Median relative half-width (%) |
|---|---|---|---|---|---|---|
| Conformal quantile regression | 1.24 | 3.95 | 9.37 | 96.37 | 95.54 | 4.94 |
| GP residual (primary) | 0.71 | 2.50 | 4.80 | 100.00 | 100.00 | 58.52 |
| GP residual (scaling follow-up) | 0.78 | 2.42 | 5.72 | 96.37 | 95.54 | 4.69 |
| R8 refit baseline | 1.32 | 4.41 | 9.82 | 94.76 | 92.86 | 5.76 |


### Chronological later-day challenge

**Energy per image**

| Method | Median error (%) | P90 error (%) | Worst error (%) | Cell coverage (%) | Complete-group coverage (%) | Median relative half-width (%) |
|---|---|---|---|---|---|---|
| Conformal quantile regression | 6.34 | 16.32 | 61.82 | 93.90 | 92.68 | 36.84 |
| GP residual (primary) | 3.38 | 13.50 | 63.29 | 100.00 | 100.00 | 74.41 |
| GP residual (scaling follow-up) | 4.95 | 13.25 | 62.86 | 95.12 | 95.12 | 31.83 |
| R8 refit baseline | 8.72 | 18.39 | 62.66 | 92.68 | 92.68 | 40.99 |


**Mean power**

| Method | Median error (%) | P90 error (%) | Worst error (%) | Cell coverage (%) | Complete-group coverage (%) | Median relative half-width (%) |
|---|---|---|---|---|---|---|
| Conformal quantile regression | 1.88 | 3.82 | 6.81 | 97.56 | 97.56 | 6.05 |
| GP residual (primary) | 0.92 | 3.51 | 5.58 | 100.00 | 100.00 | 74.41 |
| GP residual (scaling follow-up) | 1.14 | 3.35 | 5.77 | 92.68 | 92.68 | 6.15 |
| R8 refit baseline | 2.23 | 4.85 | 7.57 | 90.24 | 90.24 | 6.50 |


### Later-day energy: known versus new architectures

The chronological energy baseline uses the fixed unseen-path ridge (alpha 1) uniformly. It is a controlled comparison of model forms, not an exact replay of R8 deployment routing between seen/unseen paths. This distinction does not affect the mean-power comparisons.

| method | architecture_seen_in_fit | cells | architectures | mdape_pct | max_ape_pct | cell_coverage_pct |
|---|---|---|---|---|---|---|
| Conformal quantile regression | False | 22 | 10 | 8.86 | 61.82 | 77.27 |
| Conformal quantile regression | True | 60 | 14 | 5.65 | 18.92 | 100.00 |
| GP residual (scaling follow-up) | False | 22 | 10 | 7.87 | 62.86 | 81.82 |
| GP residual (scaling follow-up) | True | 60 | 14 | 3.88 | 19.84 | 100.00 |
| R8 refit baseline | False | 22 | 10 | 8.87 | 62.66 | 72.73 |
| R8 refit baseline | True | 60 | 14 | 8.69 | 23.00 | 100.00 |


## Peak-power results

The peak target is the maximum 1 ms averaged forward-phase power, using the existing context-read and phase-boundary rules. Peak quantile output is a one-sided upper envelope, not a point estimate of typical power. Coverage must be considered alongside overestimation (upper-bound slack); smaller slack is better only if coverage is maintained.

The direct-power control changes the existing peak calculation from predicted energy / predicted runtime to the fold-fitted direct power predictor. It retains the same family peak ratios. This checks whether a simpler structural change explains an apparent improvement before adding a more complex peak model.

### Unseen architectures

| Method | Cell coverage (%) | Architecture-balanced coverage (%) | Complete-group coverage (%) | Median upper-bound slack (%) |
|---|---|---|---|---|
| Peak quantile regression | 93.49 | 94.85 | 88.00 | 22.51 |
| Direct-power control | 94.14 | 93.34 | 82.00 | 18.83 |
| R8 peak-ratio baseline | 81.76 | 80.71 | 70.00 | 23.26 |


### New configurations of known architectures

| Method | Cell coverage (%) | Architecture-balanced coverage (%) | Complete-group coverage (%) | Median upper-bound slack (%) |
|---|---|---|---|---|
| Peak quantile regression | 97.58 | 98.26 | 94.64 | 19.10 |
| Direct-power control | 97.18 | 97.12 | 94.64 | 20.67 |
| R8 peak-ratio baseline | 90.73 | 89.93 | 86.61 | 29.01 |


### Chronological later-day challenge

| Method | Cell coverage (%) | Architecture-balanced coverage (%) | Complete-group coverage (%) | Median upper-bound slack (%) |
|---|---|---|---|---|
| Peak quantile regression | 97.56 | 99.31 | 95.12 | 32.54 |
| Direct-power control | 95.12 | 94.44 | 95.12 | 26.09 |
| R8 peak-ratio baseline | 92.68 | 90.62 | 90.24 | 33.83 |


## Core and ViT power generalization

This is architecture-excluded validation, not a rescore of the capped R8 ViT holdout.

### core

| Method | Median error (%) | P90 error (%) | Worst error (%) | Cell coverage (%) | Complete-group coverage (%) | Median relative half-width (%) |
|---|---|---|---|---|---|---|
| Conformal quantile regression | 1.22 | 4.14 | 10.24 | 89.79 | 82.93 | 5.21 |
| GP residual (primary) | 1.09 | 3.34 | 8.34 | 100.00 | 100.00 | 66.76 |
| GP residual (scaling follow-up) | 1.07 | 3.87 | 10.02 | 91.91 | 87.80 | 4.69 |
| R8 refit baseline | 1.23 | 4.98 | 11.31 | 89.36 | 85.37 | 5.75 |


### vit

| Method | Median error (%) | P90 error (%) | Worst error (%) | Cell coverage (%) | Complete-group coverage (%) | Median relative half-width (%) |
|---|---|---|---|---|---|---|
| Conformal quantile regression | 2.60 | 5.48 | 8.16 | 98.61 | 88.89 | 8.54 |
| GP residual (primary) | 3.22 | 5.97 | 7.46 | 100.00 | 100.00 | 111.77 |
| GP residual (scaling follow-up) | 2.23 | 5.44 | 7.87 | 90.28 | 88.89 | 6.11 |
| R8 refit baseline | 2.74 | 5.32 | 7.97 | 88.89 | 88.89 | 5.75 |


## Paired architecture-cluster bootstrap

Difference is candidate minus baseline mean absolute log error, averaged equally across architectures. Negative is better. 95% bounds use 1,000 architecture-cluster bootstrap resamples. They describe this development comparison; they are not multiplicity-adjusted hypothesis tests or independent validation. Coverage bootstrap bounds can degenerate at 100% when there are no observed misses; that does not establish zero failure probability on future architectures.

| evaluation | target | method | mean_model_log_error_difference | ci_low | ci_high |
|---|---|---|---|---|---|
| forward_day | energy_mJ | Conformal quantile regression | -0.01178 | -0.02356 | 0.00046 |
| forward_day | energy_mJ | GP residual (primary) | -0.03008 | -0.04676 | -0.01375 |
| forward_day | energy_mJ | GP residual (scaling follow-up) | -0.02173 | -0.03886 | -0.00770 |
| forward_day | mean_P_W | Conformal quantile regression | -0.00466 | -0.00734 | -0.00231 |
| forward_day | mean_P_W | GP residual (primary) | -0.01073 | -0.01790 | -0.00346 |
| forward_day | mean_P_W | GP residual (scaling follow-up) | -0.00918 | -0.01403 | -0.00471 |
| seen_configuration | energy_mJ | Conformal quantile regression | -0.02133 | -0.03155 | -0.01177 |
| seen_configuration | energy_mJ | GP residual (primary) | -0.02824 | -0.04526 | -0.00995 |
| seen_configuration | energy_mJ | GP residual (scaling follow-up) | -0.01766 | -0.03249 | -0.00495 |
| seen_configuration | mean_P_W | Conformal quantile regression | -0.00186 | -0.00398 | -0.00005 |
| seen_configuration | mean_P_W | GP residual (primary) | -0.00868 | -0.01404 | -0.00419 |
| seen_configuration | mean_P_W | GP residual (scaling follow-up) | -0.00765 | -0.01182 | -0.00399 |
| unseen_architecture | energy_mJ | Conformal quantile regression | -0.00389 | -0.01145 | 0.00341 |
| unseen_architecture | energy_mJ | GP residual (primary) | -0.01888 | -0.03499 | -0.00388 |
| unseen_architecture | energy_mJ | GP residual (scaling follow-up) | -0.01101 | -0.02316 | 0.00043 |
| unseen_architecture | mean_P_W | Conformal quantile regression | -0.00250 | -0.00439 | -0.00072 |
| unseen_architecture | mean_P_W | GP residual (primary) | -0.00547 | -0.00903 | -0.00204 |
| unseen_architecture | mean_P_W | GP residual (scaling follow-up) | -0.00464 | -0.00739 | -0.00214 |


## Interpretation and next evaluation

- Inspect point error, coverage, width and worst-case failures together. A wider interval can achieve coverage without being useful, and a narrower interval can be overconfident.
- The quantile-regression approach and training-scaled GP are candidates for a fresh evaluation; no method is automatically promoted from these development results. Retain direct-power peak prediction as a simpler competing control.
- Mission uncertainty has not been recomposed or validated in this experiment. Per-image interval improvements do not automatically imply a mission band below 8.33%, and no BATTERY_READY flags have been changed.
- New-architecture tail errors and interval behavior remain part of the decision. Do not select solely by median accuracy.
- The present results favor quantile regression for known-architecture energy and the training-scaled GP for known-architecture mean power. Unseen-architecture energy has no clear overall winner: the GP scaling follow-up has wider bands and weaker complete-architecture coverage than the baseline. No candidate fixes the roughly 60-65% worst-case unseen-architecture energy errors in this development set.
- The peak quantile model improves coverage over the existing E/time-based peak baseline, but the simpler direct-power control is competitive or better on cell coverage and slack for unseen architectures. Both should remain candidates until an independently frozen evaluation resolves that tradeoff.
- Before new lab measurements: select and freeze the candidate pipelines, feature definitions, calibration procedure, coverage targets and failure criteria; reserve entirely unmeasured configurations and new architectures; specify actual cross-day separation. The spent R8 final-test data can support development diagnostics only.

## Reproduction

```bash
cd analytics
export ANALYTICS_DATA=/home/macc-2026/pi-power-data-rerun/root
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m pytest -q tests/test_probabilistic.py
.venv/bin/python probabilistic.py prepare
.venv/bin/python probabilistic.py run
.venv/bin/python probabilistic.py run --gp-scaled-only
.venv/bin/python probabilistic.py summarize
.venv/bin/python scripts/probabilistic_report.py
```

The follow-up checks the registered primary-prediction SHA256. Reproduction must preserve the recorded data, protocol and deterministic settings. See `run_metadata.json` for versions and code hashes.
