# Optimization report: energy, power and predictive uncertainty

**Status: development comparison complete; no replacement has been deployed.** This report preserves the earlier R8 and R9 results, records the broader search, and shows the failures as well as the gains. The LLM acceptance remains unchanged.

## What changed and what the numbers mean

The study compared a bounded set of architecture/family-aware regressions, physically factored runtime × power models, same-architecture scaling, residual trees, residual Gaussian processes, and small ensembles. Model and hyperparameter choices were made inside the training partition. The `selected` pipeline is the inner-selected choice, not the model with the lowest outer-test error.

Scope: the same **307 cells, 135 configurations and 50 FP32 vision architectures**, at batch 1 and four threads. No extra Pi measurements or previously inspected R8 final-test labels entered fitting. Existing data was reused for development, so repeated experimentation can still introduce selection optimism; a fresh independent evaluation remains necessary.

Known-architecture prediction can use measurements of that architecture at other configurations. Unseen-architecture tests exclude every configuration of the held-out architecture from both fitting and calibration. These are different deployment capabilities.

| Evaluation | Target | Baseline median error (%) | Optimized median error (%) | Baseline P90 error (%) | Optimized P90 error (%) | Baseline worst (%) | Optimized worst (%) |
|---|---|---|---|---|---|---|---|
| Later measurement day | energy_mJ | 8.72 | 3.29 | 18.39 | 10.54 | 62.66 | 25.83 |
| Later measurement day | mean_P_W | 2.23 | 1.61 | 4.85 | 3.90 | 7.57 | 6.03 |
| Known architecture / new configuration | energy_mJ | 7.41 | 1.98 | 17.87 | 5.70 | 40.71 | 14.78 |
| Known architecture / new configuration | mean_P_W | 1.28 | 0.86 | 4.38 | 2.56 | 10.03 | 6.80 |
| Unseen architecture | energy_mJ | 9.62 | 5.83 | 25.07 | 12.60 | 71.94 | 35.80 |
| Unseen architecture | mean_P_W | 1.66 | 1.33 | 5.24 | 5.19 | 11.31 | 10.35 |


Point errors above are calculated on configuration-average observations. Individual-cell median errors, Core/ViT breakdowns, all family winners and every seed are in `point_summary.csv` and `seed_summary.csv`. The baselines are refitted inside the same reduced training partitions; these are not the published R8 holdout scores.

## Scientific controls

- Five architecture-excluded folds and five known-configuration folds were repeated with three fixed split seeds. Three chronological later-day challenges were run once. That is 33 outer jobs, not 33 independent datasets.
- Inner splits matched the intended task: architecture separation for new architectures; configuration separation while retaining the architecture in fitting for known architectures; past-to-future selection when the training dates allowed it.
- Repeats of a configuration stayed together. Feature scaling, model effects, residual corrections, ensemble weights and uncertainty-scale models were fitted from proper-fit data only. Calibration and outer-test targets did not select parameters.
- Ninety-percent split-conformal intervals used calibration-group maximum residuals and the finite-sample rank. Calibration groups were architectures for unseen tests and configurations for known tests. Too few groups produce an unbounded interval.
- Constant, ridge-based and nearest-neighbor uncertainty scales were all retained. Each applies one rule uniformly within a pipeline; no per-test-case choice of the narrowest interval was made.
- Protocol and stopping rules were committed before this screen. All inner scores, outer predictions, split memberships and version/file fingerprints are retained. This is exploratory optimization after previous results were inspected, not a new confirmatory study.

## Uncertainty: width together with coverage

Coverage below refers to individual measured cells. Complete-group coverage counts a held-out architecture or configuration only if every measurement in that group is covered. Prediction evaluations across seeds reuse the same measured cells; they do not increase the number of independent observations.

### Known architecture / new configuration

| Target | Pipeline | Scale rule | Cell coverage (%) | Complete-group coverage (%) | Median half-width (%) |
|---|---|---|---|---|---|
| energy_mJ | baseline | constant | 94.49 | 93.45 | 28.24 |
| energy_mJ | selected | constant | 93.01 | 91.67 | 6.35 |
| energy_mJ | selected | knn | 95.30 | 94.05 | 9.39 |
| energy_mJ | selected | ridge | 94.76 | 91.96 | 7.85 |
| mean_P_W | baseline | constant | 94.49 | 93.75 | 5.57 |
| mean_P_W | selected | constant | 96.51 | 94.35 | 4.04 |
| mean_P_W | selected | knn | 96.64 | 96.13 | 4.95 |
| mean_P_W | selected | ridge | 95.43 | 94.64 | 4.43 |


### Unseen architecture

| Target | Pipeline | Scale rule | Cell coverage (%) | Complete-group coverage (%) | Median half-width (%) |
|---|---|---|---|---|---|
| energy_mJ | baseline | constant | 95.22 | 93.33 | 37.69 |
| energy_mJ | selected | constant | 97.07 | 94.67 | 19.82 |
| energy_mJ | selected | knn | 96.85 | 95.33 | 34.33 |
| energy_mJ | selected | ridge | 93.92 | 93.33 | 26.10 |
| mean_P_W | baseline | constant | 89.79 | 86.00 | 5.75 |
| mean_P_W | selected | constant | 93.70 | 93.33 | 6.33 |
| mean_P_W | selected | knn | 94.68 | 88.67 | 8.31 |
| mean_P_W | selected | ridge | 92.29 | 90.00 | 5.70 |


### Later measurement day

| Target | Pipeline | Scale rule | Cell coverage (%) | Complete-group coverage (%) | Median half-width (%) |
|---|---|---|---|---|---|
| energy_mJ | baseline | constant | 92.68 | 92.68 | 40.99 |
| energy_mJ | selected | constant | 92.68 | 92.68 | 19.08 |
| energy_mJ | selected | knn | 92.68 | 92.68 | 56.23 |
| energy_mJ | selected | ridge | 90.24 | 90.24 | 46.55 |
| mean_P_W | baseline | constant | 90.24 | 90.24 | 6.50 |
| mean_P_W | selected | constant | 100.00 | 100.00 | 6.59 |
| mean_P_W | selected | knn | 90.24 | 87.80 | 6.45 |
| mean_P_W | selected | ridge | 93.90 | 92.68 | 4.08 |


## Peak-power envelopes

The target is the maximum 1 ms averaged forward-phase power. An upper envelope intentionally exceeds most observations. Its usefulness is judged by coverage and excess power allowance (slack), rather than treating an upper quantile as a typical-power point estimate.

The R8-style peak calculation (energy / runtime × peak ratio) and its direct-power variant remain explicit controls. The initial controls learned ratios from forward phases only; the separately recorded parity audit restores the original recipe that takes the maximum ratio across forward, warm-up and first-call infer phases. Both sets are retained. The audit matches the restricted FP32 data and splits; it is not a rescore of the original wider R8 training corpus. The optimized point model predicts the peak center; a separate one-sided group calibration supplies its upper envelope. The `baseline` calibrated peak center is the simple physical anchor, not the original R8 upper envelope.

### Known architecture / new configuration

| Pipeline | Scale rule | Cell coverage (%) | Complete-group coverage (%) | Median upper-envelope slack (%) |
|---|---|---|---|---|
| baseline | constant | 93.68 | 89.58 | 15.98 |
| Direct power, forward-only ratio | raw | 96.51 | 93.75 | 20.05 |
| R8-style forward-only ratio | raw | 91.40 | 87.20 | 29.43 |
| Direct power, R8 infer-phase recipe | original_infer_phase_recipe | 97.31 | 94.64 | 21.48 |
| R8 infer-phase recipe | original_infer_phase_recipe | 92.47 | 87.80 | 32.58 |
| selected | constant | 93.15 | 87.20 | 9.93 |
| selected | knn | 96.24 | 92.56 | 12.44 |
| selected | ridge | 96.51 | 93.15 | 11.46 |


### Unseen architecture

| Pipeline | Scale rule | Cell coverage (%) | Complete-group coverage (%) | Median upper-envelope slack (%) |
|---|---|---|---|---|
| baseline | constant | 98.37 | 94.00 | 30.66 |
| Direct power, forward-only ratio | raw | 94.79 | 82.00 | 19.85 |
| R8-style forward-only ratio | raw | 83.39 | 70.67 | 25.03 |
| Direct power, R8 infer-phase recipe | original_infer_phase_recipe | 96.09 | 84.67 | 22.27 |
| R8 infer-phase recipe | original_infer_phase_recipe | 85.88 | 72.67 | 27.56 |
| selected | constant | 97.50 | 89.33 | 25.48 |
| selected | knn | 97.29 | 91.33 | 22.65 |
| selected | ridge | 97.07 | 89.33 | 17.77 |


### Later measurement day

| Pipeline | Scale rule | Cell coverage (%) | Complete-group coverage (%) | Median upper-envelope slack (%) |
|---|---|---|---|---|
| baseline | constant | 95.12 | 95.12 | 20.12 |
| Direct power, forward-only ratio | raw | 95.12 | 95.12 | 26.09 |
| R8-style forward-only ratio | raw | 92.68 | 90.24 | 33.83 |
| Direct power, R8 infer-phase recipe | original_infer_phase_recipe | 100.00 | 100.00 | 28.65 |
| R8 infer-phase recipe | original_infer_phase_recipe | 93.90 | 92.68 | 36.69 |
| selected | constant | 100.00 | 100.00 | 17.60 |
| selected | knn | 97.56 | 97.56 | 23.78 |
| selected | ridge | 95.12 | 95.12 | 21.32 |


## Stability, failures and interpretation

Three split seeds test sensitivity to which development architectures/configurations were reserved for calibration. They cannot substitute for new measured architectures, a later independent lab session, or another Pi.

| Split seed | Evaluation | Target | Pipeline | Median error (%) | Worst error (%) |
|---|---|---|---|---|---|
| 20261208 | forward_day | energy_mJ | baseline | 8.72 | 62.66 |
| 20261208 | forward_day | energy_mJ | selected | 3.29 | 25.83 |
| 20261208 | forward_day | mean_P_W | baseline | 2.23 | 7.57 |
| 20261208 | forward_day | mean_P_W | selected | 1.61 | 6.03 |
| 20261208 | seen_configuration | energy_mJ | baseline | 7.08 | 33.53 |
| 20261209 | seen_configuration | energy_mJ | baseline | 7.32 | 38.40 |
| 20261210 | seen_configuration | energy_mJ | baseline | 7.80 | 40.71 |
| 20261208 | seen_configuration | energy_mJ | selected | 1.87 | 11.42 |
| 20261209 | seen_configuration | energy_mJ | selected | 1.95 | 12.08 |
| 20261210 | seen_configuration | energy_mJ | selected | 2.32 | 14.78 |
| 20261208 | seen_configuration | mean_P_W | baseline | 1.32 | 9.82 |
| 20261209 | seen_configuration | mean_P_W | baseline | 1.33 | 10.03 |
| 20261210 | seen_configuration | mean_P_W | baseline | 1.22 | 9.93 |
| 20261208 | seen_configuration | mean_P_W | selected | 0.86 | 5.25 |
| 20261209 | seen_configuration | mean_P_W | selected | 0.94 | 6.80 |
| 20261210 | seen_configuration | mean_P_W | selected | 0.73 | 4.69 |
| 20261208 | unseen_architecture | energy_mJ | baseline | 8.26 | 65.27 |
| 20261209 | unseen_architecture | energy_mJ | baseline | 9.15 | 68.42 |
| 20261210 | unseen_architecture | energy_mJ | baseline | 11.74 | 71.94 |
| 20261208 | unseen_architecture | energy_mJ | selected | 6.00 | 21.40 |
| 20261209 | unseen_architecture | energy_mJ | selected | 6.18 | 35.80 |
| 20261210 | unseen_architecture | energy_mJ | selected | 5.66 | 26.54 |
| 20261208 | unseen_architecture | mean_P_W | baseline | 1.58 | 11.31 |
| 20261209 | unseen_architecture | mean_P_W | baseline | 1.64 | 10.59 |
| 20261210 | unseen_architecture | mean_P_W | baseline | 1.72 | 10.39 |
| 20261208 | unseen_architecture | mean_P_W | selected | 1.27 | 8.46 |
| 20261209 | unseen_architecture | mean_P_W | selected | 1.25 | 9.51 |
| 20261210 | unseen_architecture | mean_P_W | selected | 1.65 | 10.35 |


Paired differences below average configurations and seeds within each architecture, then bootstrap architectures (3,000 resamples). Negative means lower error than the baseline. The intervals are descriptive and are not multiplicity-adjusted hypothesis tests. All-covered samples do not establish zero future failure probability.

| evaluation | target | architectures | mean_error_difference_pp | bootstrap_low_pp | bootstrap_high_pp |
|---|---|---|---|---|---|
| forward_day | energy_mJ | 24 | -5.67 | -10.78 | -1.37 |
| forward_day | mean_P_W | 24 | -0.61 | -1.06 | -0.25 |
| seen_configuration | energy_mJ | 27 | -6.29 | -8.73 | -4.39 |
| seen_configuration | mean_P_W | 27 | -0.71 | -1.20 | -0.31 |
| unseen_architecture | energy_mJ | 50 | -6.28 | -9.15 | -3.71 |
| unseen_architecture | mean_P_W | 50 | -0.28 | -0.59 | 0.05 |


### Worst optimized energy cases

| evaluation | seed | base_model | truth | prediction | error_pct |
|---|---|---|---|---|---|
| unseen_architecture | 20261209 | alexnet | 1284.81 | 824.81 | 35.80 |
| unseen_architecture | 20261210 | mbv2 | 485.14 | 613.91 | 26.54 |
| forward_day | 20261208 | vitb32 | 2445.21 | 3076.80 | 25.83 |
| unseen_architecture | 20261209 | vitl32 | 9808.92 | 7291.44 | 25.67 |
| unseen_architecture | 20261208 | googlenet | 757.23 | 595.21 | 21.40 |
| unseen_architecture | 20261210 | mbv2 | 589.41 | 709.77 | 20.42 |
| unseen_architecture | 20261208 | shufv2x05 | 146.82 | 117.36 | 20.07 |
| unseen_architecture | 20261209 | googlenet | 757.23 | 605.95 | 19.98 |
| unseen_architecture | 20261210 | mnasnet05 | 316.61 | 378.43 | 19.52 |
| unseen_architecture | 20261210 | googlenet | 757.23 | 610.66 | 19.36 |
| forward_day | 20261208 | googlenet | 757.23 | 614.36 | 18.87 |
| unseen_architecture | 20261208 | googlenet | 874.66 | 712.86 | 18.50 |


### Which model families were selected

| evaluation | target | family | folds_selected |
|---|---|---|---|
| forward_day | energy_mJ | gp | 2 |
| forward_day | energy_mJ | hierarchy | 1 |
| forward_day | mean_P_W | baseline | 1 |
| forward_day | mean_P_W | boost | 1 |
| forward_day | mean_P_W | gp | 1 |
| forward_day | peak_W_max_1ms | hierarchy | 3 |
| seen_configuration | energy_mJ | boost | 2 |
| seen_configuration | energy_mJ | ensemble | 7 |
| seen_configuration | energy_mJ | gp | 4 |
| seen_configuration | energy_mJ | trees | 2 |
| seen_configuration | mean_P_W | boost | 1 |
| seen_configuration | mean_P_W | ensemble | 8 |
| seen_configuration | mean_P_W | gp | 4 |
| seen_configuration | mean_P_W | hierarchy | 1 |
| seen_configuration | mean_P_W | trees | 1 |
| seen_configuration | peak_W_max_1ms | ensemble | 9 |
| seen_configuration | peak_W_max_1ms | gp | 4 |
| seen_configuration | peak_W_max_1ms | hierarchy | 2 |
| unseen_architecture | energy_mJ | boost | 2 |
| unseen_architecture | energy_mJ | gp | 13 |
| unseen_architecture | mean_P_W | baseline | 3 |
| unseen_architecture | mean_P_W | ensemble | 7 |
| unseen_architecture | mean_P_W | gp | 3 |
| unseen_architecture | mean_P_W | hierarchy | 1 |
| unseen_architecture | mean_P_W | trees | 1 |
| unseen_architecture | peak_W_max_1ms | ensemble | 11 |
| unseen_architecture | peak_W_max_1ms | gp | 1 |
| unseen_architecture | peak_W_max_1ms | hierarchy | 3 |


## Limits and next decision

- This report does not change a BATTERY_READY flag or a frozen threshold. It does not present development fit improvements as an independent pass.
- Average power, per-image energy and peak power are different targets. Success on one does not establish success on the others.
- Mission composition, startup costs, camera/Wi-Fi power and uncertainty correlations have not been independently revalidated with these candidate models. A per-image interval is not automatically a validated whole-mission band.
- Data scope remains FP32, batch 1, four threads on this measurement rig. INT8, FP16, different thread counts and long-duration behavior have not been unlocked by this optimization.
- Fresh confirmation should freeze a short candidate list, feature/calibration definitions and coverage/error criteria before collecting entirely unmeasured configurations and new architectures, with explicit timing separation.

## Reproduction and artifacts

The final branch includes outputs, and the runners refuse to overwrite them. Reproduce the fits in a fresh worktree at the pre-output implementation commit, using the existing analytics environment:

```bash
git worktree add /tmp/pi-power-optimization-repro a101e04
cd /tmp/pi-power-optimization-repro/analytics
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
OPT_PY=/home/macc-2026/agy-work/r8-int/analytics/.venv/bin/python
$OPT_PY -m pytest -q tests/test_optimization.py tests/test_probabilistic.py
$OPT_PY optimization.py --workers 3
$OPT_PY optimization_full.py
git merge --ff-only 540c724
git show r9-optimization:analytics/scripts/optimization_family_audit.py > scripts/optimization_family_audit.py
$OPT_PY scripts/optimization_family_audit.py
git merge --ff-only c1df137
git show r9-optimization:analytics/scripts/optimization_peak_baseline_audit.py > scripts/optimization_peak_baseline_audit.py
$OPT_PY scripts/optimization_peak_baseline_audit.py
git show r9-optimization:analytics/scripts/optimization_report.py > scripts/optimization_report.py
$OPT_PY scripts/optimization_report.py
```

The completed screen took 4.7 minutes. See `execution.json` for its code commit and timestamps; `run_metadata.json` for versions and fingerprints; `inner_candidates.csv` for all candidate scores; `point_predictions.csv` / `interval_predictions.csv` for every held-out prediction; `split_audit.json` for membership; `generalization_gaps.csv` for inner-versus-outer behavior. Protocol: `protocol.json`.
