# Optimized Pi power and energy predictors — report

**The optimization produced useful gains, especially for known architectures, but it has not established a new independently validated battery-ready result.** The bounded search and its one recorded follow-up are complete. Earlier R8/R9 results and the accepted LLM decision are preserved.

## Most promising fixed candidate

| Use case | Target | Full-data baseline median (%) | Final candidate median (%) | Full-data baseline worst (%) | Final candidate worst (%) |
|---|---|---|---|---|---|
| Known architecture / new configuration | Energy | 6.24 | 2.00 | 35.96 | 10.70 |
| Known architecture / new configuration | Power | 1.33 | 0.96 | 10.02 | 4.45 |
| Unseen architecture | Energy | 9.47 | 5.87 | 63.04 | 18.84 |
| Unseen architecture | Power | 1.50 | 1.05 | 10.93 | 9.45 |
| Later measurement day | Energy | 7.62 | 3.26 | 63.28 | 16.91 |
| Later measurement day | Power | 1.95 | 0.90 | 6.35 | 5.59 |


This candidate uses a physical runtime/power anchor plus a fixed residual Gaussian process. Both it and the baseline in this table use the same full outer-training pool; excluded test groups are never fitted. Energy and power use a Matérn-1.5 kernel (length 3, white-noise variance 0.1 in normalized log-residual units) with training-only residual normalization. The full-training peak center is a regularized family/architecture model. No hyperparameters were changed during this final follow-up.

These are development results. Each point model must remain paired with the interval procedure evaluated with it. The final candidate has more conservative intervals than some first-screen alternatives; both are retained below.

## 1. Accuracy improved

| Use case | Prediction | Baseline median error (%) | Optimized median error (%) | Baseline worst error (%) | Optimized worst error (%) |
|---|---|---|---|---|---|
| Known architecture / new configuration | Energy | 7.41 | 1.98 | 40.71 | 14.78 |
| Known architecture / new configuration | Power | 1.28 | 0.86 | 10.03 | 6.80 |
| Unseen architecture | Energy | 9.62 | 5.83 | 71.94 | 35.80 |
| Unseen architecture | Power | 1.66 | 1.33 | 11.31 | 10.35 |
| Later measurement day | Energy | 8.72 | 3.29 | 62.66 | 25.83 |
| Later measurement day | Power | 2.23 | 1.61 | 7.57 | 6.03 |


These are held-out development predictions from 307 measurements, 135 configurations and 50 FP32 vision architectures. The baselines were refitted on the same proper-fit partitions as the new models. Values are configuration-level median and worst errors across repeated splits, not training errors and not the published R8 final-test scores.

The larger gains came from physical runtime × power models combined with learned residual corrections, and from sharing information across related architectures while allowing a known architecture to use measurements at other configurations. The chosen algorithm was selected inside each training fold; it was not chosen by looking at that fold’s test error.

![Held-out error distributions for baseline and optimized predictors](accuracy.png)

## 2. Uncertainty: a useful tradeoff, not simply the narrowest band

The table shows a reasonable **development shortlist**, chosen after reviewing the screen. It is not a pre-frozen independent evaluation. For energy, simple constant-scale conformal calibration generally worked better than the more complicated scale estimators. Power benefited from a ridge-estimated error scale. Peak models needed extra allowance to cover entire held-out groups.

| Use case | Target | Scale rule | Cell coverage (%) | Complete-group coverage (%) | Half-width / peak slack (%) |
|---|---|---|---|---|---|
| Known architecture / new configuration | energy_mJ | constant | 93.01 | 91.67 | 6.35 |
| Known architecture / new configuration | mean_P_W | ridge | 95.43 | 94.64 | 4.43 |
| Known architecture / new configuration | peak_W_max_1ms | ridge | 96.51 | 93.15 | 11.46 |
| Unseen architecture | energy_mJ | constant | 97.07 | 94.67 | 19.82 |
| Unseen architecture | mean_P_W | ridge | 92.29 | 90.00 | 5.70 |
| Unseen architecture | peak_W_max_1ms | knn | 97.29 | 91.33 | 22.65 |
| Later measurement day | energy_mJ | constant | 92.68 | 92.68 | 19.08 |
| Later measurement day | mean_P_W | ridge | 93.90 | 92.68 | 4.08 |
| Later measurement day | peak_W_max_1ms | ridge | 95.12 | 95.12 | 21.32 |


Half-width is relative to predicted energy/power. Peak slack is the excess of the predicted upper envelope over observed peak power; it is a different quantity. Complete-group coverage counts an architecture/configuration only if all its measured cells are covered. Repeated split seeds reuse observations and do not create independent measurements.

For known architectures, the energy band can be substantially narrower than the earlier model while maintaining useful coverage. For genuinely new architectures, uncertainty still needs to be wider. Tightening it purely to satisfy a numerical gate would not be supported.

## 3. Final data-efficiency follow-up

This follow-up lets the fixed model use all available outer-training observations and estimates uncertainty through grouped leave-one-out refits. A full-training baseline is included to separate data-volume gains from modeling gains. Outer-test groups remain excluded. No additional parameter search was performed. Its matched point-error results are shown at the beginning of this report.

The interval construction is inspired by [jackknife+](https://arxiv.org/abs/1905.02928). The standard theory concerns exchangeable samples; this grouped, normalized adaptation and later-day application are assessed empirically. No automatic conditional or whole-architecture coverage theorem is claimed.

| Evaluation | Target | Cell coverage (%) | Complete-group coverage (%) | Half-width / peak slack (%) |
|---|---|---|---|---|
| forward_day | energy_mJ | 95.12 | 95.12 | 11.07 |
| forward_day | mean_P_W | 95.12 | 95.12 | 4.17 |
| forward_day | peak_W_max_1ms | 100.00 | 100.00 | 32.50 |
| seen_configuration | energy_mJ | 99.73 | 99.40 | 10.83 |
| seen_configuration | mean_P_W | 97.18 | 95.24 | 3.60 |
| seen_configuration | peak_W_max_1ms | 96.91 | 93.45 | 27.05 |
| unseen_architecture | energy_mJ | 99.67 | 98.00 | 19.99 |
| unseen_architecture | mean_P_W | 97.39 | 94.00 | 5.18 |
| unseen_architecture | peak_W_max_1ms | 99.35 | 96.00 | 27.27 |


## Peak-baseline fairness audit

The initial refitted control used forward-only ratios. R8 originally learned the largest peak/mean ratio across forward, warm-up and first-call phases. Before finalizing the claims, those original recipe phases were restored in an audit on the same eligible training cells and unchanged splits. No candidate was retuned. These are restricted-domain recipe controls, not the original published R8 score.

| Use case | Pipeline | Cell coverage (%) | Complete-group coverage (%) | Median upper-envelope slack (%) |
|---|---|---|---|---|
| Known architecture / new configuration | R8 recipe: energy/runtime | 92.47 | 87.80 | 32.58 |
| Known architecture / new configuration | R8 recipe: direct power | 97.31 | 94.64 | 21.48 |
| Known architecture / new configuration | Optimized peak model | 96.51 | 93.15 | 11.46 |
| Unseen architecture | R8 recipe: energy/runtime | 85.88 | 72.67 | 27.56 |
| Unseen architecture | R8 recipe: direct power | 96.09 | 84.67 | 22.27 |
| Unseen architecture | Optimized peak model | 97.29 | 91.33 | 22.65 |
| Later measurement day | R8 recipe: energy/runtime | 93.90 | 92.68 | 36.69 |
| Later measurement day | R8 recipe: direct power | 100.00 | 100.00 | 28.65 |
| Later measurement day | Optimized peak model | 95.12 | 95.12 | 21.32 |


The direct-power baseline is already strong. The optimized peak model primarily trades some excess allowance for coverage; it does not dominate that simpler control in every regime.

## Whole-family stress audit

The fixed candidate was also tested with every member of one architecture family removed from fitting at a time (14 family groups). This is harder than excluding a single architecture while retaining its relatives. Groups use the existing repository taxonomy: for example, mobile combines MobileNet, EfficientNet, MNASNet and ShuffleNet, while resnet includes ResNeXt and Wide ResNet. The audit made no new model or parameter choices. It reports point accuracy only; earlier intervals are not claimed to remain calibrated under this family shift. Peak rows compare center estimates; their baseline is the simple physical center, rather than R8’s upper envelope.

| Target | Method | Median error (%) | P90 error (%) | Worst error (%) |
|---|---|---|---|---|
| energy_mJ | baseline | 18.47 | 41.65 | 92.84 |
| energy_mJ | fixed_full | 7.51 | 17.45 | 24.25 |
| mean_P_W | baseline | 1.73 | 5.81 | 11.13 |
| mean_P_W | fixed_full | 2.10 | 5.36 | 9.64 |
| peak_W_max_1ms | baseline | 7.03 | 19.30 | 27.80 |
| peak_W_max_1ms | fixed_full | 5.11 | 12.77 | 30.06 |


Energy improved substantially under this harder shift. Mean-power median error became slightly worse than the baseline, although its worst error improved. The peak-center worst error also became worse. Those regressions are retained rather than hidden by the aggregate energy gain. See `family_summary.csv` for every family and `family_split_audit.json` for memberships.

## 4. What remains unresolved

- Completely unseen architectures still have larger tail errors than known architectures. The worst cases and split sensitivity are retained in the technical report; median accuracy alone is insufficient for a battery-sizing claim.
- Earlier R9 methods remain useful competitors. The first-seed comparison against the earlier quantile and scaled-GP methods is saved in `earlier_r9_reference.csv`; the new model is not assumed to dominate every previous method on every target.
- Mission composition, startup costs, camera/Wi-Fi and cross-component error correlations have not been independently tested with these replacements. Per-image improvements do not directly establish the whole-mission gates.
- This work covers FP32 vision at batch 1 and four threads. It does not unlock INT8/FP16, long-duration scope, or another Pi unit. The LLM acceptance is unchanged.

One concrete regression: on the matching first-seed known-architecture power test, the earlier scaled GP's median error was 0.78%, versus 0.96% for the fixed full-training candidate. The corresponding worst errors were 5.72% and 4.34%. This is a tradeoff between median and tail behavior, so the earlier GP remains a candidate for fresh validation.

## 5. Recommendation

Advance the training-fold selection procedure and the fixed full-training candidate as a short list, keeping the simple direct-power peak calculation as a control. Retain the measured-timing option for unfamiliar architectures. Freeze the selected pipelines, interval rules, scope and evaluation criteria before collecting new independent configurations and architectures. No deployment or numerical flag change has been made from this development study.

The search is stopped here because the remaining question is transfer to fresh observations, not whether another round of development-set tuning can improve a displayed number.

## Evidence and reproducibility

- [Technical report](technical_report.md): all regimes, uncertainty alternatives, seed sensitivity, bootstrap comparisons, worst cases and selected families.
- [Point summaries](point_summary.csv), [interval summaries](interval_summary.csv), [full-training point summaries](full_point_summary.csv), [full-training interval summaries](full_interval_summary.csv).
- `protocol.json`, `followup_protocol.json`, `inner_candidates.csv`, saved predictions, split/omission audits and version/file fingerprints record the experiment. The data and decisions were separated into proper fitting, calibration and outer testing.
- Integrity tests verify target isolation, group/date boundaries, repeat handling, and finite-sample order statistics. No R8 final-test labels were used in fitting.
