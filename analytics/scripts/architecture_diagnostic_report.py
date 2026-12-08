"""Render the repository diagnostic report from saved diagnostic tables."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/r9_optimization/diagnostics'


def table(frame):
    def fmt(v):
        return f'{v:.2f}' if isinstance(v, (float, np.floating)) else str(v)
    return '\n'.join(['| ' + ' | '.join(frame.columns) + ' |',
                      '| ' + ' | '.join(['---'] * len(frame.columns)) + ' |'] +
                     ['| ' + ' | '.join(map(fmt, row)) + ' |' for row in frame.itertuples(index=False, name=None)])


def main():
    cfg = pd.read_csv(OUT / 'config_diagnostics.csv')
    ops = pd.read_csv(OUT / 'operator_configs.csv')
    group = pd.read_csv(OUT / 'operator_group_cells.csv')
    sys = pd.read_csv(OUT / 'system_cells.csv')
    obs = pd.read_csv(ROOT / 'reports/r9/observations.csv')
    inventory = pd.read_csv(ROOT / 'reports/r9_optimization/breakdown/vision_models.csv')
    cases = cfg.groupby('task', sort=True).apply(lambda g: g.nsmallest(1, 'energy_error_pct'), include_groups=False)
    cases = cases.reset_index(level=0)
    power_case = cfg.nsmallest(1, 'power_error_pct')
    cases = pd.concat([cases, power_case], ignore_index=True).drop_duplicates('config_key')
    cases.to_csv(OUT / 'priority_cases.csv', index=False)
    rows = []
    for model, g in cfg.groupby('base_model'):
        meta = inventory[inventory.base_model == model].iloc[0]
        rows.append({'task': meta.task, 'base_model': model, 'sizes': meta.imgsz,
                     'clocks_mhz': meta.cpu_mhz, 'configurations': len(g), 'cells': meta.measured_cells,
                     'median_energy_abs_error_pct': g.energy_error_pct.abs().median(),
                     'worst_energy_underprediction_pct': max(0, -g.energy_error_pct.min()),
                     'worst_power_abs_error_pct': g.power_error_pct.abs().max(),
                     'maximum_config_repeat_energy_cv_pct': g.energy_repeat_cv_pct.max(),
                     'configurations_repeated_across_days': int((g.n_days > 1).sum())})
    models = pd.DataFrame(rows).sort_values(['task', 'base_model'])
    models.to_csv(OUT / 'model_summary.csv', index=False)
    model_display = models.copy()
    model_display['task'] = model_display.task.map({'Image classification: CNN': 'CNN',
        'Image classification: transformer/hybrid': 'Transformer/hybrid', 'Object detection': 'Detection'})
    lm = pd.read_csv(OUT / 'llm_phase_diagnostics.csv')
    lmrows = []
    for (request, phase), g in lm.groupby(['request', 'phase']):
        worst = g.loc[g.signed_error_pct.idxmin()]
        lmrows.append({'Request': request, 'Phase': phase, 'Configurations': len(g),
                       'Median absolute error (%)': g.signed_error_pct.abs().median(),
                       'Worst underprediction (%)': max(0, -g.signed_error_pct.min()),
                       'Worst-underprediction model': worst.model})
    lmsummary = pd.DataFrame(lmrows)
    lmsummary.to_csv(OUT / 'llm_phase_summary.csv', index=False)
    plan = pd.DataFrame([
        {'priority': 1, 'change': 'Operator geometry and movement descriptors',
         'evidence': 'GoogLeNet pooling/copy costs; YOLO12n copy/bmm costs; all input_shapes empty',
         'implementation': 'Export kernel/group/stride and GEMM geometry; pool windows; copy/concat/transpose bytes and calls; tensor liveness estimates',
         'evaluation': 'Fit descriptor transforms only inside grouped training; test architecture and family holdouts',
         'new_power_measurements': 'Not required for the retrospective prototype; fresh holdout required for confirmation'},
        {'priority': 2, 'change': 'Operation-aware runtime and clock scaling',
         'evidence': 'GoogLeNet runtime anchor ~20% low; MaxViT/YOLO12n measured speedup below anchor',
         'implementation': 'Refine existing clock-independent memory terms with regularized operator-specific costs and working-set interactions',
         'evaluation': 'Score latency and power separately as well as energy; prevent compensating errors from hiding regressions',
         'new_power_measurements': 'Targeted clock/input-size sweeps and cross-day repeats after a fixed candidate exists'},
        {'priority': 3, 'change': 'Uncertainty under architecture mismatch',
         'evidence': 'YOLO12n has a close static neighbor but a large bias; one upper-bound miss',
         'implementation': 'Keep grouped empirical calibration; assess operation-level novelty and a separate timing-assisted route',
         'evaluation': 'One-sided energy coverage at cell and entire architecture level; interval width at matched coverage',
         'new_power_measurements': 'Freeze the uncertainty rule before new architecture/family evaluation'},
        {'priority': 4, 'change': 'Targeted evidence matrix',
         'evidence': 'Priority cases have same-day repeats only; operator shape data unavailable',
         'implementation': 'Recheck pooling-heavy CNN, copy/attention-heavy detector, hybrid transformer, and GEMM-heavy CNN across days',
         'evaluation': 'Separate known architecture, new architecture in a known family, entirely new family and later-day results',
         'new_power_measurements': 'Specify configurations, repetitions, labels, QC and stopping rules before collection'}])
    plan.to_csv(OUT / 'recommended_next_steps.csv', index=False)
    measurement = pd.DataFrame([
        {'purpose': 'Check systematic CNN runtime bias', 'workload': 'GoogLeNet 224', 'clocks_mhz': '1500;2000;2400', 'new_power_cells_if_two_repeats': 6},
        {'purpose': 'Separate input size and frequency effects', 'workload': 'YOLO12n 320;640', 'clocks_mhz': '1500;2000;2400', 'new_power_cells_if_two_repeats': 12},
        {'purpose': 'Check hybrid memory/frequency response', 'workload': 'MaxViT-T 224;288', 'clocks_mhz': '1500;2000;2400', 'new_power_cells_if_two_repeats': 12},
        {'purpose': 'Check independent mean-power bias', 'workload': 'ConvNeXt-T 224;320', 'clocks_mhz': '1500;2000;2400', 'new_power_cells_if_two_repeats': 12}])
    measurement['conditions'] = 'FP32; batch 1; threads 4; pinned clock; full fan; post-fix rig; new measurement day'
    measurement['status'] = 'Proposed diagnostic development data, not an independent architecture test; not collected'
    measurement.to_csv(OUT / 'proposed_measurement_matrix.csv', index=False)
    # Median across configurations is used only for descriptive profile summaries.
    grouped = group.groupby(['base_model', 'config_key', 'operation_group']).profile_self_share_pct.mean().reset_index()
    prof = grouped.groupby(['base_model', 'operation_group']).profile_self_share_pct.median().unstack(fill_value=0)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    names = ['googlenet', 'yolo12n', 'maxvitt', 'convnextt']
    colors = ['#377eb8', '#e6550d', '#31a354', '#984ea3']
    for name, color in zip(names, colors):
        g = cfg[cfg.base_model == name]
        for size, h in g.groupby('imgsz'):
            h = h.sort_values('cpu_mhz')
            axes[0].plot(h.cpu_mhz, h.energy_error_pct, marker='o', color=color,
                         linestyle='-' if size == g.imgsz.min() else '--', label=f'{name}, {size}')
    axes[0].axhline(0, color='black', linewidth=.8)
    axes[0].set(xlabel='Pinned clock (MHz)', ylabel='Signed energy error (%)', title='Fixed candidate: persistent architecture biases')
    axes[0].legend(fontsize=7, ncol=2, loc='upper center', bbox_to_anchor=(.5, -.15))
    cats = ['convolution', 'matrix_multiply', 'copy_conversion', 'pooling', 'normalization',
            'activation_softmax', 'layout_index_concat', 'allocation', 'other']
    # Use configuration means so each displayed stacked bar sums to 100%.
    shares = grouped.groupby(['base_model', 'operation_group']).profile_self_share_pct.mean().unstack(fill_value=0)
    base = np.zeros(len(names))
    for cat, color in zip(cats, plt.get_cmap('tab10').colors):
        heights = shares.reindex(names)[cat].to_numpy()
        axes[1].bar(names, heights, bottom=base, label=cat.replace('_', ' '), color=color)
        base += heights
    axes[1].set(ylabel='Share of profiled self CPU time (%)', title='Profiled frame 0: diagnostic operator mix', ylim=(0, 101))
    axes[1].tick_params(axis='x', labelrotation=15)
    axes[1].legend(fontsize=7, ncol=2, loc='upper center', bbox_to_anchor=(.5, -.15))
    fig.savefig(OUT / 'diagnostics.png', dpi=180)
    plt.close(fig)
    case_table = cases[['base_model', 'imgsz', 'cpu_mhz', 'energy_error_pct', 'power_error_pct',
                        'anchor_latency_error_pct', 'energy_repeat_cv_pct']].rename(columns={
        'base_model': 'Model', 'imgsz': 'Input', 'cpu_mhz': 'MHz', 'energy_error_pct': 'Energy error (%)',
        'power_error_pct': 'Power error (%)', 'anchor_latency_error_pct': 'Runtime anchor error (%)',
        'energy_repeat_cv_pct': 'Repeat energy CV (%)'})
    bounds = pd.read_csv(OUT / 'unseen_energy_bounds.csv')
    miss = bounds[bounds.upper_miss].iloc[0]
    clock = pd.read_csv(OUT / 'clock_scaling.csv')
    clock_cases = clock[(clock.base_model.isin(['googlenet', 'yolo12n', 'maxvitt'])) &
                        ((clock.imgsz == 224) | ((clock.base_model == 'maxvitt') & (clock.imgsz == 288)) |
                         ((clock.base_model == 'yolo12n') & (clock.imgsz == 640)))]
    clock_table = clock_cases[['base_model', 'imgsz', 'clock_ratio', 'observed_latency_speedup', 'anchor_latency_speedup']].rename(
        columns={'base_model': 'Model', 'imgsz': 'Input', 'clock_ratio': 'Clock increase (x)',
                 'observed_latency_speedup': 'Measured speedup (x)', 'anchor_latency_speedup': 'Anchor speedup (x)'})
    profile_table = prof.loc[names, ['pooling', 'copy_conversion', 'matrix_multiply']].reset_index().rename(
        columns={'base_model': 'Model', 'pooling': 'Pooling (%)', 'copy_conversion': 'Copy/conversion (%)', 'matrix_multiply': 'Matrix multiply (%)'})
    system_match = sys.merge(obs[['cell_id', 'cpu_mhz']], on='cell_id', validate='one_to_one')
    assert ((system_match.steady_freq_min_mhz == system_match.cpu_mhz) &
            (system_match.steady_freq_max_mhz == system_match.cpu_mhz)).all()
    text = [
        '# Architecture tail error diagnostic report', '',
        'The largest unseen-architecture errors are structured runtime and power biases. The next useful candidate is an '
        'operation-aware runtime model with better geometry, movement and frequency-response descriptors. Simply increasing '
        'predictor complexity is not supported by this diagnostic pass.', '',
        'This is a post hoc development analysis of the existing fixed candidate, not a new optimization or independent test. '
        'All 614 reconstructed energy/power cell predictions exactly match the saved results. The corpus contains '
        '307 measured cells, 135 configurations and 50 FP32 vision architectures (batch 1, four threads). '
        'Model parameters, earlier reports, acceptance decisions and raw measurements are unchanged.', '',
        '![Architecture energy bias and operator profiles](diagnostics.png)', '',
        '## Priority cases', '', table(case_table), '',
        'Negative errors mean underprediction relative to observed values. Repeated measurements are averaged within a '
        'configuration. Repeat CV describes available cells, all on one day for these cases; it is not a confidence interval. '
        'Errors exceed repeat CV in these cases, supporting a systematic-bias hypothesis without establishing its cause.', '',
        '**GoogLeNet:** the physical runtime anchor is 19.7–20.9% low at all three clocks. The energy GP multiplier is '
        '0.992–1.000, so the residual correction barely repairs that bias. Power is 1.6–4.8% high; runtime underprediction '
        'is the main component to investigate.', '',
        '**YOLO12n:** at input 320/2400 MHz, the runtime anchor is 19.2% low while final power is only 0.30% high. '
        'At input 640 both runtime and power contribute to underprediction, and the runtime scaling mismatch becomes visible. '
        'The nearest training architecture in the existing standardized static features is YOLO11n. A close static neighbor '
        'therefore does not by itself establish low prediction risk.', '',
        '**MaxViT-T:** runtime-anchor underprediction increases with clock and input size, reaching 17.1% at 288/2400 MHz. '
        'Power overprediction partly offsets it. The fixed GP energy correction remains near 1.00.', '',
        '**ConvNeXt-T:** the runtime anchor is 12.4–16.0% high while final power is 4.9–9.4% low. Their cancellation '
        'makes total energy look better than the separate component predictions. Mean-power and peak requirements must '
        'continue to be evaluated separately.', '',
        '## Operator evidence and its limits', '', table(profile_table), '',
        'Values are medians across configurations after averaging repeated profiles. Columns need not sum to 100%. '
        'These are shares of self CPU time in profiled frame 0; they are not shares of steady energy or clean runtime.', '',
        'GoogLeNet has substantial pooling and copy time. YOLO12n and MaxViT-T have substantial copy/conversion time. '
        'ConvNeXt-T is dominated by matrix multiplication in these profiles. These observations identify candidate '
        'descriptors; they do not prove that a particular operator caused the prediction error.', '',
        '**All 17,472 saved vision operator rows have empty input_shapes.** The harness records shapes but exports '
        '`prof.key_averages()` without grouping by input shape (`src/run.py`, `_op_rows`). Operator names, calls and '
        'self times survive; tensor geometry cannot be recovered from these tables alone. A future shape-grouped structural '
        'export should preserve exact operator geometry and validate that shapes are populated. Any profiling time remains '
        'outside clean scoring frames, and downstream readers need to handle multiple rows per operator.', '',
        '## Frequency response', '', table(clock_table), '',
        'Each row compares 1500 with 2400 MHz. The anchor already includes clock-independent weight/activation terms '
        'as well as costs proportional to 1/f. The proposed change is to refine those terms by operator and working set, '
        'not to add the first memory floor. MaxViT and YOLO12n show weaker measured speedup than the current anchor predicts. '
        'Counter ratios are consistent with a changing execution regime, but do not isolate memory bandwidth, cache effects '
        'or parallelism as a unique cause.', '',
        '## Measurement condition checks', '',
        f'All 307 cells have counter windows and sampled steady-state frequencies matching the requested clock on all four CPUs. '
        f'No sampled active throttle flags or steady sysfs undervoltage alarms were found. Steady temperature maxima range '
        f'from {sys.steady_temp_max_C.min():.2f} to {sys.steady_temp_max_C.max():.2f} C. Counter windows cover '
        f'{100 * sys.counter_coverage_fraction.min():.2f}–{100 * sys.counter_coverage_fraction.max():.2f}% of retained frame duration; '
        f'the minimum recorded event running fraction is {sys.counter_min_pct_running.min():.0f}%.', '',
        'Counter intervals are already corrected to the Pi clock. Only intervals within the retained steady-mode envelope '
        'are used; intervals overlapping slip-excluded frames are removed. Historical throttle bits are kept separate from '
        'active flags. These finite-rate samples do not rule out unsampled transients or establish a hardware cause.', '',
        '## One sided energy bounds', '',
        f'The existing grouped bound misses {int(bounds.upper_miss.sum())} upper observation out of {len(bounds)} held-out cells. '
        f'The missed cell is {miss.base_model}, 320/2400 MHz: observed {miss.truth:.2f} mJ versus upper bound '
        f'{miss.upper:.2f} mJ. The configuration mean is covered narrowly, showing why averaging repeats can hide '
        'a cell-level miss. These reused development cells are not independent evidence of a future failure probability.', '',
        'Report one-sided underprediction and bound coverage at cell, configuration and entire-architecture levels, '
        'alongside interval width. Complete mission sizing must additionally include idle, camera/radio, load/generation '
        'schedules and usable battery/converter assumptions. A point error threshold alone is insufficient.', '',
        '## LLM phases remain separate', '', table(lmsummary), '',
        'These are the original R8 holdout predictions, not R9 vision-optimization scores. Blind spec rows retain their '
        'original refusal/gating status; the numerical values are informative diagnostics, not newly enabled quotes. '
        'Timed rows use the existing calibration route. The user acceptance of LLM remains recorded separately from the '
        'unchanged frozen gate result. Prefill/decode and FP32/INT8 configurations remain separate in '
        '`llm_phase_diagnostics.csv`.', '',
        '## Recommended bounded next experiment', '',
        'Keep the current fixed physical-plus-GP model as baseline. Test one operation-aware runtime/power candidate '
        'with geometry/movement descriptors and regularized frequency response, scoring latency, mean power and energy '
        'separately. Retain a common physical energy relationship while checking uncertainty and component regressions. '
        'Do not add architecture-specific correction constants inferred from the cases above.', '',
        'Choose parameters only within grouped inner training. Retrospective architecture, family and later-day results '
        'remain development evidence because these data have already informed the feature design. Freeze the chosen '
        'features, parameters, uncertainty rule and success criteria before collecting a new independent evaluation. '
        'Compare tail underprediction and bound width at matched coverage; do not accept median gains that hide a '
        'worsening family-held-out power/peak result.', '',
        'The proposed targeted diagnostic collection is **42 power cells on a new day**, if two repeats are used for '
        'each condition below. It is not started and would be development data on familiar architectures. A separate '
        'frozen test needs architectures/families outside the data used to choose this candidate.', '',
        table(measurement[['workload', 'clocks_mhz', 'new_power_cells_if_two_repeats']].rename(columns={
            'workload': 'Workload and input', 'clocks_mhz': 'Clocks (MHz)', 'new_power_cells_if_two_repeats': 'Proposed cells'})), '',
        '## Model and configuration evidence', '',
        'Every architecture is listed below. All rows use FP32, batch 1 and four threads; size/clock lists do not imply '
        'that every Cartesian combination was measured. Full exact settings and component/counter/repeat diagnostics '
        'are in `config_diagnostics.csv`; operator details are in `operator_configs.csv`.', '',
        table(model_display[['task', 'base_model', 'sizes', 'clocks_mhz', 'configurations', 'cells', 'median_energy_abs_error_pct',
                      'worst_energy_underprediction_pct', 'worst_power_abs_error_pct']].rename(columns={
            'task': 'Task', 'base_model': 'Model', 'sizes': 'Inputs', 'clocks_mhz': 'MHz', 'configurations': 'Configs', 'cells': 'Cells',
            'median_energy_abs_error_pct': 'Energy median APE (%)', 'worst_energy_underprediction_pct': 'Worst energy under (%)',
            'worst_power_abs_error_pct': 'Worst power APE (%)'})), '',
        'Reproduce with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/architecture_diagnostics.py` '
        'then `.venv/bin/python scripts/architecture_diagnostic_report.py` from `analytics/`. '
        '`provenance.json` records raw input and source hashes and prediction-reconstruction checks.', '']
    (OUT / 'report.md').write_text('\n'.join(text))
    print(f'Wrote {OUT / "report.md"}')


if __name__ == '__main__':
    main()
