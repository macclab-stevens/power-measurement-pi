"""Summarize the bounded search, with evidence and limitations, from saved predictions."""
from __future__ import annotations

import json
from pathlib import Path
import platform
import sys

import numpy as np
import pandas as pd
import sklearn

ANA = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ANA))
import optimization as opt
import probabilistic as p

OUT = opt.OUT
EVAL = {'seen_configuration': 'Known architecture / new configuration',
        'unseen_architecture': 'Unseen architecture', 'forward_day': 'Later measurement day'}


def md(frame):
    def fmt(value):
        if isinstance(value, (float, np.floating)):
            return 'unbounded' if np.isinf(value) else ('n/a' if np.isnan(value) else f'{value:.2f}')
        return str(value).replace('|', '/')
    return ('| ' + ' | '.join(frame.columns) + ' |\n|' + '---|' * len(frame.columns) + '\n' +
            ''.join('| ' + ' | '.join(fmt(x) for x in row) + ' |\n' for row in frame.itertuples(index=False, name=None)))


def subgroups(frame):
    full = frame.copy()
    full['subgroup'] = 'all'
    separate = frame.copy()
    separate['subgroup'] = separate.base_model.map(lambda name: 'ViT' if mm_family(name) in ('vit', 'swin', 'maxvit') else 'Core')
    return pd.concat([full, separate], ignore_index=True)


def mm_family(name):
    import mode_a_models as mm
    return mm.family_of(name)


def point_metrics(points):
    rows, per_seed, worst = [], [], []
    for (ev, target, method, subgroup), g in subgroups(points).groupby(['evaluation', 'target', 'method', 'subgroup']):
        cfg = g.groupby(['seed', 'base_model', 'config_key'])[['truth', 'prediction']].mean()
        ape = np.abs(cfg.prediction / cfg.truth - 1) * 100
        row = {'evaluation': ev, 'target': target, 'method': method, 'subgroup': subgroup,
               'prediction_evaluations': len(g), 'unique_cells': g.cell_id.nunique(),
               'unique_architectures': g.base_model.nunique(), 'unique_configurations': g.config_key.nunique(),
               'mdape_pct': float(ape.median()), 'p90_ape_pct': float(ape.quantile(.9)), 'max_ape_pct': float(ape.max()),
               'cell_mdape_pct': float(np.median(np.abs(g.prediction / g.truth - 1)) * 100),
               'model_mean_log_error': float(np.abs(np.log(cfg.prediction / cfg.truth)).groupby('base_model').mean().mean())}
        rows.append(row)
        if subgroup == 'all':
            for seed, h in g.groupby('seed'):
                c = h.groupby(['base_model', 'config_key'])[['truth', 'prediction']].mean()
                err = np.abs(c.prediction / c.truth - 1) * 100
                per_seed.append({'seed': seed, 'evaluation': ev, 'target': target, 'method': method,
                                 'mdape_pct': float(err.median()), 'p90_ape_pct': float(err.quantile(.9)), 'max_ape_pct': float(err.max())})
            if method == 'selected':
                w = cfg.assign(error_pct=ape).reset_index()
                w['evaluation'], w['target'] = ev, target
                worst.append(w.sort_values('error_pct', ascending=False).head(20))
    return pd.DataFrame(rows), pd.DataFrame(per_seed), pd.concat(worst, ignore_index=True) if worst else pd.DataFrame()


def interval_metrics(intervals):
    rows = []
    for (ev, target, method, scale, subgroup), g in subgroups(intervals).groupby(['evaluation', 'target', 'method', 'scale', 'subgroup']):
        hits = (g.truth >= g.lower) & (g.truth <= g.upper)
        unit = g.seed.astype(str) + '/' + (g.base_model if ev == 'unseen_architecture' else g.fold.astype(str) + '/' + g.config_key)
        complete = pd.DataFrame({'unit': unit, 'hit': hits}).groupby('unit').hit.min()
        model = pd.DataFrame({'model': g.base_model, 'hit': hits}).groupby('model').hit.mean()
        width = (g.upper - g.lower) / (2 * g.prediction) * 100
        if target == 'peak_W_max_1ms':
            width = (g.upper / g.truth - 1) * 100
        rows.append({'evaluation': ev, 'target': target, 'method': method, 'scale': scale, 'subgroup': subgroup,
                     'unique_cells': g.cell_id.nunique(), 'prediction_evaluations': len(g),
                     'cell_coverage_pct': float(hits.mean() * 100), 'model_balanced_coverage_pct': float(model.mean() * 100),
                     'complete_group_coverage_pct': float(complete.mean() * 100),
                     'median_halfwidth_or_slack_pct': float(width.median()),
                     'p90_halfwidth_or_slack_pct': float(width.quantile(.9)),
                     'finite_bound_fraction': float(np.isfinite(g.upper).mean()),
                     'minimum_calibration_groups': int(g.calibration_groups.min())})
    return pd.DataFrame(rows)


def paired(points):
    rng = np.random.default_rng(20261208)
    rows = []
    for (ev, target), group in points.groupby(['evaluation', 'target']):
        if target == 'peak_W_max_1ms':
            continue
        base, selected = group[group.method == 'baseline'], group[group.method == 'selected']
        pair = selected.merge(base, on=['seed', 'fold', 'cell_id'], suffixes=('_selected', '_baseline'))
        # First average repeats/configurations/seeds inside each architecture.
        # Bootstrap the architectures, not the repeated prediction evaluations.
        d = (np.abs(pair.prediction_selected / pair.truth_selected - 1) - np.abs(pair.prediction_baseline / pair.truth_baseline - 1)) * 100
        diff = pd.DataFrame({'model': pair.base_model_selected, 'config': pair.config_key_selected, 'seed': pair.seed, 'delta': d})
        by_model = diff.groupby(['model', 'config', 'seed']).delta.mean().groupby('model').mean()
        samples = rng.choice(by_model.to_numpy(), (3000, len(by_model)), replace=True).mean(axis=1)
        rows.append({'evaluation': ev, 'target': target, 'architectures': len(by_model),
                     'mean_error_difference_pp': float(by_model.mean()),
                     'bootstrap_low_pp': float(np.quantile(samples, .025)), 'bootstrap_high_pp': float(np.quantile(samples, .975))})
    return pd.DataFrame(rows)


def verify(points, intervals):
    obs = pd.read_csv(p.OUT / 'observations.csv').set_index('cell_id')
    audit = json.loads((OUT / 'split_audit.json').read_text())
    for name, frame, extras in [('point', points, []), ('interval', intervals, ['scale'])]:
        keys = ['seed', 'evaluation', 'fold', 'target', 'method', 'cell_id'] + extras
        if frame.duplicated(keys).any():
            raise ValueError(f'duplicate {name} prediction')
        for (seed, ev, fold), g in frame.groupby(['seed', 'evaluation', 'fold']):
            a = next(a for a in audit if (a['seed'], a['evaluation'], a['fold']) == (seed, ev, fold))
            p.assert_split(*(obs.loc[a[k]].reset_index() for k in ('fit_cells', 'calibration_cells', 'test_cells')), ev)
            grouping = ['target', 'method'] + extras
            for identity, h in g.groupby(grouping):
                target = identity[0]
                if set(h.cell_id) != set(a['test_cells']):
                    raise ValueError(f'incomplete prediction group: {identity}')
                np.testing.assert_allclose(h.truth, obs.loc[h.cell_id, target], rtol=1e-12)
    if len({(a['seed'], a['evaluation'], a['fold']) for a in audit}) != 33:
        raise ValueError('not all 33 folds are recorded')


def generate():
    execution = json.loads((OUT / 'execution.json').read_text())
    if execution['status'] != 'complete':
        raise ValueError('optimization has not finished')
    if p.digest(ANA / 'optimization.py') != execution['code_sha256']:
        raise ValueError('fitted optimization code changed; preserve/recover the executed version')
    points = pd.read_csv(OUT / 'point_predictions.csv')
    intervals = pd.read_csv(OUT / 'interval_predictions.csv')
    verify(points, intervals)
    if (OUT / 'peak_baseline_audit_predictions.csv').is_file():
        audit_peaks = pd.read_csv(OUT / 'peak_baseline_audit_predictions.csv')
        intervals = pd.concat([intervals, audit_peaks[audit_peaks.fit_scope == 'proper_fit']], ignore_index=True)
    summary, seeds, worst = point_metrics(points)
    uncertainty = interval_metrics(intervals)
    pairs = paired(points)
    summary.to_csv(OUT / 'point_summary.csv', index=False)
    seeds.to_csv(OUT / 'seed_summary.csv', index=False)
    worst.to_csv(OUT / 'worst_cases.csv', index=False)
    uncertainty.to_csv(OUT / 'interval_summary.csv', index=False)
    pairs.to_csv(OUT / 'paired_bootstrap.csv', index=False)
    selection = json.loads((OUT / 'selection.json').read_text())
    choices = pd.DataFrame(selection)
    choices['family'] = choices.choice.map(lambda x: 'ensemble' if x == 'ensemble' else json.loads(x)[0])
    counts = choices.groupby(['evaluation', 'target', 'family']).size().reset_index(name='folds_selected')
    counts.to_csv(OUT / 'selection_counts.csv', index=False)
    # Quantify the gap between inner selection and outer evaluation.
    gaps = []
    for row in selection:
        g = points[(points.seed == row['seed']) & (points.evaluation == row['evaluation']) &
                   (points.fold == row['fold']) & (points.target == row['target']) & (points.method == 'selected')]
        df = pd.read_csv(p.OUT / 'observations.csv').set_index('cell_id').loc[g.cell_id].reset_index()
        error = opt.risk(df, g.prediction.to_numpy(), row['target'])
        inner = min(row['single_inner_error'], row['ensemble_inner_error'])
        gaps.append({'seed': row['seed'], 'evaluation': row['evaluation'], 'fold': row['fold'], 'target': row['target'],
                     'inner_log_error': inner, 'outer_log_error': error, 'gap': error - inner})
    pd.DataFrame(gaps).to_csv(OUT / 'generalization_gaps.csv', index=False)
    full_summary, full_uncertainty = None, None
    if (OUT / 'full_execution.json').is_file():
        full_summary, full_uncertainty = full_metrics()
    prior = prior_reference(seeds)
    write_report(summary, seeds, uncertainty, pairs, counts, worst, execution)
    write_executive(summary, uncertainty, full_summary, full_uncertainty, prior)
    plot_accuracy(points)
    extra_names = ['full_point_predictions.csv', 'full_interval_predictions.csv', 'full_omission_scores.csv',
                   'full_split_audit.json', 'full_point_summary.csv', 'full_interval_summary.csv',
                   'family_point_predictions.csv', 'family_summary.csv', 'family_split_audit.json',
                   'followup_protocol.json', 'family_audit_protocol.json', 'peak_baseline_audit_protocol.json',
                   'r8_recipe_peak_phases.csv', 'peak_baseline_audit_predictions.csv']
    versions = {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__, 'sklearn': sklearn.__version__,
                'input_sha256': p.digest(p.OUT / 'observations.csv'), 'protocol_sha256': p.digest(OUT / 'protocol.json'),
                'files_sha256': {name: p.digest(OUT / name) for name in ['point_predictions.csv', 'interval_predictions.csv',
                                 'inner_candidates.csv', 'selection.json', 'split_audit.json', 'point_summary.csv',
                                 'interval_summary.csv', 'paired_bootstrap.csv'] + extra_names if (OUT / name).is_file()},
                'analysis_code_sha256': p.digest(ANA / 'optimization.py'), 'followup_code_sha256': p.digest(ANA / 'optimization_full.py'),
                'reporter_code_sha256': p.digest(Path(__file__))}
    (OUT / 'run_metadata.json').write_text(json.dumps(versions, indent=2) + '\n')
    print('verified predictions and wrote', OUT / 'report.md')


def write_report(summary, seeds, uncertainty, pairs, counts, worst, execution):
    main = summary[(summary.subgroup == 'all') & summary.method.isin(['baseline', 'selected']) & (summary.target != 'peak_W_max_1ms')]
    rows = []
    for (ev, target), g in main.groupby(['evaluation', 'target']):
        base, selected = g[g.method == 'baseline'].iloc[0], g[g.method == 'selected'].iloc[0]
        rows.append({'Evaluation': EVAL[ev], 'Target': target,
                     'Baseline median error (%)': base.mdape_pct, 'Optimized median error (%)': selected.mdape_pct,
                     'Baseline P90 error (%)': base.p90_ape_pct, 'Optimized P90 error (%)': selected.p90_ape_pct,
                     'Baseline worst (%)': base.max_ape_pct, 'Optimized worst (%)': selected.max_ape_pct})
    lines = ['# Optimization report: energy, power and predictive uncertainty', '',
             '**Status: development comparison complete; no replacement has been deployed.** '
             'This report preserves the earlier R8 and R9 results, records the broader search, and shows the failures as well as the gains. '
             'The LLM acceptance remains unchanged.', '',
             '## What changed and what the numbers mean', '',
             'The study compared a bounded set of architecture/family-aware regressions, physically factored runtime × power models, '
             'same-architecture scaling, residual trees, residual Gaussian processes, and small ensembles. Model and hyperparameter choices '
             'were made inside the training partition. The `selected` pipeline is the inner-selected choice, not the model with the lowest outer-test error.', '',
             'Scope: the same **307 cells, 135 configurations and 50 FP32 vision architectures**, at batch 1 and four threads. '
             'No extra Pi measurements or previously inspected R8 final-test labels entered fitting. Existing data was reused for development, '
             'so repeated experimentation can still introduce selection optimism; a fresh independent evaluation remains necessary.', '',
             'Known-architecture prediction can use measurements of that architecture at other configurations. Unseen-architecture tests '
             'exclude every configuration of the held-out architecture from both fitting and calibration. These are different deployment capabilities.', '',
             md(pd.DataFrame(rows)), '',
             'Point errors above are calculated on configuration-average observations. Individual-cell median errors, Core/ViT breakdowns, '
             'all family winners and every seed are in `point_summary.csv` and `seed_summary.csv`. The baselines are refitted inside the '
             'same reduced training partitions; these are not the published R8 holdout scores.', '',
             '## Scientific controls', '',
             '- Five architecture-excluded folds and five known-configuration folds were repeated with three fixed split seeds. '
             'Three chronological later-day challenges were run once. That is 33 outer jobs, not 33 independent datasets.',
             '- Inner splits matched the intended task: architecture separation for new architectures; configuration separation while '
             'retaining the architecture in fitting for known architectures; past-to-future selection when the training dates allowed it.',
             '- Repeats of a configuration stayed together. Feature scaling, model effects, residual corrections, ensemble weights and '
             'uncertainty-scale models were fitted from proper-fit data only. Calibration and outer-test targets did not select parameters.',
             '- Ninety-percent split-conformal intervals used calibration-group maximum residuals and the finite-sample rank. '
             'Calibration groups were architectures for unseen tests and configurations for known tests. Too few groups produce an unbounded interval.',
             '- Constant, ridge-based and nearest-neighbor uncertainty scales were all retained. Each applies one rule uniformly within '
             'a pipeline; no per-test-case choice of the narrowest interval was made.',
             '- Protocol and stopping rules were committed before this screen. All inner scores, outer predictions, split memberships '
             'and version/file fingerprints are retained. This is exploratory optimization after previous results were inspected, not a new confirmatory study.', '',
             '## Uncertainty: width together with coverage', '',
             'Coverage below refers to individual measured cells. Complete-group coverage counts a held-out architecture or configuration '
             'only if every measurement in that group is covered. Prediction evaluations across seeds reuse the same measured cells; '
             'they do not increase the number of independent observations.', '']
    for ev in EVAL:
        g = uncertainty[(uncertainty.evaluation == ev) & (uncertainty.subgroup == 'all') &
                        (uncertainty.target != 'peak_W_max_1ms') & ((uncertainty.method == 'selected') | ((uncertainty.method == 'baseline') & (uncertainty.scale == 'constant')))]
        tab = g[['target', 'method', 'scale', 'cell_coverage_pct', 'complete_group_coverage_pct', 'median_halfwidth_or_slack_pct']].rename(columns={
            'target': 'Target', 'method': 'Pipeline', 'scale': 'Scale rule', 'cell_coverage_pct': 'Cell coverage (%)',
            'complete_group_coverage_pct': 'Complete-group coverage (%)', 'median_halfwidth_or_slack_pct': 'Median half-width (%)'})
        lines += [f'### {EVAL[ev]}', '', md(tab), '']
    lines += ['## Peak-power envelopes', '',
              'The target is the maximum 1 ms averaged forward-phase power. An upper envelope intentionally exceeds most observations. '
              'Its usefulness is judged by coverage and excess power allowance (slack), rather than treating an upper quantile as a typical-power point estimate.', '',
              'The R8-style peak calculation (energy / runtime × peak ratio) and its direct-power variant remain explicit controls. '
              'The initial controls learned ratios from forward phases only; the separately recorded parity audit restores the original '
              'recipe that takes the maximum ratio across forward, warm-up and first-call infer phases. Both sets are retained. '
              'The audit matches the restricted FP32 data and splits; it is not a rescore of the original wider R8 training corpus. '
              'The optimized point model predicts the peak center; a separate one-sided group calibration supplies its upper envelope. '
              'The `baseline` calibrated peak center is the simple physical anchor, not the original R8 upper envelope.', '']
    for ev in EVAL:
        g = uncertainty[(uncertainty.evaluation == ev) & (uncertainty.target == 'peak_W_max_1ms') & (uncertainty.subgroup == 'all') &
                        ((uncertainty.method == 'selected') | uncertainty.method.str.startswith('r8_') | ((uncertainty.method == 'baseline') & (uncertainty.scale == 'constant')))]
        g = g.copy()
        g['method'] = g.method.replace({'r8_original_upper': 'R8-style forward-only ratio',
                                       'r8_direct_power_upper': 'Direct power, forward-only ratio',
                                       'r8_recipe_upper': 'R8 infer-phase recipe',
                                       'r8_recipe_direct_upper': 'Direct power, R8 infer-phase recipe'})
        lines += [f'### {EVAL[ev]}', '', md(g[['method', 'scale', 'cell_coverage_pct', 'complete_group_coverage_pct', 'median_halfwidth_or_slack_pct']].rename(columns={
            'method': 'Pipeline', 'scale': 'Scale rule', 'cell_coverage_pct': 'Cell coverage (%)',
            'complete_group_coverage_pct': 'Complete-group coverage (%)', 'median_halfwidth_or_slack_pct': 'Median upper-envelope slack (%)'})), '']
    lines += ['## Stability, failures and interpretation', '',
              'Three split seeds test sensitivity to which development architectures/configurations were reserved for calibration. '
              'They cannot substitute for new measured architectures, a later independent lab session, or another Pi.', '',
              md(seeds[(seeds.method.isin(['baseline', 'selected'])) & (seeds.target != 'peak_W_max_1ms')].drop(columns=['p90_ape_pct']).rename(columns={
                  'seed': 'Split seed', 'evaluation': 'Evaluation', 'target': 'Target', 'method': 'Pipeline', 'mdape_pct': 'Median error (%)', 'max_ape_pct': 'Worst error (%)'})), '',
              'Paired differences below average configurations and seeds within each architecture, then bootstrap architectures '
              '(3,000 resamples). Negative means lower error than the baseline. The intervals are descriptive and are not '
              'multiplicity-adjusted hypothesis tests. All-covered samples do not establish zero future failure probability.', '', md(pairs), '',
              '### Worst optimized energy cases', '',
              md(worst[(worst.target == 'energy_mJ')].sort_values('error_pct', ascending=False).head(12)[['evaluation', 'seed', 'base_model', 'truth', 'prediction', 'error_pct']]), '',
              '### Which model families were selected', '', md(counts), '',
              '## Limits and next decision', '',
              '- This report does not change a BATTERY_READY flag or a frozen threshold. It does not present development fit improvements '
              'as an independent pass.',
              '- Average power, per-image energy and peak power are different targets. Success on one does not establish success on the others.',
              '- Mission composition, startup costs, camera/Wi-Fi power and uncertainty correlations have not been independently revalidated '
              'with these candidate models. A per-image interval is not automatically a validated whole-mission band.',
              '- Data scope remains FP32, batch 1, four threads on this measurement rig. INT8, FP16, different thread counts and long-duration '
              'behavior have not been unlocked by this optimization.',
              '- Fresh confirmation should freeze a short candidate list, feature/calibration definitions and coverage/error criteria before '
              'collecting entirely unmeasured configurations and new architectures, with explicit timing separation.', '',
              '## Reproduction and artifacts', '',
              'The final branch includes outputs, and the runners refuse to overwrite them. Reproduce the fits in a fresh '
              'worktree at the pre-output implementation commit, using the existing analytics environment:', '',
              '```bash', 'git worktree add /tmp/pi-power-optimization-repro a101e04',
              'cd /tmp/pi-power-optimization-repro/analytics', 'export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1',
              'OPT_PY=/home/macc-2026/agy-work/r8-int/analytics/.venv/bin/python',
              '$OPT_PY -m pytest -q tests/test_optimization.py tests/test_probabilistic.py',
              '$OPT_PY optimization.py --workers 3', '$OPT_PY optimization_full.py',
              'git merge --ff-only 540c724',
              'git show r9-optimization:analytics/scripts/optimization_family_audit.py > scripts/optimization_family_audit.py',
              '$OPT_PY scripts/optimization_family_audit.py',
              'git merge --ff-only c1df137',
              'git show r9-optimization:analytics/scripts/optimization_peak_baseline_audit.py > scripts/optimization_peak_baseline_audit.py',
              '$OPT_PY scripts/optimization_peak_baseline_audit.py',
              'git show r9-optimization:analytics/scripts/optimization_report.py > scripts/optimization_report.py',
              '$OPT_PY scripts/optimization_report.py', '```', '',
              f"The completed screen took {execution['elapsed_s'] / 60:.1f} minutes. See `execution.json` for its code commit and "
              'timestamps; `run_metadata.json` for versions and fingerprints; `inner_candidates.csv` for all candidate scores; '
              '`point_predictions.csv` / `interval_predictions.csv` for every held-out prediction; `split_audit.json` for membership; '
              '`generalization_gaps.csv` for inner-versus-outer behavior. Protocol: `protocol.json`.', '']
    (OUT / 'technical_report.md').write_text('\n'.join(lines))


def prior_reference(seeds):
    prior = pd.read_csv(p.OUT / 'summary.csv')
    prior = prior[(prior.subgroup == 'all') & (prior.target != 'peak_W_max_1ms') &
                  prior.method.isin(['conformal_quantile', 'gp_residual_scaled'])][['evaluation', 'target', 'method', 'mdape_pct', 'max_ape_pct']].copy()
    prior['experiment'] = 'Earlier R9, first split seed'
    current = seeds[(seeds.seed == opt.SEEDS[0]) & (seeds.method == 'selected') & (seeds.target != 'peak_W_max_1ms')][['evaluation', 'target', 'method', 'mdape_pct', 'max_ape_pct']].copy()
    current['experiment'] = 'New screen, same outer split seed'
    parts = [prior, current]
    if (OUT / 'full_seed_summary.csv').is_file():
        full = pd.read_csv(OUT / 'full_seed_summary.csv')
        full = full[(full.seed == opt.SEEDS[0]) & (full.method == 'fixed_full') & (full.target != 'peak_W_max_1ms')][['evaluation', 'target', 'method', 'mdape_pct', 'max_ape_pct']].copy()
        full['experiment'] = 'Full-training follow-up, same test seed'
        parts.append(full)
    out = pd.concat(parts, ignore_index=True).sort_values(['evaluation', 'target', 'experiment', 'method'])
    out.to_csv(OUT / 'earlier_r9_reference.csv', index=False)
    return out


def full_metrics():
    execution = json.loads((OUT / 'full_execution.json').read_text())
    if execution['status'] != 'complete':
        raise ValueError('incomplete follow-up')
    if p.digest(ANA / 'optimization_full.py') != execution['code_sha256']:
        raise ValueError('executed follow-up code changed')
    points = pd.read_csv(OUT / 'full_point_predictions.csv')
    ints = pd.read_csv(OUT / 'full_interval_predictions.csv')
    if (OUT / 'peak_baseline_audit_predictions.csv').is_file():
        audit_peaks = pd.read_csv(OUT / 'peak_baseline_audit_predictions.csv')
        ints = pd.concat([ints, audit_peaks[audit_peaks.fit_scope == 'full_training']], ignore_index=True)
    obs = pd.read_csv(p.OUT / 'observations.csv').set_index('cell_id')
    audit = json.loads((OUT / 'full_split_audit.json').read_text())
    if len(audit) != 23:
        raise ValueError('follow-up split count')
    for frame, extra in ((points, []), (ints, ['scale'])):
        if frame.duplicated(['seed', 'evaluation', 'fold', 'target', 'method', 'cell_id'] + extra).any():
            raise ValueError('duplicate follow-up prediction')
        for (seed, ev, fold), g in frame.groupby(['seed', 'evaluation', 'fold']):
            a = next(a for a in audit if (a['seed'], a['evaluation'], a['fold']) == (seed, ev, fold))
            fit, test = obs.loc[a['pool_cells']], obs.loc[a['test_cells']]
            if set(fit.index) & set(test.index):
                raise ValueError('full-training outer leakage')
            if ev != 'forward_day':
                group = 'base_model' if ev == 'unseen_architecture' else 'config_key'
                if set(fit[group]) & set(test[group]):
                    raise ValueError('full-training group leakage')
            elif fit.started_ns.max() >= test.started_ns.min():
                raise ValueError('full-training future leakage')
            for (target, method), h in g.groupby(['target', 'method']):
                assert set(h.cell_id) == set(a['test_cells'])
                np.testing.assert_allclose(h.truth, obs.loc[h.cell_id, target], rtol=1e-12)
    summary, seeds, _ = point_metrics(points)
    uncertainty = interval_metrics(ints)
    summary.to_csv(OUT / 'full_point_summary.csv', index=False)
    seeds.to_csv(OUT / 'full_seed_summary.csv', index=False)
    uncertainty.to_csv(OUT / 'full_interval_summary.csv', index=False)
    return summary, uncertainty


def plot_accuracy(points):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for row, target in enumerate(['energy_mJ', 'mean_P_W']):
        for col, evaluation in enumerate(['seen_configuration', 'unseen_architecture']):
            ax = axes[row, col]
            for method, color, label in [('baseline', '#777777', 'R8 refit baseline'), ('selected', '#147d64', 'Inner-selected optimized pipeline')]:
                g = points[(points.evaluation == evaluation) & (points.target == target) & (points.method == method)]
                cfg = g.groupby(['seed', 'base_model', 'config_key'])[['truth', 'prediction']].mean()
                error = np.sort(np.maximum(np.abs(cfg.prediction / cfg.truth - 1) * 100, .001))
                ax.plot(error, np.arange(1, len(error) + 1) / len(error) * 100, label=label, color=color, linewidth=2)
            ax.set_xscale('log')
            ax.set_xlabel('Absolute error (%)')
            ax.set_ylabel('Configuration evaluations at or below error (%)')
            ax.set_title(EVAL[evaluation] + '\n' + ('Energy per image' if target == 'energy_mJ' else 'Mean power'))
            ax.grid(alpha=.2)
            ax.set_ylim(0, 101)
            ax.legend(fontsize=8, loc='lower right')
    fig.suptitle('Development validation across three split seeds; measurements are reused across seeds')
    fig.savefig(OUT / 'accuracy.png', dpi=180)
    plt.close(fig)


def write_executive(summary, uncertainty, full_summary, full_uncertainty, prior):
    rows = []
    for ev in ['seen_configuration', 'unseen_architecture', 'forward_day']:
        for target in ['energy_mJ', 'mean_P_W']:
            g = summary[(summary.subgroup == 'all') & (summary.evaluation == ev) & (summary.target == target)]
            a, b = g[g.method == 'baseline'].iloc[0], g[g.method == 'selected'].iloc[0]
            rows.append({'Use case': EVAL[ev], 'Prediction': 'Energy' if target == 'energy_mJ' else 'Power',
                         'Baseline median error (%)': a.mdape_pct, 'Optimized median error (%)': b.mdape_pct,
                         'Baseline worst error (%)': a.max_ape_pct, 'Optimized worst error (%)': b.max_ape_pct})
    choices = []
    for ev in ['seen_configuration', 'unseen_architecture', 'forward_day']:
        for target, scale in [('energy_mJ', 'constant'), ('mean_P_W', 'ridge'),
                              ('peak_W_max_1ms', 'knn' if ev == 'unseen_architecture' else 'ridge')]:
            h = uncertainty[(uncertainty.subgroup == 'all') & (uncertainty.evaluation == ev) &
                            (uncertainty.target == target) & (uncertainty.method == 'selected') & (uncertainty.scale == scale)].iloc[0]
            choices.append({'Use case': EVAL[ev], 'Target': target, 'Scale rule': scale,
                            'Cell coverage (%)': h.cell_coverage_pct, 'Complete-group coverage (%)': h.complete_group_coverage_pct,
                            'Half-width / peak slack (%)': h.median_halfwidth_or_slack_pct})
    lines = ['# Optimized Pi power and energy predictors — report', '',
             '**The optimization produced useful gains, especially for known architectures, but it has not established a new independently validated battery-ready result.** '
             'The bounded search and its one recorded follow-up are complete. Earlier R8/R9 results and the accepted LLM decision are preserved.', '',
             '## 1. Accuracy improved', '', md(pd.DataFrame(rows)), '',
             'These are held-out development predictions from 307 measurements, 135 configurations and 50 FP32 vision architectures. '
             'The baselines were refitted on the same proper-fit partitions as the new models. Values are configuration-level median and worst errors '
             'across repeated splits, not training errors and not the published R8 final-test scores.', '',
             'The larger gains came from physical runtime × power models combined with learned residual corrections, and from sharing information '
             'across related architectures while allowing a known architecture to use measurements at other configurations. '
             'The chosen algorithm was selected inside each training fold; it was not chosen by looking at that fold’s test error.', '',
             '![Held-out error distributions for baseline and optimized predictors](accuracy.png)', '',
             '## 2. Uncertainty: a useful tradeoff, not simply the narrowest band', '',
             'The table shows a reasonable **development shortlist**, chosen after reviewing the screen. It is not a pre-frozen independent evaluation. '
             'For energy, simple constant-scale conformal calibration generally worked better than the more complicated scale estimators. '
             'Power benefited from a ridge-estimated error scale. Peak models needed extra allowance to cover entire held-out groups.', '',
             md(pd.DataFrame(choices)), '',
             'Half-width is relative to predicted energy/power. Peak slack is the excess of the predicted upper envelope over observed peak power; '
             'it is a different quantity. Complete-group coverage counts an architecture/configuration only if all its measured cells are covered. '
             'Repeated split seeds reuse observations and do not create independent measurements.', '',
             'For known architectures, the energy band can be substantially narrower than the earlier model while maintaining useful coverage. '
             'For genuinely new architectures, uncertainty still needs to be wider. Tightening it purely to satisfy a numerical gate would not be supported.', '',
             '## 3. Final data-efficiency follow-up', '']
    if full_summary is not None:
        final_rows = []
        for ev in ['seen_configuration', 'unseen_architecture', 'forward_day']:
            for target in ['energy_mJ', 'mean_P_W']:
                g = full_summary[(full_summary.subgroup == 'all') & (full_summary.evaluation == ev) & (full_summary.target == target)]
                a, b = g[g.method == 'baseline_full'].iloc[0], g[g.method == 'fixed_full'].iloc[0]
                final_rows.append({'Use case': EVAL[ev], 'Target': 'Energy' if target == 'energy_mJ' else 'Power',
                                   'Full-data baseline median (%)': a.mdape_pct, 'Final candidate median (%)': b.mdape_pct,
                                   'Full-data baseline worst (%)': a.max_ape_pct, 'Final candidate worst (%)': b.max_ape_pct})
        lines[4:4] = ['## Most promising fixed candidate', '', md(pd.DataFrame(final_rows)), '',
                      'This candidate uses a physical runtime/power anchor plus a fixed residual Gaussian process. '
                      'Both it and the baseline in this table use the same full outer-training pool; excluded test groups are never fitted. '
                      'Energy and power use a Matérn-1.5 kernel (length 3, white-noise variance 0.1 in normalized log-residual units) with training-only residual normalization. '
                      'The full-training peak center is a regularized family/architecture model. No hyperparameters were changed during this final follow-up.', '',
                      'These are development results. Each point model must remain paired with the interval procedure evaluated with it. '
                      'The final candidate has more conservative intervals than some first-screen alternatives; both are retained below.', '']
    if full_summary is None:
        lines += ['The follow-up is not complete yet; this is a preliminary rendering.', '']
    else:
        lines += ['This follow-up lets the fixed model use all available outer-training observations and estimates uncertainty through '
                  'grouped leave-one-out refits. A full-training baseline is included to separate data-volume gains from modeling gains. '
                  'Outer-test groups remain excluded. No additional parameter search was performed. Its matched point-error results '
                  'are shown at the beginning of this report.', '',
                  'The interval construction is inspired by [jackknife+](https://arxiv.org/abs/1905.02928). The standard theory concerns '
                  'exchangeable samples; this grouped, normalized adaptation and later-day application are assessed empirically. '
                  'No automatic conditional or whole-architecture coverage theorem is claimed.', '']
        tab = full_uncertainty[(full_uncertainty.method == 'fixed_full_jackknife') & (full_uncertainty.subgroup == 'all')][[
            'evaluation', 'target', 'cell_coverage_pct', 'complete_group_coverage_pct', 'median_halfwidth_or_slack_pct']]
        lines += [md(tab.rename(columns={'evaluation': 'Evaluation', 'target': 'Target', 'cell_coverage_pct': 'Cell coverage (%)',
                                        'complete_group_coverage_pct': 'Complete-group coverage (%)', 'median_halfwidth_or_slack_pct': 'Half-width / peak slack (%)'})), '']
    if (OUT / 'peak_baseline_audit_predictions.csv').is_file():
        peak_rows = []
        for ev in ['seen_configuration', 'unseen_architecture', 'forward_day']:
            scale = 'knn' if ev == 'unseen_architecture' else 'ridge'
            for method, label in [('r8_recipe_upper', 'R8 recipe: energy/runtime'), ('r8_recipe_direct_upper', 'R8 recipe: direct power'), ('selected', 'Optimized peak model')]:
                g = uncertainty[(uncertainty.subgroup == 'all') & (uncertainty.evaluation == ev) &
                                (uncertainty.target == 'peak_W_max_1ms') & (uncertainty.method == method)]
                if method == 'selected':
                    g = g[g.scale == scale]
                row = g.iloc[0]
                peak_rows.append({'Use case': EVAL[ev], 'Pipeline': label, 'Cell coverage (%)': row.cell_coverage_pct,
                                  'Complete-group coverage (%)': row.complete_group_coverage_pct,
                                  'Median upper-envelope slack (%)': row.median_halfwidth_or_slack_pct})
        lines += ['## Peak-baseline fairness audit', '',
                  'The initial refitted control used forward-only ratios. R8 originally learned the largest peak/mean ratio '
                  'across forward, warm-up and first-call phases. Before finalizing the claims, those original recipe phases '
                  'were restored in an audit on the same eligible training cells and unchanged splits. No candidate was retuned. '
                  'These are restricted-domain recipe controls, not the original published R8 score.', '',
                  md(pd.DataFrame(peak_rows)), '',
                  'The direct-power baseline is already strong. The optimized peak model primarily trades some excess allowance '
                  'for coverage; it does not dominate that simpler control in every regime.', '']
    if (OUT / 'family_point_predictions.csv').is_file():
        frame = pd.read_csv(OUT / 'family_point_predictions.csv')
        family_rows = []
        for (target, method), group in frame.groupby(['target', 'method']):
            cfg = group.groupby(['base_model', 'config_key'])[['truth', 'prediction']].mean()
            error = np.abs(cfg.prediction / cfg.truth - 1) * 100
            family_rows.append({'Target': target, 'Method': method, 'Median error (%)': error.median(),
                                'P90 error (%)': error.quantile(.9), 'Worst error (%)': error.max()})
        family_table = pd.DataFrame(family_rows)
        family_table.to_csv(OUT / 'family_overall_summary.csv', index=False)
        lines += ['## Whole-family stress audit', '',
                  'The fixed candidate was also tested with every member of one architecture family removed from fitting at a time '
                  '(14 family groups). This is harder than excluding a single architecture while retaining its relatives. '
                  'Groups use the existing repository taxonomy: for example, mobile combines MobileNet, EfficientNet, MNASNet and '
                  'ShuffleNet, while resnet includes ResNeXt and Wide ResNet. '
                  'The audit made no new model or parameter choices. It reports point accuracy only; earlier intervals are not '
                  'claimed to remain calibrated under this family shift. Peak rows compare center estimates; their baseline is the '
                  'simple physical center, rather than R8’s upper envelope.', '', md(family_table), '',
                  'Energy improved substantially under this harder shift. Mean-power median error became slightly worse than the '
                  'baseline, although its worst error improved. The peak-center worst error also became worse. '
                  'Those regressions are retained rather than hidden by the aggregate energy gain. '
                  'See `family_summary.csv` for every family and `family_split_audit.json` for memberships.', '']
    lines += ['## 4. What remains unresolved', '',
              '- Completely unseen architectures still have larger tail errors than known architectures. The worst cases and split sensitivity '
              'are retained in the technical report; median accuracy alone is insufficient for a battery-sizing claim.',
              '- Earlier R9 methods remain useful competitors. The first-seed comparison against the earlier quantile and scaled-GP methods '
              'is saved in `earlier_r9_reference.csv`; the new model is not assumed to dominate every previous method on every target.',
              '- Mission composition, startup costs, camera/Wi-Fi and cross-component error correlations have not been independently tested '
              'with these replacements. Per-image improvements do not directly establish the whole-mission gates.',
              '- This work covers FP32 vision at batch 1 and four threads. It does not unlock INT8/FP16, long-duration scope, or another Pi unit. '
              'The LLM acceptance is unchanged.', '',
              '## 5. Recommendation', '',
              'Advance the training-fold selection procedure and the fixed full-training candidate as a short list, keeping the simple '
              'direct-power peak calculation as a control. Retain the measured-timing option for unfamiliar architectures. '
              'Freeze the selected pipelines, interval rules, scope and evaluation criteria before collecting new independent configurations '
              'and architectures. No deployment or numerical flag change has been made from this development study.', '',
              'The search is stopped here because the remaining question is transfer to fresh observations, not whether another round of '
              'development-set tuning can improve a displayed number.', '',
              '## Evidence and reproducibility', '',
              '- [Technical report](technical_report.md): all regimes, uncertainty alternatives, seed sensitivity, bootstrap comparisons, worst cases and selected families.',
              '- [Point summaries](point_summary.csv), [interval summaries](interval_summary.csv), [full-training point summaries](full_point_summary.csv), '
              '[full-training interval summaries](full_interval_summary.csv).',
              '- `protocol.json`, `followup_protocol.json`, `inner_candidates.csv`, saved predictions, split/omission audits and version/file fingerprints '
              'record the experiment. The data and decisions were separated into proper fitting, calibration and outer testing.',
              '- Integrity tests verify target isolation, group/date boundaries, repeat handling, and finite-sample order statistics. '
              'No R8 final-test labels were used in fitting.', '']
    reference = prior[(prior.evaluation == 'seen_configuration') & (prior.target == 'mean_P_W')]
    old = reference[reference.method == 'gp_residual_scaled']
    new = reference[reference.method == 'fixed_full']
    if len(old) and len(new):
        note = (f"One concrete regression: on the matching first-seed known-architecture power test, the earlier scaled GP's median error "
                f"was {old.mdape_pct.iloc[0]:.2f}%, versus {new.mdape_pct.iloc[0]:.2f}% for the fixed full-training candidate. "
                f"The corresponding worst errors were {old.max_ape_pct.iloc[0]:.2f}% and {new.max_ape_pct.iloc[0]:.2f}%. "
                "This is a tradeoff between median and tail behavior, so the earlier GP remains a candidate for fresh validation.")
        at = lines.index('## 5. Recommendation')
        lines[at:at] = [note, '']
    (OUT / 'report.md').write_text('\n'.join(lines))


if __name__ == '__main__':
    generate()
