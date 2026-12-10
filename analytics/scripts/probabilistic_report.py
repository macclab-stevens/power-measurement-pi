"""Render the development comparison from the recorded out-of-fold predictions."""
import json
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import pandas as pd
import sklearn

ANA = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ANA))
import probabilistic as p

OUT = ANA / 'reports/r9'
NAMES = {'r8_baseline': 'R8 refit baseline', 'r8_peak_baseline': 'R8 peak-ratio baseline',
         'r8_direct_power_control': 'Direct-power control', 'gp_residual': 'GP residual (primary)',
         'gp_residual_scaled': 'GP residual (scaling follow-up)',
         'conformal_quantile': 'Conformal quantile regression', 'peak_quantile': 'Peak quantile regression'}
EVALS = {'unseen_architecture': 'Unseen architectures', 'seen_configuration': 'New configurations of known architectures',
         'forward_day': 'Chronological later-day challenge'}


def table(frame):
    cols = list(frame)
    def format_value(x):
        if isinstance(x, (float, np.floating)):
            return 'unbounded' if np.isinf(x) else ('n/a' if np.isnan(x) else f'{x:.2f}')
        return str(x).replace('|', '/')
    return ('| ' + ' | '.join(cols) + ' |\n|' + '---|' * len(cols) + '\n' +
            ''.join('| ' + ' | '.join(format_value(x) for x in row) + ' |\n' for row in frame.itertuples(index=False, name=None)))


def result_table(s, evaluation, target, subgroup='all'):
    g = s[(s.evaluation == evaluation) & (s.target == target) & (s.subgroup == subgroup)].copy()
    g['method'] = g.method.map(NAMES)
    if target == 'peak_W_max_1ms':
        return table(g[['method', 'cell_coverage_pct', 'model_balanced_coverage_pct', 'complete_calibration_unit_coverage_pct', 'median_halfwidth_or_peak_slack_pct']].rename(columns={
            'method': 'Method', 'cell_coverage_pct': 'Cell coverage (%)', 'model_balanced_coverage_pct': 'Architecture-balanced coverage (%)',
            'complete_calibration_unit_coverage_pct': 'Complete-group coverage (%)',
            'median_halfwidth_or_peak_slack_pct': 'Median upper-bound slack (%)'}))
    return table(g[['method', 'mdape_pct', 'p90_ape_pct', 'max_ape_pct', 'cell_coverage_pct', 'complete_calibration_unit_coverage_pct', 'median_halfwidth_or_peak_slack_pct']].rename(columns={
        'method': 'Method', 'mdape_pct': 'Median error (%)', 'p90_ape_pct': 'P90 error (%)', 'max_ape_pct': 'Worst error (%)',
        'complete_calibration_unit_coverage_pct': 'Complete-group coverage (%)',
        'cell_coverage_pct': 'Cell coverage (%)', 'median_halfwidth_or_peak_slack_pct': 'Median relative half-width (%)'}))


def generate():
    s = pd.read_csv(OUT / 'summary.csv')
    b = pd.read_csv(OUT / 'paired_bootstrap.csv')
    inventory = json.loads((OUT / 'input_manifest.json').read_text())
    audit = json.loads((OUT / 'split_audit.json').read_text())
    counts = pd.Series([a['evaluation'] for a in audit]).value_counts().to_dict()
    lines = [
        '# R9 probabilistic predictor comparison', '',
        '**Development evidence only.** This study uses previously observed post-fix R8 training data. '
        'It does not create a new confirmatory battery-ready result. Frozen R8 scores and the user-accepted LLM result are unchanged.', '',
        '## Data and protocol', '',
        f"The benchmark contains {inventory['cells']} cells, {inventory['configurations']} configurations and "
        f"{inventory['architectures']} architectures. Scope: FP32 vision, batch 1, four threads, pinned 1500/2000/2400 MHz. "
        'Core and ViT/Swin/MaxViT are reported separately as well as together. No LLM or peripheral predictor was retrained.', '',
        'Only cell IDs named by the committed R8 training table are eligible. Pre-fix data and R8 final-test sources '
        '(lockbox7, mission4, lmhold2) are absent. The corrected-camera mirror supplies the absorbed R7 holdouts. '
        'Each raw metadata/trace input and the derivation cache are fingerprinted in `input_manifest.json`.', '',
        'A configuration is averaged only within the proper-fit partition. Targets are individual measured-cell observations; '
        'repeats do not become independent calibration groups. All inputs to prediction are static architecture/configuration '
        'descriptors; no measured runtime, power, energy or performance counters enter the candidate features.', '',
        'The R8 baseline is its existing model form refitted inside each split on exactly the same proper-fit data as the candidates. '
        'Its previously fitted full-data coefficients and uncertainty bands are not reused. These benchmark errors therefore '
        'are not the published R8 holdout errors.', '',
        f"Outer splits: {counts.get('unseen_architecture', 0)} architecture-group folds, "
        f"{counts.get('seen_configuration', 0)} known-architecture configuration folds, and "
        f"{counts.get('forward_day', 0)} chronological challenges. Full memberships are in `split_audit.json`. "
        'The chronological challenge fits on earlier days, calibrates on the preceding available day, and tests on a later day. '
        'These are UTC measurement-day blocks, not independent recorder restarts or a guaranteed 24-hour gap.', '',
        table(pd.DataFrame(sorted(inventory['session_days'].items()), columns=['UTC measurement day', 'Cells'])), '',
        'Primary rules were committed at `a8217cd`, and the analysis implementation at `1deccc1`, before fitting. '
        'Three inner architecture-group folds choose only among the registered small grids using proper-fit data. '
        'Calibration and outer-test targets never choose parameters. The 90% interval calibration uses the finite-sample '
        'rank on group-maximum scores; insufficient groups produce an unbounded interval. These rules do not establish '
        'conditional coverage for every architecture, and temporal-shift results are descriptive.', '',
        'The first GP used a fixed unit-amplitude kernel on log residuals and produced overly wide intervals. '
        'After seeing that primary result, a follow-up was recorded and committed at `55d74e1`: center and scale the GP '
        'using proper-fit residuals only (`normalize_y=True`). Kernel grids, folds and selection objective stayed fixed. '
        'Primary and follow-up predictions are both retained; the follow-up is not independent confirmation.', '',
        '## Energy and power results', '',
        'Errors below compare configuration-average predictions with configuration-average observations. Coverage is computed '
        'against individual cells. Width is relative to the predicted center. Cell coverage is descriptive; architecture-balanced '
        'coverage and cluster-bootstrap bounds are also available in `summary.csv`. Complete-group coverage counts a held-out '
        'architecture (or a held-out configuration in the other tests) only if every measured cell in that group is covered. '
        'This is the stronger event that the group-maximum calibration scores target; 90% cell coverage need not imply '
        '90% complete-architecture coverage.', '',
    ]
    for evaluation, title in EVALS.items():
        lines += [f'### {title}', '', '**Energy per image**', '', result_table(s, evaluation, 'energy_mJ'), '',
                  '**Mean power**', '', result_table(s, evaluation, 'mean_P_W'), '']
    strata = pd.read_csv(OUT / 'forward_day_strata.csv')
    strata = strata[(strata.target == 'energy_mJ') & (strata.method != 'gp_residual')].copy()
    strata['method'] = strata.method.map(NAMES)
    lines += ['### Later-day energy: known versus new architectures', '',
              'The chronological energy baseline uses the fixed unseen-path ridge (alpha 1) uniformly. It is a controlled '
              'comparison of model forms, not an exact replay of R8 deployment routing between seen/unseen paths. '
              'This distinction does not affect the mean-power comparisons.', '', table(strata.drop(columns='target')), '']
    lines += ['## Peak-power results', '',
              'The peak target is the maximum 1 ms averaged forward-phase power, using the existing context-read and phase-boundary '
              'rules. Peak quantile output is a one-sided upper envelope, not a point estimate of typical power. '
              'Coverage must be considered alongside overestimation (upper-bound slack); smaller slack is better only if coverage is maintained.', '',
              'The direct-power control changes the existing peak calculation from predicted energy / predicted runtime to the '
              'fold-fitted direct power predictor. It retains the same family peak ratios. This checks whether a simpler structural '
              'change explains an apparent improvement before adding a more complex peak model.', '']
    for evaluation, title in EVALS.items():
        lines += [f'### {title}', '', result_table(s, evaluation, 'peak_W_max_1ms'), '']
    lines += ['## Core and ViT power generalization', '',
              'This is architecture-excluded validation, not a rescore of the capped R8 ViT holdout.', '']
    for group in ('core', 'vit'):
        lines += [f'### {group}', '', result_table(s, 'unseen_architecture', 'mean_P_W', group), '']
    pairs = b[(b.subgroup == 'all')].copy()
    pairs['method'] = pairs.method.map(NAMES)
    for col in ('mean_model_log_error_difference', 'ci_low', 'ci_high'):
        pairs[col] = pairs[col].map(lambda x: f'{x:.5f}')
    lines += ['## Paired architecture-cluster bootstrap', '',
              'Difference is candidate minus baseline mean absolute log error, averaged equally across architectures. Negative is better. '
              '95% bounds use 1,000 architecture-cluster bootstrap resamples. They describe this development comparison; '
              'they are not multiplicity-adjusted hypothesis tests or independent validation. Coverage bootstrap bounds can '
              'degenerate at 100% when there are no observed misses; that does not establish zero failure probability on future architectures.', '', table(pairs.drop(columns='subgroup')), '',
              '## Interpretation and next evaluation', '',
              '- Inspect point error, coverage, width and worst-case failures together. A wider interval can achieve coverage without '
              'being useful, and a narrower interval can be overconfident.',
              '- The quantile-regression approach and training-scaled GP are candidates for a fresh evaluation; no method is automatically '
              'promoted from these development results. Retain direct-power peak prediction as a simpler competing control.',
              '- Mission uncertainty has not been recomposed or validated in this experiment. Per-image interval improvements do not '
              'automatically imply a mission band below 8.33%, and no BATTERY_READY flags have been changed.',
              '- New-architecture tail errors and interval behavior remain part of the decision. Do not select solely by median accuracy.',
              '- The present results favor quantile regression for known-architecture energy and the training-scaled GP for '
              'known-architecture mean power. Unseen-architecture energy has no clear overall winner: the GP scaling follow-up '
              'has wider bands and weaker complete-architecture coverage than the baseline. No candidate fixes the roughly '
              '60-65% worst-case unseen-architecture energy errors in this development set.',
              '- The peak quantile model improves coverage over the existing E/time-based peak baseline, but the simpler '
              'direct-power control is competitive or better on cell coverage and slack for unseen architectures. Both should '
              'remain candidates until an independently frozen evaluation resolves that tradeoff.',
              '- Before new lab measurements: select and freeze the candidate pipelines, feature definitions, calibration procedure, '
              'coverage targets and failure criteria; reserve entirely unmeasured configurations and new architectures; specify actual '
              'cross-day separation. The spent R8 final-test data can support development diagnostics only.', '',
              '## Reproduction', '', '```bash',
              'cd analytics', 'export ANALYTICS_DATA=/home/macc-2026/pi-power-data-rerun/root',
              'export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1',
              '.venv/bin/python -m pytest -q tests/test_probabilistic.py',
              '.venv/bin/python probabilistic.py prepare',
              '.venv/bin/python probabilistic.py run',
              '.venv/bin/python probabilistic.py run --gp-scaled-only',
              '.venv/bin/python probabilistic.py summarize',
              '.venv/bin/python scripts/probabilistic_report.py', '```', '',
              'The follow-up checks the registered primary-prediction SHA256. Reproduction must preserve the recorded data, protocol '
              'and deterministic settings. See `run_metadata.json` for versions and code hashes.', '']
    (OUT / 'comparison.md').write_text('\n'.join(lines))
    meta = {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__, 'sklearn': sklearn.__version__,
            'primary_code_commit': '1deccc1', 'followup_code_commit': '55d74e1',
            'protocol_sha256': p.digest(OUT / 'protocol.json'), 'followup_protocol_sha256': p.digest(OUT / 'followup_protocol.json'),
            'current_analysis_code_sha256': p.digest(ANA / 'probabilistic.py'), 'seed': p.SEED,
            'files_sha256': {name: p.digest(OUT / name) for name in ('observations.csv', 'predictions.csv', 'predictions_gp_scaled.csv',
                             'summary.csv', 'paired_bootstrap.csv', 'forward_day_strata.csv', 'split_audit.json', 'split_audit_gp_scaled.json')}}
    (OUT / 'run_metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print('wrote', OUT / 'comparison.md')


if __name__ == '__main__':
    generate()
