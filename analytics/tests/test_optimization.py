"""Guard the optimized study's data boundaries, not a particular winning score."""
import numpy as np
import pandas as pd
import pytest
import json

import optimization as opt
import probabilistic as p


@pytest.fixture
def observations():
    return pd.read_csv(p.OUT / 'observations.csv')


def test_new_features_ignore_all_observed_quantities(observations):
    df = observations.copy()
    before = [opt.features(df, target) for target in p.TARGETS]
    for name in ['energy_mJ', 'latency_ms', 'mean_P_W', 'peak_W_max_1ms', 'phase_mean_P_W',
                 'energy_cv', 'latency_cv', 'energy_board_mJ', 'mean_P_board_W']:
        df[name] = 1e20
    for target, expected in zip(p.TARGETS, before):
        np.testing.assert_array_equal(opt.features(df, target), expected)


def test_inner_known_architecture_splits_keep_other_configs_in_fit(observations):
    for fit, test in opt.inner_splits(observations, 'seen_configuration', opt.SEEDS[0]):
        assert not set(fit.config_key) & set(test.config_key)
        assert not set(fit.cell_id) & set(test.cell_id)
        assert set(test.base_model) <= set(fit.base_model)


def test_inner_unseen_splits_have_no_architecture_overlap(observations):
    for fit, test in opt.inner_splits(observations, 'unseen_architecture', opt.SEEDS[0]):
        assert not set(fit.base_model) & set(test.base_model)


def test_temporal_inner_selection_uses_only_earlier_measurements(observations):
    parts = list(opt.inner_splits(observations, 'forward_day', opt.SEEDS[0]))
    assert len(parts) == 1
    fit, test = parts[0]
    assert fit.started_ns.max() < test.started_ns.min()


@pytest.mark.parametrize('spec', [('hierarchy', ((1., 1., 1.), True)), ('factored', 1.),
                                 ('local', 1), ('trees', 3), ('gp', (3., .1))])
def test_fitted_model_cannot_read_test_targets(observations, spec):
    test_model = observations.base_model.iloc[0]
    fit = observations[observations.base_model != test_model]
    test = observations[observations.base_model == test_model].copy()
    model = opt.fit_model(spec, 'energy_mJ', fit, False)
    expected = model.predict(test)
    test[p.TARGETS + ['latency_ms', 'phase_mean_P_W']] = 1e12
    np.testing.assert_array_equal(model.predict(test), expected)
    assert np.isfinite(expected).all() and (expected > 0).all()


def test_risk_does_not_treat_repeats_as_independent_architectures():
    df = pd.DataFrame({'base_model': ['a', 'b'], 'config_key': ['a1', 'b1'], 'energy_mJ': [1., 1.]})
    value = opt.risk(df, np.array([1., 2.]), 'energy_mJ')
    repeated = pd.concat([df.iloc[:1]] * 100 + [df.iloc[1:]], ignore_index=True)
    assert np.isclose(value, opt.risk(repeated, np.r_[np.ones(100), 2.], 'energy_mJ'))


def test_peak_correction_is_calibrated_not_an_arbitrary_multiplier():
    cal = pd.DataFrame({'base_model': [f'm{i}' for i in range(9)],
                        'config_key': [f'c{i}' for i in range(9)], 'peak_W_max_1ms': np.exp(-.1)})
    test = cal.iloc[:1].copy()
    lower, upper, q, n = opt.calibrate_bounds(cal, test, 'peak_W_max_1ms', np.ones(9), np.ones(1), np.ones(9), np.ones(1), 'unseen_architecture')
    assert n == 9 and np.isclose(q, -.1)
    assert lower[0] == 0 and np.isclose(upper[0], np.exp(-.1))


def test_outer_jobs_restore_seed_and_preserve_boundaries(observations):
    original = p.SEED
    tasks = list(opt.jobs(observations))
    assert p.SEED == original
    assert len(tasks) == 33
    for seed, mode, fold, fit, cal, test in tasks:
        p.assert_split(fit, cal, test, mode)


def test_jackknife_order_statistics_preserve_finite_sample_endpoints():
    import optimization_full as full
    a = np.arange(40.)[:, None]
    lo, hi = full.plus_bounds(a, a)
    assert lo[0] == 1. and hi[0] == 38.
    lo, hi = full.plus_bounds(a[:8], a[:8])
    assert np.isneginf(lo[0]) and np.isposinf(hi[0])


def test_full_training_gp_scale_cannot_read_test_observations(observations):
    import optimization_full as full
    held = observations.base_model.iloc[0]
    fit = observations[observations.base_model != held]
    test = observations[observations.base_model == held].copy()
    model = full.fixed_model('mean_P_W', fit)
    center, scale = full.log_prediction(model, 'mean_P_W', test)
    test[p.TARGETS + ['latency_ms', 'phase_mean_P_W']] = 1e15
    c2, s2 = full.log_prediction(model, 'mean_P_W', test)
    np.testing.assert_array_equal(center, c2)
    np.testing.assert_array_equal(scale, s2)
    assert (scale >= .001).all()


def test_saved_full_followup_omits_each_group_and_preserves_primary(observations):
    if not (opt.OUT / 'full_execution.json').is_file():
        pytest.skip('completed follow-up not present')
    obs = observations.set_index('cell_id')
    audit = json.loads((opt.OUT / 'full_split_audit.json').read_text())
    scores = pd.read_csv(opt.OUT / 'full_omission_scores.csv')
    assert len(audit) == 23
    for item in audit:
        pool, test = obs.loc[item['pool_cells']], obs.loc[item['test_cells']]
        assert not set(pool.index) & set(test.index)
        column = 'base_model' if item['evaluation'] == 'unseen_architecture' else 'config_key'
        if item['evaluation'] != 'forward_day':
            assert not set(pool[column]) & set(test[column])
        else:
            assert pool.started_ns.max() < test.started_ns.min()
        sub = scores[(scores.seed == item['seed']) & (scores.evaluation == item['evaluation']) & (scores.fold == item['fold'])]
        for target, group in sub.groupby('target'):
            assert set(group.omitted_group) == set(pool[column])
            assert (group.fit_cells + group.omitted_cells == len(pool)).all()
    protocol = json.loads((opt.OUT / 'followup_protocol.json').read_text())
    for name, sha in protocol['inputs_sha256'].items():
        assert p.digest(opt.OUT / name) == sha


def test_fixed_family_audit_holds_out_the_whole_family(observations):
    if not (opt.OUT / 'family_split_audit.json').is_file():
        pytest.skip('family audit not present')
    import mode_a_models as mm
    obs = observations.set_index('cell_id')
    for item in json.loads((opt.OUT / 'family_split_audit.json').read_text()):
        fit, test = obs.loc[item['fit_cells']], obs.loc[item['test_cells']]
        assert not set(fit.index) & set(test.index)
        assert not set(fit.base_model) & set(test.base_model)
        assert item['family'] not in set(fit.base_model.map(mm.family_of))
        assert set(test.base_model.map(mm.family_of)) == {item['family']}


def test_peak_audit_matches_original_recipe_with_training_cells_only(observations):
    path = opt.OUT / 'peak_baseline_audit_predictions.csv'
    if not path.is_file():
        pytest.skip('peak recipe audit not present')
    import peaks_r8
    phases = pd.read_csv(opt.OUT / 'r8_recipe_peak_phases.csv')
    preds = pd.read_csv(path)
    obs = observations.set_index('cell_id')
    # Exercise both proper-fit and full-training control recipes.
    for scope, filename, key in [('proper_fit', 'split_audit.json', 'fit_cells'),
                                  ('full_training', 'full_split_audit.json', 'pool_cells')]:
        audit = json.loads((opt.OUT / filename).read_text())[0]
        fit, test = obs.loc[audit[key]].reset_index(), obs.loc[audit['test_cells']].reset_index()
        assert not set(fit.cell_id) & set(test.cell_id)
        original = peaks_r8.peak_model_r8(phases[phases.cell_id.isin(fit.cell_id)], q=.975)
        control = p.Baseline('peak_W_max_1ms', audit['evaluation'] == 'seen_configuration').fit(fit)
        ratio = np.array([peaks_r8.peak_ratios_r8(original, name, 'infer')['r_max_1ms'] for name in test.base_model])
        expected = control.predict(test) / control.peak_ratios(test) * ratio
        saved = preds[(preds.fit_scope == scope) & (preds.seed == audit['seed']) &
                      (preds.evaluation == audit['evaluation']) & (preds.fold == audit['fold']) &
                      (preds.method == 'r8_recipe_upper')].set_index('cell_id')
        np.testing.assert_allclose(saved.loc[test.cell_id, 'upper'], expected, rtol=1e-12)
