"""Scientific-integrity checks for the development benchmark."""
import numpy as np
import pandas as pd
import pytest
import json

import probabilistic as p


def observations(n_models=50):
    rows = []
    for m in range(n_models):
        for c in range(3):
            for day in range(4):
                row = {name: float(m + c + 1) for name in p.STATIC}
                row.update(base_model=f'm{m}', config_key=f'm{m}/c{c}',
                           cell_id=f'm{m}/c{c}/d{day}', session_day=f'2026-12-0{day + 1}',
                           energy_mJ=100 + m + c, mean_P_W=5 + m / 100,
                           peak_W_max_1ms=10 + m / 100, latency_ms=20 + c)
                rows.append(row)
    return pd.DataFrame(rows)


def test_all_splits_keep_repeats_together_and_future_days_out():
    df = observations()
    counts = {}
    for mode, fold, fit, cal, test in p.splits(df):
        p.assert_split(fit, cal, test, mode)
        assert set(fit.cell_id) | set(cal.cell_id) | set(test.cell_id) <= set(df.cell_id)
        counts[mode] = counts.get(mode, 0) + 1
    assert counts == {'unseen_architecture': 5, 'seen_configuration': 3, 'forward_day': 2}


def test_split_membership_does_not_depend_on_targets():
    df = observations()
    changed = df.copy()
    changed[p.TARGETS] *= np.random.default_rng(0).uniform(.1, 100, (len(df), 3))
    a, b = list(p.splits(df)), list(p.splits(changed))
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert x[:2] == y[:2]
        for i in (2, 3, 4):
            assert set(x[i].cell_id) == set(y[i].cell_id)


def test_too_few_calibration_groups_returns_unbounded_interval():
    assert np.isinf(p.conformal_quantile(np.arange(8)))
    assert p.conformal_quantile(np.arange(9)) == 8
    assert p.conformal_quantile(np.arange(19)) == 17


def test_repeating_a_calibration_architecture_does_not_inflate_sample_size():
    cal = observations(1)
    center = np.log(cal.mean_P_W.to_numpy())
    q, groups = p.calibrate(cal, 'mean_P_W', center, center - .1, center + .1, 'base_model')
    assert groups == 1 and np.isinf(q)
    repeated = pd.concat([cal] * 100, ignore_index=True)
    center = np.log(repeated.mean_P_W.to_numpy())
    q, groups = p.calibrate(repeated, 'mean_P_W', center, center - .1, center + .1, 'base_model')
    assert groups == 1 and np.isinf(q)


def test_guards_reject_cell_leakage_and_temporal_leakage():
    df = observations(1)
    with pytest.raises(ValueError, match='cell leakage'):
        p.assert_split(df, df, df, 'unseen_architecture')
    fit, cal, test = (df[df.session_day == f'2026-12-0{d}'] for d in (3, 2, 4))
    with pytest.raises(ValueError, match='future observation leakage'):
        p.assert_split(fit, cal, test, 'forward_day')


@pytest.mark.parametrize('kind,param', [('gp_residual', (1.5, .0025)), ('gp_residual_scaled', (1.5, .0025)), ('conformal_quantile', 1), ('peak_quantile', 1)])
def test_prediction_never_reads_measured_targets_or_refits_scaler(kind, param):
    # Peak has no anchor. Power uses the real physics anchor on synthetic static features.
    df = observations(10)
    df['threads'], df['rig'], df['quant'] = 4, 'nov2026', 'fp32'
    df['weight_bytes'] = np.exp(df.log_weight_bytes / 10)
    df['act_bytes'] = np.exp(df.log_act_bytes / 10)
    df['macs_total'], df['is_int8'], df['is_fp16'], df['quant_mac_share'] = 100., 0., 0., 0.
    target = 'peak_W_max_1ms' if kind == 'peak_quantile' else 'mean_P_W'
    model = p.Candidate(kind, target, param).fit(df)
    test = df.iloc[:5].copy()
    before = model.predict_log(test)
    mu = model.scaler.mean_.copy()
    test[p.TARGETS + ['latency_ms']] = 1e15
    after = model.predict_log(test)
    for a, b in zip(before, after):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(mu, model.scaler.mean_)


def test_recorded_runs_match_audited_splits_and_observation_targets():
    if not (p.OUT / 'predictions.csv').is_file():
        pytest.skip('recorded benchmark not present')
    obs = pd.read_csv(p.OUT / 'observations.csv').set_index('cell_id')
    primary = json.loads((p.OUT / 'split_audit.json').read_text())
    followup = json.loads((p.OUT / 'split_audit_gp_scaled.json').read_text())
    assert primary == followup
    for name in ('predictions.csv', 'predictions_gp_scaled.csv'):
        pred = pd.read_csv(p.OUT / name)
        assert not pred.duplicated(['evaluation', 'fold', 'target', 'method', 'cell_id']).any()
        for (mode, fold), group in pred.groupby(['evaluation', 'fold']):
            audit = next(a for a in primary if a['evaluation'] == mode and a['fold'] == fold)
            p.assert_split(*(obs.loc[audit[key]].reset_index() for key in ('fit_cells', 'calibration_cells', 'test_cells')), mode)
            for target, target_rows in group.groupby('target'):
                for method, rows in target_rows.groupby('method'):
                    assert set(rows.cell_id) == set(audit['test_cells'])
                    np.testing.assert_allclose(rows.truth, obs.loc[rows.cell_id, target])


def test_followup_preserves_primary_predictions_and_protocol_inputs():
    if not (p.OUT / 'followup_protocol.json').is_file():
        pytest.skip('follow-up not present')
    followup = json.loads((p.OUT / 'followup_protocol.json').read_text())
    assert p.digest(p.OUT / 'predictions.csv') == followup['primary_predictions_sha256']
    p.check_protocol()
