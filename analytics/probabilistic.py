"""R9 development benchmark. Frozen R8 files are inputs, never outputs.

See reports/r9/protocol.json. No candidate is deployed by this module.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

import data
import mode_a_models as mm
import peaks
import r8models
import settings

HERE = Path(__file__).resolve().parent
OUT = HERE / 'reports/r9'
SEED = 20261208
ALPHA = .1
STATIC = ['log_macs', 'log_params', 'log_weight_bytes', 'log_act_bytes',
          'log_n_calls', 'depth', 'frac_macs_conv', 'frac_macs_linear',
          'frac_attn', 'imgsz', 'cpu_ghz', 'v2f']
TARGETS = ['energy_mJ', 'mean_P_W', 'peak_W_max_1ms']
SOURCES = ('v3', 'v4', 'lockbox2', 'lockbox3', 'v5', 'lockbox4', 'mission',
           'v6', 'lockbox5', 'v7', 'lockbox6', 'mission3', 'lmhold', 'r8a', 'r8lm', 'r8soak')


def log(message):
    print(dt.datetime.now(dt.timezone.utc).isoformat(), message, flush=True)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def check_protocol():
    protocol = json.loads((OUT / 'protocol.json').read_text())
    for rel, sha in protocol['inputs_sha256'].items():
        if digest(HERE.parent / rel) != sha:
            raise ValueError(f'input drift: {rel}')
    committed = subprocess.check_output(['git', 'show', 'a8217cd:analytics/reports/r9/protocol.json'], cwd=HERE)
    if committed != (OUT / 'protocol.json').read_bytes():
        raise ValueError('development protocol changed after registration')
    return protocol


def _prepare_one(item):
    row, path, obs = item
    meta = data.read_meta(path)
    if meta.get('mission'):
        raise ValueError(f'mission cell in vision inputs: {path}')
    trace = data.read_trace(path, peaks.TRACE_COLUMNS)
    # Keep the full timeline so the original phase boundary and context-read
    # window rules match peaks.py. Only 1 ms windows are needed here.
    pt = peaks.phase_peaks(trace, windows_ms=(1.0,))
    phase = pt[pt.phase == 'forward']
    if len(phase) != 1:
        raise ValueError(f'no unique forward phase: {path}')
    out = dict(row)
    out.update(cell_id=path.name, source=path.parent.parent.name,
               cell_path=str(path), started_ns=int(meta['t0_real_ns']),
               session_day=pd.Timestamp(int(meta['t0_real_ns']), unit='ns', tz='UTC').strftime('%Y-%m-%d'),
               energy_mJ=float(obs.energy_mJ_per_image), latency_ms=float(obs.latency_ms_per_image),
               mean_P_W=float(obs.mean_P_W), peak_W_max_1ms=float(phase.P_W_max_1ms.iloc[0]),
               phase_mean_P_W=float(phase.mean_P_W.iloc[0]))
    files = {str(path / name): digest(path / name) for name in ('run_meta.json', 'power_trace.parquet')}
    for name in ('phase_energy.csv', 'phase_energy.csv.gz', 'alignment.json'):
        if (path / name).is_file():
            files[str(path / name)] = digest(path / name)
    return out, files


def prepare():
    check_protocol()
    root = settings.data_root()
    table = pd.read_csv(HERE / 'reports/r8/mode_a_configs_r8.csv')
    table = table[(table['quant'] == 'fp32') & (table.threads == 4) & (table.batch == 1)].copy()
    cache_path = root / 'derived/derive.parquet'
    derived = pd.read_parquet(cache_path)
    derived = derived[derived['mode'] == 'forward']
    paths = {}
    for source in SOURCES:
        folder = root / source / 'cells'
        if folder.is_dir():
            for p in folder.iterdir():
                if p.is_dir():
                    if p.name in paths:
                        raise ValueError(f'ambiguous cell id {p.name}')
                    paths[p.name] = p
    items = []
    for row in table.to_dict('records'):
        ids = row['cell_ids'].split(';')
        obs = derived[derived.cell_id.isin(ids)].set_index('cell_id')
        if len(obs) != len(ids) or not obs.index.is_unique:
            raise ValueError(f'missing/duplicate cached observations: {ids}')
        for target, col in [('energy_mJ', 'energy_mJ_per_image'), ('latency_ms', 'latency_ms_per_image'), ('mean_P_W', 'mean_P_W')]:
            if not np.isclose(obs[col].mean(), row[target], rtol=1e-7):
                raise ValueError(f'derivation cache does not reproduce R8 table: {row["config_key"]} {target}')
        items.extend((row, paths[cell], obs.loc[cell]) for cell in ids)
    rows, files = [], {}
    log(f'preparing {len(items)} eligible cells / {len(table)} configurations')
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, (row, hashes) in enumerate(pool.map(_prepare_one, items), 1):
            rows.append(row)
            files.update(hashes)
            if i % 25 == 0:
                log(f'prepared {i}/{len(items)} cells')
    df = pd.DataFrame(rows).sort_values(['base_model', 'config_key', 'started_ns']).reset_index(drop=True)
    if not df.cell_id.is_unique or not np.isfinite(df[TARGETS].to_numpy()).all() or (df[TARGETS] <= 0).any().any():
        raise ValueError('duplicate/nonpositive/nonfinite observation')
    df.to_csv(OUT / 'observations.csv', index=False)
    (OUT / 'input_manifest.json').write_text(json.dumps({
        'protocol_sha256': digest(OUT / 'protocol.json'), 'derive_cache_sha256': digest(cache_path),
        'observations_sha256': digest(OUT / 'observations.csv'), 'files_sha256': files,
        'cells': len(df), 'configurations': df.config_key.nunique(), 'architectures': df.base_model.nunique(),
        'session_days': df.session_day.value_counts().sort_index().to_dict(),
    }, indent=2) + '\n')
    log('data prepared; no candidate fitted')


def collapse(df):
    """Fit weights are equal per configuration, not per repeated cell."""
    out = df.groupby('config_key', sort=True).first()
    for col in [*TARGETS, 'latency_ms']:
        out[col] = df.groupby('config_key')[col].mean()
    return out.reset_index()


class Baseline:
    def __init__(self, target, seen=False):
        self.target, self.seen = target, seen

    def fit(self, observations):
        t = collapse(observations)
        if self.target == 'energy_mJ':
            self.model = mm.M1Ridge().fit(t, 'energy_mJ', {'alpha': .1 if self.seen else 1.0})
        elif self.target == 'mean_P_W':
            self.model = r8models.PowerR8().fit(t, ('RQ20', False, True, .1))
        else:
            self.energy = Baseline('energy_mJ', self.seen).fit(observations)
            y = t.latency_ms.to_numpy(float)
            w = mm._row_weights(t, y)
            X = mm.M4Physics.latency_design(t, 1., hooks=False, attn=False)
            scale = np.maximum(np.linalg.norm(X * w[:, None], axis=0), 1e-9)
            self.lat_coef = nnls(X * w[:, None] / scale, y * w)[0] / scale
            self.power = Baseline('mean_P_W', self.seen).fit(observations)
            ratios = observations.assign(ratio=observations.peak_W_max_1ms / observations.phase_mean_P_W)
            ratios['peak_family'] = ratios.base_model.map(mm.family_of)
            self.pool_ratio = float(ratios.ratio.quantile(.975))
            self.ratios = {}
            for fam, sub in ratios.groupby('peak_family'):
                value = float(sub.ratio.quantile(.975))
                self.ratios[fam] = max(value, self.pool_ratio) if len(sub) < 15 else value
        return self

    def predict(self, df):
        if self.target != 'peak_W_max_1ms':
            return np.maximum(self.model.predict(df), 1e-9)
        latency = np.maximum(mm.M4Physics.latency_design(df, 1., hooks=False, attn=False) @ self.lat_coef, 1e-9)
        return self.energy.predict(df) / latency * self.peak_ratios(df)

    def peak_ratios(self, df):
        return np.array([self.ratios.get(mm.family_of(m), self.pool_ratio) for m in df.base_model])

    def direct_peak(self, df):
        return self.power.predict(df) * self.peak_ratios(df)


def options(kind):
    if kind.startswith('gp_residual'):
        return [(length, noise) for length in (1.5, 3.) for noise in (.0025, .01)]
    return [1, 2]


class Candidate:
    def __init__(self, kind, target, parameter, seen=False):
        self.kind, self.target, self.parameter, self.seen = kind, target, parameter, seen

    def fit(self, observations):
        t = collapse(observations)
        self.scaler = StandardScaler().fit(t[STATIC])
        X = self.scaler.transform(t[STATIC])
        y = np.log(t[self.target].to_numpy(float))
        self.anchor = None
        if self.kind != 'peak_quantile':
            self.anchor = Baseline(self.target, self.seen).fit(observations)
            y = y - np.log(self.anchor.predict(t))
        if self.kind.startswith('gp_residual'):
            length, noise = self.parameter
            kernel = ConstantKernel(1., constant_value_bounds='fixed') * Matern(length, length_scale_bounds='fixed', nu=1.5) + WhiteKernel(noise, noise_level_bounds='fixed')
            self.gp = GaussianProcessRegressor(kernel=kernel, optimizer=None,
                      normalize_y=self.kind == 'gp_residual_scaled', alpha=1e-8).fit(X, y)
        else:
            quantiles = [.95] if self.kind == 'peak_quantile' else [.05, .5, .95]
            self.models = [GradientBoostingRegressor(loss='quantile', alpha=q, max_depth=int(self.parameter),
                          n_estimators=100, learning_rate=.05, min_samples_leaf=5, random_state=SEED).fit(X, y) for q in quantiles]
        return self

    def predict_log(self, df):
        X = self.scaler.transform(df[STATIC])
        anchor = np.log(self.anchor.predict(df)) if self.anchor else np.zeros(len(df))
        if self.kind.startswith('gp_residual'):
            m, s = self.gp.predict(X, return_std=True)
            center = anchor + m
            width = 1.6448536269514722 * np.maximum(s, 1e-6)
            return center, center - width, center + width
        if self.kind == 'peak_quantile':
            hi = self.models[0].predict(X)
            return hi, hi, hi
        p = np.sort(np.vstack([model.predict(X) for model in self.models]), axis=0)
        return anchor + p[1], anchor + p[0], anchor + p[2]


def log_interval_score(y, center, lo, hi):
    y = np.log(np.asarray(y, float))
    return hi - lo + 2 / ALPHA * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0)) + np.abs(y - center)


def select_parameter(kind, target, fit, seen=False):
    """Calibration/test rows cannot enter this function."""
    configs = collapse(fit)
    folds = list(GroupKFold(n_splits=min(3, configs.base_model.nunique())).split(configs, groups=configs.base_model))
    scores = []
    for parameter in options(kind):
        fold_scores = []
        for a, b in folds:
            train_keys, test_keys = set(configs.iloc[a].config_key), set(configs.iloc[b].config_key)
            tr, te = fit[fit.config_key.isin(train_keys)], fit[fit.config_key.isin(test_keys)]
            model = Candidate(kind, target, parameter, seen).fit(tr)
            center, lo, hi = model.predict_log(te)
            if kind == 'peak_quantile':
                residual = np.log(te[target].to_numpy(float)) - hi
                loss = np.maximum(.95 * residual, -.05 * residual)
            else:
                loss = log_interval_score(te[target], center, lo, hi)
            # Architecture-balanced inner score, independent of repeat count.
            fold_scores.append(pd.DataFrame({'group': te.base_model.to_numpy(), 'loss': loss}).groupby('group').loss.mean().mean())
        scores.append(float(np.mean(fold_scores)))
    return options(kind)[int(np.argmin(scores))], scores


def conformal_quantile(scores, alpha=ALPHA):
    scores = np.asarray(scores, float)
    if not len(scores) or not np.isfinite(scores).all():
        raise ValueError('empty/nonfinite calibration scores')
    k = math.ceil((len(scores) + 1) * (1 - alpha) - 1e-12)
    return float('inf') if k > len(scores) else float(np.sort(scores)[k - 1])


def calibrate(cal, target, center, lo, hi, group_col, upper_only=False):
    y = np.log(cal[target].to_numpy(float))
    scale = np.ones(len(cal)) if upper_only else np.maximum((hi - lo) / 2, 1e-3)
    score = (y - hi) / scale if upper_only else np.maximum(lo - y, y - hi) / scale
    scores = pd.DataFrame({'group': cal[group_col].to_numpy(), 'score': score}).groupby('group').score.max()
    return max(0., conformal_quantile(scores.to_numpy())), len(scores)


def assert_split(fit, cal, test, mode):
    sets = [set(d.cell_id) for d in (fit, cal, test)]
    if any(sets[i] & sets[j] for i in range(3) for j in range(i)):
        raise ValueError('cell leakage across split')
    group = 'base_model' if mode == 'unseen_architecture' else 'config_key'
    if mode != 'forward_day':
        gs = [set(d[group]) for d in (fit, cal, test)]
        if any(gs[i] & gs[j] for i in range(3) for j in range(i)):
            raise ValueError(f'{group} leakage')
    else:
        if not max(fit.session_day) < min(cal.session_day) or not max(cal.session_day) < min(test.session_day):
            raise ValueError('future observation leakage')
    if mode == 'seen_configuration' and not set(test.base_model) <= set(fit.base_model):
        raise ValueError('seen benchmark lost an architecture from fitting')


def splits(df):
    configs = collapse(df)
    for fold, (a, b) in enumerate(GroupKFold(n_splits=5).split(configs, groups=configs.base_model)):
        pool, test_models = configs.iloc[a], set(configs.iloc[b].base_model)
        rng = np.random.default_rng(SEED + fold)
        models = np.array(sorted(pool.base_model.unique()))
        cal_models = set(rng.choice(models, size=10, replace=False))
        yield 'unseen_architecture', fold, df[~df.base_model.isin(test_models | cal_models)], df[df.base_model.isin(cal_models)], df[df.base_model.isin(test_models)]
    # Each multi-config architecture assigns its configs round-robin to folds.
    # Singleton architectures are fit-only in this benchmark.
    assign = {}
    for name, group in configs.groupby('base_model'):
        if len(group) < 2:
            continue
        rng = np.random.default_rng(SEED + int(hashlib.sha256(name.encode()).hexdigest()[:6], 16))
        keys = rng.permutation(sorted(group.config_key))
        assign.update({key: j % 5 for j, key in enumerate(keys)})
    for fold in range(5):
        test_keys = {key for key, v in assign.items() if v == fold}
        if not test_keys:
            continue
        pool = configs[~configs.config_key.isin(test_keys)]
        test_models = set(configs[configs.config_key.isin(test_keys)].base_model)
        # Reserve one fit configuration of every architecture before calibration.
        reserve = set(pool.groupby('base_model').first().config_key)
        available = sorted(set(pool.config_key) - reserve)
        rng = np.random.default_rng(SEED + 100 + fold)
        n_cal = min(len(available), max(9, math.ceil(.25 * len(pool))))
        cal_keys = set(rng.choice(available, n_cal, replace=False))
        yield 'seen_configuration', fold, df[~df.config_key.isin(test_keys | cal_keys)], df[df.config_key.isin(cal_keys)], df[df.config_key.isin(test_keys)]
    days = sorted(df.session_day.unique())
    for fold, day in enumerate(days[2:]):
        cal_day = days[days.index(day) - 1]
        fit, cal, test = df[df.session_day < cal_day], df[df.session_day == cal_day], df[df.session_day == day]
        if fit.base_model.nunique() >= 8 and len(cal) and len(test):
            yield 'forward_day', fold, fit, cal, test


def _prediction_rows(test, mode, fold, target, method, center, lo, hi, *, n_cal, parameter='', raw_hi=None):
    with np.errstate(over='ignore'):
        point, lower, upper = np.exp(center), np.exp(lo), np.exp(hi)
    out = test[['cell_id', 'base_model', 'config_key', 'session_day', 'cpu_mhz']].copy()
    out['evaluation'], out['fold'], out['target'], out['method'] = mode, fold, target, method
    out['truth'], out['prediction'], out['lower'], out['upper'] = test[target].to_numpy(), point, lower, upper
    out['calibration_groups'], out['selected_parameter'] = n_cal, str(parameter)
    out['raw_upper'] = np.exp(raw_hi) if raw_hi is not None else upper
    return out


def benchmark(only=None, scaled_only=False):
    check_protocol()
    if scaled_only:
        followup = OUT / 'followup_protocol.json'
        committed = subprocess.check_output(['git', 'show', 'HEAD:analytics/reports/r9/followup_protocol.json'], cwd=HERE)
        if committed != followup.read_bytes():
            raise ValueError('follow-up protocol must be committed before fitting')
        if digest(OUT / 'predictions.csv') != json.loads(followup.read_text())['primary_predictions_sha256']:
            raise ValueError('primary predictions changed')
    df = pd.read_csv(OUT / 'observations.csv')
    manifest = json.loads((OUT / 'input_manifest.json').read_text())
    if digest(OUT / 'observations.csv') != manifest['observations_sha256']:
        raise ValueError('prepared observations changed')
    selected, records, audit = [], [], []
    start = time.monotonic()
    for mode, fold, fit, cal, test in splits(df):
        if only and mode != only:
            continue
        assert_split(fit, cal, test, mode)
        log(f'{mode} fold {fold}: fit/cal/test {len(fit)}/{len(cal)}/{len(test)} cells')
        group = 'base_model' if mode == 'unseen_architecture' else 'config_key'
        seen = mode == 'seen_configuration'
        audit.append({'evaluation': mode, 'fold': fold, 'fit_cells': sorted(fit.cell_id),
                      'calibration_cells': sorted(cal.cell_id), 'test_cells': sorted(test.cell_id),
                      'fit_days': sorted(fit.session_day.unique()), 'calibration_days': sorted(cal.session_day.unique()),
                      'test_days': sorted(test.session_day.unique())})
        for target in TARGETS:
            if scaled_only and target == 'peak_W_max_1ms':
                continue
            baseline = Baseline(target, seen).fit(fit)
            pc, pt = np.log(baseline.predict(cal)), np.log(baseline.predict(test))
            n_cal = cal[group].nunique()
            if scaled_only:
                kinds = ['gp_residual_scaled']
            elif target == 'peak_W_max_1ms':
                records.append(_prediction_rows(test, mode, fold, target, 'r8_peak_baseline', pt, np.full(len(test), -np.inf), pt, n_cal=0))
                dp = np.log(baseline.direct_peak(test))
                records.append(_prediction_rows(test, mode, fold, target, 'r8_direct_power_control', dp, np.full(len(test), -np.inf), dp, n_cal=0))
                kinds = ['peak_quantile']
            else:
                # Same split calibration for the baseline; no globally fitted R8 bands.
                q, n_cal = calibrate(cal, target, pc, pc, pc, group)
                records.append(_prediction_rows(test, mode, fold, target, 'r8_baseline', pt, pt - q * 1e-3, pt + q * 1e-3, n_cal=n_cal))
                kinds = ['gp_residual', 'conformal_quantile']
            for kind in kinds:
                param, scores = select_parameter(kind, target, fit, seen)
                selected.append({'evaluation': mode, 'fold': fold, 'target': target, 'method': kind, 'selected': str(param), 'inner_scores': json.dumps(scores)})
                model = Candidate(kind, target, param, seen).fit(fit)
                cc, cl, ch = model.predict_log(cal)
                tc, tl, th = model.predict_log(test)
                q, n_cal = calibrate(cal, target, cc, cl, ch, group, kind == 'peak_quantile')
                if kind == 'peak_quantile':
                    upper, lower = th + q, np.full(len(test), -np.inf)
                else:
                    scale = np.maximum((th - tl) / 2, 1e-3)
                    upper, lower = th + q * scale, tl - q * scale
                records.append(_prediction_rows(test, mode, fold, target, kind, tc, lower, upper, n_cal=n_cal, parameter=param, raw_hi=th))
            log(f'  {target} complete ({time.monotonic() - start:.0f}s total)')
        # Checkpoint complete folds; files are descriptive benchmark outputs only.
        suffix = '_gp_scaled' if scaled_only else ('_' + only if only else '')
        pd.concat(records, ignore_index=True).to_csv(OUT / f'predictions{suffix}.csv', index=False)
        pd.DataFrame(selected).to_csv(OUT / f'selection{suffix}.csv', index=False)
        (OUT / f'split_audit{suffix}.json').write_text(json.dumps(audit, indent=2) + '\n')
    log(f'benchmark finished in {time.monotonic() - start:.1f}s')


def summarize():
    path = OUT / 'predictions.csv'
    df = pd.read_csv(path)
    followup = OUT / 'predictions_gp_scaled.csv'
    if followup.is_file():
        df = pd.concat([df, pd.read_csv(followup)], ignore_index=True)
    df['subgroup'] = 'all'
    sub = df.copy()
    sub['subgroup'] = sub.base_model.map(lambda m: 'vit' if mm.family_of(m) in ('vit', 'swin', 'maxvit') else 'core')
    df = pd.concat([df, sub], ignore_index=True)
    summaries, bootstrap = [], []
    rng = np.random.default_rng(SEED)
    for (ev, target, method, subgroup), g in df.groupby(['evaluation', 'target', 'method', 'subgroup']):
        finite = np.isfinite(g.upper) & np.isfinite(g.lower)
        covered = ((g.truth >= g.lower) & (g.truth <= g.upper)).astype(float)
        config = g.groupby(['base_model', 'config_key'])[['truth', 'prediction']].mean()
        ape = np.abs(config.prediction / config.truth - 1) * 100
        width = (g.upper - g.lower) / (2 * g.prediction) * 100
        if target == 'peak_W_max_1ms':
            width = (g.upper / g.truth - 1) * 100
        groups = pd.DataFrame({'model': g.base_model, 'coverage': covered}).groupby('model').coverage.mean()
        unit = g.base_model if ev == 'unseen_architecture' else g.fold.astype(str) + '/' + g.config_key
        complete = pd.DataFrame({'unit': unit, 'covered': covered}).groupby('unit').covered.min()
        boot = np.mean(rng.choice(groups.to_numpy(), (1000, len(groups)), replace=True), axis=1)
        score = np.nan
        if target != 'peak_W_max_1ms':
            with np.errstate(divide='ignore', invalid='ignore'):
                scores = log_interval_score(g.truth, np.log(g.prediction), np.log(g.lower), np.log(g.upper))
            if np.isfinite(scores).all():
                score = float(np.mean(scores))
        summaries.append({'evaluation': ev, 'target': target, 'method': method, 'subgroup': subgroup, 'cells': len(g),
                          'configurations': len(config), 'architectures': g.base_model.nunique(),
                          'mdape_pct': float(ape.median()), 'p90_ape_pct': float(ape.quantile(.9)),
                          'max_ape_pct': float(ape.max()), 'cell_coverage_pct': float(covered.mean() * 100),
                          'model_balanced_coverage_pct': float(groups.mean() * 100),
                          'complete_calibration_unit_coverage_pct': float(complete.mean() * 100),
                          'evaluation_units': len(complete),
                          'coverage_ci_low_pct': float(np.quantile(boot, .025) * 100),
                          'coverage_ci_high_pct': float(np.quantile(boot, .975) * 100),
                          'median_halfwidth_or_peak_slack_pct': float(width.median()),
                          'finite_interval_fraction': float(finite.mean()) if target != 'peak_W_max_1ms' else float(np.isfinite(g.upper).mean()),
                          'mean_log_interval_score': score})
        if target != 'peak_W_max_1ms' and method != 'r8_baseline':
            base = df[(df.evaluation == ev) & (df.target == target) & (df.method == 'r8_baseline') & (df.subgroup == subgroup)]
            pair = g.merge(base, on=['fold', 'cell_id'], suffixes=('_candidate', '_baseline'))
            delta = np.abs(np.log(pair.prediction_candidate / pair.truth_candidate)) - np.abs(np.log(pair.prediction_baseline / pair.truth_baseline))
            per_model = pd.DataFrame({'model': pair.base_model_candidate, 'delta': delta}).groupby('model').delta.mean()
            samples = np.mean(rng.choice(per_model.to_numpy(), (1000, len(per_model)), replace=True), axis=1)
            bootstrap.append({'evaluation': ev, 'target': target, 'method': method, 'subgroup': subgroup,
                              'mean_model_log_error_difference': float(per_model.mean()),
                              'ci_low': float(np.quantile(samples, .025)), 'ci_high': float(np.quantile(samples, .975))})
    pd.DataFrame(summaries).to_csv(OUT / 'summary.csv', index=False)
    pd.DataFrame(bootstrap).to_csv(OUT / 'paired_bootstrap.csv', index=False)
    # Forward-day results mix old and newly introduced architectures. Expose
    # that distinction without changing any model fit or prediction.
    obs = pd.read_csv(OUT / 'observations.csv').set_index('cell_id')
    audit = json.loads((OUT / 'split_audit.json').read_text())
    seen = {a['fold']: set(obs.loc[a['fit_cells'], 'base_model']) for a in audit if a['evaluation'] == 'forward_day'}
    forward = df[(df.evaluation == 'forward_day') & (df.subgroup == 'all')].copy()
    forward['architecture_seen_in_fit'] = [model in seen[fold] for model, fold in zip(forward.base_model, forward.fold)]
    strata = []
    for (target, method, known), g in forward.groupby(['target', 'method', 'architecture_seen_in_fit']):
        cfg = g.groupby(['base_model', 'config_key'])[['truth', 'prediction']].mean()
        ape = np.abs(cfg.prediction / cfg.truth - 1) * 100
        strata.append({'target': target, 'method': method, 'architecture_seen_in_fit': bool(known),
                       'cells': len(g), 'architectures': g.base_model.nunique(), 'mdape_pct': float(ape.median()),
                       'max_ape_pct': float(ape.max()), 'cell_coverage_pct': float(((g.truth >= g.lower) & (g.truth <= g.upper)).mean() * 100)})
    pd.DataFrame(strata).to_csv(OUT / 'forward_day_strata.csv', index=False)
    log('summary written')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'run', 'summarize'])
    parser.add_argument('--only', choices=['unseen_architecture', 'seen_configuration', 'forward_day'])
    parser.add_argument('--gp-scaled-only', action='store_true', help='run only the separately registered GP scaling follow-up')
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare()
    elif args.command == 'run':
        benchmark(args.only, args.gp_scaled_only)
    else:
        summarize()


if __name__ == '__main__':
    main()
