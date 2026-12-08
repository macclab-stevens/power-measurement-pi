"""Bounded exploratory optimization; see reports/r9_optimization/protocol.json."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import mode_a_models as mm
import probabilistic as p

OUT = p.HERE / 'reports/r9_optimization'
SEEDS = [20261208, 20261209, 20261210]
PENALTIES = [(.1, 1., .1), (1., 1., 1.), (10., 10., 10.), (1., 10., 100.)]


def log(message):
    print(dt.datetime.now(dt.timezone.utc).isoformat(), message, flush=True)


def features(df, target):
    """Only static descriptors and configuration values; never measured targets."""
    eps = 1e-9
    mac = np.maximum(df.macs_total.to_numpy(float), 1)
    weights = np.maximum(df.weight_bytes.to_numpy(float), 1)
    acts = np.maximum(df.act_bytes.to_numpy(float), 1)
    f = df.cpu_ghz.to_numpy(float)
    ai = mac / (weights + acts)
    base = [np.log(mac), np.log(weights), np.log(acts), np.log(np.maximum(df.n_module_calls, 1)),
            np.log(np.maximum(df.depth, 1)), np.log(f), f, df.v2f.to_numpy(float),
            df.frac_macs_conv.to_numpy(float), df.frac_macs_linear.to_numpy(float),
            df.frac_attn.to_numpy(float), np.log(weights / mac), np.log(acts / mac),
            np.log(mac / np.maximum(df.imgsz.to_numpy(float) ** 2, 1)),
            np.log1p(df.n_conv.to_numpy(float)), np.log1p(df.n_linear.to_numpy(float)),
            np.log1p(df.n_norm.to_numpy(float)), np.log1p(df.n_pool.to_numpy(float))]
    if target != 'energy_mJ':
        v = df.v2f.to_numpy(float)
        base += [v * ai / (ai + 20), v * df.frac_macs_linear.to_numpy(float) * ai / (ai + 20),
                 v * df.frac_macs_conv.to_numpy(float), v * np.log(acts / mac), v * np.log(weights / mac)]
    return np.column_stack(base)


def categories(df):
    return pd.DataFrame({'family': df.base_model.map(mm.family_of), 'model': df.base_model.astype(str)})


class Hierarchy:
    """Physical regression with penalized family and architecture effects."""
    def __init__(self, target, penalties=(1., 10., 100.), slopes=False):
        self.target, self.penalties, self.slopes = target, tuple(penalties), slopes

    def matrix(self, df, fit=False):
        x = features(df, self.target)
        cat = categories(df)
        if fit:
            self.scaler = StandardScaler().fit(x)
            self.family = OneHotEncoder(handle_unknown='ignore', sparse_output=False).fit(cat[['family']])
            self.model = OneHotEncoder(handle_unknown='ignore', sparse_output=False).fit(cat[['model']])
            self.fmean, self.fstd = float(df.v2f.mean()), max(float(df.v2f.std()), 1e-6)
        a, b, c = self.penalties
        fam, mdl = self.family.transform(cat[['family']]) / np.sqrt(b), self.model.transform(cat[['model']]) / np.sqrt(c)
        blocks = [self.scaler.transform(x) / np.sqrt(a), fam, mdl]
        if self.slopes:
            clock = (df.v2f.to_numpy(float) - self.fmean) / self.fstd
            blocks += [fam * clock[:, None], mdl * clock[:, None]]
        return np.column_stack(blocks)

    def fit(self, observations):
        df = p.collapse(observations)
        self.log_target = self.target == 'energy_mJ'
        y = df[self.target].to_numpy(float)
        if self.log_target:
            y = np.log(y)
        self.ym, self.ys = float(y.mean()), max(float(y.std()), 1e-6)
        counts = df.groupby('base_model').base_model.transform('size').to_numpy(float)
        weights = 1. / counts
        weights /= weights.mean()
        self.regressor = Ridge(alpha=1.).fit(self.matrix(df, True), (y - self.ym) / self.ys, sample_weight=weights)
        return self

    def predict(self, df):
        y = self.regressor.predict(self.matrix(df)) * self.ys + self.ym
        return np.exp(np.clip(y, -20, 30)) if self.log_target else np.maximum(y, 1e-6)


class Physical:
    """Nonnegative runtime costs multiplied by a direct power predictor."""
    def __init__(self, target, shrink=1.):
        self.target, self.shrink = target, float(shrink)

    @staticmethod
    def latency_design(df):
        f = df.cpu_ghz.to_numpy(float)
        mac = df.macs_total.to_numpy(float)
        conv = df.macs.to_numpy(float) * df.frac_macs_conv.to_numpy(float)
        linear = df.macs.to_numpy(float) * df.frac_macs_linear.to_numpy(float)
        attn = df.macs_attn.to_numpy(float)
        return np.column_stack([mac / f, conv / f, linear / f, attn / f,
                                df.weight_bytes.to_numpy(float), df.act_bytes.to_numpy(float),
                                df.act_bytes.to_numpy(float) / f, df.n_module_calls.to_numpy(float) / f,
                                df.n_conv.to_numpy(float) / f, df.n_linear.to_numpy(float) / f, np.ones(len(df))])

    def fit(self, observations):
        df = p.collapse(observations)
        self.power = Hierarchy('mean_P_W').fit(observations)
        y = df.latency_ms.to_numpy(float)
        w = mm._row_weights(df, y)
        x = self.latency_design(df)
        norms = np.maximum(np.linalg.norm(x * w[:, None], axis=0), 1e-9)
        self.coef = nnls(x * w[:, None] / norms, y * w, maxiter=10000)[0] / norms
        ref = np.maximum(x @ self.coef, 1e-6)
        self.offset = {}
        for model, group in df.assign(log_ratio=np.log(y / ref)).groupby('base_model'):
            self.offset[model] = float(group.log_ratio.median()) * len(group) / (len(group) + self.shrink) if self.shrink else 0.
        ratio = observations.assign(ratio=observations.peak_W_max_1ms / observations.phase_mean_P_W)
        ratio['family'] = ratio.base_model.map(mm.family_of)
        self.ratio = ratio.groupby('family').ratio.median().to_dict()
        self.pooled_ratio = float(ratio.ratio.median())
        return self

    def predict(self, df):
        power = self.power.predict(df)
        if self.target == 'mean_P_W':
            return power
        if self.target == 'peak_W_max_1ms':
            return power * np.array([self.ratio.get(mm.family_of(m), self.pooled_ratio) for m in df.base_model])
        latency = np.maximum(self.latency_design(df) @ self.coef, 1e-6)
        latency *= np.exp([self.offset.get(m, 0.) for m in df.base_model])
        return power * latency


class Local:
    def __init__(self, target, neighbors):
        self.target, self.neighbors = target, neighbors

    def fit(self, observations, anchor=None):
        self.anchor = anchor or Physical(self.target).fit(observations)
        self.reference = p.collapse(observations)
        self.ratio = np.log(self.reference[self.target].to_numpy(float) / self.anchor.predict(self.reference))
        return self

    def predict(self, df):
        prediction = np.log(self.anchor.predict(df))
        for i, row in enumerate(df.itertuples()):
            idx = np.flatnonzero(self.reference.base_model.to_numpy() == row.base_model)
            if not len(idx):
                continue
            ref = self.reference.iloc[idx]
            distance = np.abs(np.log(ref.macs_total.to_numpy(float) / row.macs_total)) + .5 * np.abs(np.log(ref.cpu_ghz.to_numpy(float) / row.cpu_ghz))
            k = len(idx) if self.neighbors == 'all' else min(int(self.neighbors), len(idx))
            prediction[i] += float(np.median(self.ratio[idx[np.argsort(distance)[:k]]]))
        return np.exp(np.clip(prediction, -20, 30))


class Residual:
    def __init__(self, kind, target, parameter):
        self.kind, self.target, self.parameter = kind, target, parameter

    def fit(self, observations, anchor=None):
        self.anchor = anchor or Physical(self.target).fit(observations)
        df = p.collapse(observations)
        self.scaler = StandardScaler().fit(features(df, self.target))
        x = self.scaler.transform(features(df, self.target))
        y = np.log(df[self.target].to_numpy(float) / self.anchor.predict(df))
        if self.kind == 'gp':
            length, noise = self.parameter
            kernel = Matern(length, length_scale_bounds='fixed', nu=1.5) + WhiteKernel(noise, noise_level_bounds='fixed')
            self.model = GaussianProcessRegressor(kernel=kernel, optimizer=None, normalize_y=True, alpha=1e-8)
        elif self.kind == 'trees':
            self.model = ExtraTreesRegressor(n_estimators=128, min_samples_leaf=int(self.parameter), max_features=1., random_state=20261208, n_jobs=1)
        else:
            self.model = GradientBoostingRegressor(loss='huber', n_estimators=160, max_depth=int(self.parameter), learning_rate=.04, min_samples_leaf=5, random_state=20261208)
        self.model.fit(x, y)
        return self

    def predict(self, df):
        log_pred = np.log(self.anchor.predict(df)) + self.model.predict(self.scaler.transform(features(df, self.target)))
        return np.exp(np.clip(log_pred, -20, 30))


def candidate_specs(target):
    out = [('baseline', None)]
    out += [('hierarchy', (penalty, slopes)) for penalty in PENALTIES for slopes in (False, True)]
    if target == 'energy_mJ':
        out += [('factored', x) for x in (0., 1., 4.)]
    out += [('local', k) for k in (1, 3, 'all')]
    out += [('trees', k) for k in (1, 3, 5)]
    out += [('boost', k) for k in (1, 2)]
    out += [('gp', (length, noise)) for length in (1.5, 3., 6.) for noise in (.01, .1)]
    return out


def fit_model(spec, target, fit, seen, anchor=None):
    kind, param = spec
    if kind == 'baseline':
        return (Physical(target) if target == 'peak_W_max_1ms' else p.Baseline(target, seen)).fit(fit)
    if kind == 'hierarchy':
        return Hierarchy(target, param[0], param[1]).fit(fit)
    if kind == 'factored':
        return Physical(target, param).fit(fit)
    if kind == 'local':
        return Local(target, param).fit(fit, anchor)
    return Residual(kind, target, param).fit(fit, anchor)


def inner_splits(fit, mode, seed):
    configs = p.collapse(fit)
    if mode == 'seen_configuration':
        assignment = {}
        for name, group in configs.groupby('base_model'):
            if len(group) < 2:
                continue
            rng = np.random.default_rng(seed + int(hashlib.sha256(name.encode()).hexdigest()[:6], 16))
            assignment.update({key: i % 3 for i, key in enumerate(rng.permutation(sorted(group.config_key)))})
        for fold in range(3):
            keys = {key for key, value in assignment.items() if value == fold}
            if keys:
                yield fit[~fit.config_key.isin(keys)], fit[fit.config_key.isin(keys)]
        return
    days = sorted(fit.session_day.unique())
    if mode == 'forward_day' and len(days) >= 2:
        train, test = fit[fit.session_day < days[-1]], fit[fit.session_day == days[-1]]
        if train.base_model.nunique() >= 8:
            yield train, test
            return
    for a, b in GroupKFold(n_splits=3).split(configs, groups=configs.base_model):
        keys = set(configs.iloc[b].config_key)
        yield fit[~fit.config_key.isin(keys)], fit[fit.config_key.isin(keys)]


def risk(observations, predictions, target):
    err = np.abs(np.log(np.maximum(predictions, 1e-9) / observations[target].to_numpy(float)))
    # Average repeated cells inside each configuration before giving architectures equal weight.
    loss = pd.DataFrame({'model': observations.base_model.to_numpy(), 'config': observations.config_key.to_numpy(), 'error': err})
    return float(loss.groupby(['model', 'config']).error.mean().groupby('model').mean().mean())


class Scale:
    def __init__(self, kind):
        self.kind = kind

    def fit(self, observations, predictions, target):
        df = observations.copy()
        df['log_abs_residual'] = np.log(np.maximum(np.abs(np.log(df[target].to_numpy(float) / predictions)), 1e-4))
        ref = df.groupby('config_key').first()
        ref['log_abs_residual'] = df.groupby('config_key').log_abs_residual.mean()
        self.constant = max(float(np.exp(ref.log_abs_residual.median())), 1e-4)
        self.target = target
        self.scaler = StandardScaler().fit(features(ref, target))
        if self.kind == 'ridge':
            self.model = Ridge(alpha=10.).fit(self.scaler.transform(features(ref, target)), ref.log_abs_residual)
        elif self.kind == 'knn':
            self.model = KNeighborsRegressor(n_neighbors=min(5, len(ref)), weights='distance').fit(self.scaler.transform(features(ref, target)), ref.log_abs_residual)
        return self

    def predict(self, df):
        if self.kind == 'constant':
            return np.full(len(df), self.constant)
        return np.exp(np.clip(self.model.predict(self.scaler.transform(features(df, self.target))), np.log(1e-4), np.log(5.)))


def calibrate_bounds(cal, test, target, pred_cal, pred_test, scale_cal, scale_test, mode):
    delta = np.log(cal[target].to_numpy(float) / pred_cal) / scale_cal
    scores = delta if target == 'peak_W_max_1ms' else np.abs(delta)
    group = 'base_model' if mode == 'unseen_architecture' else 'config_key'
    score = pd.DataFrame({'unit': cal[group].to_numpy(), 'score': scores}).groupby('unit').score.max()
    q = p.conformal_quantile(score.to_numpy())
    with np.errstate(over='ignore'):
        upper = pred_test * np.exp(q * scale_test)
        lower = np.zeros(len(test)) if target == 'peak_W_max_1ms' else pred_test * np.exp(-q * scale_test)
    return lower, upper, q, len(score)


def prediction_frame(test, seed, mode, fold, target, method, values):
    out = test[['cell_id', 'base_model', 'config_key', 'session_day', 'cpu_mhz']].copy()
    out['seed'], out['evaluation'], out['fold'] = seed, mode, fold
    out['target'], out['method'] = target, method
    out['truth'], out['prediction'] = test[target].to_numpy(float), np.asarray(values)
    return out


def evaluate_job(job):
    seed, mode, fold, fit, cal, test = job
    p.assert_split(fit, cal, test, mode)
    seen = mode == 'seen_configuration'
    points, intervals, selections, candidates = [], [], [], []
    for target in p.TARGETS:
        specs = candidate_specs(target)
        eval_parts = list(inner_splits(fit, mode, seed))
        validation = pd.concat([te for _, te in eval_parts], ignore_index=True)
        all_oof = []
        for spec in specs:
            chunks = []
            for tr, te in eval_parts:
                model = fit_model(spec, target, tr, seen)
                chunks.append(model.predict(te))
            oof = np.concatenate(chunks)
            all_oof.append(oof)
            candidates.append({'seed': seed, 'evaluation': mode, 'fold': fold, 'target': target,
                               'family': spec[0], 'parameter': json.dumps(spec[1]), 'inner_log_error': risk(validation, oof, target)})
        risks = np.array([risk(validation, pred, target) for pred in all_oof])
        best_by_family = {}
        for i in np.argsort(risks):
            best_by_family.setdefault(specs[i][0], int(i))
        best_i = int(np.argmin(risks))
        top = list(best_by_family.values())[:3]
        weights = 1. / np.maximum(risks[top], 1e-4)
        weights /= weights.sum()
        ensemble_oof = np.exp(sum(w * np.log(all_oof[i]) for w, i in zip(weights, top)))
        ensemble_risk = risk(validation, ensemble_oof, target)
        use_ensemble = ensemble_risk < risks[best_i]
        # Fits for a family winner and an ensemble component are shared.
        fitted = {i: fit_model(specs[i], target, fit, seen) for i in set(best_by_family.values()) | set(top)}
        pc = {i: mdl.predict(cal) for i, mdl in fitted.items()}
        pt = {i: mdl.predict(test) for i, mdl in fitted.items()}
        for family, i in best_by_family.items():
            points.append(prediction_frame(test, seed, mode, fold, target, family, pt[i]))
        ensemble_cal = np.exp(sum(w * np.log(pc[i]) for w, i in zip(weights, top)))
        ensemble_test = np.exp(sum(w * np.log(pt[i]) for w, i in zip(weights, top)))
        points.append(prediction_frame(test, seed, mode, fold, target, 'ensemble', ensemble_test))
        chosen_cal = ensemble_cal if use_ensemble else pc[best_i]
        chosen_test = ensemble_test if use_ensemble else pt[best_i]
        chosen_oof = ensemble_oof if use_ensemble else all_oof[best_i]
        points.append(prediction_frame(test, seed, mode, fold, target, 'selected', chosen_test))
        selections.append({'seed': seed, 'evaluation': mode, 'fold': fold, 'target': target,
                           'choice': 'ensemble' if use_ensemble else json.dumps(specs[best_i]),
                           'single_inner_error': float(risks[best_i]), 'ensemble_inner_error': ensemble_risk,
                           'components': [specs[i] for i in top], 'weights': weights.tolist(),
                           'fit_cells': len(fit), 'calibration_cells': len(cal), 'test_cells': len(test)})
        baseline_i = best_by_family['baseline']
        for method, c_pred, t_pred, oof in [('baseline', pc[baseline_i], pt[baseline_i], all_oof[baseline_i]),
                                          ('selected', chosen_cal, chosen_test, chosen_oof)]:
            for scale_kind in ('constant', 'ridge', 'knn'):
                scale = Scale(scale_kind).fit(validation, oof, target)
                lower, upper, q, n_cal = calibrate_bounds(cal, test, target, c_pred, t_pred, scale.predict(cal), scale.predict(test), mode)
                frame = prediction_frame(test, seed, mode, fold, target, method, t_pred)
                frame['scale'], frame['lower'], frame['upper'] = scale_kind, lower, upper
                frame['q'], frame['calibration_groups'] = q, n_cal
                intervals.append(frame)
        if target == 'peak_W_max_1ms':
            control = p.Baseline(target, seen).fit(fit)
            for name, upper in [('r8_original_upper', control.predict(test)), ('r8_direct_power_upper', control.direct_peak(test))]:
                frame = prediction_frame(test, seed, mode, fold, target, name, upper)
                frame['scale'], frame['lower'], frame['upper'] = 'raw', 0., upper
                frame['q'], frame['calibration_groups'] = np.nan, 0
                intervals.append(frame)
    return pd.concat(points, ignore_index=True), pd.concat(intervals, ignore_index=True), selections, candidates


def jobs(df):
    original_seed = p.SEED
    try:
        for seed in SEEDS:
            p.SEED = seed
            for mode, fold, fit, cal, test in p.splits(df):
                if mode == 'forward_day' and seed != SEEDS[0]:
                    continue
                yield seed, mode, fold, fit.copy(), cal.copy(), test.copy()
    finally:
        p.SEED = original_seed


def run(workers=3):
    protocol = json.loads((OUT / 'protocol.json').read_text())
    if p.digest(p.OUT / 'observations.csv') != protocol['observations_sha256']:
        raise ValueError('observation fingerprint changed')
    committed = subprocess.check_output(['git', 'show', 'b85be0c:analytics/reports/r9_optimization/protocol.json'], cwd=p.HERE)
    if committed != (OUT / 'protocol.json').read_bytes():
        raise ValueError('optimization protocol drift')
    if (OUT / 'point_predictions.csv').exists():
        raise ValueError('outputs already exist; preserve prior experiment outputs')
    df = pd.read_csv(p.OUT / 'observations.csv')
    tasks = list(jobs(df))
    audit = [{'seed': seed, 'evaluation': mode, 'fold': fold, 'fit_cells': fit.cell_id.tolist(),
              'calibration_cells': cal.cell_id.tolist(), 'test_cells': test.cell_id.tolist()}
             for seed, mode, fold, fit, cal, test in tasks]
    (OUT / 'split_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    point_parts, interval_parts, selected, candidates = [], [], [], []
    start = time.monotonic()
    log(f'starting {len(tasks)} outer jobs, {workers} workers')
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(evaluate_job, job): job[:3] for job in tasks}
        for future in as_completed(futures):
            identity = futures[future]
            pts, ints, sel, cand = future.result()
            point_parts.append(pts)
            interval_parts.append(ints)
            selected.extend(sel)
            candidates.extend(cand)
            order = ['seed', 'evaluation', 'fold', 'target', 'method', 'cell_id']
            pd.concat(point_parts, ignore_index=True).sort_values(order).to_csv(OUT / 'point_predictions.csv', index=False)
            pd.concat(interval_parts, ignore_index=True).sort_values(order + ['scale']).to_csv(OUT / 'interval_predictions.csv', index=False)
            pd.DataFrame(candidates).sort_values(['seed', 'evaluation', 'fold', 'target', 'family', 'parameter']).to_csv(OUT / 'inner_candidates.csv', index=False)
            (OUT / 'selection.json').write_text(json.dumps(sorted(selected, key=lambda s: (s['seed'], s['evaluation'], s['fold'], s['target'])), indent=2) + '\n')
            log(f'{len(point_parts)}/{len(tasks)} done: {identity}; elapsed {time.monotonic() - start:.0f}s')
    metadata = {'status': 'complete', 'jobs': len(tasks), 'elapsed_s': time.monotonic() - start,
                'finished_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
                'code_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=p.HERE, text=True).strip(),
                'code_sha256': p.digest(Path(__file__)), 'protocol_sha256': p.digest(OUT / 'protocol.json')}
    (OUT / 'execution.json').write_text(json.dumps(metadata, indent=2) + '\n')
    log('optimization screen complete')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    run(args.workers)


if __name__ == '__main__':
    main()
