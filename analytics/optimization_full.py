"""The single registered data-efficiency follow-up; no hyperparameter search."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import datetime as dt
import json
import math
from pathlib import Path
import subprocess
import time

import numpy as np
import pandas as pd

import optimization as opt
import probabilistic as p

OUT = opt.OUT


def fixed_model(target, fit):
    if target == 'peak_W_max_1ms':
        return opt.Hierarchy(target, (1., 1., 1.), True).fit(fit)
    return opt.Residual('gp', target, (3., .1)).fit(fit)


def log_prediction(model, target, df):
    if target == 'peak_W_max_1ms':
        return np.log(model.predict(df)), np.ones(len(df))
    x = model.scaler.transform(opt.features(df, target))
    residual, std = model.model.predict(x, return_std=True)
    return np.log(model.anchor.predict(df)) + residual, np.maximum(std, .001)


def plus_bounds(lower_candidates, upper_candidates, alpha=.05):
    """Order statistics include the usual +/-infinity finite-sample endpoints."""
    n = upper_candidates.shape[0]
    lower_rank = math.floor((n + 1) * alpha + 1e-12)
    upper_rank = math.ceil((n + 1) * (1 - alpha) - 1e-12)
    lower = np.full(upper_candidates.shape[1], -np.inf) if lower_rank < 1 else np.sort(lower_candidates, axis=0)[lower_rank - 1]
    upper = np.full(upper_candidates.shape[1], np.inf) if upper_rank > n else np.sort(upper_candidates, axis=0)[upper_rank - 1]
    return lower, upper


def evaluate(job):
    seed, mode, fold, proper, calibration, test = job
    p.assert_split(proper, calibration, test, mode)
    pool = pd.concat([proper, calibration], ignore_index=True)
    if set(pool.cell_id) & set(test.cell_id):
        raise ValueError('outer-test cell leakage')
    group = 'base_model' if mode == 'unseen_architecture' else 'config_key'
    if mode != 'forward_day' and set(pool[group]) & set(test[group]):
        raise ValueError('outer-test group leakage')
    if mode == 'forward_day' and pool.started_ns.max() >= test.started_ns.min():
        raise ValueError('future observation leakage')
    points, intervals, omitted = [], [], []
    groups = sorted(pool[group].unique())
    for target in p.TARGETS:
        full = fixed_model(target, pool)
        center, _ = log_prediction(full, target, test)
        point = np.exp(center)
        points.append(opt.prediction_frame(test, seed, mode, fold, target, 'fixed_full', point))
        baseline = (opt.Physical(target) if target == 'peak_W_max_1ms' else p.Baseline(target, mode == 'seen_configuration')).fit(pool)
        points.append(opt.prediction_frame(test, seed, mode, fold, target, 'baseline_full', baseline.predict(test)))
        lows, highs = [], []
        for unit in groups:
            fit, held = pool[pool[group] != unit], pool[pool[group] == unit]
            if set(fit.cell_id) & set(held.cell_id):
                raise ValueError('leave-out leakage')
            model = fixed_model(target, fit)
            prediction, scale = log_prediction(model, target, held)
            residual = (np.log(held[target].to_numpy(float)) - prediction) / scale
            score = float(np.max(residual if target == 'peak_W_max_1ms' else np.abs(residual)))
            test_center, test_scale = log_prediction(model, target, test)
            lows.append(test_center - score * test_scale)
            highs.append(test_center + score * test_scale)
            omitted.append({'seed': seed, 'evaluation': mode, 'fold': fold, 'target': target,
                            'omitted_group': unit, 'omitted_cells': len(held), 'fit_cells': len(fit), 'score': score})
        lo, hi = plus_bounds(np.vstack(lows), np.vstack(highs))
        frame = opt.prediction_frame(test, seed, mode, fold, target, 'fixed_full_jackknife', point)
        with np.errstate(over='ignore'):
            frame['lower'] = 0. if target == 'peak_W_max_1ms' else np.exp(lo)
            frame['upper'] = np.exp(hi)
        frame['scale'], frame['calibration_groups'], frame['q'] = 'grouped_jackknife_plus', len(groups), np.nan
        intervals.append(frame)
        if target == 'peak_W_max_1ms':
            control = p.Baseline(target, mode == 'seen_configuration').fit(pool)
            for name, pred in [('r8_original_full_upper', control.predict(test)), ('r8_direct_full_upper', control.direct_peak(test))]:
                frame = opt.prediction_frame(test, seed, mode, fold, target, name, pred)
                frame['lower'], frame['upper'], frame['scale'] = 0., pred, 'raw'
                frame['q'], frame['calibration_groups'] = np.nan, 0
                intervals.append(frame)
    return pd.concat(points, ignore_index=True), pd.concat(intervals, ignore_index=True), omitted


def run():
    protocol = json.loads((OUT / 'followup_protocol.json').read_text())
    committed = subprocess.check_output(['git', 'show', 'HEAD:analytics/reports/r9_optimization/followup_protocol.json'], cwd=p.HERE)
    if committed != (OUT / 'followup_protocol.json').read_bytes():
        raise ValueError('follow-up protocol must be committed first')
    for name, sha in protocol['inputs_sha256'].items():
        if p.digest(OUT / name) != sha:
            raise ValueError('primary output changed: ' + name)
    if (OUT / 'full_point_predictions.csv').exists():
        raise ValueError('follow-up outputs already exist')
    observations = pd.read_csv(p.OUT / 'observations.csv')
    tasks = [job for job in opt.jobs(observations) if not (job[1] == 'unseen_architecture' and job[0] != opt.SEEDS[0])]
    audit = [{'seed': seed, 'evaluation': mode, 'fold': fold, 'pool_cells': sorted(set(fit.cell_id) | set(cal.cell_id)),
              'test_cells': test.cell_id.tolist()} for seed, mode, fold, fit, cal, test in tasks]
    (OUT / 'full_split_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    start = time.monotonic()
    points, intervals, scores = [], [], []
    opt.log(f'full-training follow-up: {len(tasks)} distinct outer jobs')
    with ProcessPoolExecutor(max_workers=3) as pool:
        futures = {pool.submit(evaluate, job): job[:3] for job in tasks}
        for future in as_completed(futures):
            pts, ints, omitted = future.result()
            points.append(pts)
            intervals.append(ints)
            scores.extend(omitted)
            order = ['seed', 'evaluation', 'fold', 'target', 'method', 'cell_id']
            pd.concat(points, ignore_index=True).sort_values(order).to_csv(OUT / 'full_point_predictions.csv', index=False)
            pd.concat(intervals, ignore_index=True).sort_values(order).to_csv(OUT / 'full_interval_predictions.csv', index=False)
            pd.DataFrame(scores).sort_values(['seed', 'evaluation', 'fold', 'target', 'omitted_group']).to_csv(OUT / 'full_omission_scores.csv', index=False)
            opt.log(f'full {len(points)}/{len(tasks)} done: {futures[future]}, {time.monotonic() - start:.0f}s elapsed')
    meta = {'status': 'complete', 'jobs': len(tasks), 'elapsed_s': time.monotonic() - start,
            'finished_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
            'code_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=p.HERE, text=True).strip(),
            'code_sha256': p.digest(Path(__file__)), 'protocol_sha256': p.digest(OUT / 'followup_protocol.json')}
    (OUT / 'full_execution.json').write_text(json.dumps(meta, indent=2) + '\n')
    opt.log('follow-up complete; registered stopping point reached')


if __name__ == '__main__':
    run()
