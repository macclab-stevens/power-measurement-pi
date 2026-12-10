"""Explain saved unseen-architecture errors without selecting or tuning a model.

Reconstructs the five already evaluated fixed-model fits and verifies their
predictions before inspecting components. Runtime profiles/counters are diagnostic
evidence, never new inputs to the blind predictor.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import data
import derive
import optimization as opt
import optimization_full as full
from task_model_breakdown import task

OUT = opt.OUT / 'diagnostics'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def operation_group(name):
    name = name.removeprefix('aten::')
    if 'conv' in name:
        return 'convolution'
    if name in ('mm', 'bmm', 'addmm', 'matmul', 'linear', 'baddbmm'):
        return 'matrix_multiply'
    if 'pool' in name:
        return 'pooling'
    if 'norm' in name:
        return 'normalization'
    if name in ('copy_', 'clone', 'contiguous', '_to_copy', 'to'):
        return 'copy_conversion'
    if any(t in name for t in ('relu', 'gelu', 'silu', 'sigmoid', 'softmax', 'clamp', 'tanh')):
        return 'activation_softmax'
    if any(t in name for t in ('empty', 'resize')):
        return 'allocation'
    if any(t in name for t in ('view', 'reshape', 'permute', 'transpose', 'select', 'slice',
                              'split', 'chunk', 'expand', 'flatten', 'squeeze', 'unfold', 'cat', 'stack', 'as_strided')):
        return 'layout_index_concat'
    return 'other'


def ratio(n, d):
    return float(n / d) if pd.notna(d) and d > 0 else np.nan


def reconstruct(obs, points):
    output, max_delta = [], 0.
    for seed, mode, fold, fit, cal, test in opt.jobs(obs):
        if mode != 'unseen_architecture' or seed != opt.SEEDS[0]:
            continue
        pool = pd.concat([fit, cal], ignore_index=True)
        assert not set(pool.base_model) & set(test.base_model)
        energy = full.fixed_model('energy_mJ', pool)
        power = full.fixed_model('mean_P_W', pool)
        row = test[['cell_id', 'base_model', 'config_key', 'cpu_mhz', 'imgsz', 'energy_mJ',
                    'latency_ms', 'mean_P_W']].copy()
        for target, model in [('energy_mJ', energy), ('mean_P_W', power)]:
            pred = model.predict(test)
            saved = points[(points.evaluation == mode) & (points.seed == seed) &
                           (points.fold == fold) & (points.target == target) &
                           (points.method == 'fixed_full')].set_index('cell_id').loc[test.cell_id]
            delta = np.max(np.abs(pred / saved.prediction.to_numpy() - 1))
            assert delta < 1e-8, (fold, target, delta)
            max_delta = max(max_delta, float(delta))
            row['prediction_' + target] = pred
        anchor = energy.anchor
        row['anchor_latency_ms'] = np.maximum(anchor.latency_design(test) @ anchor.coef, 1e-6)
        row['anchor_latency_ms'] *= np.exp([anchor.offset.get(m, 0.) for m in test.base_model])
        row['anchor_power_W'] = anchor.power.predict(test)
        row['anchor_energy_mJ'] = anchor.predict(test)
        row['energy_residual_multiplier'] = row.prediction_energy_mJ / row.anchor_energy_mJ
        row['power_residual_multiplier'] = row.prediction_mean_P_W / row.anchor_power_W
        x_test = energy.scaler.transform(opt.features(test, 'energy_mJ'))
        reference = opt.p.collapse(pool)
        x_fit = energy.scaler.transform(opt.features(reference, 'energy_mJ'))
        distances = np.linalg.norm(x_test[:, None, :] - x_fit[None, :, :], axis=2)
        nearest = distances.argmin(axis=1)
        row['nearest_training_feature_distance'] = distances.min(axis=1)
        row['nearest_training_architecture'] = reference.base_model.to_numpy()[nearest]
        row['gp_energy_log_residual_std'] = energy.model.predict(x_test, return_std=True)[1]
        row['fold'] = fold
        output.append(row)
    cells = pd.concat(output, ignore_index=True)
    assert cells.cell_id.is_unique and set(cells.cell_id) == set(obs.cell_id)
    cells.to_csv(OUT / 'component_cells.csv', index=False)
    cfg = cells.groupby(['base_model', 'config_key', 'cpu_mhz', 'imgsz']).mean(numeric_only=True).reset_index()
    for name, pred, truth in [('energy', 'prediction_energy_mJ', 'energy_mJ'),
                              ('power', 'prediction_mean_P_W', 'mean_P_W'),
                              ('anchor_latency', 'anchor_latency_ms', 'latency_ms'),
                              ('anchor_power', 'anchor_power_W', 'mean_P_W')]:
        cfg[name + '_error_pct'] = 100 * (cfg[pred] / cfg[truth] - 1)
    cfg['implied_runtime_error_pct'] = 100 * ((cfg.prediction_energy_mJ / cfg.prediction_mean_P_W) /
                                             (cfg.energy_mJ / cfg.mean_P_W) - 1)
    cfg['task'] = cfg.base_model.map(task)
    nearest = cells.groupby('config_key').nearest_training_architecture.first()
    cfg['nearest_training_architecture'] = cfg.config_key.map(nearest)
    cfg.to_csv(OUT / 'component_configs.csv', index=False)
    return cfg, max_delta


def raw_diagnostics(obs):
    operators, system, manifest = [], [], {}
    shape_rows = nonempty_shapes = 0
    for row in obs.itertuples():
        cell = Path(row.cell_path)
        meta = data.read_meta(cell)
        pe = data.read_csv_opt(cell, 'phase_energy.csv')
        frames = derive.frame_table(pe, 'forward')
        excluded = derive.slip_overlaps(frames, derive.slip_times_s(data.read_json_opt(cell, 'alignment.json'), meta))
        kept, dropped = frames[~excluded], frames[excluded]
        lo, hi = kept.t_start_s.min(), kept.t_end_s.max()
        t0 = int(meta['t0_real_ns'])
        op = pd.read_csv(cell / 'op_table.csv')
        op = op[op['mode'] == 'forward'].copy()
        shape_rows += len(op)
        nonempty_shapes += int(op.input_shapes.map(lambda v: bool(json.loads(v)) if isinstance(v, str) else False).sum())
        op['profile_self_share_pct'] = 100 * op.self_total_us / op.self_total_us.sum()
        op['operation_group'] = op.op.map(operation_group)
        op['cell_id'], op['config_key'], op['base_model'] = row.cell_id, row.config_key, row.base_model
        operators.append(op)
        rec = {'cell_id': row.cell_id, 'base_model': row.base_model, 'config_key': row.config_key,
               'scored_frame_count': len(kept), 'slip_excluded_frame_count': len(dropped),
               'max_temp_whole_run_C': meta.get('max_temp_C'),
               'thermal_abort': bool(meta.get('thermal_abort')),
               'current_throttle_at_end': int(meta.get('throttled_end') or 0) & 0xF,
               'historical_throttle_at_end': int(meta.get('throttled_end') or 0) & 0xF0000}
        sf = data.read_csv_opt(cell, 'sysfs.csv')
        if sf is not None:
            rel = (sf.t_real_ns.to_numpy(np.int64) - t0) / 1e9
            sf = sf[(rel >= lo) & (rel <= hi)]
            rec['sysfs_samples'] = len(sf)
            rec['steady_temp_median_C'] = sf.temp_C.median()
            rec['steady_temp_max_C'] = sf.temp_C.max()
            rec['steady_freq_min_mhz'] = sf[[f'cpu{i}_kHz' for i in range(4)]].min().min() / 1000
            rec['steady_freq_max_mhz'] = sf[[f'cpu{i}_kHz' for i in range(4)]].max().max() / 1000
            rec['steady_uv_alarm_max'] = sf.uv_alarm.max()
        cx = data.read_csv_opt(cell, 'context.csv')
        if cx is not None and 'throttle_bits' in cx:
            flags = cx.throttle_bits.dropna().astype(int)
            rec['context_samples_with_current_throttle'] = int(((flags & 0xF) != 0).sum())
        ctr = data.read_csv_opt(cell, 'counters.csv')
        rec['counter_windows'] = 0
        if ctr is not None and len(ctr):
            start = (ctr.t_start_ns.to_numpy(np.int64) - t0) / 1e9
            end = (ctr.t_end_ns.to_numpy(np.int64) - t0) / 1e9
            mask = (start >= lo) & (end <= hi)
            for drop in dropped.itertuples():
                mask &= ~((start < drop.t_end_s) & (end > drop.t_start_s))
            ctr = ctr[mask]
            rec['counter_windows'] = len(ctr)
            rec['counter_min_pct_running'] = ctr.filter(regex='^pct_').min().min()
            rec['counter_coverage_fraction'] = float((end[mask] - start[mask]).sum() / (kept.dur_ms.sum() / 1000))
            sums = ctr.filter(regex='^ctr_').sum(min_count=1)
            for name, n, d, mult in [
                ('ipc', 'ctr_instructions', 'ctr_cycles', 1),
                ('cache_miss_fraction', 'ctr_cache_misses', 'ctr_cache_references', 1),
                ('backend_stall_fraction', 'ctr_stalled_cycles_backend', 'ctr_cycles', 1),
                ('llc_misses_per_1000_instructions', 'ctr_LLC_load_misses', 'ctr_instructions', 1000)]:
                rec[name] = mult * ratio(sums.get(n, np.nan), sums.get(d, np.nan))
        system.append(rec)
        for name in ('run_meta.json', 'phase_energy.csv', 'op_table.csv', 'counters.csv', 'sysfs.csv',
                     'context.csv', 'alignment.json'):
            path = cell / name
            if path.exists():
                manifest[str(path)] = sha(path)
    ops = pd.concat(operators, ignore_index=True)
    ops.to_csv(OUT / 'operator_profiles.csv', index=False)
    numeric = ['count', 'self_total_us', 'profile_self_share_pct']
    groups = ops.groupby(['cell_id', 'base_model', 'config_key', 'operation_group'])[numeric].sum().reset_index()
    groups.to_csv(OUT / 'operator_group_cells.csv', index=False)
    ops.groupby(['base_model', 'config_key', 'op', 'operation_group'])[numeric].mean().reset_index().to_csv(
        OUT / 'operator_configs.csv', index=False)
    sys = pd.DataFrame(system)
    sys.to_csv(OUT / 'system_cells.csv', index=False)
    sys.groupby(['base_model', 'config_key']).mean(numeric_only=True).reset_index().to_csv(
        OUT / 'system_configs.csv', index=False)
    return ops, groups, sys, manifest, {'operator_rows': shape_rows, 'rows_with_input_shapes': nonempty_shapes}


def supporting_tables(cfg, sys):
    repeat_rows = []
    obs = pd.read_csv(ROOT / 'reports/r9/observations.csv')
    for config, g in obs.groupby('config_key'):
        repeat_rows.append({'config_key': config, 'n_cells': len(g), 'n_days': g.session_day.nunique(),
                            'energy_repeat_cv_pct': 100 * g.energy_mJ.std(ddof=1) / g.energy_mJ.mean(),
                            'power_repeat_cv_pct': 100 * g.mean_P_W.std(ddof=1) / g.mean_P_W.mean(),
                            'latency_repeat_cv_pct': 100 * g.latency_ms.std(ddof=1) / g.latency_ms.mean()})
    repeat = pd.DataFrame(repeat_rows)
    combined = cfg.merge(repeat, on='config_key', validate='one_to_one')
    combined = combined.merge(sys.groupby('config_key').median(numeric_only=True).reset_index(),
                              on='config_key', validate='one_to_one', suffixes=('', '_system'))
    combined.to_csv(OUT / 'config_diagnostics.csv', index=False)
    scaling = []
    for (model, size), g in cfg.groupby(['base_model', 'imgsz']):
        if len(g) < 2:
            continue
        g = g.sort_values('cpu_mhz')
        low, high = g.iloc[0], g.iloc[-1]
        scaling.append({'base_model': model, 'imgsz': size, 'clock_count': len(g),
                        'low_clock_mhz': low.cpu_mhz, 'high_clock_mhz': high.cpu_mhz,
                        'clock_ratio': high.cpu_mhz / low.cpu_mhz,
                        'observed_latency_speedup': low.latency_ms / high.latency_ms,
                        'anchor_latency_speedup': low.anchor_latency_ms / high.anchor_latency_ms,
                        'observed_latency_clock_exponent': -np.polyfit(np.log(g.cpu_mhz), np.log(g.latency_ms), 1)[0],
                        'anchor_latency_clock_exponent': -np.polyfit(np.log(g.cpu_mhz), np.log(g.anchor_latency_ms), 1)[0]})
    pd.DataFrame(scaling).to_csv(OUT / 'clock_scaling.csv', index=False)
    intervals = pd.read_csv(opt.OUT / 'full_interval_predictions.csv')
    intervals = intervals[(intervals.method == 'fixed_full_jackknife') &
                          (intervals.evaluation == 'unseen_architecture') & (intervals.target == 'energy_mJ')].copy()
    intervals['upper_miss'] = intervals.truth > intervals.upper
    intervals['lower_miss'] = intervals.truth < intervals.lower
    intervals['upper_slack_pct'] = 100 * (intervals.upper / intervals.truth - 1)
    intervals.to_csv(OUT / 'unseen_energy_bounds.csv', index=False)
    lm = pd.read_csv(ROOT / 'reports/r8/lmhold2_energy.csv')
    lm['signed_error_pct'] = 100 * (lm.pred / lm.truth - 1)
    lm.to_csv(OUT / 'llm_phase_diagnostics.csv', index=False)
    return combined, intervals, lm


def main():
    OUT.mkdir(exist_ok=True)
    obs = pd.read_csv(ROOT / 'reports/r9/observations.csv')
    points = pd.read_csv(opt.OUT / 'full_point_predictions.csv')
    cfg, delta = reconstruct(obs, points)
    ops, groups, sys, manifest, shapes = raw_diagnostics(obs)
    combined, intervals, lm = supporting_tables(cfg, sys)
    provenance = {'scope': 'Post hoc diagnostic reconstruction of saved development predictions. No tuning or new predictor.',
                  'reproduced_prediction_cells': len(obs) * 2, 'maximum_relative_reproduction_error': delta,
                  'profile_shape_audit': shapes,
                  'notes': ['Operator profiles are from profiled frame 0, not the unprofiled steady scoring frames.',
                            'Counter ratios sum strictly interior steady-mode windows; windows intersecting slip-excluded frames are rejected.',
                            'Counter times are already Pi-clock corrected. No second perf offset is applied.',
                            'System samples are finite-rate observations, not proof that no transient occurred.',
                            'Runtime measurements/counters are diagnostics and must not enter a blind predictor as if static inputs.',
                            'Repeat CV is descriptive of available cells, often same-day pairs; it is not a cross-day uncertainty guarantee.',
                            'LLM rows retain original R8 quote/refusal status. User acceptance did not change frozen numerical scores.'],
                  'sha256': manifest | {str(ROOT / f): sha(ROOT / f) for f in [
                      'reports/r9/observations.csv', 'reports/r9_optimization/full_point_predictions.csv',
                      'reports/r9_optimization/full_interval_predictions.csv', 'reports/r8/lmhold2_energy.csv',
                      'optimization.py', 'optimization_full.py', 'probabilistic.py',
                      'reports/r9_optimization/breakdown/vision_models.csv',
                      'scripts/architecture_diagnostics.py', 'scripts/architecture_diagnostic_report.py']}}
    (OUT / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(json.dumps({'configs': len(combined), 'cells': len(sys), 'reproduction_error': delta,
                      'shapes': shapes, 'energy_upper_misses': int(intervals.upper_miss.sum())}, indent=2))


if __name__ == '__main__':
    main()
