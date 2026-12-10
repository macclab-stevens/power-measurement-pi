"""Describe existing data and held-out predictions by task/model/config; never refit.

Run from analytics: .venv/bin/python scripts/task_model_breakdown.py
"""
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mode_a_models import family_of
import data
import derive

OUT = ROOT / 'reports/r9_optimization/breakdown'


def task(model):
    if model.startswith('yolo'):
        return 'Object detection'
    if family_of(model) in ('vit', 'swin', 'maxvit'):
        return 'Image classification: transformer/hybrid'
    return 'Image classification: CNN'


def values(col):
    return ';'.join(map(str, sorted(col.dropna().unique())))


def metrics(g):
    err = g.signed_error_pct
    return {'configuration_seed_evaluations': len(g),
            'unique_configurations': g.config_key.nunique(),
            'architectures': g.base_model.nunique(),
            'median_absolute_error_pct': err.abs().median(),
            'p90_absolute_error_pct': err.abs().quantile(.9),
            'worst_absolute_error_pct': err.abs().max(),
            'median_signed_error_pct': err.median(),
            'worst_underprediction_pct': max(0., -err.min()),
            'worst_overprediction_pct': max(0., err.max())}


def main():
    OUT.mkdir(exist_ok=True)
    sources = ['reports/r9/observations.csv',
               'reports/r9_optimization/full_point_predictions.csv',
               'reports/r8/mode_a_configs_r8.csv',
               'reports/r8/lm_table_r8.csv', 'reports/r8/lmhold2_energy.csv']
    obs, points, vision, lm, lmtest = [pd.read_csv(ROOT / f) for f in sources]
    assert len(obs) == 307 and obs.cell_id.is_unique
    assert obs.config_key.nunique() == 135 and obs.base_model.nunique() == 50
    obs['task'] = obs.base_model.map(task)
    inventory = []
    for model, g in obs.groupby('base_model'):
        row = {'task': task(model), 'base_model': model,
               'family': family_of(model), 'configurations': g.config_key.nunique(),
               'measured_cells': g.cell_id.nunique(), 'measurement_days': values(g.session_day)}
        row.update({c: values(g[c]) for c in ('variant', 'quant', 'imgsz', 'batch', 'threads', 'cpu_mhz')})
        inventory.append(row)
    pd.DataFrame(inventory).to_csv(OUT / 'vision_models.csv', index=False)
    cfgmeta = obs.groupby('config_key').first()[['task', 'variant', 'quant', 'imgsz', 'batch', 'threads', 'cpu_mhz']]
    # Average repeats within each seed, preserving split sensitivity across seeds.
    cfg = points.groupby(['evaluation', 'method', 'seed', 'target', 'base_model', 'config_key'])[
        ['truth', 'prediction']].mean().reset_index()
    cfg = cfg.join(cfgmeta, on='config_key', validate='many_to_one')
    assert cfg.task.notna().all()
    cfg['signed_error_pct'] = 100 * (cfg.prediction / cfg.truth - 1)
    cfg['absolute_error_pct'] = cfg.signed_error_pct.abs()
    cfg.to_csv(OUT / 'vision_config_predictions.csv', index=False)
    rows = []
    for keys, g in cfg.groupby(['evaluation', 'method', 'target', 'task']):
        rows.append(dict(zip(('evaluation', 'method', 'target', 'task'), keys)) | metrics(g))
    pd.DataFrame(rows).to_csv(OUT / 'vision_task_errors.csv', index=False)
    rows = []
    for keys, g in cfg.groupby(['evaluation', 'method', 'target', 'task', 'base_model']):
        rows.append(dict(zip(('evaluation', 'method', 'target', 'task', 'base_model'), keys)) | metrics(g))
    pd.DataFrame(rows).to_csv(OUT / 'vision_model_errors.csv', index=False)
    selected = cfg[(cfg.method == 'fixed_full') & (cfg.evaluation == 'unseen_architecture')]
    wide = selected.pivot(index=['base_model', 'config_key'], columns='target', values=['truth', 'prediction'])
    diagnostic = wide.index.to_frame(index=False)
    er = wide[('prediction', 'energy_mJ')] / wide[('truth', 'energy_mJ')]
    pr = wide[('prediction', 'mean_P_W')] / wide[('truth', 'mean_P_W')]
    diagnostic['energy_error_pct'] = 100 * (er.to_numpy() - 1)
    diagnostic['power_error_pct'] = 100 * (pr.to_numpy() - 1)
    diagnostic['implied_runtime_ratio_error_pct'] = 100 * ((er / pr).to_numpy() - 1)
    diagnostic.to_csv(OUT / 'energy_power_diagnostic.csv', index=False)
    lm['fit_eligible_precision'] = lm['quant'].isin(['fp32', 'int8-dynamic'])
    lm.to_csv(OUT / 'llm_measured_configs.csv', index=False)
    lmtest.to_csv(OUT / 'llm_frozen_holdout_predictions.csv', index=False)
    # Wider R8 pool includes quantized/batch/thread conditions absent from R9.
    vision['task'] = vision.base_model.map(task)
    vision.to_csv(OUT / 'vision_wider_r8_configs.csv', index=False)
    step_rows, raw_hashes = [], {}
    for row in obs.itertuples():
        cell = Path(row.cell_path)
        pe = data.read_csv_opt(cell, 'phase_energy.csv')
        meta = data.read_meta(cell)
        align = data.read_json_opt(cell, 'alignment.json')
        frames = derive.frame_table(pe, 'forward')
        frames = frames[~derive.slip_overlaps(frames, derive.slip_times_s(align, meta))]
        kept = pe[(pe.phase == 'forward') & pd.to_numeric(pe['iter'], errors='coerce').isin(frames.index)].copy()
        # Reproduce the cached observation before reporting its constituent steps.
        assert abs(kept.E_mJ.sum() / len(frames) / row.energy_mJ - 1) < 1e-7, row.cell_id
        kept['step'] = kept['step'].fillna('unlabeled')
        for step, g in kept.groupby('step'):
            step_rows.append({'cell_id': row.cell_id, 'base_model': row.base_model,
                              'config_key': row.config_key, 'task': row.task, 'step': step,
                              'energy_mJ_per_frame': g.E_mJ.sum() / len(frames),
                              'duration_ms_per_frame': g.dur_ms.sum() / len(frames),
                              'energy_share_pct': 100 * g.E_mJ.sum() / kept.E_mJ.sum(),
                              'duration_share_pct': 100 * g.dur_ms.sum() / kept.dur_ms.sum()})
        for name in ('phase_energy.csv', 'run_meta.json', 'alignment.json'):
            path = cell / name
            if path.exists():
                raw_hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    steps = pd.DataFrame(step_rows)
    steps.to_csv(OUT / 'vision_step_observations.csv', index=False)
    steps.groupby(['task', 'base_model', 'config_key', 'step'])[
        ['energy_mJ_per_frame', 'duration_ms_per_frame', 'energy_share_pct', 'duration_share_pct']
    ].mean().reset_index().to_csv(OUT / 'vision_config_steps.csv', index=False)
    provenance = {
        'inputs_sha256': {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in sources},
        'raw_step_inputs_sha256': raw_hashes,
        'scope': 'Existing development predictions only. No fitting, new measurements, or gate changes.',
        'counts': {'vision_cells': len(obs), 'vision_configurations': obs.config_key.nunique(),
                   'vision_architectures': obs.base_model.nunique(), 'llm_measured_config_rows': len(lm),
                   'llm_precision_eligible_config_rows': int(lm.fit_eligible_precision.sum())},
        'notes': [
            'Task categories describe workloads; architecture family labels reuse repository taxonomy.',
            'Per-seed configuration predictions average repeated cells. Seeds reuse measurements and are not independent samples.',
            'Task/model error summaries weight configuration-seed evaluations, not architectures equally.',
            'Negative signed error means underprediction. Peak target is the peak center, not an upper safety bound.',
            'Implied runtime is predicted energy/power divided by observed energy/power; it is a diagnostic, not an independently validated latency predictor.',
            'Vision forward-mode frames include preprocessing and postprocessing in run_one; they exclude mission idle/radio/camera phases outside those frames.',
            'Step tables use the same frame >= 1 and slip exclusions as derive.py, and reproduce cached energy within 1e-7 relative tolerance for all 307 cells.',
            'LLM data and frozen holdout predictions belong to R8, not the R9 vision optimization.',
            'Range/list columns in the model inventory do not imply that every Cartesian combination was measured.',
            'BF16 rows are exploratory and excluded from the LLM precision-eligible fit pool.'
        ]}
    (OUT / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(f'Wrote breakdown tables to {OUT}')


if __name__ == '__main__':
    main()
