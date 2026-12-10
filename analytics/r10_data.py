"""R10 data and prediction-design assembly; legacy catalogues remain unchanged."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import data
import derive
import probabilistic as p
import tables
from operator_features import attach

HERE = Path(__file__).resolve().parent
OUT = HERE / 'reports/r10'
DATA = Path.home() / 'pi-power-data'


def static_row(model, size, clock):
    old = pd.read_csv(HERE / 'reports/r9/observations.csv')
    match = old[(old.base_model == model) & (old.imgsz == size)]
    row = (match.iloc[0] if len(match) else old.iloc[0]).to_dict()
    if not len(match):
        new = pd.read_csv(OUT / 'holdout_static.csv')
        chosen = new[(new.base_model == model) & (new.imgsz == size)]
        if len(chosen) != 1:
            raise ValueError(f'Missing holdout static features: {model} {size}')
        row.update(chosen.iloc[0].to_dict())
    row.update(base_model=model, variant=model, precision='fp32', quant='fp32', imgsz=size, batch=1,
               threads=4, cpu_mhz=clock, rig='nov2026', layer_hooks='off', n_quantized_modules=0)
    row['config_key'] = f'{model}|{model}|fp32|{size}|1|4|{clock}|nov2026|hooks=off'
    # Remove measurement-derived values from a design row.
    for col in ['energy_mJ','latency_ms','mean_P_W','peak_W_max_1ms','phase_mean_P_W',
                'dyn_energy_mJ','energy_board_mJ','mean_P_board_W','energy_cv','latency_cv']:
        row[col] = np.nan
    return tables.add_derived_columns(pd.DataFrame([row]), precision_bytes=True, share_basis='total').iloc[0].to_dict()


def design(group):
    manifest = HERE.parent / f'host/manifests_r10/{group}.jsonl'
    rows = []
    for line in manifest.read_text().splitlines():
        item = json.loads(line)
        row = static_row(item['model_key'], item['imgsz'], item['cpu_mhz'])
        args=item['args']
        row['run_model_name']=args[args.index('--model')+1]
        row.update(cell_id=item['cell_id'], source='r10_' + group, role=group,
                   cell_path=str(DATA / f'r10-{group}/cells' / item['cell_id']),
                   started_ns=0, session_day='unmeasured', n_cells=1, cell_ids=item['cell_id'])
        rows.append(row)
    return attach(pd.DataFrame(rows), pd.read_csv(OUT / 'operator_features.csv'))


def measured(group):
    design_rows = design(group)
    results, hashes = [], {}
    for row in design_rows.to_dict('records'):
        cell = Path(row['cell_path'])
        meta = data.read_meta(cell)
        if meta.get('model')!=row['run_model_name'] or int(meta.get('imgsz') or 0)!=int(row['imgsz']):
            raise ValueError(f'Measured architecture/input differs from registered design: {cell}')
        if (int(meta.get('cpu_mhz_pinned') or 0) != int(row['cpu_mhz']) or
            int(meta.get('threads') or 0) != 4 or int(meta.get('batch') or 1) != 1 or
            meta.get('quant','fp32') != 'fp32' or meta.get('layer_hooks') != 'off'):
            raise ValueError(f'Measurement settings differ from registered design: {cell}')
        # Metadata rounds the whole-model count to 0.001 million parameters.
        # On new test architectures, also verify agreement with NUC structure.
        if group=='holdout' and abs(float(meta['params_M'])*1e6-float(row['params']))>501:
            raise ValueError(f'Pi/NUC whole-model parameter count mismatch: {cell}')
        if meta.get('thermal_abort'):
            raise ValueError(f'Thermal abort in accepted cell: {cell}')
        derived = derive.derive_cell(cell)
        obs = [d for d in derived if d['mode'] == 'forward']
        if len(obs) != 1:
            raise ValueError(f'No unique forward observation: {cell}')
        series = pd.Series(obs[0])
        actual, fingerprint = p._prepare_one((row, cell, series))
        results.append(actual);hashes.update(fingerprint)
    out = pd.DataFrame(results)
    if not np.isfinite(out[p.TARGETS + ['latency_ms']].to_numpy()).all():
        raise ValueError('Nonfinite accepted measurements')
    (OUT / f'{group}_inputs.json').write_text(json.dumps(hashes, indent=2)+'\n')
    return out


def development():
    old = pd.read_csv(HERE / 'reports/r9/observations.csv')
    old = attach(old, pd.read_csv(OUT / 'operator_features.csv'))
    new = measured('development')
    if len(new) != 42:
        raise ValueError('Expected all 42 development cells')
    combined = pd.concat([old, new], ignore_index=True)
    if not combined.cell_id.is_unique:
        raise ValueError('Duplicate measurement ID')
    combined.to_csv(OUT / 'development_observations.csv', index=False)
    design('holdout').to_csv(OUT / 'holdout_design.csv', index=False)
    return combined
