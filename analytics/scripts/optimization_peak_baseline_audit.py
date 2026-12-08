"""Audit the original R8 infer-phase peak-ratio recipe on matching training cells."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

ANA = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ANA))
import data
import optimization as opt
import peaks
import peaks_r8
import probabilistic as p


def extract(row):
    trace = data.read_trace(row.cell_path, peaks.TRACE_COLUMNS)
    tab = peaks.phase_peaks(trace, windows_ms=(1., 10.))
    tab = tab[tab.phase.map(peaks.kind_of) == 'infer'].copy()
    tab['cell_id'], tab['base_model'] = row.cell_id, row.base_model
    return tab[['cell_id', 'base_model', 'phase', 'mean_P_W', 'P_W_p99_10ms', 'P_W_max_1ms']]


def main():
    path = opt.OUT / 'peak_baseline_audit_protocol.json'
    committed = subprocess.check_output(['git', 'show', 'HEAD:analytics/reports/r9_optimization/peak_baseline_audit_protocol.json'], cwd=ANA)
    assert committed == path.read_bytes()
    obs = pd.read_csv(p.OUT / 'observations.csv')
    hashes = json.loads((p.OUT / 'input_manifest.json').read_text())['files_sha256']
    for row in obs.itertuples():
        filename = str(Path(row.cell_path) / 'power_trace.parquet')
        assert p.digest(filename) == hashes[filename], filename
    with ThreadPoolExecutor(max_workers=4) as pool:
        phases = pd.concat(pool.map(extract, obs.itertuples()), ignore_index=True)
    phases.to_csv(opt.OUT / 'r8_recipe_peak_phases.csv', index=False)
    observations = obs.set_index('cell_id')
    jobs = []
    for item in json.loads((opt.OUT / 'split_audit.json').read_text()):
        jobs.append(('proper_fit', item['seed'], item['evaluation'], item['fold'], item['fit_cells'], item['test_cells']))
    for item in json.loads((opt.OUT / 'full_split_audit.json').read_text()):
        jobs.append(('full_training', item['seed'], item['evaluation'], item['fold'], item['pool_cells'], item['test_cells']))
    predictions = []
    for scope, seed, mode, fold, ids, test_ids in jobs:
        fit, test = observations.loc[ids].reset_index(), observations.loc[test_ids].reset_index()
        assert not set(fit.cell_id) & set(test.cell_id)
        model = peaks_r8.peak_model_r8(phases[phases.cell_id.isin(ids)], q=.975)
        control = p.Baseline('peak_W_max_1ms', mode == 'seen_configuration').fit(fit)
        old = control.peak_ratios(test)
        corrected = np.array([float(peaks_r8.peak_ratios_r8(model, name, 'infer')['r_max_1ms']) for name in test.base_model])
        assert (corrected >= old - 1e-9).all()
        for name, upper in [('r8_recipe_upper', control.predict(test) / old * corrected),
                            ('r8_recipe_direct_upper', control.direct_peak(test) / old * corrected)]:
            frame = opt.prediction_frame(test, seed, mode, fold, 'peak_W_max_1ms', name, upper)
            frame['lower'], frame['upper'], frame['scale'] = 0., upper, 'original_infer_phase_recipe'
            frame['fit_scope'], frame['q'], frame['calibration_groups'] = scope, np.nan, 0
            predictions.append(frame)
    pd.concat(predictions, ignore_index=True).to_csv(opt.OUT / 'peak_baseline_audit_predictions.csv', index=False)
    print('peak baseline phase-recipe audit complete:', len(jobs), 'matched splits; candidates unchanged')


if __name__ == '__main__':
    main()
