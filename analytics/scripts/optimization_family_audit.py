"""Whole-family point stress audit of fixed estimators; no model selection."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

ANA = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ANA))
import mode_a_models as mm
import optimization as opt
import optimization_full as full
import probabilistic as p


def main():
    protocol = opt.OUT / 'family_audit_protocol.json'
    committed = subprocess.check_output(['git', 'show', 'HEAD:analytics/reports/r9_optimization/family_audit_protocol.json'], cwd=ANA)
    assert committed == protocol.read_bytes()
    assert p.digest(p.OUT / 'observations.csv') == json.loads(protocol.read_text())['observations_sha256']
    data = pd.read_csv(p.OUT / 'observations.csv')
    data['architecture_family'] = data.base_model.map(mm.family_of)
    predictions, audit = [], []
    for fold, family in enumerate(sorted(data.architecture_family.unique())):
        fit, test = data[data.architecture_family != family], data[data.architecture_family == family]
        assert not set(fit.base_model) & set(test.base_model)
        assert not set(fit.cell_id) & set(test.cell_id)
        audit.append({'family': family, 'fit_cells': fit.cell_id.tolist(), 'test_cells': test.cell_id.tolist()})
        for target in p.TARGETS:
            fixed = full.fixed_model(target, fit)
            baseline = (opt.Physical(target) if target == 'peak_W_max_1ms' else p.Baseline(target, False)).fit(fit)
            for name, model in [('baseline', baseline), ('fixed_full', fixed)]:
                frame = opt.prediction_frame(test, opt.SEEDS[0], 'unseen_family', fold, target, name, model.predict(test))
                frame['held_out_family'] = family
                predictions.append(frame)
    frame = pd.concat(predictions, ignore_index=True)
    frame.to_csv(opt.OUT / 'family_point_predictions.csv', index=False)
    (opt.OUT / 'family_split_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    rows = []
    for (family, target, method), group in frame.groupby(['held_out_family', 'target', 'method']):
        cfg = group.groupby(['base_model', 'config_key'])[['truth', 'prediction']].mean()
        error = np.abs(cfg.prediction / cfg.truth - 1) * 100
        rows.append({'held_out_family': family, 'target': target, 'method': method, 'architectures': group.base_model.nunique(),
                     'configurations': len(cfg), 'mdape_pct': float(error.median()), 'p90_ape_pct': float(error.quantile(.9)), 'max_ape_pct': float(error.max())})
    pd.DataFrame(rows).to_csv(opt.OUT / 'family_summary.csv', index=False)
    print('fixed-family audit complete:', len(audit), 'families; no model changes')


if __name__ == '__main__':
    main()
