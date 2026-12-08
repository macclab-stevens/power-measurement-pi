"""Verify frozen files and replay the model without reading test observations."""
from pathlib import Path
import datetime as dt
import hashlib
import json
import sys

import joblib
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
import r10_models
import r10_train


def main():
    out=HERE/'reports/r10'
    freeze=json.loads((out/'model_freeze.json').read_text())
    for name,expected in freeze['sha256'].items():
        assert hashlib.sha256((out/name).read_bytes()).hexdigest()==expected,name
    for name,expected in freeze['source_sha256'].items():
        assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==expected,name
    # Match the frozen fitting entry point's family registry in a new process.
    r10_models.register_families()
    models=joblib.load(out/'models.joblib')
    design=pd.read_csv(out/'holdout_design.csv')
    assert design[r10_train.TARGETS].isna().all().all()
    frozen=pd.read_csv(out/'frozen_predictions.csv')
    replay=r10_train.predict(models,design)
    largest=0.;count=0
    for method,targets in replay.items():
        for target,prediction in targets.items():
            saved=frozen[(frozen.method==method)&(frozen.target==target)].set_index('cell_id').loc[design.cell_id].prediction.to_numpy()
            largest=max(largest,float(np.max(np.abs(prediction/saved-1))))
            assert np.allclose(prediction,saved,rtol=1e-12,atol=1e-12)
            count+=len(saved)
    record=dict(utc=dt.datetime.now(dt.timezone.utc).isoformat(),reproduced_predictions=count,
                maximum_relative_difference=largest,test_measurements_read=False,
                input_hashes_verified=len(freeze['sha256']),source_hashes_verified=len(freeze['source_sha256']))
    (out/'freeze_verification.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record))


if __name__=='__main__':main()
