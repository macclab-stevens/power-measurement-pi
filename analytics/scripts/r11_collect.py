"""Recover final concatenation for folds with no operator scoring targets.

All fits/predictions are already complete. No models are run by this script.
The original frozen driver wrote empty, headerless per-op shards for the
families whose held-out architectures have no Pi operation labels.
"""
import json
from pathlib import Path
import pandas as pd

OUT=Path(__file__).resolve().parents[1]/'reports/r11'
manifest=json.loads((OUT/'development_manifest.json').read_text())
parts=[];ops=[];empty=[]
profile_models=set(manifest['profile_models'])
for job in manifest['jobs']:
    name=f'{job["evaluation"]}_{job["seed"]}_{job["fold"]}'
    pred=pd.read_csv(OUT/'shards'/f'{name}.csv')
    if set(pred.base_model)!=set(job['test_models']):raise ValueError('Wrong/missing held-out models')
    if pred.duplicated(['cell_id','method','target']).any():raise ValueError('Duplicate prediction')
    parts.append(pred)
    path=OUT/'shards'/f'{name}_ops.csv'
    if path.stat().st_size<=1:
        if profile_models & set(job['test_models']):raise ValueError('Unexpected missing op scoring labels')
        empty.append(name)
    else:ops.append(pd.read_csv(path))
combined=pd.concat(parts,ignore_index=True)
if len(combined)!=369*4*5*3:raise ValueError('Incomplete prediction matrix')
combined.to_csv(OUT/'development_predictions.csv',index=False)
pd.concat(ops,ignore_index=True).to_csv(OUT/'operation_predictions.csv',index=False)
(OUT/'execution_notes.md').write_text('# R11 execution notes\n\nAll 29 fits completed successfully. Final concatenation in the frozen driver stopped on headerless empty operation-score shards for families with no Pi operation labels. A separate collector verifies the expected absence against the pre-fit manifest and concatenates completed artifacts; it performs no fitting or prediction and changes no frozen source, parameters or scores.\n\nExpected empty operation-score shards: '+', '.join(empty)+'.\n')
print('Collected',len(parts),'completed jobs;',len(ops),'nonempty op scoring shards; expected empty',empty)
