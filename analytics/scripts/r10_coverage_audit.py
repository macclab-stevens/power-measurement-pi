"""Post hoc development coverage audit; never reads held-out measurements."""
from pathlib import Path
import datetime as dt
import hashlib
import json
import sys

import pandas as pd

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
import r10_coverage
from scripts.r10_report import summarize

OUT=HERE/'reports/r10'


def main():
    if (OUT/'score_started.json').exists() or (OUT/'coverage_audit.json').exists():
        raise ValueError('This pre-results diagnostic audit is already recorded or test scoring has started')
    observations=pd.read_csv(OUT/'development_observations.csv')
    points=pd.read_csv(OUT/'development_predictions.csv')
    audit=json.loads((OUT/'split_audit.json').read_text())
    combined=[];coverage=[]
    for fold in audit['folds']:
        fit=observations[observations.cell_id.isin(fold['fit_cells'])]
        test=observations[observations.cell_id.isin(fold['test_cells'])]
        flags,reasons=r10_coverage.unsupported_classes(fit,test)
        reason_by_cell=dict(zip(test.cell_id,reasons))
        coverage.extend(dict(fold=fold['fold'],cell_id=cell,unsupported_classes=reason)
                        for cell,reason in reason_by_cell.items())
        subset=points[points.fold==fold['fold']].copy()
        reference=subset[subset.method=='baseline'].set_index(['cell_id','target'])
        for idx,row in subset[subset.method=='candidate'].iterrows():
            if reason_by_cell[row.cell_id]:
                base=reference.loc[(row.cell_id,row.target)]
                subset.loc[idx,['prediction','lower','upper']]=base[['prediction','lower','upper']].to_numpy()
        subset['evaluation']='posthoc_development_coverage_route'
        subset['unsupported_classes']=subset.cell_id.map(reason_by_cell)
        combined.append(subset)
    frame=pd.concat(combined,ignore_index=True)
    frame.to_csv(OUT/'posthoc_coverage_predictions.csv',index=False)
    summary=summarize(frame,['method','target'])
    summary.to_csv(OUT/'posthoc_coverage_summary.csv',index=False)
    pd.DataFrame(coverage).to_csv(OUT/'development_class_coverage.csv',index=False)
    final_fit=observations[observations.cell_id.isin(audit['fit_cells'])]
    design=pd.read_csv(OUT/'holdout_design.csv')
    assert design[['energy_mJ','latency_ms','mean_P_W','peak_W_max_1ms']].isna().all().all()
    flags,reasons=r10_coverage.unsupported_classes(final_fit,design)
    design[['cell_id','base_model','config_key']].assign(unsupported=flags,unsupported_classes=reasons).to_csv(
        OUT/'holdout_class_coverage.csv',index=False)
    # This study's final fit covers all classes; the frozen cohort predictions
    # remain exactly the original ones. No new test score is claimed here.
    assert not flags.any()
    record=dict(status='exploratory_development_only',utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                diagnosis='Fold2 attention class absent from fit; ViT-B32/L32 therefore lose an operator compute term',
                primary_frozen_sources_and_predictions_changed=False,holdout_targets_read=False,
                final_holdout_fallback_count=int(flags.sum()),
                calibration_caveat='Switching separately calibrated predictors does not guarantee conditional or mixture coverage',
                original_freeze_sha256=hashlib.sha256((OUT/'model_freeze.json').read_bytes()).hexdigest(),
                source_sha256={str(p.relative_to(HERE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [
                    HERE/'r10_coverage.py',Path(__file__)]})
    (OUT/'coverage_audit.json').write_text(json.dumps(record,indent=2)+'\n')
    print(summary[['method','target','median_abs_pct','worst_abs_pct','worst_under_pct']].to_string(index=False))


if __name__=='__main__':main()
