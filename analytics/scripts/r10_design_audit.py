"""Describe extrapolation in frozen query designs without test measurements."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
import json
import mode_a_models as mm
from r10_models import register_families
from operator_features import OP_FEATURES


def main():
    out=HERE/'reports/r10'
    register_families()
    audit=json.loads((out/'split_audit.json').read_text())
    data=pd.read_csv(out/'development_observations.csv')
    fit=data[data.cell_id.isin(audit['fit_cells'])].copy()
    query=pd.read_csv(out/'holdout_design.csv').drop_duplicates(['base_model','imgsz'])
    assert query[['energy_mJ','latency_ms','mean_P_W','peak_W_max_1ms']].isna().all().all()
    fit['family']=fit.base_model.map(mm.family_of)
    fields=['macs_total','weight_bytes','act_bytes','n_module_calls','depth']+OP_FEATURES
    rows=[];summary=[]
    for item in query.to_dict('records'):
        family=mm.family_of(item['base_model']);relatives=fit[fit.family==family]
        item_summary={'base_model':item['base_model'],'imgsz':item['imgsz'],'family':family,
                      'family_seen_in_fit':len(relatives)>0,
                      'macs_relative_to_family_max':item['macs_total']/relatives.macs_total.max() if len(relatives) else np.nan,
                      'weights_relative_to_family_max':item['weight_bytes']/relatives.weight_bytes.max() if len(relatives) else np.nan}
        for scope,reference in [('all_fit',fit),('same_family',relatives)]:
            outside=0
            for name in fields:
                value=float(item[name]);low=reference[name].min();high=reference[name].max()
                flag=bool(len(reference) and (value<low-1e-10 or value>high+1e-10))
                outside+=flag
                rows.append(dict(base_model=item['base_model'],imgsz=item['imgsz'],scope=scope,
                                 feature=name,value=value,fit_min=low,fit_max=high,outside_range=flag,
                                 reference_architectures=reference.base_model.nunique()))
            item_summary[scope+'_outside_descriptor_count']=outside if len(reference) else np.nan
        summary.append(item_summary)
    pd.DataFrame(rows).to_csv(out/'design_descriptor_ranges.csv',index=False)
    pd.DataFrame(summary).to_csv(out/'design_coverage_summary.csv',index=False)
    print(pd.DataFrame(summary).to_string(index=False))


if __name__=='__main__':main()
