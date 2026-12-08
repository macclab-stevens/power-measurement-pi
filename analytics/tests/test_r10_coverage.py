import numpy as np
import pandas as pd

from operator_features import CLASSES
from r10_coverage import route,unsupported_classes


def test_unseen_work_uses_baseline_and_does_not_mutate_original():
    fit=pd.DataFrame({f'op_{name}_calls':[0 if name=='attention' else 1] for name in CLASSES})
    query=pd.concat([fit,fit],ignore_index=True)
    query.loc[1,'op_attention_calls']=2
    values={'baseline':{'energy_mJ':np.array([10.,10.]),'latency_ms':np.array([5.,5.]),'mean_P_W':np.array([2.,2.])},
            'candidate':{'energy_mJ':np.array([6.,6.]),'latency_ms':np.array([3.,3.]),'mean_P_W':np.array([2.,2.])}}
    output,flags,reasons=route(fit,query,values)
    assert flags.tolist()==[False,True] and reasons==['','attention']
    assert output['candidate']['energy_mJ'].tolist()==[6.,10.]
    assert values['candidate']['energy_mJ'].tolist()==[6.,6.]
    assert np.array_equal(output['candidate']['energy_mJ'],output['candidate']['latency_ms']*output['candidate']['mean_P_W'])
    query['energy_mJ']=[1e20,1e-20]
    assert np.array_equal(unsupported_classes(fit,query)[0],flags)


def test_covered_classes_preserve_frozen_point_predictions():
    fit=pd.DataFrame({f'op_{name}_calls':[1] for name in CLASSES})
    query=fit.copy()
    values={'baseline':{'energy_mJ':np.array([9.])},'candidate':{'energy_mJ':np.array([7.])}}
    output,flags,_=route(fit,query,values)
    assert not flags.any()
    assert np.array_equal(output['candidate']['energy_mJ'],values['candidate']['energy_mJ'])
