import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from operator_features import descriptors,attach,OP_FEATURES
from r10_models import Candidate
from r10_train import partition,calibrate


def conv(groups=1):
    return {'name':'aten::conv2d','input_shapes':json.dumps([[1,8,16,16],[16,8//groups,3,3],[],[],[],[],[]]),
            'input_dtypes':json.dumps(['float','float','','ScalarList','ScalarList','ScalarList','Scalar']),
            'concrete_inputs':json.dumps([None,None,None,[1,1],[1,1],[1,1],groups]),
            'calls_per_frame':1,'cpu_time_ms_per_frame':1}


def test_shape_features_ignore_all_timing_fields():
    a=conv();b=copy.deepcopy(a)
    b.update(cpu_time_ms_per_frame=1e9,self_cpu_time_ms_per_frame=-1e10,latency_ms=1e15,energy_mJ=1e20)
    assert descriptors([a])==descriptors([b])
    assert descriptors([a])['op_conv_kxk_flops']==2*16*16*16*8*9


def test_grouped_geometry_is_distinct():
    dense,dw=descriptors([conv()]),descriptors([conv(8)])
    assert dense['op_conv_kxk_calls']==1
    assert dw['op_conv_dw_calls']==1
    assert dw['op_conv_dw_flops']==dense['op_conv_kxk_flops']/8


def test_missing_graph_is_fatal():
    obs=pd.DataFrame({'base_model':['missing'],'imgsz':[224]})
    features=pd.DataFrame([dict(base_model='x',imgsz=224,**dict.fromkeys(OP_FEATURES,0.))])
    with pytest.raises(ValueError,match='Missing'):
        attach(obs,features)


def fixture():
    root=Path(__file__).resolve().parents[1]
    frame=pd.read_csv(root/'reports/r9/observations.csv').head(35).copy()
    rng=np.random.default_rng(7)
    for name in OP_FEATURES:
        frame[name]=rng.uniform(1,100,len(frame))
    return frame


def test_energy_is_product_and_predictions_ignore_test_labels():
    df=fixture();fit,test=df.iloc[:25],df.iloc[25:]
    model=Candidate(3.).fit(fit)
    original=model.predict(test)
    corrupt=test.copy()
    corrupt[['energy_mJ','latency_ms','mean_P_W','peak_W_max_1ms']]=1e30
    other=model.predict(corrupt)
    assert np.allclose(original['energy_mJ'],original['latency_ms']*original['mean_P_W'])
    for target in original:
        assert np.isfinite(original[target]).all() and (original[target]>0).all()
        assert np.array_equal(original[target],other[target])


def test_partition_excludes_complete_family_and_calibration_models():
    df=fixture();names=['densenet121']+[f'cal{i}' for i in range(10)]+['fit']
    df=df.iloc[:12].copy();df['base_model']=names
    fit,cal=partition(df,{'calibration_architectures':names[1:11]})
    assert set(fit.base_model)=={'fit'}
    assert set(cal.base_model)==set(names[1:11])


def test_finite_rank_uses_architecture_maximum(monkeypatch):
    import r10_train
    # Two observations per architecture; calibration count is groups, not cells.
    df=pd.DataFrame({'base_model':np.repeat([str(i) for i in range(10)],2)})
    for target in ['energy_mJ','latency_ms','mean_P_W','peak_W_max_1ms']:
        df[target]=np.tile([1.,2.],10)
    pred={t:np.ones(len(df)) for t in ['energy_mJ','latency_ms','mean_P_W','peak_W_max_1ms']}
    monkeypatch.setattr(r10_train,'predict',lambda m,d:{'baseline':pred,'candidate':pred})
    qs=calibrate({},df)
    assert (qs.groups==10).all() and (qs['rank']==10).all()
    assert np.allclose(qs.q,np.log(2.))


def test_frozen_input_drift_stops_before_any_test_read(tmp_path,monkeypatch):
    import r10_train
    (tmp_path/'frozen_predictions.csv').write_text('changed')
    (tmp_path/'model_freeze.json').write_text(json.dumps({'sha256':{'frozen_predictions.csv':'incorrect'},'source_sha256':{}}))
    monkeypatch.setattr(r10_train,'OUT',tmp_path)
    monkeypatch.setattr(r10_train.rd,'measured',lambda group:pytest.fail('Read held-out labels after input drift'))
    with pytest.raises(ValueError,match='Frozen input drift'):
        r10_train.score()
    assert not (tmp_path/'score_started.json').exists()


def test_report_keeps_cell_miss_when_configuration_mean_is_covered():
    from scripts.r10_report import summarize
    points=pd.DataFrame({'method':['candidate']*2,'target':['energy_mJ']*2,
        'base_model':['x']*2,'config_key':['x-config']*2,'cell_id':['a','b'],
        'truth':[10.,20.],'prediction':[14.,14.],'lower':[8.,8.],'upper':[16.,16.]})
    result=summarize(points,['method','target']).iloc[0]
    assert result.configurations==1 and result.cells==2
    assert result.worst_abs_pct==pytest.approx(100/15)
    assert result.cell_worst_abs_pct==pytest.approx(40)
    assert result.cell_worst_under_pct==pytest.approx(30)
    assert result.upper_coverage_pct==50
    assert result.complete_architecture_upper_pct==0


def test_inner_selection_weights_architectures_across_unequal_folds(monkeypatch):
    import r10_train
    names=['heavy']*20+['a','b','c','d']
    df=pd.DataFrame({'base_model':names,'config_key':[str(i) for i in range(24)],'energy_mJ':1.})
    class Stub:
        def __init__(self,length):self.length=length
        def fit(self,train):return self
        def predict(self,test):
            heavy=(test.base_model=='heavy').to_numpy()
            log_error=np.where(heavy,1.,0.) if self.length==3 else np.where(heavy,0.,.3)
            return {'energy_mJ':np.exp(log_error)}
    monkeypatch.setattr(r10_train,'Candidate',Stub)
    chosen,rows=r10_train.select(df)
    assert chosen==3.
    assert rows[0]['inner_risk']==pytest.approx(.2)
    assert rows[1]['inner_risk']==pytest.approx(.24)
