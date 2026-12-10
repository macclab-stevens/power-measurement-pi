import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import r11_models as m
import r11_study as study


def training():
    rows=[]
    for arch in ['a','b','c']:
        for i in range(12):
            rows.append(dict(name='aten::relu',input_shapes='[[1,32,8,8]]',op_class='act',calls=2.,flops=4096.,bytes=8192.,clock_mhz=1500.+(i%3)*300,base_model=arch,profile_id=f'{arch}{i}',time_ms=.03+i*.001))
    return m.prepare(pd.DataFrame(rows))


def test_predictions_ignore_every_target_and_metadata_column():
    train=training();experts=m.OperationExperts().fit(train)
    pred=experts.predict(train)
    poison=train.copy()
    for name in ['time_ms','latency_ms','profiled_ms','raw_time_ms','overhead','cpu_time_ms','profiler_flops','base_model','profile_id']:
        poison[name]=1e100
    actual=experts.predict(poison)
    for key in pred:np.testing.assert_array_equal(actual[key],pred[key])


def test_unknown_featureless_operation_stays_positive_and_flagged():
    train=training();experts=m.OperationExperts().fit(train)
    q=train.iloc[:1].copy();q['name']='aten::unseen';q['op_class']='opaque';q[['flops','bytes']]=0.;q['input_shapes']=''
    q=m.prepare(q)
    actual=experts.predict(q)
    assert actual['fallback'].tolist()==[True]
    for key in ['op_physics','op_trees']:assert np.isfinite(actual[key]).all() and (actual[key]>0).all()


def test_nuc_loader_strips_timing_and_adds_single_dispatch(tmp_path):
    row=dict(name='aten::relu',input_shapes='[[1,32,8,8]]',input_dtypes='["float"]',concrete_inputs='',calls_per_frame=2.,cpu_time_ms_per_frame=12.,self_cpu_time_ms_per_frame=11.,flops_per_frame=0.)
    path=tmp_path/'a_224.csv';pd.DataFrame([row]).to_csv(path,index=False)
    req=pd.DataFrame([dict(base_model='a',imgsz=224,cpu_mhz=1500)])
    first=m.StructuralGraphs(tmp_path).assemble(req)
    row['cpu_time_ms_per_frame']=1e90;row['self_cpu_time_ms_per_frame']=1e80;row['flops_per_frame']=1e70
    pd.DataFrame([row]).to_csv(path,index=False)
    second=m.StructuralGraphs(tmp_path).assemble(req)
    pd.testing.assert_frame_equal(first,second)
    assert first.op_class.eq('dispatch').sum()==1
    assert not {'cpu_time_ms','profiler_flops','time_ms'} & set(first.columns)
    assert first.loc[first.op_class.eq('dispatch'),'work'].item()==2.


def test_sparse_attention_does_not_become_ordinary_gemm():
    q=training().iloc[:1].copy();q['op_class']='attention';q['name']='aten::_native_multi_head_attention'
    assert m.prepare(q).op_class.item()=='attention'


def test_frozen_manifest_excludes_entire_architectures_and_families():
    manifest=json.loads((study.OUT/'development_manifest.json').read_text())
    allmodels=set(manifest['families'])
    for job in manifest['jobs']:
        test=set(job['test_models']);fit=allmodels-test
        assert test and fit and test.isdisjoint(fit)
        if job['evaluation']=='family':
            assert {manifest['families'][a] for a in test}.isdisjoint({manifest['families'][a] for a in fit})
    for seed in [20261208,20261209,20261210]:
        tests=[a for j in manifest['jobs'] if j['seed']==seed for a in j['test_models']]
        assert len(tests)==len(set(tests))==len(allmodels)


def test_standalone_freeze_refuses_overwrite_before_fitting(tmp_path,monkeypatch):
    monkeypatch.setattr(study,'OUT',tmp_path)
    (tmp_path/'swiglu_freeze.json').write_text('{}')
    with pytest.raises(FileExistsError):study.swiglu_freeze()
