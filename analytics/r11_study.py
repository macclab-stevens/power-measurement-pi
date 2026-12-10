"""Bounded retrospective comparison and separate prospective SwiGLU experiment."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import datetime as dt
import hashlib
import json
from pathlib import Path
import pickle
import subprocess
import numpy as np
import pandas as pd
import mode_a_models as mm
import opdata
import optimization_full as baseline
import probabilistic as p
import r11_models as models

HERE=Path(__file__).resolve().parent
OUT=HERE/'reports/r11'
RAW=Path.home()/'pi-power-data/r11-swiglu'
PROFILE_ROOT=Path.home()/'pi-power-data/r7/timing/r6ops_d1'


def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_swiglu(path,group):
    protocol=json.loads((OUT/'protocol.json').read_text())['swiglu']
    expected=set()
    for stem in protocol[group]:
        conf=json.loads((HERE.parent/'data/hf_configs'/f'{stem}.json').read_text())
        for tokens in protocol['tokens']:
            for clock in protocol['clocks_mhz']:
                for r in range(protocol['rounds']):expected.add((stem,conf['hidden_size'],conf['intermediate_size'],tokens,clock,r))
    actual=[]
    for line in Path(path).read_text().splitlines():
        row=json.loads(line);actual.append(tuple(row[k] for k in ['model','hidden','intermediate','tokens','clock_mhz','round']))
        samples=np.asarray(row['samples_ms'],float)
        if row['refused'] or row['group']!=group or len(samples)<5 or not np.isfinite(samples).all() or (samples<=0).any():raise ValueError('Invalid SwiGLU timing record')
        if row['threads']!=4 or row['dtype']!='float32' or row['protocol_sha256']!=digest(OUT/'protocol.json'):raise ValueError('Wrong SwiGLU protocol')
        for endpoint in ['before','after']:
            s=row[endpoint]
            if s['throttle'] or s['temp']>=80 or len(s['clocks'])!=4 or any(abs(f-row['clock_mhz'])>25 for f in s['clocks']) or s['fan'][0]<s['fan'][1]:raise ValueError('Failed recorded quality check')
    if len(actual)!=len(set(actual)) or set(actual)!=expected:raise ValueError('Incomplete/duplicate SwiGLU design')


def taxonomy():
    mm.FAMILY.update(convnextbase='convnext',effb4='mobile',densenet169='densenet121',yolov8x='yolo')


def load():
    taxonomy()
    obs=pd.concat([pd.read_csv(HERE/'reports/r10/development_observations.csv'),pd.read_csv(HERE/'reports/r10/holdout_observations.csv')],ignore_index=True)
    if len(obs)!=369 or obs.base_model.nunique()!=55 or not obs.cell_id.is_unique: raise ValueError('Unexpected observed development catalogue')
    warnings=[]
    profiles=opdata.load_profiles(PROFILE_ROOT,warnings)
    pieces=[models.prepare(g) for _,g in profiles.groupby('profile_id',sort=True)]
    profiles=pd.concat(pieces,ignore_index=True)
    if profiles.base_model.nunique()!=35 or profiles.profile_id.nunique()!=88: raise ValueError('Unexpected profile catalogue')
    configs=p.collapse(obs)
    graphs=models.StructuralGraphs(HERE/'reports/r10/graphs')
    inference=graphs.assemble(configs)
    inference['config_key']=inference.request_id.map(configs.config_key.to_dict())
    return obs,configs,profiles,inference,warnings


def prepare():
    obs,configs,profiles,inference,warnings=load()
    protocol=json.loads((OUT/'protocol.json').read_text())
    arch=sorted(obs.base_model.unique());jobs=[]
    for seed in protocol['seeds']:
        shuffled=np.array(arch);np.random.default_rng(seed).shuffle(shuffled)
        for fold,test in enumerate(np.array_split(shuffled,protocol['architecture_folds'])):
            jobs.append(dict(evaluation='architecture',seed=seed,fold=fold,test_models=sorted(test.tolist())))
    families={a:mm.family_of(a) for a in arch}
    for fold,fam in enumerate(sorted(set(families.values()))):
        jobs.append(dict(evaluation='family',seed=0,fold=fold,test_models=[a for a in arch if families[a]==fam],held_family=fam))
    support=profiles.groupby('op_class').agg(rows=('name','size'),profiles=('profile_id','nunique'),architectures=('base_model','nunique'),target_ms=('time_ms','sum')).reset_index()
    support.to_csv(OUT/'operation_support.csv',index=False)
    rows=[]
    for a in arch:
        z=profiles[profiles.base_model.eq(a)]
        rows.append(dict(base_model=a,family=families[a],task='detection' if a.startswith('yolo') else 'classification',cells=int(obs.base_model.eq(a).sum()),configs=int(configs.base_model.eq(a).sum()),profiles=z.profile_id.nunique(),op_rows=len(z)))
    pd.DataFrame(rows).to_csv(OUT/'architecture_inventory.csv',index=False)
    inputs=[HERE/'reports/r10/development_observations.csv',HERE/'reports/r10/holdout_observations.csv']
    inputs+=sorted(PROFILE_ROOT.glob('*.json'))+sorted(PROFILE_ROOT.glob('*_ops.csv'))
    inputs+=sorted((HERE/'reports/r10/graphs').glob('*.csv'))
    manifest=dict(created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),families=families,jobs=jobs,
                  cells=len(obs),configs=len(configs),architectures=len(arch),profile_models=sorted(profiles.base_model.unique()),
                  no_profile_models=sorted(set(arch)-set(profiles.base_model)),warnings=warnings,
                  input_sha256={str(f):digest(f) for f in inputs},protocol_sha256=digest(OUT/'protocol.json'))
    (OUT/'development_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Prepared',len(jobs),'jobs;',len(profiles),'target rows;',len(inference),'structural query rows',flush=True)


def sum_predictions(experts,query,n):
    estimated=experts.predict(query)
    out={}
    for method in ('op_physics','op_trees'):
        x=pd.DataFrame(dict(request_id=query.request_id.to_numpy(),prediction=estimated[method],fallback=np.where(estimated['fallback'],estimated[method],0.)))
        sums=x.groupby('request_id').sum().reindex(range(n),fill_value=0)
        if (sums.prediction<=0).any(): raise ValueError('Missing structural query')
        out[method]=(sums.prediction.to_numpy(),(sums.fallback/sums.prediction).to_numpy())
    return out


def one_job(job):
    obs,configs,profiles,query,_=load()
    test_models=set(job['test_models'])
    fit=obs[~obs.base_model.isin(test_models)].copy()
    test=obs[obs.base_model.isin(test_models)].copy()
    opfit=profiles[~profiles.base_model.isin(test_models)].copy()
    assert set(opfit.base_model).isdisjoint(test_models)
    assert set(fit.base_model).isdisjoint(test_models)
    experts=models.OperationExperts().fit(opfit)
    sums=sum_predictions(experts,query,len(configs))
    power=baseline.fixed_model('mean_P_W',fit).predict(test)
    baselines={t:baseline.fixed_model(t,fit).predict(test) for t in ['latency_ms','energy_mJ']}
    baselines['mean_P_W']=power
    fitconfigs=p.collapse(fit)
    task=configs.base_model.str.startswith('yolo').map({True:'detection',False:'classification'})
    trainmask=~configs.base_model.isin(test_models)
    rows=[];scales=[]
    for method,(raw,fallback) in sums.items():
        # Whole-network supervision enters ONLY this proper-fit task calibration.
        mapping=pd.DataFrame(dict(base_model=configs.base_model,task=task,residual=np.log(configs.latency_ms.to_numpy(float)/raw)))
        byarch=mapping[trainmask].groupby(['task','base_model']).residual.mean()
        scale=byarch.groupby('task').mean().to_dict()
        global_scale=float(mapping[trainmask].groupby('base_model').residual.mean().mean())
        factor=np.exp([scale.get(t,global_scale) for t in task])
        scales.append(dict(method=method,scale={k:float(np.exp(v)) for k,v in scale.items()},fallback_scale=float(np.exp(global_scale))))
        table=pd.DataFrame(dict(config_key=configs.config_key,raw=raw,prediction=raw*factor,fallback_share=fallback))
        te=test.merge(table,on='config_key',validate='many_to_one')
        assert te.cell_id.tolist()==test.cell_id.tolist()
        for variant,lat in [(method,te.prediction.to_numpy(float)),(method+'_raw',te.raw.to_numpy(float))]:
            for target,pred in [('latency_ms',lat),('energy_mJ',lat*power),('mean_P_W',power)]:
                frame=te[['cell_id','base_model','config_key','imgsz','cpu_mhz','fallback_share']].copy()
                frame['method']=variant;frame['target']=target;frame['truth']=te[target].to_numpy(float);frame['prediction']=pred;rows.append(frame)
    for target,pred in baselines.items():
        frame=test[['cell_id','base_model','config_key','imgsz','cpu_mhz']].copy()
        frame['fallback_share']=0.;frame['method']='baseline';frame['target']=target;frame['truth']=test[target].to_numpy(float);frame['prediction']=pred;rows.append(frame)
    result=pd.concat(rows,ignore_index=True)
    for key in ['evaluation','seed','fold']: result[key]=job[key]
    # Per-operation errors use held-out profile labels ONLY for scoring, not inference.
    held=profiles[profiles.base_model.isin(test_models)].copy()
    op_rows=[]
    if len(held):
        ep=experts.predict(held)
        for method in ['op_physics','op_trees']:
            scored=held[['profile_id','base_model','op_class','time_ms']].copy()
            scored['prediction']=ep[method]
            scored['abs_error']=np.abs(scored.prediction-scored.time_ms)
            scored['fallback_rows']=ep['fallback'].astype(int)
            scored['rows']=1
            scored=scored.groupby(['profile_id','base_model','op_class']).sum().reset_index()
            scored['method']=method
            for key in ['evaluation','seed','fold']:scored[key]=job[key]
            op_rows.append(scored)
    info=dict(job,fit_models=sorted(fit.base_model.unique()),fit_profile_models=sorted(opfit.base_model.unique()),support=experts.support,scales=scales)
    return result,pd.concat(op_rows,ignore_index=True) if op_rows else pd.DataFrame(),info


def run(workers=3):
    manifest=json.loads((OUT/'development_manifest.json').read_text())
    if digest(OUT/'protocol.json')!=manifest['protocol_sha256']: raise ValueError('Protocol modified')
    for path,sha in manifest['input_sha256'].items():
        if digest(path)!=sha:raise ValueError(f'Input changed: {path}')
    sources=sorted(HERE.glob('*.py'))
    freeze=dict(started_utc=dt.datetime.now(dt.timezone.utc).isoformat(),git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=HERE,text=True).strip(),sources={str(f):digest(f) for f in sources})
    (OUT/'development_source_freeze.json').write_text(json.dumps(freeze,indent=2)+'\n')
    shard=OUT/'shards';shard.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending={pool.submit(one_job,job):job for job in manifest['jobs']}
        for future in as_completed(pending):
            job=pending[future];result,ops,info=future.result()
            name=f'{job["evaluation"]}_{job["seed"]}_{job["fold"]}'
            result.to_csv(shard/f'{name}.csv',index=False)
            ops.to_csv(shard/f'{name}_ops.csv',index=False)
            (shard/f'{name}.json').write_text(json.dumps(info,indent=2)+'\n')
            print(dt.datetime.now(dt.timezone.utc).isoformat(),name,'completed',flush=True)
    pd.concat([pd.read_csv(f) for f in sorted(shard.glob('*.csv')) if not f.stem.endswith('_ops')],ignore_index=True).to_csv(OUT/'development_predictions.csv',index=False)
    pd.concat([pd.read_csv(f) for f in sorted(shard.glob('*_ops.csv'))],ignore_index=True).to_csv(OUT/'operation_predictions.csv',index=False)


def swiglu_freeze():
    for name in ['swiglu_frozen_predictions.csv','swiglu_frozen_model.pkl','swiglu_freeze.json']:
        if (OUT/name).exists():raise FileExistsError('Immutable SwiGLU freeze already exists')
    validate_swiglu(RAW/'train.jsonl','train')
    train=models.swiglu_frame(RAW/'train.jsonl')
    protocol=json.loads((OUT/'protocol.json').read_text())['swiglu']
    if len(train)!=108 or set(train.base_model)!=set(protocol['train']):raise ValueError('Incomplete SwiGLU training')
    experts=models.OperationExperts().fit(train)
    # Geometry-only test construction. No reserved timing file is opened here.
    rows=[]
    for stem in protocol['test']:
        conf=json.loads((HERE.parent/'data/hf_configs'/f'{stem}.json').read_text())
        h,i=conf['hidden_size'],conf['intermediate_size']
        for m in protocol['tokens']:
            for clock in protocol['clocks_mhz']:
                for r in range(protocol['rounds']):
                    rows.append(dict(base_model=stem,name='swiglu',input_shapes=json.dumps([[m,h],[i,h]]),op_class='swiglu',calls=1.,flops=6*m*h*i+5*m*i,bytes=4*(3*h*i+m*h+3*m*i),clock_mhz=clock,hidden=h,intermediate=i,tokens=m,round=r))
    query=models.prepare(pd.DataFrame(rows));pred=experts.predict(query)
    for method in ['op_physics','op_trees']:query[method]=pred[method]
    query[['base_model','hidden','intermediate','tokens','clock_mhz','round','op_physics','op_trees']].to_csv(OUT/'swiglu_frozen_predictions.csv',index=False)
    with (OUT/'swiglu_frozen_model.pkl').open('wb') as out:pickle.dump(experts,out)
    manifest=dict(frozen_utc=dt.datetime.now(dt.timezone.utc).isoformat(),protocol_sha256=digest(OUT/'protocol.json'),
                  train_sha256=digest(RAW/'train.jsonl'),model_sha256=digest(OUT/'swiglu_frozen_model.pkl'),prediction_sha256=digest(OUT/'swiglu_frozen_predictions.csv'),
                  sources={str(f):digest(f) for f in sorted(HERE.glob('*.py'))+[HERE.parent/'tools/r11_swiglu.py',HERE.parent/'src/pinning.py']},support=experts.support)
    (OUT/'swiglu_freeze.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Frozen both methods before reserved test acquisition',flush=True)


def swiglu_score():
    freeze=json.loads((OUT/'swiglu_freeze.json').read_text())
    for key,path in [('protocol_sha256',OUT/'protocol.json'),('train_sha256',RAW/'train.jsonl'),('prediction_sha256',OUT/'swiglu_frozen_predictions.csv'),('model_sha256',OUT/'swiglu_frozen_model.pkl')]:
        if digest(path)!=freeze[key]:raise ValueError(f'Frozen input changed: {key}')
    score=OUT/'swiglu_score.json'
    with score.open('x') as out:json.dump(dict(started_utc=dt.datetime.now(dt.timezone.utc).isoformat(),test_sha256=digest(RAW/'test.jsonl')),out,indent=2)
    validate_swiglu(RAW/'test.jsonl','test')
    test=models.swiglu_frame(RAW/'test.jsonl')
    if len(test)!=36:raise ValueError('Incomplete reserved SwiGLU test')
    pred=pd.read_csv(OUT/'swiglu_frozen_predictions.csv')
    keys=['base_model','hidden','intermediate','tokens','clock_mhz','round']
    if test.duplicated(keys).any() or pred.duplicated(keys).any():raise ValueError('Duplicate test keys')
    if set(map(tuple,test[keys].to_numpy()))!=set(map(tuple,pred[keys].to_numpy())):raise ValueError('Reserved key set differs from frozen design')
    for line in (RAW/'test.jsonl').read_text().splitlines():
        row=json.loads(line);samples=np.asarray(row['samples_ms'],float)
        if len(samples)<5 or not np.isfinite(samples).all() or (samples<=0).any():raise ValueError('Invalid timing samples')
        if row['protocol_sha256']!=freeze['protocol_sha256'] or row['prediction_freeze_sha256']!=digest(OUT/'swiglu_freeze.json'):raise ValueError('Acquisition freeze identity mismatch')
        if row['script_sha256']!=freeze['sources'][str(HERE.parent/'tools/r11_swiglu.py')]:raise ValueError('Acquisition source changed')
    scored=test[keys+['time_ms']].merge(pred,on=keys,validate='one_to_one')
    if len(scored)!=36 or not np.isfinite(scored[['time_ms','op_physics','op_trees']].to_numpy(float)).all() or (scored[['time_ms','op_physics','op_trees']]<=0).any().any():raise ValueError('Invalid complete scored output')
    scored.to_csv(OUT/'swiglu_test_predictions.csv',index=False)
    print(scored.groupby('base_model')[['time_ms','op_physics','op_trees']].mean().to_string(),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['prepare','run','swiglu-freeze','swiglu-score']);ap.add_argument('--workers',type=int,default=3);a=ap.parse_args()
    if a.stage=='prepare':prepare()
    elif a.stage=='run':run(a.workers)
    elif a.stage=='swiglu-freeze':swiglu_freeze()
    else:swiglu_score()
