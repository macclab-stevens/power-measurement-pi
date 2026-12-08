"""Bounded R10 fit/freeze and one-time fresh-measurement scoring."""
import argparse
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import subprocess

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

import optimization as opt
import optimization_full as full
import probabilistic as p
import r10_data as rd
from r10_models import Candidate, register_families

OUT = rd.OUT
TARGETS = ['energy_mJ', 'latency_ms', 'mean_P_W', 'peak_W_max_1ms']


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def log(msg):
    print(dt.datetime.now(dt.timezone.utc).isoformat(), msg, flush=True)


def risk(df, predictions):
    errors = pd.DataFrame({'model': df.base_model, 'config': df.config_key,
                           'error': np.abs(np.log(predictions / df.energy_mJ.to_numpy(float)))})
    return errors.groupby(['model','config']).error.mean().groupby('model').mean().mean()


def select(fit):
    rows = []
    splitter = GroupKFold(3)
    for length in (3., 6.):
        errors = []
        oof = np.full(len(fit), np.nan)
        for inner, (tr, va) in enumerate(splitter.split(fit, groups=fit.base_model)):
            train, validation = fit.iloc[tr], fit.iloc[va]
            assert not set(train.base_model) & set(validation.base_model)
            model = Candidate(length).fit(train)
            prediction = model.predict(validation)['energy_mJ']
            oof[va] = prediction
            errors.append(risk(validation, prediction))
        assert np.isfinite(oof).all()
        # Folds can contain unequal numbers of architectures. Aggregate all OOF
        # predictions before scoring so every architecture has equal weight.
        rows.append({'length': length, 'inner_risk': float(risk(fit, oof)),
                     'inner_fold_risks': list(map(float, errors))})
    chosen = min(rows, key=lambda r:(r['inner_risk'],r['length']))['length']
    return chosen, rows


def fit_models(fit, length):
    return {'candidate': Candidate(length).fit(fit),
            'baseline_energy': full.fixed_model('energy_mJ',fit),
            'baseline_power': full.fixed_model('mean_P_W',fit),
            'peak': full.fixed_model('peak_W_max_1ms',fit)}


def predict(models, df):
    candidate = models['candidate'].predict(df)
    energy, power = models['baseline_energy'].predict(df),models['baseline_power'].predict(df)
    baseline = dict(energy_mJ=energy, mean_P_W=power, latency_ms=energy/power)
    peak = models['peak'].predict(df)
    candidate['peak_W_max_1ms'] = baseline['peak_W_max_1ms'] = peak
    return {'baseline':baseline,'candidate':candidate}


def calibrate(models, calibration):
    predictions = predict(models,calibration)
    scores = []
    for method, estimates in predictions.items():
        for target in TARGETS:
            err = np.log(calibration[target].to_numpy(float)/estimates[target])
            value = err if target == 'peak_W_max_1ms' else np.abs(err)
            groups = pd.DataFrame({'model':calibration.base_model,'score':value}).groupby('model').score.max()
            n=len(groups);rank=math.ceil((n+1)*.9-1e-12)
            q=np.inf if rank>n else max(0.,float(np.sort(groups.to_numpy())[rank-1]))
            scores.append(dict(method=method,target=target,q=q,groups=n,rank=rank))
    return pd.DataFrame(scores)


def frame(df, estimates, qs, evaluation, fold=-1):
    output=[]
    cols=['cell_id','base_model','config_key','imgsz','cpu_mhz','session_day']
    for method, values in estimates.items():
        for target,prediction in values.items():
            row=df[cols].copy()
            row['evaluation'],row['fold'],row['method'],row['target']=evaluation,fold,method,target
            row['truth']=df[target].to_numpy(float)
            row['prediction']=prediction
            q=float(qs[(qs.method==method)&(qs.target==target)].q.iloc[0])
            row['lower']=0. if target=='peak_W_max_1ms' else prediction*np.exp(-q)
            row['upper']=prediction*np.exp(q)
            output.append(row)
    return pd.concat(output,ignore_index=True)


def partition(obs,protocol):
    # DenseNet is held out as a whole family, including historical DenseNet121.
    included=obs[~obs.base_model.str.startswith('densenet')].copy()
    cal=included[included.base_model.isin(protocol['calibration_architectures'])].copy()
    fit=included[~included.base_model.isin(protocol['calibration_architectures'])].copy()
    assert set(fit.base_model).isdisjoint(cal.base_model)
    assert cal.base_model.nunique()==10
    return fit.reset_index(drop=True),cal.reset_index(drop=True)


def train():
    if (OUT/'model_freeze.json').exists():
        raise ValueError('Model already frozen; do not refit after seeing holdout results')
    register_families()
    protocol=json.loads((OUT/'protocol.json').read_text())
    registered=subprocess.check_output(['git','show','df18f31:analytics/reports/r10/protocol.json'],cwd=rd.HERE)
    if registered!=(OUT/'protocol.json').read_bytes():
        raise ValueError('Protocol changed after collection registration')
    for name,sha in protocol['inputs_sha256'].items():
        if digest(rd.HERE/name)!=sha:
            raise ValueError('Registered input drift: '+name)
    source_names=['r10_models.py','r10_data.py','r10_train.py','operator_features.py']
    subprocess.run(['git','ls-files','--error-unmatch',*source_names],cwd=rd.HERE,check=True,stdout=subprocess.DEVNULL)
    subprocess.run(['git','diff','--exit-code','HEAD','--',*source_names],cwd=rd.HERE,check=True,stdout=subprocess.DEVNULL)
    obs=rd.development()
    fit,cal=partition(obs,protocol)
    audit=dict(fit_cells=fit.cell_id.tolist(),calibration_cells=cal.cell_id.tolist(),
               excluded_family_cells=obs[obs.base_model.str.startswith('densenet')].cell_id.tolist(),folds=[])
    points,selections=[],[]
    for fold,(tr,te) in enumerate(GroupKFold(5).split(fit,groups=fit.base_model)):
        train,test=fit.iloc[tr],fit.iloc[te]
        assert not set(train.base_model)&set(test.base_model)
        length,inner=select(train)
        models=fit_models(train,length)
        qs=calibrate(models,cal)
        points.append(frame(test,predict(models,test),qs,'development_architecture_cv',fold))
        audit['folds'].append(dict(fold=fold,fit_cells=train.cell_id.tolist(),test_cells=test.cell_id.tolist()))
        selections.append(dict(fold=fold,selected_length=length,candidates=inner))
        log(f'Development fold {fold+1}/5 complete')
    pd.concat(points,ignore_index=True).to_csv(OUT/'development_predictions.csv',index=False)
    length,inner=select(fit)
    models=fit_models(fit,length)
    qs=calibrate(models,cal)
    qs.to_csv(OUT/'calibration.csv',index=False)
    design=pd.read_csv(OUT/'holdout_design.csv')
    assert design[TARGETS].isna().all().all()
    assert set(design.base_model).isdisjoint(fit.base_model)&set(design.base_model).isdisjoint(cal.base_model)
    frozen=frame(design,predict(models,design),qs,'fresh_measurement_holdout')
    frozen=frozen.drop(columns='truth')
    frozen.to_csv(OUT/'frozen_predictions.csv',index=False)
    joblib.dump(models,OUT/'models.joblib',compress=3)
    (OUT/'split_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    (OUT/'selection.json').write_text(json.dumps(dict(outer=selections,final_length=length,final_candidates=inner),indent=2)+'\n')
    tracked=['protocol.json','operator_features.csv','holdout_static.csv','structural_manifest.json',
             'development_observations.csv','holdout_design.csv','models.joblib','frozen_predictions.csv',
             'calibration.csv','split_audit.json','selection.json']
    source=['r10_models.py','r10_data.py','r10_train.py','operator_features.py','optimization.py','optimization_full.py',
            'mode_a_models.py','probabilistic.py','tables.py','data.py','derive.py','peaks.py','opdata.py',
            '../src/run.py','../src/tasks.py','../host/experiment.py','../host/matrix_r10.py']
    freeze=dict(status='frozen_before_holdout_collection',utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                code_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=rd.HERE,text=True).strip(),
                fit_cells=len(fit),fit_architectures=fit.base_model.nunique(),calibration_cells=len(cal),
                calibration_architectures=cal.base_model.nunique(),selected_length=length,
                sha256={name:digest(OUT/name) for name in tracked},
                source_sha256={name:digest(rd.HERE/name) for name in source},
                latency_baseline_definition='Implied energy prediction divided by independent power prediction',
                historical_scores='Development results; previously observed corpus informs feature design')
    (OUT/'model_freeze.json').write_text(json.dumps(freeze,indent=2)+'\n')
    log('R10 candidate and predictions frozen; holdout collection may now start')


def score():
    freeze=json.loads((OUT/'model_freeze.json').read_text())
    for name,sha in freeze['sha256'].items():
        if digest(OUT/name)!=sha:raise ValueError('Frozen input drift: '+name)
    for name,sha in freeze['source_sha256'].items():
        if digest(rd.HERE/name)!=sha:raise ValueError('Frozen source drift: '+name)
    # Exclusive marker precedes reading any fresh labels.
    with (OUT/'score_started.json').open('x') as f:
        json.dump(dict(utc=dt.datetime.now(dt.timezone.utc).isoformat(),freeze_sha256=digest(OUT/'model_freeze.json')),f)
    obs=rd.measured('holdout')
    assert len(obs)==20 and obs.cell_id.nunique()==20
    measured_time=pd.to_datetime(obs.started_ns,unit='ns',utc=True)
    assert measured_time.min()>pd.Timestamp(freeze['utc'])
    obs.to_csv(OUT/'holdout_observations.csv',index=False)
    frozen=pd.read_csv(OUT/'frozen_predictions.csv')
    long=obs.melt(id_vars=['cell_id'],value_vars=TARGETS,var_name='target',value_name='truth')
    scored=frozen.merge(long,on=['cell_id','target'],validate='many_to_one')
    assert scored.truth.notna().all()
    scored['session_day']=scored.cell_id.map(obs.set_index('cell_id').session_day)
    scored['signed_error_pct']=100*(scored.prediction/scored.truth-1)
    scored['covered']=(scored.truth>=scored.lower)&(scored.truth<=scored.upper)
    scored['upper_covered']=scored.truth<=scored.upper
    scored.to_csv(OUT/'holdout_predictions.csv',index=False)
    (OUT/'score_complete.json').write_text(json.dumps(dict(status='complete',utc=dt.datetime.now(dt.timezone.utc).isoformat(),cells=20),indent=2)+'\n')
    log('Fresh holdout scored once; no refitting or automatic acceptance change')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['train','score']);args=parser.parse_args()
    train() if args.action=='train' else score()
