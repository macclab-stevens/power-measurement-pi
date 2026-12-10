"""Individually supervised operation experts; inference uses structure only."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.preprocessing import OneHotEncoder
import opdata

FLOOR = 1e-5  # ms per call, fixed before evaluation
STRUCTURE = ['name','input_shapes','op_class','calls','flops','bytes']


def prepare(frame):
    """Apply the SAME descriptor transform to one graph or one observed profile."""
    x=opdata.refine_ops(frame)
    # Keep fused attention distinct from ordinary GEMM, even with sparse support.
    x.loc[frame.op_class.eq('attention'),'op_class']='attention'
    if 'clock_mhz' not in x: raise ValueError('Requested clock required')
    x['calls']=np.where(x.op_class.eq('dispatch'),1.,x.calls)
    if (x.calls<=0).any(): raise ValueError('Operation calls must be positive')
    geom=[]
    for r in x.to_dict('records'):
        shapes=opdata.parse_json(r['input_shapes'])
        tensors=[s for s in shapes if isinstance(s,list) and s and all(isinstance(v,(int,float)) for v in s)]
        a=tensors[0] if tensors else []
        b=tensors[1] if len(tensors)>1 else []
        k=opdata.gemm_k(r['name'],r['input_shapes'])
        if r['name']=='swiglu' and a: k=float(a[-1])
        groups=a[1]/b[1] if r['op_class'].startswith('conv') and len(a)==4 and len(b)==4 and b[1]>0 else 1.
        kernel=b[-1]*b[-2] if r['op_class'].startswith('conv') and len(b)==4 else 1.
        geom.append([k,kernel,groups]+(a+[0]*6)[:6]+(b+[0]*6)[:6])
    g=np.asarray(geom,float)
    for i,n in enumerate(['k','kernel','groups']+[f'dim{i}' for i in range(12)]): x[n]=g[:,i]
    x['work']=np.where(x.op_class.eq('dispatch'),x.get('total_calls',pd.Series(1.,index=x.index)),1.)
    x['fpc']=x.flops/x.calls
    x['bpc']=x.bytes/x.calls
    x['output']=x.fpc/(2*np.maximum(x.k,1))
    x['ghz']=x.clock_mhz/1000
    return x


def physical(x):
    f=x.fpc.to_numpy(float)/1e9
    b=x.bpc.to_numpy(float)/1e6
    b=np.where(x.op_class.eq('memory_view'),0,b)
    o=x.output.to_numpy(float)/1e6
    c=x.work.to_numpy(float)
    ghz=x.ghz.to_numpy(float)
    return np.column_stack([f/ghz,f,b/ghz,b,o/ghz,o,c/ghz,c])


def geometry(x):
    cols=['fpc','bpc','output','k','kernel','groups','work']+[f'dim{i}' for i in range(12)]
    raw=x[cols].to_numpy(float)
    return np.column_stack([np.log1p(raw),np.log1p(x.fpc/np.maximum(x.bpc,1)),x.ghz,1/x.ghz])


class PositivePhysics:
    def fit(self,x,y):
        y=np.maximum(np.asarray(y,float),FLOOR)
        counts=x.groupby('base_model').base_model.transform('size').to_numpy(float)
        w=1/(y*np.sqrt(counts))
        design=physical(x)
        norms=np.maximum(np.linalg.norm(design*w[:,None],axis=0),1e-12)
        xx=design*w[:,None]/norms
        self.coef=nnls(np.vstack([xx,np.sqrt(.1)*np.eye(xx.shape[1])]),np.r_[y*w,np.zeros(xx.shape[1])],maxiter=20000)[0]/norms
        return self

    def predict(self,x):
        return np.maximum(physical(x)@self.coef,FLOOR)


class OperationExperts:
    def fit(self,prepared):
        x=prepared.copy()
        y=x.time_ms.to_numpy(float)/x.calls.to_numpy(float)
        self.shared=PositivePhysics().fit(x,y)
        self.experts={};self.support=[]
        for cls,g in x.groupby('op_class',sort=True):
            yy=g.time_ms.to_numpy(float)/g.calls.to_numpy(float)
            supported=g.base_model.nunique()>=3 and len(g)>=30
            self.support.append(dict(op_class=cls,rows=len(g),profiles=g.profile_id.nunique(),architectures=g.base_model.nunique(),expert=supported))
            if not supported: continue
            anchor=PositivePhysics().fit(g,yy)
            enc=OneHotEncoder(handle_unknown='ignore',sparse_output=False).fit(g[['name']])
            z=np.column_stack([geometry(g),enc.transform(g[['name']])])
            target=np.log(np.maximum(yy,FLOOR)/anchor.predict(g))
            weight=1/g.groupby('base_model').base_model.transform('size').to_numpy(float)
            trees=ExtraTreesRegressor(n_estimators=64,min_samples_leaf=8,max_features=1.,random_state=20261208,n_jobs=1).fit(z,target,sample_weight=weight)
            self.experts[cls]=(anchor,enc,trees)
        return self

    def predict(self,prepared):
        x=prepared
        cost=self.shared.predict(x)
        physics=cost.copy();trees=cost.copy();fallback=np.ones(len(x),bool)
        # Positional indexing avoids accidental row-label alignment across concatenations.
        for cls,(anchor,enc,tree) in self.experts.items():
            idx=np.flatnonzero(x.op_class.to_numpy()==cls)
            if not len(idx): continue
            g=x.iloc[idx]
            pred=anchor.predict(g)
            zz=np.column_stack([geometry(g),enc.transform(g[['name']])])
            correction=np.clip(tree.predict(zz),-np.log(4),np.log(4))
            physics[idx]=pred;trees[idx]=np.maximum(pred*np.exp(correction),FLOOR);fallback[idx]=False
        calls=x.calls.to_numpy(float)
        return {'op_physics':physics*calls,'op_trees':trees*calls,'fallback':fallback}


class StructuralGraphs:
    """NUC CSVs only. Explicitly discard every non-structural column on load."""
    def __init__(self,root):
        self.graphs={}
        for path in sorted(Path(root).glob('*.csv')):
            model,_,size=path.stem.rpartition('_')
            if not size.isdigit(): continue
            frame=opdata.load_op_graph(path)[STRUCTURE].copy()
            self.graphs[model,int(size)]=frame

    def assemble(self,requests):
        pieces=[]
        for index,r in enumerate(requests.to_dict('records')):
            frame=self.graphs[r['base_model'],int(r['imgsz'])].copy()
            calls=float(frame.calls.sum())
            dispatch=pd.DataFrame([dict(name='dispatch',input_shapes='',op_class='dispatch',calls=1.,flops=0.,bytes=0.)])
            frame=pd.concat([frame,dispatch],ignore_index=True)
            frame['clock_mhz']=float(r['cpu_mhz']);frame['total_calls']=calls
            frame['request_id']=index
            frame['base_model']=r['base_model']
            pieces.append(prepare(frame))
        return pd.concat(pieces,ignore_index=True)


def totals(experts,prepared,method):
    estimates=experts.predict(prepared)
    x=prepared[['request_id']].copy()
    x['prediction']=estimates[method]
    x['fallback_cost']=np.where(estimates['fallback'],estimates[method],0)
    sums=x.groupby('request_id').sum().sort_index()
    return sums.prediction.to_numpy(),(sums.fallback_cost/sums.prediction).to_numpy()


def swiglu_frame(path):
    """Separate isolated block domain: never pool these labels with vision proxies."""
    rows=[]
    for line in Path(path).read_text().splitlines():
        d=json.loads(line)
        if d['refused']: continue
        h,i,m=d['hidden'],d['intermediate'],d['tokens']
        rows.append(dict(base_model=d['model'],profile_id=f'{d["model"]}_{d["tokens"]}_{d["clock_mhz"]}_{d["round"]}',
                         name='swiglu',input_shapes=json.dumps([[m,h],[i,h]]),op_class='swiglu',calls=1.,
                         flops=6*m*h*i+5*m*i,bytes=4*(3*h*i+m*h+3*m*i),clock_mhz=d['clock_mhz'],
                         time_ms=float(np.median(d['samples_ms'])),hidden=h,intermediate=i,tokens=m,round=d['round']))
    return prepare(pd.DataFrame(rows))
