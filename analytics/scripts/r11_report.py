"""Describe all frozen R11 results without model selection or refitting."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
import r11_study as study
OUT=study.OUT


def metrics(g):
    signed=100*(g.prediction.to_numpy(float)/g.truth.to_numpy(float)-1)
    return dict(n=len(g),MdAPE=float(np.median(np.abs(signed))),P90=float(np.quantile(np.abs(signed),.9)),
                worst_APE=float(np.max(np.abs(signed))),worst_under=float(max(0,-signed.min())),bias=float(signed.mean()))


def grouped(df,keys):
    rows=[]
    for values,g in df.groupby(keys,sort=True):
        if not isinstance(values,tuple):values=(values,)
        rows.append(dict(zip(keys,values))|metrics(g))
    return pd.DataFrame(rows)


def markdown(df,columns=None):
    df=df[columns] if columns else df
    fmt=lambda v:f'{v:.2f}' if isinstance(v,(float,np.floating)) else str(v)
    return '| '+' | '.join(df.columns)+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+'\n'.join('| '+' | '.join(fmt(v) for v in row)+' |' for row in df.itertuples(index=False,name=None))


def run():
    df=pd.read_csv(OUT/'development_predictions.csv')
    if len(df)!=369*4*5*3:raise ValueError('Expected every cell in three architecture seeds and one family sensitivity, five methods, three targets')
    df['task']=np.where(df.base_model.str.startswith('yolo'),'detection','classification')
    summary=grouped(df,['evaluation','seed','method','target']);summary.to_csv(OUT/'development_summary.csv',index=False)
    task=grouped(df,['evaluation','seed','task','method','target']);task.to_csv(OUT/'task_summary.csv',index=False)
    configs=df.groupby(['evaluation','seed','method','target','base_model','config_key','imgsz','cpu_mhz','task'],as_index=False).agg(truth=('truth','median'),prediction=('prediction','median'),cells=('cell_id','size'),fallback_share=('fallback_share','mean'))
    configs['signed_error_pct']=100*(configs.prediction/configs.truth-1);configs['APE']=configs.signed_error_pct.abs()
    configs.to_csv(OUT/'configuration_summary.csv',index=False)
    arch=grouped(configs,['evaluation','seed','method','target','task','base_model']);arch.to_csv(OUT/'model_summary.csv',index=False)
    confsum=grouped(configs,['evaluation','seed','method','target']);confsum.to_csv(OUT/'configuration_level_summary.csv',index=False)
    selected=df[df.target.isin(['energy_mJ','latency_ms']) & df.method.isin(['baseline','op_physics','op_trees'])].copy()
    selected['signed_error_pct']=100*(selected.prediction/selected.truth-1);selected['APE']=selected.signed_error_pct.abs()
    tails=selected.sort_values('APE',ascending=False).groupby(['evaluation','seed','method','target'],sort=True).head(10)
    tails.to_csv(OUT/'worst_cases.csv',index=False)
    op=pd.read_csv(OUT/'operation_predictions.csv')
    op_rows=[]
    for keys,g in op.groupby(['evaluation','seed','method','op_class']):
        op_rows.append(dict(zip(['evaluation','seed','method','op_class'],keys))|dict(profiles=g.profile_id.nunique(),architectures=g.base_model.nunique(),rows=int(g.rows.sum()),fallback_rows=int(g.fallback_rows.sum()),target_ms=g.time_ms.sum(),predicted_ms=g.prediction.sum(),normalized_abs_error_pct=100*g.abs_error.sum()/g.time_ms.sum(),signed_bias_pct=100*(g.prediction.sum()/g.time_ms.sum()-1)))
    op_summary=pd.DataFrame(op_rows);op_summary.to_csv(OUT/'operation_summary.csv',index=False)
    op_models=op.groupby(['evaluation','seed','method','base_model','op_class'],as_index=False)[['time_ms','prediction','abs_error','rows','fallback_rows']].sum()
    op_models['normalized_abs_error_pct']=100*op_models.abs_error/op_models.time_ms
    op_models.to_csv(OUT/'operation_by_model.csv',index=False)
    scale_rows=[]
    for path in sorted((OUT/'shards').glob('*.json')):
        job=json.loads(path.read_text())
        for method in job['scales']:
            for taskname,scale in method['scale'].items():
                scale_rows.append(dict(evaluation=job['evaluation'],seed=job['seed'],fold=job['fold'],method=method['method'],task=taskname,scale=scale))
    scale_table=pd.DataFrame(scale_rows);scale_table.to_csv(OUT/'calibration_scales.csv',index=False)
    fallback_rows=[]
    for key,g in configs[(configs.target=='energy_mJ')&configs.method.isin(['op_physics','op_trees'])].groupby(['evaluation','seed','method']):
        fallback_rows.append(dict(zip(['evaluation','seed','method'],key))|dict(configurations=len(g),fallback_configurations=int(g.fallback_share.gt(0).sum()),maximum_predicted_fallback_share=float(g.fallback_share.max())))
    fallback_summary=pd.DataFrame(fallback_rows);fallback_summary.to_csv(OUT/'fallback_summary.csv',index=False)
    raw=[]
    for group in ['train','test']:
        for line in (study.RAW/f'{group}.jsonl').read_text().splitlines():
            r=json.loads(line)
            raw.append(dict(group=group,model=r['model'],hidden=r['hidden'],intermediate=r['intermediate'],tokens=r['tokens'],clock_mhz=r['clock_mhz'],round=r['round'],median_ms=np.median(r['samples_ms']),samples=len(r['samples_ms']),sample_cv=np.std(r['samples_ms'])/np.mean(r['samples_ms']),temperature_max=max(r['before']['temp'],r['after']['temp']),refused=r['refused']))
    measurements=pd.DataFrame(raw);measurements.to_csv(OUT/'swiglu_measurement_summary.csv',index=False)
    sw=pd.read_csv(OUT/'swiglu_test_predictions.csv');swlong=[]
    for method in ['op_physics','op_trees']:
        x=sw[['base_model','hidden','intermediate','tokens','clock_mhz','round']].copy();x['truth']=sw.time_ms;x['prediction']=sw[method];x['method']=method
        swlong.append(x)
    swlong=pd.concat(swlong,ignore_index=True)
    swsum=grouped(swlong,['method']);swsum['limited_gate_pass']=(swsum.MdAPE<=10)&(swsum.P90<=20)&(swsum.worst_APE<=30)&(swsum.worst_under<=20)
    swsum.to_csv(OUT/'swiglu_test_summary.csv',index=False)
    swconfigs=swlong.groupby(['method','base_model','hidden','intermediate','tokens','clock_mhz'],as_index=False)[['truth','prediction']].median()
    swconfigs['APE']=100*np.abs(swconfigs.prediction/swconfigs.truth-1);swconfigs.to_csv(OUT/'swiglu_configuration_summary.csv',index=False)
    swmodels=grouped(swlong,['method','base_model']);swmodels.to_csv(OUT/'swiglu_model_summary.csv',index=False)
    support=pd.read_csv(OUT/'operation_support.csv')
    inv=pd.read_csv(OUT/'architecture_inventory.csv')
    manifest=json.loads((OUT/'development_manifest.json').read_text())
    # Static exportable figures; no smoothing or hidden failed cases.
    fig,axes=plt.subplots(1,3,figsize=(12,3.7))
    colors=['#333333','#2676bc','#cc682c']
    for ax,metric in zip(axes,['MdAPE','P90','worst_APE']):
        for i,method in enumerate(['baseline','op_physics','op_trees']):
            g=summary[(summary.evaluation=='architecture')&(summary.target=='energy_mJ')&(summary.method==method)]
            ax.scatter(np.full(len(g),i),g[metric],color=colors[i]);ax.plot([i-.15,i+.15],[g[metric].median()]*2,color=colors[i])
        ax.set(xticks=range(3),xticklabels=['Baseline','Op physics','Op trees'],ylabel='Energy error (%)',title=metric)
        ax.grid(axis='y',alpha=.2)
    fig.suptitle('Development architecture-held-out results; three fixed splits');fig.tight_layout();fig.savefig(OUT/'energy_accuracy.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(9,4))
    for ax,method in zip(axes,['op_physics','op_trees']):
        for model,g in swconfigs[swconfigs.method==method].groupby('base_model'):
            ax.scatter(g.truth,g.prediction,label=model)
        lo=swconfigs.truth.min()*.6;hi=max(swconfigs.truth.max(),swconfigs.prediction.max())*1.5
        ax.plot([lo,hi],[lo,hi],color='gray',lw=1);ax.set(xscale='log',yscale='log',xlabel='Observed block latency (ms)',ylabel='Frozen prediction (ms)',title=method);ax.legend(fontsize=7)
    fig.suptitle('Prospective isolated SwiGLU: two reserved geometries, 18 conditions');fig.tight_layout();fig.savefig(OUT/'swiglu_accuracy.png',dpi=180);plt.close(fig)
    cols=['evaluation','seed','method','MdAPE','P90','worst_APE','worst_under','bias']
    energy=summary[(summary.target=='energy_mJ')&summary.method.isin(['baseline','op_physics','op_trees'])]
    lat=summary[(summary.target=='latency_ms')&summary.method.isin(['baseline','op_physics','op_trees'])]
    rawsum=summary[(summary.target=='latency_ms')&summary.method.str.endswith('_raw')]
    clock_table=measurements.groupby(['group','model','hidden','intermediate']).agg(round_records=('median_ms','size'),max_temperature_C=('temperature_max','max')).reset_index()
    worst=tails[(tails.target=='energy_mJ')&(tails.evaluation=='architecture')&(tails.seed==20261208)].sort_values('APE',ascending=False).groupby('method').head(3)
    optics=op_summary[(op_summary.evaluation=='architecture')&(op_summary.seed==20261208)]
    task_first=task[(task.evaluation=='architecture')&(task.seed==20261208)&(task.target=='energy_mJ')&task.method.isin(['baseline','op_physics','op_trees'])]
    report=f'''# R11: operation-family regression experiment

Completed 2026-12-08. All planned acquisition, fixed-method fits, grouped development evaluation and prospective standalone scoring are complete. This is a research comparison; R9 remains the baseline and production acceptance flags are unchanged.

Operation grouping improved typical network energy accuracy: the nonlinear experts reached 4.57–5.71% median error across the three predetermined architecture splits, versus 7.14–8.53% for the baseline. Worst errors worsened to50.97–57.04%, versus22.71–25.64%. The family-held-out worst error reached67.64%. Therefore this candidate should not replace the baseline. The separate prospective SwiGLU tree model passed its limited block-latency criteria with5.37% median and11.53% worst error; it does not validate complete LLM energy prediction.

## What was tested

The model groups operations across networks, predicts each group's per-call latency from operation geometry and requested clock, multiplies by call count, and sums the costs. It then applies a task-specific geometric correction learned only from proper-training whole-network observations. This correction absorbs unmodeled preprocessing, postprocessing and dispatch/backend mismatch; it is not an independent overhead measurement. Energy is composed as predicted latency × independently predicted whole-network power. Operation energy was not measured.

| Method | Training targets | Regression | Prediction |
| --- | --- | --- | --- |
| Baseline | Proper-fit whole-network observations | Unchanged R9 fixed physical + residual GP, refit within each fold | Direct latency, power and energy regressors |
| op_physics | Individually labeled Pi operation timing proxies | Separate positive regularized physics regression per supported operation group | Sum per-call costs × calls + dispatch; training-only task scale; common R9 predicted power |
| op_trees | Same operation rows | Fixed 64-tree ExtraTrees log correction to each physics expert, leaf8, correction clipped to ×¼…×4 | Same composition and calibration |

The physics design includes per-call FLOPs, bytes, output-work proxy, dispatch work, clock-dependent and clock-independent terms. The tree features additionally include tensor dimensions, GEMM reduction length, kernel area, groups, arithmetic intensity and operation name. Metadata-only views have no byte-movement term in physics. TensorList cat bytes and opaque-operation geometry remain incomplete proxies. Fused attention is kept distinct from ordinary matrix multiplication. Features do not include measured CPU durations, profiled totals, architecture identity or held-out Pi timings.

Every group with fewer than 3 independent training architectures or 30 rows uses a shared positive physics fallback. It is flagged rather than omitted or given zero cost. Inference graphs come exclusively from NUC structural CSVs with timing columns discarded. Top-level aten selection excludes aten descendants of another aten event, avoiding parent/child double counting. The standalone SwiGLU expert predicts the entire composite block in its separate domain and is never added on top of its constituent GEMMs in a network graph.

## Data and scientific scope

- Whole-network development: 369 previously observed Monsoon cells, 148 configurations, 55 architectures; FP32, batch1, threads4. These include all R10 observations, whose labels were already known before R11. No R11 result on them is an independent prospective confirmation.
- Operation supervision: 14,787 rows (including88 synthetic dispatch rows) from 88 clean-timed/profiled Pi runs across 35 vision architectures. Each operation's inclusive duration is multiplied by its own profile's unprofiled/profiled ratio to define a normalized timing proxy; dispatch closes the total. This assumes profiler perturbation can be proportionally allocated. It does not establish isolated per-kernel physical time.
- The 20 architectures without operation labels are: {', '.join(manifest['no_profile_models'])}. They still contribute proper-fit whole-network task calibration and baseline training where allowed; they never manufacture operator labels.
- Evaluation: three predetermined five-fold architecture splits plus 14 leave-family-out checks. Every held-out architecture excludes every image size, clock, repeat, profile and whole-network observation from proper fit. R9 power, latency and energy models are all refit inside each fold. The family map is fixed in `development_manifest.json`; the broad mobile group includes multiple lightweight CNN lineages.
- No outer scores select hyperparameters or candidates. Architecture-balanced relative-error fitting limits long-network/repeat dominance. All methods, raw sums, failures and splits are retained. Six new leakage/accounting/fallback tests and existing dependency tests passed: 100 tests total.
- No new uncertainty interval or battery-sizing coverage claim is made. The independent evidence below concerns only isolated SwiGLU block latency, not whole-network energy or battery capacity.

## Operation coverage

{markdown(support,['op_class','rows','profiles','architectures','target_ms'])}

Rows and profiles are repeated measurements, not independent architectures. Attention and opaque operations have particularly weak support. See `architecture_inventory.csv` for every model, task, condition count and profile count; `shards/*.json` records support, calibration scales and proper-fit architecture identities for each fold.

## Whole-network energy errors (%)

{markdown(energy,cols)}

Each row scores all 369 cells in one complete split. `worst_under` is the largest percentage by which predicted energy falls below observed energy. `bias` is the mean signed percentage error,100×mean(predicted/observed−1). Cells have unequal repeats; `configuration_level_summary.csv` and `model_summary.csv` also report configuration- and architecture-level results. Raw sums without the task correction are retained in the full CSV.

![Energy error across fixed splits](energy_accuracy.png)

## Whole-network latency errors (%)

{markdown(lat,cols)}

Raw operation-sum latency before learned task calibration:

{markdown(rawsum,cols)}

Power is shared between the two candidates and the baseline comparison, so candidate energy changes are driven by latency composition. Baseline direct energy regression is separately retained; it need not equal its independently predicted latency × power. Mean power results are in `development_summary.csv`.

Task-level energy, first predetermined architecture split:

{markdown(task_first,['task','method','MdAPE','P90','worst_APE','worst_under','bias'])}

Worst energy cases, first predetermined architecture split (three retained per method):

{markdown(worst,['method','base_model','imgsz','cpu_mhz','truth','prediction','signed_error_pct'])}

The complete top-ten cell tails for every split/method/target are in `worst_cases.csv`, and every model/size/clock is in `configuration_summary.csv`. Median accuracy alone is insufficient evidence for battery sizing. Family-held-out tree energy P90 also worsens to19.13% versus17.31% for the baseline, despite its slightly better7.88% median versus8.16%.

Small ShuffleNetV2-x0.5 and MobileNetV3 have large overpredictions even with zero class-fallback share: supported operation categories alone do not ensure correct shape/backend transfer. In the first split's held-out operation proxies, ShuffleNet's summed dispatch prediction is21.44ms versus9.58ms observed across two profiles; MobileNetV3 dispatch is30.44ms versus19.18ms across four profiles. MobileNetV3 activation cost is10.46ms versus4.10ms. These diagnostics identify overhead and activation transfer as contributors rather than proving a single cause of the Monsoon energy error. No model was retuned after these diagnostics.

## Held-out operation prediction errors

The table below is the first predetermined architecture split (seed20261208); every seed and the family sensitivity remain in `operation_summary.csv`. These scores use the held-out Pi geometry only to match individual operation labels for scoring. Whole-network inference above uses NUC structure exclusively. Normalized absolute error is Σ|predicted−observed| / Σobserved, summed over the operation rows; it exposes substantial errors even if their total partly cancels during composition. Values can exceed100%.

{markdown(optics,['method','op_class','architectures','fallback_rows','normalized_abs_error_pct','signed_bias_pct'])}

The opaque-matmul shared fallback stays positive but underpredicts its class by99.96% in the first split. Positivity prevents zero-cost omission; it does not establish meaningful support or a conservative bound. Across all declared evaluations, the maximum predicted fallback share is{100*fallback_summary.maximum_predicted_fallback_share.max():.2f}%. This is a share of predicted cost and can understate the true unsupported workload when fallback itself underpredicts. `fallback_summary.csv` and the per-configuration table retain these flags; `operation_by_model.csv` shows every operation group separately for every profiled architecture.

## Fresh standalone SwiGLU measurement and test

The block is `down(SiLU(gate(x)) * up(x))`: three bias-free FP32 dense products, one SiLU and one multiply, executed exactly once each under CPU inference mode with four threads. Input and weight initialization are outside timing; intermediate/output allocation is inside timing. The block is warmed three times, then timed for 5–50 repeats until at least0.2s, with all sample durations retained. Random weights measure computation rather than pretrained-model semantic accuracy. All sampled endpoints had full fan, zero throttle bits, requested clocks within25MHz and temperature below80°C. There were {len(measurements)} records and {int(measurements.refused.sum())} refusals; maximum observed endpoint temperature was {measurements.temperature_max.max():.1f}°C.

{markdown(clock_table)}

Training had six independent geometries, 54 token/clock conditions and108 round records. Reserved testing had two independent geometries, 18 conditions and36 round records. Token counts were1/32/128; clocks1500/2000/2400MHz. SmolLM2-360M hidden960/intermediate2560 is within the training dimension ranges; Danube3-500M hidden1536/intermediate4096 extrapolates hidden dimension beyond the training maximum1152. These are geometry cases with overlapping model families, not a family-disjoint LLM test.

Both prediction artifacts were frozen in commit `1a9c213` before reserved test acquisition; raw test records bind the freeze hash. Exclusive scoring checks exact keys, source/protocol hashes, finite samples and recorded quality checks. The acquisition uses a separate target domain; these measurements are not pooled with the normalized vision operation labels. SwiGLU FLOP, byte and output features are analytic work proxies, not hardware-counter measurements.

{markdown(swsum)}

The preregistered limited gate requires MdAPE≤10%, P90≤20%, worst APE≤30% and worst underprediction≤20%, all on the pooled36 test records. Rounds are repeatability checks; two geometries do not establish reliable broad tail coverage. Per-reserved-model results:

{markdown(swmodels)}

![Frozen SwiGLU predictions against observations](swiglu_accuracy.png)

## Decision and next step

Do not replace the current baseline on this evidence. Operation grouping is a valid model construction, but success must include unseen-shape and unseen-family tails, not just an aggregate median. Use the complete tables to identify groups with missing geometries, backend differences and large residuals. A subsequent candidate would need more targeted shape/clock measurements and a newly reserved whole-network evaluation after its model is frozen. The present standalone test cannot be used again as untouched confirmation.

No production model, historical acceptance flag, R8/R9/R10 result or LLM override was changed. The independent 6.1 Sol adversarial review checked the raw scores, hashes, all29 split exclusions and acquisition/scoring barriers; it found no score-altering bug and agreed to retain the baseline. Details are in `adversarial_review.md`. The Pi has no remaining R11 job; it is idle at the last1500MHz pin with WiFi disabled. The continuous Monsoon recorder was left running.

## Reproduction and artifacts

The frozen fit driver is `python r11_study.py run --workers 3`, run from `analytics` with the existing analytics environment. It completed all29 fits but its final concatenation stopped on three expected empty operation-score shards for families with no Pi operator labels. `python scripts/r11_collect.py` verifies those expected absences and concatenates the completed predictions without fitting. This recovery is documented in `execution_notes.md`; the original frozen fitting source remains unchanged. Acquisition/freezing/scoring stages are deliberately distinct; the freeze refuses overwrites and scoring uses an exclusive marker. Preserve existing artifacts rather than rerunning into the frozen output paths. Reporting only: `python scripts/r11_report.py`.

- Source and protocol: `r11_models.py`, `r11_study.py`, `tools/r11_swiglu.py`, `protocol.json`, `protocol_clarifications.md`.
- Inputs, splits and source hashes: `development_manifest.json`, `development_source_freeze.json`, `swiglu_freeze.json`, `swiglu_score.json`.
- Full development predictions: `development_predictions.csv`, `operation_predictions.csv`, `shards/`.
- Tables: `development_summary.csv`, `configuration_level_summary.csv`, `task_summary.csv`, `model_summary.csv`, `configuration_summary.csv`, `operation_summary.csv`, `operation_by_model.csv`, `calibration_scales.csv`, `fallback_summary.csv`, `worst_cases.csv`, `operation_support.csv`, `architecture_inventory.csv`.
- Standalone data/provenance: raw `~/pi-power-data/r11-swiglu/train.jsonl` and `test.jsonl`; `swiglu_measurement_summary.csv`, `swiglu_frozen_predictions.csv`, `swiglu_test_predictions.csv`, `swiglu_configuration_summary.csv`, `swiglu_model_summary.csv`, `swiglu_test_summary.csv`.

The gated form follows [GLU Variants Improve Transformer (Shazeer,2020)](https://arxiv.org/abs/2002.05202). PyTorch documents that [profiler options can introduce overhead](https://docs.pytorch.org/docs/2.14/profiler.html), reinforcing the scope of the normalized timing targets used here.
'''
    (OUT/'report.md').write_text(report)
    hashes={str(path):study.digest(path) for path in [study.RAW/'train.jsonl',study.RAW/'test.jsonl',OUT/'swiglu_frozen_predictions.csv',OUT/'development_predictions.csv',OUT/'operation_predictions.csv']}
    (OUT/'result_hashes.json').write_text(json.dumps(hashes,indent=2)+'\n')
    print('Wrote R11 tables, figures and report',flush=True)
    print(energy[cols].to_string(index=False));print(swsum.to_string(index=False))


if __name__=='__main__':run()
