"""R10 report: retain unsuccessful outcomes and separate each task/model/config."""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
import r10_data as rd
import mode_a_models as mm
from r10_models import register_families
from scripts.task_model_breakdown import task

OUT=rd.OUT


def md(df):
    def fmt(v):
        if pd.isna(v):return 'n/a'
        return f'{v:.2f}' if isinstance(v,(float,np.floating)) else str(v)
    return '\n'.join(['| '+' | '.join(df.columns)+' |','| '+' | '.join(['---']*len(df.columns))+' |']+
                     ['| '+' | '.join(map(fmt,r))+' |' for r in df.itertuples(index=False,name=None)])


def summarize(points,keys):
    rows=[]
    for values,g in points.groupby(keys):
        if not isinstance(values,tuple):values=(values,)
        cfg=g.groupby(['base_model','config_key'])[['truth','prediction']].mean()
        err=100*(cfg.prediction/cfg.truth-1)
        row=dict(zip(keys,values))
        row.update(cells=g.cell_id.nunique(),architectures=g.base_model.nunique(),configurations=len(cfg),
                   median_abs_pct=err.abs().median(),p90_abs_pct=err.abs().quantile(.9),worst_abs_pct=err.abs().max(),
                   worst_under_pct=max(0.,-err.min()),worst_over_pct=max(0.,err.max()),
                   cell_worst_abs_pct=(100*(g.prediction/g.truth-1)).abs().max(),
                   cell_worst_under_pct=max(0.,-(100*(g.prediction/g.truth-1)).min()),
                   cell_coverage_pct=100*((g.truth>=g.lower)&(g.truth<=g.upper)).mean(),
                   upper_coverage_pct=100*(g.truth<=g.upper).mean(),
                   complete_architecture_upper_pct=100*(g.truth<=g.upper).groupby(g.base_model).all().mean(),
                   median_upper_slack_pct=100*(g.upper/g.truth-1).median(),
                   median_relative_halfwidth_pct=100*((g.upper-g.lower)/(2*g.prediction)).median())
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    register_families()
    development=pd.read_csv(OUT/'development_predictions.csv')
    held=pd.read_csv(OUT/'holdout_predictions.csv')
    points=pd.concat([development,held],ignore_index=True)
    points['task']=points.base_model.map(task)
    for name,keys in [('summary',['evaluation','method','target']),
                      ('task_summary',['evaluation','task','method','target']),
                      ('model_summary',['evaluation','task','base_model','method','target'])]:
        summarize(points,keys).to_csv(OUT/f'{name}.csv',index=False)
    configs=points.groupby(['evaluation','task','base_model','config_key','imgsz','cpu_mhz','method','target'])[
        ['truth','prediction','lower','upper']].mean().reset_index()
    configs['signed_error_pct']=100*(configs.prediction/configs.truth-1)
    audit=json.loads((OUT/'split_audit.json').read_text())
    fit_data=pd.read_csv(OUT/'development_observations.csv')
    fit_families=set(fit_data[fit_data.cell_id.isin(audit['fit_cells'])].base_model.map(mm.family_of))
    configs['architecture_family']=configs.base_model.map(mm.family_of)
    configs['family_seen_in_final_fit']=configs.architecture_family.isin(fit_families)
    configs.to_csv(OUT/'config_summary.csv',index=False)
    summary=pd.read_csv(OUT/'summary.csv')
    fresh=summary[summary.evaluation=='fresh_measurement_holdout']
    energy=fresh[fresh.target=='energy_mJ'].set_index('method')
    a,b=energy.loc['baseline'],energy.loc['candidate']
    latency=fresh[fresh.target=='latency_ms'].set_index('method')
    power=fresh[fresh.target=='mean_P_W'].set_index('method')
    development_energy=summary[(summary.evaluation=='development_architecture_cv')&
                               (summary.method=='candidate')&(summary.target=='energy_mJ')].iloc[0]
    direction='improved' if b.median_abs_pct<a.median_abs_pct else 'did not improve'
    tail='improved' if b.cell_worst_under_pct<a.cell_worst_under_pct else 'did not improve'
    compact=fresh[['method','target','median_abs_pct','p90_abs_pct','worst_abs_pct','cell_worst_abs_pct','cell_worst_under_pct']].rename(columns={
        'method':'Method','target':'Target','median_abs_pct':'Median APE (%)','p90_abs_pct':'P90 APE (%)',
        'worst_abs_pct':'Worst config APE (%)','cell_worst_abs_pct':'Worst cell APE (%)','cell_worst_under_pct':'Worst cell under (%)'})
    widths=fresh[fresh.target!='latency_ms'].copy()
    widths['width_or_peak_slack_pct']=np.where(widths.target=='peak_W_max_1ms',
        widths.median_upper_slack_pct,widths.median_relative_halfwidth_pct)
    widths=widths[['method','target','cell_coverage_pct','upper_coverage_pct',
        'complete_architecture_upper_pct','width_or_peak_slack_pct']].rename(columns={
        'method':'Method','target':'Target','cell_coverage_pct':'Two-sided cell coverage (%)',
        'upper_coverage_pct':'Upper cell coverage (%)','complete_architecture_upper_pct':'Complete-architecture upper coverage (%)',
        'width_or_peak_slack_pct':'Median half-width / peak slack (%)'})
    permodel=configs[(configs.evaluation=='fresh_measurement_holdout')&(configs.target=='energy_mJ')].pivot(
        index=['task','base_model','imgsz','cpu_mhz','truth'],columns='method',values=['prediction','signed_error_pct']).reset_index()
    permodel.columns=[' '.join(t).strip() if isinstance(t,tuple) else t for t in permodel.columns]
    permodel=permodel.rename(columns={'task':'Task','base_model':'Model','imgsz':'Input','cpu_mhz':'MHz','truth':'Observed mJ',
        'prediction baseline':'Baseline mJ','prediction candidate':'Candidate mJ',
        'signed_error_pct baseline':'Baseline error (%)','signed_error_pct candidate':'Candidate error (%)'})
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),constrained_layout=True)
    labels=['energy_mJ','mean_P_W']
    for ax,target in zip(axes,labels):
        g=configs[(configs.evaluation=='fresh_measurement_holdout')&(configs.target==target)]
        for method,color in [('baseline','#377eb8'),('candidate','#e6550d')]:
            errors=np.sort(g[g.method==method].signed_error_pct.abs())
            ax.step(errors,np.arange(1,len(errors)+1)/len(errors),where='post',label=method,color=color)
        ax.set(xlabel='Configuration absolute error (%)',ylabel='Fraction of configurations',
               title='Fresh measurement holdout: '+target,ylim=(0,1.03))
        ax.grid(alpha=.2);ax.legend()
    fig.savefig(OUT/'accuracy.png',dpi=180);plt.close(fig)
    freeze=json.loads((OUT/'model_freeze.json').read_text())
    choice=json.loads((OUT/'selection.json').read_text())
    data=pd.read_csv(OUT/'development_observations.csv')
    new=data[data.cell_id.str.startswith('r10_development_')]
    old=data[~data.cell_id.str.startswith('r10_development_')]
    keys=['base_model','imgsz','cpu_mhz','config_key']
    values=['energy_mJ','latency_ms','mean_P_W']
    paired=new.groupby(keys)[values].mean().join(old.groupby(keys)[values].mean(),rsuffix='_archived').reset_index()
    paired['collection_role']=np.where(paired.energy_mJ_archived.isna(),'previously missing configuration','cross-day repeat')
    for target in values:
        paired[target+'_change_pct']=100*(paired[target]/paired[target+'_archived']-1)
    paired.to_csv(OUT/'new_data_configuration_summary.csv',index=False)
    missing_count=int(paired.energy_mJ_archived.isna().sum())
    devsummary=summary[summary.evaluation=='development_architecture_cv'][[
        'method','target','median_abs_pct','p90_abs_pct','worst_abs_pct','worst_under_pct']].rename(columns={
        'method':'Method','target':'Target','median_abs_pct':'Median APE (%)','p90_abs_pct':'P90 APE (%)',
        'worst_abs_pct':'Worst APE (%)','worst_under_pct':'Worst under (%)'})
    design_notes=[]
    if (OUT/'design_coverage_summary.csv').exists():
        ranges=pd.read_csv(OUT/'design_coverage_summary.csv')
        design_notes=['## Structural extrapolation in the test design','',
            md(ranges[['base_model','imgsz','family_seen_in_fit','macs_relative_to_family_max',
                       'weights_relative_to_family_max']].rename(columns={'base_model':'Model','imgsz':'Input',
                'family_seen_in_fit':'Family in fit','macs_relative_to_family_max':'MACs / family maximum',
                'weights_relative_to_family_max':'Weights / family maximum'})),'',
            'Ratios above 1 indicate extrapolation beyond the proper-fit family maximum. DenseNet has no family '
            'reference in this fit. The full descriptor ranges are in design_descriptor_ranges.csv. These are '
            'descriptive flags, not calibrated novelty probabilities, and they do not alter the frozen forecasts. '
            'Complete coarse operator-class coverage does not imply that all tensor geometries or memory regimes '
            'have been observed.','']
    supplementary=[]
    if (OUT/'coverage_audit.json').exists():
        policy=json.loads((OUT/'coverage_audit.json').read_text())
        routed=pd.read_csv(OUT/'posthoc_coverage_summary.csv')
        routed=routed[routed.target.isin(['energy_mJ','latency_ms','mean_P_W'])][[
            'method','target','median_abs_pct','worst_abs_pct','worst_under_pct']].rename(columns={
                'method':'Development policy','target':'Target','median_abs_pct':'Median APE (%)',
                'worst_abs_pct':'Worst APE (%)','worst_under_pct':'Worst under (%)'})
        routed['Development policy']=routed['Development policy'].map({'baseline':'Matched baseline','candidate':'Exploratory coverage fallback'})
        supplementary=['## Exploratory operator coverage fallback','',
            'The development ViT regression has a structural explanation: outer fold 2 contains no attention-class '
            'training calls, because ViT-B16 is reserved for calibration and ViT-B32/L32 are held out together. '
            'The corresponding nonnegative operator coefficient is zero; novel attention work is therefore undercharged.','',
            'A separate post hoc rule uses the complete baseline prediction when any coarse operator class is absent '
            'from training. This requires no new fit or architecture-specific constants. It was designed after '
            'reviewing development errors and is exploratory; the primary frozen results above remain unchanged.','',
            md(routed),'',
            f'The final fit contains all operator classes, so the rule is inactive for all 20 frozen holdout rows '
            f'({policy["final_holdout_fallback_count"]} routed). Their original predictions and intervals are unchanged. '
            'The fresh cohort therefore does not independently validate the fallback branch. This coarse rule also '
            'does not detect every new kernel or tensor-shape regime. Selecting between separately calibrated '
            'pipelines does not automatically preserve coverage of their mixture; that needs additional assessment.','']
    lines=['# R10 operator feature fix and fresh measurement evaluation','',
        f'On the 20-run fresh measurement holdout, candidate median energy prediction error **{direction}** '
        f'({a.median_abs_pct:.2f}% baseline versus {b.median_abs_pct:.2f}% candidate). '
        f'Worst cell energy underprediction **{tail}** ({a.cell_worst_under_pct:.2f}% versus {b.cell_worst_under_pct:.2f}%). '
        f'The primary development evaluation still has a {development_energy.worst_abs_pct:.2f}% worst energy error. '
        'The coverage-fallback analysis is exploratory. These results do not establish general battery readiness. '
        'Every result below is retained; no candidate was retuned on these measurements.','',
        '**Decision: retain the baseline; do not promote the candidate.** Fresh energy interval coverage also '
        f'fell from {a.cell_coverage_pct:.0f}% to {b.cell_coverage_pct:.0f}%. '
        f'Runtime generalization is the main regression: median latency error rose from '
        f'{latency.loc["baseline","median_abs_pct"]:.2f}% to {latency.loc["candidate","median_abs_pct"]:.2f}%, while '
        f'mean-power error was {power.loc["baseline","median_abs_pct"]:.2f}% versus {power.loc["candidate","median_abs_pct"]:.2f}%. '
        'The class-coverage fallback is inactive on this test cohort and '
        'does not repair these fresh-test failures.','',
        'A next candidate should retain a generic compute/memory runtime anchor and use operator information for '
        'regularized corrections, with explicit checks for unsupported operations and geometry extrapolation. '
        'These 20 measurements are now observed; a future model may use them for development, but needs a new '
        'frozen evaluation before claiming an independent improvement.','',
        '## What changed','',
        'The measurement harness now preserves operator input shapes by grouping profiler averages by shape. '
        'A regression test verifies that different matrix geometries remain separate. The clean scored frames remain '
        'outside the profiled frame. The candidate adds structural operation classes, geometry, calls, movement and pooling '
        'features from NUC op graphs, with a regularized nonnegative runtime anchor, a static-feature runtime GP and a '
        'separate mean-power GP. Predicted energy equals predicted runtime times predicted mean power. '
        'NUC and Pi profiling times, measured counters and test labels are excluded from blind features.','',
        'Structural byte estimates cover explicitly represented top-level operators; backend packing and some TensorList '
        'traffic remain implicit. Peak input bytes are a working-set descriptor, not a measured live-memory maximum.','',
        'Torchvision classifiers execute random weights from their constructors, as in the earlier study; YOLO executes '
        'the recorded weight artifacts. This measures computation and power, not application prediction accuracy.','',
        '## Protocol and data','',
        f'The registered protocol preceded acquisition and fitting. Development has {len(data)} measured cells: '
        '307 archived cells plus 42 new diagnostic cells (two randomized rounds across seven model/input combinations '
        'and three clocks). The fresh measurement holdout has five architectures, ten configurations and 20 cells: '
        'ConvNeXt Base, DenseNet169, EfficientNet B4, SwinV2 Base and YOLOv8x. All use FP32, batch 1 and four threads.','',
        f'The development block fills {missing_count} previously missing configurations ({missing_count*2} cells); '
        f'the other {42-missing_count*2} cells are repeats on a new day. '
        'new_data_configuration_summary.csv lists all 21 conditions, identifies newly filled cells and compares each '
        'repeat condition with its archived energy, latency and power.','',
        'Development required 44 acquisition attempts for 42 accepted cells. Two alignment-QC failures passed '
        'the standard second attempt; thresholds were unchanged. All 20 holdout cells passed on their first attempt. '
        'File transfers and the final recheck matched all 820 raw-file SHA-256 entries.','',
        f'Final fitting used {freeze["fit_cells"]} cells from {freeze["fit_architectures"]} architectures; '
        f'{freeze["calibration_cells"]} cells from ten entire architectures were reserved for calibration. '
        'Historical DenseNet121 data were excluded from fitting and calibration, making DenseNet169 a family-unseen '
        'test for these final estimators. SwinV2 Base has earlier R8 exposure: its new measurements are held out '
        'from this fit, but it is not a never-before-seen study architecture. None of its old measurements entered R10 fitting.','',
        f'Inner architecture-grouped selection compared GP length scales 3 and 6, with fixed noise 0.1 and fixed '
        f'runtime regularization 0.1. It selected length {choice["final_length"]:.0f}. All scaling and residual '
        'normalization were fitted on proper training data. No calibration or holdout measurements selected parameters.','',
        'The baseline is the unchanged R9 fixed physical-plus-GP algorithm refitted on exactly the same R10 proper-fit '
        'partition. Its matched results differ from the archived full-data R9 scores. The baseline latency column is '
        'implied predicted energy / predicted power, not a separately trained latency estimator. Peak centers use the '
        'same unchanged R9 hierarchy in both pipelines.','',
        f'Predictions and intervals were frozen at {freeze["utc"]} before any holdout acquisition. '
        'The holdout scorer checks all frozen hashes and measurement times, creates an exclusive score marker and reads '
        'the held-out labels once. Split membership, selection scores, source/data hashes and all acquisition outcome records '
        'are retained.','',
        '## Fresh measurement point results','',md(compact),'',
        'APE is relative to observed values. Configuration metrics average repeated cells; cell-level maxima are retained '
        'in summary.csv. With only five held-out architectures, tail estimates remain limited.','',
        '![Fresh measurement error distributions](accuracy.png)','',
        '## Each held out energy configuration','',md(permodel),'',
        'Negative signed error means underprediction. The exact configuration, task/model summaries and separate '
        'runtime, power and peak results are in config_summary.csv, task_summary.csv and model_summary.csv.','',
        *design_notes,
        '## Uncertainty and battery sizing','',md(widths),'',
        'Non-peak intervals use symmetric log residuals with group-maximum split conformal calibration. With ten '
        'calibration architectures, the nominal 90% finite-sample rank uses the largest calibration group score. '
        'Peak bounds are one-sided, so their two-sided coverage is the upper coverage. The last column shows '
        'half-width relative to predicted energy/power for non-peak rows, and upper-bound excess relative to observed '
        'peak power for peak rows; these quantities are distinct. Both pipelines use the same calibration groups and construction. '
        'These calibration architectures are historical and were part of prior exploratory work: reserving them now '
        'prevents R10 fitting leakage, but does not make calibration fresh independent evidence. '
        'Architecture shift and temporal dependence also limit a simple exchangeability interpretation. Coverage here is '
        'empirical; no conditional or whole-family guarantee is asserted.','',
        'Targets are Monsoon-side supply energy and power, including the measurement path. '
        'These measurements cover individual inference configurations, not complete camera/radio/idle missions or '
        'usable battery/converter capacity. A lower median error alone does not establish battery readiness. Original '
        'R8 flags, frozen scores and separate user acceptance of LLM are unchanged.','',
        '## Retrospective development evaluation','',md(devsummary),'',
        'These five outer architecture folds exclude each test architecture from fitting and inner selection. '
        'The ten calibration architectures stay separate. The prior corpus informed feature design, so this table '
        'is development evidence. It must not be presented as an untouched independent test. '
        'R10 uses one fixed five-fold architecture partition; it does not repeat the earlier R9 multi-seed stability audit.','',
        *supplementary,
        '## Artifacts and reproducibility','',
        'protocol.json and host/manifests_r10 define the study. structural_manifest.json and graphs/ contain structural '
        'inputs; development_inputs.json and holdout_inputs.json record raw measurement hashes. split_audit.json, '
        'selection.json, model_freeze.json, frozen_predictions.csv, calibration.csv and models.joblib preserve the fit '
        'and freeze. development_predictions.csv and holdout_predictions.csv retain individual cell predictions. '
        'The two packaged datasets retain acquisition results and QC outcomes.','',
        'scripts/r10_verify_frozen.py replays all frozen predictions without reading test measurements. '
        'When using models.joblib in a new process, call r10_models.register_families() before prediction, as the '
        'frozen training entry point and replay utility do.','',
        'The predictor remains a research artifact. Harness deployment was used to collect measurements; no automatic '
        'production predictor or acceptance flag was enabled.','']
    (OUT/'report.md').write_text('\n'.join(lines))
    print(md(compact))


if __name__=='__main__':main()
