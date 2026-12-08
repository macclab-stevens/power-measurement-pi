"""Summarize measured v1 latency by workload/clock for the historical README table.

Uses Pi monotonic step timestamps, independently of Monsoon sampling/alignment.
Excludes iteration zero, matching the historical analytics frame convention.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
MODELS = {
    'resnet18': 'resnet18 inference (224 × 224)',
    'yolov8n': 'yolov8n inference (640 × 640)',
    'yolo11n': 'yolo11n inference (640 × 640)',
    'effb0': 'efficientnet_b0 inference (224 × 224)',
    'mbv3': 'mobilenet_v3_small inference (224 × 224)',
    'lm16': 'MiniGPT, sequence 16',
    'lm64': 'MiniGPT, sequence 64',
    'lm128': 'MiniGPT, sequence 128',
    'train_resnet18_sgd': 'resnet18 training (SGD)',
    'train_resnet18_adam': 'resnet18 training (Adam)',
    'train_mbv3_sgd': 'mobilenet_v3_small training (SGD)',
    'train_mbv3_adam': 'mobilenet_v3_small training (Adam)',
    'train_lm64_sgd': 'MiniGPT training (sequence 64, SGD)',
    'train_lm64_adam': 'MiniGPT training (sequence 64, Adam)',
}


def summarize(root, out):
    rows, sources, seen = [], {}, set()
    for cell in sorted(Path(root).iterdir()):
        match = re.fullmatch(r'(.+)_(1500|2000|2400)_r(\d+)', cell.name)
        if not cell.is_dir() or match is None or match[1] not in MODELS:
            continue
        key, clock, repeat = match[1], int(match[2]), int(match[3])
        expected_repeats = 10 if clock == 2400 else 3
        if repeat >= expected_repeats:
            raise ValueError(f'Unexpected repeat: {cell}')
        meta_path, events_path = cell/'run_meta.json', cell/'events.csv.gz'
        meta = json.loads(meta_path.read_text())
        if meta['cpu_mhz_pinned'] != clock or meta['threads'] != 4:
            raise ValueError(f'Clock/thread mismatch: {cell}')
        if meta['batch'] != (8 if key.startswith('train_') else 1):
            raise ValueError(f'Batch mismatch: {cell}')
        for source in [meta_path, events_path]:
            sources[str(source)] = hashlib.sha256(source.read_bytes()).hexdigest()
        events = pd.read_csv(events_path, usecols=['kind', 'mode', 'iter', 'name', 't_mono_ns'])
        for mode in meta['modes']:
            steps = events[events.kind.isin(['step_begin','step_end']) & events['mode'].eq(mode) & events['iter'].ge(1)].copy()
            pairs = steps.groupby(['iter','name','kind']).size().unstack('kind',fill_value=0)
            if not {'step_begin','step_end'} <= set(pairs) or not pairs.step_begin.eq(pairs.step_end).all():
                raise ValueError(f'Unpaired step events: {cell} {mode}')
            begin = steps[steps.kind.eq('step_begin')].groupby('iter').t_mono_ns.min()
            end = steps[steps.kind.eq('step_end')].groupby('iter').t_mono_ns.max()
            duration = (end - begin)/1e6
            if len(duration) != meta['frames_per_mode']-1 or not np.isfinite(duration).all() or not duration.gt(0).all():
                raise ValueError(f'Incomplete or invalid measured iterations: {cell} {mode}')
            label = MODELS[key] + (' prefill' if mode=='prefill' else ' decode' if mode=='decode' else '')
            rows.append(dict(cell_id=cell.name,workload_key=key,workload=label,mode=mode,cpu_mhz=clock,
                             repeat=repeat,batch=meta['batch'],imgsz=meta['imgsz'],seq_len=meta['seq_len'],
                             threads=meta['threads'],iterations=len(duration),mean_latency_ms=float(duration.mean())))
        seen.add((key,clock,repeat))
    expected={(k,f,r) for k in MODELS for f in [2400,2000,1500] for r in range(10 if f==2400 else 3)}
    if seen != expected:
        raise ValueError(f'Incomplete v1 matrix: missing {sorted(expected-seen)}, extra {sorted(seen-expected)}')
    cells = pd.DataFrame(rows)
    summary = cells.groupby(['workload_key','workload','mode','cpu_mhz'],as_index=False).agg(
        mean_latency_ms=('mean_latency_ms','mean'),sd_latency_ms=('mean_latency_ms','std'),
        repeats=('cell_id','size'),batch=('batch','first'),iterations_per_run=('iterations','first'))
    out.mkdir(parents=True,exist_ok=True)
    cells.to_csv(out/'v1_cell_latency.csv',index=False)
    summary.to_csv(out/'v1_latency_by_clock.csv',index=False)
    (out/'v1_latency_sources.json').write_text(json.dumps(dict(
        method='Mean over iterations>=1 of last step_end minus first step_begin using Pi t_mono_ns. Mean and sample SD of per-run means across repeated cells. No batch normalization.',
        cells=len(seen),cell_modes=len(cells),source_sha256=sources,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2)+'\n')
    table=['| Workload | 2400 MHz | 2000 MHz | 1500 MHz |','|---|---|---|---|',
           '| Idle baseline | N/A | N/A | N/A |']
    for key in MODELS:
        subset=summary[summary.workload_key.eq(key)]
        modes=['prefill','decode'] if key.startswith('lm') else ['train'] if key.startswith('train_') else ['forward']
        for mode in modes:
            group=subset[subset['mode'].eq(mode)]
            values=[]
            for clock in [2400,2000,1500]:
                row=group[group.cpu_mhz.eq(clock)].iloc[0]
                values.append(f'{row.mean_latency_ms:.2f} ± {row.sd_latency_ms:.2f}')
            table.append('| '+group.workload.iloc[0]+' | '+' | '.join(values)+' |')
    (out/'v1_latency_table.md').write_text('\n'.join(table)+'\n')
    print('\n'.join(table))
    print(f'Validated {len(seen)} cells, {len(cells)} cell/mode summaries, {len(sources)} source hashes.')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cells',type=Path,default=Path.home()/'pi-power-data/v1/cells')
    ap.add_argument('--output',type=Path,default=HERE/'reports/measurement_summary')
    args=ap.parse_args()
    summarize(args.cells,args.output)
