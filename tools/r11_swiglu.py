"""Isolated Pi SwiGLU timing; train and reserved test must be invoked separately."""
from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import json
import os
import platform
from pathlib import Path
import random
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import pinning


def snapshot():
    throttle = subprocess.check_output(['vcgencmd', 'get_throttled'], text=True).strip()
    return dict(throttle=int(throttle.split('=')[1], 16),
                clocks=[int(p.read_text()) / 1000 for p in sorted(Path('/sys/devices/system/cpu').glob('cpu[0-9]/cpufreq/scaling_cur_freq'))],
                temp=float(Path('/sys/class/thermal/thermal_zone0/temp').read_text()) / 1000,
                fan=pinning._read_fan())


def violations(s, clock):
    return ([f'throttle={s["throttle"]}'] if s['throttle'] else []) + ([f'clock={s["clocks"]}'] if len(s['clocks']) != 4 or any(abs(f-clock)>25 for f in s['clocks']) else []) + ([f'temp={s["temp"]}'] if s['temp']>=80 else []) + (['fan not full'] if s['fan'][0]<s['fan'][1] else [])


def main():
    import torch
    ap=argparse.ArgumentParser()
    ap.add_argument('--group', choices=['train','test'], required=True)
    ap.add_argument('--output', type=Path, required=True)
    a=ap.parse_args()
    if Path('/sys/class/net/wlan0/operstate').read_text().strip()!='down':
        raise RuntimeError('WiFi must be disabled before benchmark')
    protocol=ROOT/'analytics/reports/r11/protocol.json'
    p=json.loads(protocol.read_text())['swiglu']
    if a.output.exists():
        raise FileExistsError('Preserve attempts: output already exists')
    if a.group=='test':
        freeze=ROOT/'analytics/reports/r11/swiglu_freeze.json'
        f=json.loads(freeze.read_text())
        if f['protocol_sha256']!=hashlib.sha256(protocol.read_bytes()).hexdigest():
            raise ValueError('Protocol differs from prediction freeze')
        for key,name in [('prediction_sha256','swiglu_frozen_predictions.csv'),('model_sha256','swiglu_frozen_model.pkl')]:
            if f[key]!=hashlib.sha256((freeze.parent/name).read_bytes()).hexdigest():raise ValueError('Frozen prediction or model changed')
        if f['train_sha256']!=hashlib.sha256(a.output.with_name('train.jsonl').read_bytes()).hexdigest():raise ValueError('Training data changed')
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    rows=[]
    for stem in p[a.group]:
        c=json.loads((ROOT/'data/hf_configs'/f'{stem}.json').read_text())
        if c['hidden_act']!='silu': raise ValueError('Not SwiGLU')
        for tokens in p['tokens']:
            for clock in p['clocks_mhz']:
                for r in range(p['rounds']):
                    rows.append(dict(model=stem,hidden=c['hidden_size'],intermediate=c['intermediate_size'],tokens=tokens,clock_mhz=clock,round=r))
    # Randomize conditions within round/clock; clocks randomized within each round.
    rng=random.Random(p['seed'])
    ordered=[]
    for r in range(p['rounds']):
        clocks=p['clocks_mhz'].copy();rng.shuffle(clocks)
        for clock in clocks:
            part=[d for d in rows if d['round']==r and d['clock_mhz']==clock];rng.shuffle(part);ordered+=part
    a.output.parent.mkdir(parents=True,exist_ok=True)
    started=dt.datetime.now(dt.timezone.utc).isoformat()
    current_clock=None
    with torch.inference_mode(), a.output.open('x') as out:
        for index,d in enumerate(ordered):
            if d['clock_mhz']!=current_clock:
                pinning.apply_mode(d['clock_mhz'],'full','pinned');pinning.wait_fan_full();current_clock=d['clock_mhz']
                time.sleep(2)
            h,i,m=d['hidden'],d['intermediate'],d['tokens']
            g=torch.Generator().manual_seed(p['seed']+h+i)
            # Fixed initialized dense matrices. Allocate outside timed region.
            gate=torch.randn(i,h,generator=g)/h**.5
            up=torch.randn(i,h,generator=g)/h**.5
            down=torch.randn(h,i,generator=g)/i**.5
            x=torch.randn(m,h,generator=g)
            def block():
                return torch.nn.functional.linear(torch.nn.functional.silu(torch.nn.functional.linear(x,gate))*torch.nn.functional.linear(x,up),down)
            for _ in range(p['warmups']): block()
            before=snapshot();samples=[]
            if not violations(before,current_clock):
                while len(samples)<p['maximum_repeats']:
                    t=time.perf_counter_ns();y=block();samples.append((time.perf_counter_ns()-t)/1e6)
                    if len(samples)>=p['minimum_repeats'] and sum(samples)>=p['minimum_timed_seconds']*1000: break
                finite=bool(torch.isfinite(y).all())
            else: finite=False
            after=snapshot()
            errors=violations(before,current_clock)+violations(after,current_clock)
            if not finite: errors.append('nonfinite or skipped output')
            rec=dict(d,group=a.group,samples_ms=samples,before=before,after=after,refused=bool(errors),errors=errors,
                     started_utc=started,index=index,torch=torch.__version__,pid=os.getpid(),threads=4,dtype='float32',
                     protocol_sha256=hashlib.sha256(protocol.read_bytes()).hexdigest(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                     hostname=platform.node(),kernel=platform.release(),python=platform.python_version(),
                     git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
            if a.group=='test':rec['prediction_freeze_sha256']=hashlib.sha256(freeze.read_bytes()).hexdigest()
            out.write(json.dumps(rec)+'\n');out.flush();os.fsync(out.fileno())
            print(f'{index+1}/{len(ordered)} {d} refused={bool(errors)}',flush=True)
            del gate,up,down,x
            if errors: raise RuntimeError(str(errors))


if __name__=='__main__': main()
