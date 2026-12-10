"""R10 development collection; no holdout labels are used by this generator."""
import argparse
import json
from pathlib import Path
import random

import matrix_v5 as m5
import matrix_v8 as m8

DEVELOPMENT = [
    ('googlenet', 'torchvision:googlenet', 224, 95.),
    ('yolo12n', 'yolo12n.pt', 320, 90.),
    ('yolo12n', 'yolo12n.pt', 640, 320.),
    ('maxvitt', 'torchvision:maxvit_t', 224, 460.),
    ('maxvitt', 'torchvision:maxvit_t', 288, 760.),
    ('convnextt', 'torchvision:convnext_tiny', 224, 220.),
    ('convnextt', 'torchvision:convnext_tiny', 320, 420.),
]
# Selection is specified before collecting/fitting. Existing R8 labels on
# swinv2b are excluded; it is a fresh measurement holdout, not a never-seen study model.
HOLDOUT = [
    ('convnextbase', 'torchvision:convnext_base', 224, 700.),
    ('densenet169', 'torchvision:densenet169', 224, 260.),
    ('effb4', 'torchvision:efficientnet_b4', 320, 400.),
    ('swinv2b', 'torchvision:swin_v2_b', 224, 1100.),
    ('yolov8x', 'yolov8x.pt', 640, 2200.),
]


def cells(group):
    units = DEVELOPMENT if group == 'development' else HOLDOUT
    clocks = (1500, 2000, 2400) if group == 'development' else (1500, 2400)
    rng = random.Random('r10:20261208:' + group)
    rows = []
    for repeat in range(2):
        order = [(unit, clock) for unit in units for clock in clocks]
        rng.shuffle(order)
        for (short, model, size, ms), clock in order:
            args = m8.args8(m8._cfg_of(model, size, clock), '', m8.frames8(ms, clock))
            cid = f'r10_{group}_{short}_{size}_t4_{clock}_r{repeat:02d}'
            row = m5._row(cid, 'r10_' + group, short, clock, repeat, args)
            row.update(timeout_s=1200, est_s=round(120 + ms * 2400 / clock * m8.frames8(ms, clock) / 1000, 1),
                       role=group, imgsz=size)
            rows.append(row)
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('group', choices=['development', 'holdout'])
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise SystemExit('Refusing to overwrite manifest')
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(''.join(json.dumps(r) + '\n' for r in cells(a.group)))
    print(f'{len(cells(a.group))} cells -> {a.out}')
