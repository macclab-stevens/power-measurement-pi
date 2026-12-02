"""Synthetic mission cells (a run_meta.json with the run-time profile and a power trace whose phase labels follow it) for the
R6 swap / idle-decay model and lockbox-5 tests."""
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from conftest import make_cell

DT = 0.01
# run-time profile: idle 30 s, swap to yolo11n and 5 images, idle 60 s, swap to resnet50 and 5 images, idle 3 s (too short to fit)
PROFILE = {"name": "S", "phases": [
    {"kind": "idle", "duration_s": 30}, {"kind": "load", "model": "yolo11n.pt", "imgsz": 640},
    {"kind": "infer", "model": "yolo11n.pt", "n_images": 5, "gap_s": 0.0}, {"kind": "idle", "duration_s": 60},
    {"kind": "load", "model": "torchvision:resnet50", "imgsz": 224}, {"kind": "infer", "model": "torchvision:resnet50", "n_images": 5},
    {"kind": "idle", "duration_s": 3}]}
PARAMS = {("yolo11n", 640): 2.6e6, ("resnet50", 224): 25.5e6}


def mission_cell(root, source, cell_id, cpu_mhz=2400, p0=4.0, r=0.9, tau=20.0, swap_W=(6.0, 9.0), swap_s=(0.5, 1.0), infer_W=7.0,
                 name="S", t0=1_000, passes=True):
    """Write one mission cell under root/<source>/cells; idle power p0 [r + (1 - r) exp(-t / tau)], swap phases of `swap_W` watts for
    `swap_s` seconds, infer phases of 0.5 s at `infer_W`. Returns the cell directory."""
    meta = {"model": "yolo11n.pt", "variant": "yolo11n", "imgsz": 640, "cpu_mhz_pinned": cpu_mhz, "t0_real_ns": t0, "layer_hooks": "off",
            "mission": {"name": name, "profile": {**PROFILE, "name": name}}}
    cell = make_cell(root, source, cell_id, meta, alignment={"pass": passes}, index={"cpu_mhz": cpu_mhz, "family": "mission"})
    labels, power = [], []

    def add(label, secs, p):
        n = int(round(secs / DT))
        labels.extend([label] * n)
        power.extend(np.atleast_1d(p) if np.ndim(p) else [p] * n)

    def idle(label, secs):
        t = (np.arange(int(round(secs / DT))) + 0.5) * DT
        add(label, secs, p0 * (r + (1 - r) * np.exp(-t / tau)))
    add("sync:start", 1.0, 5.0)
    add("baseline_A", 2.0, p0)
    idle("mission:0:idle", 30)
    add("mission:1:load", swap_s[0], swap_W[0])
    add("mission:2:infer", 0.5, infer_W)
    idle("mission:3:idle", 60)
    add("mission:4:load", swap_s[1], swap_W[1])
    add("mission:5:infer", 0.5, infer_W)
    idle("mission:6:idle", 3)
    add("sync:end", 1.0, 5.0)
    pq.write_table(pa.table({"t_s": np.arange(len(labels)) * DT, "P_W": np.asarray(power, float),
                             "phase": pa.array(labels, type=pa.string())}), cell / "power_trace.parquet")
    return cell
