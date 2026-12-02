#!/usr/bin/env python3
"""Cell plan of the v6 collection (R6, docs/review/2026-12-02-r6-plan.md): swap/idle training missions, lockbox 5, and
mission holdout 2.

Parts, each its own manifest (experiment.py run --manifest ...):
  train    mission T1 (host/missions/T1.json: twelve in-process model swaps, each followed by 10 images and 15 s idle,
           then 120 s idle) at 1500 / 2000 / 2400 MHz, 2 repeats: the training data of the swap-load and idle-decay models
  holdout  lockbox 5 (six never-collected models, 3 repeats) and missions Q1-Q3 (3 repeats); measured only after the
           R6 predictions are frozen, committed and tagged

Lockbox cells are the v4 cells; mission cells as in matrix_v5 (src/run.py --mission), here at a per-mission clock.

Usage: uv run python matrix_v6.py {train,holdout} --out ../runs/v6/<part>.jsonl
"""
import argparse
import json
import math
import random
from pathlib import Path

import matrix_v4 as m4
import matrix_v5 as m5

SEED = 20261202
REPEATS = {"train": 2, "holdout": 3}
# probed on the Pi 2026-12-02 (4 threads, hooks off, ondemand at full load), ms; yolov8l at 640 px
PROBED_MS = {("mnasnet0_5", 224): 30.6, ("squeezenet1_0", 224): 56.3, ("resnext50_32x4d", 224): 268.8,
             ("efficientnet_v2_s", 224): 201.0, ("swin_v2_t", 224): 245.8}
SHORT = {"mnasnet0_5": "mnasnet05", "squeezenet1_0": "squeezenet10", "resnext50_32x4d": "resnext50",
         "efficientnet_v2_s": "effv2s", "swin_v2_t": "swinv2t"}
m4.PROBED_MS.update(PROBED_MS)
m4.SHORT.update(SHORT)
Cfg = m4.Cfg
# rough 2400 MHz latencies of the YOLO models the missions load (only size a mission's timeout)
YOLO_MS = {"yolov8n.pt": 150.0, "yolo11n.pt": 150.0, "yolo11s.pt": 350.0, "yolov8m.pt": 900.0}

TRAIN_MISSIONS = [("T1", mhz) for mhz in (1500, 2000, 2400)]
# Lockbox 5 (pre-registered in docs/review/2026-12-02-r6-plan.md): never-collected models, one clock each.
#   yolov8l 640   ~ yolov8n/s/m, larger in MACs than any training model (tests the extrapolation guard)  @ 2000 MHz
#   mnasnet05     ~ mnasnet10                                   @ 2400
#   squeezenet10  ~ squeezenet11                                @ 2000
#   resnext50     ~ resnet50 (grouped convolutions are new)     @ 1500
#   effv2s        ~ effb0/1/2 (fused-MBConv is new)             @ 2400
#   swinv2t       ~ swint / swins                               @ 2000
LOCKBOX5 = [Cfg("yolov8l", 640, 2000), Cfg("tv:mnasnet0_5", 224, 2400), Cfg("tv:squeezenet1_0", 224, 2000),
            Cfg("tv:resnext50_32x4d", 224, 1500), Cfg("tv:efficientnet_v2_s", 224, 2400), Cfg("tv:swin_v2_t", 224, 2000)]
HOLDOUT_MISSIONS = [("Q1", 2400), ("Q2", 2400), ("Q3", 2000)]
PARTS = ("train", "holdout")
TIMEOUT_FLOOR_S = 900


def _items(name: str) -> list[dict]:
    return m5.src_mission.expand(m5.src_mission.load_profile(m5.profile_path(name)))


def estimate_s(items: list[dict], mhz: int) -> float:
    """Idle + gaps + inference time (2400 MHz latency scaled by 2400 / mhz) of an expanded profile, in s."""
    imgsz, total = {}, 0.0
    for it in items:
        if it["kind"] == "idle":
            total += it["duration_s"]
        elif it["kind"] == "load":
            imgsz[it["model"]] = int(it["imgsz"])
        else:
            m = it["model"]
            ms = YOLO_MS[m] if m in YOLO_MS else m4.PROBED_MS[(m.split(":", 1)[1], imgsz[m])]
            total += it["n_images"] * (ms * 2400.0 / mhz / 1000.0 + it.get("gap_s", 0.0))
    return total


def mission_timeout_s(items: list[dict], mhz: int) -> int:
    """1.5 x (estimate + 90 s for loads, warm-up, baselines and sync pulses), at least 900 s."""
    return max(TIMEOUT_FLOOR_S, math.ceil(1.5 * (estimate_s(items, mhz) + 90.0)))


def mission_args(name: str, mhz: int) -> list[str]:
    """matrix_v5.mission_args at clock `mhz`."""
    a = m5.mission_args(name)
    a[a.index("--cpu-mhz") + 1] = str(mhz)
    return a


def cells(part: str, seed: int = SEED) -> list[dict]:
    """Manifest rows of one part: rounds of one repeat each, shuffled per round with `seed`."""
    rng = random.Random(f"{seed}:{part}")
    units = ([("v6", m) for m in TRAIN_MISSIONS] if part == "train"
             else [("lockbox5", c) for c in LOCKBOX5] + [("mission2", m) for m in HOLDOUT_MISSIONS])
    rows = []
    for r in range(REPEATS[part]):
        order = list(units)
        rng.shuffle(order)
        for family, u in order:
            if family in ("v6", "mission2"):
                name, mhz = u
                rows.append(m5._row(f"{family}_{name}_{mhz}_r{r:02d}", family, f"mission_{name}", mhz, r,
                                    mission_args(name, mhz), timeout_s=mission_timeout_s(_items(name), mhz)))
            else:
                rows.append(m5._row(m4.cell_id(u, r, family), family, m4.model_key(u.model), u.mhz, r, m4.args_for(u)))
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("part", choices=PARTS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args(argv)
    rows = cells(a.part, a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(rows)} cells -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
