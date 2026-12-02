#!/usr/bin/env python3
"""Cell plan of the v5 collection: more training architectures, lockbox 4, and mission cells.

Why (`docs/review/`, R5): the per-image models are validated on missions (idle, model load, inference bursts, closed-loop
serving) as well as on single-model cells, and lockbox 4 tests families the training data has not seen.

Parts, each its own manifest (experiment.py run --manifest ...):
  train    five new torchvision models at 224 px, 1-2 clocks each (2 repeats)
  holdout  lockbox 4 (six never-collected models, 3 repeats) and three scripted missions (host/missions/P*.json,
           3 repeats, 2400 MHz); measured only after the R5 predictions are frozen, committed and tagged. One
           manifest; each round holds one repeat of every configuration, shuffled with a fixed seed.

Lockbox cells are the v4 cells (hooks off, perf counters, 10 serve requests, sysfs 10 Hz). A mission cell is the same
cell with `--frames 1`, no `--serve`, and `--mission host/missions/P<k>.json` (src/run.py runs the profile between
baseline_A and baseline_B; its primary --model is the profile's first loaded model). The mission files are read on the
Pi, so they must be committed and synced like src/.

Usage: uv run python matrix_v5.py {train,holdout} --out ../runs/v5/<part>.jsonl
"""
import argparse
import importlib.util
import json
import math
import random
from pathlib import Path

import matrix_v4 as m4

HERE = Path(__file__).resolve().parent
MISSION_DIR = "host/missions"       # relative to the repo root, where run.py is launched on the Pi
SEED = 20261201
REPEATS = {"train": 2, "holdout": 3}
# latency in ms (hooks off, 4 threads, ondemand governor at full load) probed on the Pi 2026-12-01, keyed by
# (torchvision name, imgsz); the v4 table is extended in place because m4.frames / m4.args_for read it
PROBED_MS = {("shufflenet_v2_x0_5", 224): 17.0, ("regnet_x_400mf", 224): 48.2, ("mnasnet1_0", 224): 58.1,
             ("shufflenet_v2_x1_5", 224): 37.8, ("regnet_y_800mf", 224): 77.8, ("densenet121", 224): 184.6,
             ("googlenet", 224): 88.8, ("squeezenet1_1", 224): 33.0, ("vit_l_32", 224): 929.4}
SHORT = {"shufflenet_v2_x0_5": "shufv2x05", "regnet_x_400mf": "regnetx400", "mnasnet1_0": "mnasnet10",
         "shufflenet_v2_x1_5": "shufv2x15", "regnet_y_800mf": "regnety800", "vit_l_32": "vitl32",
         "densenet121": "densenet121", "googlenet": "googlenet", "squeezenet1_1": "squeezenet11"}
m4.PROBED_MS.update(PROBED_MS)
m4.SHORT.update(SHORT)
PROBED_MS = m4.PROBED_MS
Cfg, model_key = m4.Cfg, m4.model_key
# not probed on the Pi: ~ hooks-off yolo11n at 640 px, 4 threads, 2400 MHz (only sizes a mission's timeout)
YOLO_MS = {"yolo11n.pt": 150.0}

TRAIN = [Cfg(f"tv:{m}", 224, mhz) for m, mhzs in (("shufflenet_v2_x0_5", (1500, 2400)), ("regnet_x_400mf", (1500, 2400)),
                                                  ("mnasnet1_0", (2000,)), ("shufflenet_v2_x1_0", (1500, 2400)),
                                                  ("vit_b_32", (1500, 2400))) for mhz in mhzs]
# Lockbox 4 (pre-registered here): never-collected models, one clock each. The family label says whether a model of
# the same family is in the training data (v3 / v4 / v5 train): seen = the held-out prediction interpolates a family
# member, unseen = it has to extrapolate to a new architecture.
#   shufv2x15   seen    ~ shufv2 / shufv2x05            @ 2000 MHz
#   regnety800  seen    ~ regnetx400 (same RegNet block family)       @ 1500
#   vitl32      seen    ~ vitb32 / vitb16 (same ViT family, larger)   @ 2400
#   densenet121 unseen  (dense concatenation blocks)    @ 2400
#   googlenet   unseen  (inception branches)            @ 2000
#   squeezenet11 unseen (fire modules)                  @ 1500
LOCKBOX4 = [Cfg("tv:shufflenet_v2_x1_5", 224, 2000), Cfg("tv:regnet_y_800mf", 224, 1500), Cfg("tv:vit_l_32", 224, 2400),
            Cfg("tv:densenet121", 224, 2400), Cfg("tv:googlenet", 224, 2000), Cfg("tv:squeezenet1_1", 224, 1500)]
MISSIONS = ("P1", "P2", "P3")
MISSION_MHZ = 2400
PARTS = ("train", "holdout")


def _load_src_mission():
    """src/mission_profile.py (profile loader), loaded by path."""
    spec = importlib.util.spec_from_file_location("src_mission", HERE.parent / "src" / "mission_profile.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


src_mission = _load_src_mission()


def profile_path(name: str) -> Path:
    return HERE / "missions" / f"{name}.json"


def _primary(items: list[dict]) -> Cfg:
    """The cell's own --model: the profile's first loaded model."""
    first = next(it for it in items if it["kind"] == "load")
    name = first["model"]
    if name.startswith("torchvision:"):
        return Cfg(f"tv:{name.split(':', 1)[1]}", int(first["imgsz"]), MISSION_MHZ)
    return Cfg(name.removesuffix(".pt"), int(first["imgsz"]), MISSION_MHZ)


def estimate_s(items: list[dict]) -> float:
    """Idle time + gaps + inference time (probed latency x images) of an expanded profile, in s."""
    imgsz, total = {}, 0.0
    for it in items:
        if it["kind"] == "idle":
            total += it["duration_s"]
        elif it["kind"] == "load":
            imgsz[it["model"]] = int(it["imgsz"])
        else:
            m = it["model"]
            ms = YOLO_MS[m] if m in YOLO_MS else PROBED_MS[(m.split(":", 1)[1], imgsz[m])]
            total += it["n_images"] * (ms / 1000.0 + it.get("gap_s", 0.0))
    return total


MISSION_TIMEOUT_FLOOR_S = 600   # run.py start-up, pinning and the fan wait come on top of the mission itself


def mission_timeout_s(items: list[dict]) -> int:
    """1.5 x (idle + gaps + inference + 60 s for load, warm-up, baselines and sync pulses), at least 600 s."""
    return max(MISSION_TIMEOUT_FLOOR_S, math.ceil(1.5 * (estimate_s(items) + 60.0)))


def mission_args(name: str) -> list[str]:
    """The v4 arguments of the profile's primary model, with one frame, no serve block and --mission."""
    items = src_mission.expand(src_mission.load_profile(profile_path(name)))
    a = list(m4.args_for(_primary(items)))
    for flag in ("--serve", "--serve-gap-ms"):
        i = a.index(flag)
        del a[i:i + 2]
    a[a.index("--frames") + 1] = "1"
    return a + ["--mission", f"{MISSION_DIR}/{name}.json"]


def _row(cell_id, family, key, mhz, repeat, args, **extra) -> dict:
    return {"cell_id": cell_id, "family": family, "model_key": key, "cpu_mhz": mhz, "repeat": repeat, "round": repeat,
            "holdout": None, "layer_hooks": "off", "args": args, **extra}


def cells(part: str, seed: int = SEED) -> list[dict]:
    """Manifest rows of one part: rounds of one repeat each, shuffled per round with `seed`."""
    rng = random.Random(f"{seed}:{part}")
    if part == "train":
        units = [("v5", c) for c in TRAIN]
    else:
        units = [("lockbox4", c) for c in LOCKBOX4] + [("mission", n) for n in MISSIONS]
    rows = []
    for r in range(REPEATS[part]):
        order = list(units)
        rng.shuffle(order)
        for family, u in order:
            if family == "mission":
                items = src_mission.expand(src_mission.load_profile(profile_path(u)))
                rows.append(_row(f"mission_{u}_{MISSION_MHZ}_r{r:02d}", family, f"mission_{u}", MISSION_MHZ, r,
                                 mission_args(u), timeout_s=mission_timeout_s(items)))
            else:
                rows.append(_row(m4.cell_id(u, r, family), family, model_key(u.model), u.mhz, r, m4.args_for(u)))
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
