"""Mission profiles (run.py --mission PATH): a scripted list of phases measured between the usual baselines.

Profile (JSON; the analytics composer, analytics/mission.py, reads the same phases):
  {"name": "P1", "phases": [
     {"kind": "idle", "duration_s": 60},
     {"kind": "load", "model": "yolo11n.pt", "imgsz": 640},
     {"kind": "repeat", "times": 10, "phases": [
         {"kind": "infer", "model": "yolo11n.pt", "n_images": 20, "gap_s": 0.0},
         {"kind": "idle", "duration_s": 10}]}]}
kinds: idle{duration_s}, load{model, imgsz} (model as run.py's --model), infer{model, n_images, gap_s=0} (the model
must have been loaded by an earlier load phase) and repeat{times, phases} (nesting allowed). `expand` flattens the
repeats into items with an index `i` and the phase label `mission:<i>:<kind>` that run.py writes as the marker.

No torch import at module level: host/ tests and the matrix validate profiles with this file.
"""
from __future__ import annotations

import copy
import gc
import json
import math
import time

KINDS = ("idle", "load", "infer", "repeat")
CHUNK_S = 1.0           # idle sleeps in chunks this long, so the thermal watchdog is read between them


def _number(ph: dict, key: str, where: str, *, default=None, minimum: float = 0.0, integer: bool = False) -> float:
    v = ph.get(key, default)
    if v is None:
        raise ValueError(f"{where}: missing {key}")
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError(f"{where}: {key} must be a number, got {v!r}")
    if v < minimum:
        raise ValueError(f"{where}: {key} must be >= {minimum:g}, got {v!r}")
    if integer and v != int(v):
        raise ValueError(f"{where}: {key} must be an integer, got {v!r}")
    return v


def _check(phases, where: str, loaded: set) -> None:
    """Validate a phase list in execution order; `loaded` collects the models loaded so far."""
    if not isinstance(phases, list) or not phases:
        raise ValueError(f"{where}: empty phase list")
    for n, ph in enumerate(phases):
        here = f"{where}[{n}]"
        if not isinstance(ph, dict) or ph.get("kind") not in KINDS:
            raise ValueError(f"{here}: unknown kind {ph.get('kind') if isinstance(ph, dict) else ph!r} "
                             f"(valid: {list(KINDS)})")
        kind = ph["kind"]
        if kind == "idle":
            _number(ph, "duration_s", here)
        elif kind == "load":
            if not isinstance(ph.get("model"), str) or not ph["model"]:
                raise ValueError(f"{here}: load needs a model")
            _number(ph, "imgsz", here, minimum=1, integer=True)
            loaded.add(ph["model"])
        elif kind == "infer":
            if ph.get("model") not in loaded:
                raise ValueError(f"{here}: infer of {ph.get('model')!r}, which no earlier load phase loaded")
            _number(ph, "n_images", here, minimum=1, integer=True)
            _number(ph, "gap_s", here, default=0.0)
        else:
            _number(ph, "times", here, minimum=1, integer=True)
            _check(ph.get("phases"), f"{here}.phases", loaded)


def validate(profile: dict) -> None:
    """ValueError for an unknown kind, a negative or non-numeric value, an infer of a model not loaded before it, or an
    empty phase list (top level or inside a repeat)."""
    if not isinstance(profile, dict):
        raise ValueError("profile must be a dict")
    _check(profile.get("phases"), "phases", set())


def load_profile(path) -> dict:
    """Read and validate a profile file."""
    with open(path) as f:
        profile = json.load(f)
    validate(profile)
    return profile


def _flatten(phases: list[dict]):
    for ph in phases:
        if ph["kind"] == "repeat":
            for _ in range(int(ph["times"])):
                yield from _flatten(ph["phases"])
        else:
            yield copy.deepcopy(ph)


def expand(profile: dict) -> list[dict]:
    """Flat list of idle / load / infer items in execution order; each gets `i` (its index) and
    `label` = f"mission:{i}:{kind}"."""
    items = list(_flatten(profile["phases"]))
    for i, it in enumerate(items):
        it["i"] = i
        it["label"] = f"mission:{i}:{it['kind']}"
    return items


def run_mission(items, args, sampler, task_factory, held, check_thermal, phase, logger, prof=None,
                sleep=time.sleep, clock=time.monotonic) -> list[dict]:
    """Run the expanded items one after the other and return one record per item.

    Per item: `sampler.marker(label)`, `phase["name"] = label`, then
      idle   sleep duration_s in chunks of <= 1 s with check_thermal() between them;
      load   drop the held task of that model (del + gc.collect(), so the load is a real reload), build a new one with
             task_factory(model, args copy with the phase's imgsz), attach the step sink and make the cold first call
             (one image) inside the phase;
      infer  n_images x (check_thermal(), run_one("forward")), then, if gap_s > 0, an idle_between_requests step.
    `held` maps model -> task and is updated in place (the caller seeds it with the primary task and must not keep
    another reference to it). `prof` (optional) gets the label as its mode and the image number as its frame, so
    events.csv labels each image."""
    imgsz = {m: args.imgsz for m in held}
    records = []
    for it in items:
        task = None   # the previous item's reference must not keep a model that a load phase drops
        label, kind = it["label"], it["kind"]
        rec = {"i": it["i"], "label": label, "kind": kind, "model": it.get("model"), "imgsz": None,
               "n_images": it.get("n_images"), "gap_s": it.get("gap_s"), "duration_s": it.get("duration_s")}
        phase["name"] = label
        check_thermal()
        sampler.marker(label)
        if prof is not None:
            prof.set_mode(label)
            prof.set_frame(0)
        t0 = clock()
        if kind == "idle":
            end = t0 + float(it["duration_s"])
            while (left := end - clock()) > 0:
                sleep(min(CHUNK_S, left))
                check_thermal()
        elif kind == "load":
            model = it["model"]
            if model in held:
                del held[model]
                gc.collect()
            opt = copy.copy(args)
            opt.imgsz = int(it["imgsz"])
            t_load = clock()
            task = task_factory(model, opt)
            rec["load_s"] = round(clock() - t_load, 4)
            task.step = sampler.events.step
            held[model], imgsz[model] = task, opt.imgsz
            rec["imgsz"] = opt.imgsz
            t_first = clock()
            task.run_one("forward")
            rec["first_call_ms"] = round((clock() - t_first) * 1000.0, 3)
        else:
            task = held[it["model"]]
            rec["imgsz"] = imgsz[it["model"]]
            gap = float(it.get("gap_s") or 0.0)
            for k in range(int(it["n_images"])):
                check_thermal()
                if prof is not None:
                    prof.set_frame(k)
                task.run_one("forward")
                if gap > 0:
                    with task.step("idle_between_requests"):
                        sleep(gap)
        rec["wall_s"] = round(clock() - t0, 4)
        records.append(rec)
        logger.info(f"mission {label}: {rec['wall_s']:.2f} s")
    return records
