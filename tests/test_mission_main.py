# tests/test_mission_main.py -- run.main() end to end with a fake sampler, pinning, sysfs and task:
# a mission cell writes run_meta["mission"] and skips the measured loop, the serve block and the op-table check;
# a normal cell's run_meta keys are unchanged.
import json
import os
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import pytest
import torch
import torch.nn as nn

import run
from eventlog import EventLog

PROFILE = {"name": "T", "phases": [
    {"kind": "idle", "duration_s": 0.02},
    {"kind": "load", "model": "tm", "imgsz": 64},
    {"kind": "repeat", "times": 2, "phases": [{"kind": "infer", "model": "tm", "n_images": 2, "gap_s": 0.01}]},
    {"kind": "load", "model": "tm", "imgsz": 32},
    {"kind": "infer", "model": "tm", "n_images": 1}]}


class FakeSampler:
    status_start = status_end = {}
    _t0_ns = 1

    def __init__(self):
        self.events = EventLog()
        self.markers = []

    def start(self): pass
    def stop(self): pass
    def snapshot_env(self): return (45.0, 2400, 0)
    def now_ms(self): return 0.0
    def window(self, a, b): return {"mean_P": 5.0, "count": 100}
    def sync_pulse(self, tag): self.markers.append(f"sync:{tag}")
    def achieved_hz(self): return 5000.0
    def check_recorder_continuity(self): return []
    def rows(self): return []
    def context(self): return [{"t_ms": 0, "temp_C": 45.0, "arm_MHz": 2400, "throttle_bits": 0}]

    def marker(self, name):
        self.markers.append(name)
        self.events.marker(name)


class FakeSysfs:
    thermal_abort = None

    def __init__(self, period_s=1.0): self.period_s = period_s
    def start(self): pass
    def stop(self): pass
    def rows(self): return []
    def write_csv(self, path): open(path, "w").close()
    def max_temp_C(self): return 45.0


class FakeTask:
    name = "image"
    variant = {"quant": "fp32", "prune": None, "prune_ratio": None, "quant_weights_sha256": None,
               "quantized_modules": None}
    step = staticmethod(lambda name: __import__("contextlib").nullcontext())

    def __init__(self, model, imgsz, made):
        self.model, self.imgsz, self.calls = model, imgsz, 0
        self.module = nn.Linear(2, 2)
        made.append(self)

    def modes(self): return ["forward"]
    def run_one(self, mode):
        self.calls += 1
        self.module(torch.zeros(1, 2))      # a real op for the profiler's op table
    def oracle(self): return True
    def stop_camera(self): pass
    def input_identity(self): return {"source": "synthetic", "files": []}


@pytest.fixture
def rig(monkeypatch):
    made = []
    monkeypatch.setattr(run, "make_task", lambda name, model, opt: FakeTask(model, opt.imgsz, made))
    monkeypatch.setattr(run, "make_sampler", lambda kind, url: FakeSampler())
    monkeypatch.setattr(run, "SysfsSampler", FakeSysfs)
    monkeypatch.setattr(run, "apply_threads", lambda n: {"torch": n})
    monkeypatch.setattr(run.time, "sleep", lambda s: None)
    for name, val in (("apply_mode", lambda *a: {}), ("wait_fan_full", lambda: None), ("status", lambda: {}),
                      ("_read_fan", lambda: (5, 5)), ("clock_errors", lambda *a: []),
                      ("throttle_errors", lambda *a: []), ("new_undervoltage", lambda *a: False)):
        monkeypatch.setattr(run.pinning, name, val)
    return made


def _main(monkeypatch, tmp_path, *argv):
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["run.py", "--model", "tm", "--sampler", "monsoon", "--layer-hooks", "off",
                                      "--perf-counters", "off", "--no-bench", "--warmup", "2", "--out", str(out),
                                      *argv])
    run.main()
    return json.loads((out / "run_meta.json").read_text())


def test_mission_cell_runs_the_profile_and_records_it(rig, monkeypatch, tmp_path):
    f = tmp_path / "p.json"
    f.write_text(json.dumps(PROFILE))
    meta = _main(monkeypatch, tmp_path, "--mission", str(f), "--frames", "50", "--serve", "10", "--imgsz", "64")
    m = meta["mission"]
    assert m["name"] == "T" and m["profile"] == PROFILE
    assert [p["label"] for p in m["phases"]] == [
        f"mission:{i}:{k}" for i, k in enumerate(["idle", "load", "infer", "infer", "load", "infer"])]
    assert meta["modes"] == [] and meta["lifecycle_modes"] == ["forward"]
    assert meta["serve_requests"] == 0 and meta["frames_done"] == {} and meta["latency_ms_per_frame"] is None
    assert meta["dataset_version"] == 2
    assert [t.imgsz for t in rig] == [64, 64, 32]                   # primary, then one fresh task per load phase
    assert rig[0].calls == 1 + 2 and rig[1].calls == 1 + 4          # lifecycle first call + warm-up; load + 2 x 2
    assert rig[2].calls == 1 + 1                                    # load first call, infer
    assert [r["label"] for r in m["phases"]][1] == "mission:1:load" and m["phases"][1]["load_s"] >= 0
    assert [p["imgsz"] for p in m["phases"] if p["kind"] == "infer"] == [64, 64, 32]


def test_normal_cell_meta_has_no_mission_keys(rig, monkeypatch, tmp_path):
    meta = _main(monkeypatch, tmp_path, "--frames", "3", "--serve", "2")
    assert "mission" not in meta and "lifecycle_modes" not in meta
    assert meta["modes"] == ["forward"] and meta["serve_requests"] == 2 and meta["frames_done"] == {"forward": 3}


class TwoModeTask(FakeTask):
    """An LM-like task: two measured modes (prefill, decode) in one cell."""
    def modes(self): return ["prefill", "decode"]


def test_latency_is_recorded_per_mode_when_a_cell_has_two_modes(rig, monkeypatch, tmp_path):
    """R7 Phase 0: `latency_ms_per_frame` is None for a two-mode cell (LM prefill + decode), so no LM latency was recorded;
    `latency_ms_per_mode` keeps each mode's own statistics."""
    made = []
    monkeypatch.setattr(run, "make_task", lambda name, model, opt: TwoModeTask(model, opt.imgsz, made))
    meta = _main(monkeypatch, tmp_path, "--frames", "4", "--serve", "0")
    assert meta["latency_ms_per_frame"] is None
    per = meta["latency_ms_per_mode"]
    assert set(per) == {"prefill", "decode"} and per["prefill"]["n"] == meta["frames_done"]["prefill"] - 1
    assert per["decode"]["n"] == meta["frames_done"]["decode"] - 1 and per["decode"]["mean"] >= 0


def test_a_single_mode_cell_records_the_same_statistics_per_mode(rig, monkeypatch, tmp_path):
    meta = _main(monkeypatch, tmp_path, "--frames", "3", "--serve", "0")
    assert meta["latency_ms_per_mode"] == {"forward": meta["latency_ms_per_frame"]}


def test_dynamic_skipped_reaches_run_meta(rig, monkeypatch, tmp_path):
    monkeypatch.setattr(FakeTask, "variant", {"quant": "int8-dynamic", "prune": None, "prune_ratio": None,
                                              "quant_weights_sha256": None, "quantized_modules": 28,
                                              "dynamic_skipped": ["features.1.0.attn.qkv"]})
    meta = _main(monkeypatch, tmp_path, "--frames", "3", "--serve", "2")
    assert meta["dynamic_skipped"] == ["features.1.0.attn.qkv"]


def test_run_meta_dynamic_skipped_defaults_to_empty(rig, monkeypatch, tmp_path):
    meta = _main(monkeypatch, tmp_path, "--frames", "3", "--serve", "2")   # fp32 variant without the key
    assert meta["dynamic_skipped"] == []


class FakeLMTask(FakeTask):
    """An LM cell's primary task: lifecycle modes prefill / decode, plus the mission's generate_request."""
    name = "lm"

    def __init__(self, model, imgsz, made):
        super().__init__(model, imgsz, made)
        self.requests = []

    def modes(self): return ["prefill", "decode"]

    def generate_request(self, p, n):
        self.requests.append((p, n))
        return 5.0, 1.5


def test_lm_generate_mission_cell_runs_and_records_it(rig, monkeypatch, tmp_path):
    made = rig
    monkeypatch.setattr(run, "make_task", lambda name, model, opt: FakeLMTask(model, opt.imgsz, made))
    f = tmp_path / "g.json"
    f.write_text(json.dumps({"name": "G", "phases": [
        {"kind": "idle", "duration_s": 0.02},
        {"kind": "repeat", "times": 2, "phases": [
            {"kind": "generate", "model": "tm", "prompt_tokens": 8, "new_tokens": 4, "requests": 2, "gap_s": 0.01},
            {"kind": "idle", "duration_s": 0.02}]}]}))
    meta = _main(monkeypatch, tmp_path, "--task", "lm", "--seq", "16", "--mission", str(f), "--frames", "50", "--serve", "10")
    m = meta["mission"]
    assert [r["label"] for r in m["phases"]] == ["mission:0:idle", "mission:1:generate", "mission:2:idle",
                                                  "mission:3:generate", "mission:4:idle"]
    g = m["phases"][1]
    assert g["requests"] == 2 and g["prefill_ms"] == [5.0, 5.0] and g["decode_ms_per_token"] == [1.5, 1.5]
    assert meta["lifecycle_modes"] == ["prefill", "decode"] and meta["modes"] == []
    assert made[0].requests == [(8, 4)] * 4
