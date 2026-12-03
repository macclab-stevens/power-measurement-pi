# tests/test_frames_by_mode.py -- Task 14c / Ruling 43: --frames-by-mode gives each mode of an LM cell its own iteration count
# (fp32 prefill heats the SoC far faster than decode, so the two windows are sized separately).
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
import pytest
import torch.nn as nn

import run
from test_mission_main import FakeSampler, FakeSysfs


def _err(capsys, *argv):
    with pytest.raises(SystemExit) as e:
        run.parse_args(list(argv))
    assert e.value.code == 2
    err = capsys.readouterr().err
    assert "unrecognized arguments" not in err      # the option exists; the refusal is ours
    return err


def test_parses_to_a_dict_and_defaults_to_none():
    assert run.parse_args([]).frames_by_mode is None
    a = run.parse_args(["--task", "lm", "--frames-by-mode", "prefill=5,decode=39"])
    assert a.frames_by_mode == {"prefill": 5, "decode": 39}
    assert run.parse_args(["--task", "lm", "--frames-by-mode", "decode=7"]).frames_by_mode == {"decode": 7}


@pytest.mark.parametrize("bad", ["prefill", "prefill=", "=5", "prefill=x", "prefill=2.5", "prefill=0", "decode=-1",
                                 "prefill=5,prefill=6", "prefill=5,,decode=3", ""])
def test_malformed_strings_exit_2(capsys, bad):
    assert "--frames-by-mode" in _err(capsys, "--task", "lm", "--frames-by-mode", bad)


def test_refused_with_soak_and_mission(capsys, tmp_path):
    assert "--soak-minutes" in _err(capsys, "--frames-by-mode", "forward=3", "--soak-minutes", "1")
    f = tmp_path / "p.json"
    f.write_text(json.dumps({"name": "T", "phases": [{"kind": "idle", "duration_s": 0.1}]}))
    assert "--mission" in _err(capsys, "--frames-by-mode", "forward=3", "--mission", str(f), "--sampler", "monsoon",
                               "--layer-hooks", "off")


# ---- run.main() with a fake two-mode LM task ----------------------------------------------------------------------
class FakeLM:
    name = "lm"
    variant = {"quant": "fp32", "prune": None, "prune_ratio": None, "quant_weights_sha256": None,
               "quantized_modules": None}
    step = staticmethod(lambda name: __import__("contextlib").nullcontext())

    def __init__(self, made):
        self.module = nn.Linear(2, 2)
        self.calls = []
        made.append(self)

    def modes(self): return ["prefill", "decode"]
    def run_one(self, mode):
        self.calls.append(mode)
        import torch
        self.module(torch.zeros(1, 2))
    def oracle(self): return True
    def stop_camera(self): pass
    def input_identity(self): return {"source": "synthetic", "files": []}


@pytest.fixture
def rig(monkeypatch):
    made = []
    monkeypatch.setattr(run, "make_task", lambda name, model, opt: FakeLM(made))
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
    monkeypatch.setattr(sys, "argv", ["run.py", "--task", "lm", "--model", "tm", "--sampler", "monsoon",
                                      "--layer-hooks", "off", "--perf-counters", "off", "--no-bench", "--warmup", "2",
                                      "--serve", "0", "--out", str(out), *argv])
    run.main()
    return json.loads((out / "run_meta.json").read_text())


def test_measured_loop_gets_the_per_mode_counts(rig, monkeypatch, tmp_path):
    seen = []
    real = run.measured_loop
    monkeypatch.setattr(run, "measured_loop", lambda task, prof, mode, frames, *a, **k: (
        seen.append((mode, frames)), real(task, prof, mode, frames, *a, **k))[1])
    meta = _main(monkeypatch, tmp_path, "--frames", "6", "--frames-by-mode", "prefill=2")
    assert seen == [("prefill", 2), ("decode", 6)]                       # decode keeps --frames
    assert meta["frames_done"] == {"prefill": 2, "decode": 6}
    assert meta["frames_by_mode"] == {"prefill": 2, "decode": 6} and meta["frames_per_mode"] == 6


def test_run_meta_carries_frames_by_mode_without_the_option(rig, monkeypatch, tmp_path):
    meta = _main(monkeypatch, tmp_path, "--frames", "3")
    assert meta["frames_by_mode"] == {"prefill": 3, "decode": 3} and meta["frames_per_mode"] == 3


def test_unknown_mode_is_refused_before_warmup(rig, monkeypatch, tmp_path, capsys):
    with pytest.raises(SystemExit) as e:
        _main(monkeypatch, tmp_path, "--frames", "3", "--frames-by-mode", "prefil=2")
    assert e.value.code not in (0, None)
    assert len(rig) == 1 and rig[0].calls == []                          # not even the first-call pass ran
    msg = capsys.readouterr()
    assert "prefil" in msg.out + msg.err and "prefill" in msg.out + msg.err and "decode" in msg.out + msg.err


def test_every_r7lm_hot_cell_parses_with_run_parse_args():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "host"))
    import matrix_v7
    rows = matrix_v7.cells("r7lm-hot")
    assert len(rows) == 30
    for r in rows:
        a = run.parse_args(r["args"])
        assert a.frames_by_mode == r["lm_frames_by_mode"] and a.frames == max(a.frames_by_mode.values())


def test_every_r7lm_hot_noserve_cell_parses_with_run_parse_args():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "host"))
    import matrix_v7
    rows = matrix_v7.noserve_cells([("qwen2.5-0.5b", 512), ("tinyllama-1.1b", 512)])
    assert len(rows) == 4
    for r in rows:
        a = run.parse_args(r["args"])
        assert a.serve == 0 and a.frames_by_mode == r["lm_frames_by_mode"] and r["lm_serve"] == 0
