# tests/test_timing.py -- src/timing.py end to end with a fake task, sysfs, pinning and clock:
# the Pi-side timing run behind the R7 calibrated tier (latency measured here x predicted power).
import json
import os
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import pytest

import timing

KEYS = {"check_image", "schema", "model", "task", "imgsz", "quant", "threads", "batch", "cpu_mhz_requested", "governor", "fan",
        "arm_mhz_min", "arm_mhz_max", "temp_c_start", "temp_c_max", "throttled_start", "throttled_end", "refused",
        "refused_reason", "frames", "warmup", "heat_soak_s", "latency_ms_per_frame", "latency_ms_per_image",
        "started_utc", "wall_s", "hostname", "kernel", "torch", "torchvision", "git_commit"}


class FakeClock:
    """perf_counter stand-in: every run_one advances it by the task's per-call cost."""
    def __init__(self): self.t = 0.0
    def __call__(self): return self.t


class FakeTask:
    def __init__(self, clock, costs=None):
        self.clock, self.calls, self.costs = clock, 0, costs or []
        self.timed_from = None

    def modes(self): return ["forward"]

    def run_one(self, mode):
        # first frames (warm-up) cost 1 s; later ones follow `costs`, then 0.010 s
        i = self.calls
        self.calls += 1
        self.clock.t += self.costs[i] if i < len(self.costs) else 0.010


class FakeSysfs:
    mhz = 2400
    temps = (50.0, 61.0)

    def __init__(self, period_s=1.0):
        self._rows = []

    def _row(self, mhz, t):
        return {"t_real_ns": 0, **{f"cpu{i}_kHz": mhz * 1000 for i in range(4)}, "temp_C": t, "fan_state": 4,
                "uv_alarm": 0}

    def start(self): self._rows.append(self._row(self.mhz, self.temps[0]))
    def stop(self): pass
    def read_once(self):
        self._rows.append(self._row(self.mhz, self.temps[1]))
        return self._rows[-1]
    def rows(self): return list(self._rows)


@pytest.fixture
def rig(monkeypatch):
    clock = FakeClock()
    rig = types.SimpleNamespace(clock=clock, task=FakeTask(clock), applied=[], opts=[], thr=[0, 0], uv=False)
    def make(name, model, opt):
        rig.opts.append(opt)
        return rig.task
    monkeypatch.setattr(timing, "make_task", make)
    monkeypatch.setattr(timing, "SysfsSampler", FakeSysfs)
    monkeypatch.setattr(timing, "apply_threads", lambda n: {"torch": n})
    monkeypatch.setattr(timing.pinning, "apply_mode", lambda *a: rig.applied.append(a) or "ok")
    monkeypatch.setattr(timing.pinning, "status", lambda: "pinned 2400")
    seq = iter(lambda: rig.thr.pop(0) if len(rig.thr) > 1 else rig.thr[0], None)
    monkeypatch.setattr(timing, "read_throttled", lambda: next(seq))
    monkeypatch.setattr(timing, "CLOCK", clock)
    monkeypatch.setattr(timing, "git_commit", lambda: "abc123")
    monkeypatch.setattr(timing, "read_governor", lambda: "ondemand")
    FakeSysfs.mhz = 2400
    return rig


def _run(tmp_path, *argv):
    out = tmp_path / "t.json"
    code = timing.main(["--model", "tm", "--imgsz", "64", "--out", str(out), *argv])
    return code, json.loads(out.read_text())


def test_frame_counts_and_every_key(rig, tmp_path):
    code, j = _run(tmp_path, "--frames", "7", "--warmup", "3")
    assert code == 0 and set(j) == KEYS and j["schema"] == "r7-timing-1"
    assert rig.task.calls == 3 + 7
    assert j["frames"] == 7 and j["warmup"] == 3 and j["latency_ms_per_frame"]["n"] == 7
    assert not j["refused"] and j["refused_reason"] is None and j["git_commit"] == "abc123"
    assert j["temp_c_start"] == 50.0 and j["temp_c_max"] == 61.0
    assert j["arm_mhz_min"] == j["arm_mhz_max"] == 2400 and j["cpu_mhz_requested"] is None


def test_stats_come_from_timed_frames_only(rig, tmp_path):
    rig.task.costs = [5.0, 5.0]                   # slow warm-up frames
    _, j = _run(tmp_path, "--frames", "5", "--warmup", "2")
    s = j["latency_ms_per_frame"]
    assert s["mean"] == s["median"] == s["p95"] == s["p90"] == 10.0 and s["n"] == 5


def test_p90_interpolates_like_p95(rig, tmp_path):
    rig.task.costs = [0.0] + [0.001 * k for k in range(1, 11)]       # warm-up 1, then 1..10 ms
    _, j = _run(tmp_path, "--frames", "10", "--warmup", "1")
    assert j["latency_ms_per_frame"]["p90"] == pytest.approx(9.1, abs=1e-2)


def test_per_image_is_divided_by_batch(rig, tmp_path):
    _, j = _run(tmp_path, "--frames", "4", "--warmup", "1", "--batch", "4")
    f, i = j["latency_ms_per_frame"], j["latency_ms_per_image"]
    assert j["batch"] == 4 and i["n"] == f["n"]
    for k in ("mean", "median", "p90", "p95"):
        assert i[k] == pytest.approx(f[k] / 4, abs=1e-3)


def test_throttle_during_timing_is_refused(rig, tmp_path):
    rig.thr[:] = [0, 0x5]                         # under-voltage + capped active at the end
    code, j = _run(tmp_path, "--frames", "3", "--warmup", "1")
    assert code == 3 and j["refused"] and "throttl" in j["refused_reason"]
    assert j["throttled_start"] == 0 and j["throttled_end"] == 0x5


def test_new_sticky_undervoltage_is_refused(rig, tmp_path):
    rig.thr[:] = [0, 0x10000]
    code, j = _run(tmp_path, "--frames", "3", "--warmup", "1")
    assert code == 3 and "under-voltage" in j["refused_reason"]


def test_clock_outside_tolerance_is_refused(rig, tmp_path):
    FakeSysfs.mhz = 2000
    code, j = _run(tmp_path, "--frames", "3", "--warmup", "1", "--cpu-mhz", "2400")
    assert code == 3 and j["refused"] and "2400" in j["refused_reason"]
    assert j["arm_mhz_min"] == 2000


def test_pinned_clock_inside_tolerance_passes(rig, tmp_path):
    code, j = _run(tmp_path, "--frames", "3", "--warmup", "1", "--cpu-mhz", "2400", "--fan", "full")
    assert code == 0 and rig.applied == [(2400, "full", "pinned")]
    assert j["cpu_mhz_requested"] == 2400 and j["governor"] == "pinned" and j["fan"] == "full"


def test_no_cpu_mhz_means_no_pinning(rig, tmp_path):
    code, j = _run(tmp_path, "--frames", "3", "--warmup", "1")
    assert code == 0 and rig.applied == [] and j["governor"] == "ondemand"


def test_heat_soak_runs_untimed_frames_for_at_least_the_time(rig, tmp_path):
    _, j = _run(tmp_path, "--frames", "5", "--warmup", "2", "--heat-soak-s", "1")
    # 0.010 s per frame: >= 100 soak frames on top of warm-up and timed frames, none of them timed
    assert rig.task.calls >= 2 + 100 + 5
    assert j["latency_ms_per_frame"]["n"] == 5 and j["heat_soak_s"] == 1.0


def test_usage_error_exits_2(rig, tmp_path):
    with pytest.raises(SystemExit) as e:
        timing.main(["--model", "tm", "--imgsz", "64", "--out", str(tmp_path / "x.json"), "--frames", "0"])
    assert e.value.code == 2


def test_torchvision_model_gets_no_check_image(rig, tmp_path):
    out = tmp_path / "t.json"
    timing.main(["--model", "torchvision:resnet18", "--imgsz", "64", "--out", str(out), "--frames", "1"])
    assert rig.opts[0].check_image is None and rig.opts[0].input_image is None
    assert json.loads(out.read_text())["check_image"] is None


def test_yolo_model_defaults_to_bus_jpg(rig, tmp_path):
    out = tmp_path / "t.json"
    timing.main(["--model", "yolo11n.pt", "--imgsz", "64", "--out", str(out), "--frames", "1"])
    assert rig.opts[0].check_image == os.path.join(timing.REPO, "bus.jpg") and rig.opts[0].input_image is None
    assert json.loads(out.read_text())["check_image"] == rig.opts[0].check_image


def test_explicit_check_image_is_honoured(rig, tmp_path):
    img = tmp_path / "x.jpg"
    img.write_bytes(b"x")
    timing.main(["--model", "yolo11n.pt", "--imgsz", "64", "--out", str(tmp_path / "t.json"), "--frames", "1",
                 "--check-image", str(img)])
    assert rig.opts[0].check_image == str(img)


def test_missing_default_check_image_is_a_usage_error(rig, tmp_path, monkeypatch):
    monkeypatch.setattr(timing, "REPO", str(tmp_path))          # no bus.jpg there
    with pytest.raises(SystemExit) as e:
        timing.main(["--model", "yolo11n.pt", "--imgsz", "64", "--out", str(tmp_path / "t.json")])
    assert e.value.code == 2 and rig.opts == []


# ---- per-op profiling (--op-profile K / --op-out) -------------------------------------------------
import csv


class TorchTask:
    """A real tiny model so the profiler sees real aten events; advances the fake clock per call."""
    def __init__(self, clock, per_call=0.010):
        self.clock, self.per_call, self.calls = clock, per_call, 0
        torch = self.torch = pytest.importorskip("torch")      # only the torch tests skip without torch
        torch.manual_seed(0)
        self.net = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3, stride=2, padding=1), torch.nn.ReLU(),
                                       torch.nn.Flatten(), torch.nn.Linear(4 * 4 * 4, 2)).eval()
        self.x = torch.zeros(1, 3, 8, 8)

    def modes(self): return ["forward"]

    def run_one(self, mode):
        self.calls += 1
        self.clock.t += self.per_call
        with self.torch.no_grad():
            self.net(self.x)


def _op_run(rig, tmp_path, k=3, extra=()):
    rig.task = TorchTask(rig.clock)
    csv_path = tmp_path / "ops.csv"
    code, j = _run(tmp_path, "--frames", "4", "--warmup", "1", "--op-profile", str(k), "--op-out", str(csv_path), *extra)
    return code, j, list(csv.DictReader(open(csv_path)))


def test_op_profile_csv_has_top_level_aten_rows_only(rig, tmp_path):
    code, j, rows = _op_run(rig, tmp_path)
    names = [r["name"] for r in rows]
    assert code == 0
    assert {"aten::conv2d", "aten::relu", "aten::linear"} <= set(names)
    assert "aten::convolution" not in names and "aten::_convolution" not in names
    assert "aten::addmm" not in names and "aten::mkldnn_convolution" not in names
    assert all(n.startswith("aten::") for n in names)
    assert list(rows[0]) == ["name", "input_shapes", "input_dtypes", "concrete_inputs", "calls_per_frame",
                             "cpu_time_ms_per_frame", "self_cpu_time_ms_per_frame"]


def test_op_profile_calls_per_frame_and_args(rig, tmp_path):
    _, _, rows = _op_run(rig, tmp_path, k=3)
    conv = next(r for r in rows if r["name"] == "aten::conv2d")
    assert float(conv["calls_per_frame"]) == 1.0                  # 3 calls over 3 frames
    assert json.loads(conv["input_shapes"])[0] == [1, 3, 8, 8]
    assert json.loads(conv["concrete_inputs"])[3:] == [[2, 2], [1, 1], [1, 1], 1]
    assert float(conv["cpu_time_ms_per_frame"]) >= float(conv["self_cpu_time_ms_per_frame"]) >= 0


def test_op_profile_frames_run_after_timing_and_stay_out_of_latency(rig, tmp_path):
    code, j, _ = _op_run(rig, tmp_path, k=3)
    assert rig.task.calls == 1 + 4 + 1 + 3                        # warm-up, timed, profiler warm-up (discarded), profiled
    assert j["latency_ms_per_frame"]["n"] == 4 and j["latency_ms_per_frame"]["median"] == 10.0
    p = j["profiled_latency_ms_per_frame"]
    assert p["n"] == 3 and p["median"] == 10.0                    # profiled frames' own wall times
    assert j["op_profile"] == {"frames": 3, "csv": str(tmp_path / "ops.csv")}


def test_no_op_profile_leaves_json_unchanged(rig, tmp_path):
    _, j = _run(tmp_path, "--frames", "3", "--warmup", "1")
    assert "profiled_latency_ms_per_frame" not in j and "op_profile" not in j


def test_op_profile_needs_op_out(rig, tmp_path):
    with pytest.raises(SystemExit) as e:
        timing.main(["--model", "tm", "--imgsz", "64", "--out", str(tmp_path / "t.json"), "--op-profile", "2"])
    assert e.value.code == 2


def test_profiler_warmup_frame_is_not_recorded(rig, tmp_path):
    _, j, rows = _op_run(rig, tmp_path, k=3)
    assert j["profiled_latency_ms_per_frame"]["n"] == 3
    assert float(next(r for r in rows if r["name"] == "aten::conv2d")["calls_per_frame"]) == 1.0


def test_non_json_concrete_input_is_stringified_not_fatal():
    ev = types.SimpleNamespace(name="aten::foo", cpu_parent=None, input_shapes=[[1]], input_dtypes=["float"],
                               concrete_inputs=[object()], cpu_time_total=2000.0, self_cpu_time_total=1000.0)
    (row,) = timing.aggregate_ops([ev], 1)
    assert "object" in row["concrete_inputs"] and row["cpu_time_ms_per_frame"] == 2.0


def test_profiling_failure_keeps_timing_json(rig, tmp_path, monkeypatch):
    def boom(*a, **k): raise RuntimeError("profiler broke")
    monkeypatch.setattr(timing, "profile_ops", boom)
    csv_path = tmp_path / "ops.csv"
    code, j = _run(tmp_path, "--frames", "4", "--warmup", "1", "--op-profile", "2", "--op-out", str(csv_path))
    assert code == 0 and j["latency_ms_per_frame"]["n"] == 4
    assert j["op_profile_error"] == "RuntimeError: profiler broke"
    assert "op_profile" not in j and "profiled_latency_ms_per_frame" not in j and not csv_path.exists()


def test_unwritable_op_out_keeps_timing_json(rig, tmp_path):
    rig.task = TorchTask(rig.clock)
    bad = tmp_path / "no_such_dir" / "ops.csv"
    code, j = _run(tmp_path, "--frames", "4", "--warmup", "1", "--op-profile", "2", "--op-out", str(bad))
    assert code == 0 and j["latency_ms_per_frame"]["n"] == 4
    assert j["op_profile_error"].startswith("FileNotFoundError") and "op_profile" not in j


def test_aggregate_ops_with_flops_sums_per_group_and_default_schema_is_unchanged():
    def ev(f):
        e = types.SimpleNamespace(name="aten::mm", cpu_parent=None, input_shapes=[[2, 3]], input_dtypes=["float"],
                                  concrete_inputs=[None], cpu_time_total=1000.0, self_cpu_time_total=500.0)
        if f is not None:
            e.flops = f
        return e
    (plain,) = timing.aggregate_ops([ev(10), ev(None)], 2)
    assert "flops_per_frame" not in plain
    (row,) = timing.aggregate_ops([ev(10), ev(None)], 2, with_flops=True)
    assert row["flops_per_frame"] == 5.0 and row["calls_per_frame"] == 1.0
    assert timing.is_top_level_aten(ev(1))


def test_subtree_flops_sums_own_children_and_grandchildren():
    ns = types.SimpleNamespace
    grand = ns(flops=5, cpu_children=[])
    child = ns(flops=7, cpu_children=[grand])
    parent = ns(cpu_children=[child, ns(cpu_children=[])])            # parent has no flops attribute
    assert timing._subtree_flops(parent) == 12


# ---- Task 9b: YOLO int8-static weights --------------------------------------------------------------------------------

def _usage(tmp_path, *argv):
    with pytest.raises(SystemExit) as e:
        timing.main([*argv, "--imgsz", "64", "--out", str(tmp_path / "x.json")])
    assert e.value.code == 2


def test_quant_weights_passed_to_make_opts(rig, tmp_path):
    (tmp_path / "bus.jpg").write_bytes(b"x")
    _run(tmp_path, "--quant", "int8-static", "--quant-weights", "models/yolo12n_int8s.pt", "--check-image",
         str(tmp_path / "bus.jpg"))
    assert rig.opts[-1].quant_weights == "models/yolo12n_int8s.pt" and rig.opts[-1].quant == "int8-static"
    assert timing.make_opts("image", 64, 1, "fp32").quant_weights is None


def test_quant_weights_validation(rig, tmp_path):
    (tmp_path / "bus.jpg").write_bytes(b"x")
    ci = ("--check-image", str(tmp_path / "bus.jpg"))
    _usage(tmp_path, "--model", "yolo12n.pt", "--quant", "int8-static", *ci)                       # required
    _usage(tmp_path, "--model", "yolo12n.pt", "--quant", "fp32", "--quant-weights", "w.pt", *ci)   # wrong quant
    _usage(tmp_path, "--model", "torchvision:resnet18", "--quant", "int8-static", "--quant-weights", "w.pt")  # tv
    assert rig.opts == []                                   # refused before any model is built


def test_torchvision_int8_static_needs_no_weights(rig, tmp_path):
    code, _ = _run(tmp_path, "--model", "torchvision:resnet18", "--quant", "int8-static")
    assert code == 0 and rig.opts[-1].quant_weights is None


def test_variant_fields_in_json(rig, tmp_path):
    rig.task.variant = {"quant": "int8-static", "quant_weights_sha256": "ab" * 32, "quantized_modules": 57}
    _, j = _run(tmp_path, "--quant", "int8-static", "--model", "torchvision:resnet18")
    assert j["quant_weights_sha256"] == "ab" * 32 and j["quantized_modules"] == 57
    rig.task.variant = {"quant": "int8-dynamic", "quantized_modules": 28, "dynamic_skipped": ["features.1.0.attn.qkv"]}
    _, j = _run(tmp_path, "--quant", "int8-dynamic", "--model", "torchvision:resnet18")
    assert j["dynamic_skipped"] == ["features.1.0.attn.qkv"]
    rig.task.variant = {"quant": "fp32", "quant_weights_sha256": None, "quantized_modules": None}
    _, j = _run(tmp_path)
    assert "quant_weights_sha256" not in j and "quantized_modules" not in j     # fp32: schema unchanged
    del rig.task.variant
    _, j = _run(tmp_path, "--quant", "int8-dynamic", "--model", "torchvision:resnet18")   # task without a variant
    assert "quant_weights_sha256" not in j
