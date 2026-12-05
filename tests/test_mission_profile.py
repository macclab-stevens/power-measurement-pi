# tests/test_mission_profile.py -- mission cells: src/mission_profile.py (profile, expansion, run_mission with fakes) and the
# --mission flag of src/run.py. importing run.py needs torch (Pi suite).
import json
import os
import sys
from types import SimpleNamespace

HERE = os.path.dirname(__file__)
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "host"))
import pytest

import matrix_v5
import mission_profile as mission
import run
from eventlog import EventLog

PROFILE = {"name": "T", "phases": [
    {"kind": "idle", "duration_s": 2.5},
    {"kind": "load", "model": "yolo11n.pt", "imgsz": 640},
    {"kind": "repeat", "times": 2, "phases": [
        {"kind": "infer", "model": "yolo11n.pt", "n_images": 3, "gap_s": 0.0},
        {"kind": "idle", "duration_s": 1}]},
    {"kind": "load", "model": "torchvision:resnet50", "imgsz": 224},
    {"kind": "infer", "model": "torchvision:resnet50", "n_images": 2, "gap_s": 0.5}]}


def _bad(profile, match):
    with pytest.raises(ValueError, match=match):
        mission.validate(profile)


# ---- profile ----------------------------------------------------------------------------------
def test_expand_flattens_repeats_and_labels_items():
    items = mission.expand(PROFILE)
    assert [it["kind"] for it in items] == ["idle", "load", "infer", "idle", "infer", "idle", "load", "infer"]
    assert [it["i"] for it in items] == list(range(8))
    assert [it["label"] for it in items] == [f"mission:{i}:{k}" for i, k in enumerate(
        ["idle", "load", "infer", "idle", "infer", "idle", "load", "infer"])]
    assert PROFILE["phases"][2]["phases"][0].get("label") is None   # the profile itself is not annotated


def test_expand_nested_repeats():
    p = {"phases": [{"kind": "repeat", "times": 2, "phases": [
        {"kind": "idle", "duration_s": 1}, {"kind": "repeat", "times": 3, "phases": [{"kind": "idle", "duration_s": 0}]}]}]}
    assert len(mission.expand(p)) == 2 * (1 + 3)


def test_validate_accepts_the_profile_and_the_shipped_missions():
    mission.validate(PROFILE)
    for name in matrix_v5.MISSIONS:
        mission.load_profile(matrix_v5.profile_path(name))


def test_validate_rejects_bad_profiles():
    _bad({"phases": []}, "empty")
    _bad({}, "empty")
    _bad({"phases": [{"kind": "repeat", "times": 2, "phases": []}]}, "empty")
    _bad({"phases": [{"kind": "capture", "duration_s": 1}]}, "unknown kind")
    _bad({"phases": [{"kind": "idle", "duration_s": -1}]}, "duration_s")
    _bad({"phases": [{"kind": "idle"}]}, "missing duration_s")
    _bad({"phases": [{"kind": "load", "model": "a.pt", "imgsz": 0}]}, "imgsz")
    _bad({"phases": [{"kind": "load", "imgsz": 640}]}, "model")
    _bad({"phases": [{"kind": "repeat", "times": 0, "phases": [{"kind": "idle", "duration_s": 1}]}]}, "times")
    ld = {"kind": "load", "model": "a.pt", "imgsz": 640}
    _bad({"phases": [ld, {"kind": "infer", "model": "a.pt", "n_images": -1}]}, "n_images")
    _bad({"phases": [ld, {"kind": "infer", "model": "a.pt", "n_images": 3, "gap_s": -0.1}]}, "gap_s")
    _bad({"phases": [{"kind": "infer", "model": "a.pt", "n_images": 3}]}, "no earlier load")
    _bad({"phases": [{"kind": "infer", "model": "a.pt", "n_images": 3}, ld]}, "no earlier load")   # load comes after
    _bad({"phases": [ld, {"kind": "infer", "model": "b.pt", "n_images": 3}]}, "no earlier load")


def test_load_profile_validates(tmp_path):
    f = tmp_path / "p.json"
    f.write_text(json.dumps(PROFILE))
    assert mission.load_profile(f) == PROFILE
    f.write_text(json.dumps({"phases": []}))
    with pytest.raises(ValueError):
        mission.load_profile(f)


def test_importing_mission_does_not_import_torch():
    import subprocess
    code = f"import sys; sys.path.insert(0, {os.path.join(ROOT, 'src')!r}); import mission_profile; assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


# ---- run_mission with fakes ---------------------------------------------------------------------
class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.sleeps.append(s)
        self.t += s

    sleeps: list = []


class FakeTask:
    def __init__(self, model, imgsz, log, clock):
        self.model, self.imgsz, self.log, self.clock = model, imgsz, log, clock
        self.step = None

    def run_one(self, mode):
        assert mode == "forward"
        self.log.append(("run_one", self.model, self.imgsz))
        self.clock.t += 0.01


class FakeSampler:
    def __init__(self):
        self.events = EventLog()
        self.markers = []

    def marker(self, name):
        self.markers.append(name)
        self.events.marker(name)


class FakeProf:
    def __init__(self):
        self.calls = []

    def set_mode(self, m):
        self.calls.append(("mode", m))

    def set_frame(self, f):
        self.calls.append(("frame", f))


def _run(items, held=None, thermal=lambda: None, prof=None):
    clock = Clock()
    clock.sleeps = []
    log, sampler, phase = [], FakeSampler(), {"name": "init"}
    made = []

    def factory(model, opt):
        t = FakeTask(model, opt.imgsz, log, clock)
        made.append(t)
        clock.t += 0.2 if model.startswith("yolo") else 0.1    # load time
        return t

    args = SimpleNamespace(imgsz=999, model="yolo11n.pt")
    held = {} if held is None else held
    checks = []
    recs = mission.run_mission(items, args, sampler, factory, held,
                               lambda: (checks.append(1), thermal())[1], phase, SimpleNamespace(info=lambda m: None),
                               prof=prof, sleep=clock.sleep, clock=clock)
    return recs, held, log, sampler, phase, clock, made, checks


def test_run_mission_executes_items_in_order_and_records_them():
    recs, held, log, sampler, phase, clock, made, checks = _run(mission.expand(PROFILE))
    assert sampler.markers == [f"mission:{i}:{k}" for i, k in enumerate(
        ["idle", "load", "infer", "idle", "infer", "idle", "load", "infer"])]
    assert phase["name"] == "mission:7:infer"
    assert [r["label"] for r in recs] == sampler.markers
    idle0, load0, inf0 = recs[0], recs[1], recs[2]
    assert idle0["wall_s"] == pytest.approx(2.5) and idle0["duration_s"] == 2.5 and idle0["model"] is None
    assert load0["load_s"] == pytest.approx(0.2) and load0["imgsz"] == 640 and load0["model"] == "yolo11n.pt"
    assert load0["wall_s"] == pytest.approx(0.2 + 0.01)                       # load plus the cold first call
    assert (inf0["n_images"], inf0["gap_s"], inf0["imgsz"], inf0["model"]) == (3, 0.0, 640, "yolo11n.pt")
    assert inf0["wall_s"] == pytest.approx(0.03)
    assert recs[7]["imgsz"] == 224 and recs[7]["wall_s"] == pytest.approx(2 * 0.01 + 2 * 0.5)
    assert [x for x in log] == (
        [("run_one", "yolo11n.pt", 640)] * (1 + 3 + 3) + [("run_one", "torchvision:resnet50", 224)] * (1 + 2))
    assert set(held) == {"yolo11n.pt", "torchvision:resnet50"}
    assert all(t.step == sampler.events.step for t in made)                    # step sink attached to every task


def test_idle_sleeps_in_chunks_of_at_most_one_second_with_thermal_checks():
    recs, _h, _l, _s, _p, clock, _m, checks = _run(mission.expand({"phases": [{"kind": "idle", "duration_s": 2.5}]}))
    assert clock.sleeps == [1.0, 1.0, 0.5]
    assert len(checks) == 1 + 3                                                # phase start + after each chunk


def test_thermal_abort_propagates_and_names_the_phase():
    class Hot(Exception):
        pass

    n = []

    def thermal():
        n.append(1)
        if len(n) == 3:
            raise Hot

    items = mission.expand({"phases": [{"kind": "idle", "duration_s": 5}]})
    clock = Clock()
    clock.sleeps = []
    phase = {"name": "x"}
    with pytest.raises(Hot):
        mission.run_mission(items, SimpleNamespace(imgsz=1), FakeSampler(), None, {}, thermal, phase,
                            SimpleNamespace(info=lambda m: None), sleep=clock.sleep, clock=clock)
    assert phase["name"] == "mission:0:idle" and clock.sleeps == [1.0, 1.0]


def test_load_of_a_held_model_is_a_real_reload():
    import gc
    import weakref
    old = FakeTask("yolo11n.pt", 640, [], Clock())
    ref = weakref.ref(old)
    held = {"yolo11n.pt": old}
    del old
    items = mission.expand({"phases": [{"kind": "load", "model": "yolo11n.pt", "imgsz": 320},
                                       {"kind": "infer", "model": "yolo11n.pt", "n_images": 1}]})
    seen = []
    clock = Clock()
    clock.sleeps = []
    log = []

    def factory(model, opt):
        gc.collect()
        seen.append(ref() is None)          # the held task is gone before the new one is built
        return FakeTask(model, opt.imgsz, log, clock)

    recs = mission.run_mission(items, SimpleNamespace(imgsz=640), FakeSampler(), factory, held, lambda: None,
                               {"name": ""}, SimpleNamespace(info=lambda m: None), sleep=clock.sleep, clock=clock)
    assert seen == [True] and held["yolo11n.pt"].imgsz == 320 and recs[1]["imgsz"] == 320


def test_infer_gap_runs_inside_an_idle_between_requests_step_and_args_are_not_mutated():
    ev_args = SimpleNamespace(imgsz=999, model="yolo11n.pt")
    items = mission.expand({"phases": [{"kind": "load", "model": "m", "imgsz": 224},
                                       {"kind": "infer", "model": "m", "n_images": 2, "gap_s": 0.5}]})
    clock = Clock()
    clock.sleeps = []
    sampler = FakeSampler()

    class T(FakeTask):
        def run_one(self, mode):
            with self.step("forward"):
                clock.t += 0.01

    mission.run_mission(items, ev_args, sampler, lambda m, o: T(m, o.imgsz, [], clock), {}, lambda: None,
                        {"name": ""}, SimpleNamespace(info=lambda m: None), sleep=clock.sleep, clock=clock)
    names = [(r["kind"], r["name"]) for r in sampler.events.rows() if r["kind"].startswith("step")]
    assert names.count(("step_begin", "idle_between_requests")) == 2
    assert names.count(("step_begin", "forward")) == 3                          # cold call + 2 images
    assert ev_args.imgsz == 999                                                 # load worked on a copy
    assert clock.sleeps == [0.5, 0.5]


def test_prof_gets_the_label_as_mode_and_the_image_number_as_frame():
    prof = FakeProf()
    _run(mission.expand({"phases": [{"kind": "load", "model": "m", "imgsz": 224},
                                    {"kind": "infer", "model": "m", "n_images": 2}]}), prof=prof)
    assert prof.calls == [("mode", "mission:0:load"), ("frame", 0), ("mode", "mission:1:infer"), ("frame", 0),
                          ("frame", 0), ("frame", 1)]


# ---- run.py flags ---------------------------------------------------------------------------------
def _err(capsys, *argv):
    with pytest.raises(SystemExit) as e:
        run.parse_args(list(argv))
    assert e.value.code == 2
    return capsys.readouterr().err


@pytest.fixture
def prof_file(tmp_path):
    f = tmp_path / "p.json"
    f.write_text(json.dumps(PROFILE))
    return str(f)


def test_mission_flag_default_off_and_dataset_version_unchanged():
    a = run.parse_args([])
    assert a.mission is None and run.dataset_version(a) == 1


def test_mission_needs_monsoon_hooks_off_and_image_task(capsys, prof_file):
    ok = ["--mission", prof_file, "--sampler", "monsoon", "--layer-hooks", "off"]
    a = run.parse_args(ok)
    assert a.mission == prof_file and a.mission_profile == PROFILE and run.dataset_version(a) == 2
    assert "--sampler monsoon" in _err(capsys, "--mission", prof_file, "--layer-hooks", "off")
    assert "--layer-hooks off" in _err(capsys, "--mission", prof_file, "--sampler", "monsoon")
    assert "--task image" in _err(capsys, *ok, "--task", "lm", "--model", "minigpt")   # PROFILE has load / infer phases
    assert "--concurrent" in _err(capsys, *ok, "--concurrent", "spinner")
    assert "--soak-minutes" in _err(capsys, *ok, "--soak-minutes", "1")
    run.parse_args([*ok, "--frames", "30", "--serve", "10"])      # ignored with a log line, not an error


def test_mission_profile_errors_are_argparse_errors(capsys, tmp_path):
    ok = ["--sampler", "monsoon", "--layer-hooks", "off", "--mission"]
    assert "--mission" in _err(capsys, *ok, str(tmp_path / "nope.json"))
    f = tmp_path / "bad.json"
    f.write_text(json.dumps({"phases": [{"kind": "infer", "model": "x", "n_images": 1}]}))
    assert "no earlier load" in _err(capsys, *ok, str(f))
    f.write_text("{not json")
    assert "--mission" in _err(capsys, *ok, str(f))


@pytest.mark.parametrize("part", matrix_v5.PARTS)
def test_every_v5_cell_parses_with_run_parse_args(part, monkeypatch):
    monkeypatch.chdir(ROOT)           # --mission host/missions/P*.json is relative to the repo root
    for r in matrix_v5.cells(part):
        a = run.parse_args(r["args"])
        assert a.sampler == "monsoon" and a.layer_hooks == "off" and a.cpu_mhz == r["cpu_mhz"]
        if r["family"] == "mission":
            assert a.mission_profile["name"] == r["cell_id"].split("_")[1] and a.frames == 1 and a.serve == 0
            first = next(p for p in mission.expand(a.mission_profile) if p["kind"] == "load")
            assert a.model == first["model"] and a.imgsz == first["imgsz"]
        else:
            assert a.mission is None and a.serve == 10


# ---- R7 camera and radio phases ----------------------------------------------------------------
CAM = {"kind": "camera", "duration_s": 2.0, "fps": 5}
RADIO_IDLE = {"kind": "radio", "duration_s": 3.0, "mode": "idle"}
RADIO_TX = {"kind": "radio", "duration_s": 2.0, "mode": "tx", "target": "10.0.0.5:9000", "mbps": 1.0}


class FakeCamera:
    def __init__(self, clock, fail_start=False, warm_s=0.0, frame_s=0.01):
        self.clock, self.fail_start, self.events, self.warm_s, self.frame_s = clock, fail_start, [], warm_s, frame_s

    def start(self):
        if self.fail_start:
            raise RuntimeError("no camera")
        self.events.append("start")
        self.clock.t += self.warm_s       # the Picamera2 warm-up + AE/AWB lock
        return {}

    def frames(self):
        while True:
            self.clock.t += self.frame_s  # the capture itself
            yield object()

    def stop(self):
        self.events.append("stop")


class FakeNet:
    """sysfs / ip / iw as the radio phase sees them: wlan0 state, SSID, the device the route uses and the tx byte counters."""
    def __init__(self):
        self.state, self.ssid, self.route, self.bound, self.bind_ok = "up", "labap", "wlan0", None, True
        self.tx = {"wlan0": 1000, "eth0": 5000}

    def sysfs(self, path):
        if path.endswith("/operstate"):
            return self.state
        for d in self.tx:
            if path == f"/sys/class/net/{d}/statistics/tx_bytes":
                return str(self.tx[d])
        return None

    def cmd(self, argv):
        if argv[0] == "iw":
            return None if self.ssid is None else f"Connected to aa:bb\n\tSSID: {self.ssid}\n"
        if argv[:3] == ["ip", "route", "get"]:
            return None if self.route is None else f"{argv[3]} dev {self.route} src 10.0.0.2 uid 1000\n"
        return None


@pytest.fixture(autouse=True)
def net(monkeypatch):
    n = FakeNet()
    global NET
    NET = n
    monkeypatch.setattr(mission, "_sysfs", n.sysfs)
    monkeypatch.setattr(mission, "_cmd", n.cmd)
    return n


NET = None


class FakeSocket:
    def __init__(self, clock, fail_after=None):
        self.sent, self.clock, self.fail_after, self.closed, self.opts = [], clock, fail_after, False, []

    def setsockopt(self, level, opt, value):
        if not NET.bind_ok:
            raise PermissionError("Operation not permitted")
        self.opts.append(value)
        NET.bound = value.decode()

    def sendto(self, data, addr):
        if self.fail_after is not None and len(self.sent) >= self.fail_after:
            raise OSError("Network is unreachable")
        self.sent.append((len(data), addr))
        NET.tx[NET.bound or NET.route or "eth0"] += len(data) + 28        # the interface the packet really leaves over
        return len(data)

    def close(self):
        self.closed = True


def _run_periph(items, cam=None, sock=None, thermal=lambda: None):
    clock = cam.clock if cam else sock.clock if sock else Clock()     # a fake that charges time shares the mission's clock
    clock.sleeps = []
    sampler, phase = FakeSampler(), {"name": "init"}
    cam = cam or FakeCamera(clock)
    sock = sock or FakeSocket(clock)
    order = cam.order = []                # call order across the sampler, the camera and the socket
    real_marker = sampler.marker
    sampler.marker = lambda name: (order.append("marker"), real_marker(name))[1]
    recs = mission.run_mission(items, SimpleNamespace(imgsz=1, model="m"), sampler, None, {}, thermal, phase,
                               SimpleNamespace(info=lambda m: None), sleep=clock.sleep, clock=clock,
                               camera_factory=lambda: (order.append("camera"), cam)[1],
                               socket_factory=lambda: (order.append("socket"), sock)[1])
    return recs, sampler, phase, clock, cam, sock


def test_validate_accepts_camera_and_radio_phases():
    mission.validate({"phases": [CAM, RADIO_IDLE, RADIO_TX, {"kind": "repeat", "times": 2, "phases": [CAM]}]})


@pytest.mark.parametrize("bad,match", [
    ({"kind": "camera", "duration_s": 2.0}, "missing fps"),
    ({"kind": "camera", "duration_s": 2.0, "fps": 0}, "fps"),
    ({"kind": "camera", "fps": 5}, "duration_s"),
    ({"kind": "radio", "duration_s": 1.0, "mode": "rx"}, "mode"),
    ({"kind": "radio", "duration_s": 1.0}, "mode"),
    ({"kind": "radio", "duration_s": 1.0, "mode": "tx", "mbps": 1.0}, "target"),
    ({"kind": "radio", "duration_s": 1.0, "mode": "tx", "target": "nohostport", "mbps": 1.0}, "host:port"),
    ({"kind": "radio", "duration_s": 1.0, "mode": "tx", "target": "h:99999", "mbps": 1.0}, "host:port"),
    ({"kind": "radio", "duration_s": 1.0, "mode": "tx", "target": "h:9"}, "mbps"),
    ({"kind": "radio", "duration_s": 1.0, "mode": "tx", "target": "h:9", "mbps": 0}, "mbps"),
])
def test_validate_rejects_bad_camera_and_radio_phases(bad, match):
    _bad({"phases": [bad]}, match)


def test_camera_phase_holds_fps_and_writes_marker():
    recs, sampler, phase, clock, cam, _ = _run_periph(mission.expand({"phases": [CAM]}))
    r = recs[0]
    assert sampler.markers == ["mission:0:camera"] and phase["name"] == "mission:0:camera"
    assert cam.events == ["start", "stop"]
    assert r["kind"] == "camera" and r["fps"] == 5 and r["frames"] == 10
    assert r["wall_s"] == pytest.approx(2.0, abs=0.02) and r["achieved_fps"] == pytest.approx(5.0, rel=0.02)


def test_camera_opens_and_warms_up_inside_the_window_and_records_offsets():
    clock = Clock()
    clock.sleeps = []
    cam = FakeCamera(clock, warm_s=2.5)
    recs, sampler, _, _, cam, _ = _run_periph(mission.expand({"phases": [{"kind": "camera", "duration_s": 6.0, "fps": 5}]}), cam=cam)
    r = recs[0]
    assert cam.order == ["marker", "camera"]                   # the marker comes first, the camera is built after it
    assert cam.events == ["start", "stop"]
    assert r["open_s"] == pytest.approx(0.0) and r["warm_s"] == pytest.approx(2.5)
    assert r["capture_s"] == pytest.approx(6.0, abs=0.02) and r["wall_s"] == pytest.approx(6.0, abs=0.02)
    assert r["frames"] in (17, 18) and r["achieved_fps"] == pytest.approx(5.0, rel=0.06)   # steady capture only: the warm-up is not in the rate


def test_camera_warmup_longer_than_the_phase_fails_clearly():
    clock = Clock()
    clock.sleeps = []
    with pytest.raises(RuntimeError, match=r"mission:0:camera.*warm-up.*2\.5.*duration_s 2"):
        _run_periph(mission.expand({"phases": [CAM]}), cam=FakeCamera(clock, warm_s=2.5))


def test_radio_tx_socket_is_created_after_the_marker():
    recs, _, _, _, cam, _ = _run_periph(mission.expand({"phases": [RADIO_TX]}))
    assert cam.order == ["marker", "socket"]


def test_radio_tx_slow_sends_are_recorded_as_a_rate_shortfall():
    clock = Clock()
    clock.sleeps = []

    class SlowSocket(FakeSocket):
        def sendto(self, data, addr):
            clock.t += 0.02            # each send takes 20 ms: ~0.48 Mbit/s at most against 1.0 asked
            return super().sendto(data, addr)

    recs, *_ = _run_periph(mission.expand({"phases": [RADIO_TX]}), sock=SlowSocket(clock))
    r = recs[0]
    assert r["rate_ok"] is False and r["pacing_err_pct"] < -5
    assert r["pacing_err_pct"] == pytest.approx((r["achieved_mbps"] - 1.0) / 1.0 * 100.0, abs=0.5)
    ok, *_ = _run_periph(mission.expand({"phases": [RADIO_TX]}))
    assert ok[0]["rate_ok"] is True and abs(ok[0]["pacing_err_pct"]) <= 5
    sf = mission.shortfalls(recs + ok[0:1])
    assert sf["radio_rate_shortfall"] == ["mission:0:radio"] and sf["camera_fps_shortfall"] == []


def test_camera_fps_shortfall_is_recorded():
    clock = Clock()
    clock.sleeps = []
    recs, *_ = _run_periph(mission.expand({"phases": [CAM]}), cam=FakeCamera(clock, frame_s=0.5))   # 2 fps against 5
    assert recs[0]["fps_ok"] is False and recs[0]["achieved_fps"] == pytest.approx(2.0, rel=0.1)
    ok, *_ = _run_periph(mission.expand({"phases": [CAM]}))
    assert ok[0]["fps_ok"] is True
    assert mission.shortfalls(recs)["camera_fps_shortfall"] == ["mission:0:camera"]


def test_tx_thermal_check_is_throttled_to_once_a_second():
    checks = []
    clock_box = []
    recs, _, _, clock, _, sock = _run_periph(mission.expand({"phases": [RADIO_TX]}), thermal=lambda: checks.append(1))
    assert len(sock.sent) > 100 and len(checks) <= 1 + 2 + 2          # 2 s phase: the pre-phase check plus ~1 per second


def test_camera_phase_failure_is_a_clear_error_and_stops_the_camera():
    clock = Clock()
    clock.sleeps = []
    with pytest.raises(RuntimeError, match=r"mission:0:camera.*cannot open the camera.*no camera"):
        _run_periph(mission.expand({"phases": [CAM]}), cam=FakeCamera(clock, fail_start=True))


def test_camera_import_failure_is_a_clear_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "picamera2", None)         # import picamera2 raises ImportError
    sys.modules.pop("cam", None)
    with pytest.raises(RuntimeError, match="Picamera2"):
        mission._default_camera()


def test_radio_idle_sleeps_with_no_socket():
    recs, sampler, _, clock, _, sock = _run_periph(mission.expand({"phases": [RADIO_IDLE]}))
    r = recs[0]
    assert sampler.markers == ["mission:0:radio"] and sock.sent == []
    assert r["mode"] == "idle" and r["bytes_sent"] == 0 and r["wall_s"] == pytest.approx(3.0)


def test_radio_tx_streams_paced_udp_and_records_bytes():
    recs, _, _, clock, _, sock = _run_periph(mission.expand({"phases": [RADIO_TX]}))
    r = recs[0]
    assert r["mode"] == "tx" and r["target"] == "10.0.0.5:9000" and r["mbps"] == 1.0
    assert all(a == ("10.0.0.5", 9000) for _, a in sock.sent)
    assert r["bytes_sent"] == sum(n for n, _ in sock.sent) == r["datagrams"] * mission.UDP_PAYLOAD
    assert r["wall_s"] == pytest.approx(2.0, abs=0.05)
    assert r["achieved_mbps"] == pytest.approx(1.0, rel=0.02) and sock.closed


def test_radio_tx_socket_error_fails_the_phase_clearly():
    clock = Clock()
    clock.sleeps = []
    sock = FakeSocket(clock, fail_after=3)
    with pytest.raises(RuntimeError, match=r"mission:0:radio.*10.0.0.5:9000.*Network is unreachable"):
        _run_periph(mission.expand({"phases": [RADIO_TX]}), sock=sock)
    assert sock.closed


def test_radio_needs_allow_wifi_and_is_flagged(capsys, tmp_path):
    f = tmp_path / "r.json"
    f.write_text(json.dumps({"phases": [RADIO_IDLE]}))
    ok = ["--sampler", "monsoon", "--layer-hooks", "off", "--mission", str(f)]
    assert "--allow-wifi" in _err(capsys, *ok)
    a = run.parse_args([*ok, "--allow-wifi"])
    assert a.allow_wifi and mission.kinds_in(a.mission_profile["phases"]) >= {"radio"}
    g = tmp_path / "c.json"
    g.write_text(json.dumps({"phases": [CAM]}))
    a = run.parse_args(["--sampler", "monsoon", "--layer-hooks", "off", "--mission", str(g)])   # camera needs no wifi
    assert not a.allow_wifi and run.parse_args([]).allow_wifi is False
    assert mission.kinds_in([{"kind": "repeat", "times": 2, "phases": [RADIO_TX]}]) == {"repeat", "radio"}


def test_camera_phase_records_the_camera_capture_metadata():
    clock = Clock()
    cam = FakeCamera(clock)
    meta = {"frame_duration_ms": 200.0, "exposure_ms": 66.7, "analogue_gain": 16.0}
    cam.start = lambda: (cam.events.append("start"), meta)[1]
    recs, *_ = _run_periph(mission.expand({"phases": [CAM]}), cam=cam)
    r = recs[0]
    assert (r["frame_duration_ms"], r["exposure_ms"], r["analogue_gain"]) == (200.0, 66.7, 16.0)


# ---- Ruling 35: the radio traffic must leave over wlan0, and the run proves it
def test_radio_tx_binds_to_wlan0_and_records_the_link(net):
    recs, *_ , sock = _run_periph(mission.expand({"phases": [RADIO_TX]}))
    r = recs[0]
    assert sock.opts == [b"wlan0"] and r["bound_dev"] == "wlan0" and r["egress_dev"] == "wlan0"
    assert (r["wlan0_state"], r["ssid"]) == ("up", "labap")
    assert r["wlan0_tx_bytes"] >= r["bytes_sent"] > 0 and r["eth0_tx_bytes"] == 0 and r["rate_ok"] is True
    sf = mission.shortfalls(recs)
    assert sf["radio_link_fault"] == [] and sf["radio_links"][0]["ssid"] == "labap" and sf["radio_links"][0]["wlan0_tx_bytes"] > 0


def test_radio_tx_fails_when_it_cannot_bind_and_the_route_is_ethernet(net):
    net.bind_ok, net.route = False, "eth0"
    with pytest.raises(RuntimeError, match=r"cannot bind.*wlan0.*eth0"):
        _run_periph(mission.expand({"phases": [RADIO_TX]}))


def test_radio_tx_without_bind_is_allowed_when_the_route_is_wlan0(net):
    net.bind_ok = False
    recs, *_ = _run_periph(mission.expand({"phases": [RADIO_TX]}))
    assert recs[0]["bound_dev"] is None and recs[0]["egress_dev"] == "wlan0" and recs[0]["rate_ok"] is True


def test_radio_tx_with_wlan0_down_is_not_rate_ok_and_is_a_link_fault(net):
    net.state = "down"
    recs, *_ = _run_periph(mission.expand({"phases": [RADIO_TX]}))
    r = recs[0]
    assert r["rate_ok"] is False and "operstate" in r["reason"]
    sf = mission.shortfalls(recs)
    assert sf["radio_link_fault"] == ["mission:0:radio"] and sf["radio_rate_shortfall"] == ["mission:0:radio"]


def test_radio_tx_whose_bytes_did_not_move_the_wlan0_counter_is_not_rate_ok(net, monkeypatch):
    monkeypatch.setattr(net, "sysfs", lambda p: net.state if p.endswith("operstate") else "1000" if "wlan0" in p else "5000")
    monkeypatch.setattr(mission, "_sysfs", net.sysfs)
    recs, *_ = _run_periph(mission.expand({"phases": [RADIO_TX]}))
    assert recs[0]["rate_ok"] is False and "tx counter" in recs[0]["reason"]


def test_radio_idle_needs_wlan0_up_and_records_ssid(net):
    ok, *_ = _run_periph(mission.expand({"phases": [RADIO_IDLE]}))
    assert ok[0]["rate_ok"] is True and ok[0]["ssid"] == "labap" and ok[0]["wlan0_state"] == "up"
    net.state = "down"
    bad, *_ = _run_periph(mission.expand({"phases": [RADIO_IDLE]}))
    assert bad[0]["rate_ok"] is False and "not associated" in bad[0]["reason"]
    assert mission.shortfalls(bad)["radio_link_fault"] == ["mission:0:radio"]


def test_radio_probes_tolerate_missing_tools(net):
    net.ssid, net.route = None, None
    recs, *_ = _run_periph(mission.expand({"phases": [RADIO_TX]}))
    assert recs[0]["ssid"] is None and recs[0]["egress_dev"] is None and recs[0]["bound_dev"] == "wlan0"


def test_load_phase_rejects_a_per_phase_quant():
    """M1: the Pi runtime loads every model at the cell's --quant; a per-phase quant would silently run fp32."""
    with pytest.raises(ValueError, match=r"per-phase quant is not supported by the Pi runtime; use the cell's --quant"):
        mission.validate({"phases": [{"kind": "load", "model": "torchvision:resnet18", "imgsz": 224, "quant": "int8"}]})
    mission.validate({"phases": [{"kind": "load", "model": "torchvision:resnet18", "imgsz": 224}]})


# ---- R7 Phase 7 Task 1: the `generate` phase ------------------------------------------------------
GEN = {"kind": "generate", "model": "hf-config:tiny", "prompt_tokens": 8, "new_tokens": 4}


def test_validate_accepts_generate_and_kinds_in_reports_it():
    mission.validate({"phases": [GEN, {"kind": "repeat", "times": 2, "phases": [{**GEN, "requests": 3, "gap_s": 0.5}]}]})
    assert "generate" in mission.kinds_in([{"kind": "repeat", "times": 1, "phases": [GEN]}])
    assert mission.expand({"phases": [GEN]})[0]["label"] == "mission:0:generate"


@pytest.mark.parametrize("bad,match", [
    ({**GEN, "prompt_tokens": 0}, "prompt_tokens"),
    ({**GEN, "new_tokens": 1.5}, "new_tokens"),
    ({**GEN, "requests": -1}, "requests"),
    ({**GEN, "gap_s": -1}, "gap_s"),
    ({k: v for k, v in GEN.items() if k != "model"}, "needs a model"),
    ({**GEN, "model": ""}, "needs a model"),
    ({**GEN, "quant": "fp32"}, "quant is not supported"),
    ({k: v for k, v in GEN.items() if k != "prompt_tokens"}, "missing prompt_tokens"),
])
def test_validate_rejects_bad_generate_phases(bad, match):
    _bad({"phases": [bad]}, match)


class FakeLM:
    def __init__(self, log, clock):
        self.log, self.clock = log, clock
        self.step = lambda name: __import__("contextlib").nullcontext()

    def generate_request(self, p, n):
        self.log.append(("gen", p, n))
        self.clock.t += 0.5
        return 12.5, 3.25


def _run_gen(phases, model="hf-config:tiny", seq=256):
    clock = Clock()
    clock.sleeps = []
    log, sampler, phase, steps = [], FakeSampler(), {"name": "init"}, []
    task = FakeLM(log, clock)
    import contextlib

    @contextlib.contextmanager
    def step(name):
        steps.append(name)
        yield
    task.step = step
    args = SimpleNamespace(imgsz=1, model=model, seq=seq)
    checks = []
    recs = mission.run_mission(mission.expand({"phases": phases}), args, sampler, None, {model: task},
                               lambda: checks.append(1), phase, SimpleNamespace(info=lambda m: None),
                               sleep=clock.sleep, clock=clock)
    return recs, log, steps, checks, clock


def test_generate_phase_calls_generate_request_r_times_and_records():
    recs, log, steps, checks, clock = _run_gen([{**GEN, "requests": 3}])
    assert log == [("gen", 8, 4)] * 3 and steps == []
    r = recs[0]
    assert (r["kind"], r["requests"], r["prompt_tokens"], r["new_tokens"], r["gap_s"]) == ("generate", 3, 8, 4, 0.0)
    assert r["prefill_ms"] == [12.5] * 3 and r["decode_ms_per_token"] == [3.25] * 3
    assert r["wall_s"] == pytest.approx(1.5) and len(checks) >= 1 + 3     # thermal before the phase and before every request


def test_generate_defaults_to_one_request_and_a_gap_adds_the_idle_step():
    recs, log, steps, checks, clock = _run_gen([GEN])
    assert recs[0]["requests"] == 1 and len(log) == 1
    recs, log, steps, checks, clock = _run_gen([{**GEN, "requests": 2, "gap_s": 5}])
    assert steps == ["idle_between_requests"] * 2 and clock.sleeps == [5.0, 5.0] and recs[0]["gap_s"] == 5


def test_generate_model_mismatch_and_prompt_over_seq_raise_naming_the_label():
    with pytest.raises(RuntimeError, match="mission:1:generate.*hf-config:other"):
        _run_gen([{"kind": "idle", "duration_s": 0}, {**GEN, "model": "hf-config:other"}])
    with pytest.raises(RuntimeError, match="mission:0:generate.*prompt_tokens"):
        _run_gen([{**GEN, "prompt_tokens": 300}], seq=256)


def test_shortfalls_and_meta_work_for_generate_records():
    recs, *_ = _run_gen([GEN])
    s = mission.shortfalls(recs)
    assert s["radio_rate_shortfall"] == [] and s["camera_fps_shortfall"] == []


def _gen_file(tmp_path, phases):
    f = tmp_path / "g.json"
    f.write_text(json.dumps({"name": "G", "phases": phases}))
    return str(f)


def test_mission_lm_accepts_idle_generate_camera_radio(tmp_path):
    f = _gen_file(tmp_path, [{"kind": "idle", "duration_s": 1}, GEN, {"kind": "camera", "duration_s": 3, "fps": 5}])
    a = run.parse_args(["--mission", f, "--sampler", "monsoon", "--layer-hooks", "off", "--task", "lm",
                        "--model", "hf-config:tiny"])
    assert a.task == "lm" and a.mission_profile["phases"][1]["kind"] == "generate"


def test_mission_lm_refuses_load_and_infer_and_image_refuses_generate(capsys, tmp_path):
    ok = ["--sampler", "monsoon", "--layer-hooks", "off", "--mission"]
    lm = ["--task", "lm", "--model", "hf-config:tiny"]
    f = _gen_file(tmp_path, [{"kind": "load", "model": "m", "imgsz": 64}])
    assert "'load'" in _err(capsys, *ok, f, *lm)
    f = _gen_file(tmp_path, [{"kind": "load", "model": "m", "imgsz": 64}, {"kind": "infer", "model": "m", "n_images": 1}])
    assert "'load'" in _err(capsys, *ok, f, *lm)
    f = _gen_file(tmp_path, [GEN])
    assert "'generate'" in _err(capsys, *ok, f)                         # default --task image
    assert "--frames-by-mode" in _err(capsys, *ok, f, *lm, "--frames-by-mode", "decode=5")
