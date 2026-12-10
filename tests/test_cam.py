# tests/test_cam.py -- src/cam.py Camera against a fake Picamera2 (no camera on the NUC; Ruling 38).
import os
import sys
import types

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import pytest
import mission_profile as mission


class FakePicam2:
    last = None

    def __init__(self):
        FakePicam2.last = self
        self.calls, self.config = [], None

    def create_still_configuration(self, **kw):
        self.calls.append(("still", kw))
        return {"kind": "still", **kw}

    def create_video_configuration(self, **kw):
        self.calls.append(("video", kw))
        return {"kind": "video", **kw}

    def configure(self, c):
        self.config = c

    def start(self):
        pass

    def capture_array(self):
        return b""

    def set_controls(self, c):
        pass

    def capture_metadata(self):
        return {"ExposureTime": 33000, "AnalogueGain": 16.0, "FrameDuration": 33333}

    def stop(self):
        pass

    def close(self):
        pass


@pytest.fixture
def cam_mod(monkeypatch):
    monkeypatch.setitem(sys.modules, "picamera2", types.SimpleNamespace(Picamera2=FakePicam2))
    sys.modules.pop("cam", None)
    import cam
    yield cam
    sys.modules.pop("cam", None)


def test_fps_selects_a_video_configuration_with_a_fixed_frame_duration(cam_mod):
    c = cam_mod.Camera(size=(640, 480), warmup_s=0, fps=30)
    kind, kw = FakePicam2.last.calls[0]
    assert kind == "video" and kw["main"] == {"size": (640, 480), "format": "RGB888"}
    assert kw["controls"] == {"FrameDurationLimits": (33333, 33333)}
    assert cam_mod.Camera(warmup_s=0, fps=5) and FakePicam2.last.calls[0][1]["controls"]["FrameDurationLimits"] == (200000, 200000)


def test_no_fps_keeps_the_still_configuration(cam_mod):
    cam_mod.Camera(warmup_s=0)
    kind, kw = FakePicam2.last.calls[0]
    assert kind == "still" and "controls" not in kw


def test_start_records_frame_duration_exposure_and_gain(cam_mod):
    meta = cam_mod.Camera(warmup_s=0, fps=30).start()
    assert meta["frame_duration_ms"] == pytest.approx(33.333) and meta["exposure_ms"] == pytest.approx(33.0)
    assert meta["analogue_gain"] == 16.0


def test_default_camera_passes_the_phase_fps(monkeypatch):
    got = {}
    monkeypatch.setitem(sys.modules, "cam", types.SimpleNamespace(Camera=lambda **kw: got.update(kw)))
    mission._default_camera(15.0)
    assert got == {"size": (640, 480), "fps": 15.0}
