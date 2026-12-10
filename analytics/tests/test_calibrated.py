"""R7 calibrated tier: timing files (r7-timing-1), energy per image = measured latency x predicted power, the band, the clock
transfer, the timing-scale calibration file, and `mission-predict --timing` on the frozen synthetic bundle."""
import hashlib
import json

import numpy as np
import pytest

import calibrated
import cli
import lockbox as lb
import lockbox4
import lockbox5
import mission
import settings
import static
from test_lockbox4 import Fake, _static_table
from test_lockbox5 import frozen  # noqa: F401  (fixture)


def timing_doc(model="torchvision:resnet18", imgsz=224, quant="fp32", mean=80.0, median=79.0, mhz=2400, arm_max=2400,
               started="2026-12-01T10:00:00+00:00", refused=False, schema="r7-timing-1", threads=4, batch=1):
    return {"schema": schema, "model": model, "task": "image", "imgsz": imgsz, "quant": quant, "check_image": None, "threads": threads,
            "batch": batch, "cpu_mhz_requested": mhz, "arm_mhz_max": arm_max, "refused": refused,
            "refused_reason": "throttled" if refused else None, "started_utc": started,
            "latency_ms_per_image": {"mean": mean, "median": median, "p90": mean + 3, "p95": mean + 4, "n": 50}}


def write(tmp_path, name, doc):
    p = tmp_path / name
    p.write_text(json.dumps(doc))
    return p


# ------------------------------------------------------------------ timing files

def test_load_timing_reads_mean_and_median_and_hashes(tmp_path):
    p = write(tmp_path, "a.json", timing_doc())
    rec = calibrated.load_timing([p])[("resnet18", 224, "fp32")]
    assert rec.t_mean_ms == 80.0 and rec.t_median_ms == 79.0 and rec.clock_mhz == 2400
    assert rec.source == str(p) and rec.sha256 == hashlib.sha256(p.read_bytes()).hexdigest()


def test_load_timing_unpinned_clock_is_the_nearest_of_the_three(tmp_path):
    p = write(tmp_path, "a.json", timing_doc(mhz=None, arm_max=2312))
    assert calibrated.load_timing([p])[("resnet18", 224, "fp32")].clock_mhz == 2400
    p = write(tmp_path, "b.json", timing_doc(mhz=None, arm_max=1620, imgsz=160))
    assert calibrated.load_timing([p])[("resnet18", 160, "fp32")].clock_mhz == 1500


def test_load_timing_skips_refused_and_foreign_files_with_warnings(tmp_path):
    write(tmp_path, "ok.json", timing_doc(imgsz=224))
    write(tmp_path, "bad.json", timing_doc(imgsz=160, refused=True))
    write(tmp_path, "other.json", timing_doc(imgsz=96, schema="something-else"))
    (tmp_path / "broken.json").write_text("{nope")
    warns = []
    out = calibrated.load_timing([tmp_path], warnings=warns)       # a directory: every *.json in it
    assert set(out) == {("resnet18", 224, "fp32")}
    assert len(warns) == 3 and any("refused" in w and "bad.json" in w for w in warns)


def test_load_timing_latest_started_wins_per_key_and_clock(tmp_path):
    write(tmp_path, "old.json", timing_doc(mean=90.0, started="2026-12-01T10:00:00+00:00"))
    write(tmp_path, "new.json", timing_doc(mean=70.0, started="2026-12-02T10:00:00+00:00"))
    write(tmp_path, "older_name_z.json", timing_doc(mean=95.0, started="2026-11-30T10:00:00+00:00"))
    assert calibrated.load_timing([tmp_path])[("resnet18", 224, "fp32")].t_mean_ms == 70.0


def test_load_timing_prefers_the_wanted_clock_over_a_later_file(tmp_path):
    write(tmp_path, "a.json", timing_doc(mean=70.0, mhz=2000, arm_max=2000, started="2026-12-02T10:00:00+00:00"))
    write(tmp_path, "b.json", timing_doc(mean=80.0, mhz=2400, started="2026-12-01T10:00:00+00:00"))
    assert calibrated.load_timing([tmp_path], prefer_mhz=2400)[("resnet18", 224, "fp32")].t_mean_ms == 80.0
    assert calibrated.load_timing([tmp_path])[("resnet18", 224, "fp32")].t_mean_ms == 70.0


def test_load_timing_nearest_clock_ties_higher_then_latest(tmp_path):
    write(tmp_path, "a.json", timing_doc(mean=60.0, mhz=1500, arm_max=1500))
    write(tmp_path, "b.json", timing_doc(mean=80.0, mhz=2400, started="2026-11-01T10:00:00+00:00"))
    key = ("resnet18", 224, "fp32")
    assert calibrated.load_timing([tmp_path], prefer_mhz=2000)[key].t_mean_ms == 80.0     # 2400 is 400 MHz away, 1500 is 500
    assert calibrated.load_timing([tmp_path], prefer_mhz="ondemand")[key].clock_mhz == 2400
    assert calibrated.load_timing([tmp_path], prefer_mhz=1500)[key].clock_mhz == 1500
    write(tmp_path, "c.json", timing_doc(mean=81.0, mhz=2400, started="2026-11-01T10:00:00.5+00:00"))
    assert calibrated.load_timing([tmp_path], prefer_mhz=2400)[key].t_mean_ms == 81.0     # parsed timestamps, latest wins


def test_only_a_1500_timing_for_ondemand_is_clock_transferred():
    ctx = make_ctx()
    _, notes = calibrated.predict_per_image_calibrated(ctx, [("resnet18", 224)], "ondemand",
                                                       {("resnet18", 224, "fp32"): rec(clock=1500)}, (Fake(1.0), 0.2), CAL)
    assert any("clock-transferred latency (timed at 1500 MHz)" in f for f in notes["flags"])


def test_timing_record_carries_threads_and_batch(tmp_path):
    p = write(tmp_path, "a.json", timing_doc())
    rec = calibrated.load_timing([p])[("resnet18", 224, "fp32")]
    assert (rec.threads, rec.batch) == (4, 1)


def test_load_timing_skips_files_outside_the_frozen_config_with_a_warning(tmp_path):
    """The frozen power model covers threads 4, batch 1 only (lockbox4.FIXED): other timings are skipped, not used."""
    write(tmp_path, "ok.json", timing_doc(imgsz=224))
    write(tmp_path, "t2.json", timing_doc(imgsz=160, threads=2))
    write(tmp_path, "b8.json", timing_doc(imgsz=96, batch=8))
    warns = []
    out = calibrated.load_timing([tmp_path], warnings=warns)
    assert set(out) == {("resnet18", 224, "fp32")}
    assert len(warns) == 2 and any("t2.json" in w and "threads" in w for w in warns) and any("b8.json" in w and "batch" in w for w in warns)


def test_load_timing_by_clock_keeps_every_clock_and_the_latest_per_clock(tmp_path):
    write(tmp_path, "a.json", timing_doc(mean=80.0, mhz=2400))
    write(tmp_path, "b.json", timing_doc(mean=120.0, mhz=1500, arm_max=1500))
    write(tmp_path, "c.json", timing_doc(mean=79.0, mhz=2400, started="2026-12-02T10:00:00+00:00"))
    out = calibrated.load_timing_by_clock([tmp_path])
    key = ("resnet18", 224, "fp32")
    assert set(out) == {(key, 2400), (key, 1500)} and out[(key, 2400)].t_mean_ms == 79.0


def test_non_fp32_timing_warns_that_the_model_stays_blind(tmp_path):
    p = write(tmp_path, "q.json", timing_doc(quant="int8"))
    warns = []
    calibrated.load_timing([p], warnings=warns)
    assert warns == [f"{p}: quant int8 timings are not used yet (fp32 only); resnet18 stays blind"]


def test_int8_timings_are_loaded_only_with_the_opt_in_quants(tmp_path):
    """B1: `quants` defaults to fp32 (today's behaviour, the warning above); the R7 path opts the int8 variants in, keyed by the file's
    quant string."""
    write(tmp_path, "f.json", timing_doc(quant="fp32"))
    write(tmp_path, "s.json", timing_doc(quant="int8-static", mean=50.0))
    write(tmp_path, "d.json", timing_doc(quant="int8-dynamic", mean=60.0))
    warns = []
    assert set(calibrated.load_timing([tmp_path], warnings=warns)) == {("resnet18", 224, "fp32")} and len(warns) == 2
    q = ("fp32", "int8-static", "int8-dynamic")
    warns = []
    out = calibrated.load_timing([tmp_path], warnings=warns, quants=q)
    assert set(out) == {("resnet18", 224, "fp32"), ("resnet18", 224, "int8-static"), ("resnet18", 224, "int8-dynamic")} and warns == []
    assert out[("resnet18", 224, "int8-static")].t_mean_ms == 50.0
    by = calibrated.load_timing_by_clock([tmp_path], quants=q)
    assert {k for k, _ in by} == set(out)
    assert set(calibrated.load_timing_by_clock([tmp_path])) == {(("resnet18", 224, "fp32"), 2400)}
    warns = []
    assert set(calibrated.load_timing([tmp_path], warnings=warns, quants=("fp32", "int8-static"))) == {
        ("resnet18", 224, "fp32"), ("resnet18", 224, "int8-static")} and len(warns) == 1


def test_unknown_torchvision_name_maps_to_itself(tmp_path):
    assert mission.short_model("torchvision:not_in_keys_xyz") == "not_in_keys_xyz"
    assert mission.short_model("torchvision:resnet18") == "resnet18" and mission.short_model("yolo11n.pt") == "yolo11n"
    p = write(tmp_path, "a.json", timing_doc(model="torchvision:not_in_keys_xyz"))
    assert ("not_in_keys_xyz", 224, "fp32") in calibrated.load_timing([p])


# ------------------------------------------------------------------ calibration file

def test_timing_calibration_absent_is_uncalibrated(tmp_path):
    c = calibrated.load_timing_calibration(tmp_path / "none.json")
    assert c["scale"] == 1.0 and c["rel"] == calibrated.LATENCY_TRANSFER_REL == 0.03 and c["sha256"] is None
    assert calibrated.UNCALIBRATED_FLAG == "timing scale uncalibrated" and c["flags"] == [calibrated.UNCALIBRATED_FLAG]


def test_timing_calibration_present(tmp_path):
    p = write(tmp_path, "c.json", {"scale": 1.015, "rel": 0.02, "note": "x"})
    c = calibrated.load_timing_calibration(p)
    assert c["scale"] == 1.015 and c["rel"] == 0.02 and c["flags"] == [] and c["sha256"] == hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.mark.parametrize("doc", [{"rel": 0.02}, {"scale": 1.0}, {"scale": 0.0, "rel": 0.02}, {"scale": float("nan"), "rel": 0.02},
                                 {"scale": -1.0, "rel": 0.02}, {"scale": 1.0, "rel": -0.01}, {"scale": 1.0, "rel": 1.0},
                                 {"scale": 1.0, "rel": float("inf")}, {"scale": "x", "rel": 0.1}])
def test_timing_calibration_invalid_is_a_lockbox_error(tmp_path, doc):
    p = write(tmp_path, "c.json", doc)
    with pytest.raises(lb.LockboxError, match="c.json"):
        calibrated.load_timing_calibration(p)


# ------------------------------------------------------------------ arithmetic with fake models

class Lat:
    """Latency model: ms = k(clock) x GMACs, the clock read from the feature row."""

    def predict(self, f):
        k = {1500: 40.0, 2000: 30.0, 2400: 24.0}
        return np.array([k[int(c)] for c in f["cpu_mhz"]]) * np.asarray(f["macs_total"], float) / 1e9


def make_ctx():
    st = _static_table()
    sel = {"energy_mJ": {"model": Fake(40.0), "qcf": 0.1}, "latency_ms": {"model": Lat(), "qcf": 0.1}}
    return lockbox4.Ctx(sel, sel, ["resnet18"], static.model_descriptor(st), 0.0, st, lockbox5.STATIC_DIRS)


def rec(clock=2400, mean=80.0, model="resnet18"):
    return calibrated.TimingRecord(model, 224, "fp32", mean, mean - 1, clock, "x.json", "sha", "2026-12-01T10:00:00+00:00")


CAL = {"scale": 1.0, "rel": 0.03, "sha256": None, "flags": [calibrated.UNCALIBRATED_FLAG]}


def test_latency_clock_ratio_is_the_bundle_latency_ratio():
    ctx = make_ctx()
    assert calibrated.latency_clock_ratio(ctx, "resnet18", 224, 2400, 1500) == pytest.approx(40.0 / 24.0)
    assert calibrated.latency_clock_ratio(ctx, "resnet18", 224, 2000, 2000) == pytest.approx(1.0)


def test_calibrated_energy_is_latency_times_power_with_the_band():
    ctx = make_ctx()
    blind, feats = lockbox5.predict_per_image(ctx, [("resnet18", 224)], 2400)
    P = Fake(1.0).predict(feats)[0]
    out, notes = calibrated.predict_per_image_calibrated(ctx, [("resnet18", 224)], 2400, {("resnet18", 224, "fp32"): rec()},
                                                         (Fake(1.0), 0.2), CAL)
    pi = out[("resnet18", 224)]
    qt = np.log(1.03)
    q = np.hypot(0.2, qt)
    assert pi.tier == "calibrated" and not pi.flagged and pi.novelty == blind[("resnet18", 224)].novelty
    assert pi.t_ms == pytest.approx(80.0) and pi.e_mJ == pytest.approx(80.0 * P)
    assert pi.e_lo_mJ == pytest.approx(pi.e_mJ * np.exp(-q)) and pi.e_hi_mJ == pytest.approx(pi.e_mJ * np.exp(q))
    assert pi.t_lo_ms == pytest.approx(80.0 * np.exp(-qt)) and pi.t_hi_ms == pytest.approx(80.0 * np.exp(qt))
    assert blind[("resnet18", 224)].tier == "blind"
    assert notes["flags"] == [calibrated.UNCALIBRATED_FLAG]


def test_calibration_scale_and_rel_enter_the_latency_and_band():
    ctx = make_ctx()
    cal = {"scale": 1.02, "rel": 0.05, "sha256": "abc", "flags": []}
    out, notes = calibrated.predict_per_image_calibrated(ctx, [("resnet18", 224)], 2400, {("resnet18", 224, "fp32"): rec()},
                                                         (Fake(1.0), 0.2), cal)
    pi = out[("resnet18", 224)]
    assert pi.t_ms == pytest.approx(80.0 * 1.02) and pi.t_hi_ms == pytest.approx(80.0 * 1.02 * 1.05)
    assert notes["flags"] == [] and notes["calibration_sha256"] == "abc"


def test_calibration_offset_is_applied_at_the_timed_clock_before_transfer():
    ctx = make_ctx()
    cal = {"scale": 1.02, "offset_ms": 1.0, "rel": 0.05, "sha256": "abc", "flags": []}
    out, _ = calibrated.predict_per_image_calibrated(ctx, [("resnet18", 224)], 2400, {("resnet18", 224, "fp32"): rec()},
                                                     (Fake(1.0), 0.2), cal)
    assert out[("resnet18", 224)].t_ms == pytest.approx(80.0 * 1.02 + 1.0)
    out, _ = calibrated.predict_per_image_calibrated(ctx, [("resnet18", 224)], 1500, {("resnet18", 224, "fp32"): rec()},
                                                     (Fake(1.0), 0.2), cal)
    assert out[("resnet18", 224)].t_ms == pytest.approx((80.0 * 1.02 + 1.0) * 40.0 / 24.0)


def test_transferred_entry_uses_transfer_rel_band_and_flag_text():
    ctx = make_ctx()
    cal = {"scale": 1.0, "offset_ms": 0.0, "rel": 0.02, "transfer_rel": 0.06, "sha256": "abc", "flags": []}
    t = {("resnet18", 224, "fp32"): rec(clock=2400)}
    out, notes = calibrated.predict_per_image_calibrated(ctx, [("resnet18", 224)], 1500, t, (Fake(1.0), 0.2), cal)
    pi, qt = out[("resnet18", 224)], np.log(1.06)
    assert pi.t_hi_ms == pytest.approx(pi.t_ms * np.exp(qt)) and pi.e_hi_mJ == pytest.approx(pi.e_mJ * np.exp(np.hypot(0.2, qt)))
    assert any("(timed at 2400 MHz) (band from the measured transfer spread)" in f for f in notes["flags"])
    out, notes = calibrated.predict_per_image_calibrated(ctx, [("resnet18", 224)], 2400, t, (Fake(1.0), 0.2), cal)   # not transferred
    assert out[("resnet18", 224)].t_hi_ms == pytest.approx(80.0 * 1.02)
    old = {"scale": 1.0, "rel": 0.02, "sha256": "abc", "flags": []}                    # old-format calibration: rel for transfers
    out, notes = calibrated.predict_per_image_calibrated(ctx, [("resnet18", 224)], 1500, t, (Fake(1.0), 0.2), old)
    pi = out[("resnet18", 224)]
    assert pi.t_hi_ms == pytest.approx(pi.t_ms * 1.02) and not any("measured transfer spread" in f for f in notes["flags"])


def test_clock_transfer_scales_latency_and_flags():
    ctx = make_ctx()
    out, notes = calibrated.predict_per_image_calibrated(ctx, [("resnet18", 224)], 1500,
                                                         {("resnet18", 224, "fp32"): rec(clock=2400)}, (Fake(1.0), 0.2), CAL)
    assert out[("resnet18", 224)].t_ms == pytest.approx(80.0 * 40.0 / 24.0)
    assert any("clock-transferred latency (timed at 2400 MHz)" in f for f in notes["flags"])


def test_blind_novelty_and_flag_carry_over_to_the_calibrated_entry(monkeypatch):
    ctx = make_ctx()
    real = lockbox5.predict_per_image

    def flagged(c, keys, mhz, rig="nov2026"):
        out, feats = real(c, keys, mhz, rig)
        return {k: __import__("dataclasses").replace(v, flagged=True, novelty=2.5) for k, v in out.items()}, feats
    t = {("resnet18", 224, "fp32"): rec()}
    out, notes = calibrated.predict_per_image_calibrated(ctx, [("resnet18", 224)], 2400, t, (Fake(1.0), 0.2), CAL)
    assert not out[("resnet18", 224)].flagged and out[("resnet18", 224)].novelty == 0.0
    assert not any("extrapolated" in f for f in notes["flags"])
    monkeypatch.setattr(lockbox5, "predict_per_image", flagged)
    out, notes = calibrated.predict_per_image_calibrated(ctx, [("resnet18", 224)], 2400, t, (Fake(1.0), 0.2), CAL)
    pi = out[("resnet18", 224)]
    assert pi.flagged and pi.novelty == 2.5 and pi.tier == "calibrated"
    assert "resnet18@224: calibrated latency, but power is extrapolated (novel model or MACs outside training)" in notes["flags"]


def test_keys_without_a_record_are_left_out_and_ondemand_reads_2400():
    ctx = make_ctx()
    out, notes = calibrated.predict_per_image_calibrated(ctx, [("resnet18", 224), ("mnasnet05", 224)], "ondemand",
                                                         {("resnet18", 224, "fp32"): rec()}, (Fake(1.0), 0.2), CAL)
    assert set(out) == {("resnet18", 224)}
    assert not any("clock-transferred" in f for f in notes["flags"])


def test_power_model_record_missing_is_an_error():
    with pytest.raises(lb.LockboxError, match="M4Physics"):
        calibrated.load_power_model({"mode_a": {}})


# ------------------------------------------------------------------ CLI on the frozen synthetic bundle

PROF = {"rig": "nov2026", "cpu_mhz": 2400, "fan_mode": "full", "phases": [
    {"kind": "idle", "duration_s": 60},
    {"kind": "infer", "model": "mbv3", "imgsz": 224, "n_images": 5},
    {"kind": "infer", "model": "resnet18", "imgsz": 224, "n_images": 5}]}


def _per_image_table(out):
    return {l.split()[0]: l for l in out.splitlines() if l.split() and l.split()[0] in ("mbv3", "resnet18") and "224" in l}


def test_cli_mission_predict_timing_marks_only_the_timed_model(frozen, tmp_path, capsys, monkeypatch):  # noqa: F811
    monkeypatch.setattr(calibrated, "TIMING_CALIBRATION", tmp_path / "no_calibration.json")
    p = write(tmp_path, "prof.json", PROF)
    t = write(tmp_path, "t_resnet18.json", timing_doc(mean=100.0))
    assert cli.main(["mission-predict", str(p)]) == 0
    blind = capsys.readouterr().out
    assert "calibrated: measured latency" not in blind
    assert cli.main(["mission-predict", str(p), "--timing", str(t)]) == 0
    out = capsys.readouterr().out
    rows = _per_image_table(out)
    assert "calibrated" in rows["resnet18"] and "blind" in rows["mbv3"]
    assert "calibrated: measured latency on this Pi 5 unit x predicted power (exploratory until lockbox 6)" in out
    assert "flag: timing scale uncalibrated" in out
    b = lockbox5.load_bundle()
    pw, q = calibrated.load_power_model(b["man"])
    _, feats = lockbox5.predict_per_image(b["ctx"], [("resnet18", 224)], 2400)
    e = 100.0 * float(pw.predict(feats)[0])
    assert f"{e:.3f}" in rows["resnet18"] or f"{e:.2f}" in rows["resnet18"] or f"{e:.1f}" in rows["resnet18"]


def test_cli_mission_predict_timing_directory_and_refused(frozen, tmp_path, capsys, monkeypatch):  # noqa: F811
    monkeypatch.setattr(calibrated, "TIMING_CALIBRATION", tmp_path / "no_calibration.json")
    p = write(tmp_path, "prof.json", PROF)
    d = tmp_path / "timings"
    d.mkdir()
    write(d, "a.json", timing_doc(model="yolo11n.pt", imgsz=640, refused=True))
    write(d, "b.json", timing_doc(mean=100.0))
    assert cli.main(["mission-predict", str(p), "--timing", str(d)]) == 0
    cap = capsys.readouterr()
    assert "calibrated" in _per_image_table(cap.out)["resnet18"] and "refused" in cap.err


def test_cli_mission_predict_timing_missing_path_is_an_error(frozen, tmp_path, capsys):  # noqa: F811
    p = write(tmp_path, "prof.json", PROF)
    assert cli.main(["mission-predict", str(p), "--timing", str(tmp_path / "nope.json")]) == 1
    assert "nope.json" in capsys.readouterr().err


def test_timing_calibration_offset_and_transfer_rel_load(tmp_path):
    p = write(tmp_path, "c2.json", {"scale": 1.01, "offset_ms": 0.9, "rel": 0.02, "transfer_rel": 0.06})
    c = calibrated.load_timing_calibration(p)
    assert c["offset_ms"] == 0.9 and c["transfer_rel"] == 0.06
    old = calibrated.load_timing_calibration(write(tmp_path, "c3.json", {"scale": 1.01, "rel": 0.02}))
    assert old["offset_ms"] == 0.0 and old["transfer_rel"] is None
    for bad in ({"offset_ms": 80.0}, {"offset_ms": float("nan")}, {"transfer_rel": 1.0}, {"transfer_rel": -0.1}):
        with pytest.raises(lb.LockboxError):
            calibrated.load_timing_calibration(write(tmp_path, "bad.json", {"scale": 1.0, "rel": 0.02, **bad}))


def test_non_fp32_timings_are_dropped_so_the_tier_label_matches_the_quote_path(tmp_path):
    """Ruling 34: an int8 / fp16 timing no longer enters the dict (tier_of would otherwise call a timed fp16 request calibrated)."""
    write(tmp_path, "a.json", timing_doc(quant="fp16"))
    write(tmp_path, "b.json", timing_doc(quant="fp32"))
    warns: list = []
    tim = calibrated.load_timing_by_clock(tmp_path, warns)
    assert {k[0][2] for k in tim} == {"fp32"} and any("fp16" in w for w in warns)


def test_lm_timing_files_are_not_image_records(tmp_path):
    """M2: a task != image timing (prefill / decode of an LM) is skipped with a warning, never colliding with an image key."""
    doc = {**timing_doc(model="hf-config:smollm2"), "task": "lm"}
    write(tmp_path, "lm.json", doc)
    warns: list = []
    assert calibrated.load_timing(tmp_path, warns) == {} and any("not an image timing" in w for w in warns)
