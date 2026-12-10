"""Mission composer (mission.py): hand-computed phases, the correlated-band rule, unsupported kinds, profile validation,
the load-phase model, the battery label, truth from the trace and the replay validation on real cells."""
import math

import numpy as np
import pandas as pd
import pytest

import mission
import r4
import settings
from mission import Idle, LoadModel, LoadPred, PerImage

KEY = ("m1", 640)


def _prof(*phases, cpu=2400, fan="full"):
    return {"rig": "nov2026", "cpu_mhz": cpu, "fan_mode": fan, "phases": list(phases)}


def _infer(n, model="m1", imgsz=640, **kw):
    return {"kind": "infer", "model": model, "imgsz": imgsz, "n_images": n, "gap_s": 0.0, **kw}


def _pi(e=50.0, de=10.0, t=20.0, dt=5.0, **kw):
    return PerImage(e, e - de, e + de, t, t - dt, t + dt, **kw)


FLAT_IDLE = Idle(4.0, 4.0, 4.0)


# ------------------------------------------------------------------ composer

def test_hand_computed_idle_plus_infer():
    p = _prof({"kind": "idle", "duration_s": 10}, _infer(100))
    r = mission.compose(p, {KEY: _pi()}, {}, FLAT_IDLE)
    assert r["E_J"] == pytest.approx(45.0, rel=1e-3)
    assert [x["E_J"] for x in r["phases"]] == pytest.approx([40.0, 5.0], rel=1e-3)
    assert r["duration_s"] == pytest.approx(10.0 + 100 * 0.020, rel=1e-3)
    assert r["Wh"] == pytest.approx(45.0 / 3600.0, rel=1e-3)
    assert r["complete"] and r["flags"] == []
    assert sum(x["share_pct"] for x in r["phases"]) == pytest.approx(100.0)
    assert r["phases"][0]["share_pct"] == pytest.approx(100 * 40 / 45, rel=1e-3)


def test_idle_and_load_phases_and_gap_idle_time():
    ld = LoadPred(E_J=30.0, lo_J=24.0, hi_J=39.0, t_s=6.0)
    p = _prof({"kind": "load", "model": "m1", "imgsz": 640}, _infer(10, gap_s=0.2))
    r = mission.compose(p, {KEY: _pi()}, {KEY: ld}, Idle(4.0, 3.0, 5.0))
    # 10 requests of 20 ms plus 0.2 s gap: 0.2 s busy, 2 s idle at 4 W
    assert r["phases"][1]["E_J"] == pytest.approx(10 * 0.050 + 2.0 * 4.0)
    assert r["phases"][1]["duration_s"] == pytest.approx(2.2)
    assert r["phases"][0]["E_J"] == 30.0 and r["phases"][0]["duration_s"] == 6.0
    assert r["lo_J"] < r["E_J"] < r["hi_J"]


def test_band_scales_with_n_not_sqrt_n():
    def width(n):
        r = mission.compose(_prof(_infer(n)), {KEY: _pi()}, {}, FLAT_IDLE)
        return r["hi_J"] - r["lo_J"]
    assert width(400) / width(100) == pytest.approx(4.0, rel=1e-9)
    assert width(100) == pytest.approx(100 * 0.020, rel=1e-9)          # +-10 mJ per image


def test_same_model_phases_add_but_idle_and_other_models_combine_in_quadrature():
    one = mission.compose(_prof(_infer(200)), {KEY: _pi()}, {}, FLAT_IDLE)
    two = mission.compose(_prof(_infer(100), _infer(100)), {KEY: _pi()}, {}, FLAT_IDLE)
    assert (two["hi_J"] - two["lo_J"]) == pytest.approx(one["hi_J"] - one["lo_J"])
    # two models: lower deltas 100 * 10 mJ = 1 J and 200 * 16 mJ = 3.2 J, in quadrature
    pi2 = _pi(e=80.0, de=16.0)
    r = mission.compose(_prof(_infer(100), _infer(200, model="m2")), {KEY: _pi(), ("m2", 640): pi2}, {}, FLAT_IDLE)
    assert r["E_J"] - r["lo_J"] == pytest.approx(math.hypot(1.0, 3.2))
    assert r["hi_J"] - r["E_J"] == pytest.approx(math.hypot(1.0, 3.2))
    # two idle phases share one idle power: deltas 10 J + 10 J added, then quadrature with the model group (1 J)
    idle = Idle(4.0, 3.0, 5.0)
    r = mission.compose(_prof({"kind": "idle", "duration_s": 10}, _infer(100), {"kind": "idle", "duration_s": 10}),
                        {KEY: _pi()}, {}, idle)
    assert r["E_J"] - r["lo_J"] == pytest.approx(math.hypot(20.0, 1.0))


def test_unsupported_kind_is_reported_and_left_out():
    p = _prof({"kind": "idle", "duration_s": 10}, {"kind": "capture", "duration_s": 5}, {"kind": "foo"})
    r = mission.compose(p, {}, {}, FLAT_IDLE)
    assert r["phases"][1]["E_J"] is None and r["phases"][2]["E_J"] is None
    assert not r["complete"]
    assert "unsupported phase kind capture" in r["flags"] and "unsupported phase kind foo" in r["flags"]
    assert r["E_J"] == pytest.approx(40.0) and r["duration_s"] == pytest.approx(10.0)
    assert r["phases"][0]["share_pct"] == pytest.approx(100.0)


def test_flags_novelty_and_soak_extrapolation():
    r = mission.compose(_prof(_infer(10)), {KEY: _pi(flagged=True)}, {}, FLAT_IDLE)
    assert "novelty-flagged model m1" in r["flags"]
    long = mission.compose(_prof(_infer(10, gap_s=200.0)), {KEY: _pi()}, {}, FLAT_IDLE, soak=1.1)
    short = mission.compose(_prof(_infer(10)), {KEY: _pi()}, {}, FLAT_IDLE, soak=1.1)
    assert "soak extrapolated" in long["flags"] and "soak extrapolated" not in short["flags"]
    assert long["E_J"] > mission.compose(_prof(_infer(10, gap_s=200.0)), {KEY: _pi()}, {}, FLAT_IDLE)["E_J"]


def test_long_mission_without_a_soak_factor_is_flagged():
    """R7 Phase 0: the R5/R6 mission-predict path composes without a soak factor, so a mission past the 30-minute soak ramp
    was neither corrected nor flagged (docs/battery-ready.md promises a flag)."""
    long = mission.compose(_prof(_infer(10, gap_s=200.0)), {KEY: _pi()}, {}, FLAT_IDLE)
    short = mission.compose(_prof(_infer(10)), {KEY: _pi()}, {}, FLAT_IDLE)
    with_soak = mission.compose(_prof(_infer(10, gap_s=200.0)), {KEY: _pi()}, {}, FLAT_IDLE, soak=1.1)
    assert long["duration_s"] > mission.deploy.SOAK_RAMP_S
    assert mission.SOAK_NOT_MODELLED in long["flags"]
    assert short["flags"] == []
    assert mission.SOAK_NOT_MODELLED not in with_soak["flags"] and "soak extrapolated" in with_soak["flags"]


def test_fan_offsets_keep_the_given_idle_power():
    off = {"off": {"active_W": 0.5, "idle_W": 0.25}, "assumption": "x"}
    r = mission.compose(_prof(_infer(1, gap_s=1.0), fan="off"), {KEY: _pi()}, {}, Idle(4.0, 4.0, 4.0), offsets=off)
    # 1 request: 0.02 s busy at 0.5 W extra, 1 s gap at the given 4 W idle
    assert r["E_J"] == pytest.approx(0.050 + 0.5 * 0.020 + 1.0 * 4.0)


def test_missing_prediction_is_an_error():
    with pytest.raises(ValueError, match="no per-image"):
        mission.compose(_prof(_infer(1)), {}, {}, FLAT_IDLE)
    with pytest.raises(ValueError, match="no load"):
        mission.compose(_prof({"kind": "load", "model": "m1", "imgsz": 640}), {}, {}, FLAT_IDLE)


# ------------------------------------------------------------------ profile validation

@pytest.mark.parametrize("bad, msg", [
    ({"rig": "nope"}, "rig"), ({"rig": None}, "rig"),
    ({"cpu_mhz": 1234}, "cpu_mhz"), ({"cpu_mhz": None}, "cpu_mhz"),
    ({"fan_mode": "turbo"}, "fan_mode"), ({"fan_mode": None}, "fan_mode"),
    ({"phases": []}, "no phases"),
    ({"phases": [{"kind": "idle", "duration_s": -1}]}, "duration_s"),
    ({"phases": [{"kind": "idle"}]}, "duration_s"),
    ({"phases": [{"kind": "infer", "model": "m1", "imgsz": 640}]}, "n_images"),
    ({"phases": [_infer(-5)]}, "n_images"),
    ({"phases": [_infer(5, batch=0)]}, "batch"),
    ({"phases": [{"kind": "load", "model": "m1"}]}, "imgsz"),
])
def test_validate_profile_errors(bad, msg):
    p = {**_prof({"kind": "idle", "duration_s": 1}), **bad}
    with pytest.raises(ValueError, match=msg):
        mission.validate_profile(p)


def test_validate_profile_accepts_ondemand_and_unknown_kinds():
    mission.validate_profile(_prof({"kind": "capture", "duration_s": 3}, cpu="ondemand"))
    mission.validate_profile(_prof(_infer(0), cpu=1500))


# ------------------------------------------------------------------ board label and battery

def test_harness_share_and_board():
    t = pd.DataFrame({"rig": ["nov2026"] * 3 + ["oct2026"], "mean_P_W": [10.0, 10.0, 10.0, 5.0],
                      "mean_P_board_W": [9.0, 9.4, 9.2, 4.0]})
    assert mission.harness_share("nov2026", t) == pytest.approx(0.08)
    assert mission.harness_share("oct2026", t) == pytest.approx(0.2)
    with pytest.raises(ValueError):
        mission.harness_share("other", t)
    assert mission.board(100.0, 0.07) == pytest.approx(93.0)


def test_battery_numbers_by_hand():
    b = mission.battery(1800.0, battery_Wh=10.0)
    assert b["battery_J"] == pytest.approx(2000.0) and b["battery_Wh"] == pytest.approx(2000.0 / 3600.0)
    assert b["usable_Wh"] == pytest.approx(8.0)
    assert b["fraction_of_usable"] == pytest.approx(2000.0 / 3600.0 / 8.0)
    assert b["missions_per_charge"] == pytest.approx(14.4)
    assert b["assumptions"] == ["assumption: DC-DC efficiency 0.90", "assumption: usable capacity 80 %", mission.UNIT_ASSUMPTION]
    c = mission.battery(1800.0, mAh=2000, volts=3.7, conv_eff=1.0, usable=1.0)        # 7.4 Wh
    assert c["usable_Wh"] == pytest.approx(7.4) and c["battery_J"] == pytest.approx(1800.0)
    assert c["missions_per_charge"] == pytest.approx(7.4 * 3600 / 1800)


@pytest.mark.parametrize("kw", [{}, {"battery_Wh": 10.0, "mAh": 2000, "volts": 3.7}, {"mAh": 2000}, {"volts": 3.7}])
def test_battery_capacity_forms(kw):
    with pytest.raises(ValueError):
        mission.battery(100.0, **kw)


# ------------------------------------------------------------------ load-phase model

def _synthetic_rows(n_models=12, seed=0, noise=0.03):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_models):
        base = f"yolo{i}" if i % 2 else f"net{i}"
        params = float(10 ** rng.uniform(6.3, 7.8))
        for mhz in (1500, 2400):
            lw = math.log(params * 4)
            ultra = float(base.startswith("yolo"))
            for r in range(2):
                e = math.exp(-6.0 + 0.9 * lw - 0.3 * ultra - 0.4 * mhz / 1000 + rng.normal(0, noise))
                t = math.exp(-9.0 + 0.8 * lw - 0.2 * mhz / 1000 + rng.normal(0, noise))
                rows.append({"cell_id": f"{base}_{mhz}_{r}", "base_model": base, "imgsz": 640, "precision": "fp32",
                             "cpu_mhz": mhz, "params": params, "E_load_J": e, "t_load_s": t})
    return pd.DataFrame(rows)


def test_load_model_monotone_in_weight_bytes_and_ordered_band():
    rows = _synthetic_rows()
    m = LoadModel.fit(rows)
    prev = 0.0
    for params in (2e6, 5e6, 2e7, 8e7):
        p = m.predict("net0", 640, "fp32", 2400, params=params)
        assert p.lo_J <= p.E_J <= p.hi_J and p.t_s > 0
        assert p.E_J > prev
        prev = p.E_J
    assert m.q["E"] > 0 and np.isfinite(m.q["t"])
    assert m.predict("net0", 640, "int8", 2400, params=2e7).E_J < m.predict("net0", 640, "fp32", 2400, params=2e7).E_J
    assert m.predict("net0", 640, "fp32", "ondemand", params=2e7).E_J == m.predict("net0", 640, "fp32", 2400, params=2e7).E_J
    seen = rows.iloc[0]
    assert m.predict(seen["base_model"], 640, "fp32", 1500).E_J > 0              # parameter count from the fit
    with pytest.raises(KeyError):
        m.predict("unseen", 640, "fp32", 1500)


def test_load_model_lomo_is_held_out_and_accurate_on_synthetic_data():
    rows = _synthetic_rows()
    out = LoadModel.lomo(rows)
    assert len(out) == len(rows) and set(["E_pred_J", "lo_J", "hi_J", "t_pred_s"]) <= set(out.columns)
    assert (out["lo_J"] <= out["E_pred_J"]).all() and (out["E_pred_J"] <= out["hi_J"]).all()
    ape = (out["E_pred_J"] / out["E_load_J"] - 1).abs()
    assert ape.median() < 0.1
    assert ((out["E_load_J"] >= out["lo_J"]) & (out["E_load_J"] <= out["hi_J"])).mean() > 0.8


def test_load_model_few_models_has_no_band():
    m = LoadModel.fit(_synthetic_rows(n_models=2))
    assert math.isnan(m.q["E"])


# ------------------------------------------------------------------ truth from the trace

def _write_trace(cell, labels, p=5.0, dt=0.001):
    import pyarrow as pa
    import pyarrow.parquet as pq
    cell.mkdir(parents=True, exist_ok=True)
    ph = [x for lab, n in labels for x in [lab] * n]
    t = np.arange(len(ph)) * dt
    pq.write_table(pa.table({"t_s": t, "P_W": np.full(len(ph), p), "phase": pa.array(ph, type=pa.string())}),
                   cell / "power_trace.parquet")


def test_cell_phase_energy_and_truth_from_a_synthetic_trace(tmp_path):
    cell = tmp_path / "c"
    _write_trace(cell, [("sync:start", 100), ("idle", 1000), ("load_weights", 2000), ("forward", 3000), (None, 50),
                        ("", 10), ("perf_start", 500), ("sync:end", 100)])
    pe = mission.cell_phase_energy(cell).set_index("phase")
    assert pe.loc["idle", "E_J"] == pytest.approx(5.0) and pe.loc["idle", "dur_s"] == pytest.approx(1.0)
    assert pe.loc["forward", "E_J"] == pytest.approx(15.0)
    assert None not in pe.index and "nan" not in pe.index
    assert mission.mission_truth_J(cell) == pytest.approx(5.0 + 10.0 + 15.0 + 2.5)        # no sync, NaN or empty label


# ------------------------------------------------------------------ real data

@pytest.fixture
def real_missions(real_data):
    if not (settings.HERE / "reports" / "qc_cells.csv").is_file() or not r4.TABLE.is_file():
        pytest.skip("reports/qc_cells.csv or the R4 table absent")
    try:
        mission.auto_preds("r4")
    except FileNotFoundError:
        pytest.skip("no current mode-a-r4 S-LOMO runs")


def test_real_truth_is_positive_and_below_the_whole_trace(real_data):
    import data
    cat = data.catalogue()
    cells = r4.deploy_cells(cat)
    if cells.empty:
        pytest.skip("no R4 cells")
    path = cells["path"].iloc[0]
    truth = mission.mission_truth_J(path)
    tr = data.read_trace(path, ["t_s", "P_W"])
    whole = float(tr["P_W"].sum() * np.median(np.diff(tr["t_s"])))
    assert 0 < truth < whole
    assert mission.cell_phase_energy(path)["E_J"].sum() == pytest.approx(whole, rel=0.02)


def test_real_mission_validate_covers_the_r4_cells(real_missions, tmp_path):
    v, s = mission.mission_validate("r4", out_dir=tmp_path)
    assert len(v) >= 150 and int(s["n"].iloc[0]) == len(v)
    assert (tmp_path / "mission_validate.csv").is_file() and (tmp_path / "mission_validate_summary.csv").is_file()
    assert {"cell_id", "truth_J", "pred_J", "lo_J", "hi_J", "ape", "inside", "naive_J", "naive_ape", "unmodelled_J",
            "truth_share_load", "truth_share_infer", "truth_share_idle"} <= set(v.columns)
    assert (v["lo_J"] <= v["pred_J"]).all() and (v["pred_J"] <= v["hi_J"]).all()
    assert s["mdape"].iloc[0] < s["naive_mdape"].iloc[0]                       # composing beats n_images * e


# ------------------------------------------------------------------ R7 Phase 6: battery margin, sensitivity, peaks

def test_required_capacity_uses_the_upper_band_margin_and_efficiency():
    b = mission.battery(1800.0, battery_Wh=10.0, hi_board_J=2160.0, margin=0.25, conv_eff=0.90, usable=0.80)
    assert b["required_Wh"] == pytest.approx(2160.0 / 3600 * 1.25 / (0.90 * 0.80))        # 1.0417 Wh
    assert b["margin"] == 0.25 and b["hi_board_J"] == 2160.0
    assert [r["conv_eff"] for r in b["sensitivity"]] == [0.80, 0.90, 0.95]
    for r in b["sensitivity"]:
        assert r["required_Wh"] == pytest.approx(2160.0 / 3600 * 1.25 / (r["conv_eff"] * 0.80))
    assert b["sensitivity"][1]["required_Wh"] == pytest.approx(b["required_Wh"])
    assert b["missions_per_charge"] == pytest.approx(1.0 / b["fraction_of_usable"])     # existing outputs stay
    assert "for this Pi 5 unit; converter efficiency and usable fraction are assumptions" in b["assumptions"]
    d = mission.battery(1800.0, battery_Wh=10.0)                                         # no band: the energy itself
    assert d["required_Wh"] == pytest.approx(1800.0 / 3600 * 1.25 / (0.90 * 0.80)) and d["margin"] == 0.25


def _pm():
    rows = [{"family": "*", "kind": k, "r_p99_10ms": 1.1, "r_max_1ms": 1.5, "n_cells": 100} for k in ("infer", "load", "idle")]
    rows += [{"family": "yolo", "kind": "infer", "r_p99_10ms": 1.2, "r_max_1ms": 2.0, "n_cells": 50},
             {"family": "yolo", "kind": "load", "r_p99_10ms": 9.0, "r_max_1ms": 9.0, "n_cells": 50}]      # must never be used
    return pd.DataFrame(rows)


def _res(per_image=None):
    return {"profile": {"phases": [{"kind": "idle"}, {"kind": "swap", "model": "yolo11n", "imgsz": 640},
                                   {"kind": "infer", "model": "yolo11n", "imgsz": 640}]},
            "per_image": {("yolo11n", 640): mission.PerImage(300.0, 0, 0, 100.0, 0, 0)} if per_image is None else per_image,   # 3 W busy
            "phases": [{"i": 0, "kind": "idle", "model": None, "E_J": 20.0, "duration_s": 5.0},
                       {"i": 1, "kind": "swap", "model": "yolo11n", "E_J": 12.0, "duration_s": 2.0},
                       {"i": 2, "kind": "infer", "model": "yolo11n", "E_J": 40.0, "duration_s": 20.0}]}


def test_mission_peaks_arithmetic():
    pk = mission.mission_peaks(_res(), _pm())
    ph = {p["i"]: p for p in pk["phases"]}
    assert ph[0]["mean_W"] == pytest.approx(4.0) and ph[0]["peak_W"] == pytest.approx(6.0)   # pooled idle ratio 1.5
    assert ph[2]["mean_W"] == pytest.approx(3.0)                       # busy power e_mJ/t_ms, not E/duration (2 W)
    assert ph[2]["peak_W"] == pytest.approx(6.0) and ph[2]["p99_W"] == pytest.approx(3.6)    # yolo family row
    assert ph[2]["peak_A_5V1"] == pytest.approx(6.0 / 5.1)
    # Ruling 16: a swap phase ends with the first forward, so it reports the same model's infer peak, not a load ratio
    assert ph[1]["peak_W"] == pytest.approx(6.0) and ph[1]["p99_W"] == pytest.approx(3.6) and ph[1]["via"] == "infer"
    assert pk["peak_W"] == pytest.approx(6.0) and pk["peak_A_5V1"] == pytest.approx(6.0 / 5.1)
    assert mission.mission_peaks(_res(), None) is None


@pytest.mark.parametrize("bad", [{}, {("yolo11n", 640): mission.PerImage(300.0, 0, 0, 0.0, 0, 0)},
                                 {("yolo11n", 640): mission.PerImage(300.0, 0, 0, -5.0, 0, 0)}])
def test_mission_peaks_skips_a_phase_without_a_usable_per_image_entry(bad):
    pk = mission.mission_peaks(_res(bad), _pm())                       # no crash; the infer and swap phases are skipped
    assert [p["i"] for p in pk["phases"]] == [0]


# ------------------------------------------------------------------ R7 camera and radio phases (peripheral_power.csv)

def _periph():
    return pd.DataFrame([
        {"kind": "camera", "fps": 5, "mode": None, "mbps": None, "cpu_mhz": 2400, "P_W": 5.0, "lo_W": 4.8, "hi_W": 5.3},
        {"kind": "camera", "fps": 15, "mode": None, "mbps": None, "cpu_mhz": 2400, "P_W": 5.5, "lo_W": 5.4, "hi_W": 5.6},
        {"kind": "radio", "fps": None, "mode": "idle", "mbps": 0.0, "cpu_mhz": 2400, "P_W": 4.5, "lo_W": 4.4, "hi_W": 4.6},
        {"kind": "radio", "fps": None, "mode": "tx", "mbps": 2.0, "cpu_mhz": 2400, "P_W": 6.0, "lo_W": 5.5, "hi_W": 6.5},
    ])


def test_camera_and_radio_energy_is_power_times_duration_with_table_band():
    p = _prof({"kind": "camera", "duration_s": 10, "fps": 5},
              {"kind": "radio", "duration_s": 20, "mode": "tx", "mbps": 2, "target": "h:9"},
              {"kind": "radio", "duration_s": 4, "mode": "idle"})
    r = mission.compose(p, {}, {}, FLAT_IDLE, peripheral=_periph())
    assert r["complete"]
    assert [x["E_J"] for x in r["phases"]] == pytest.approx([50.0, 120.0, 18.0])
    assert r["E_J"] == pytest.approx(188.0) and r["duration_s"] == pytest.approx(34.0)
    # three independent groups: lower deltas 2, 10, 0.4; upper 3, 10, 0.4
    assert r["E_J"] - r["lo_J"] == pytest.approx(math.sqrt(2.0 ** 2 + 10.0 ** 2 + 0.4 ** 2))
    assert r["hi_J"] - r["E_J"] == pytest.approx(math.sqrt(3.0 ** 2 + 10.0 ** 2 + 0.4 ** 2))


def test_same_peripheral_row_deltas_add_not_quadrature():
    cam = {"kind": "camera", "duration_s": 10, "fps": 5}
    r = mission.compose(_prof(cam, cam), {}, {}, FLAT_IDLE, peripheral=_periph())
    assert r["E_J"] - r["lo_J"] == pytest.approx(4.0)


@pytest.mark.parametrize("ph", [
    {"kind": "camera", "duration_s": 10, "fps": 30},                                      # fps not in the table
    {"kind": "radio", "duration_s": 10, "mode": "tx", "mbps": 5, "target": "h:9"},         # mbps not in the table
])
def test_peripheral_without_a_matching_row_is_unsupported(ph):
    r = mission.compose(_prof({"kind": "idle", "duration_s": 10}, ph), {}, {}, FLAT_IDLE, peripheral=_periph())
    assert not r["complete"] and r["phases"][1]["E_J"] is None and r["phases"][1]["reason"] == "no peripheral data"
    assert f"unsupported phase kind {ph['kind']}: no peripheral data" in r["flags"]
    assert r["E_J"] == pytest.approx(40.0)


def test_peripheral_row_with_an_extra_key_on_the_phase_still_matches():
    r = mission.compose(_prof({"kind": "radio", "duration_s": 10, "mode": "idle", "extra": 1}), {}, {}, FLAT_IDLE,
                        peripheral=_periph())
    assert r["complete"] and r["E_J"] == pytest.approx(45.0)


@pytest.mark.parametrize("drop", ["fps", "mode", "mbps"])
def test_table_missing_a_key_column_is_no_peripheral_data_not_a_keyerror(drop):
    ph = {"kind": "camera", "duration_s": 10, "fps": 5} if drop == "fps" else \
        {"kind": "radio", "duration_s": 10, "mode": "tx", "mbps": 2, "target": "h:9"}
    r = mission.compose(_prof(ph), {}, {}, FLAT_IDLE, peripheral=_periph().drop(columns=[drop]))
    assert r["phases"][0]["reason"] == "no peripheral data" and not r["complete"]


def test_camera_startup_columns_split_the_phase_into_startup_and_steady():
    t = _periph()
    t["startup_s"], t["startup_J"] = [3.0, 0.0, 0.0, 0.0], [20.0, 0.0, 0.0, 0.0]
    p = _prof({"kind": "camera", "duration_s": 10, "fps": 5}, {"kind": "camera", "duration_s": 2, "fps": 5})
    r = mission.compose(p, {}, {}, FLAT_IDLE, peripheral=t)
    assert r["phases"][0]["E_J"] == pytest.approx(20.0 + 5.0 * 7.0)
    assert r["phases"][1]["E_J"] == pytest.approx(20.0)             # shorter than the startup: no steady part, startup at face value
    assert r["phases"][0]["duration_s"] == pytest.approx(10.0)
    # band on the steady part only (0.2 / 0.3 W): 7 s and 0 s, added within one row
    assert r["E_J"] - r["lo_J"] == pytest.approx(0.2 * 7.0) and r["hi_J"] - r["E_J"] == pytest.approx(0.3 * 7.0)
    assert mission.compose(_prof({"kind": "camera", "duration_s": 10, "fps": 5}), {}, {}, FLAT_IDLE,
                           peripheral=_periph())["E_J"] == pytest.approx(50.0)     # no startup columns: unchanged


def test_peripheral_wrong_clock_is_unsupported_and_missing_file_is_no_data(tmp_path, monkeypatch):
    cam = {"kind": "camera", "duration_s": 10, "fps": 5}
    r = mission.compose(_prof(cam, cpu=1500), {}, {}, FLAT_IDLE, peripheral=_periph())
    assert r["phases"][0]["reason"] == "no peripheral data"
    r = mission.compose(_prof(cam, cpu="ondemand"), {}, {}, FLAT_IDLE, peripheral=_periph())
    assert r["phases"][0]["reason"] == "no peripheral data"
    monkeypatch.setattr(mission, "PERIPHERAL_CSV", tmp_path / "absent.csv")     # the file does not exist yet: same as no row
    r = mission.compose(_prof(cam), {}, {}, FLAT_IDLE)
    assert r["phases"][0]["reason"] == "no peripheral data" and not r["complete"]
    f = tmp_path / "pp.csv"
    _periph().to_csv(f, index=False)
    monkeypatch.setattr(mission, "PERIPHERAL_CSV", f)                            # default table is read when none is passed
    assert mission.compose(_prof(cam), {}, {}, FLAT_IDLE)["E_J"] == pytest.approx(50.0)


@pytest.mark.parametrize("bad,msg", [
    ({"kind": "camera", "duration_s": 5}, "fps"),
    ({"kind": "camera", "fps": 5}, "duration_s"),
    ({"kind": "radio", "duration_s": 5, "mode": "rx"}, "mode"),
    ({"kind": "radio", "duration_s": 5, "mode": "tx"}, "mbps"),
])
def test_validate_profile_camera_radio_errors(bad, msg):
    with pytest.raises(ValueError, match=msg):
        mission.validate_profile(_prof(bad))


def test_run_time_camera_radio_phases_expand_with_their_labels():
    src = {"phases": [{"kind": "camera", "duration_s": 3, "fps": 5},
                      {"kind": "radio", "duration_s": 3, "mode": "idle"}]}
    p = mission.expand_profile(src, 2400, "full", "nov2026")
    assert [(x["kind"], x["label"]) for x in p["phases"]] == [("camera", "mission:0:camera"), ("radio", "mission:1:radio")]
    assert mission.compose(p, {}, {}, FLAT_IDLE, peripheral=_periph())["complete"]


# ------------------------------------------------------------------ Task 7: peripheral compose flags

def _periph_rep(reproducible=False):
    t = _periph()
    t["reproducible"] = [True, reproducible, True, True]        # the fps-15 camera row is the one that may not repeat
    return t


def test_non_reproducible_camera_row_adds_a_flag_with_the_half_width_from_hi_W():
    cam = {"kind": "camera", "duration_s": 10, "fps": 15}
    r = mission.compose(_prof(cam, cam), {}, {}, FLAT_IDLE, peripheral=_periph_rep(False))
    h = 100 * (5.6 / 5.5 - 1)
    want = f"camera power not reproducible within 3 % across repeats (Phase 5): band ±{h:.1f} %"
    assert r["flags"].count(want) == 1                                   # once, however many phases use the row
    ok = mission.compose(_prof(cam), {}, {}, FLAT_IDLE, peripheral=_periph_rep(True))
    assert not any("not reproducible" in f for f in ok["flags"])
    assert not any("not reproducible" in f for f in mission.compose(_prof(cam), {}, {}, FLAT_IDLE, peripheral=_periph())["flags"])
    rad = _periph_rep(True)
    rad["reproducible"] = [True, True, False, True]
    r = mission.compose(_prof({"kind": "radio", "duration_s": 4, "mode": "idle"}), {}, {}, FLAT_IDLE, peripheral=rad)
    assert f"radio power not reproducible within 3 % across repeats (Phase 5): band ±{100 * (4.6 / 4.5 - 1):.1f} %" in r["flags"]


def test_wifi_flag_calls_peripheral_wifi_assoc_delta_and_sums_the_non_radio_time(monkeypatch):
    import peripheral
    seen = []
    monkeypatch.setattr(peripheral, "wifi_assoc_delta_W", lambda table, mhz, idle_W: seen.append((len(table), mhz, idle_W)) or 0.25)
    p = _prof({"kind": "idle", "duration_s": 30}, {"kind": "camera", "duration_s": 10, "fps": 5},
              {"kind": "radio", "duration_s": 20, "mode": "tx", "mbps": 2, "target": "h:9"})
    r = mission.compose(p, {}, {}, Idle(4.0, 4.0, 4.0), peripheral=_periph())
    assert seen == [(4, 2400, 4.0)]
    assert "non-radio phases priced with Wi-Fi off: if Wi-Fi stays associated add about 0.25 W x 40 s" in r["flags"]


def test_no_wifi_flag_without_a_radio_phase_or_when_the_delta_is_none(monkeypatch):
    import peripheral
    cam = _prof({"kind": "camera", "duration_s": 10, "fps": 5})
    monkeypatch.setattr(peripheral, "wifi_assoc_delta_W", lambda *a, **k: pytest.fail("called without a radio phase"))
    assert not any("Wi-Fi" in f for f in mission.compose(cam, {}, {}, FLAT_IDLE, peripheral=_periph())["flags"])
    monkeypatch.setattr(peripheral, "wifi_assoc_delta_W", lambda *a, **k: None)
    r = mission.compose(_prof({"kind": "idle", "duration_s": 5}, {"kind": "radio", "duration_s": 4, "mode": "idle"}), {}, {}, FLAT_IDLE,
                        peripheral=_periph())
    assert not any("Wi-Fi" in f for f in r["flags"])


def test_wifi_flag_uses_the_real_delta_function_on_the_table():
    import peripheral
    t = _periph()                                                        # radio idle 4.5 W at 2400 against FLAT_IDLE 4.0 W
    r = mission.compose(_prof({"kind": "idle", "duration_s": 10}, {"kind": "radio", "duration_s": 4, "mode": "idle"}), {}, {}, FLAT_IDLE,
                        peripheral=t)
    d = peripheral.wifi_assoc_delta_W(t, 2400, FLAT_IDLE.P_W)
    assert d == pytest.approx(0.5) and f"add about {d:.2f} W x 10 s" in " ".join(r["flags"])


# ------------------------------------------------------------------ final fix round: M1, M2

def test_no_wifi_flag_when_the_non_radio_time_is_zero():
    """M1: a radio-only profile prices no non-radio phase, so there is nothing to under-quote."""
    r = mission.compose(_prof({"kind": "radio", "duration_s": 4, "mode": "idle"}), {}, {}, FLAT_IDLE, peripheral=_periph())
    assert not any("Wi-Fi" in f for f in r["flags"])
    r = mission.compose(_prof({"kind": "idle", "duration_s": 5}, {"kind": "radio", "duration_s": 4, "mode": "idle"}), {}, {}, FLAT_IDLE,
                        peripheral=_periph())
    assert any("add about 0.50 W x 5 s" in f for f in r["flags"])


FAN_FLAG = mission.FAN_FLAG
OFF = {"off": {"idle_W": 0.3, "active_W": 0.4}}


def test_camera_and_radio_at_another_fan_mode_are_flagged_and_unchanged_at_full():
    cam = {"kind": "camera", "duration_s": 10, "fps": 5}
    full = mission.compose(_prof(cam), {}, {}, FLAT_IDLE, peripheral=_periph())
    assert not any(FAN_FLAG in f for f in full["flags"])
    off = mission.compose(_prof(cam, cam, {"kind": "radio", "duration_s": 4, "mode": "idle"}, fan="off"), {}, {}, Idle(4.3, 4.3, 4.3),
                          offsets=OFF, peripheral=_periph())
    hits = [f for f in off["flags"] if FAN_FLAG in f]
    assert len(hits) == 1 and "fan off" in hits[0]                          # once, naming the mode
    idle_only = mission.compose(_prof({"kind": "idle", "duration_s": 5}, fan="off"), {}, {}, Idle(4.3, 4.3, 4.3), offsets=OFF)
    assert not any(FAN_FLAG in f for f in idle_only["flags"])               # no camera or radio phase priced


def test_wifi_delta_uses_the_given_fan_full_idle_not_the_fan_offset_idle():
    """M2: the delta is peripheral.wifi_assoc_delta_W's definition (radio idle minus the fan-full R6 idle), whatever the fan mode."""
    p = _prof({"kind": "idle", "duration_s": 10}, {"kind": "radio", "duration_s": 4, "mode": "idle"}, fan="off")
    r = mission.compose(p, {}, {}, Idle(4.3, 4.3, 4.3), offsets=OFF, peripheral=_periph(), wifi_idle_W=4.0)
    assert any("add about 0.50 W x 10 s" in f for f in r["flags"])          # 4.5 - 4.0, not 4.5 - 4.3
    assert any(FAN_FLAG in f for f in r["flags"])
    no = mission.compose(p, {}, {}, Idle(4.3, 4.3, 4.3), offsets=OFF, peripheral=_periph())       # not given at a fan mode: no delta
    assert not any("add about" in f for f in no["flags"]) and any("Wi-Fi association delta not computed" in f for f in no["flags"])
    nan = mission.compose(p, {}, {}, Idle(4.3, 4.3, 4.3), offsets=OFF, peripheral=_periph(), wifi_idle_W=float("nan"))
    assert not any("add about" in f for f in nan["flags"]) and any("Wi-Fi association delta not computed" in f for f in nan["flags"])
    full = mission.compose(_prof({"kind": "idle", "duration_s": 10}, {"kind": "radio", "duration_s": 4, "mode": "idle"}), {}, {},
                           FLAT_IDLE, peripheral=_periph())
    assert any("add about 0.50 W x 10 s" in f for f in full["flags"])       # fan full, not given: idle.P_W, as before


# ------------------------------------------------------------------ Phase 7 Task 8 (S4): the Wi-Fi-associated term

def _wifi_prof():
    return _prof({"kind": "idle", "duration_s": 10}, {"kind": "radio", "duration_s": 4, "mode": "idle"})


def test_wifi_associated_adds_delta_x_non_radio_time_with_the_radio_idle_band_and_replaces_the_flag(monkeypatch):
    """S4: radio profile + wifi_associated=True: +delta x non-radio s in the idle group (band = radio idle lo/hi - idle power), the
    ingest 'priced with Wi-Fi off' flag replaced by the associated-for-the-whole-mission line; delta from peripheral, never re-derived."""
    import peripheral
    calls = []
    real = peripheral.wifi_assoc_delta_W
    monkeypatch.setattr(peripheral, "wifi_assoc_delta_W", lambda *a, **k: calls.append(a) or real(*a, **k))
    off = mission.compose(_wifi_prof(), {}, {}, FLAT_IDLE, peripheral=_periph())
    on = mission.compose(_wifi_prof(), {}, {}, FLAT_IDLE, peripheral=_periph(), wifi_associated=True)
    assert on["E_J"] == pytest.approx(off["E_J"] + 0.5 * 10)                   # 4.5 - 4.0 W over the 10 s of non-radio time
    assert on["E_J"] == pytest.approx(63.0) and on["duration_s"] == off["duration_s"]
    assert on["lo_J"] == pytest.approx(63.0 - np.hypot(1.0, 0.4)) and on["hi_J"] == pytest.approx(63.0 + np.hypot(1.0, 0.4))
    assert on["Wh"] == pytest.approx(63.0 / 3600)
    assert on["wifi_assoc_J"] == pytest.approx(5.0) and "wifi_assoc_J" not in off       # Task 8b: the term is in the total but in no phase record
    assert not any("priced with Wi-Fi off" in f for f in on["flags"])
    assert [f for f in on["flags"] if "Wi-Fi" in f] == ["Wi-Fi associated for the whole mission: +0.50 W x 10 s added (P7-5)"]
    assert len(calls) == 2 and calls[1][1:] == (2400, 4.0)


def test_wifi_associated_false_keeps_the_ingest_flag_and_prices_unchanged():
    base = mission.compose(_wifi_prof(), {}, {}, FLAT_IDLE, peripheral=_periph())
    r = mission.compose(_wifi_prof(), {}, {}, FLAT_IDLE, peripheral=_periph(), wifi_associated=False)
    assert r == base and r["E_J"] == pytest.approx(58.0)
    assert any("non-radio phases priced with Wi-Fi off" in f for f in r["flags"]) and not any("associated for the whole" in f for f in r["flags"])


def test_wifi_associated_without_a_radio_idle_row_keeps_the_ingest_flag_or_none(monkeypatch):
    import peripheral
    t = _periph()
    no_idle = t[~((t["kind"] == "radio") & (t["mode"] == "idle"))]
    tx = _prof({"kind": "idle", "duration_s": 10}, {"kind": "radio", "duration_s": 4, "mode": "tx", "mbps": 2, "target": "h:9"})
    r = mission.compose(tx, {}, {}, FLAT_IDLE, peripheral=no_idle, wifi_associated=True)       # delta None: nothing added
    assert r["E_J"] == pytest.approx(40.0 + 4 * 6.0) and not any("Wi-Fi" in f for f in r["flags"])
    monkeypatch.setattr(peripheral, "wifi_assoc_delta_W", lambda *a, **k: None)
    r = mission.compose(_wifi_prof(), {}, {}, FLAT_IDLE, peripheral=_periph(), wifi_associated=True)
    assert r["E_J"] == pytest.approx(58.0) and not any("associated for the whole" in f for f in r["flags"])


def test_wifi_associated_without_a_radio_phase_adds_nothing_and_never_flags(monkeypatch):
    import peripheral
    monkeypatch.setattr(peripheral, "wifi_assoc_delta_W", lambda *a, **k: pytest.fail("called without a radio phase"))
    for p in (_prof({"kind": "idle", "duration_s": 10}), _prof({"kind": "camera", "duration_s": 10, "fps": 5})):
        r = mission.compose(p, {}, {}, FLAT_IDLE, peripheral=_periph(), wifi_associated=True)
        assert not any("Wi-Fi" in f for f in r["flags"]) and r == mission.compose(p, {}, {}, FLAT_IDLE, peripheral=_periph())


def test_wifi_associated_with_no_non_radio_time_adds_nothing():
    r = mission.compose(_prof({"kind": "radio", "duration_s": 4, "mode": "idle"}), {}, {}, FLAT_IDLE, peripheral=_periph(),
                        wifi_associated=True)
    assert r["E_J"] == pytest.approx(18.0) and not any("Wi-Fi" in f for f in r["flags"])


def test_expand_profile_gives_generate_phases_the_cell_quant_and_keeps_the_hf_config_model():
    """Task 8: a run-time generate phase carries no quant (it is the cell's --quant); expand_profile(quant=...) sets it, model unchanged."""
    src = {"phases": [{"kind": "idle", "duration_s": 5},
                      {"kind": "generate", "model": "hf-config:qwen3-0.6b", "prompt_tokens": 32, "new_tokens": 16, "gap_s": 1.0}]}
    base = mission.expand_profile(src, 2400, "full", "nov2026")
    assert "quant" not in base["phases"][1]
    q = mission.expand_profile(src, 2400, "full", "nov2026", quant="int8-dynamic")
    g = q["phases"][1]
    assert g["quant"] == "int8-dynamic" and g["model"] == "hf-config:qwen3-0.6b" and "quant" not in q["phases"][0]
    assert [x for x in q["phases"] if x["kind"] != "generate"] == [x for x in base["phases"] if x["kind"] != "generate"]
    assert "quant" not in src["phases"][1]                                   # the source profile is not mutated
    assert mission.expand_profile(src, 2400, "full", "nov2026", quant="fp32")["phases"][1]["quant"] == "fp32"


# ------------------------------------------------------------------ R7 Phase 7 Task 7: peaks of generate / camera / radio phases

def _pm7():
    rows = [{"family": "*", "kind": k, "r_p99_10ms": 1.1, "r_max_1ms": 1.5, "n_cells": 100} for k in ("infer", "idle")]
    rows += [{"family": "llm", "kind": "prefill", "r_p99_10ms": 1.2, "r_max_1ms": 1.4, "n_cells": 80},
             {"family": "llm", "kind": "decode", "r_p99_10ms": 1.3, "r_max_1ms": 1.9, "n_cells": 80},
             {"family": "peripheral", "kind": "camera", "r_p99_10ms": 1.1, "r_max_1ms": 1.6, "n_cells": 12},
             {"family": "peripheral", "kind": "radio", "r_p99_10ms": 1.2, "r_max_1ms": 2.0, "n_cells": 8}]
    return pd.DataFrame(rows)


def _res7(gen=None, cam=None, radio=None):
    g = {"i": 0, "kind": "generate", "model": "gemma-3-270m", "E_J": 50.0, "duration_s": 10.0, "prefill_P_W": 10.0, "decode_P_W": 8.0}
    c = {"i": 1, "kind": "camera", "model": None, "E_J": 8.0, "duration_s": 2.0, "P_W": 4.0}
    r = {"i": 2, "kind": "radio", "model": None, "E_J": 12.0, "duration_s": 2.0, "P_W": 6.0}
    ph = [{**g, **(gen or {})}, {**c, **(cam or {})}, {**r, **(radio or {})}]
    return {"profile": {"phases": [{"kind": p["kind"]} for p in ph]}, "per_image": {}, "phases": ph}


def test_mission_peaks_generate_camera_radio_phases():
    pk = mission.mission_peaks(_res7(), _pm7())
    ph = {p["i"]: p for p in pk["phases"]}
    assert pk["excluded"] == []
    # generate: max(prefill 10 W x 1.4 = 14, decode 8 W x 1.9 = 15.2) = decode
    assert ph[0]["peak_W"] == pytest.approx(15.2) and ph[0]["via"] == "decode" and ph[0]["family"] == "llm"
    assert ph[0]["mean_W"] == pytest.approx(8.0) and ph[0]["p99_W"] == pytest.approx(max(10 * 1.2, 8 * 1.3))
    assert ph[0]["peak_A_5V1"] == pytest.approx(15.2 / 5.1)
    assert ph[1]["peak_W"] == pytest.approx(6.4) and ph[1]["family"] == "peripheral" and ph[1]["via"] == "camera"
    assert ph[2]["peak_W"] == pytest.approx(12.0) and ph[2]["mean_W"] == pytest.approx(6.0)
    assert pk["peak_W"] == pytest.approx(15.2) and pk["peak_phase"] == 0
    hi = mission.mission_peaks(_res7(gen={"prefill_P_W": 12.0}), _pm7())
    assert hi["phases"][0]["via"] == "prefill" and hi["phases"][0]["peak_W"] == pytest.approx(16.8)


def test_mission_peaks_r7_phases_stay_excluded_without_rows_or_power():
    assert mission.mission_peaks(_res7(), _pm()) is None            # the R6-style model has no llm / peripheral rows: nothing to size
    pk = mission.mission_peaks(_res7(gen={"prefill_P_W": None, "decode_P_W": None}, cam={"P_W": None}, radio={"E_J": None}),
                               _pm7() )
    assert pk is None
    pk = mission.mission_peaks(_res7(gen={"prefill_P_W": None}, cam={"P_W": None}), _pm7())      # decode alone still prices the generate
    assert [p["i"] for p in pk["phases"]] == [0, 2] and pk["phases"][0]["via"] == "decode"
    assert pk["excluded"] == [{"i": 1, "kind": "camera", "reason": "no peripheral power"}]
    pk = mission.mission_peaks(_res7(gen={"prefill_P_W": None, "decode_P_W": None}), _pm7())
    assert pk["excluded"] == [{"i": 0, "kind": "generate", "reason": "no LM power"}]


def test_compose_end_to_end_peaks_of_camera_and_radio_phases():
    p = _prof({"kind": "camera", "duration_s": 10, "fps": 5}, {"kind": "radio", "duration_s": 4, "mode": "idle"})
    r = mission.compose(p, {}, {}, FLAT_IDLE, peripheral=_periph())
    assert [x["P_W"] for x in r["phases"]] == pytest.approx([5.0, 4.5])
    pk = mission.mission_peaks({**r, "profile": p, "per_image": {}}, _pm7())
    assert [x["peak_W"] for x in pk["phases"]] == pytest.approx([5.0 * 1.6, 4.5 * 2.0]) and pk["excluded"] == []


def test_mission_peaks_r7_kind_reasons_keep_the_r6_wording():
    pk = mission.mission_peaks(_res7(radio={"E_J": None}), _pm7())
    assert {"i": 2, "kind": "radio", "reason": "no peak model for kind radio"} in pk["excluded"]
    pm = _pm7()
    pk = mission.mission_peaks(_res7(), pm[pm["family"] != "peripheral"])
    assert [(e["i"], e["reason"]) for e in pk["excluded"]] == [(1, "no peak model for kind camera"), (2, "no peak model for kind radio")]
