"""R6 composer additions (mission.py): swap and cold_start phase kinds, the idle-decay model, swap training rows, expand_profile
with load_kind="swap", and the leave-one-profile-out replay on synthetic mission cells."""
import json
import math

import numpy as np
import pandas as pd
import pytest

import data
import mission
import synth_mission as sm
from mission import Idle, IdleModel, LoadModel, LoadPred, PerImage

KEY = ("m1", 640)
FLAT = Idle(4.0, 4.0, 4.0)


def _prof(*phases, cpu=2400):
    return {"rig": "nov2026", "cpu_mhz": cpu, "fan_mode": "full", "phases": list(phases)}


def _pi(e=50.0, de=10.0, t=20.0, dt=5.0):
    return PerImage(e, e - de, e + de, t, t - dt, t + dt)


def _infer(n, model="m1", imgsz=640):
    return {"kind": "infer", "model": model, "imgsz": imgsz, "n_images": n, "gap_s": 0.0}


def _ph(kind, model="m1", imgsz=640):
    return {"kind": kind, "model": model, "imgsz": imgsz}


# ------------------------------------------------------------------ composer kinds

def test_swap_phase_uses_the_swap_prediction_and_cold_start_the_load_prediction():
    cold, swap = LoadPred(30.0, 24.0, 39.0, 6.0), LoadPred(0.5, 0.4, 0.7, 0.2)
    r = mission.compose(_prof(_ph("cold_start"), _ph("swap")), {KEY: _pi()}, {KEY: cold}, FLAT, swaps={KEY: swap})
    assert [p["kind"] for p in r["phases"]] == ["cold_start", "swap"]
    assert [p["E_J"] for p in r["phases"]] == [30.0, 0.5] and [p["duration_s"] for p in r["phases"]] == [6.0, 0.2]
    with pytest.raises(ValueError, match="no swap prediction"):
        mission.compose(_prof(_ph("swap")), {KEY: _pi()}, {KEY: cold}, FLAT)            # loads are not swaps
    with pytest.raises(ValueError, match="no load prediction"):
        mission.compose(_prof(_ph("cold_start")), {KEY: _pi()}, {}, FLAT, swaps={KEY: swap})


def test_load_is_an_alias_of_cold_start():
    cold = LoadPred(30.0, 24.0, 39.0, 6.0)
    a = mission.compose(_prof(_ph("load"), _infer(10)), {KEY: _pi()}, {KEY: cold}, FLAT)
    b = mission.compose(_prof(_ph("cold_start"), _infer(10)), {KEY: _pi()}, {KEY: cold}, FLAT)
    assert (a["E_J"], a["lo_J"], a["hi_J"], a["duration_s"]) == (b["E_J"], b["lo_J"], b["hi_J"], b["duration_s"])
    assert a["phases"][0]["kind"] == "load" and b["phases"][0]["kind"] == "cold_start"
    mission.validate_profile(_prof(_ph("swap")))
    with pytest.raises(ValueError, match="imgsz"):
        mission.validate_profile(_prof({"kind": "swap", "model": "m1"}))


def test_swap_band_joins_its_models_group():
    swap = LoadPred(10.0, 7.0, 13.0, 1.0)                       # +-3 J
    r = mission.compose(_prof(_ph("swap"), _infer(100)), {KEY: _pi()}, {}, FLAT, swaps={KEY: swap})   # infer: +-10 mJ x 100 = 1 J
    assert r["E_J"] - r["lo_J"] == pytest.approx(3.0 + 1.0)       # added within the model group, not in quadrature
    other = mission.compose(_prof(_ph("swap", "m2"), _infer(100)), {KEY: _pi(), ("m2", 640): _pi()}, {}, FLAT,
                            swaps={("m2", 640): swap})
    assert other["E_J"] - other["lo_J"] == pytest.approx(math.hypot(3.0, 1.0))      # another model: independent


def test_idle_model_energy_formula_and_idle_group_band():
    mdl = IdleModel({"2400": (0.9, 20.0)}, (0.9, 20.0), 0.05, {"2400": 5})
    want = 4.0 * (0.9 * 60 + 0.1 * 20.0 * (1 - math.exp(-3.0)))
    r = mission.compose(_prof({"kind": "idle", "duration_s": 60}), {}, {}, FLAT, idle_model=mdl)
    assert r["E_J"] == pytest.approx(want) and want == pytest.approx(223.60170, abs=1e-4)
    assert r["lo_J"] == pytest.approx(want * math.exp(-0.05)) and r["hi_J"] == pytest.approx(want * math.exp(0.05))
    assert mdl.predict(4.0, 60.0, "2400") == pytest.approx((want, want * math.exp(-0.05), want * math.exp(0.05)))
    # without the model: constant power; the gap idle time of an infer phase stays constant even with the model
    assert mission.compose(_prof({"kind": "idle", "duration_s": 60}), {}, {}, FLAT)["E_J"] == pytest.approx(240.0)
    g = {**_infer(10), "gap_s": 1.0}
    with_m = mission.compose(_prof(g), {KEY: _pi()}, {}, FLAT, idle_model=mdl)
    assert with_m["E_J"] == mission.compose(_prof(g), {KEY: _pi()}, {}, FLAT)["E_J"]
    # idle phases of one profile share the idle group: bands add, then combine with the model groups in quadrature
    two = mission.compose(_prof({"kind": "idle", "duration_s": 60}, {"kind": "idle", "duration_s": 60}), {}, {}, FLAT, idle_model=mdl)
    assert two["E_J"] - two["lo_J"] == pytest.approx(2 * want * (1 - math.exp(-0.05)))


def test_idle_model_unknown_clock_takes_the_pooled_fit():
    mdl = IdleModel({"2400": (0.9, 20.0)}, (0.8, 10.0), 0.1, {})
    assert mdl.params_for("2400") == (0.9, 20.0) and mdl.params_for("1500") == (0.8, 10.0)
    assert mdl.energy_per_W(0.0, "1500") == 0.0 and mdl.energy_per_W(1e9, "2400") == pytest.approx(0.9e9, rel=1e-6)


# ------------------------------------------------------------------ profile expansion

def test_expand_profile_load_kind():
    src = sm.PROFILE
    base = mission.expand_profile(src, 2400, "full", "nov2026")
    swap = mission.expand_profile(src, 2400, "full", "nov2026", load_kind="swap")
    assert [p["kind"] for p in base["phases"]] == ["idle", "load", "infer", "idle", "load", "infer", "idle"]
    assert [p["kind"] for p in swap["phases"]] == ["idle", "swap", "infer", "idle", "swap", "infer", "idle"]
    assert [p["label"] for p in swap["phases"]] == [p["label"] for p in base["phases"]]
    assert swap["phases"][1]["label"] == "mission:1:load" and swap["phases"][4]["model"] == "resnet50"
    assert mission.expand_profile(src, 2400, "full", "nov2026", "cold_start")["phases"][1]["kind"] == "cold_start"
    mission.validate_profile(swap)
    with pytest.raises(ValueError, match="load_kind"):
        mission.expand_profile(src, 2400, "full", "nov2026", load_kind="reload")


def test_as_analytics_profile_expands_a_run_time_profile_and_passes_an_analytics_one_through():
    """R7 Phase 0: mission-predict takes host/missions/*.json (run-time format) as well as the analytics format."""
    src = sm.PROFILE
    got = mission.as_analytics_profile(src, cpu_mhz=2000, fan_mode="full", rig="nov2026")
    assert got == mission.expand_profile(src, 2000, "full", "nov2026", "swap")        # the R6 reading: in-process loads are swaps
    assert mission.as_analytics_profile(src, cpu_mhz=2000, load_kind="cold_start")["phases"][1]["kind"] == "cold_start"
    ana = {"rig": "nov2026", "cpu_mhz": 2400, "fan_mode": "full", "phases": [{"kind": "idle", "duration_s": 5}]}
    assert mission.as_analytics_profile(ana) is ana
    with pytest.raises(ValueError, match="--cpu-mhz"):
        mission.as_analytics_profile(src)


# ------------------------------------------------------------------ training rows and the idle model on synthetic cells

@pytest.fixture
def root(tmp_path):
    for i, mhz in enumerate((2400, 2400, 2000, 2000)):
        sm.mission_cell(tmp_path, "v6", f"v6_S_{mhz}_r{i}", cpu_mhz=mhz, name="S")
    sm.mission_cell(tmp_path, "mission", "mission_Z_2400_r00", name="Z", swap_W=(2.0, 2.0))
    return tmp_path


IDLE = pd.DataFrame([{"rig": "nov2026", "cpu_key": k, "fan_mode": "full", "P_idle_W": p0, "n": 5, "iqr_W": 0.05}
                     for k, p0 in (("2400", 4.0), ("2000", 4.0))])


def test_swap_rows_on_a_synthetic_mission_cell(root):
    cat = data.catalogue(root)
    c = cat[cat["cell_id"] == "v6_S_2400_r0"]
    rows = mission.swap_rows(c, sm.PARAMS)
    assert list(rows.columns) == ["cell_id", "base_model", "imgsz", "precision", "cpu_mhz", "params", "E_load_J", "t_load_s", "profile",
                                  "label", "first_use"]
    assert list(rows["base_model"]) == ["yolo11n", "resnet50"] and list(rows["label"]) == ["mission:1:load", "mission:4:load"]
    assert rows["E_load_J"].tolist() == pytest.approx([3.0, 9.0]) and rows["t_load_s"].tolist() == pytest.approx([0.5, 1.0])
    assert rows["params"].tolist() == [2.6e6, 25.5e6] and set(rows["precision"]) == {"fp32"} and set(rows["cpu_mhz"]) == {2400}
    assert rows["profile"].tolist() == ["S", "S"]
    assert rows["first_use"].tolist() == [False, True]            # the cell's own model is ultralytics: resnet50 is the first torchvision load
    assert len(mission.swap_training(rows, drop_first_use=False)) == 2 and len(mission.swap_training(rows)) == 1   # default drops first use (R6 ruling)
    assert mission.swap_training(rows, drop_first_use=True)["base_model"].tolist() == ["yolo11n"]
    LoadModel.fit(mission.swap_rows(cat, sm.PARAMS))                              # the rows are LoadModel input
    with pytest.raises(ValueError, match="no parameter count"):
        mission.swap_rows(c, {("yolo11n", 640): 1.0})


def test_idle_rows_bins_per_second_and_skips_short_phases(root):
    cat = data.catalogue(root)
    r = mission.idle_rows(cat[cat["cell_id"] == "v6_S_2400_r0"], IDLE)
    assert set(r["label"]) == {"mission:0:idle", "mission:3:idle"}                  # the 3 s idle is below IDLE_MIN_S
    a = r[r["label"] == "mission:0:idle"]
    assert len(a) == 30 and a["t_s"].iloc[0] == pytest.approx(0.5) and a["t_s"].iloc[-1] == pytest.approx(29.5)
    assert a["w_s"].sum() == pytest.approx(30.0) and set(a["P0_W"]) == {4.0} and set(a["cpu_key"]) == {"2400"}
    assert a["P_W"].iloc[0] == pytest.approx(4.0 * (0.9 + 0.1 * math.exp(-0.5 / 20)), rel=1e-3)
    with pytest.raises(ValueError, match="no idle-table row"):
        mission.idle_rows(cat[cat["cell_id"] == "v6_S_2400_r0"], IDLE[IDLE["cpu_key"] == "2000"])


def test_idle_model_recovers_r_and_tau_from_a_synthetic_trace(root):
    cat = data.catalogue(root)
    ir = mission.idle_rows(cat[cat["source"] == "v6"], IDLE)
    m = IdleModel.fit(ir)
    for ck in ("2400", "2000"):
        r, tau = m.params_for(ck)
        assert r == pytest.approx(0.9, abs=0.005) and tau == pytest.approx(20.0, rel=0.05)
    assert m.n_phases == {"2400": 4, "2000": 4}
    assert m.q < 0.02                                                              # exact exponential: only binning error
    e, lo, hi = m.predict(4.0, 60.0, "2400")
    assert e == pytest.approx(4.0 * (0.9 * 60 + 0.1 * 20 * (1 - math.exp(-3))), rel=0.01) and lo < e < hi
    d = m.describe()
    assert set(d["per_cpu_key"]) == {"2000", "2400"} and d["pooled"]["n_phases"] == 8


def test_idle_model_few_phases_take_the_pooled_fit_and_band_follows_the_scatter(root):
    cat = data.catalogue(root)
    ir = mission.idle_rows(cat, IDLE)                                               # the Z cell has 2 idle phases at 2400
    assert set(IdleModel.fit(ir).params) == {"2000", "2400"}                        # 2400 has 4 + 2 phases
    only = ir[(ir["cell_id"] == "mission_Z_2400_r00") | (ir["cpu_key"] == "2000")]
    m2 = IdleModel.fit(only)
    assert "2400" not in m2.params and m2.params_for("2400") == m2.pooled           # 2 phases < MIN_PHASES
    assert m2.pooled[0] == pytest.approx(0.9, abs=0.01) and np.isfinite(m2.q)


def test_replay_on_synthetic_cells_isolates_the_two_models(root, tmp_path):
    cat = data.catalogue(root)
    cold = LoadModel.fit(pd.DataFrame([{"base_model": m, "imgsz": 224, "params": p, "precision": "fp32", "cpu_mhz": 2400,
                                        "E_load_J": 2.0 * p / 1e6, "t_load_s": 0.5 * p / 1e6}
                                       for m, p in (("a", 2e6), ("b", 5e6), ("c", 11e6), ("d", 25e6))]))
    params = {**sm.PARAMS}
    v = mission.r6_replay(tmp_path / "out", cat=cat, idle=IDLE, params=params, cold=cold)
    assert (tmp_path / "out" / "mission_replay.csv").is_file()
    assert set(v["profile"]) == {"S", "Z"} and set(v["scope"]) == {"swap", "idle", "swap+idle", "mission"} and set(v["model_set"]) == {"r6", "r5"}
    assert v["status"].str.startswith("EXPLORATORY").all()
    s = v[(v["scope"] == "idle") & (v["profile"] == "S") & (v["model_set"] == "r5")]
    assert (s["err_pct"] > 3).all()                                                 # constant 4 W overshoots an idle that decays to 3.6 W
    r6 = v[(v["scope"] == "idle") & (v["profile"] == "S") & (v["model_set"] == "r6")]
    assert r6["ape"].max() < 0.01                                                   # fitted on Z's exact decay, held-out S
    mis = v[(v["scope"] == "mission") & (v["profile"] == "S") & (v["model_set"] == "r5")]
    assert len(mis) == 4 and (mis["truth_J"] > 0).all()
    summ = mission.replay_summary(v)
    assert {"n", "median_ape_pct", "total_err_pct"} <= set(summ.columns) and len(summ) == 16


def test_real_replay_and_swap_rows_when_the_v6_cells_exist(real_data):
    cat = data.catalogue()
    if not (cat["source"] == "v6").any():
        pytest.skip("no v6 cells")
    import lockbox5
    mc = lockbox5.mission_cells(cat)
    sw = mission.swap_rows(mc)
    assert len(sw) >= 70 and set(sw["precision"]) == {"fp32"} and (sw["E_load_J"] > 0).all()
    assert sw["E_load_J"].median() < 20.0                      # in-process swaps, not 20 s cold starts
