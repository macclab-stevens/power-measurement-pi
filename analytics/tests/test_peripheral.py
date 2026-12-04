"""Camera and radio phase power (peripheral.py, protocol P5): the per-cell steady power and filters, the leave-one-repeat-out
reproducibility, the peripheral_power.csv table that `mission.compose` prices from, the Wi-Fi association delta and the
exploratory duty check. Synthetic cells first, then the packaged v7 cells (fixture real_v7)."""
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import lockbox5
import mission
import peripheral
import r7
import settings

REPO_ANALYTICS = settings.HERE


def _cell(tmp_path, cid, kind="camera", fps=15, mode=None, mbps=None, p_startup=6.0, p_steady=5.0, startup=3.0, dur=20.0,
          dt=0.1, align=True, meta=None, phase=None, cpu=2400):
    """A synthetic r7p cell: a 2 s unlabelled lead-in at 4 W, then the labelled phase (startup at p_startup, rest at p_steady)."""
    d = tmp_path / cid
    d.mkdir(parents=True)
    n0, n = int(2 / dt), int(round(dur / dt))
    ph = {"i": 0, "label": "mission:0:" + kind, "kind": kind, "duration_s": dur}
    if kind == "camera":
        ph.update(fps=fps, open_s=startup - 2.0, warm_s=2.0, achieved_fps=float(fps), fps_ok=True)
    else:
        ph.update(mode=mode, mbps=mbps, achieved_mbps=float(mbps or 0), wlan0_state="up", rate_ok=True,
                  egress_dev="wlan0" if mode == "tx" else None, bound_dev="wlan0" if mode == "tx" else None)
    ph.update(phase or {})
    m = {"cpu_mhz_pinned": cpu, "baseline_W": 4.9, "radio_link_fault": [], "mission": {"phases": [ph]}}
    m.update(meta or {})
    (d / "run_meta.json").write_text(json.dumps(m))
    (d / "alignment.json").write_text(json.dumps({"pass": align}))
    t = np.arange(n0 + n) * dt
    p = np.r_[np.full(n0, 4.0), np.where(np.arange(n) * dt < startup, p_startup, p_steady)] if kind == "camera" else \
        np.r_[np.full(n0, 4.0), np.full(n, p_steady)]
    lab = np.r_[np.full(n0, None), np.full(n, "mission:0:" + kind)]
    pq.write_table(pa.table({"t_s": t, "P_W": p, "phase": pa.array(lab, type=pa.string())}), d / "power_trace.parquet")
    return {"cell_id": cid, "path": str(d), "cpu_mhz": cpu}


def _qc(*ids, primary=True):
    return pd.DataFrame({"cell_id": list(ids), "primary": primary})


def test_steady_power_and_startup_energy(tmp_path):
    c = _cell(tmp_path, "r7p_camera_fps15_2400_r00")
    r = peripheral.cell_rows(pd.DataFrame([c]), _qc(c["cell_id"])).iloc[0]
    assert r["P_steady_W"] == pytest.approx(5.0) and r["startup_s"] == pytest.approx(3.0)
    assert r["startup_J"] == pytest.approx(6.0 * 3.0, rel=0.02)
    assert r["P_phase_W"] == pytest.approx((6.0 * 3.0 + 5.0 * 17.0) / 20.0, rel=0.01)
    assert r["phase_s"] == pytest.approx(20.0, abs=0.2) and r["baseline_W"] == 4.9
    assert (r["kind"], r["fps"], r["cpu_mhz"], r["repeat"]) == ("camera", 15, 2400, 0) and r["passes"] and r["why"] == ""


def test_radio_has_no_startup_and_idle_mbps_is_zero(tmp_path):
    a = _cell(tmp_path, "r7p_radio_idle_2400_r00", "radio", mode="idle", mbps=None, p_steady=3.2)
    b = _cell(tmp_path, "r7p_radio_tx5_2400_r01", "radio", mode="tx", mbps=5, p_steady=4.0)
    r = peripheral.cell_rows(pd.DataFrame([a, b]), _qc(a["cell_id"], b["cell_id"])).set_index("cell_id")
    assert r.loc[a["cell_id"], "startup_s"] == 0 and r.loc[a["cell_id"], "startup_J"] == 0
    assert r.loc[a["cell_id"], "mbps"] == 0 and r.loc[b["cell_id"], "mbps"] == 5 and r.loc[b["cell_id"], "repeat"] == 1
    assert r.loc[a["cell_id"], "P_steady_W"] == pytest.approx(3.2) and r.loc[b["cell_id"], "mode"] == "tx"


@pytest.mark.parametrize("kind,kw,phase,meta,align,primary,why", [
    ("camera", {}, {"fps_ok": False}, None, True, True, "fps_ok"),
    ("radio", {"mode": "tx", "mbps": 5}, {"rate_ok": False}, None, True, True, "rate_ok"),
    ("radio", {"mode": "tx", "mbps": 5}, {"egress_dev": "eth0"}, None, True, True, "egress_dev"),
    ("radio", {"mode": "tx", "mbps": 5}, {"bound_dev": "eth0"}, None, True, True, "bound_dev"),
    ("radio", {"mode": "idle"}, {"wlan0_state": "down"}, None, True, True, "wlan0_state"),
    ("radio", {"mode": "tx", "mbps": 5}, None, {"radio_link_fault": ["wlan0 dropped"]}, True, True, "radio_link_fault"),
    ("camera", {}, None, None, False, True, "alignment"),
    ("camera", {}, None, None, True, False, "not QC-primary"),
])
def test_each_filter_fails_a_cell_with_its_reason(tmp_path, kind, kw, phase, meta, align, primary, why):
    c = _cell(tmp_path, f"r7p_{kind}_x_2400_r00", kind, phase=phase, meta=meta, align=align, **kw)
    r = peripheral.cell_rows(pd.DataFrame([c]), _qc(c["cell_id"], primary=primary)).iloc[0]
    assert not r["passes"] and why in r["why"]


def test_idle_radio_does_not_need_the_tx_devices(tmp_path):
    c = _cell(tmp_path, "r7p_radio_idle_2400_r00", "radio", mode="idle")
    assert peripheral.cell_rows(pd.DataFrame([c]), _qc(c["cell_id"])).iloc[0]["passes"]


def _rows(unit_powers, kind="camera", **kw):
    out = []
    for k, ps in enumerate(unit_powers):
        for rep, p in enumerate(ps):
            out.append(dict(cell_id=f"c{k}_{rep}", kind=kind, fps=5 + k if kind == "camera" else np.nan,
                            mode=np.nan if kind == "camera" else "tx", mbps=np.nan if kind == "camera" else float(k),
                            cpu_mhz=2400, repeat=rep, achieved_fps=5.0, achieved_mbps=0.0, passes=p is not None,
                            P_steady_W=p if p is not None else 9.9, P_phase_W=(p or 9.9) + 0.1, startup_s=3.0, startup_J=18.0,
                            phase_s=20.0, baseline_W=4.9, **kw))
    return pd.DataFrame(out)


def test_repro_reproducible_and_just_above_three_percent():
    rp = peripheral.repro(_rows([[5.00, 5.10], [5.00, 5.00 * 1.0316]]))
    assert list(rp["n_pass"]) == [2, 2]
    assert rp.loc[0, "rel_range"] == pytest.approx(0.10 / 5.05) and rp.loc[0, "reproducible"]
    assert rp.loc[1, "rel_range"] > 0.03 and not rp.loc[1, "reproducible"]
    assert rp.loc[0, "rel_range_phase"] == pytest.approx(0.10 / 5.15)
    assert rp.loc[0, "rel_range_dynamic"] == pytest.approx(0.10 / 0.15)       # exploratory: (P - baseline) is a few tenths


def test_repro_single_passing_repeat_is_not_evaluable():
    rp = peripheral.repro(_rows([[5.00, None]]))
    assert rp.loc[0, "n_pass"] == 1 and np.isnan(rp.loc[0, "rel_range"]) and not rp.loc[0, "reproducible"]


def test_build_table_single_repeat_band_and_columns():
    rows = _rows([[5.00, None], [5.00, 5.10]])
    t = peripheral.build_table(rows, peripheral.repro(rows))
    one, two = t.iloc[0], t.iloc[1]
    assert one["P_W"] == 5.0 and one["lo_W"] == pytest.approx(5.0 * 0.97) and one["hi_W"] == pytest.approx(5.0 * 1.03)
    assert not one["reproducible"] and one["n_cells"] == 1
    assert two["P_W"] == pytest.approx(5.05) and two["lo_W"] == pytest.approx(5.05 * 0.97)      # rel_range 1.98 % -> h = 3 %
    assert list(t.columns[:10]) == ["kind", "fps", "mode", "mbps", "cpu_mhz", "P_W", "lo_W", "hi_W", "startup_s", "startup_J"]
    assert {"n_cells", "achieved_fps", "achieved_mbps", "rel_range", "reproducible", "cell_ids"} <= set(t.columns)


def test_build_table_widens_to_the_rel_range_and_keeps_a_failed_unit():
    rows = _rows([[5.0, 5.5]])
    t = peripheral.build_table(rows, peripheral.repro(rows)).iloc[0]
    rr = 0.5 / 5.25
    assert rr > 0.03 and not t["reproducible"] and t["lo_W"] == pytest.approx(5.25 * (1 - rr)) and t["hi_W"] == pytest.approx(5.25 * (1 + rr))


def test_build_table_drops_a_unit_without_a_passing_cell():
    rows = _rows([[None, None], [5.0, 5.0]])
    assert len(peripheral.build_table(rows, peripheral.repro(rows))) == 1


def test_build_table_round_trips_through_mission_lookup_and_compose_cost(tmp_path):
    cam = _rows([[5.0, 5.0]])
    cam["fps"] = 15
    rad = pd.DataFrame([dict(cell_id=f"r{i}", kind="radio", fps=np.nan, mode="idle", mbps=0.0, cpu_mhz=2400, repeat=i,
                             achieved_fps=np.nan, achieved_mbps=0.0, passes=True, P_steady_W=3.2, P_phase_W=3.2, startup_s=0.0,
                             startup_J=0.0, phase_s=60.0, baseline_W=4.9) for i in range(2)])
    rows = pd.concat([cam, rad], ignore_index=True)
    t = peripheral.build_table(rows, peripheral.repro(rows))
    p = tmp_path / "p.csv"
    t.to_csv(p, index=False)
    t = mission.load_peripheral(p)
    row = mission.peripheral_row(t, {"kind": "camera", "fps": 15}, 2400)
    assert row is not None and row["P_W"] == 5.0
    assert mission.peripheral_row(t, {"kind": "radio", "mode": "idle"}, 2400)["P_W"] == pytest.approx(3.2)
    assert mission.peripheral_row(t, {"kind": "radio", "mode": "idle"}, 1500) is None
    idle = mission.Idle(P_W=3.0, lo_W=2.9, hi_W=3.1)
    prof = {"rig": "nov2026", "cpu_mhz": 2400, "fan_mode": "full", "phases": [{"kind": "camera", "fps": 15, "duration_s": 60}]}
    res = mission.compose(prof, {}, {}, idle, peripheral=t)
    assert res["complete"] and res["E_J"] == pytest.approx(18.0 + 5.0 * (60 - 3.0))


def test_wifi_assoc_delta_on_a_synthetic_table_loads_nothing():
    t = pd.DataFrame([dict(kind="radio", fps=np.nan, mode="idle", mbps=0.0, cpu_mhz=2400, P_W=3.20, lo_W=3.1, hi_W=3.3)])
    assert peripheral.wifi_assoc_delta_W(t, 2400, idle_W=3.00) == pytest.approx(0.20)
    assert peripheral.wifi_assoc_delta_W(t, 1500, idle_W=3.00) is None       # no radio idle row at that clock
    assert peripheral.wifi_assoc_delta_W(t.iloc[0:0], 2400, idle_W=3.00) is None
    # lockbox5.MANIFEST is hidden by the autouse fixture: loading the R6 bundle would have raised


def test_import_does_not_pull_mission_lockbox_or_r7():
    code = ("import sys, peripheral; "
            "bad = [m for m in ('mission', 'lockbox4', 'lockbox5', 'r7') if m in sys.modules]; print(bad); sys.exit(bool(bad))")
    r = subprocess.run([sys.executable, "-c", code], cwd=REPO_ANALYTICS, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_phase5_exit_has_the_exit_columns_and_defers_p5b():
    rp = peripheral.repro(_rows([[5.00, 5.10], [5.0, 5.02]]))
    ex = r7.phase5_exit(rp)
    assert list(ex.columns) == r7.EXIT_COLUMNS
    a, b = ex.set_index("criterion_id").loc["P5-a"], ex.set_index("criterion_id").loc["P5-b"]
    assert a["status"] == "met" and a["value_pct"] == pytest.approx(100 * 0.10 / 5.05) and a["bound_pct"] == 3.0 and a["n"] == 2
    assert b["status"] == "deferred" and "mission 3 (Phase 7)" in b["note"]


def test_phase5_exit_not_met_and_not_evaluable():
    ex = r7.phase5_exit(peripheral.repro(_rows([[5.0, 5.5], [5.0, 5.0]]))).set_index("criterion_id")
    assert ex.loc["P5-a", "status"] == "not met" and ex.loc["P5-a", "value_pct"] > 3.0
    ex = r7.phase5_exit(peripheral.repro(_rows([[5.0, None], [5.0, 5.0]]))).set_index("criterion_id")
    assert ex.loc["P5-a", "status"] == "not evaluable"


def test_check_p5_counts():
    assert r7.check_p5_counts(peripheral.repro(_rows([[5.0, 5.0]] * 6))) == ["radio units: 0, expected 4"]


# ------------------------------------------------------------------ the packaged cells

@pytest.fixture(scope="module")
def real_rows():
    import data
    root = settings.data_root()
    if not (root / "v7" / "cells").is_dir():
        pytest.skip("real v7 dataset not present")
    cat = data.catalogue()
    led = pd.read_csv(r7.OUT / "v7_ledger.csv")
    ids = led.loc[(led["group"] == "r7p") & (led["role"] == "p5") & (led["status"] == "record"), "cell_id"]
    qc_ = pd.read_csv(r7.OUT / "qc_v7.csv")
    return peripheral.cell_rows(cat[cat["cell_id"].isin(set(ids))].reset_index(drop=True), qc_)


def test_real_all_record_cells_pass(real_rows):
    assert len(real_rows) == 20 and real_rows["passes"].all(), real_rows.loc[~real_rows["passes"], ["cell_id", "why"]]
    rp = peripheral.repro(real_rows)
    assert (rp["kind"] == "camera").sum() == 6 and (rp["kind"] == "radio").sum() == 4 and (rp["n_pass"] == 2).all()


def test_real_known_cells(real_rows):
    r = real_rows.set_index("cell_id")
    c = r.loc["r7p_camera_fps15_2400_r00"]
    assert c["startup_s"] == pytest.approx(0.1218 + 2.2938) and c["P_steady_W"] == pytest.approx(4.961, abs=0.01)
    assert r.loc["r7p_radio_tx20_2400_r00", "P_steady_W"] == pytest.approx(5.533, abs=0.01)


def test_real_committed_table_and_wifi_delta(monkeypatch):
    t = mission.load_peripheral(r7.OUT / "peripheral_power.csv")
    assert t is not None and len(t) == 10
    monkeypatch.setattr(lockbox5, "MANIFEST", settings.HERE / "reports" / "r6" / "lockbox5_frozen.json")   # the autouse fixture hides it
    d = peripheral.wifi_assoc_delta_W(t)
    assert d is not None and np.isfinite(d)


def test_real_duty_check_is_six_exploratory_rows(real_v7, monkeypatch):
    monkeypatch.setattr(lockbox5, "MANIFEST", settings.HERE / "reports" / "r6" / "lockbox5_frozen.json")
    dc = peripheral.duty_check(mission.load_peripheral(r7.OUT / "peripheral_power.csv"))
    assert len(dc) == 6 and (dc["label"] == "exploratory").all()
    assert np.isfinite(dc[["pred_J", "truth_J", "ape_pct"]].to_numpy(float)).all()


# ------------------------------------------------------------------ final fix round X1: the P5 filters for any phase of a cell

def _mission_cell(tmp_path, cid="mission_x_r00", **kw):
    """A cell whose mission has idle (0), a good camera (1), a camera with fps_ok False (2) and a radio tx with the wrong egress (3)."""
    cam = {"i": 1, "label": "mission:1:camera", "kind": "camera", "duration_s": 5, "fps": 15, "open_s": 1.0, "warm_s": 2.0,
           "achieved_fps": 15.0, "fps_ok": True}
    phases = [{"i": 0, "label": "mission:0:idle", "kind": "idle", "duration_s": 5}, cam, {**cam, "i": 2, "fps_ok": False},
              {"i": 3, "label": "mission:3:radio", "kind": "radio", "mode": "tx", "mbps": 5, "duration_s": 5, "achieved_mbps": 5.0,
               "wlan0_state": "up", "rate_ok": True, "egress_dev": "eth0", "bound_dev": "wlan0"}]
    return _cell(tmp_path, cid, meta={"mission": {"phases": phases}, **kw.pop("meta", {})}, **kw)


def test_phase_passes_applies_the_filters_to_any_phase_of_a_cell(tmp_path):
    c = _mission_cell(tmp_path)
    assert peripheral.phase_passes(c, 1, qc_primary=True) == (True, "")
    ok, why = peripheral.phase_passes(c, 2, qc_primary=True)
    assert not ok and why == "fps_ok"
    ok, why = peripheral.phase_passes(c, 3, qc_primary=True)
    assert not ok and why == "egress_dev"
    ok, why = peripheral.phase_passes(c, 0, qc_primary=True)
    assert not ok and "not a camera or radio phase" in why
    assert peripheral.phase_passes(c, 1, qc_primary=False) == (False, "not QC-primary")
    bad = _mission_cell(tmp_path, "mission_y_r00", align=False, meta={"radio_link_fault": ["wlan0 dropped"]})
    assert peripheral.phase_passes(bad, 1, qc_primary=True) == (False, "alignment")                 # a cell-level failure fails every phase
    assert peripheral.phase_passes(bad, 3, qc_primary=True)[1] == "alignment; radio_link_fault; egress_dev"
    with pytest.raises(IndexError):
        peripheral.phase_passes(c, 9, qc_primary=True)


def test_phase_passes_without_qc_primary_reads_the_committed_v7_qc(tmp_path):
    c = _cell(tmp_path, "r7p_camera_fps15_not_in_qc_r00")                                             # not in the committed qc_v7.csv
    assert peripheral.phase_passes(c, 0) == (False, "not QC-primary")
    real = sorted(r7.qc_primary_v7())[0]
    assert real in r7.qc_primary_v7() and peripheral.phase_passes({**c, "cell_id": real}, 0) == (True, "")


def test_cell_rows_uses_phase_passes_for_phase_zero(tmp_path, monkeypatch):
    c = _cell(tmp_path, "r7p_camera_fps15_2400_r00")
    seen = []
    real = peripheral.phase_passes
    monkeypatch.setattr(peripheral, "phase_passes", lambda *a, **k: seen.append((a[1], k)) or real(*a, **k))
    r = peripheral.cell_rows(pd.DataFrame([c]), _qc(c["cell_id"])).iloc[0]
    assert seen and seen[0][0] == 0 and r["passes"]
