"""Block 1d: the R8 peripheral table (peripheral_r8.py) and the R8 freeze's use of it. Synthetic cells only: the real r8p data
does not exist when these tests are written; the R7 table is the committed, read-only reports/r7/peripheral_power.csv."""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import data
import lockbox as lb
import mission
import peripheral
import peripheral_r8
import r7
import r8
import r8data
import r8freeze
import lockbox6
import soak_r8
import test_r8freeze as t8

NAN = float("nan")
R7_CSV = r7.OUT / "peripheral_power.csv"
CAM = ("camera", 5.0, NAN, NAN, 2000)
TX2000 = ("radio", NAN, "tx", 5.0, 2000)
TX1500 = ("radio", NAN, "tx", 5.0, 1500)


def _cell(cid, unit, p=5.0, passes=True, repeat=0):
    kind, fps, mode, mbps, mhz = unit
    cam = kind == "camera"
    return dict(cell_id=cid, kind=kind, fps=fps, mode=mode, mbps=mbps, cpu_mhz=mhz, repeat=repeat,
                achieved_fps=fps if cam else NAN, achieved_mbps=NAN if cam else mbps, fps_ok=True, rate_ok=True,
                egress_dev=None, bound_dev=None, wlan0_state="up", radio_link_fault=False, alignment_pass=True,
                qc_primary=True, passes=passes, why="" if passes else "x", P_steady_W=p, P_phase_W=p,
                startup_s=2.8 if cam else 0.0, startup_J=11.0 if cam else 0.0, phase_s=60.0, baseline_W=4.9)


def _rows(spec):
    """spec: {unit: [(cell_id, P_W, passes), ...]} -> a peripheral.CELL_COLUMNS frame."""
    out = [_cell(c, u, p, ok, i) for u, reps in spec.items() for i, (c, p, ok) in enumerate(reps)]
    return pd.DataFrame(out, columns=peripheral.CELL_COLUMNS)


def _good():
    return _rows({
        CAM: [("r8p_camera_fps5_2000_r00", 4.50, True), ("r8p_camera_fps5_2000_r01", 4.52, True)],
        TX2000: [("r8p_radio_tx5_2000_r00", 5.00, True), ("r8p_radio_tx5_2000_r01", 5.20, True)],
        TX1500: [("r8p_radio_tx5_1500_r00", 4.80, True), ("r8p_radio_tx5_1500_r01", 4.81, True)],
    })


def _r7():
    return pd.read_csv(R7_CSV)


def test_build_keeps_r7_rows_identical_and_appends_three_units():
    r7t = _r7()
    t = peripheral_r8.build_peripheral_r8(_good(), r7t)
    assert len(t) == len(r7t) + 3 and list(t.columns) == list(r7t.columns)
    assert t.iloc[:len(r7t)].to_csv(index=False) == r7t.to_csv(index=False)
    new = t.iloc[len(r7t):].reset_index(drop=True)
    by = {(r.kind, r.cpu_mhz): r for r in new.itertuples()}
    cam, tx20, tx15 = by[("camera", 2000)], by[("radio", 2000)], by[("radio", 1500)]
    assert cam.P_W == pytest.approx(4.51) and cam.fps == 5.0 and tx20.mode == "tx" and tx20.mbps == 5.0
    assert (cam.lo_W, cam.hi_W) == pytest.approx((4.51 * 0.97, 4.51 * 1.03))
    assert cam.reproducible and tx15.reproducible
    # the tx5 @ 2000 pair differs by 0.2 / 5.1 = 3.9 %: not reproducible, band widened to the relative range
    assert tx20.P_W == pytest.approx(5.10) and not tx20.reproducible
    assert tx20.rel_range == pytest.approx(0.2 / 5.1)
    assert (tx20.P_W - tx20.lo_W) / tx20.P_W == pytest.approx(0.2 / 5.1) and (tx20.hi_W - tx20.P_W) / tx20.P_W == pytest.approx(0.2 / 5.1)
    assert (cam.P_W - cam.lo_W) / cam.P_W == pytest.approx(0.03)
    assert cam.cell_ids == "r8p_camera_fps5_2000_r00;r8p_camera_fps5_2000_r01"


def test_one_passing_repeat_gives_a_3_percent_band_and_not_reproducible():
    rows = _rows({CAM: [("r8p_camera_fps5_2000_r00", 4.5, True), ("r8p_camera_fps5_2000_r01", 9.0, False)]})
    r7t = _r7()
    t = peripheral_r8.build_peripheral_r8(rows, r7t).iloc[len(r7t):]
    assert len(t) == 1
    r = t.iloc[0]
    assert r["P_W"] == pytest.approx(4.5) and not r["reproducible"] and r["n_cells"] == 1
    assert (r["P_W"] - r["lo_W"]) / r["P_W"] == pytest.approx(0.03) and (r["hi_W"] - r["P_W"]) / r["P_W"] == pytest.approx(0.03)


def test_a_unit_with_no_passing_cell_is_absent():
    rows = _rows({CAM: [("r8p_camera_fps5_2000_r00", 4.5, False), ("r8p_camera_fps5_2000_r01", 4.5, False)],
                  TX1500: [("r8p_radio_tx5_1500_r00", 4.8, True), ("r8p_radio_tx5_1500_r01", 4.8, True)]})
    r7t = _r7()
    t = peripheral_r8.build_peripheral_r8(rows, r7t).iloc[len(r7t):]
    assert list(zip(t["kind"], t["cpu_mhz"])) == [("radio", 1500)]


def test_duplicate_unit_in_the_r7_table_raises():
    r7t = _r7()
    dup = _rows({("camera", 5.0, NAN, NAN, 1500): [("r8p_camera_fps5_1500_r00", 4.0, True), ("r8p_camera_fps5_1500_r01", 4.0, True)]})
    with pytest.raises(lb.LockboxError, match="already"):
        peripheral_r8.build_peripheral_r8(dup, r7t)


def test_block_1d_unit_already_in_the_r7_table_raises():
    r7t = pd.concat([_r7(), peripheral_r8.build_peripheral_r8(_good(), _r7()).iloc[-1:]], ignore_index=True)
    with pytest.raises(lb.LockboxError, match="already"):
        peripheral_r8.build_peripheral_r8(_good(), r7t)


def test_foreign_unit_raises():
    rows = _rows({("camera", 15.0, NAN, NAN, 2000): [("r8p_camera_fps15_2000_r00", 4.0, True), ("r8p_camera_fps15_2000_r01", 4.0, True)]})
    with pytest.raises(lb.LockboxError, match="not a Block 1d unit"):
        peripheral_r8.build_peripheral_r8(rows, _r7())


def test_non_r8p_cell_id_raises():
    rows = _good()
    rows.loc[0, "cell_id"] = "r7p_camera_fps5_2000_r00"
    with pytest.raises(lb.LockboxError, match="start with"):
        peripheral_r8.build_peripheral_r8(rows, _r7())


def test_units_constant_matches_cell_rows_nan_layout():
    assert len(peripheral_r8.R8P_UNITS) == 5
    assert {(u[0], u[2] if isinstance(u[2], str) else None, u[3] if u[0] == "radio" else None, u[4]) for u in peripheral_r8.R8P_UNITS} == {
        ("camera", None, None, 2000), ("radio", "tx", 5.0, 2000), ("radio", "tx", 5.0, 1500), ("radio", "idle", 0.0, 2000), ("radio", "idle", 0.0, 1500)}
    for u in peripheral_r8.R8P_UNITS:
        assert len(u) == len(peripheral.UNIT_KEYS)
    assert r8data.R8P_CELL_IDS == tuple(f"r8p_{a}_{m}_r{r:02d}" for a, m in
                                        (("camera_fps5", 2000), ("radio_tx5", 2000), ("radio_tx5", 1500), ("radio_idle", 2000),
                                         ("radio_idle", 1500)) for r in (0, 1))


def test_radio_idle_units_are_accepted_and_define_the_wifi_association_delta():
    """Block 1d second part: radio idle (associated, mbps 0 as `peripheral.cell_rows` writes it) at 2000 / 1500 MHz makes the P7-5 delta
    defined at those clocks (it is None without the row)."""
    idle2000, idle1500 = ("radio", NAN, "idle", 0.0, 2000), ("radio", NAN, "idle", 0.0, 1500)
    rows = pd.concat([_good(), _rows({idle2000: [("r8p_radio_idle_2000_r00", 4.55, True), ("r8p_radio_idle_2000_r01", 4.56, True)],
                                      idle1500: [("r8p_radio_idle_1500_r00", 4.00, True), ("r8p_radio_idle_1500_r01", 4.01, True)]})],
                     ignore_index=True)
    assert peripheral.wifi_assoc_delta_W(_r7(), 2000, idle_W=4.4765) is None
    t = peripheral_r8.build_peripheral_r8(rows, _r7())
    assert len(t) == len(_r7()) + 5
    assert peripheral.wifi_assoc_delta_W(t, 2000, idle_W=4.4765) == pytest.approx(4.555 - 4.4765)
    assert peripheral.wifi_assoc_delta_W(t, 1500, idle_W=3.9218) == pytest.approx(4.005 - 3.9218)
    assert r8data.PERIPHERAL_SOURCES_R8 == ("r8p",)


def test_r8p_is_catalogued_but_in_no_training_list():
    assert data.SOURCES.index("r8p") == data.SOURCES.index("r8soak") + 1
    assert "r8p" not in r8data.TRAIN_NEW and "r8p" not in r8data.R8_TRAIN_SOURCES
    assert "r8p" not in data.HOLDOUT_SOURCES and "r8p" not in r8data.NEW_PEAK_SOURCES


def _cat(ids):
    return pd.DataFrame({"cell_id": list(ids), "source": "r8p", "path": "/nonexistent"})


def _patch_rows(monkeypatch, ids, seen=None):
    monkeypatch.setattr(peripheral_r8, "r8p_qc_primary", lambda cat, der: set(ids))
    monkeypatch.setattr(peripheral, "cell_rows", lambda cells, qc: (seen.append((list(cells["cell_id"]), qc)) if seen is not None else None) or _good())
    monkeypatch.setattr(r8data, "_excluded_ids", lambda: set())


def test_peripheral_rows_r8_passes_the_catalogue_cells_and_qc(monkeypatch):
    seen = []
    _patch_rows(monkeypatch, r8data.R8P_CELL_IDS, seen)
    rows = peripheral_r8.peripheral_rows_r8(_cat(r8data.R8P_CELL_IDS), pd.DataFrame())
    assert len(rows) == 6 and seen[0][0] == list(r8data.R8P_CELL_IDS)
    assert set(seen[0][1].columns) >= {"cell_id", "primary"} and seen[0][1]["primary"].all()


def test_peripheral_rows_r8_missing_expected_cell_raises(monkeypatch):
    _patch_rows(monkeypatch, r8data.R8P_CELL_IDS)
    with pytest.raises(lb.LockboxError, match=r8data.R8P_CELL_IDS[-1]):
        peripheral_r8.peripheral_rows_r8(_cat(r8data.R8P_CELL_IDS[:-1]), pd.DataFrame())


def test_peripheral_rows_r8_missing_but_excluded_cell_is_allowed(monkeypatch):
    _patch_rows(monkeypatch, r8data.R8P_CELL_IDS)
    monkeypatch.setattr(r8data, "_excluded_ids", lambda: {r8data.R8P_CELL_IDS[-1]})
    assert len(peripheral_r8.peripheral_rows_r8(_cat(r8data.R8P_CELL_IDS[:-1]), pd.DataFrame())) == 6


def test_peripheral_rows_r8_extra_r8p_cell_raises(monkeypatch):
    _patch_rows(monkeypatch, r8data.R8P_CELL_IDS)
    with pytest.raises(lb.LockboxError, match="r8p_camera_fps15_2000_r00"):
        peripheral_r8.peripheral_rows_r8(_cat((*r8data.R8P_CELL_IDS, "r8p_camera_fps15_2000_r00")), pd.DataFrame())


def test_qc_primary_uses_run_qc_minus_exclusions(monkeypatch):
    import qc
    cat = pd.DataFrame({"cell_id": ["r8p_a", "r8p_b", "x_c"], "source": ["r8p", "r8p", "v7"]})
    seen = {}

    def fake(sub, der, bounds, known=None):
        seen["ids"], seen["known"] = list(sub["cell_id"]), known
        return pd.DataFrame({"cell_id": sub["cell_id"], "primary": [True, True]})

    monkeypatch.setattr(qc, "run_qc", fake)
    monkeypatch.setattr(r8data, "_excluded_ids", lambda: {"r8p_b"})
    assert peripheral_r8.r8p_qc_primary(cat, pd.DataFrame()) == {"r8p_a"}
    assert seen["ids"] == ["r8p_a", "r8p_b"] and seen["known"] is qc.R7_KNOWN


def test_freeze_reads_the_r8_table_and_r7_paths_keep_the_r7_one():
    assert r8freeze.PERIPHERAL_CSV.name == "peripheral_power_r8.csv" and r8freeze.PERIPHERAL_CSV.parent == r8.OUT
    assert lockbox6.PERIPHERAL_CSV == r7.OUT / "peripheral_power.csv" and str(lockbox6.PERIPHERAL_CSV).endswith("reports/r7/peripheral_power.csv")


def _synthetic_r8_table():
    return peripheral_r8.build_peripheral_r8(_good(), _r7())


@pytest.fixture(scope="module")
def ctx():
    t = pd.read_csv(r7.OUT / "mode_a_configs_r7.csv")
    lmt = pd.read_csv(r7.OUT / "lm_table.csv")
    cal = {"scale": 1.0, "offset_ms": 0.0, "rel": 0.04, "sha256": "0" * 64, "flags": []}
    return r8freeze.fit_ctx_r8(t, None, dict(t8.ALL_MET_RULES), calibration=cal, lm_table=lmt, trained_classes=t8.TRAINED)


def _m4b_like():
    return {"name": "M4B-like", "rig": "nov2026", "cpu_mhz": 2000, "fan_mode": "full", "phases": [
        {"kind": "idle", "duration_s": 32},
        {"kind": "swap", "model": "resnet18", "imgsz": 224},
        {"kind": "infer", "model": "resnet18", "imgsz": 224, "n_images": 20, "gap_s": 0.0},
        {"kind": "radio", "duration_s": 20, "mode": "tx", "target": "10.0.0.1:9999", "mbps": 5},
        {"kind": "camera", "duration_s": 15, "fps": 5}]}


def test_r8_freeze_composer_prices_the_block_1d_units_and_r7_table_does_not(ctx):
    rules = {**t8.ALL_MET_RULES}
    ok = r8freeze.predict_mission_r8(_m4b_like(), t8._minimal_bundle(ctx, rules, _synthetic_r8_table(), None), request="spec")
    assert not any("no peripheral data" in f for f in ok["flags"]) and ok["complete"]
    old = r8freeze.predict_mission_r8(_m4b_like(), t8._minimal_bundle(ctx, rules, _r7(), None), request="spec")
    assert any("no peripheral data" in f for f in old["flags"]) and not old["complete"]


def test_cmd_peripheral_writes_three_csvs_and_prints_one_line_per_unit(tmp_path, monkeypatch, capsys):
    import argparse
    monkeypatch.setattr(r8, "check_prereg", lambda *a, **k: None)
    monkeypatch.setattr(peripheral_r8, "peripheral_rows_r8", lambda *a, **k: _good())
    assert peripheral_r8.cmd_peripheral(argparse.Namespace(out=str(tmp_path / "o"))) == 0
    for n in ("peripheral_cells_r8.csv", "peripheral_repro_r8.csv", "peripheral_power_r8.csv"):
        assert (tmp_path / "o" / n).is_file()
    got = pd.read_csv(tmp_path / "o" / "peripheral_power_r8.csv")
    assert len(got) == len(_r7()) + 3
    out = capsys.readouterr().out
    assert out.count("n_pass 2") == 3 and "reproducible False" in out


def test_cli_wires_r8_peripheral():
    import cli
    import argparse as ap
    top = ap.ArgumentParser()
    cli.add_r8_args(top)
    a = top.parse_args(["peripheral", "--out", "x"])
    assert a.r8_cmd == "peripheral" and a.out == "x"
