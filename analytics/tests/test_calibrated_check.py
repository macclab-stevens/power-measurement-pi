"""calibrated-check (timing vs the R6 table, spread, clock transfer, calibration file) and calibrated-replay, on fixtures."""
import json

import numpy as np
import pandas as pd
import pytest

import calibrated
import calibrated_check as cc
import cli
from test_calibrated import timing_doc, write


def table():
    rows = [("A", "resnet18", 2400, 100.0, "c0;c1"), ("A", "resnet18", 2000, 125.0, "c2"), ("A", "resnet18", 1500, 160.0, "c3"),
            ("B", "resnet50", 2400, 200.0, "c4"), ("C", "resnet50", 2000, 300.0, "c5")]
    return pd.DataFrame([{"config_key": f"{k}{mhz}", "base_model": m, "imgsz": 224, "precision": "fp32", "threads": 4, "batch": 1,
                          "cpu_mhz": mhz, "cell_ids": c, "latency_ms": lat} for k, m, mhz, lat, c in rows]
                        ).assign(base_model=lambda d: d["base_model"])


def session(tmp_path, name, specs):
    d = tmp_path / name
    d.mkdir()
    for i, (model, mhz, mean, med) in enumerate(specs):
        write(d, f"{i}.json", timing_doc(model=f"torchvision:{model}", mean=mean, median=med, mhz=mhz, arm_max=mhz))
    return d


def cells(tmp_path):
    idx = {}
    for cid, med in (("c0", 96.0), ("c1", 98.0), ("c2", 120.0), ("c3", 150.0), ("c4", 190.0)):
        d = tmp_path / "cells" / cid
        d.mkdir(parents=True)
        (d / "run_meta.json").write_text(json.dumps({"batch": 1, "latency_ms_per_frame": {"median": med}}))
        idx[cid] = d
    return idx                                       # c5 is unreachable: its configuration has no median ratio


S1 = [("resnet18", 2400, 98.0, 97.0), ("resnet18", 2000, 124.0, 123.0), ("resnet18", 1500, 158.0, 157.0),
      ("resnet50", 2400, 196.0, 195.0), ("resnet50", 2000, 300.0, 299.0)]
S2 = [("resnet18", 2400, 101.0, 100.0), ("resnet50", 2400, 196.0, 195.0)]
RATIO = {(2400, 2000): 1.25, (2400, 1500): 1.6}


def test_check_one_session_ratios_and_summary(tmp_path):
    res = cc.check(table(), [session(tmp_path, "d1", S1)], cells(tmp_path), lambda m, s, a, b: RATIO[(a, b)])
    df, s = res["rows"].set_index("config_key"), res["summary"]
    assert s["n"] == 5
    assert df.at["A2400", "ratio"] == pytest.approx(0.98) and df.at["B2400", "ratio"] == pytest.approx(0.98)
    assert df.at["A2000", "ratio"] == pytest.approx(124 / 125) and df.at["C2000", "ratio"] == pytest.approx(1.0)
    # median ratio: timing median / median of the cells' medians (A2400: 97 / 97)
    assert df.at["A2400", "ratio_median"] == pytest.approx(1.0) and df.at["B2400", "ratio_median"] == pytest.approx(195 / 190)
    assert np.isnan(df.at["C2000", "ratio_median"]) and s["n_median"] == 4
    assert s["median_abs_dev"] == pytest.approx(0.0125) and s["worst_abs_dev"] == pytest.approx(0.02)
    assert s["scale"] == pytest.approx(np.median([100 / 98, 125 / 124, 160 / 158, 200 / 196, 1.0]))
    ratios = np.array([0.98, 124 / 125, 158 / 160, 0.98, 1.0])
    assert s["rel"] == pytest.approx(np.percentile(np.abs(ratios / np.median(ratios) - 1), 90))
    assert "n_spread" not in s


def test_check_two_sessions_spread_and_averaged_timing(tmp_path):
    res = cc.check(table(), [session(tmp_path, "d1", S1), session(tmp_path, "d2", S2)], None, None)
    df, s = res["rows"].set_index("config_key"), res["summary"]
    assert df.at["A2400", "timing_mean_ms"] == pytest.approx(99.5) and df.at["A2400", "n_sessions"] == 2
    assert df.at["A2400", "session_spread"] == pytest.approx(101 / 98 - 1) and df.at["B2400", "session_spread"] == pytest.approx(0.0)
    assert s["n_spread"] == 2 and s["spread_max"] == pytest.approx(101 / 98 - 1)
    assert s["spread_median"] == pytest.approx((101 / 98 - 1) / 2) and s["spread_p90"] == pytest.approx(0.9 * (101 / 98 - 1))
    assert s["rel"] == max(s["rel_resid_p90"], s["spread_p90"]) and "n_median" not in s and "n_transfer" not in s


def test_clock_transfer_from_2400_to_1500_and_2000(tmp_path):
    res = cc.check(table(), [session(tmp_path, "d1", S1)], None, lambda m, s, a, b: RATIO[(a, b)])
    df, s = res["rows"].set_index("config_key"), res["summary"]
    assert df.at["A2000", "transfer_pred_ms"] == pytest.approx(98 * 1.25) and df.at["A2000", "transfer_err"] == pytest.approx(122.5 / 124 - 1)
    assert df.at["A1500", "transfer_err"] == pytest.approx(156.8 / 158 - 1)
    assert np.isnan(df.at["A2400", "transfer_err"]) and np.isnan(df.at["C2000", "transfer_err"])     # C has no 2400 / 1500
    assert s["n_transfer"] == 2 and s["transfer_max_abs"] == pytest.approx(1 - 122.5 / 124)


def test_check_skips_other_threads_and_unmatched(tmp_path):
    d = session(tmp_path, "d1", S1[:1])
    write(d, "t2.json", timing_doc(model="torchvision:resnet50", mhz=2400, arm_max=2400, threads=2))
    warns = []
    res = cc.check(table(), [d], None, None, warns)
    assert list(res["rows"]["config_key"]) == ["A2400"] and any("threads" in w for w in warns)


def test_cli_check_writes_csv_and_calibration(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(cc, "MIN_CALIBRATION_N", 5)
    t = tmp_path / "t.csv"
    table().to_csv(t, index=False)
    d1, d2 = session(tmp_path, "d1", S1), session(tmp_path, "d2", S2)
    out, cal = tmp_path / "o" / "c.csv", tmp_path / "r7" / "cal.json"
    assert cli.main(["calibrated-check", "--timing", str(d1), "--timing", str(d2), "--out", str(out), "--table", str(t),
                     "--calibration-out", str(cal)]) == 0
    assert len(pd.read_csv(out)) == 5
    doc = json.loads(cal.read_text())
    assert doc["n"] == 5 and doc["exploratory"] is False and doc["timing_dirs"] == [str(d1), str(d2)]
    assert doc["table"]["path"] == str(t) and len(doc["table"]["sha256"]) == 64 and doc["computed_utc"]
    loaded = calibrated.load_timing_calibration(cal)           # the file Task 3 reads validates
    assert loaded["scale"] == doc["scale"] and loaded["rel"] == doc["rel"]
    assert "cross-session spread" in capsys.readouterr().out


def _run_check(tmp_path, specs):
    t = tmp_path / "t.csv"
    table().to_csv(t, index=False)
    cal = tmp_path / "r7" / "cal.json"
    code = cli.main(["calibrated-check", "--timing", str(session(tmp_path, "d1", specs)), "--out", str(tmp_path / "c.csv"),
                     "--table", str(t), "--calibration-out", str(cal)])
    return code, cal


def test_cli_check_refuses_to_write_a_calibration_from_too_few_configs(tmp_path, capsys):
    code, cal = _run_check(tmp_path, S1)                       # 5 matched < MIN_CALIBRATION_N (10)
    assert code == 1 and not cal.exists()
    assert "at least 10" in capsys.readouterr().err


def test_cli_check_refuses_a_degenerate_rel(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(cc, "MIN_CALIBRATION_N", 1)
    code, cal = _run_check(tmp_path, [("resnet18", 2400, 10.0, 10.0), ("resnet18", 2000, 12.5, 12.5), ("resnet50", 2400, 1000.0, 1000.0)])   # ratios 0.1, 0.1, 5
    assert code == 1 and not cal.exists()
    assert "rel" in capsys.readouterr().err


def test_validate_calibration():
    assert cc.validate_calibration({"n": 12, "scale": 1.02, "rel": 0.03}) is None
    for bad in ({"n": 9, "scale": 1.0, "rel": 0.1}, {"n": 12, "scale": 0.0, "rel": 0.1}, {"n": 12, "scale": float("nan"), "rel": 0.1},
                {"n": 12, "scale": 1.0, "rel": 1.0}, {"n": 12, "scale": 1.0, "rel": float("inf")}):
        assert cc.validate_calibration(bad)


def lockbox_csv(path, cand, rows):
    """rows: (config_key, latency truth, power pred, energy truth)."""
    recs = []
    for k, lat, p, e in rows:
        for tgt, truth, pred in (("latency_ms", lat, lat * 1.1), ("mean_P_W", 0.0, p), ("energy_mJ", e, 0.0)):
            recs.append({"config_key": k, "model": k, "imgsz": 224, "candidate": cand, "target": tgt, "pred": pred, "truth": truth})
    pd.DataFrame(recs).to_csv(path, index=False)


def test_replay_energy_ape_and_summary(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    lockbox_csv(a, "AUTO", [("k1", 100.0, 10.0, 1100.0), ("k2", 50.0, 8.0, 380.0)])      # hat 1000 / 400: APE 1000/1100-.. below
    lockbox_csv(b, "AUTO_R6", [("k3", 10.0, 5.0, 50.0)])                                  # hat 50: APE 0
    df = cc.replay_table((("lb3", a, ("AUTO",)), ("lb5", b, ("AUTO_R6",))))
    assert df["exploratory"].all()
    ape = df.set_index("config_key")["ape"]
    assert ape["k1"] == pytest.approx(100 / 1100) and ape["k2"] == pytest.approx(20 / 380) and ape["k3"] == 0.0
    s = cc.replay_summary(df).set_index(["lockbox", "candidate"])
    assert s.at[("all", "AUTO family"), "mdape"] == pytest.approx(np.median([100 / 1100, 20 / 380, 0.0]))
    assert s.at[("all", "AUTO"), "maxape"] == pytest.approx(100 / 1100) and s.at[("lb5", "AUTO_R6"), "n"] == 1


def test_replay_cli_prints_exploratory_and_writes_csv(tmp_path, capsys):
    out = tmp_path / "r.csv"
    assert cli.main(["calibrated-replay", "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "exploratory" in printed and "dropped" in printed
    df = pd.read_csv(out)
    assert df["exploratory"].all()
    s = cc.replay_summary(df).set_index(["lockbox", "candidate"])      # the frozen lockbox CSVs: pinned (percentage points)
    for cand, md, mx in (("AUTO family", 2.46, 14.98), ("M4Physics", 2.03, 14.98)):
        assert s.at[("all", cand), "mdape"] * 100 == pytest.approx(md, abs=0.05)
        assert s.at[("all", cand), "maxape"] * 100 == pytest.approx(mx, abs=0.05)


def test_replay_counts_dropped_configurations(tmp_path):
    a = tmp_path / "a.csv"
    lockbox_csv(a, "AUTO", [("k1", 100.0, 10.0, 1100.0)])
    d = pd.read_csv(a)
    d = pd.concat([d, d[d["target"] == "energy_mJ"].assign(config_key="k9")])      # an energy row without latency or power rows
    d.to_csv(a, index=False)
    df = cc.replay_table((("lb3", a, ("AUTO",)),))
    assert len(df) == 1 and df.attrs["dropped"] == 1
