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
    t = df["timing_mean_ms"].to_numpy()
    y = df["table_latency_ms"].to_numpy()
    sc, off = cc.fit_affine(t, y)
    assert s["scale"] == pytest.approx(sc) and s["offset_ms"] == pytest.approx(off) and s["method"] == "affine-lomo"
    assert s["rel"] == pytest.approx(s["lomo_p90"]) and s["transfer_rel"] is None      # 2 transfer predictions < 10
    assert "n_spread" not in s


def test_check_two_sessions_spread_and_averaged_timing(tmp_path):
    res = cc.check(table(), [session(tmp_path, "d1", S1), session(tmp_path, "d2", S2)], None, None)
    df, s = res["rows"].set_index("config_key"), res["summary"]
    assert df.at["A2400", "timing_mean_ms"] == pytest.approx(99.5) and df.at["A2400", "n_sessions"] == 2
    assert df.at["A2400", "session_spread"] == pytest.approx(101 / 98 - 1) and df.at["B2400", "session_spread"] == pytest.approx(0.0)
    assert s["n_spread"] == 2 and s["spread_max"] == pytest.approx(101 / 98 - 1)
    assert s["spread_median"] == pytest.approx((101 / 98 - 1) / 2) and s["spread_p90"] == pytest.approx(0.9 * (101 / 98 - 1))
    assert s["rel"] == max(s["lomo_p90"], s["spread_p90"]) and "n_median" not in s and "n_transfer" not in s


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
    assert loaded["scale"] == doc["scale"] and loaded["rel"] == doc["rel"] and loaded["offset_ms"] == doc["offset_ms"]
    assert doc["method"] == "affine-lomo" and doc["transfer_rel"] is None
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


def test_validate_calibration_new_fields():
    ok = {"n": 12, "scale": 1.02, "rel": 0.03}
    assert cc.validate_calibration({**ok, "offset_ms": 0.9, "transfer_rel": 0.06}) is None
    assert cc.validate_calibration({**ok, "offset_ms": -49.0, "transfer_rel": None}) is None
    for bad in ({"offset_ms": 50.0}, {"offset_ms": -50.0}, {"offset_ms": float("nan")}, {"offset_ms": 0.0, "transfer_rel": 1.0},
                {"offset_ms": 0.0, "transfer_rel": -0.1}, {"offset_ms": 0.0, "transfer_rel": float("nan")}):
        assert cc.validate_calibration({**ok, **bad})


def synth(n_models=6, per=3, s=1.02, a=0.9, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.repeat(np.linspace(5.0, 400.0, n_models), per) * rng.uniform(0.9, 1.1, n_models * per)
    y = (t * s + a) * (1 + noise * rng.standard_normal(t.size))
    return pd.DataFrame({"model": np.repeat([f"m{i}" for i in range(n_models)], per), "t": t, "y": y})


def test_affine_fit_recovers_scale_and_offset():
    d = synth()
    s, a = cc.fit_affine(d["t"].to_numpy(), d["y"].to_numpy())
    assert s == pytest.approx(1.02, abs=1e-9) and a == pytest.approx(0.9, abs=1e-9)
    s, a = cc.fit_affine(*(synth(noise=0.01, seed=3)[["t", "y"]].to_numpy().T))
    assert s == pytest.approx(1.02, abs=0.01) and a == pytest.approx(0.9, abs=1.0)


def test_lomo_residual_excludes_the_held_out_model():
    d = synth()
    d.loc[d["model"] == "m0", "y"] *= 1.5                     # an outlier model: in-sample fit would partly absorb it
    r = cc.lomo_residuals(d["model"].to_numpy(), d["t"].to_numpy(), d["y"].to_numpy())
    m0 = (d["model"] == "m0").to_numpy()
    rest = ~m0
    s, a = cc.fit_affine(d["t"][rest].to_numpy(), d["y"][rest].to_numpy())
    assert r[m0] == pytest.approx((s * d["t"][m0] + a) / d["y"][m0] - 1)       # fitted without m0, evaluated on m0
    assert np.all(np.abs(r[m0]) > 0.3)                                          # the held-out model is badly predicted
    assert np.abs(r[rest]).max() > 0.01                                         # others lose a little (their refit includes m0)


def test_transfer_rel_computed_with_ten_or_more_predictions(tmp_path):
    specs, rows = [], []
    for i in range(6):
        m = f"resnet{i}"
        for mhz, lat in ((2400, 100.0 + i), (2000, 125.0 + i), (1500, 160.0 + i)):
            specs.append((m, mhz, lat * 0.98, lat * 0.98))
            rows.append({"config_key": f"{m}{mhz}", "base_model": m, "imgsz": 224, "precision": "fp32", "threads": 4, "batch": 1,
                         "cpu_mhz": mhz, "cell_ids": "x", "latency_ms": lat})
    d = tmp_path / "d"
    d.mkdir()
    for i, (m, mhz, mean, med) in enumerate(specs):
        write(d, f"{i}.json", timing_doc(model=f"torchvision:{m}", mean=mean, median=med, mhz=mhz, arm_max=mhz))
    res = cc.check(pd.DataFrame(rows), [d], None, lambda m, s, a, b: {(2400, 2000): 1.30, (2400, 1500): 1.6}[(a, b)])
    s, df = res["summary"], res["rows"]
    assert s["n_transfer"] == 12
    assert s["transfer_rel"] == pytest.approx(np.percentile(df["transfer_err"].dropna().abs(), 90)) and s["transfer_rel"] > 0
    assert cc.validate_calibration(s) is None
    assert "transfer" in cc.format_summary(s) and "leave-one-model-out" in cc.format_summary(s)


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


# ------------------------------------------------------------------ Phase 7 Task 8: cross-day spread

def test_cross_day_spread_per_configuration_matched_in_both(tmp_path):
    a = session(tmp_path, "a1", [("resnet18", 2400, 100.0, 99.0), ("resnet50", 2400, 200.0, 199.0), ("resnet50", 2000, 300.0, 299.0)])
    b = session(tmp_path, "a2", [("resnet18", 2400, 103.0, 102.0), ("resnet50", 2400, 190.0, 189.0), ("resnet18", 1500, 5.0, 5.0)])
    df = cc.cross_day_rows([(a, b)])
    assert len(df) == 2                                        # resnet50@2000 and resnet18@1500 are in one directory only
    r = df.set_index("model")
    assert r.at["resnet18", "spread"] == pytest.approx(0.03) and r.at["resnet50", "spread"] == pytest.approx(0.05)
    assert r.at["resnet18", "t1_ms"] == 100.0 and r.at["resnet18", "t2_ms"] == 103.0 and set(df["dir1"]) == {str(a)}


def test_check_rel_is_the_max_of_lomo_session_and_every_cross_day_p90(tmp_path):
    d1, d2 = session(tmp_path, "d1", S1), session(tmp_path, "d2", S2)
    base = cc.check(table(), [d1, d2], None, None)["summary"]
    # two cross-day pairs: one huge spread (rel must follow it), one tiny
    x1, x2 = session(tmp_path, "x1", [("resnet18", 2400, 100.0, 99.0), ("resnet50", 2400, 200.0, 199.0)]), \
        session(tmp_path, "x2", [("resnet18", 2400, 120.0, 119.0), ("resnet50", 2400, 200.0, 199.0)])
    y1, y2 = session(tmp_path, "y1", [("resnet18", 2400, 100.0, 99.0)]), session(tmp_path, "y2", [("resnet18", 2400, 100.5, 99.0)])
    res = cc.check(table(), [d1, d2], None, None, cross_day=[(x1, x2), (y1, y2)])
    s = res["summary"]
    assert [c["n"] for c in s["cross_day"]] == [2, 1] and s["cross_day"][0]["p90"] == pytest.approx(0.9 * 0.2)
    assert s["cross_day"][1]["p90"] == pytest.approx(0.005) and s["cross_day"][0]["dirs"] == [str(x1), str(x2)]
    assert s["rel"] == pytest.approx(max(base["lomo_p90"], base["spread_p90"], 0.18, 0.005)) and s["rel"] == pytest.approx(0.18)
    assert s["lomo_p90"] == base["lomo_p90"] and len(res["cross_day_rows"]) == 3
    one = cc.check(table(), [d1], None, None, cross_day=[(y1, y2)])["summary"]          # one --timing: no session spread term
    assert one["rel"] == pytest.approx(max(one["lomo_p90"], 0.005))
    plain = cc.check(table(), [d1, d2], None, None)
    assert "cross_day" not in plain["summary"] and "cross_day_rows" not in plain and plain["summary"]["rel"] == base["rel"]


def test_cli_cross_day_writes_csv_beside_the_calibration_and_records_p90s(tmp_path, monkeypatch):
    monkeypatch.setattr(cc, "MIN_CALIBRATION_N", 5)
    t = tmp_path / "t.csv"
    table().to_csv(t, index=False)
    d1 = session(tmp_path, "d1", S1)
    x1, x2 = session(tmp_path, "x1", S2), session(tmp_path, "x2", [(m, c, a * 1.1, b * 1.1) for m, c, a, b in S2])
    cal = tmp_path / "r7" / "cal.json"
    assert cli.main(["calibrated-check", "--timing", str(d1), "--out", str(tmp_path / "c.csv"), "--table", str(t),
                     "--calibration-out", str(cal), "--cross-day", str(x1), str(x2)]) == 0
    cd = pd.read_csv(cal.parent / "cross_day.csv")
    assert len(cd) == 2 and (cd["spread"] - 0.1).abs().max() < 1e-9
    doc = json.loads(cal.read_text())
    assert doc["cross_day"] == [{"dirs": [str(x1), str(x2)], "n": 2, "p90": pytest.approx(0.1)}]
    assert doc["rel"] == pytest.approx(max(0.1, 0.0)) or doc["rel"] >= 0.1
    assert calibrated.load_timing_calibration(cal)["rel"] == doc["rel"]
    # without --cross-day the calibration file has no cross_day key and no cross_day.csv is written
    cal2 = tmp_path / "r7b" / "cal.json"
    assert cli.main(["calibrated-check", "--timing", str(d1), "--out", str(tmp_path / "c2.csv"), "--table", str(t),
                     "--calibration-out", str(cal2)]) == 0
    assert "cross_day" not in json.loads(cal2.read_text()) and not (cal2.parent / "cross_day.csv").exists()


REAL_TIMING = cc.Path.home() / "pi-power-data" / "r7" / "timing"


@pytest.mark.skipif(not (REAL_TIMING / "r6retime_d1").is_dir() or not (REAL_TIMING / "repro_ondemand_d1").is_dir(), reason="no d1 timing data")
def test_real_cross_day_d1_matches_the_repro_configurations_and_leaves_the_ingest_calibration_alone(tmp_path):
    import hashlib
    ing = cc.CALIBRATION_OUT
    before = hashlib.sha256(ing.read_bytes()).hexdigest()
    pin, od = REAL_TIMING / "r6retime_d1", REAL_TIMING / "repro_ondemand_d1"
    cal = tmp_path / "r7" / "cal.json"
    assert cli.main(["calibrated-check", "--timing", str(pin), "--timing", str(od), "--out", str(tmp_path / "c.csv"),
                     "--calibration-out", str(cal), "--cross-day", str(pin), str(od)]) == 0
    cd = pd.read_csv(cal.parent / "cross_day.csv")
    # 10 repro configurations, one of them (vitb16) a refused throttled run in d1: 9 can be matched
    assert len(cd) == 9 and cd["spread"].notna().all()
    doc = json.loads(cal.read_text())
    assert doc["cross_day"][0]["n"] == 9 and doc["rel"] >= doc["cross_day"][0]["p90"]
    assert hashlib.sha256(ing.read_bytes()).hexdigest() == before        # the ingest calibration is never rewritten


def test_calibrated_check_to_tmp_leaves_the_ingest_timing_calibration_unchanged(tmp_path, monkeypatch):
    import hashlib
    monkeypatch.setattr(cc, "MIN_CALIBRATION_N", 5)
    t = tmp_path / "t.csv"
    table().to_csv(t, index=False)
    before = hashlib.sha256(cc.CALIBRATION_OUT.read_bytes()).hexdigest()
    assert cli.main(["calibrated-check", "--timing", str(session(tmp_path, "d1", S1)), "--out", str(tmp_path / "c.csv"),
                     "--table", str(t), "--calibration-out", str(tmp_path / "r7" / "cal.json")]) == 0
    assert hashlib.sha256(cc.CALIBRATION_OUT.read_bytes()).hexdigest() == before


# ------------------------------------------------------------------ Phase 7 Task 8: lm-calibrated-check

import lm as lm_mod

LMS = ("smollm2-135m", "smollm2-360m", "gemma-3-270m", "qwen2.5-0.5b", "tinyllama-1.1b")


def lm_timing_file(d, name, model, mode, seq, quant, mhz, frame_ms, started="2026-12-06T10:00:00+00:00"):
    doc = {"schema": "r7-timing-1", "model": f"hf-config:{model}", "task": "lm", "mode": mode, "seq": seq, "quant": quant, "threads": 4,
           "batch": 1, "cpu_mhz_requested": mhz, "arm_mhz_max": mhz, "refused": False, "started_utc": started,
           "latency_ms_per_frame": {"mean": frame_ms, "median": frame_ms, "n": 5}}
    (d / name).write_text(json.dumps(doc))


def lm_fixture(tmp_path, skew=None, decode_models=LMS, s=(1.02, 1.05), a=(5.0, 0.5)):
    """Timing dir + lm_table csv: trace frame = scale x timing frame + offset per mode, `skew` {model: factor} on the trace of one LM.
    5 LMs x fp32 x seq 128 x 3 clocks = 15 configurations per mode."""
    skew = skew or {}
    d = tmp_path / "lmt"
    d.mkdir()
    rows = []
    for i, m in enumerate(LMS):
        for j, mhz in enumerate((1500, 2000, 2400)):
            tp, td = 800.0 * (1 + 0.3 * i) * (2400 / mhz) ** 0.6, 20.0 * (1 + 0.2 * i) * (2400 / mhz) ** 0.5
            lm_timing_file(d, f"{m}_{mhz}_p.json", m, "prefill", 128, "fp32", mhz, tp)
            if m in decode_models:
                lm_timing_file(d, f"{m}_{mhz}_d.json", m, "decode", 128, "fp32", mhz, td)
            f = skew.get(m, 1.0)
            rows.append({"model": m, "quant": "fp32", "seq": 128, "gen": 32, "cpu_mhz": mhz, "threads": 4,
                         "prefill_ms_per_token": f * (s[0] * tp + a[0]) / 128, "decode_ms_per_token": f * (s[1] * td + a[1])})
    p = tmp_path / "lm_table.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    return d, p


def test_lm_check_fits_affine_per_mode_with_leave_one_lm_out_residuals(tmp_path):
    d, p = lm_fixture(tmp_path)
    res = cc.lm_check(pd.read_csv(p), d)
    pre, dec = res["modes"]["prefill"], res["modes"]["decode"]
    assert (pre["n"], dec["n"]) == (15, 15)
    assert pre["scale"] == pytest.approx(1.02) and pre["offset_ms"] == pytest.approx(5.0)
    assert dec["scale"] == pytest.approx(1.05) and dec["offset_ms"] == pytest.approx(0.5)
    assert pre["rel"] == pytest.approx(0.0, abs=1e-9) and dec["rel"] == pytest.approx(0.0, abs=1e-9)
    assert set(res["rows"]["mode"]) == {"prefill", "decode"} and len(res["rows"]) == 30


def test_lm_check_rel_is_the_lolo_residual_p90_and_the_held_out_lm_pays_for_itself(tmp_path):
    d, p = lm_fixture(tmp_path, skew={"qwen2.5-0.5b": 1.10})
    res = cc.lm_check(pd.read_csv(p), d)
    rows = res["rows"][res["rows"]["mode"] == "decode"]
    t, y = rows["timing_frame_ms"].to_numpy(), rows["trace_frame_ms"].to_numpy()
    want = np.abs(cc.lomo_residuals(rows["model"].to_numpy(), t, y))
    assert res["modes"]["decode"]["rel"] == pytest.approx(np.percentile(want, 90)) and res["modes"]["decode"]["rel"] > 0.05
    held = rows[rows["model"] == "qwen2.5-0.5b"]["lolo_resid"].abs()
    assert held.min() > 0.05                                   # its own fit never saw it: it is the one that is off
    s, a = cc.fit_affine(t, y)
    assert res["modes"]["decode"]["scale"] == pytest.approx(s) and res["modes"]["decode"]["offset_ms"] == pytest.approx(a)


def test_lm_check_null_mode_below_ten_configurations(tmp_path):
    d, p = lm_fixture(tmp_path, decode_models=("smollm2-135m", "smollm2-360m", "gemma-3-270m"))       # 9 decode configurations
    res = cc.lm_check(pd.read_csv(p), d)
    assert res["modes"]["decode"] is None and res["modes"]["prefill"]["n"] == 15


def test_cli_lm_calibrated_check_writes_the_calibration_that_load_lm_timing_applies(tmp_path, capsys):
    d, p = lm_fixture(tmp_path, decode_models=("smollm2-135m", "smollm2-360m", "gemma-3-270m"))
    out = tmp_path / "o" / "lmcal.json"
    assert cli.main(["lm-calibrated-check", "--timing", str(d), "--lm-table", str(p), "--out", str(out)]) == 0
    doc = json.loads(out.read_text())
    assert doc["schema"] == lm_mod.LM_CAL_SCHEMA and doc["modes"]["decode"] is None and doc["exploratory"] is False
    assert doc["modes"]["prefill"]["n"] == 15 and doc["timing_dirs"] == [str(d)]
    assert len(doc["lm_table"]["sha256"]) == 64 and doc["lm_table"]["path"] == str(p)
    cal = lm_mod.load_lm_timing_calibration(out)
    rec = lm_mod.load_lm_timing(d, calibration=cal)[("smollm2-135m", 128, "fp32", 1500)]
    tp = 800.0 * (2400 / 1500) ** 0.6
    assert rec.prefill_ms_per_token == pytest.approx((1.02 * tp + 5.0) / 128)           # = the trace's per-token latency
    assert rec.decode_ms_per_token == pytest.approx(20.0 * (2400 / 1500) ** 0.5) and not rec.calibrated   # decode null: raw
    assert "prefill" in capsys.readouterr().out


def test_cli_lm_calibrated_check_refuses_when_no_mode_has_ten_configurations(tmp_path, capsys):
    d, p = lm_fixture(tmp_path)
    t = pd.read_csv(p)
    t[t["cpu_mhz"] == 2400].to_csv(p, index=False)                 # 5 configurations per mode
    out = tmp_path / "o" / "lmcal.json"
    assert cli.main(["lm-calibrated-check", "--timing", str(d), "--lm-table", str(p), "--out", str(out)]) == 1
    assert not out.exists() and "at least" in capsys.readouterr().err


V7 = cc.Path.home() / "pi-power-data" / "v7" / "cells"


@pytest.mark.skipif(not V7.is_dir(), reason="no v7 cells")
def test_real_lm_calibration_from_record_cells_fits_a_scale_near_one_per_mode(tmp_path):
    """Timing files built from the run_meta per-mode latencies of the 30 record seq-128 training cells (repeat 0), against the committed
    lm_table.csv, which averages the repeats: the fitted scale is within 5 % of 1 per mode, both modes with n >= 10."""
    d = tmp_path / "lmt"
    d.mkdir()
    n = 0
    for c in sorted(V7.glob("r7lm_*_s128_*_r00")):
        meta = json.loads((c / "run_meta.json").read_text())
        for mode in ("prefill", "decode"):
            lm_timing_file(d, f"{c.name}_{mode}.json", lm_mod.bare_name(meta["model"]), mode, int(meta["seq_len"]), meta["quant"],
                           int(meta["cpu_mhz_pinned"]), float(meta["latency_ms_per_mode"][mode]["mean"]))
        n += 1
    assert n >= 12
    out = tmp_path / "o" / "lmcal.json"
    assert cli.main(["lm-calibrated-check", "--timing", str(d), "--lm-table", str(cc.settings.HERE / "reports" / "r7" / "lm_table.csv"),
                     "--out", str(out)]) == 0
    doc = json.loads(out.read_text())
    for mode in ("prefill", "decode"):
        m = doc["modes"][mode]
        assert m is not None and m["n"] >= 10 and abs(m["scale"] - 1) < 0.05, (mode, m)
