"""Lockbox 5 and mission holdout 2 (R6): pre-registration, freeze and score refusals, a whole freeze on a synthetic data root
(fake Mode A fits, real swap / idle fits on synthetic mission cells), the frozen bundle, mission-predict, the size guard in the
per-image bands, gates with AUTO_R6 and battery-ready --round r6."""
import json
import re
import sys

import numpy as np
import pandas as pd
import pytest

import cli
import data
import lockbox as lb
import lockbox4
import lockbox5
import mission
import mode_a
import mode_a_models as mm
import r5
import r6
import settings
import static
import synth_mission as sm
from test_lockbox4 import Fake, _static_table, _load_model, IDLE as IDLE4

REPO = settings.HERE.parent
TRAIN = {"yolov8n": 640, "yolo11s": 640, "mbv3": 224, "resnet18": 224, "resnet50": 224, "convnextt": 224, "effb0": 224,
         "squeezenet11": 224, "swint": 224, "yolo11n": 640}
IDLE = pd.DataFrame([{"rig": "nov2026", "cpu_key": k, "fan_mode": "full", "P_idle_W": 4.0, "n": 5, "iqr_W": 0.05}
                     for k in ("2400", "2000", "1500")])


# ------------------------------------------------------------------ pre-registration

def test_configs_and_missions_match_matrix_v6():
    sys.path.insert(0, str(REPO / "host"))
    import matrix_v6
    planned = {(matrix_v6.m4.model_key(c.model), c.imgsz, c.mhz) for c in matrix_v6.LOCKBOX5}
    assert planned == set(lockbox5.CONFIGS) and set(lockbox5.SEEN_FAMILY_PREREG) == {m for m, _, _ in lockbox5.CONFIGS}
    assert dict(matrix_v6.HOLDOUT_MISSIONS) == lockbox5.MISSION_MHZ == lockbox5.mission_clocks()
    assert tuple(n for n, _ in matrix_v6.HOLDOUT_MISSIONS) == lockbox5.MISSIONS
    assert {s for s in ("lockbox5", "mission2")} <= set(data.HOLDOUT_SOURCES) and set(r6.HOLDOUTS) >= {"lockbox5", "mission2"}


def test_feature_rows_are_hooks_off_at_their_clocks_and_yolov8l_is_the_largest():
    t, shas = lockbox5.feature_rows()
    assert len(t) == 6 and set(shas) == {(m, s) for m, s, _ in lockbox5.CONFIGS}
    assert dict(zip(t["base_model"], t["cpu_mhz"])) == {m: mhz for m, _, mhz in lockbox5.CONFIGS}
    assert (t["hooks_on"] == 0).all() and t["config_key"].str.endswith("|hooks=off").all()
    if r6.TABLE.is_file():
        tab = pd.read_csv(r6.TABLE)
        big = t.set_index("base_model")["macs"]
        assert big["yolov8l"] > tab["macs"].max() and (big.drop("yolov8l") < tab["macs"].max()).all()


def test_seen_family_from_the_r6_training_models():
    models = r6.MODELS
    got = lockbox5.seen_family(models)
    assert got == lockbox5.SEEN_FAMILY_PREREG and all(got.values())
    with pytest.raises(lb.LockboxError, match="in the training table"):
        lockbox5.seen_family(models + ["swinv2t"])
    with pytest.raises(lb.LockboxError, match="pre-registration"):
        lockbox5.seen_family([m for m in models if mm.family_of(m) != "swin"])        # swinv2t would be unseen


def test_check_training_refuses_holdout_cells():
    cat = pd.DataFrame({"cell_id": ["a", "b", "c", "d"], "source": ["v4", "lockbox4", "lockbox5", "mission2"]})
    lockbox5._check_training(pd.DataFrame({"cell_ids": ["a;b"]}), cat)               # lockbox 4 is training in R6
    for bad in ("a;c", "d"):
        with pytest.raises(lb.LockboxError, match="holdout"):
            lockbox5._check_training(pd.DataFrame({"cell_ids": [bad]}), cat)


def test_missing_static_csv_names_the_file():
    with pytest.raises(lb.LockboxError, match=r"nosuchmodel_224\.csv"):
        lockbox4.build_rows([("nosuchmodel", 224, 2400)], None, (lockbox5.STATIC_DIR,))


# ------------------------------------------------------------------ freeze refusals

def test_freeze_refuses_when_cells_exist(monkeypatch):
    monkeypatch.setattr(lockbox5, "cells_exist", lambda: True)
    with pytest.raises(lb.LockboxError, match="already exist"):
        lockbox5.freeze(0)


@pytest.mark.parametrize("which", ["PRED", "MISSION_PRED"])
def test_freeze_refuses_when_predictions_exist(tmp_path, monkeypatch, which):
    monkeypatch.setattr(lockbox5, "cells_exist", lambda: False)
    monkeypatch.setattr(lockbox5, "PRED", tmp_path / "lockbox5_predictions.csv")
    monkeypatch.setattr(lockbox5, "MISSION_PRED", tmp_path / "mission2_predictions.csv")
    getattr(lockbox5, which).write_text("x\n")
    with pytest.raises(lb.LockboxError, match="exists"):
        lockbox5.freeze(0)


def test_cells_exist_sees_both_sources(tmp_path, monkeypatch):
    monkeypatch.setenv("ANALYTICS_DATA", str(tmp_path))
    assert not lockbox5.cells_exist()
    (tmp_path / "mission2" / "cells" / "m1").mkdir(parents=True)
    assert lockbox5.cells_exist() and not lockbox5.cells_exist(("lockbox5",))


def test_freeze_refuses_without_v6_cells(tmp_path, monkeypatch):
    monkeypatch.setenv("ANALYTICS_DATA", str(tmp_path))
    monkeypatch.setattr(lockbox5, "PRED", tmp_path / "p.csv")
    monkeypatch.setattr(lockbox5, "MISSION_PRED", tmp_path / "m.csv")
    sm.mission_cell(tmp_path, "mission", "mission_S_2400_r0")                  # R5 mission cells alone are not enough
    with pytest.raises(lb.LockboxError, match="no v6 cell"):
        lockbox5.freeze(0)


# ------------------------------------------------------------------ the whole freeze on a synthetic data root

def _fake_fit(t, tg, seed, desc, regime, grids=None, r4=False):
    k = {"energy_mJ": 40.0, "latency_ms": 24.0, "mean_P_W": 1.0}[tg]

    def ent(model, chosen, q):
        return {"model": model, "params": {}, "score": 0.1, "q5": -0.2, "q95": 0.3, "qcf": q, "n_resid": 9, "chosen": chosen}
    out = {"M1Ridge": ent(Fake(k), "M1Ridge", 0.10), "M4Physics": ent(Fake(1.5 * k), "M4Physics", 0.30)}
    out["AUTO"] = {**out["M1Ridge"]}
    lo, hi = float(t["macs"].min()), float(t["macs"].max())
    out[mode_a.AUTO_R6] = {**out["AUTO"], "model": mm.ExtrapolationGuard(out["M1Ridge"]["model"], out["M4Physics"]["model"], lo, hi),
                           "qcf_physics": 0.30, "macs_range": (lo, hi)}
    return out


def _train_table():
    rows = [{"base_model": m, "imgsz": s, "config_key": f"{m}|{s}", "cell_ids": f"train_{m}", "params": 1e6 * (i + 2), "macs": 1e9 * (i + 1),
             "rig": "nov2026", "mean_P_W": 5.0, "mean_P_board_W": 4.65, "n_cells": 3} for i, (m, s) in enumerate(TRAIN.items())]
    t = pd.DataFrame(rows)
    t.loc[0, "macs"], t.loc[1, "macs"] = 1e6, 7.7e10                                # the guard's range: [1e6, 7.7e10]
    return t


def _train_static():
    base = static.features_from_layer_table(pd.read_csv(lockbox5.STATIC_DIR / "mnasnet05_224.csv"))
    st = pd.DataFrame.from_dict({k: base for k in map(tuple, TRAIN.items())}, orient="index")
    st.index = pd.MultiIndex.from_tuples(st.index, names=["base_model", "imgsz"])
    return static.add_flops(st.sort_index())


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    """freeze() on a synthetic data root: v6 and mission cells with real traces, fake Mode A fits."""
    root = tmp_path / "data"
    monkeypatch.setenv("ANALYTICS_DATA", str(root))
    for i, mhz in enumerate((2400, 2400, 2000, 2000, 1500, 1500)):
        sm.mission_cell(root, "v6", f"v6_S_{mhz}_r{i}", cpu_mhz=mhz, name="S")
    sm.mission_cell(root, "mission", "mission_S_2400_r00", name="S", swap_W=(5.0, 8.0))
    t = _train_table()
    S = r5.settings
    out = tmp_path / "r6"
    for k, v in (("OUT", out), ("PRED", out / "lockbox5_predictions.csv"), ("MISSION_PRED", out / "mission2_predictions.csv"),
                 ("MANIFEST", out / "lockbox5_frozen.json"), ("REPORT", out / "lockbox5.md")):
        monkeypatch.setattr(lockbox5, k, v)
    slomo = pd.DataFrame({"candidate": "AUTO", "fold": [0, 1], "y_pred": 1.0, "y_true": 1.0, "novelty": [0.5, 2.0]})
    sp = tmp_path / "slomo.parquet"
    slomo.to_parquet(sp)
    log = []
    desc = static.model_descriptor(_static_table())
    monkeypatch.setattr(r6, "load_table", lambda label="monsoon": (t, desc, "tablesha"))
    monkeypatch.setattr(r6, "latest_runs", lambda command, **kw: {("monsoon", "S-LOMO", "energy_mJ"): sp})
    monkeypatch.setattr(r6, "static_features", lambda cat: _train_static())
    monkeypatch.setattr(r6, "_qc_primary", lambda cat, der: set())
    monkeypatch.setattr(lockbox5, "train_idle_table", lambda cat, der, ok: IDLE)
    monkeypatch.setattr(lockbox5, "cold_start_model", lambda cat, der, table=None: _load_model())
    monkeypatch.setattr(lockbox5.derive, "derive_all", lambda cat, cache=True: pd.DataFrame())
    monkeypatch.setattr(lockbox5.deploy, "cell_table", lambda cat, der, qcf: None)
    monkeypatch.setattr(lockbox5.deploy, "fan_offsets", lambda tab: {"assumption": "x"})
    monkeypatch.setattr(lockbox5.mode_a, "fit_candidates", _fake_fit)
    monkeypatch.setattr(lockbox5.lb, "descriptor", lambda d, f: d)
    monkeypatch.setattr(lockbox5.lb, "novelty_by_model", lambda d, models, tm: {m: 0.0 if m in tm else 3.0 for m in set(models)})
    monkeypatch.setattr(lockbox5.checks, "code_pin", lambda: {"files": {}, "dependency_files": {}, "commit": "unknown"})
    monkeypatch.setattr(lockbox5.runlog, "append", lambda rec, path=None: log.append(rec) or rec)
    res = lockbox5.freeze(7, n_jobs=1)
    return {**res, "log": log, "t": t, "out": out}


def test_freeze_writes_predictions_with_auto_r6_primary_and_the_guard(frozen):
    pred = frozen["pred"]
    assert list(pred.columns) == lockbox5.PRED_COLS and set(pred["candidate"]) == {"M1Ridge", "M4Physics", "AUTO", "AUTO_R6"}
    assert set(pred.loc[pred["role"] == "primary", "candidate"]) == {"AUTO_R6"} and len(pred) == 4 * 3 * 6
    p = pred[(pred["candidate"] == "AUTO_R6") & (pred["target"] == "energy_mJ")].set_index("model")
    assert p["seen_family"].all() and p["extrapolated"].to_dict() == {m: m == "yolov8l" for m in p.index}
    macs = lockbox5.feature_rows()[0].set_index("base_model")["macs_total"]
    assert p.loc["mnasnet05", "pred"] == pytest.approx(40.0 * macs["mnasnet05"] / 1e9)          # AUTO's model inside the range
    assert p.loc["yolov8l", "pred"] == pytest.approx(60.0 * macs["yolov8l"] / 1e9)              # M4Physics outside
    assert np.log(p.loc["yolov8l", "hi90"] / p.loc["yolov8l", "pred"]) == pytest.approx(0.30)   # and its half-width
    assert np.log(p.loc["mnasnet05", "hi90"] / p.loc["mnasnet05", "pred"]) == pytest.approx(0.10)
    assert pred[pred["candidate"] == "M1Ridge"]["extrapolated"].tolist() == pred[pred["candidate"] == "AUTO_R6"]["extrapolated"].tolist()
    assert (pred["threshold"] == 2.0).all() and pred["flagged"].all() and (pred["novelty"] == 3.0).all()   # threshold from the S-LOMO run
    assert lockbox5.PRED.is_file() and lockbox5.MISSION_PRED.is_file() and lockbox5.MANIFEST.is_file()


def test_freeze_missions_use_swap_and_the_idle_model(frozen):
    m = frozen["mission"]
    ph = m[m["label"] != "TOTAL"]
    assert set(ph["profile"]) == {"Q1", "Q2", "Q3"} and set(ph["kind"]) == {"idle", "swap", "infer"}
    assert (ph[ph["kind"] == "swap"]["label"].str.endswith(":load")).all()
    swap = ph[ph["kind"] == "swap"]
    assert swap["E_J"].max() < 30.0                        # in-process swaps (1-13 J here), nowhere near a 20 s cold start
    tot = m[m["label"] == "TOTAL"].set_index("profile")
    assert (tot["lo_J"] < tot["E_J"]).all() and (tot["E_J"] < tot["hi_J"]).all() and tot["board_J"].notna().all()
    idle = ph[(ph["kind"] == "idle") & (ph["profile"] == "Q3")]
    assert (idle["E_J"] < 4.0 * idle["duration_s"]).all()  # decaying idle (r 0.9 of 4 W) is below the constant-power energy
    man = frozen["manifest"]
    assert man["missions"]["Q3"]["cpu_mhz"] == 2000 and man["mission_clocks"] == {"Q1": 2400, "Q2": 2400, "Q3": 2000}
    assert man["idle_model_params"]["per_cpu_key"]["2400"]["r"] == pytest.approx(0.9, abs=0.01)
    assert man["idle_model_params"]["per_cpu_key"]["1500"]["tau_s"] == pytest.approx(20.0, rel=0.05)
    assert man["swap_model"]["n_cells"] == 7 and man["swap_model"]["models"] == ["resnet50", "yolo11n"] and man["idle_model"]["n_phases"] == 14
    assert len(man["swap_training_cells"]) == 7 and man["primary"] == "AUTO_R6" and man["extrapolated"]["yolov8l"] is True


def test_freeze_manifest_pins_every_artifact_and_logs(frozen):
    man = json.loads(lockbox5.MANIFEST.read_text())
    assert man["predictions_sha256"] == lockbox5.runlog.file_hash(lockbox5.PRED)
    assert man["mission_predictions_sha256"] == lockbox5.runlog.file_hash(lockbox5.MISSION_PRED)
    recs = lockbox5._records(man)
    assert len(recs) == 3 * 4 + 2 + 4                                              # 12 Mode A fits, 2 seen-model fits, 4 composer pickles
    for r in recs:
        lockbox4._check_sha(r)
    assert {"swap_model", "idle_model", "load_model", "bundle"} <= set(man) and "/AUTO_R6" in " ".join(man["mode_a"])
    assert man["mode_a"]["energy_mJ/AUTO_R6"]["qcf_physics"] == 0.30 and man["mode_a"]["energy_mJ/AUTO_R6"]["macs_range"] == [1e6, 7.7e10]
    assert [r["command"] for r in frozen["log"]] == ["lockbox5-freeze"] and frozen["log"][0]["idle_model"]["pooled"]["n_phases"] == 14
    assert man["training"]["table_sha256"] == "tablesha" and man["seen_family"] == {m: True for m, _, _ in lockbox5.CONFIGS}
    with pytest.raises(lb.LockboxError, match="exists"):
        lockbox5.freeze(7, n_jobs=1)                                               # the committed record is never rewritten


def test_load_bundle_reproduces_the_frozen_mission_predictions(frozen):
    b = lockbox5.load_bundle()
    m = frozen["mission"]
    for name in lockbox5.MISSIONS:
        prof, _ = lockbox5.load_profile_file(name)
        res = lockbox5.predict_mission(prof, b["ctx"], b["load_model"], b["swap_model"], b["idle_model"], b["idle"], b["offsets"], b["share"])
        tot = m[(m["profile"] == name) & (m["label"] == "TOTAL")].iloc[0]
        assert res["E_J"] == pytest.approx(tot["E_J"]) and res["lo_J"] == pytest.approx(tot["lo_J"]) and res["hi_J"] == pytest.approx(tot["hi_J"])
    assert b["ctx"].seen["energy_mJ"]["qcf_physics"] == 0.30 and isinstance(b["ctx"].seen["energy_mJ"]["model"], mm.ExtrapolationGuard)


def test_predict_mission_generate_phases_on_the_r6_path(frozen, tmp_path, monkeypatch):
    """Fix 1: lockbox5.predict_mission(lm=, tier_ctx=) (a copy of lockbox4's hunk): a calibrated generate phase is priced, a blind
    one is refused."""
    import lm
    import tiers
    from test_lockbox4 import GEN, _gen_profile, _lm_json, _lm_timing_dir
    m = _lm_json(tmp_path, monkeypatch)
    b = lockbox5.load_bundle()
    prof = _gen_profile()

    def run(tim):
        tc = tiers.quote_context(b, lm_model=m, lm_timings=lm.load_lm_timing(tim) if tim else {}, cpu_mhz=2400)
        return lockbox5.predict_mission(prof, b["ctx"], b["load_model"], b["swap_model"], b["idle_model"], b["idle"], b["offsets"],
                                        b["share"], lm=m, tier_ctx=tc)
    blind = run(None)
    assert not blind["complete"] and any("refused phase 1" in f and tiers.LLM_BLIND_REFUSE in f for f in blind["flags"])
    cal = run(_lm_timing_dir(tmp_path))
    ph = cal["phases"][1]
    assert cal["complete"] and ph["tier"] == "calibrated" and ph["E_J"] > 0
    assert any(f.startswith("LM timing scale uncalibrated") for f in cal["flags"])
    pre, dec = m.predict(GEN["model"], "fp32", 128, 2400), m.predict(GEN["model"], "fp32", 128 + 16, 2400)
    assert ph["E_J"] == pytest.approx((128 * 2.0 * pre["prefill_P_W"] + 32 * 40.0 * dec["decode_P_W"]) / 1000.0)


def test_load_bundle_refuses_a_changed_pickle_and_a_missing_manifest(frozen, tmp_path):
    man = json.loads(lockbox5.MANIFEST.read_text())
    open(man["swap_model"]["path"], "ab").write(b"x")
    with pytest.raises(lb.LockboxError, match="changed since the freeze"):
        lockbox5.load_bundle()
    with pytest.raises(lb.LockboxError, match="freeze` first"):
        lockbox5.load_bundle(tmp_path / "nope.json")


def test_cli_mission_predict_takes_the_r6_bundle_when_frozen(frozen, tmp_path, capsys):
    prof = {"rig": "nov2026", "cpu_mhz": 2400, "fan_mode": "full", "phases": [
        {"kind": "idle", "duration_s": 60}, {"kind": "swap", "model": "mbv3", "imgsz": 224},
        {"kind": "infer", "model": "mbv3", "imgsz": 224, "n_images": 5}, {"kind": "cold_start", "model": "resnet18", "imgsz": 224},
        {"kind": "infer", "model": "resnet18", "imgsz": 224, "n_images": 5}]}
    p = tmp_path / "prof.json"
    p.write_text(json.dumps(prof))
    assert cli.main(["mission-predict", str(p), "--battery-wh", "5"]) == 0
    out = capsys.readouterr().out
    assert " swap " in out and "cold_start" in out and "board energy" in out and "missions per charge" in out
    res = lockbox5.predict_mission(prof, *(lambda b: (b["ctx"], b["load_model"], b["swap_model"], b["idle_model"], b["idle"], b["offsets"],
                                                      b["share"]))(lockbox5.load_bundle()))
    ph = {p["kind"]: p["E_J"] for p in res["phases"]}
    b = lockbox5.load_bundle()
    prm = lambda m: float(lockbox4.build_rows([(m, 224, 2400)], b["ctx"].static_table, ())[0]["params"].iloc[0])   # noqa: E731
    assert ph["swap"] == pytest.approx(b["swap_model"].predict("mbv3", 224, "fp32", 2400, params=prm("mbv3")).E_J)
    assert ph["cold_start"] == pytest.approx(b["load_model"].predict("resnet18", 224, "fp32", 2400, params=prm("resnet18")).E_J)
    alias = json.loads(json.dumps(prof))
    alias["phases"][3]["kind"] = "load"
    a = lockbox5.predict_mission(alias, b["ctx"], b["load_model"], b["swap_model"], b["idle_model"], b["idle"], b["offsets"], b["share"])
    assert a["E_J"] == pytest.approx(res["E_J"])


def test_cli_mission_predict_takes_a_run_time_profile_with_a_clock(frozen, tmp_path, capsys):
    """R7 Phase 0: a host/missions-format profile (no rig / clock, run.py model strings, infer without imgsz) is expanded
    with --cpu-mhz (in-process loads are swaps, as lockbox5.load_profile_file reads the holdout missions)."""
    src = {"name": "U1", "phases": [
        {"kind": "idle", "duration_s": 30}, {"kind": "load", "model": "torchvision:mobilenet_v3_small", "imgsz": 224},
        {"kind": "repeat", "times": 2, "phases": [{"kind": "infer", "model": "torchvision:mobilenet_v3_small", "n_images": 5},
                                                  {"kind": "idle", "duration_s": 10}]}]}
    p = tmp_path / "U1.json"
    p.write_text(json.dumps(src))
    assert cli.main(["mission-predict", str(p)]) == 1
    assert "--cpu-mhz" in capsys.readouterr().err
    assert cli.main(["mission-predict", str(p), "--cpu-mhz", "2400"]) == 0
    out = capsys.readouterr().out
    b = lockbox5.load_bundle()
    res = lockbox5.predict_mission(mission.expand_profile(src, 2400, "full", "nov2026", "swap"), b["ctx"], b["load_model"],
                                   b["swap_model"], b["idle_model"], b["idle"], b["offsets"], b["share"])
    assert "swap" in out and f"total {res['E_J']:.2f} J" in out


def test_cli_mission_predict_falls_back_to_r5_without_an_r6_bundle(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(lockbox4, "MANIFEST", tmp_path / "nope.json")
    p = tmp_path / "prof.json"
    p.write_text(json.dumps({"rig": "nov2026", "cpu_mhz": 2400, "fan_mode": "full", "phases": [{"kind": "idle", "duration_s": 1}]}))
    assert not lockbox5.MANIFEST.is_file() and cli.main(["mission-predict", str(p)]) == 1
    assert "lockbox4.py freeze" in capsys.readouterr().err


# ------------------------------------------------------------------ the size guard in the mission per-image bands

def test_per_image_band_of_an_extrapolated_model_is_physics_and_flagged():
    st = _static_table()
    guard = lambda k, lo, hi: mm.ExtrapolationGuard(Fake(k), Fake(2 * k), lo, hi)       # noqa: E731
    sel = lambda lo, hi: {t: {"model": guard(k, lo, hi), "qcf": 0.1, "qcf_physics": 0.4}   # noqa: E731
                          for t, k in (("energy_mJ", 40.0), ("latency_ms", 24.0))}
    inside = lockbox4.Ctx(sel(1.0, 1e12), sel(1.0, 1e12), ["shufv2x05"], static.model_descriptor(st), 0.0, st, lockbox5.STATIC_DIRS)
    out, _ = lockbox5.predict_per_image(inside, [("shufv2x05", 224)], 2400)
    pi = out[("shufv2x05", 224)]
    assert not pi.flagged and pi.e_hi_mJ == pytest.approx(pi.e_mJ * np.exp(0.1))
    below = lockbox4.Ctx(sel(1e11, 1e12), sel(1e11, 1e12), ["shufv2x05"], static.model_descriptor(st), 0.0, st, lockbox5.STATIC_DIRS)
    out, feats = lockbox5.predict_per_image(below, [("shufv2x05", 224), ("yolov8l", 640)], 2400)
    pi = out[("shufv2x05", 224)]
    macs = dict(zip(feats["base_model"], feats["macs_total"] / 1e9))
    assert pi.flagged and pi.e_mJ == pytest.approx(80.0 * macs["shufv2x05"])             # M4Physics's point (2 x k) ...
    assert pi.e_hi_mJ == pytest.approx(pi.e_mJ * np.exp(0.4)) and pi.t_lo_ms == pytest.approx(pi.t_ms * np.exp(-0.4))   # ... and band
    assert out[("yolov8l", 640)].flagged                                                  # a static CSV of lockbox5_static is found


# ------------------------------------------------------------------ seen / unseen with the extrapolated group

def test_seen_unseen_table_with_extrapolated_rows():
    rows = []
    for m, ext, ape in (("a", False, 0.05), ("b", False, 0.15), ("c", True, 0.30)):
        for cand, a in (("AUTO_R6", ape), ("AUTO", ape * 3)):
            rows.append({"model": m, "candidate": cand, "target": "energy_mJ", "seen_family": True, "extrapolated": ext, "truth": 100.0,
                         "pred": 100.0 * (1 + a), "inside": a < 0.2, "flagged": ext})
    t = lockbox5.seen_unseen_table(pd.DataFrame(rows)).set_index("group")
    assert set(t.index) == {"seen", "extrapolated"}
    assert t.loc["seen", "n"] == 3 and t.loc["seen", "maxape"] == pytest.approx(0.30)           # AUTO_R6 rows, not AUTO's
    assert t.loc["extrapolated", "n"] == 1 and t.loc["extrapolated", "all_flagged"] and t.loc["extrapolated", "inside_90"] == 0.0
    assert set(lockbox5.seen_unseen_table(pd.DataFrame(rows).assign(extrapolated=False))["group"]) == {"seen"}


# ------------------------------------------------------------------ scoring: refusals

def _manifest(tmp_path, monkeypatch, frozen_at=10, mission_sha=None):
    out = tmp_path / "r6"
    out.mkdir(exist_ok=True)
    pred, mpred = out / "lockbox5_predictions.csv", out / "mission2_predictions.csv"
    pred.write_text("a\n1\n")
    mpred.write_text("b\n2\n")
    man = {"predictions_sha256": lockbox5.runlog.file_hash(pred), "mission_predictions_sha256": lockbox5.runlog.file_hash(mpred),
           "frozen_at_ns": frozen_at, "code": {}, "mode_a": {}, "missions": {
               n: {"path": f"host/missions/{n}.json", "sha256": mission_sha or lockbox5.runlog.file_hash(lockbox5.MISSION_DIR / f"{n}.json")}
               for n in lockbox5.MISSIONS}}
    mp = out / "lockbox5_frozen.json"
    mp.write_text(json.dumps(man))
    for k, v in (("OUT", out), ("PRED", pred), ("MISSION_PRED", mpred), ("MANIFEST", mp), ("REPORT", out / "lockbox5.md")):
        monkeypatch.setattr(lockbox5, k, v)
    monkeypatch.setattr(lockbox5.checks, "check_code", lambda pin, allow: {"changed_files": [], "relation": "same commit"})
    return man


def test_score_refuses_a_second_time(tmp_path, monkeypatch):
    _manifest(tmp_path, monkeypatch)
    lockbox5.REPORT.write_text("done")
    with pytest.raises(lb.LockboxError, match="scored once"):
        lockbox5.score(0)


@pytest.mark.parametrize("which", ["PRED", "MISSION_PRED"])
def test_score_refuses_changed_predictions(tmp_path, monkeypatch, which):
    _manifest(tmp_path, monkeypatch)
    getattr(lockbox5, which).write_text("tampered\n")
    with pytest.raises(lb.LockboxError, match="changed since the freeze"):
        lockbox5.score(0)


def test_score_refuses_a_changed_mission_profile(tmp_path, monkeypatch):
    _manifest(tmp_path, monkeypatch, mission_sha="0" * 64)
    with pytest.raises(lb.LockboxError, match="mission profile"):
        lockbox5.score(0)


def test_score_refuses_a_changed_model_pickle(tmp_path, monkeypatch):
    man = _manifest(tmp_path, monkeypatch)
    pk = tmp_path / "idle.pkl"
    pk.write_bytes(b"model")
    man["idle_model"] = {"path": str(pk), "sha256": lockbox5.runlog.file_hash(pk)}
    lockbox5.MANIFEST.write_text(json.dumps(man))
    pk.write_bytes(b"changed")
    with pytest.raises(lb.LockboxError, match="changed since the freeze"):
        lockbox5.score(0)


def _cell(tmp_path, source, name, t0):
    d = tmp_path / "cells" / name
    d.mkdir(parents=True)
    (d / "run_meta.json").write_text(json.dumps({"t0_real_ns": t0}))
    return {"cell_id": name, "source": source, "path": str(d)}


def test_score_refuses_cells_before_the_freeze_and_missing_cells(tmp_path, monkeypatch):
    _manifest(tmp_path, monkeypatch, frozen_at=100)
    monkeypatch.setattr(lockbox5.data, "catalogue", lambda: pd.DataFrame({"cell_id": [], "source": [], "path": []}))
    with pytest.raises(lb.LockboxError, match="no lockbox5 cells"):
        lockbox5.score(0)
    cat = pd.DataFrame([_cell(tmp_path, "lockbox5", "l5_a", 150), _cell(tmp_path, "mission2", "m_a", 90)])
    monkeypatch.setattr(lockbox5.data, "catalogue", lambda: cat)
    with pytest.raises(lb.LockboxError, match=r"started before the freeze: \['m_a'\]"):
        lockbox5.score(0)
    only_l = cat[cat["source"] == "lockbox5"]
    monkeypatch.setattr(lockbox5.data, "catalogue", lambda: only_l)
    with pytest.raises(lb.LockboxError, match="no mission2 cells"):
        lockbox5.score(0)


# ------------------------------------------------------------------ gates

def _frames(cand="AUTO_R6", mdape=0.069, seen_max=0.15, unseen=None, m_mdape=0.05, cov=0.9, hw=0.06, err=0.04, other=0.5):
    ma = pd.DataFrame([{"target": "energy_mJ", "candidate": c, "n": 6, "mdape": v, "mape": v, "maxape": 0.2, "inside_90": 0.7, "width": 1.0}
                       for c, v in ((cand, mdape), ("AUTO", other), ("M1Ridge", other))])
    rows = [{"target": "energy_mJ", "group": "seen", "n": 6, "n_models": 6, "mdape": 0.05, "maxape": seen_max, "inside_90": 1.0,
             "n_flagged": 0, "all_flagged": False}]
    if unseen is not None:
        rows.append({"target": "energy_mJ", "group": "unseen", "n": 3, "n_models": 3, "mdape": unseen, "maxape": 0.6, "inside_90": 0.3,
                     "n_flagged": 1, "all_flagged": False})
    ms = pd.DataFrame([{"group": "all", "n": 9, "mdape": m_mdape, "maxape": 0.1, "coverage": cov, "median_half_width": hw,
                        "median_abs_error": err, "hw_over_err": hw / err}])
    return {"mode_a_summary": ma, "seen_unseen": pd.DataFrame(rows), "mission_summary": ms}


def _verdict(rows):
    return {r["gate"]: r["passed"] for r in rows}


def test_gates_read_auto_r6_not_auto():
    rows = lockbox5.gates(_frames(mdape=0.069, other=0.5))                       # AUTO_R6 passes G1, AUTO (0.5) would not
    v = _verdict(rows)
    assert v == {"G0": None, "G1": True, "G2": True, "G3": True, "G4": True, "G5": None, "G6": None}
    assert "lockbox-5 AUTO_R6" in rows[1]["criterion"] and "AUTO_R6" in rows[2]["criterion"] and rows[1]["value"] == "6.9 %"
    assert lockbox4.battery_ready(rows) == (True, [])
    assert _verdict(lockbox5.gates(_frames(mdape=0.09, other=0.01)))["G1"] is False       # AUTO's good number does not count
    assert _verdict(lockbox4.gates(_frames(mdape=0.09, other=0.01) | {"mode_a_summary": _frames(cand="AUTO", mdape=0.01)["mode_a_summary"]}))["G1"]


@pytest.mark.parametrize("kw,gate", [({"mdape": 0.0801}, "G1"), ({"seen_max": 0.21}, "G2"), ({"m_mdape": 0.11}, "G3"),
                                     ({"cov": 0.77}, "G4"), ({"hw": 0.07, "err": 0.04}, "G4"), ({"unseen": 0.25}, "G5")])
def test_each_gate_fails_on_its_own_number(kw, gate):
    rows = lockbox5.gates(_frames(**kw))
    assert _verdict(rows)[gate] is False and gate in lockbox4.battery_ready(rows)[1]


def test_g5_is_not_applicable_without_unseen_models_and_follows_the_unseen_group_when_present():
    assert _verdict(lockbox5.gates(_frames()))["G5"] is None
    assert "no unseen-family" in [r for r in lockbox5.gates(_frames()) if r["gate"] == "G5"][0]["value"]
    assert _verdict(lockbox5.gates(_frames(unseen=0.1)))["G5"] is True
    assert _verdict(lockbox5.gates({}))["G5"] is False                              # no score frame at all still fails
    assert _verdict(lockbox5.gates({}))["G1"] is False


def test_the_r5_gates_are_unchanged():
    rows = lockbox4.gates(_frames(cand="AUTO", mdape=0.069, unseen=0.2) | {"seen_unseen": _frames(unseen=0.2)["seen_unseen"]})
    assert _verdict(rows)["G1"] and "lockbox-4 AUTO energy MdAPE" in rows[1]["criterion"]


def test_cli_battery_ready_round_r6(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(lockbox5, "OUT", tmp_path)
    assert cli.main(["battery-ready", "--round", "r6"]) == 1
    assert "lockbox5_mode_a_summary.csv" in capsys.readouterr().err
    f = _frames()
    for k, n in lockbox5.SCORE_FILES.items():
        f[k].to_csv(tmp_path / n, index=False)
    assert cli.main(["battery-ready", "--round", "r6"]) == 0
    out = capsys.readouterr().out
    assert "BATTERY_READY: true" in out and "AUTO_R6" in out and "G5  documented" in out
    f = _frames(mdape=0.12)
    f["mode_a_summary"].to_csv(tmp_path / lockbox5.SCORE_FILES["mode_a_summary"], index=False)
    assert cli.main(["battery-ready", "--round", "r6"]) == 0
    assert "BATTERY_READY: false (failed: G1)" in capsys.readouterr().out
    monkeypatch.setattr(lockbox4, "OUT", tmp_path / "empty")                       # the default round is still R5's files
    assert cli.main(["battery-ready"]) == 1 and "lockbox4_mode_a_summary.csv" in capsys.readouterr().err


# ------------------------------------------------------------------ scoring of missions (swap kind) and rendering

def test_mission_scoring_and_kind_table_with_swap_phases(tmp_path):
    m = pd.DataFrame([
        {"profile": "Q9", "i": 0, "label": "mission:0:idle", "kind": "idle", "model": None, "E_J": 10.0, "lo_J": 9.5, "hi_J": 10.5},
        {"profile": "Q9", "i": 1, "label": "mission:1:load", "kind": "swap", "model": "mbv3", "E_J": 20.0, "lo_J": 15.0, "hi_J": 28.0},
        {"profile": "Q9", "i": 2, "label": "mission:2:infer", "kind": "infer", "model": "mbv3", "E_J": 70.0, "lo_J": 66.0, "hi_J": 74.0},
        {"profile": "Q9", "i": np.nan, "label": "TOTAL", "kind": "TOTAL", "model": None, "E_J": 100.0, "lo_J": 92.0, "hi_J": 108.0,
         "duration_s": 30.0, "Wh": 0.0278, "board_J": 93.0, "flags": None}])
    from test_lockbox4 import _trace
    from pathlib import Path
    c = {"cell_id": "m1", "source": "mission2", "path": str(tmp_path / "m1")}
    Path(c["path"]).mkdir()
    (Path(c["path"]) / "run_meta.json").write_text(json.dumps({"mission": {"name": "Q9"}}))
    (Path(c["path"]) / "alignment.json").write_text(json.dumps({"pass": True}))
    _trace(Path(c["path"]), [("sync:start", 500), ("mission:0:idle", 2000), ("mission:1:load", 4000), ("mission:2:infer", 14000)])
    cells, phases, summ, excluded = lockbox4.score_missions(pd.DataFrame([c]), m)
    assert not excluded and cells["ape"].iloc[0] == pytest.approx(0.0) and set(lockbox4.kind_table(phases)["kind"]) == {"idle", "swap", "infer"}
    sa = pd.DataFrame([{"model": "yolov8l", "candidate": c, "target": "energy_mJ", "seen_family": True, "extrapolated": True, "imgsz": 640,
                        "pred": 110.0, "lo90": 90.0, "hi90": 130.0, "truth": 100.0, "ape": a, "inside": True, "novelty": 0.0,
                        "flagged": True} for c, a in (("AUTO_R6", 0.1), ("AUTO", 0.3))])
    txt = lockbox5.render(pd.DataFrame(), sa, pd.DataFrame(), lockbox5.seen_unseen_table(sa), pd.DataFrame(), cells, phases, summ,
                          lockbox4.kind_table(phases), excluded, _render_man(), "confirmatory")
    assert "# Lockbox 5 and mission holdout 2 (R6)" in txt and "AUTO_R6" in txt and "yolov8l:640@2000 (seen family, extrapolated" in txt


def _render_man():
    return {"seen_family": {m: True for m, _, _ in lockbox5.CONFIGS}, "extrapolated": {"yolov8l": True},
            "frozen_at_ns": 1_000_000_000, "predictions_sha256": "a" * 64, "mission_predictions_sha256": "b" * 64,
            "configs": [f"{m}:{s}@{mhz}" for m, s, mhz in lockbox5.CONFIGS], "similar_to": lockbox5.SIMILAR}


# ------------------------------------------------------------------ real data

def test_real_swap_idle_fit_on_the_spent_missions(real_data):
    cat = data.catalogue()
    if not (cat["source"] == "v6").any() or not r6.TABLE.is_file():
        pytest.skip("no v6 cells or no R6 table")
    mc = lockbox5.mission_cells(cat)
    assert {"mission", "v6"} <= set(mc["source"])
    sw = mission.swap_rows(mc)
    m = mission.LoadModel.fit(sw)
    p = m.predict("resnet50", 224, "fp32", 2400, params=25557032.0)
    assert 1.0 < p.E_J < 30.0 and p.t_s < 3.0              # a swap of a running process, not a 20 s cold start
    assert np.isfinite(m.q["E"])


def _cli_prof(tmp_path):
    p = tmp_path / "prof.json"
    p.write_text(json.dumps({"rig": "nov2026", "cpu_mhz": 2400, "fan_mode": "full",
                             "phases": [{"kind": "idle", "duration_s": 60}, {"kind": "infer", "model": "resnet18", "imgsz": 224, "n_images": 5}]}))
    return p


def test_cli_margin_and_peaks_options(frozen, tmp_path, capsys):
    p = _cli_prof(tmp_path)

    def req(out):
        return float(re.search(r"required capacity ([0-9.]+) Wh", out).group(1))
    assert cli.main(["mission-predict", str(p), "--battery-wh", "10", "--peaks", str(tmp_path / "none_needed.csv")]) == 1
    capsys.readouterr()
    pm = tmp_path / "pm.csv"
    pd.DataFrame([{"family": "*", "kind": k, "r_p99_10ms": 1.1, "r_max_1ms": 1.5, "n_cells": 9} for k in ("infer", "load", "idle")]).to_csv(pm, index=False)
    assert cli.main(["mission-predict", str(p), "--battery-wh", "10", "--peaks", str(pm)]) == 0
    base = capsys.readouterr().out
    assert "margin 25 %" in base and "peaks (p99" in base and "peaks: no peak model" not in base
    assert cli.main(["mission-predict", str(p), "--battery-wh", "10", "--margin", "0.5", "--peaks", str(pm)]) == 0
    more = capsys.readouterr().out
    assert "margin 50 %" in more and req(more) == pytest.approx(req(base) * 1.5 / 1.25, rel=2e-3)


# ------------------------------------------------------------------ final-fix round: C1 (Ruling 34) and I2 (Ruling 36)

PRECISION_REASON = "precision {} is not a training precision of the frozen bundle (refuse; tiers.tier_of)"


def _prec_prof(tmp_path):
    p = tmp_path / "prec.json"
    p.write_text(json.dumps({"rig": "nov2026", "cpu_mhz": 2400, "fan_mode": "full", "phases": [
        {"kind": "idle", "duration_s": 30},
        {"kind": "load", "model": "resnet18", "imgsz": 224, "quant": "int8"},
        {"kind": "infer", "model": "resnet18", "imgsz": 224, "n_images": 5, "quant": "int8"},
        {"kind": "load", "model": "mbv3", "imgsz": 224, "quant": "fp16"},
        {"kind": "infer", "model": "mbv3", "imgsz": 224, "n_images": 5, "quant": "fp16"},
        {"kind": "infer", "model": "resnet18", "imgsz": 224, "n_images": 5}]}))
    return p


def test_cli_refuses_untrained_precisions_and_sizes_no_battery(frozen, tmp_path, capsys):
    p = _prec_prof(tmp_path)
    assert cli.main(["mission-predict", str(p), "--battery-wh", "5"]) == 0
    out = capsys.readouterr().out
    assert PRECISION_REASON.format("int8") in out and PRECISION_REASON.format("fp16") in out
    assert "LOWER BOUND (incomplete)" in out
    assert "NOT SIZED" in out and "4 phase(s) not priced" in out
    assert "required capacity:" in out and "required capacity 0" not in out and "missions per charge" not in out
    assert "sensitivity" not in out
    per_image = out.split("per image:")[1].split("tiers (support")[0]                         # no per-image quote for the refused keys
    assert "resnet18" in per_image and "int8" not in per_image and "fp16" not in per_image


def test_cli_timed_non_fp32_does_not_unlock_a_quote(frozen, tmp_path, capsys, monkeypatch):
    import calibrated
    monkeypatch.setattr(calibrated, "TIMING_CALIBRATION", tmp_path / "none.json")
    p = _prec_prof(tmp_path)
    t = tmp_path / "t.json"
    from test_calibrated import timing_doc
    t.write_text(json.dumps(timing_doc(mean=100.0, quant="fp16")))
    assert cli.main(["mission-predict", str(p), "--timing", str(t)]) == 0
    out = capsys.readouterr().out
    assert PRECISION_REASON.format("fp16") in out and "calibrated: measured latency" not in out


def test_fp32_missions_are_unchanged_by_the_precision_rule(frozen, tmp_path, capsys):
    p = _cli_prof(tmp_path)
    assert cli.main(["mission-predict", str(p), "--battery-wh", "5"]) == 0
    out = capsys.readouterr().out
    assert "NOT SIZED" not in out and "LOWER BOUND" not in out and "required capacity 0." in out and "missions per charge" in out


def test_incomplete_mission_is_not_sized_and_peaks_name_the_exclusions(frozen, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(mission, "PERIPHERAL_CSV", tmp_path / "absent.csv")
    prof = {"rig": "nov2026", "cpu_mhz": 2400, "fan_mode": "full", "phases": [
        {"kind": "idle", "duration_s": 60}, {"kind": "infer", "model": "resnet18", "imgsz": 224, "n_images": 5},
        {"kind": "camera", "fps": 5, "duration_s": 60}]}
    p = tmp_path / "cam.json"
    p.write_text(json.dumps(prof))
    pm = tmp_path / "pm.csv"
    pd.DataFrame([{"family": "*", "kind": k, "r_p99_10ms": 1.1, "r_max_1ms": 1.5, "n_cells": 9} for k in ("infer", "load", "idle")]).to_csv(pm, index=False)
    assert cli.main(["mission-predict", str(p), "--battery-wh", "10", "--peaks", str(pm)]) == 0
    out = capsys.readouterr().out
    assert "LOWER BOUND (incomplete)" in out
    assert re.search(r"required capacity: NOT SIZED .* 1 phase\(s\) not priced \(.*2 camera.*no peripheral data", out)
    assert "missions per charge" not in out and "sensitivity" not in out
    assert "peak excludes phases 2: no peak model for kind camera" in out


# ------------------------------------------------------------------ Task 7: the real R6 bundle quotes Q1 with tiers

def test_real_q1_quote_carries_tiers_and_keeps_the_pinned_total(monkeypatch, capsys):
    monkeypatch.setattr(lockbox5, "MANIFEST", settings.HERE / "reports" / "r6" / "lockbox5_frozen.json")   # the autouse fixture hides it
    assert cli.main(["mission-predict", str(settings.HERE.parent / "host" / "missions" / "Q1.json"), "--cpu-mhz", "2400"]) == 0
    out = capsys.readouterr().out
    assert "total 2398.99 J (0.6664 Wh), 90 % band 2208.20 - 2696.69 J, duration 422.1 s" in out.splitlines()   # byte-identical R6 line
    per_image = out.split("per image:")[1].split("tiers (support")[0].strip().splitlines()
    cols = per_image[0].split()
    rows = [dict(zip(cols, ln.split())) for ln in per_image[1:] if ln.strip()]
    assert {r["model"] for r in rows} == {"yolov8n", "yolo11s"}
    assert {r["quote_tier"] for r in rows} <= {"blind-supported", "wide"}
    assert "refuse" not in out.split("per image:")[0].replace("refused", "") and "flag: refused phase" not in out
    assert "tiers (support tier" in out


# ------------------------------------------------------------------ final fix round M10: the R5 and R6 quote paths are copies

def test_mixed_mission_gives_identical_tiers_refusals_and_flags_on_the_r5_and_r6_bundle_paths(frozen, tmp_path, monkeypatch):
    """lockbox4.predict_mission and lockbox5.predict_mission carry copies of the tier / refusal / LM-rate block. One mission with
    idle, infer (fp32, batch 2, fp16), camera, radio and generate phases (blind, timed, both profile rates, threads 2) goes through both;
    the tiers, the refusals (which phases are unpriced, and why) and the flags agree. The Wi-Fi flag is the one intended difference:
    the R5 bundle has no R6 idle to take the delta against (compose says so), so it is compared on its own."""
    import lm
    import tiers
    from test_lockbox4 import GEN, _lm_json, _lm_timing_dir
    m = _lm_json(tmp_path, monkeypatch)
    b = lockbox5.load_bundle()
    both = {"tokens_per_s": 25.0, "prefill_tokens_per_s": 500.0}
    inf = lambda **kw: {"kind": "infer", "model": "mbv3", "imgsz": 224, "n_images": 3, **kw}      # noqa: E731
    prof = {"rig": "nov2026", "cpu_mhz": 2400, "fan_mode": "full", "phases": [
        {"kind": "idle", "duration_s": 20}, inf(), inf(batch=2), inf(quant="fp16"),
        {"kind": "camera", "duration_s": 10, "fps": 15}, {"kind": "radio", "duration_s": 10, "mode": "idle"},
        {"kind": "radio", "duration_s": 10, "mode": "tx", "mbps": 5, "target": "h:9"},
        {**GEN},                                                                    # timed below (record at the clock)
        {**GEN, "model": "smollm2-360m"},                                           # no record, no rates: blind, refused
        {**GEN, **both}, {**GEN, **both, "threads": 2}]}
    tc = tiers.quote_context(b, lm_model=m, lm_timings=lm.load_lm_timing(_lm_timing_dir(tmp_path)), cpu_mhz=2400)
    r6 = lockbox5.predict_mission(prof, b["ctx"], b["load_model"], b["swap_model"], b["idle_model"], b["idle"], b["offsets"], b["share"],
                                  lm=m, tier_ctx=tc)
    r5 = lockbox4.predict_mission(prof, b["ctx"], b["load_model"], b["idle"], b["offsets"], b["share"], lm=m, tier_ctx=tc)
    assert r5["tiers"] == r6["tiers"] and {v["tier"] for v in r6["tiers"].values()} >= {"calibrated", "refuse", "blind-supported"}
    unpriced = lambda r: [(p["i"], p.get("reason")) for p in r["phases"] if p["E_J"] is None]       # noqa: E731
    assert unpriced(r5) == unpriced(r6) and {i for i, _ in unpriced(r6)} == {2, 3, 8, 10}
    assert r5["complete"] == r6["complete"] is False
    keep = lambda r: [f for f in r["flags"] if "Wi-Fi" not in f]                                   # noqa: E731
    assert keep(r5) == keep(r6)
    gen = lambda r: [p["E_J"] for p in r["phases"] if p["kind"] == "generate"]                     # noqa: E731
    assert gen(r5) == pytest.approx(gen(r6))
    wifi6 = [f for f in r6["flags"] if "Wi-Fi" in f]
    assert len(wifi6) == 1 and "add about" in wifi6[0]
    assert [f for f in r5["flags"] if "Wi-Fi" in f] == ["Wi-Fi association delta not computed at fan full: it is defined against "
                                                         "the R6 fan-full idle"]
