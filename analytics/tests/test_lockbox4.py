"""Lockbox 4 and the mission holdout (R5): pre-registered configurations, freeze and score refusals, seen families, profile
expansion, mission scoring on synthetic cells, battery-ready gates and mission-predict on a synthetic bundle."""
import importlib.util
import json
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import cli
import lockbox as lb
import lockbox4
import mission
import r5
import settings
import static

REPO = settings.HERE.parent
V5 = list(r5.V5_MODELS)


def _src_mission():
    spec = importlib.util.spec_from_file_location("src_mission_t", REPO / "src" / "mission_profile.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ pre-registration

def test_configs_and_missions_match_matrix_v5():
    sys.path.insert(0, str(REPO / "host"))
    import matrix_v5
    planned = {(matrix_v5.model_key(c.model), c.imgsz, c.mhz) for c in matrix_v5.LOCKBOX4}
    assert planned == set(lockbox4.CONFIGS) and set(lockbox4.SEEN_FAMILY_PREREG) == {m for m, _, _ in lockbox4.CONFIGS}
    assert tuple(matrix_v5.MISSIONS) == lockbox4.MISSIONS and matrix_v5.MISSION_MHZ == lockbox4.MISSION_FIXED["cpu_mhz"]
    assert set(r5.V5_MODELS) <= set(matrix_v5.SHORT.values())


def test_feature_rows_are_hooks_off_at_their_clocks():
    t, shas = lockbox4.feature_rows()
    assert len(t) == 6 and set(shas) == {(m, s) for m, s, _ in lockbox4.CONFIGS}
    assert dict(zip(t["base_model"], t["cpu_mhz"])) == {m: mhz for m, _, mhz in lockbox4.CONFIGS}
    assert (t["hooks_on"] == 0).all() and t["config_key"].str.endswith("|hooks=off").all()
    attn = dict(zip(t["base_model"], t["frac_attn"]))
    assert attn["vitl32"] > 0.3 and all(v == 0 for m, v in attn.items() if m != "vitl32")


def test_missing_static_csv_names_the_file():
    with pytest.raises(lb.LockboxError, match=r"nosuchmodel_224\.csv"):
        lockbox4.build_rows([("nosuchmodel", 224, 2400)], None, (lockbox4.STATIC_DIR,))


# ------------------------------------------------------------------ seen families

def test_seen_family_from_the_r5_training_models():
    got = lockbox4.seen_family(r5.MODELS)
    assert got == lockbox4.SEEN_FAMILY_PREREG
    assert got["shufv2x15"] and got["regnety800"] and got["vitl32"]
    assert not (got["densenet121"] or got["googlenet"] or got["squeezenet11"])


def test_seen_family_refuses_missing_family_member_and_leaked_models():
    without_regnet = [m for m in r5.MODELS if m != "regnetx400"]
    with pytest.raises(lb.LockboxError, match="regnety800"):
        lockbox4.seen_family(without_regnet)                       # v5 not collected yet: regnety800 would be unseen
    with pytest.raises(lb.LockboxError, match="in the training table"):
        lockbox4.seen_family(r5.MODELS + ["googlenet"])


def test_check_training_refuses_holdout_cells():
    cat = pd.DataFrame({"cell_id": ["a", "b", "c"], "source": ["v4", "lockbox3", "lockbox4"]})
    lockbox4._check_training(pd.DataFrame({"cell_ids": ["a;b"]}), cat)
    with pytest.raises(lb.LockboxError, match="holdout"):
        lockbox4._check_training(pd.DataFrame({"cell_ids": ["a;c"]}), cat)


# ------------------------------------------------------------------ freeze refusals

def test_freeze_refuses_when_cells_exist(monkeypatch):
    monkeypatch.setattr(lockbox4, "cells_exist", lambda: True)
    with pytest.raises(lb.LockboxError, match="already exist"):
        lockbox4.freeze(0)


@pytest.mark.parametrize("which", ["PRED", "MISSION_PRED"])
def test_freeze_refuses_when_predictions_exist(tmp_path, monkeypatch, which):
    monkeypatch.setattr(lockbox4, "cells_exist", lambda: False)
    monkeypatch.setattr(lockbox4, "PRED", tmp_path / "lockbox4_predictions.csv")
    monkeypatch.setattr(lockbox4, "MISSION_PRED", tmp_path / "mission_predictions.csv")
    getattr(lockbox4, which).write_text("x\n")
    with pytest.raises(lb.LockboxError, match="exists"):
        lockbox4.freeze(0)


def test_cells_exist_sees_both_sources(tmp_path, monkeypatch):
    monkeypatch.setenv("ANALYTICS_DATA", str(tmp_path))
    assert not lockbox4.cells_exist()
    (tmp_path / "mission" / "cells" / "m1").mkdir(parents=True)
    assert lockbox4.cells_exist()
    assert not lockbox4.cells_exist(("lockbox4",))


# ------------------------------------------------------------------ profile expansion

NESTED = {"name": "N", "phases": [
    {"kind": "idle", "duration_s": 5},
    {"kind": "load", "model": "yolo11n.pt", "imgsz": 640},
    {"kind": "repeat", "times": 2, "phases": [
        {"kind": "infer", "model": "yolo11n.pt", "n_images": 3, "gap_s": 0.1},
        {"kind": "repeat", "times": 3, "phases": [{"kind": "idle", "duration_s": 1}]},
        {"kind": "load", "model": "torchvision:resnet50", "imgsz": 224},
        {"kind": "infer", "model": "torchvision:resnet50", "n_images": 2}]},
    {"kind": "idle", "duration_s": 2}]}


def test_expand_profile_labels_match_the_run_time_expansion():
    src = _src_mission()
    src.validate(NESTED)
    prof = mission.expand_profile(NESTED, 2400, "full", "nov2026")
    run = src.expand(NESTED)
    assert [p["label"] for p in prof["phases"]] == [r["label"] for r in run] and len(run) == 3 + 2 * 6
    assert [p["i"] for p in prof["phases"]] == list(range(len(run)))
    assert [p["kind"] for p in prof["phases"]] == [r["kind"] for r in run]
    mission.validate_profile(prof)
    assert prof["phases"][2]["model"] == "yolo11n" and prof["phases"][2]["imgsz"] == 640      # infer takes its load's size
    assert {p["model"] for p in prof["phases"] if p["kind"] == "infer"} == {"yolo11n", "resnet50"}
    assert (prof["rig"], prof["cpu_mhz"], prof["fan_mode"], prof["name"]) == ("nov2026", 2400, "full", "N")
    assert NESTED["phases"][2]["phases"][0]["model"] == "yolo11n.pt"                           # the input is not modified


@pytest.mark.parametrize("name", lockbox4.MISSIONS)
def test_expand_profile_matches_the_committed_missions(name):
    src = _src_mission()
    sp = json.loads((lockbox4.MISSION_DIR / f"{name}.json").read_text())
    prof, sha = lockbox4.load_profile_file(name)
    assert [p["label"] for p in prof["phases"]] == [r["label"] for r in src.expand(sp)] and len(sha) == 64
    assert all(p["model"] in {"yolo11n", "mbv3", "resnet50", "effb0"} for p in prof["phases"] if p["kind"] != "idle")


def test_short_model_names_and_unknown_model():
    assert mission.short_model("yolo11n.pt") == "yolo11n"
    assert mission.short_model("torchvision:mobilenet_v3_small") == "mbv3"
    assert mission.short_model("torchvision:vit_l_32") == "vitl32"
    assert mission.short_model("torchvision:nonesuch") == "nonesuch"      # R7: an unlisted torchvision name maps to itself
    with pytest.raises(ValueError, match="before any load"):
        mission.expand_profile({"phases": [{"kind": "infer", "model": "yolo11n.pt", "n_images": 1}]}, 2400, "full", "nov2026")


# ------------------------------------------------------------------ predictions with fake models

class Fake:
    """predict = k * whole-model GMACs (a stand-in for a fitted AUTO model)."""

    def __init__(self, k):
        self.k = k

    def predict(self, f):
        return np.asarray(f["macs_total"], float) / 1e9 * self.k


def _static_table(dirs=("v5_static",)):
    feats = {}
    for d in dirs:
        for k, lt in static.static_layer_tables(settings.HERE / d).items():
            feats[k] = static.features_from_layer_table(lt)
    st = pd.DataFrame.from_dict(feats, orient="index")
    st.index = pd.MultiIndex.from_tuples(st.index, names=["base_model", "imgsz"])
    return static.add_flops(st.sort_index())


def _ctx(threshold=0.0, k_seen=40.0, k_new=100.0):
    st = _static_table()
    sel = lambda k: {t: {"model": Fake(k * m), "qcf": q} for t, m, q in (("energy_mJ", 1.0, 0.1), ("latency_ms", 0.6, 0.2))}   # noqa: E731
    return lockbox4.Ctx(sel(k_seen), sel(k_new), V5, static.model_descriptor(st), threshold, st)


def _load_model():
    rows = [{"base_model": m, "imgsz": 224, "params": p, "precision": "fp32", "cpu_mhz": 2400, "E_load_J": 2.0 * p / 1e6,
             "t_load_s": 0.5 * p / 1e6} for m, p in (("a", 2e6), ("b", 5e6), ("c", 11e6), ("d", 25e6), ("e", 40e6))]
    return mission.LoadModel.fit(pd.DataFrame(rows))


IDLE = pd.DataFrame([{"rig": "nov2026", "cpu_key": "2400", "fan_mode": "full", "P_idle_W": 4.9, "n": 10, "iqr_W": 0.07},
                     {"rig": "nov2026", "cpu_key": "1500", "fan_mode": "full", "P_idle_W": 3.9, "n": 10, "iqr_W": 0.03}])
PROFILE = {"name": "T", "rig": "nov2026", "cpu_mhz": 2400, "fan_mode": "full", "phases": [
    {"kind": "idle", "duration_s": 10},
    {"kind": "load", "model": "shufv2x05", "imgsz": 224},
    {"kind": "repeat", "times": 2, "phases": [{"kind": "infer", "model": "shufv2x05", "imgsz": 224, "n_images": 10, "gap_s": 0.5},
                                              {"kind": "idle", "duration_s": 5}]},
    {"kind": "load", "model": "googlenet", "imgsz": 224},
    {"kind": "infer", "model": "googlenet", "imgsz": 224, "n_images": 4}]}


def test_per_image_uses_seen_models_for_training_models_and_new_models_with_the_flag():
    pi, feats = lockbox4.predict_per_image(_ctx(), [("shufv2x05", 224), ("googlenet", 224)], 2400)
    macs = dict(zip(feats["base_model"], feats["macs_total"] / 1e9))
    s, g = pi[("shufv2x05", 224)], pi[("googlenet", 224)]
    assert s.e_mJ == pytest.approx(40.0 * macs["shufv2x05"]) and g.e_mJ == pytest.approx(100.0 * macs["googlenet"])
    assert s.t_ms == pytest.approx(24.0 * macs["shufv2x05"]) and g.t_ms == pytest.approx(60.0 * macs["googlenet"])
    assert s.e_hi_mJ == pytest.approx(s.e_mJ * np.exp(0.1)) and s.e_lo_mJ == pytest.approx(s.e_mJ * np.exp(-0.1))
    assert s.t_hi_ms == pytest.approx(s.t_ms * np.exp(0.2))
    assert not s.flagged and s.novelty == 0.0
    assert g.flagged and g.novelty > 0                              # above the (zero) threshold
    assert not lockbox4.predict_per_image(_ctx(threshold=1e9), [("googlenet", 224)], 2400)[0][("googlenet", 224)].flagged


def test_predict_mission_composes_with_repeats_board_and_flags():
    ctx = _ctx()
    res = lockbox4.predict_mission(PROFILE, ctx, _load_model(), IDLE, None, {"nov2026": 0.07})
    assert [p["kind"] for p in res["phases"]] == ["idle", "load", "infer", "idle", "infer", "idle", "load", "infer"]
    assert res["complete"] and res["flags"] == ["novelty-flagged model googlenet"]
    assert res["lo_J"] < res["E_J"] < res["hi_J"] and res["board_J"] == pytest.approx(res["E_J"] * 0.93)
    assert res["E_J"] == pytest.approx(sum(p["E_J"] for p in res["phases"]))
    # 10 images with a 0.5 s gap: the gap time is idle at the table's power
    inf = res["phases"][2]
    t_s = res["per_image"][("shufv2x05", 224)].t_ms / 1000
    assert inf["duration_s"] == pytest.approx(10 * (t_s + 0.5))
    txt = lockbox4.explain(res, mission.battery(res["board_J"], battery_Wh=1.0))
    assert "total" in txt and "novelty-flagged model googlenet" in txt and "assumption: DC-DC efficiency 0.90" in txt
    rows = pd.DataFrame(lockbox4.mission_rows("T", res), columns=lockbox4.MISSION_COLS)
    assert rows.iloc[-1]["label"] == lockbox4.TOTAL and rows.iloc[-1]["E_J"] == pytest.approx(res["E_J"])
    assert list(rows["label"][:3]) == ["mission:0:idle", "mission:1:load", "mission:2:infer"]   # no label in the input: built from i


def test_predict_mission_errors():
    ctx, lm = _ctx(), _load_model()
    bad = {**PROFILE, "phases": [{"kind": "load", "model": "nosuchmodel", "imgsz": 224}]}
    with pytest.raises(lb.LockboxError, match=r"nosuchmodel_224\.csv"):
        lockbox4.predict_mission(bad, ctx, lm, IDLE, None, None)
    with pytest.raises(lb.LockboxError, match="idle power"):
        lockbox4.predict_mission({**PROFILE, "cpu_mhz": 2000}, ctx, lm, IDLE, None, None)
    with pytest.raises(lb.LockboxError, match="fan offsets"):
        lockbox4.predict_mission({**PROFILE, "fan_mode": "off"}, ctx, lm, IDLE, None, None)
    with pytest.raises(ValueError, match="fan_mode"):
        lockbox4.predict_mission({**PROFILE, "fan_mode": "max"}, ctx, lm, IDLE, None, None)


def test_idle_for_adds_the_fan_offset_when_the_fan_has_no_row():
    off = {"off": {"idle_W": -0.9, "active_W": -1.0}, "assumption": "x"}
    i = lockbox4.idle_for(IDLE, {**PROFILE, "fan_mode": "off"}, off)
    base = lockbox4.idle_for(IDLE, PROFILE)
    assert i.P_W == pytest.approx(base.P_W - 0.9) and base.lo_W < base.P_W < base.hi_W
    assert base.hi_W - base.P_W == pytest.approx(1.645 * 0.07 / 1.349)


def test_predict_mode_a_rows_use_the_conformal_interval_and_carry_seen_family(tmp_path, monkeypatch):
    monkeypatch.setenv("ANALYTICS_DATA", str(tmp_path))
    feats, shas = lockbox4.feature_rows()
    st = _static_table()
    fit = {"AUTO": {"model": Fake(50.0), "params": {}, "score": 0.1, "q5": -0.2, "q95": 0.3, "qcf": 0.25, "chosen": "M1Ridge"}}
    seen = {m: m in ("shufv2x15", "regnety800", "vitl32") for m, _, _ in lockbox4.CONFIGS}
    pred, frozen = lockbox4.predict_mode_a({"energy_mJ": fit}, feats, shas, static.model_descriptor(st), V5, 3.0, seen)
    assert list(pred.columns) == lockbox4.PRED_COLS and len(pred) == 6 and set(pred["role"]) == {"primary"}
    assert np.allclose(pred["lo90"], pred["pred"] * np.exp(-0.25)) and np.allclose(pred["hi90"], pred["pred"] * np.exp(0.25))
    assert np.allclose(pred["lo90_r3"], pred["pred"] * np.exp(-0.2))
    assert dict(zip(pred["model"], pred["seen_family"])) == seen
    assert (pred["novelty"] > 0).all() and frozen["energy_mJ/AUTO"]["qcf"] == 0.25
    assert (pred["static_csv_sha256"].str.len() == 64).all()


# ------------------------------------------------------------------ the frozen bundle, mission-predict

@pytest.fixture
def bundle(tmp_path, monkeypatch):
    """A synthetic frozen bundle (fake models, real static CSVs) in a tmp data root; lockbox4.MANIFEST points at it."""
    monkeypatch.setenv("ANALYTICS_DATA", str(tmp_path))
    st = _static_table()
    ctx = _ctx()
    rec = lambda obj, name: lockbox4._pickle(obj, name)   # noqa: E731
    man = {"threshold": 0.0, "seen_model": {}, "mode_a": {}}
    for grp, sel in (("seen_model", ctx.seen), ("mode_a", ctx.new)):
        for tg, v in sel.items():
            man[grp][f"{tg}/AUTO"] = {**rec(v["model"], f"{grp}_{tg}"), "qcf": v["qcf"], "chosen": "x"}
    man["load_model"] = rec(_load_model(), "load_model")
    man["bundle"] = rec({"idle": IDLE, "offsets": {"assumption": "x"}, "harness_share": {"nov2026": 0.07}, "desc_train": ctx.desc_train,
                         "train_models": V5, "static_table": st}, "bundle")
    p = tmp_path / "lockbox4_frozen.json"
    p.write_text(json.dumps(man))
    monkeypatch.setattr(lockbox4, "MANIFEST", p)
    return p


def test_load_bundle_reproduces_the_in_memory_prediction(bundle):
    b = lockbox4.load_bundle()
    res = lockbox4.predict_mission(PROFILE, b["ctx"], b["load_model"], b["idle"], b["offsets"], b["share"])
    ref = lockbox4.predict_mission(PROFILE, _ctx(), _load_model(), IDLE, None, {"nov2026": 0.07})
    assert res["E_J"] == pytest.approx(ref["E_J"]) and res["lo_J"] == pytest.approx(ref["lo_J"])


def test_load_bundle_refuses_a_changed_pickle_and_a_missing_manifest(bundle, tmp_path, monkeypatch):
    man = json.loads(bundle.read_text())
    open(man["load_model"]["path"], "ab").write(b"x")
    with pytest.raises(lb.LockboxError, match="changed since the freeze"):
        lockbox4.load_bundle()
    monkeypatch.setattr(lockbox4, "MANIFEST", tmp_path / "nope.json")
    with pytest.raises(lb.LockboxError, match="freeze` first"):
        lockbox4.load_bundle()


def test_cli_mission_predict(bundle, tmp_path, capsys):
    p = tmp_path / "prof.json"
    p.write_text(json.dumps(PROFILE))
    assert cli.main(["mission-predict", str(p), "--mah", "5000", "--volts", "3.7", "--usable", "0.9"]) == 0
    out = capsys.readouterr().out
    assert "phases (J, 90 % band)" in out and "board energy" in out and "missions per charge" in out
    assert "assumption: usable capacity 90 %" in out
    assert cli.main(["mission-predict", str(p), "--battery-wh", "5", "--mah", "1000", "--volts", "3.7"]) == 1   # two capacity forms
    assert "exactly one form" in capsys.readouterr().err
    assert cli.main(["mission-predict", str(tmp_path / "missing.json")]) == 1


def test_cli_mission_predict_without_a_bundle(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(lockbox4, "MANIFEST", tmp_path / "nope.json")
    p = tmp_path / "prof.json"
    p.write_text(json.dumps(PROFILE))
    assert cli.main(["mission-predict", str(p)]) == 1
    assert "freeze` first" in capsys.readouterr().err


# ------------------------------------------------------------------ scoring: refusals

def _manifest(tmp_path, monkeypatch, frozen_at=10, mission_sha=None):
    out = tmp_path / "r5"
    out.mkdir(exist_ok=True)
    pred, mpred = out / "lockbox4_predictions.csv", out / "mission_predictions.csv"
    pred.write_text("a\n1\n")
    mpred.write_text("b\n2\n")
    man = {"predictions_sha256": lockbox4.runlog.file_hash(pred), "mission_predictions_sha256": lockbox4.runlog.file_hash(mpred),
           "frozen_at_ns": frozen_at, "code": {}, "mode_a": {}, "missions": {
               n: {"path": f"host/missions/{n}.json", "sha256": mission_sha or lockbox4.runlog.file_hash(lockbox4.MISSION_DIR / f"{n}.json")}
               for n in lockbox4.MISSIONS}}
    mp = out / "lockbox4_frozen.json"
    mp.write_text(json.dumps(man))
    for k, v in (("OUT", out), ("PRED", pred), ("MISSION_PRED", mpred), ("MANIFEST", mp), ("REPORT", out / "lockbox4.md")):
        monkeypatch.setattr(lockbox4, k, v)
    monkeypatch.setattr(lockbox4.checks, "check_code", lambda pin, allow: {"changed_files": [], "relation": "same commit"})
    return man


def test_score_refuses_a_second_time(tmp_path, monkeypatch):
    _manifest(tmp_path, monkeypatch)
    lockbox4.REPORT.write_text("done")
    with pytest.raises(lb.LockboxError, match="scored once"):
        lockbox4.score(0)


@pytest.mark.parametrize("which", ["PRED", "MISSION_PRED"])
def test_score_refuses_changed_predictions(tmp_path, monkeypatch, which):
    _manifest(tmp_path, monkeypatch)
    getattr(lockbox4, which).write_text("tampered\n")
    with pytest.raises(lb.LockboxError, match="changed since the freeze"):
        lockbox4.score(0)


def test_score_refuses_a_changed_mission_profile(tmp_path, monkeypatch):
    _manifest(tmp_path, monkeypatch, mission_sha="0" * 64)
    with pytest.raises(lb.LockboxError, match="mission profile"):
        lockbox4.score(0)


def _cell(tmp_path, source, name, t0, meta=None):
    d = tmp_path / "cells" / name
    d.mkdir(parents=True)
    (d / "run_meta.json").write_text(json.dumps({"t0_real_ns": t0, **(meta or {})}))
    return {"cell_id": name, "source": source, "path": str(d)}


def test_score_refuses_cells_before_the_freeze_and_missing_cells(tmp_path, monkeypatch):
    _manifest(tmp_path, monkeypatch, frozen_at=100)
    empty = pd.DataFrame({"cell_id": [], "source": [], "path": []})
    monkeypatch.setattr(lockbox4.data, "catalogue", lambda: empty)
    with pytest.raises(lb.LockboxError, match="no lockbox4 cells"):
        lockbox4.score(0)
    cat = pd.DataFrame([_cell(tmp_path, "lockbox4", "l4_a", 150), _cell(tmp_path, "mission", "m_a", 90)])
    monkeypatch.setattr(lockbox4.data, "catalogue", lambda: cat)
    with pytest.raises(lb.LockboxError, match=r"started before the freeze: \['m_a'\]"):
        lockbox4.score(0)


# ------------------------------------------------------------------ scoring: missions on synthetic cells

def _trace(cell, labels, p=5.0, dt=0.001):
    ph = [x for lab, n in labels for x in [lab] * n]
    pq.write_table(pa.table({"t_s": np.arange(len(ph)) * dt, "P_W": np.full(len(ph), p), "phase": pa.array(ph, type=pa.string())}),
                   cell / "power_trace.parquet")


MPRED = pd.DataFrame([
    {"profile": "P2", "i": 0, "label": "mission:0:idle", "kind": "idle", "model": None, "E_J": 10.0, "lo_J": 9.5, "hi_J": 10.5},
    {"profile": "P2", "i": 1, "label": "mission:1:load", "kind": "load", "model": "mbv3", "E_J": 20.0, "lo_J": 15.0, "hi_J": 28.0},
    {"profile": "P2", "i": 2, "label": "mission:2:infer", "kind": "infer", "model": "mbv3", "E_J": 70.0, "lo_J": 66.0, "hi_J": 74.0},
    {"profile": "P2", "i": np.nan, "label": "TOTAL", "kind": "TOTAL", "model": None, "E_J": 100.0, "lo_J": 92.0, "hi_J": 108.0,
     "duration_s": 30.0, "Wh": 0.0278, "board_J": 93.0, "flags": None}])


def _mission_cell(tmp_path, name, profile="P2", ok=True, scale=1.0):
    c = _cell(tmp_path, "mission", name, 1_000, {"mission": {"name": profile}})
    from pathlib import Path
    d = Path(c["path"])
    (d / "alignment.json").write_text(json.dumps({"pass": ok}))
    # 5 W: idle 2000 samples = 10 J, load 4000 = 20 J, infer 14000 = 70 J, plus sync / baselines that are not mission energy
    n = lambda x: int(x * scale)   # noqa: E731
    _trace(d, [("sync:start", 500), ("baseline_A", 3000), ("mission:0:idle", n(2000)), ("mission:1:load", n(4000)),
               ("mission:2:infer", n(14000)), ("baseline_B", 3000), ("sync:end", 500)])
    return c


def test_score_missions_on_synthetic_cells(tmp_path):
    cat = pd.DataFrame([_mission_cell(tmp_path, "m1"), _mission_cell(tmp_path, "m2", scale=1.2),
                        _mission_cell(tmp_path, "m3", ok=False), _mission_cell(tmp_path, "m4", profile="P9")])
    cells, phases, summ, excluded = lockbox4.score_missions(cat, MPRED)
    assert list(cells["cell_id"]) == ["m1", "m2"] and dict(excluded) == {"m3": "alignment.json does not pass",
                                                                         "m4": "profile 'P9' has no frozen prediction"}
    a, b = cells.iloc[0], cells.iloc[1]
    assert a["truth_J"] == pytest.approx(100.0) and a["ape"] == pytest.approx(0.0) and a["inside"]       # no sync / baseline samples
    assert b["truth_J"] == pytest.approx(120.0) and b["ape"] == pytest.approx(20 / 120) and not b["inside"]
    assert a["half_width_J"] == pytest.approx(8.0) and a["rel_half_width"] == pytest.approx(0.08)
    p = phases[phases["cell_id"] == "m2"].set_index("label")
    assert p.loc["mission:1:load", "truth_J"] == pytest.approx(24.0) and p.loc["mission:1:load", "err_pct"] == pytest.approx(100 * (20 / 24 - 1))
    assert p.loc["mission:2:infer", "kind"] == "infer" and not p.loc["mission:2:infer", "inside"]
    s = summ.set_index("group").loc["all"]
    assert s["n"] == 2 and s["mdape"] == pytest.approx((0 + 20 / 120) / 2) and s["maxape"] == pytest.approx(20 / 120)
    assert s["coverage"] == 0.5 and s["median_half_width"] == pytest.approx(0.08 * 100 / 100)
    assert s["hw_over_err"] == pytest.approx(s["median_half_width"] / s["median_abs_error"])
    assert set(summ["group"]) == {"all", "P2"}
    k = lockbox4.kind_table(phases).set_index("kind")
    assert set(k.index) == {"idle", "load", "infer"} and k.loc["load", "n"] == 2


def test_mission_summary_of_no_cells_is_empty():
    assert lockbox4.mission_summary(pd.DataFrame()).empty


def test_seen_unseen_table():
    rows = []
    for m, seen, ape, fl in (("a", True, 0.05, False), ("b", True, 0.15, False), ("c", False, 0.40, True), ("d", False, 0.10, False)):
        rows.append({"model": m, "candidate": "AUTO", "target": "energy_mJ", "seen_family": seen, "truth": 100.0,
                     "pred": 100.0 * (1 + ape), "inside": ape < 0.2, "flagged": fl})
    rows.append({"model": "a", "candidate": "M1Ridge", "target": "energy_mJ", "seen_family": True, "truth": 1.0, "pred": 9.0,
                 "inside": False, "flagged": False})
    t = lockbox4.seen_unseen_table(pd.DataFrame(rows)).set_index("group")
    assert t.loc["seen", "n"] == 2 and t.loc["seen", "maxape"] == pytest.approx(0.15) and t.loc["seen", "mdape"] == pytest.approx(0.10)
    assert t.loc["unseen", "mdape"] == pytest.approx(0.25) and t.loc["unseen", "n_flagged"] == 1 and not t.loc["unseen", "all_flagged"]
    assert t.loc["seen", "inside_90"] == 1.0 and t.loc["unseen", "inside_90"] == 0.5


# ------------------------------------------------------------------ gates

def _frames(mdape=0.069, seen_max=0.15, unseen=0.30, all_flagged=False, m_mdape=0.05, cov=0.9, hw=0.06, err=0.04):
    ma = pd.DataFrame([{"target": "energy_mJ", "candidate": "AUTO", "n": 6, "mdape": mdape, "mape": mdape, "maxape": 0.2,
                        "inside_90": 0.7, "width": 1.0}])
    su = pd.DataFrame([{"target": "energy_mJ", "group": "seen", "n": 3, "n_models": 3, "mdape": 0.05, "maxape": seen_max,
                        "inside_90": 1.0, "n_flagged": 0, "all_flagged": False},
                       {"target": "energy_mJ", "group": "unseen", "n": 3, "n_models": 3, "mdape": unseen, "maxape": 0.6,
                        "inside_90": 0.3, "n_flagged": 3 if all_flagged else 1, "all_flagged": all_flagged}])
    ms = pd.DataFrame([{"group": "all", "n": 9, "mdape": m_mdape, "maxape": 0.1, "coverage": cov, "median_half_width": hw,
                        "median_abs_error": err, "hw_over_err": hw / err}])
    return {"mode_a_summary": ma, "seen_unseen": su, "mission_summary": ms}


def _verdict(rows):
    return {r["gate"]: r["passed"] for r in rows}


def test_gates_all_pass_with_documentation_gates_marked():
    v = _verdict(lockbox4.gates(_frames(unseen=0.2)))
    assert v == {"G0": None, "G1": True, "G2": True, "G3": True, "G4": True, "G5": True, "G6": None}
    assert lockbox4.battery_ready(lockbox4.gates(_frames(unseen=0.2))) == (True, [])


@pytest.mark.parametrize("kw,gate", [({"mdape": 0.0801}, "G1"), ({"seen_max": 0.21}, "G2"), ({"m_mdape": 0.11}, "G3"),
                                     ({"cov": 0.77}, "G4"), ({"hw": 0.07, "err": 0.04}, "G4"), ({"unseen": 0.25}, "G5")])
def test_each_gate_fails_on_its_own_number(kw, gate):
    rows = lockbox4.gates(_frames(**kw))
    v = _verdict(rows)
    assert v[gate] is False
    failed = lockbox4.battery_ready(rows)[1]
    assert gate in failed and (gate != "G5" or failed == ["G5"] or kw.get("unseen") == 0.25)


def test_g5_passes_when_every_unseen_model_is_flagged():
    assert _verdict(lockbox4.gates(_frames(unseen=0.5, all_flagged=True)))["G5"] is True
    assert _verdict(lockbox4.gates(_frames(unseen=0.5, all_flagged=False)))["G5"] is False


def test_gate_boundaries_are_inclusive_where_stated():
    v = _verdict(lockbox4.gates(_frames(mdape=0.08, seen_max=0.20, m_mdape=0.10, cov=0.80, hw=0.06, err=0.04, unseen=0.1)))
    assert v["G1"] and v["G2"] and v["G3"] and v["G4"]                      # <= 8 %, <= 20 %, <= 10 %, >= 80 %, <= 1.5x
    assert not _verdict(lockbox4.gates(_frames(unseen=0.25)))["G5"]         # strictly below 25 %


def test_missing_frames_fail_their_gates():
    rows = lockbox4.gates({})
    assert _verdict(rows) == {"G0": None, "G1": False, "G2": False, "G3": False, "G4": False, "G5": False, "G6": None}
    assert all(r["value"] in ("documented", "missing") for r in rows)


def test_gates_with_the_lockbox3_numbers():
    p = settings.HERE / "reports" / "r4" / "lockbox3_mode_a_summary.csv"
    if not p.is_file():
        pytest.skip("lockbox 3 summary absent")
    f = _frames(unseen=0.2)
    f["mode_a_summary"] = pd.read_csv(p)                                    # AUTO energy MdAPE 6.9 %: G1 passes
    rows = lockbox4.gates(f)
    assert _verdict(rows)["G1"] is True and rows[1]["value"] == "6.9 %"


def test_cli_battery_ready(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(lockbox4, "OUT", tmp_path)
    assert cli.main(["battery-ready"]) == 1
    assert "lockbox4_mode_a_summary.csv" in capsys.readouterr().err
    f = _frames(unseen=0.2)
    for k, n in (("mode_a_summary", "lockbox4_mode_a_summary.csv"), ("seen_unseen", "lockbox4_seen_unseen.csv"),
                 ("mission_summary", "mission_summary.csv")):
        f[k].to_csv(tmp_path / n, index=False)
    assert cli.main(["battery-ready"]) == 0
    out = capsys.readouterr().out
    assert "BATTERY_READY: true" in out and "G0  documented" in out and "G6  documented" in out
    f = _frames(mdape=0.12, unseen=0.2)
    f["mode_a_summary"].to_csv(tmp_path / "lockbox4_mode_a_summary.csv", index=False)
    assert cli.main(["battery-ready"]) == 0
    assert "BATTERY_READY: false (failed: G1)" in capsys.readouterr().out


def test_explain_prints_required_capacity_sensitivity_and_peaks():
    res = lockbox4.predict_mission(PROFILE, _ctx(), _load_model(), IDLE, None, {"nov2026": 0.07})
    bat = mission.battery(res["board_J"], battery_Wh=5.0, hi_board_J=res["hi_J"] * 0.93, margin=0.25)
    pm = pd.DataFrame([{"family": "*", "kind": k, "r_p99_10ms": 1.1, "r_max_1ms": 1.5, "n_cells": 4} for k in ("infer", "load", "idle")])
    txt = lockbox4.explain(res, bat, mission.mission_peaks(res, pm), show_peaks=True)
    assert "required capacity" in txt and "margin 25 %" in txt and "board upper band" in txt
    for e in ("0.80", "0.90", "0.95"):
        assert f"conv_eff {e}" in txt
    assert "for this Pi 5 unit; converter efficiency and usable fraction are assumptions" in txt
    assert "peak " in txt and "5.1 V" in txt and "Monsoon-side" in txt
    assert "peaks: no peak model" in lockbox4.explain(res, bat, None, show_peaks=True)
    assert "peaks:" not in lockbox4.explain(res, bat)                                   # opt-in: old callers unchanged
    nb = lockbox4.explain({**res, "board_J": None, "harness_share": None}, mission.battery(res["E_J"], battery_Wh=5.0, hi_board_J=res["hi_J"]))
    assert "no harness share" in nb and "Monsoon upper band" in nb


def test_explain_always_says_for_this_pi_5_unit():
    """M5: every quote carries the label, with or without a battery block or a calibrated entry."""
    res = lockbox4.predict_mission({"name": "T", "rig": "nov2026", "cpu_mhz": 2400, "fan_mode": "full",
                                    "phases": [{"kind": "idle", "duration_s": 10}]}, _ctx(), _load_model(), IDLE)
    out = lockbox4.explain(res)
    assert out.count("for this Pi 5 unit") == 1 and "battery:" not in out


# ------------------------------------------------------------------ Task 6: generate phases in mission-predict (LM model + LM timings)

def _lm_json(tmp_path, monkeypatch, ok=True):
    """A fixture lm_model.json written by lm.write_lm_model from a synthetic table; lm.R7_LM_JSON points at it."""
    import lm
    from test_lm import _synthetic_table
    t = _synthetic_table()
    t["n_cells"] = 2
    t["role"] = np.where(t["quant"] == "bf16", "p4-bf16", "p4")
    d = tmp_path / "lmr7"
    d.mkdir()
    t.to_csv(d / "lm_table.csv", index=False)
    monkeypatch.setattr(lm, "R7_LM_JSON", d / "lm_model.json")
    lm.write_lm_model(d / "lm_table.csv", "L0", {"alpha": 1.0}, 0.2, {"P4-a": "met", "P4-b": "met", "P4-c": "met" if ok else "not met"}, "t")
    return lm.load_r7_lm()


def _lm_timing_dir(tmp_path, modes=("prefill", "decode"), mhz=2400, name="lmt"):
    from test_lm import _timing
    d = tmp_path / name
    d.mkdir()
    for m in modes:
        _timing(d, f"{m}.json", mode=m, mean=2.0 * 128 if m == "prefill" else 40.0, cpu_mhz_requested=mhz, arm_mhz_max=mhz)
    return d


GEN = {"kind": "generate", "model": "smollm2-135m", "quant": "fp32", "prompt_tokens": 128, "new_tokens": 32}


def _gen_profile(**kw):
    return {"name": "G", "rig": "nov2026", "cpu_mhz": 2400, "fan_mode": "full", "phases": [{"kind": "idle", "duration_s": 5}, {**GEN, **kw}]}


def _quote(prof, lm_model, tim_dir=None):
    """lockbox4.predict_mission as the CLI calls it: tier_ctx from tiers.quote_context."""
    import lm
    import tiers
    ctx = _ctx()
    timings = lm.load_lm_timing(tim_dir) if tim_dir else {}
    tc = tiers.quote_context({"ctx": ctx, "man": {}}, lm_model=lm_model, lm_timings=timings, cpu_mhz=prof["cpu_mhz"])
    return lockbox4.predict_mission(prof, ctx, _load_model(), IDLE, None, {"nov2026": 0.07}, lm=lm_model, tier_ctx=tc)


def test_generate_phase_quote_rules(tmp_path, monkeypatch):
    import tiers
    prof = _gen_profile()
    r = lockbox4.predict_mission(prof, _ctx(), _load_model(), IDLE, None, None)               # no LM files at all
    assert not r["complete"] and any("no LM training data" in f for f in r["flags"])
    m = _lm_json(tmp_path, monkeypatch)
    r = _quote(prof, m)                                                                       # LM data, no timing
    assert not r["complete"] and any(f.startswith("refused phase 1 (generate smollm2-135m): " + tiers.LLM_BLIND_REFUSE) for f in r["flags"])
    d = _lm_timing_dir(tmp_path)
    r = _quote(prof, m, d)                                                                    # complete record at the clock
    assert r["complete"] and r["phases"][1]["tier"] == "calibrated"
    assert any(f.startswith("LM timing scale uncalibrated") for f in r["flags"])
    pre, dec = m.predict("smollm2-135m", "fp32", 128, 2400), m.predict("smollm2-135m", "fp32", 128 + 16, 2400)
    exp = (128 * 2.0 * pre["prefill_P_W"] + 32 * 40.0 * dec["decode_P_W"]) / 1000.0           # _generate: time per token x predicted power
    assert r["phases"][1]["E_J"] == pytest.approx(exp, rel=1e-9)
    r = _quote(prof, m, _lm_timing_dir(tmp_path, mhz=1500, name="other"))                     # record at another clock
    assert not r["complete"] and any(tiers.LLM_BLIND_REFUSE in f for f in r["flags"])
    (tmp_path / "bad").mkdir()
    r = _quote(prof, _lm_json(tmp_path / "bad", monkeypatch, ok=False), d)                    # P4-c not met
    assert not r["complete"] and "calibrated LLM check not met (Phase 4)" in " ".join(r["flags"])
    r = _quote(_gen_profile(quant="bf16"), m, d)
    assert not r["complete"] and "LM precision bf16 is not a training precision" in " ".join(r["flags"])


def test_generate_phase_one_source_rule(tmp_path, monkeypatch):
    m = _lm_json(tmp_path, monkeypatch)
    for modes, word in ((("decode",), "prefill"), (("prefill",), "decode")):                  # incomplete record
        r = _quote(_gen_profile(), m, _lm_timing_dir(tmp_path, modes, name="inc_" + word))
        assert not r["complete"] and f"lacks {word} (both modes needed)" in " ".join(r["flags"])
    both = {"tokens_per_s": 25.0, "prefill_tokens_per_s": 500.0}
    for d in (None, _lm_timing_dir(tmp_path, name="full1")):                                  # both profile rates, with and without a record
        r = _quote(_gen_profile(**both), m, d)
        assert r["complete"] and "LM rates from the profile (no timing record used)" in r["flags"]
        assert not any(f.startswith("LM timing scale") for f in r["flags"])
        assert r["phases"][1]["E_J"] == pytest.approx(_quote(_gen_profile(**both), m)["phases"][1]["E_J"])
    for d in (None, _lm_timing_dir(tmp_path, name="full2")):                                  # one profile rate, with and without a record (the mix)
        r = _quote(_gen_profile(tokens_per_s=25.0), m, d)
        assert not r["complete"] and "needs both from one source" in " ".join(r["flags"])


def test_cli_mission_predict_lm_timing(bundle, tmp_path, monkeypatch, capsys):
    _lm_json(tmp_path, monkeypatch)
    prof = tmp_path / "gen.json"
    prof.write_text(json.dumps(_gen_profile()))
    assert cli.main(["mission-predict", str(prof)]) == 0
    assert "flag: refused phase 1 (generate smollm2-135m): blind LLM not confirmed" in capsys.readouterr().out
    assert cli.main(["mission-predict", str(prof), "--lm-timing", str(_lm_timing_dir(tmp_path))]) == 0
    assert "flag: LM timing scale uncalibrated" in capsys.readouterr().out
    assert cli.main(["mission-predict", str(prof), "--lm-timing", str(tmp_path / "missing")]) == 1
    assert "error:" in capsys.readouterr().err
    monkeypatch.setattr(__import__("lm"), "R7_LM_JSON", tmp_path / "none.json")              # no lm_model.json: no LM data
    assert cli.main(["mission-predict", str(prof)]) == 0
    assert "no LM training data" in capsys.readouterr().out


def test_real_lm_quote_is_near_the_measured_energy(real_v7, tmp_path):
    """Sanity (not an exit check): a timing record built from the real run_meta latencies of one cell, priced with the real
    lm_model.json, lands within 10 % of 128 x prefill_mJ + 32 x decode_mJ from lm_table.csv."""
    import lm
    from test_lm import _timing
    meta = json.loads((settings.data_root() / "v7" / "cells" / "r7lm_smollm2-135m_int8d_s128_2400_r00" / "run_meta.json").read_text())
    for mode, v in meta["latency_ms_per_mode"].items():
        _timing(tmp_path, f"{mode}.json", mode=mode, quant="int8-dynamic", seq=128, mean=float(v["mean"]),
                cpu_mhz_requested=2400, arm_mhz_max=2400)
    model = lm.load_r7_lm()
    r = _quote(_gen_profile(quant="int8-dynamic", new_tokens=32), model, tmp_path)
    tab = pd.read_csv(lm.R7_LM_JSON.parent / "lm_table.csv")
    row = tab[(tab["model"] == "smollm2-135m") & (tab["quant"] == "int8-dynamic") & (tab["seq"] == 128) & (tab["cpu_mhz"] == 2400)].iloc[0]
    ref = (128 * row["prefill_mJ_per_token"] + 32 * row["decode_mJ_per_token"]) / 1000.0
    print(f"real LM sanity: quoted {r['phases'][1]['E_J']:.3f} J vs table {ref:.3f} J")
    assert r["phases"][1]["tier"] == "calibrated" and r["phases"][1]["E_J"] == pytest.approx(ref, rel=0.10)


def test_cli_mission_predict_ondemand_generate_is_refused_not_a_crash(bundle, tmp_path, monkeypatch, capsys):
    """Fix 1: under --cpu-mhz ondemand a generate phase with both profile rates is refused with a reason (the LM model needs a pinned
    clock); the idle phase is still priced and the run exits 0."""
    _lm_json(tmp_path, monkeypatch)
    monkeypatch.setattr(lockbox4, "idle_for", lambda *a, **k: mission.Idle(4.0, 3.9, 4.1))   # the synthetic idle table has no ondemand row
    src = {"name": "O", "phases": [{"kind": "idle", "duration_s": 5},
                                   {**GEN, "tokens_per_s": 25.0, "prefill_tokens_per_s": 500.0}]}
    p = tmp_path / "o.json"
    p.write_text(json.dumps(src))
    assert cli.main(["mission-predict", str(p), "--cpu-mhz", "ondemand", "--lm-timing", str(_lm_timing_dir(tmp_path))]) == 0
    out = capsys.readouterr().out
    assert "flag: refused phase 1 (generate smollm2-135m): a generate phase needs a pinned cpu_mhz" in out
    assert "total 20.00 J" in out and "LOWER BOUND" in out and not any(l.startswith("flag: LM") for l in out.splitlines())


# ------------------------------------------------------------------ Task 7: tier_of in every quote

def _tier_quote(prof, timings=None):
    import tiers
    ctx = _ctx()
    tc = tiers.quote_context({"ctx": ctx, "man": {}}, timings=timings, cpu_mhz=prof["cpu_mhz"])
    return lockbox4.predict_mission(prof, ctx, _load_model(), IDLE, None, {"nov2026": 0.07}, tier_ctx=tc)


def _inf(m, **kw):
    return {"kind": "infer", "model": m, "imgsz": 224, "n_images": 4, **kw}


def test_predict_mission_records_a_tier_per_model_phase_and_refuses_batch_and_precision():
    prof = {**PROFILE, "phases": [{"kind": "idle", "duration_s": 5}, _inf("shufv2x05"), _inf("googlenet"),
                                  _inf("shufv2x05", batch=2), _inf("shufv2x05", quant="fp16")]}
    r = _tier_quote(prof, timings={("googlenet", 224, "fp32"): object()})
    t = r["tiers"]
    assert sorted(t) == [1, 2, 3, 4]                                              # model phases only
    assert t[1]["tier"] == "blind-supported" and t[1]["unchecked"] == ("op-class coverage",)
    assert t[2]["tier"] == "calibrated" and t[2]["reason"] == "valid timing record"
    assert t[3]["tier"] == "refuse" and "batch 2" in t[3]["reason"]
    assert t[4]["tier"] == "refuse" and "precision fp16" in t[4]["reason"]           # already in `refuse`: keeps its reason
    assert not r["complete"] and r["phases"][3]["E_J"] is None and r["phases"][3]["reason"] == t[3]["reason"]
    assert any(f.startswith("refused phase 3 (infer shufv2x05): refuse rule batch") for f in r["flags"])
    assert "tiers" not in lockbox4.predict_mission(PROFILE, _ctx(), _load_model(), IDLE, None, None)      # no tier_ctx: unchanged


def test_predict_mission_unseen_family_is_wide():
    r = _tier_quote({**PROFILE, "phases": [_inf("googlenet")]})
    assert r["tiers"][0]["tier"] == "wide" and r["complete"]                       # a label only: still priced, band unchanged


def test_explain_prints_quote_tier_column_and_the_tiers_block():
    prof = {**PROFILE, "phases": [_inf("shufv2x05"), _inf("googlenet"), _inf("shufv2x05", batch=2)]}
    out = lockbox4.explain(_tier_quote(prof, timings={("googlenet", 224, "fp32"): object()}))
    assert "quote_tier" in out and "tiers (support tier" in out
    block = out.split("tiers (support tier")[1].split("\n\n")[0]
    assert "blind-supported: blind-supported (op-class coverage unchecked: no op graph) [unchecked: op-class coverage] (phases 0)" in block
    assert "calibrated: valid timing record (phases 1)" in block and "refuse: refuse rule batch: batch 2" in block
    per_image = out.split("per image:")[1].split("tiers (support")[0]
    assert per_image.count("calibrated") == 1 and "blind-supported" in per_image
    assert "tiers (" not in lockbox4.explain(lockbox4.predict_mission(PROFILE, _ctx(), _load_model(), IDLE, None, None))   # old callers


def test_cli_mission_predict_prints_the_generate_phase_tier(bundle, tmp_path, monkeypatch, capsys):
    """Moved from Task 6 (S7): `explain` shows a calibrated generate phase's tier in the phase list, a refused one's tier with its reason."""
    _lm_json(tmp_path, monkeypatch)
    prof = tmp_path / "gen.json"
    prof.write_text(json.dumps(_gen_profile()))
    assert cli.main(["mission-predict", str(prof), "--lm-timing", str(_lm_timing_dir(tmp_path))]) == 0
    out = capsys.readouterr().out
    row = next(ln for ln in out.split("per image:")[0].splitlines() if ln.split()[:2] == ["1", "generate"])
    assert row.split()[-1] == "calibrated" and "calibrated: valid LM timing record (phases 1)" in out
    assert cli.main(["mission-predict", str(prof)]) == 0
    out = capsys.readouterr().out
    row = next(ln for ln in out.split("per image:")[0].splitlines() if ln.split()[:2] == ["1", "generate"])
    assert row.split()[-1] == "refuse" and "refuse: blind LLM not confirmed (LLM holdout pending) (phases 1)" in out


# ------------------------------------------------------------------ final fix round: M7, M11

def test_cli_mission_predict_does_not_load_the_lm_for_a_vision_only_profile(bundle, tmp_path, monkeypatch, capsys):
    """M7: the R7 LM (lm_table.csv, a refit check) is loaded only when the profile has a generate phase."""
    import lm
    calls = []
    real = lm.load_r7_lm
    monkeypatch.setattr(lm, "load_r7_lm", lambda *a, **k: calls.append(1) or real(*a, **k))
    vis = tmp_path / "vis.json"
    vis.write_text(json.dumps({"name": "V", "rig": "nov2026", "cpu_mhz": 2400, "fan_mode": "full", "phases": [
        {"kind": "idle", "duration_s": 10}, {"kind": "infer", "model": "shufv2x05", "imgsz": 224, "n_images": 4}]}))
    assert cli.main(["mission-predict", str(vis)]) == 0 and calls == []
    capsys.readouterr()
    _lm_json(tmp_path, monkeypatch)                      # (its own load_r7_lm call is not the CLI's)
    calls.clear()
    gen = tmp_path / "gen.json"
    gen.write_text(json.dumps(_gen_profile()))
    assert cli.main(["mission-predict", str(gen)]) == 0 and calls == [1]


def test_cli_lm_timing_is_repeatable_like_timing(bundle, tmp_path, monkeypatch, capsys):
    """M11: `--lm-timing` appends (a prefill-only and a decode-only folder pair into one complete record) and may stand before the profile."""
    _lm_json(tmp_path, monkeypatch)
    pre, dec = _lm_timing_dir(tmp_path, ("prefill",), name="pre"), _lm_timing_dir(tmp_path, ("decode",), name="dec")
    prof = tmp_path / "gen.json"
    prof.write_text(json.dumps(_gen_profile()))
    assert cli.main(["mission-predict", str(prof), "--lm-timing", str(pre), "--lm-timing", str(dec)]) == 0
    assert "flag: LM timing scale uncalibrated" in capsys.readouterr().out
    assert cli.main(["mission-predict", "--lm-timing", str(pre), "--lm-timing", str(dec), str(prof)]) == 0
    assert "flag: LM timing scale uncalibrated" in capsys.readouterr().out
    assert cli.main(["mission-predict", str(prof), "--lm-timing", str(pre)]) == 0                 # one folder alone is incomplete
    assert "lacks decode" in capsys.readouterr().out


# ------------------------------------------------------------------ Task 8b: mission-predict --bundle {r6,r7}

Q1_LINE = "total 2398.99 J (0.6664 Wh), 90 % band 2208.20 - 2696.69 J, duration 422.1 s"


def test_mission_predict_default_bundle_is_r6_byte_for_byte(monkeypatch, capsys):
    import lockbox5
    real = lockbox5.OUT / "lockbox5_frozen.json"
    if not real.is_file():
        pytest.skip("the frozen R6 bundle is not present")
    monkeypatch.setattr(lockbox5, "MANIFEST", real)                      # the autouse fixture hides it
    q1 = REPO / "host" / "missions" / "Q1.json"
    assert cli.main(["mission-predict", str(q1), "--cpu-mhz", "2400"]) == 0
    assert Q1_LINE in capsys.readouterr().out.splitlines()
    assert cli.main(["mission-predict", str(q1), "--cpu-mhz", "2400", "--bundle", "r6"]) == 0
    assert Q1_LINE in capsys.readouterr().out.splitlines()
    assert cli.main(["mission-predict", str(q1), "--cpu-mhz", "2400", "--quant", "fp32"]) == 1       # R7-only options on the R6 path
    assert "--bundle r7" in capsys.readouterr().err


def test_mission_predict_r7_without_a_manifest_exits_1(tmp_path, monkeypatch, capsys):
    import r7freeze
    monkeypatch.setattr(r7freeze, "MANIFEST", tmp_path / "nope.json")
    p = tmp_path / "prof.json"
    p.write_text(json.dumps(PROFILE))
    assert cli.main(["mission-predict", str(p), "--bundle", "r7"]) == 1
    assert "R7 bundle not frozen: run lockbox6.py freeze" in capsys.readouterr().err


def _r7_frozen(tmp_path, monkeypatch, **status):
    from test_r7freeze import _freeze_to, synth_bundle
    return _freeze_to(tmp_path, monkeypatch, synth_bundle(**status))


R7_PROFILE = {"name": "T", "rig": "nov2026", "cpu_mhz": 2400, "fan_mode": "full", "phases": [
    {"kind": "idle", "duration_s": 10}, {"kind": "swap", "model": "shufv2x05", "imgsz": 224},
    {"kind": "infer", "model": "shufv2x05", "imgsz": 224, "n_images": 10, "gap_s": 0.5}]}


def test_mission_predict_r7_prints_the_quote_with_tiers_and_battery(tmp_path, monkeypatch, capsys):
    _r7_frozen(tmp_path, monkeypatch)
    p = tmp_path / "prof.json"
    p.write_text(json.dumps(R7_PROFILE))
    assert cli.main(["mission-predict", str(p), "--bundle", "r7", "--battery-wh", "5"]) == 0
    out = capsys.readouterr().out
    assert "phases (J, 90 % band)" in out and "tiers (support tier of each quoted phase" in out and "blind-supported" in out
    assert "peaks: no peak model" in out and "battery: draws" in out and "board energy" in out
    import r7freeze
    from test_r7freeze import synth_bundle
    ref = r7freeze.predict_mission(R7_PROFILE, synth_bundle())
    assert f"total {ref['E_J']:.2f} J" in out
    pk = tmp_path / "peaks.csv"
    pk.write_text("x")
    assert cli.main(["mission-predict", str(p), "--bundle", "r7", "--peaks", str(pk)]) == 1       # an explicit bad peak model is an error
    assert "peak model" in capsys.readouterr().err


def test_mission_predict_r7_timing_quants_follow_the_rules(tmp_path, monkeypatch, capsys):
    _r7_frozen(tmp_path, monkeypatch, P3_a="not met")
    p = tmp_path / "prof.json"
    p.write_text(json.dumps(R7_PROFILE))
    t = tmp_path / "t"
    t.mkdir()
    for q, mean in (("fp32", 80.0), ("int8-static", 50.0)):
        (t / f"{q}.json").write_text(json.dumps({"schema": "r7-timing-1", "model": "shufv2x05.pt", "task": "image", "imgsz": 224, "quant": q,
                                                 "threads": 4, "batch": 1, "cpu_mhz_requested": 2400, "arm_mhz_max": 2400, "refused": False,
                                                 "latency_ms_per_image": {"mean": mean, "median": mean, "n": 5},
                                                 "started_utc": "2026-12-04T10:00:00+00:00"}))
    assert cli.main(["mission-predict", str(p), "--bundle", "r7", "--timing", str(t)]) == 0
    cap = capsys.readouterr()
    assert "quant int8-static timings are not used yet (fp32 only)" in cap.err                       # int8 disabled by the frozen rules
    assert "calibrated" in cap.out and "80.0" in cap.out


def test_mission_predict_r7_lm_timing_is_calibrated_with_the_frozen_file(tmp_path, monkeypatch, capsys):
    from test_r7freeze import _lm_cal_file, synth_bundle
    _lm_json(tmp_path, monkeypatch)
    calp = _lm_cal_file(tmp_path)
    import lm
    b = {**synth_bundle(), "calibration": {"image": {"scale": 1.0, "offset_ms": 0.0, "rel": 0.03, "transfer_rel": None, "sha256": "abc", "flags": []},
                                           "lm": {"path": str(calp), "sha256": lm.load_lm_timing_calibration(calp)["sha256"]}}}
    from test_r7freeze import _freeze_to
    _freeze_to(tmp_path, monkeypatch, b)
    prof = tmp_path / "gen.json"
    prof.write_text(json.dumps(_gen_profile()))
    td = _lm_timing_dir(tmp_path)
    assert cli.main(["mission-predict", str(prof), "--bundle", "r7"]) == 0                               # no timing: refused (Ruling 33)
    assert "blind LLM not confirmed" in capsys.readouterr().out
    assert cli.main(["mission-predict", str(prof), "--bundle", "r7", "--lm-timing", str(td)]) == 0
    out = capsys.readouterr().out
    assert "LM timing calibrated (" in out and "uncalibrated" not in out
    assert cli.main(["mission-predict", str(prof), "--bundle", "r7", "--lm-timing", str(td), "--lm-calibration", str(tmp_path / "no.json")]) == 1
    assert "unreadable or invalid" in capsys.readouterr().err                                            # missing file: an error, not raw timings
    (tmp_path / "other").mkdir()
    other = _lm_cal_file(tmp_path / "other", 1.5)                                                         # a valid file that is not the frozen one
    assert cli.main(["mission-predict", str(prof), "--bundle", "r7", "--lm-timing", str(td), "--lm-calibration", str(other)]) == 1
    assert "differs from the frozen" in capsys.readouterr().err
    calp.write_text(calp.read_text().replace("2.0", "2.5"))                                               # the frozen file itself changed
    assert cli.main(["mission-predict", str(prof), "--bundle", "r7", "--lm-timing", str(td)]) == 1
    assert "changed since the freeze" in capsys.readouterr().err


def test_mission_predict_r7_quant_reaches_the_generate_phase_of_a_run_time_profile(tmp_path, monkeypatch, capsys):
    _lm_json(tmp_path, monkeypatch)
    _r7_frozen(tmp_path, monkeypatch)
    rt = {"name": "G", "phases": [{"kind": "idle", "duration_s": 5},
                                  {"kind": "generate", "model": "hf-config:smollm2-135m", "prompt_tokens": 128, "new_tokens": 32, "requests": 1}]}
    p = tmp_path / "rt.json"
    p.write_text(json.dumps(rt))
    assert mission.as_analytics_profile(rt, 2400, quant="int8-dynamic")["phases"][1]["quant"] == "int8-dynamic"
    assert "quant" not in mission.as_analytics_profile(rt, 2400)["phases"][1]
    assert cli.main(["mission-predict", str(p), "--cpu-mhz", "2400", "--bundle", "r7", "--quant", "bf16"]) == 0     # bf16 is not a gated LM quant
    assert "LM precision bf16 is not a training precision" in capsys.readouterr().out
    assert cli.main(["mission-predict", str(p), "--cpu-mhz", "2400", "--bundle", "r7", "--quant", "int8-dynamic"]) == 0
    assert "blind LLM not confirmed" in capsys.readouterr().out                                                     # a gated quant gets as far as the blind rule


def test_mission_predict_r7_fan_auto_exits_0_with_the_refusal(tmp_path, monkeypatch, capsys):
    """Ruling 98: the R7 bundle refuses fan auto / off phases (tier refuse, a reason), it does not error."""
    _r7_frozen(tmp_path, monkeypatch)
    p = tmp_path / "prof.json"
    p.write_text(json.dumps({**R7_PROFILE, "fan_mode": "auto"}))
    assert cli.main(["mission-predict", str(p), "--bundle", "r7", "--fan", "auto"]) == 0
    out = capsys.readouterr().out
    assert "fan auto/off not supported in the R7 bundle" in out and "Ruling 80" in out and "refuse" in out
    p.write_text(json.dumps(R7_PROFILE))
    assert cli.main(["mission-predict", str(p), "--bundle", "r7", "--fan", "full"]) == 0
    assert "fan auto/off not supported" not in capsys.readouterr().out
