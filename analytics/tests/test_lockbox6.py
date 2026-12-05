"""R7 Phase 7 Task 10: `lockbox6.py freeze`. Refusals, the row-status table of the plan row by row under the four P3-a x P3-b rule
combinations, the output files, manifest and PROTOCOL append (into a tmp copy), strict `r7freeze.load_bundle` on the written manifest, the
CLI. The fits, the mission-side builders and the peak model are monkeypatched (no real freeze runs); the frozen table, descriptor, static
table, op graphs, timing files, peripheral table and exit rules are the real ones, so the tiers are the tiers of the real inputs."""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import calibrated
import data
import derive
import lockbox as lb
import lockbox4
import lockbox6
import mission
import mode_a
import mode_a_models as mm
import r7
import r7freeze
import runlog
import settings
import tiers
from test_r7freeze import IDLE7, R6IDLE, _Lin, _Pwr, _lm_models, exits

REAL_ROOT = settings.data_root()
STATUS = {"met": {}, "a_not": {"P3_a": "not met"}, "b_not": {"P3_b": "not met"}, "both_not": {"P3_a": "not met", "P3_b": "not met"}}
SEALED = "ab" * 32
P7_2 = [{"holdout": "lockbox6", "timing_end": "2026-12-04T21:00:00", "monsoon_start": "2026-12-05T01:00:00", "monsoon_end": "2026-12-05T06:00:00"},
        {"holdout": "mission3", "timing_end": "2026-12-04T21:00:00", "monsoon_start": "2026-12-05T08:00:00", "monsoon_end": "2026-12-05T20:00:00"},
        {"holdout": "lmhold", "timing_end": "2026-12-05T01:00:00", "monsoon_start": "2026-12-05T02:00:00", "monsoon_end": "2026-12-05T03:00:00"},
        {"holdout": "lmgen", "timing_end": "2026-12-01T01:00:00", "monsoon_start": "2026-12-05T04:00:00", "monsoon_end": "2026-12-05T05:00:00"}]
AMEND = {"date": "2026-12-08", "sealed_sha": SEALED, "timing_day": {"start": "2026-12-04T15:00:00", "end": "2026-12-04T21:00:00"},
         "cross_day": {"d1": "2026-12-02", "d2": "2026-12-04"}, "p7_2": P7_2}
PROTO0 = "# Protocol\n\n- **2026-12-02, R7 (draft amendment)**. The last bullet.\n"


# ------------------------------------------------------------------ the real inputs, read once

@pytest.fixture(scope="module")
def world():
    """(catalogue, derive rows, frozen table, descriptor, frozen static table, trained op classes) of the real data; skipped without it."""
    if not (REAL_ROOT / "v7" / "cells").is_dir() or not (REAL_ROOT / "lockbox5" / "cells").is_dir():
        pytest.skip("real v7 / lockbox5 datasets not present")
    cat = data.catalogue()
    der = derive.derive_all(cat, cache=True)
    t, desc = r7freeze.build_frozen_table((cat, der))
    classes = r7freeze.trained_op_classes(REAL_ROOT / "r7" / "timing" / "r6ops_d1")
    return cat, der, t, desc, r7freeze.frozen_static_features(cat), classes, r7freeze.op_graph_dirs()


def fake_fit(t, desc_train, desc_new, seed, n_jobs):
    """A stand-in for `_fit_all`: AUTO_R6 guards over the table's layer-table macs range (as `mode_a.fit_candidates` builds them)."""
    lo, hi = float(t["macs"].min()), float(t["macs"].max())
    out = {}
    for regime, k in ((lockbox6.REGIME, 100.0), (lockbox6.SEEN_REGIME, 40.0)):
        for tg, kk in (("energy_mJ", k), ("latency_ms", 0.6 * k)):
            ph = {"model": _Lin(1.5 * kk), "qcf": 0.3}
            out[(regime, tg)] = {mode_a.AUTO_R6: {"model": mm.ExtrapolationGuard(_Lin(kk), ph["model"], lo, hi), "qcf": 0.10, "qcf_physics": 0.30},
                                 "M4Physics": ph}
    out[(lockbox6.REGIME, "mean_P_W")] = {"M4Physics": {"model": _Pwr(), "qcf": 0.05}}
    return out


@pytest.fixture
def env(world, tmp_path, monkeypatch):
    """A tmp data root and output folder, the real world and real inputs, every fit / builder replaced; returns a `run(**status)` freeze."""
    cat, der, t, desc, st, classes, dirs = world
    monkeypatch.setenv("ANALYTICS_DATA", str(tmp_path / "root"))
    (tmp_path / "root").mkdir()
    proto = tmp_path / "PROTOCOL.md"
    proto.write_text(PROTO0)
    ld, sw = _lm_models()
    monkeypatch.setattr(lockbox6, "PROTOCOL_MD", proto)
    monkeypatch.setattr(lockbox6, "_load_world", lambda: (cat, der, t, desc, st))
    monkeypatch.setattr(lockbox6, "_qc_ok", lambda c, d: set())
    monkeypatch.setattr(lockbox6, "_threshold", lambda: 1e9)
    monkeypatch.setattr(lockbox6, "_fit_all", fake_fit)
    monkeypatch.setattr(lockbox6, "_composers", lambda *a: {
        "idle": IDLE7, "load_model": ld, "swap_model": sw, "idle_model": mission.IdleModel({"2400": (0.9, 30.0)}, (0.9, 30.0), 0.1, {"2400": 5}),
        "offsets": {}, "share": {"nov2026": 0.07}, "swap_cells": [], "swap_rows": 0, "idle_describe": "stub"})
    monkeypatch.setattr(lockbox6, "_peak_model", lambda c, p: pd.read_csv(r7.OUT / "peak_model.csv"))
    monkeypatch.setattr(lockbox6, "_r6_idle", lambda m=None: R6IDLE)
    monkeypatch.setattr(r7freeze, "trained_op_classes", lambda d: classes)
    monkeypatch.setattr(r7freeze, "op_graph_dirs", lambda: dirs)
    monkeypatch.setattr(lockbox6, "R6OPS_DIR", lambda: tmp_path)
    monkeypatch.setattr(lockbox6, "TIMING_IMAGES", lambda: REAL_ROOT / "r7" / "timing" / "p7_d2" / "images")
    monkeypatch.setattr(lockbox6, "TIMING_MISSIONS", lambda: REAL_ROOT / "r7" / "timing" / "p7_d2" / "missions")
    cal = tmp_path / "timing_calibration_p7.json"
    cal.write_text(json.dumps({"scale": 1.02, "offset_ms": 0.5, "rel": 0.04}))
    lmcal = tmp_path / "lm_timing_calibration.json"
    mode = {"scale": 1.0, "offset_ms": 0.0, "rel": 0.1, "n": 30}
    lmcal.write_text(json.dumps({"schema": __import__("lm").LM_CAL_SCHEMA, "modes": {"prefill": mode, "decode": mode}}))
    monkeypatch.setattr(lockbox6, "CALIBRATION", cal)
    monkeypatch.setattr(lockbox6, "LM_CALIBRATION", lmcal)
    monkeypatch.setattr(lockbox6, "HOLDOUT_CHANGES", tmp_path / "holdout_changes.md")
    monkeypatch.setattr(lockbox6, "PERIPHERAL_CSV", r7.OUT / "peripheral_power.csv")
    log = []
    monkeypatch.setattr(runlog, "append", lambda rec, path=None: log.append(rec) or rec)

    def run(status=None, **kw):
        ex = tmp_path / "exit_checks.csv"
        exits(**(status or {})).to_csv(ex, index=False)
        monkeypatch.setattr(r7freeze, "EXIT_CHECKS", ex)
        return lockbox6.freeze(7, out=tmp_path / "frozen", amendment=kw.pop("amendment", dict(AMEND)), **kw)
    run.tmp, run.proto, run.log, run.root = tmp_path, proto, log, tmp_path / "root"
    return run


# ------------------------------------------------------------------ refusals

def test_freeze_refuses_when_holdout_cells_exist(env):
    for src in ("lockbox6", "mission3"):
        (env.root / src / "cells" / "c1").mkdir(parents=True)
        assert lockbox6.cells_exist()
        with pytest.raises(lb.LockboxError, match="sealed"):
            env()
        shutil.rmtree(env.root / src)
    assert not lockbox6.cells_exist() and not lockbox6.cells_exist(("lockbox6",))


@pytest.mark.parametrize("name", ["pred", "mission", "manifest"])
def test_freeze_refuses_when_a_frozen_output_exists(env, name):
    d = env.tmp / "frozen"
    d.mkdir()
    (d / lockbox6.FILES[name]).write_text("x\n")
    with pytest.raises(lb.LockboxError, match="exists"):
        env()


def test_freeze_refuses_a_missing_input(env, monkeypatch):
    for attr, what in (("PERIPHERAL_CSV", "peripheral_power.csv"), ("CALIBRATION", "timing calibration"), ("LM_CALIBRATION", "LM timing calibration")):
        with monkeypatch.context() as m:
            m.setattr(lockbox6, attr, env.tmp / "nope")
            with pytest.raises(lb.LockboxError, match=f"{what}.*missing"):
                env()
    with monkeypatch.context() as m:           # exit_checks.csv missing (the freeze never defaults)
        m.setattr(r7freeze, "EXIT_CHECKS", env.tmp / "gone.csv")
        with pytest.raises(lb.LockboxError, match="exit_checks.csv.*missing"):
            lockbox6.freeze(7, out=env.tmp / "frozen", amendment=dict(AMEND))


def test_freeze_refuses_a_missing_timing_folder_and_an_unlisted_missing_timing_file(env, tmp_path):
    with pytest.raises(lb.LockboxError, match="does not exist"):
        env(timing_images=tmp_path / "nope")
    d = tmp_path / "img"
    shutil.copytree(REAL_ROOT / "r7" / "timing" / "p7_d2" / "images", d)
    (d / "vgg16_224_cpu1500_fp32_t4_b1.json").unlink()
    with pytest.raises(lb.LockboxError, match="L11.*does not list"):
        env(timing_images=d)


def test_a_listed_configuration_without_a_timing_file_has_no_timed_row(env, tmp_path):
    d = tmp_path / "img"
    shutil.copytree(REAL_ROOT / "r7" / "timing" / "p7_d2" / "images", d)
    (d / "vgg16_224_cpu1500_fp32_t4_b1.json").unlink()
    (tmp_path / "holdout_changes.md").write_text("# changes\n\n- no timing file for L11 (Task 14: throttled twice)\n")
    p = env(timing_images=d)["pred"]
    assert set(p[p["id"] == "L11"]["request"]) == {"spec"} and set(p[p["id"] == "L01"]["request"]) == {"spec", "timed"}
    assert "no timing file for L11" in json.loads((tmp_path / "frozen" / "lockbox6_frozen.json").read_text())["holdout_changes"]["lines"][0]


def test_freeze_refuses_without_the_sealed_sha_or_with_the_placeholder(tmp_path):
    for bad in (None, "", r7freeze.SEALED_PLACEHOLDER, "xyz", "AB" * 32):
        d = {k: v for k, v in AMEND.items() if k != "sealed_sha"}
        if bad is not None:
            d["sealed_sha"] = bad
        p = tmp_path / "a.json"
        p.write_text(json.dumps(d))
        with pytest.raises(lb.LockboxError, match="sealed"):
            lockbox6.amendment_input(p)


def test_amendment_input_flag_overrides_and_requires_every_key(tmp_path):
    p = tmp_path / "a.json"
    p.write_text(json.dumps({k: v for k, v in AMEND.items() if k != "sealed_sha"}))
    assert lockbox6.amendment_input(p, SEALED)["sealed_sha"] == SEALED
    p.write_text(json.dumps({"sealed_sha": SEALED}))
    with pytest.raises(lb.LockboxError, match="lacks"):
        lockbox6.amendment_input(p)
    with pytest.raises(lb.LockboxError, match="does not exist"):
        lockbox6.amendment_input(tmp_path / "gone.json")
    with pytest.raises(lb.LockboxError, match="no row for"):
        lockbox6.p7_2_statuses({**AMEND, "p7_2": P7_2[:2]})


def test_freeze_refuses_when_protocol_already_has_the_amendment(env):
    env.proto.write_text(PROTO0 + "- **2026-12-08, R7 final form (Phase 7; x**\n")
    with pytest.raises(lb.LockboxError, match="already holds"):
        env()
    assert not (env.tmp / "frozen" / "lockbox6_predictions.csv").exists()


def test_freeze_validates_the_sealed_sha_of_a_dict_amendment(env):
    for bad in ("", r7freeze.SEALED_PLACEHOLDER, "zz", "AB" * 32):
        with pytest.raises(lb.LockboxError, match="sealed"):
            env(amendment={**AMEND, "sealed_sha": bad})
    with pytest.raises(lb.LockboxError, match="sealed"):
        env(amendment={k: v for k, v in AMEND.items() if k != "sealed_sha"})
    assert not (env.tmp / "frozen").exists()


@pytest.mark.parametrize("seam", ["predict_missions", "predict_lockbox", "predict_peaks", "input_records"])
def test_a_failure_in_the_prediction_step_leaves_nothing_written(env, monkeypatch, seam):
    def boom(*a, **k):
        raise lb.LockboxError(f"{seam} refused")
    monkeypatch.setattr(lockbox6, seam, boom)
    with pytest.raises(lb.LockboxError, match="refused"):
        env()
    assert not (env.tmp / "frozen").exists() and list(env.root.rglob("*.pkl")) == [] and env.proto.read_text() == PROTO0 and env.log == []


def test_prepare_freeze_writes_nothing_and_write_freeze_does_everything(env):
    prep = lockbox6.prepare_freeze(7, amendment=dict(AMEND), out=env.tmp / "frozen")
    assert not (env.tmp / "frozen").exists() and list(env.root.rglob("*.pkl")) == [] and env.proto.read_text() == PROTO0
    res = lockbox6.write_freeze(prep)
    assert (env.tmp / "frozen" / "lockbox6_frozen.json").is_file() and res["pred"] is prep["pred"] and "R7 final form (Phase 7" in env.proto.read_text()


def test_dry_run_writes_only_under_the_out_root(env, monkeypatch, tmp_path):
    real_out, real_proto = tmp_path / "real_frozen", env.proto
    monkeypatch.setattr(lockbox6, "OUT", real_out)
    a = tmp_path / "amend.json"
    a.write_text(json.dumps(AMEND))
    exits().to_csv(env.tmp / "exit_checks.csv", index=False)
    monkeypatch.setattr(r7freeze, "EXIT_CHECKS", env.tmp / "exit_checks.csv")
    dry = tmp_path / "dry"
    assert lockbox6.main(["freeze", "--n-jobs", "1", "--out-root", str(dry), "--amendment-input", str(a)]) == 0
    assert not real_out.exists() and real_proto.read_text() == PROTO0 and list(env.root.rglob("*.pkl")) == [] and env.log == []
    names = {p.name for p in dry.iterdir()}
    assert set(lockbox6.FILES.values()) <= names and "models" in names
    man = json.loads((dry / "lockbox6_frozen.json").read_text())
    assert all(str(dry) in man[k]["path"] for k in ("power", "bundle", "load_model", "peak_model")) and man["dry_run"] is True
    r7freeze.load_bundle(dry / "lockbox6_frozen.json")
    assert lockbox6.main(["freeze", "--out-root", str(dry), "--amendment-input", str(a)]) == 1          # a second dry run into the same folder refuses


def test_leak_and_family_checks(monkeypatch):
    t = pd.DataFrame({"base_model": ["resnet18", "regnetx400", "mbv2", "yolov8n", "swint", "vitb16", "maxvitt"], "imgsz": [224] * 7,
                      "precision": ["fp32"] * 7})
    seen = lockbox6.check_leaks_and_families(t)
    assert [seen[f"L{i:02d}"] for i in (1, 2, 3, 5, 15, 17, 18)] == [True] * 7 and not any(seen[f"L{i:02d}"] for i in range(9, 15))
    with pytest.raises(lb.LockboxError, match="in the frozen training table"):
        lockbox6.check_leaks_and_families(pd.concat([t, pd.DataFrame({"base_model": ["alexnet"], "imgsz": [224], "precision": ["fp32"]})]))
    leak = pd.concat([t, pd.DataFrame({"base_model": ["resnet50"], "imgsz": [288], "precision": ["fp32"]})])
    with pytest.raises(lb.LockboxError, match="L06 resnet50@288"):
        lockbox6.check_leaks_and_families(leak)
    with pytest.raises(lb.LockboxError, match="family labels differ"):           # no swin in training: L15, L16, L20 would be unseen
        lockbox6.check_leaks_and_families(t[t["base_model"] != "swint"])
    monkeypatch.setattr(r7freeze, "SEEN_FAMILY_PREREG", {**r7freeze.SEEN_FAMILY_PREREG, "L11": True})           # a changed pre-registration disagrees
    with pytest.raises(lb.LockboxError, match="family labels differ"):
        lockbox6.check_leaks_and_families(t)


def test_a_substitute_does_not_mask_a_wrong_primary_label(monkeypatch):
    t = pd.DataFrame({"base_model": ["resnet18", "regnetx400", "mbv2", "yolov8n", "swint", "vitb16", "maxvitt"], "imgsz": [224] * 7,
                      "precision": ["fp32"] * 7})
    fam = mm.family_of
    monkeypatch.setattr(lockbox6.mm, "family_of", lambda m: "other" if m == "resnext101" else fam(m))     # only the primary L07 is unseen
    with pytest.raises(lb.LockboxError, match="L07"):
        lockbox6.check_leaks_and_families(t)


def test_real_leak_and_family_checks_pass_on_the_real_table(world):
    t = world[2]
    seen = lockbox6.check_leaks_and_families(t)
    assert len(seen) == 20 and all(seen[k] == v for k, v in r7freeze.SEEN_FAMILY_PREREG.items())


def test_lm_train_stems_equal_the_json_stems_and_a_difference_refuses(tmp_path, monkeypatch):
    assert lockbox6.lm_train_stems() == tuple(sorted(r7freeze.LM_TRAIN_STEMS))
    lockbox6.check_lm_stems()
    monkeypatch.setattr(r7freeze, "LM_TRAIN_STEMS", r7freeze.LM_TRAIN_STEMS[:-1])
    with pytest.raises(lb.LockboxError, match="differ from lm_model.json"):
        lockbox6.check_lm_stems()


def test_op_graph_assertion_names_the_missing_graph(world, tmp_path):
    ctx = r7freeze.R7Ctx({}, {}, [], pd.DataFrame(), 1.0, (0, 1), {}, (None, 0.0), op_graph_dirs=(tmp_path,))
    with pytest.raises(lb.LockboxError, match="no op graph for .*alexnet_224"):
        lockbox6.check_op_graphs(ctx, {("alexnet", 224)})
    (tmp_path / "alexnet_224.csv").write_text("x\n")
    assert lockbox6.check_op_graphs(ctx, {("alexnet", 224)}) == {("alexnet", 224): tmp_path / "alexnet_224.csv"}
    real = r7freeze.R7Ctx({}, {}, [], pd.DataFrame(), 1.0, (0, 1), {}, (None, 0.0), op_graph_dirs=world[6])
    cfgs = {(c["model"], c["imgsz"]) for c in lockbox6.all_candidate_configs()}
    assert len(cfgs) == 22                                          # 24 configurations; alexnet 224 and inception 299 are each used twice
    lockbox6.check_op_graphs(real, cfgs | {("mbv3l", 224), ("swint", 224), ("vitb16", 224), ("yolo11s", 640), ("resnet50", 224), ("effb0", 224)})


def test_assemble_ctx_fills_every_field_and_refuses_an_inconsistent_one(world):
    cat, der, t, desc, st, classes, dirs = world
    fits = fake_fit(t, desc, desc, 0, 1)
    cal = calibrated.load_timing_calibration(None)
    ctx = lockbox6.assemble_ctx(fits, t, desc, 3.5, cal, st, classes, dirs)
    assert ctx.threshold == 3.5 and ctx.train_models == sorted(set(t["base_model"])) and len(ctx.desc_train) == 41 and "frac_attn" in ctx.desc_train
    assert ctx.macs_range == (float(t["macs"].min()), float(t["macs"].max())) and ctx.static_table is st and ctx.trained_classes == classes
    assert isinstance(ctx.seen["energy_mJ"]["model"], mm.ExtrapolationGuard) and ctx.seen["latency_ms"]["qcf_physics"] == 0.30
    assert isinstance(ctx.power[0], _Pwr) and ctx.power[1] == 0.05 and ctx.op_graph_dirs == tuple(dirs) and classes
    with pytest.raises(lb.LockboxError, match="no trained op classes"):
        lockbox6.assemble_ctx(fits, t, desc, 3.5, cal, st, frozenset(), dirs)
    with pytest.raises(lb.LockboxError, match="frac_attn"):
        lockbox6.assemble_ctx(fits, t, desc.drop(columns="frac_attn"), 3.5, cal, st, classes, dirs)
    with pytest.raises(lb.LockboxError, match="macs range"):
        lockbox6.assemble_ctx(fake_fit(t.assign(macs=t["macs"] * 2), desc, desc, 0, 1), t, desc, 3.5, cal, st, classes, dirs)


def test_fit_all_runs_the_pre_registered_jobs(world, monkeypatch):
    calls = []

    def fake(t, tg, seed, d, rg, grids=None, r4=False):
        calls.append((rg, tg, grids is r7.GRIDS_R7, r4))
        return {}
    monkeypatch.setattr(mode_a, "fit_candidates", fake)
    lockbox6._fit_all(world[2], world[3], world[3], 1, 1)
    assert sorted(calls) == sorted([("new-model", "energy_mJ", True, True), ("new-model", "latency_ms", True, True), ("new-model", "mean_P_W", True, True),
                                    ("seen-model", "energy_mJ", True, True), ("seen-model", "latency_ms", True, True)])


# ------------------------------------------------------------------ changes, configurations

CHANGES_MD = """# Holdout changes (Task 15)

Task 14 ran on Dec 4; the three configurations below could not be built or timed. Prose that mentions no id is ignored.

- **Substitute L07 by resnext101_64x4d** \u2014 OOM on the Pi (Task 14: killed at load)
* drop L12 \u2014 cannot build the dynamic int8 vgg11

| change | reason |
|---|---|
| No timing file for L11 | throttled twice |
| `substitute L08 by shufflenet_v2_x1_5` | build error |

   no timing file for L13 \u2014 refused twice
"""


def test_parse_changes_per_line_keeps_the_whole_line(tmp_path):
    p = tmp_path / "c.md"
    p.write_text(CHANGES_MD)
    ch = lockbox6.parse_changes(p)
    assert ch["substitute"] == {"L07", "L08"} and ch["drop"] == {"L12"} and ch["no_timing"] == {"L11", "L13"}
    assert ch["lines"] == ["Substitute L07 by resnext101_64x4d \u2014 OOM on the Pi (Task 14: killed at load)",
                           "drop L12 \u2014 cannot build the dynamic int8 vgg11",
                           "No timing file for L11 | throttled twice",
                           "substitute L08 by shufflenet_v2_x1_5 | build error",
                           "no timing file for L13 \u2014 refused twice"]
    assert all("\n" not in x and x == x.strip() and not x.startswith(("|", "-", "*")) for x in ch["lines"])
    assert lockbox6.parse_changes(tmp_path / "none.md")["lines"] == []


def test_a_line_without_a_lockbox_id_is_prose(tmp_path):
    p = tmp_path / "c.md"
    p.write_text("# changes\n\nL21 was never a lockbox id; drop the idea. Substitute teachers.\n")
    assert lockbox6.parse_changes(p)["lines"] == []


@pytest.mark.parametrize("line", ["- substitute L07: OOM", "- dropped L13 (cannot build)", "L14 dropped", "- substitute L07 resnext", "- drop L21 \u2014 x",
                                  "drop L00", "- skip L05 because slow", "no timing L11"])
def test_parse_changes_raises_on_an_unrecognised_line_that_mentions_an_id(tmp_path, line):
    p = tmp_path / "c.md"
    p.write_text(f"# changes\n\n{line}\n")
    with pytest.raises(lb.LockboxError, match="holdout_changes.md line"):
        lockbox6.parse_changes(p)


def test_configurations_follow_the_changes(tmp_path):
    p = tmp_path / "c.md"
    p.write_text(CHANGES_MD)
    cfg = {c["id"]: c for c in lockbox6.lockbox_configs(lockbox6.parse_changes(p))}
    assert "L12" not in cfg and len(cfg) == 19
    assert (cfg["L07"]["model"], cfg["L07"]["quant"], cfg["L07"]["change"]) == ("resnext101x64", "int8-static", "substitute L07")
    assert cfg["L08"]["model"] == "shufv2x15" and cfg["L01"]["key"] == ("resnet101", 224, "fp32") and cfg["L01"]["change"] == ""
    with pytest.raises(lb.LockboxError, match="no pre-registered substitute"):
        lockbox6.lockbox_configs({"substitute": {"L01"}, "drop": set(), "no_timing": set()})
    assert len(lockbox6.all_candidate_configs()) == 24


def test_a_substituted_configuration_without_a_timing_file_refuses_unless_no_timing_is_listed():
    cfgs = lockbox6.lockbox_configs({"substitute": {"L07"}, "drop": set(), "no_timing": set()})
    ch = {"substitute": {"L07"}, "drop": set(), "no_timing": set()}
    with pytest.raises(lb.LockboxError, match="L07.*does not list"):
        lockbox6.usable_timings([c for c in cfgs if c["id"] == "L07"], {}, ch)
    assert lockbox6.usable_timings([c for c in cfgs if c["id"] == "L07"], {}, {**ch, "no_timing": {"L07"}}) == {}


def test_mission_clocks_match_matrix_v8_and_an_import_error_is_not_swallowed(monkeypatch):
    assert lockbox6.mission_clocks() == lockbox6.MISSION_MHZ == {"M3A": 2400, "M3B": 2000, "M3C": 1500}

    def boom():
        raise ImportError("matrix_v8 is broken")
    monkeypatch.setattr(lockbox6, "_host", boom)
    with pytest.raises(ImportError, match="broken"):
        lockbox6.mission_clocks()


# ------------------------------------------------------------------ the whole freeze on the real inputs, fake fits

@pytest.fixture(scope="module")
def frozen_runs(world, tmp_path_factory):
    """One fresh freeze per rule combination (module-scoped: each takes a few seconds). {name: (result, frozen dir)}"""
    mp = pytest.MonkeyPatch()
    out = {}
    try:
        for name, status in STATUS.items():
            tmp = tmp_path_factory.mktemp(f"freeze_{name}")
            out[name] = (_run_freeze(world, mp, tmp, status), tmp)
    finally:
        mp.undo()
    return out


def _run_freeze(world, mp, tmp, status):
    """The `env` fixture's wiring as a function (module-scoped use)."""
    cat, der, t, desc, st, classes, dirs = world
    root = tmp / "root"
    root.mkdir()
    proto = tmp / "PROTOCOL.md"
    proto.write_text(PROTO0)
    ld, sw = _lm_models()
    for obj, attr, val in (
            (lockbox6, "PROTOCOL_MD", proto), (lockbox6, "_load_world", lambda: (cat, der, t, desc, st)), (lockbox6, "_qc_ok", lambda c, d: set()),
            (lockbox6, "_threshold", lambda: 1e9), (lockbox6, "_fit_all", fake_fit),
            (lockbox6, "_composers", lambda *a: {"idle": IDLE7, "load_model": ld, "swap_model": sw, "offsets": {}, "share": {"nov2026": 0.07},
                                                 "idle_model": mission.IdleModel({"2400": (0.9, 30.0)}, (0.9, 30.0), 0.1, {"2400": 5}),
                                                 "swap_cells": [], "swap_rows": 0, "idle_describe": "stub"}),
            (lockbox6, "_peak_model", lambda c, p: pd.read_csv(r7.OUT / "peak_model.csv")), (lockbox6, "_r6_idle", lambda m=None: R6IDLE),
            (r7freeze, "trained_op_classes", lambda d: classes), (r7freeze, "op_graph_dirs", lambda: dirs), (lockbox6, "R6OPS_DIR", lambda: tmp),
            (lockbox6, "TIMING_IMAGES", lambda: REAL_ROOT / "r7" / "timing" / "p7_d2" / "images"),
            (lockbox6, "TIMING_MISSIONS", lambda: REAL_ROOT / "r7" / "timing" / "p7_d2" / "missions"),
            (lockbox6, "HOLDOUT_CHANGES", tmp / "holdout_changes.md"), (lockbox6, "PERIPHERAL_CSV", r7.OUT / "peripheral_power.csv"),
            (runlog, "append", lambda rec, path=None: rec), (r7freeze, "EXIT_CHECKS", tmp / "exit_checks.csv")):
        mp.setattr(obj, attr, val)
    mp.setenv("ANALYTICS_DATA", str(root))
    cal = tmp / "timing_calibration_p7.json"
    cal.write_text(json.dumps({"scale": 1.02, "offset_ms": 0.5, "rel": 0.04}))
    lmcal = tmp / "lm_timing_calibration.json"
    mode = {"scale": 1.0, "offset_ms": 0.0, "rel": 0.1, "n": 30}
    lmcal.write_text(json.dumps({"schema": __import__("lm").LM_CAL_SCHEMA, "modes": {"prefill": mode, "decode": mode}}))
    mp.setattr(lockbox6, "CALIBRATION", cal)
    mp.setattr(lockbox6, "LM_CALIBRATION", lmcal)
    exits(**status).to_csv(tmp / "exit_checks.csv", index=False)
    res = lockbox6.freeze(7, out=tmp / "frozen", amendment=dict(AMEND))
    res["proto"] = proto.read_text()
    return res


def test_output_files_columns_manifest_and_protocol_append(frozen_runs):
    res, tmp = frozen_runs["met"]
    d = tmp / "frozen"
    assert sorted(p.name for p in d.iterdir()) == sorted(lockbox6.FILES.values())
    man = json.loads((d / "lockbox6_frozen.json").read_text())
    assert list(pd.read_csv(d / "lockbox6_predictions.csv").columns) == lockbox6.PRED_COLS
    assert list(pd.read_csv(d / "mission3_predictions.csv").columns) == lockbox6.MISSION_PRED_COLS
    assert list(pd.read_csv(d / "peak_predictions.csv").columns) == lockbox6.PEAK_COLS
    assert list(pd.read_csv(d / "expected_vs_frozen_tiers.csv").columns) == lockbox6.EXPECTED_COLS
    assert json.loads((d / "rules.json").read_text()) == json.loads(json.dumps(res["rules"])) and man["margin"] == 0.25
    assert {"seen_model", "mode_a", "power", "load_model", "swap_model", "idle_model", "bundle", "threshold", "macs_range", "peak_model", "peripheral",
            "calibration", "inputs", "table", "timing", "exit_checks", "holdout_changes", "configs", "missions", "p7_2_status", "sealed_sha", "code",
            "predictions", "prereg_commit", "protocol_commit", "frozen_at_ns", "seed", "rules", "matrix_v8", "expected_mismatches"} <= set(man)
    for rec in (man["peak_model"], man["peripheral"], man["calibration"]["image_file"], man["calibration"]["lm"], *man["inputs"].values(),
                *man["predictions"].values(), man["table"]):
        assert runlog.file_hash(rec["path"]) == rec["sha256"]
    assert {"lm_model", "lm_table", "static_flops_l6", "static_params_l6", "opgraph/alexnet_224", "opgraph/mbv3l_224", "static/alexnet_224.csv"} <= set(man["inputs"])
    assert any(k.startswith("hf_config/") for k in man["inputs"]) and man["table"]["n_configs"] == 159 and man["table"]["n_models"] == 41
    assert man["calibration"]["image"]["sha256"] == man["calibration"]["image_file"]["sha256"] and man["sealed_sha"] == SEALED
    assert man["p7_2_status"] == {"lockbox6": "nominal", "mission3": "nominal", "lmhold": "not met", "lmgen": "met"}
    # PROTOCOL.md: the draft kept, the amendment appended as the last top-level bullet with the real shas
    assert res["proto"].startswith(PROTO0) and res["proto"].count("R7 final form (Phase 7") == 1 and SEALED in res["proto"]
    assert runlog.file_hash(d / "mode_a_configs_r7f.csv") in res["proto"] and runlog.file_hash(tmp / "exit_checks.csv") in res["proto"]
    assert res["proto"].endswith("\n") and not res["proto"].endswith("\n\n")


def test_load_bundle_reads_the_written_manifest_and_reproduces_the_frozen_mission_rows(frozen_runs):
    res, tmp = frozen_runs["met"]
    b = r7freeze.load_bundle(tmp / "frozen" / "lockbox6_frozen.json")
    assert b["peripheral"] is not None and b["peak_model"] is not None and b["r6_idle"] is not None
    prof, _ = lockbox6.load_profile_file("M3A", 2400)
    got = r7freeze.predict_mission(prof, b)
    ref = res["results"][("M3A", "spec")]
    assert got["E_J"] == pytest.approx(ref["E_J"], rel=1e-12) and got["mission_tier"] == ref["mission_tier"] and got["flags"] == ref["flags"]
    assert "wifi_assoc_J" in got                                       # r6_idle is in the bundle: the Wi-Fi term is priced


def test_frozen_bundle_refuses_a_changed_input_file(frozen_runs, tmp_path):
    res, tmp = frozen_runs["met"]
    man = json.loads((tmp / "frozen" / "lockbox6_frozen.json").read_text())
    copy = tmp_path / "static_flops_l6.csv"                      # a tmp copy: the tracked frozen input is never touched
    shutil.copyfile(man["inputs"]["static_flops_l6"]["path"], copy)
    man["inputs"]["static_flops_l6"]["path"] = str(copy)
    mp = tmp_path / "manifest.json"
    mp.write_text(json.dumps(man))
    r7freeze.load_bundle(mp)
    copy.write_bytes(copy.read_bytes() + b"\n")
    with pytest.raises(lb.LockboxError, match="changed since the freeze"):
        r7freeze.load_bundle(mp)


def test_reloaded_bundle_reproduces_every_frozen_row_exactly(frozen_runs):
    """M5: the quote path on the bundle loaded from the written manifest equals the frozen lockbox-6 and mission-3 rows."""
    res, tmp = frozen_runs["met"]
    b = r7freeze.load_bundle(tmp / "frozen" / "lockbox6_frozen.json")
    man = b["man"]
    img = calibrated.load_timing(man["timing"]["images"]["dir"], [], quants=r7freeze.TIMING_QUANTS)
    mis = calibrated.load_timing(man["timing"]["missions"]["dir"], [], quants=r7freeze.TIMING_QUANTS)
    configs = [{**c, "key": (c["model"], c["imgsz"], c["quant"])} for c in man["configs"]]
    timed = lockbox6.usable_timings(configs, img, {"listed": set(), "no_timing": set(), "substitute": set(), "drop": set()})
    seen = man["seen_family"]
    again = lockbox6.predict_lockbox(b, configs, timed, seen, man["p7_2_status"])
    frozen = pd.read_csv(tmp / "frozen" / "lockbox6_predictions.csv")
    cols = ["id", "request", "tier", "role", "reason", "pred", "lo", "hi", "latency_ms", "pred_unrestricted", "lo_unrestricted", "hi_unrestricted"]
    key = ["id", "request"]
    a, f = again.sort_values(key).reset_index(drop=True)[cols], frozen.sort_values(key).reset_index(drop=True)[cols]
    pd.testing.assert_frame_equal(a, f.astype({c: a[c].dtype for c in cols}), check_exact=False, rtol=1e-12)
    profiles = {n: lockbox6.load_profile_file(n, lockbox6.MISSION_MHZ[n])[0] for n in lockbox6.MISSIONS}
    m2, _ = lockbox6.predict_missions(b, profiles, mis, man["p7_2_status"])
    fm = pd.read_csv(tmp / "frozen" / "mission3_predictions.csv")
    for col in ("E_J", "lo_J", "hi_J", "duration_s"):
        assert np.allclose(m2[col].astype(float), fm[col].astype(float), rtol=1e-12, equal_nan=True), col
    assert list(m2["tier"]) == list(fm["tier"]) and list(m2["role"]) == list(fm["role"])


def test_runlog_line_and_row_counts(frozen_runs):
    res, _ = frozen_runs["met"]
    p, m = res["pred"], res["mission"]
    assert len(p) == 40 and set(p["request"]) == {"spec", "timed"} and (p["request"] == "timed").sum() == 20
    assert set(m["profile"]) == {"M3A", "M3B", "M3C"} and set(m["request"]) == {"spec", "timed"}
    assert (m["label"] == lockbox4.TOTAL).sum() == 6 and np.isfinite(m.loc[m["label"] == lockbox4.TOTAL, "E_J"].astype(float)).all()


# ------------------------------------------------------------------ the row-status table, row by row

def _rows(frozen_runs, name):
    return frozen_runs[name][0]["pred"].set_index(["id", "request"])


@pytest.mark.parametrize("name", list(STATUS))
def test_every_row_has_an_unrestricted_prediction_and_its_tier_is_allowed(frozen_runs, name):
    res = frozen_runs[name][0]
    p, rules = res["pred"], res["rules"]
    assert np.isfinite(p[["pred_unrestricted", "lo_unrestricted", "hi_unrestricted", "latency_unrestricted_ms"]].to_numpy(float)).all()
    assert (p["quote_tier"] == p["tier"]).all()
    bad = res["expected"][~res["expected"]["match"]]
    assert bad.empty, bad
    refused = p[p["tier"] == tiers.REFUSE]
    assert refused[["pred", "lo", "hi"]].isna().all().all() and (refused["role"] == "exploratory").all()
    quoted = p[p["tier"] != tiers.REFUSE]
    assert np.isfinite(quoted[["pred", "lo", "hi", "latency_ms"]].to_numpy(float)).all()
    # role is a function of tier and request alone
    assert (p["role"] == [lockbox6.role_of(t, r) for t, r in zip(p["tier"], p["request"])]).all()
    assert (p.loc[p["role"] == "gated", "tier"].isin([tiers.BLIND, tiers.CALIBRATED])).all()
    # wide rows carry a band of at least +-M
    w = p[(p["tier"] == tiers.WIDE)]
    assert ((w["hi"] / w["pred"]) >= 1.25 - 1e-9).all() and ((w["lo"] / w["pred"]) <= 1 / 1.25 + 1e-9).all()


@pytest.mark.parametrize("name", list(STATUS))
def test_row_status_table(frozen_runs, name):
    res = frozen_runs[name][0]
    r = _rows(frozen_runs, name)
    a, b = res["rules"]["int8_enabled"], res["rules"]["vit_supported"]
    assert a == (name in ("met", "b_not")) and b == (name in ("met", "a_not"))
    ids = lambda *n: [f"L{i:02d}" for i in n]          # noqa: E731
    for u in ids(1, 2, 3, 4, 5, 6):                               # core fp32, seen: BS or wide spec, calibrated timed
        assert r.loc[(u, "spec"), "tier"] in (tiers.BLIND, tiers.WIDE) and r.loc[(u, "timed"), "tier"] == tiers.CALIBRATED
        assert r.loc[(u, "spec"), "role"] == ("gated" if r.loc[(u, "spec"), "tier"] == tiers.BLIND else "exploratory") and r.loc[(u, "timed"), "role"] == "gated"
    for u in ids(9, 11, 13):                                      # unseen fp32: wide spec (exploratory), calibrated timed (gated, power extrapolated)
        assert (r.loc[(u, "spec"), "tier"], r.loc[(u, "spec"), "role"]) == (tiers.WIDE, "exploratory")
        assert (r.loc[(u, "timed"), "tier"], r.loc[(u, "timed"), "role"]) == (tiers.CALIBRATED, "gated")
    for u in ids(7, 8, 10, 12, 14):                               # core int8
        for rq in ("spec", "timed"):
            t, ro = r.loc[(u, rq), "tier"], r.loc[(u, rq), "role"]
            if not a:
                assert (t, ro) == (tiers.REFUSE, "exploratory")
            elif u in ids(7, 8):
                assert t == (tiers.CALIBRATED if rq == "timed" else t) and ro == lockbox6.role_of(t, rq)
                assert (rq == "spec" and t in (tiers.BLIND, tiers.WIDE)) or (rq == "timed" and (t, ro) == (tiers.CALIBRATED, "gated"))
            else:
                assert (rq == "spec" and (t, ro) == (tiers.WIDE, "exploratory")) or (rq == "timed" and (t, ro) == (tiers.CALIBRATED, "gated"))
    for u in ids(15, 16, 17, 18):                                 # ViT fp32
        for rq in ("spec", "timed"):
            t, ro = r.loc[(u, rq), "tier"], r.loc[(u, rq), "role"]
            if not b:
                assert (t, ro) == (tiers.WIDE, "exploratory") and r.loc[(u, rq), "reason"] == r7freeze.VIT_CAP_REASON
            else:
                assert (rq == "spec" and t in (tiers.BLIND, tiers.WIDE)) or (rq == "timed" and (t, ro) == (tiers.CALIBRATED, "gated"))
    for u in ids(19, 20):                                         # ViT int8-dynamic
        for rq in ("spec", "timed"):
            t, ro = r.loc[(u, rq), "tier"], r.loc[(u, rq), "role"]
            if not a:
                assert (t, ro) == (tiers.REFUSE, "exploratory")
            elif not b:
                assert (t, ro) == (tiers.WIDE, "exploratory")
            else:
                assert (rq == "spec" and t in (tiers.BLIND, tiers.WIDE)) or (rq == "timed" and (t, ro) == (tiers.CALIBRATED, "gated"))


def test_refused_and_capped_rows_keep_their_unrestricted_predictions(frozen_runs):
    r = _rows(frozen_runs, "both_not")
    for u in ("L07", "L10", "L19", "L20"):                      # calibrated int8 and blind int8 rows whatever P3-a says
        for rq in ("spec", "timed"):
            row = r.loc[(u, rq)]
            assert row["tier"] == tiers.REFUSE and np.isfinite(row["pred_unrestricted"]) and row["pred_unrestricted"] > 0 and np.isnan(row["pred"])
    cap = r.loc[("L17", "timed")]
    assert cap["tier"] == tiers.WIDE and np.isfinite(cap["pred_unrestricted"]) and cap["pred"] == pytest.approx(cap["pred_unrestricted"])
    on = _rows(frozen_runs, "met")
    assert np.isfinite(on.loc[("L07", "timed"), "pred"]) and on.loc[("L07", "timed"), "tier"] == tiers.CALIBRATED


def test_p7_2_status_flags_the_calibrated_rows_only(frozen_runs):
    res = frozen_runs["met"][0]
    p, m = res["pred"], res["mission"]
    cal = p["tier"] == tiers.CALIBRATED
    assert cal.any() and (p.loc[cal, "p7_2_status"] == "nominal").all() and (p.loc[~cal, "p7_2_status"].fillna("") == "").all()
    mc = m["tier"] == tiers.CALIBRATED
    assert mc.any() and (m.loc[mc, "p7_2_status"] == "nominal").all() and (m.loc[~mc, "p7_2_status"].fillna("") == "").all()
    assert (p.loc[cal, "timing_sha256"].str.len() == 64).all() and (p.loc[~cal & (p["request"] == "spec"), "timing_sha256"].fillna("") == "").all()


def test_timed_rows_use_the_calibration_and_the_timing_mean(frozen_runs):
    p = frozen_runs["met"][0]["pred"]
    r = p[(p["id"] == "L09") & (p["request"] == "timed")].iloc[0]
    assert r["latency_ms"] == pytest.approx(r["timing_mean_ms"] * 1.02 + 0.5, rel=1e-9) and r["tier"] == tiers.CALIBRATED


# ------------------------------------------------------------------ mission 3 rows

@pytest.mark.parametrize("name", list(STATUS))
def test_mission_rows(frozen_runs, name):
    res = frozen_runs[name][0]
    m = res["mission"]
    tot = m[m["label"] == lockbox4.TOTAL].set_index(["profile", "request"])
    assert set(tot["group"]) == {"core", "vit"} and tot.loc[("M3B", "spec"), "group"] == "vit" and tot.loc[("M3A", "spec"), "group"] == "core"
    for k, row in tot.iterrows():
        gated = row["tier"] == (tiers.CALIBRATED if k[1] == "timed" else tiers.BLIND) and row["complete"]
        assert row["role"] in ("gated", "exploratory") and (row["role"] == "exploratory" or gated)
    for rq in ("spec", "timed"):                                # M3B has vit models: capped at wide when P3-b is not met, so exploratory
        if not res["rules"]["vit_supported"]:
            assert tot.loc[("M3B", rq), "tier"] in (tiers.WIDE, tiers.REFUSE) and tot.loc[("M3B", rq), "role"] == "exploratory"
    assert (tot["tier"] == tot["quote_tier"]).all()
    # every row of a mission request carries the mission's tier and role
    for (prof, rq), g in m.groupby(["profile", "request"]):
        assert g["tier"].nunique() == 1 and g["role"].nunique() == 1 and g["complete"].nunique() == 1


def test_mission_gated_rows_need_a_complete_mission_and_reproducible_units(frozen_runs, monkeypatch):
    res, tmp = frozen_runs["met"]
    peri = pd.read_csv(r7.OUT / "peripheral_power.csv")
    a = res["results"][("M3A", "spec")]
    rules = res["rules"]
    unit = r7freeze.phase_unit_key(peri, next(p for p in a["profile"]["phases"] if p["kind"] == "camera"), 2400)
    assert rules["peripheral_reproducible"][unit] and lockbox6.peripheral_reproducible(a, peri, rules)
    off = {**rules, "peripheral_reproducible": {**rules["peripheral_reproducible"], unit: False}}
    assert not lockbox6.peripheral_reproducible(a, peri, off)
    assert not lockbox6.peripheral_reproducible(a, peri.iloc[0:0], rules)          # a unit with no row cannot be priced: not gated
    c = res["results"][("M3C", "spec")]
    assert lockbox6.peripheral_reproducible(c, peri, rules)


def test_peak_predictions_cover_every_row(frozen_runs):
    res = frozen_runs["met"][0]
    pk = res["peaks"]
    assert (pk["holdout"] == "lockbox6").sum() == len(res["pred"]) and (pk["holdout"] == "mission3").sum() == 6
    l6 = pk[pk["holdout"] == "lockbox6"]
    assert np.isfinite(l6["pred_peak_W"]).all() and (l6["pred_peak_W"] > l6["mean_W"]).all()
    assert np.isfinite(pk.loc[pk["holdout"] == "mission3", "pred_peak_W"]).any()


# ------------------------------------------------------------------ expected tiers

def test_expected_tiers_table():
    R = lambda **s: r7freeze.freeze_rules(exits(**s), None, 0.25)   # noqa: E731
    on, a_off, b_off = R(), R(P3_a="not met"), R(P3_b="not met")
    assert lockbox6.expected_tiers("L01", on)["timed"][1] == (tiers.CALIBRATED,) and lockbox6.expected_tiers("L09", on)["spec"][1] == (tiers.WIDE,)
    assert lockbox6.expected_tiers("L07", a_off)["spec"][1] == (tiers.REFUSE,) and lockbox6.expected_tiers("L07", on)["spec"][1] == (tiers.BLIND, tiers.WIDE)
    assert lockbox6.expected_tiers("L10", on)["spec"][1] == (tiers.WIDE,) and lockbox6.expected_tiers("L10", on)["timed"][1] == (tiers.CALIBRATED,)
    assert lockbox6.expected_tiers("L16", b_off)["timed"][1] == (tiers.WIDE,) and lockbox6.expected_tiers("L16", on)["timed"][1] == (tiers.CALIBRATED,)
    assert lockbox6.expected_tiers("L19", a_off)["timed"][1] == (tiers.REFUSE,) and lockbox6.expected_tiers("L19", b_off)["spec"][1] == (tiers.WIDE,)
    assert lockbox6.expected_tiers("L20", on)["spec"][1] == (tiers.BLIND, tiers.WIDE)
    assert lockbox6.role_of(tiers.BLIND, "spec") == "gated" and lockbox6.role_of(tiers.BLIND, "timed") == "exploratory"
    assert lockbox6.role_of(tiers.CALIBRATED, "timed") == "gated" and lockbox6.role_of(tiers.WIDE, "timed") == "exploratory"


# ------------------------------------------------------------------ the command line

def test_cli_defaults_and_flags():
    a = lockbox6.build_parser().parse_args(["freeze"])
    assert a.n_jobs == 4 and a.margin == 0.25 and a.amendment_input is None and a.sealed_sha is None
    assert a.timing_images == str(settings.data_root() / "r7" / "timing" / "p7_d2" / "images")
    assert a.timing_missions == str(settings.data_root() / "r7" / "timing" / "p7_d2" / "missions")
    assert a.calibration == str(r7freeze.OUT_P7 / "timing_calibration_p7.json") and a.lm_calibration == str(r7freeze.OUT_P7 / "lm_timing_calibration.json")
    b = lockbox6.build_parser().parse_args(["freeze", "--n-jobs", "2", "--margin", "0.3", "--timing-images", "i", "--sealed-sha", SEALED, "--amendment-input", "x.json"])
    assert (b.n_jobs, b.margin, b.timing_images, b.sealed_sha, b.amendment_input) == (2, 0.3, "i", SEALED, "x.json")


def test_cli_main_refuses_without_the_sealed_sha(capsys, tmp_path):
    p = tmp_path / "a.json"
    p.write_text(json.dumps({k: v for k, v in AMEND.items() if k != "sealed_sha"}))
    assert lockbox6.main(["freeze", "--amendment-input", str(p)]) == 1
    assert "sealed" in capsys.readouterr().err


def test_cli_main_prints_the_summary_and_the_commit_line(frozen_runs, monkeypatch, capsys, tmp_path):
    res = frozen_runs["met"][0]
    monkeypatch.setattr(lockbox6, "freeze", lambda *a, **k: res)
    p = tmp_path / "a.json"
    p.write_text(json.dumps(AMEND))
    assert lockbox6.main(["freeze", "--amendment-input", str(p)]) == 0
    out = capsys.readouterr().out
    assert "L01" in out and "M3A" in out and "commit reports/r7/frozen/ and PROTOCOL.md, tag r7-frozen, before measuring" in out


# ------------------------------------------------------------------ real data: cells_exist agrees with the data root

def test_cells_exist_agrees_with_the_real_data_root(real_v7):
    want = any((real_v7 / s / "cells").is_dir() and any(c.is_dir() for c in (real_v7 / s / "cells").iterdir()) for s in ("lockbox6", "mission3"))
    assert lockbox6.cells_exist() == want
    if want:                                    # after Task 19: the freeze must refuse
        with pytest.raises(lb.LockboxError, match="sealed"):
            lockbox6.freeze(1, amendment=dict(AMEND))
