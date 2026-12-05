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
import hashlib
import tempfile

_SM = Path(tempfile.mkdtemp(prefix="p7sealed_")) / "p7_sealed_manifest.sha256"
_SM.write_text(f"{'0' * 64}  ./some_cell/run_meta.json\n")
SEALED = hashlib.sha256(_SM.read_bytes()).hexdigest()                # the sealed_sha of a freeze is the sha256 of the manifest file (Ruling 102)
P7_2 = [{"holdout": "lockbox6", "timing_end": "2026-12-04T21:00:00", "monsoon_start": "2026-12-05T01:00:00", "monsoon_end": "2026-12-05T06:00:00"},
        {"holdout": "mission3", "timing_end": "2026-12-04T21:00:00", "monsoon_start": "2026-12-05T08:00:00", "monsoon_end": "2026-12-05T20:00:00"},
        {"holdout": "lmhold", "timing_end": "2026-12-05T01:00:00", "monsoon_start": "2026-12-05T02:00:00", "monsoon_end": "2026-12-05T03:00:00"},
        {"holdout": "lmgen", "timing_end": "2026-12-01T01:00:00", "monsoon_start": "2026-12-05T04:00:00", "monsoon_end": "2026-12-05T05:00:00"}]
AMEND = {"date": "2026-12-08", "sealed_sha": SEALED, "sealed_manifest": str(_SM), "timing_day": {"start": "2026-12-04T15:00:00", "end": "2026-12-04T21:00:00"},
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
        d = {k: v for k, v in AMEND.items() if k not in ("sealed_sha", "sealed_manifest")}
        if bad is not None:
            d["sealed_sha"] = bad
        p = tmp_path / "a.json"
        p.write_text(json.dumps(d))
        with pytest.raises(lb.LockboxError, match="sealed"):
            lockbox6.amendment_input(p)


def test_amendment_input_flag_overrides_and_requires_every_key(tmp_path):
    p = tmp_path / "a.json"
    p.write_text(json.dumps({k: v for k, v in AMEND.items() if k not in ("sealed_sha", "sealed_manifest")}))
    assert lockbox6.amendment_input(p, SEALED)["sealed_sha"] == SEALED
    assert lockbox6.amendment_input(p, None, str(_SM))["sealed_sha"] == SEALED                     # --sealed-manifest computes it
    assert lockbox6.amendment_input(p, SEALED, str(_SM))["sealed_manifest"] == str(_SM)
    with pytest.raises(lb.LockboxError, match="differs from the sha256 of the sealed manifest"):
        lockbox6.amendment_input(p, "cd" * 32, str(_SM))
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
    no_man = {k: v for k, v in AMEND.items() if k != "sealed_manifest"}
    for bad in ("", r7freeze.SEALED_PLACEHOLDER, "zz", "AB" * 32):
        with pytest.raises(lb.LockboxError, match="sealed"):
            env(amendment={**no_man, "sealed_sha": bad})                 # no manifest: a real freeze refuses whatever the sha says
    for bad in (r7freeze.SEALED_PLACEHOLDER, "zz", "cd" * 32):
        with pytest.raises(lb.LockboxError, match="differs from the sha256 of the sealed manifest"):
            env(amendment={**AMEND, "sealed_sha": bad})                  # with the manifest, a sha that is not its sha256 is refused
    with pytest.raises(lb.LockboxError, match="sealed"):
        env(amendment={k: v for k, v in no_man.items() if k != "sealed_sha"})
    assert not (env.tmp / "frozen").exists()


def test_a_real_freeze_needs_the_sealed_manifest_and_computes_the_sha_from_it(env):
    no_man = {k: v for k, v in AMEND.items() if k != "sealed_manifest"}
    with pytest.raises(lb.LockboxError, match="--sealed-manifest"):
        env(amendment=no_man)
    res = env(amendment={k: v for k, v in AMEND.items() if k != "sealed_sha"})          # the sha is computed from the file
    man = res["manifest"]
    copy = env.tmp / "frozen" / "p7_sealed_manifest.sha256"
    assert man["sealed_sha"] == SEALED and copy.read_bytes() == _SM.read_bytes()
    assert man["sealed_manifest"]["sha256"] == SEALED and man["sealed_manifest"]["path"] == str(copy)
    assert lockbox6.FILES["sealed"] == "p7_sealed_manifest.sha256"


def test_a_dry_run_may_use_the_sealed_sha_alone_and_copies_the_manifest_under_the_out_root(env, tmp_path, monkeypatch):
    no_man = {k: v for k, v in AMEND.items() if k != "sealed_manifest"}
    dry = tmp_path / "dry1"
    exits().to_csv(env.tmp / "exit_checks.csv", index=False)
    monkeypatch.setattr(r7freeze, "EXIT_CHECKS", env.tmp / "exit_checks.csv")
    r = lockbox6.freeze(7, amendment=no_man, out_root=dry)
    assert r["manifest"]["sealed_sha"] == SEALED and "sealed_manifest" not in r["manifest"] and not (dry / "p7_sealed_manifest.sha256").exists()
    dry2 = tmp_path / "dry2"
    r = lockbox6.freeze(7, amendment=dict(AMEND), out_root=dry2)
    assert (dry2 / "p7_sealed_manifest.sha256").read_bytes() == _SM.read_bytes()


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
    li = man["lmhold_inputs"]                                      # what lmhold.freeze verifies against (Ruling 99)
    assert set(li["hf_config"]) == {"danube3-500m", "llama-160m", "qwen3-0.6b", "gemma-3-1b"} | set(r7freeze.LM_TRAIN_STEMS) and set(li["profiles"]) == {"G1", "G2", "G3"}
    for rec in (*li["hf_config"].values(), *li["profiles"].values()):
        assert runlog.file_hash(rec["path"]) == rec["sha256"]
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
    b = lockbox6.build_parser().parse_args(["freeze", "--n-jobs", "2", "--margin", "0.3", "--timing-images", "i", "--sealed-sha", SEALED, "--amendment-input", "x.json",
                                            "--sealed-manifest", "m.sha256"])
    assert (b.n_jobs, b.margin, b.timing_images, b.sealed_sha, b.amendment_input, b.sealed_manifest) == (2, 0.3, "i", SEALED, "x.json", "m.sha256")


def test_cli_integration_command_lines_parse():
    a = lockbox6.build_parser().parse_args("freeze --n-jobs 4 --margin 0.25 --amendment-input F --sealed-manifest M --out-root D".split())
    assert (a.cmd, a.n_jobs, a.margin, a.amendment_input, a.sealed_manifest, a.out_root) == ("freeze", 4, 0.25, "F", "M", "D")
    assert lockbox6.build_parser().parse_args(["score"]).allow_code_change is False
    assert lockbox6.build_parser().parse_args(["score", "--allow-code-change"]).allow_code_change is True


def test_cli_main_refuses_without_the_sealed_sha(capsys, tmp_path):
    p = tmp_path / "a.json"
    p.write_text(json.dumps({k: v for k, v in AMEND.items() if k not in ("sealed_sha", "sealed_manifest")}))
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


# ================================================================== Task 11: score, the shared helpers, synthetic holdout cells
import synth_holdout as sh

CAMERA = {"kind": "camera", "fps": 15, "duration_s": 3, "fps_ok": True}
RADIO = {"kind": "radio", "mode": "tx", "duration_s": 3, "rate_ok": True, "wlan0_state": "up", "egress_dev": "wlan0", "bound_dev": "wlan0"}
IDLE = {"kind": "idle", "duration_s": 5}
INFER = {"kind": "infer", "model": "resnet50", "imgsz": 224, "n_images": 5}
M3C_SEGS = [("sync:start", 1.0, 5.0), ("mission:0:idle", 5.0, 4.0), ("mission:1:infer", 2.0, 8.0), ("sync:end", 1.0, 5.0)]


def _holdout_root(tmp_path, monkeypatch, frozen_at=5 * 10**12):
    monkeypatch.setenv("ANALYTICS_DATA", str(tmp_path / "root"))
    root = tmp_path / "root"
    root.mkdir()
    return root


def _cat(root):
    return data.catalogue(root)


def test_holdout_cells_drops_the_excluded_ids_and_names_them(tmp_path):
    sh.image_cell(tmp_path, "lockbox6", "a", "resnet50")
    sh.image_cell(tmp_path, "lockbox6", "b", "resnet50", repeat=2)
    sh.image_cell(tmp_path, "v7", "c", "resnet50")
    cells = lockbox6.holdout_cells(_cat(tmp_path), ("lockbox6", "mission3"), {"b": {"reason": "ssh login"}, "zz": {}})
    assert list(cells["cell_id"]) == ["a"] and cells.attrs["excluded"] == ["b"]
    assert list(lockbox6.holdout_cells(_cat(tmp_path), ("lockbox6",), ["b"])["cell_id"]) == ["a"]          # an iterable of ids works too


def test_exclusions_file(tmp_path):
    p = tmp_path / "x.json"
    assert lockbox6.load_exclusions(p) == {}
    p.write_text(json.dumps({"cells": {"a": {"reason": "r"}}}))
    assert lockbox6.load_exclusions(p) == {"a": {"reason": "r"}}
    assert lockbox6.load_exclusions() == {} and lockbox6.EXCLUSIONS.name == "p7_exclusions.json"


LM_PHASES = [{"kind": "idle", "duration_s": 5}, {"kind": "generate", "model": "hf-config:smollm2-135m", "prompt_tokens": 16, "new_tokens": 8}]
LM_MISSION_SEGS = [("sync:start", 1.0, 5.0), ("baseline_A", 1.0, 4.0), ("load_weights", 1.0, 6.0), ("warmup", 1.0, 7.0), ("first:prefill", 1.0, 7.0),
                   ("mission:0:idle", 2.0, 4.0), ("mission:1:generate", 2.0, 8.0), ("done", 0.5, 4.0), ("sync:end", 1.0, 5.0)]


def test_holdout_qc_knows_the_lm_mission_labels_and_the_done_marker(tmp_path):
    """No Q6 on a synthetic LM-mission cell: `mission:<i>:idle|generate`, `done` and the primary LM's lifecycle labels are all known to
    `qc.R7_KNOWN`; the same cell under the R6 vocabulary is quarantined (so the test sees a QC-rule problem before real data exists)."""
    import qc
    sh.mission_cell(tmp_path, "lmhold", "lmgen_G1_2400_r00", "G1", LM_PHASES, LM_MISSION_SEGS)
    cells = _cat(tmp_path)
    der = derive.derive_all(cells)
    q = lockbox6.holdout_qc(cells, der)
    r = q.iloc[0]
    assert r["rules"] == "" and r["primary"] and r["include"] and r["unknown_phases"] == ""
    bare = qc.run_qc(cells, der, qc.bounds_from_cfg())
    assert bare.iloc[0]["rules"] == "Q6" and "mission:0:idle" in bare.iloc[0]["unknown_phases"] and "done" in bare.iloc[0]["unknown_phases"]


def test_holdout_qc_on_a_synthetic_lm_measured_loop_cell(tmp_path):
    from test_derive import _row
    rows = [_row("baseline_A", "", "", 40.0, 10.0, 5.0, "v2", P=4.0)]
    rows += [_row(m, str(i), m, 90.0, 20.0, 10.0 * i + (5 if m == "decode" else 0), "v2") for m in ("prefill", "decode") for i in (1, 2, 3)]
    meta = {"modes": ["prefill", "decode"], "model": "hf-config:smollm2-135m", "task": "lm", "seq_len": 16, "gen_tokens": 8, "variant": "smollm2-135m",
            "achieved_sample_hz": sh.HZ, "throttled_start": 0, "throttled_end": 0, "max_temp_C": 60.0, "t0_real_ns": sh.T0}
    from conftest import make_cell
    cell = make_cell(tmp_path, "lmhold", "lmhold_x_fp32_s16_2400_r01", meta, phase_rows=rows,
                     alignment={"pass": True, "slips": [], "slip_rate_hz": sh.HZ, "max_residual_ms": 0.1})
    sh.write_trace(cell, [("baseline_A", 1.0, 4.0), ("load_weights", 1.0, 6.0), ("warmup", 1.0, 7.0), ("first:prefill", 0.5, 7.0), ("prefill", 1.0, 8.0),
                          ("decode", 1.0, 6.0), ("done", 0.5, 4.0)])
    cells = _cat(tmp_path)
    q = lockbox6.holdout_qc(cells, derive.derive_all(cells))
    assert q.iloc[0]["rules"] == "" and q.iloc[0]["primary"]


def _qc(cells):
    return lockbox6.holdout_qc(cells, derive.derive_all(cells))


def test_scorable_needs_qc_primary_and_alignment(tmp_path):
    sh.image_cell(tmp_path, "lockbox6", "ok", "resnet50")
    sh.image_cell(tmp_path, "lockbox6", "throttled", "resnet50", repeat=2, throttled=True)
    sh.image_cell(tmp_path, "lockbox6", "misaligned", "resnet50", repeat=3, passes=False)
    cells = _cat(tmp_path)
    s = lockbox6.scorable(cells, _qc(cells))
    assert list(s["cell_id"]) == ["ok"]
    assert dict(s.attrs["dropped"]) == {"throttled": "not QC-primary", "misaligned": "alignment.json does not pass"}
    part = lockbox6.scorable(cells, _qc(cells)[lambda q: q["cell_id"] == "ok"])
    assert dict(part.attrs["dropped"])["throttled"] == "not in the QC run"


def _m3a(tmp_path, cid, **ph):
    phases = [IDLE, {**CAMERA, **ph.get("camera", {})}, {**RADIO, **ph.get("radio", {})}]
    segs = [("sync:start", 1.0, 5.0), ("mission:0:idle", 2.0, 4.0), ("mission:1:camera", 2.0, 5.0), ("mission:2:radio", 2.0, 6.0), ("sync:end", 1.0, 5.0)]
    return sh.mission_cell(tmp_path, "mission3", cid, "M3A", phases, segs, meta=ph.get("meta"))


def test_scorable_applies_the_p5_filters_with_the_holdout_qc_flag(tmp_path, monkeypatch):
    """Ruling 79 N2: `peripheral.phase_passes` is given the holdout QC flag explicitly; its default (the v7 QC file) must not be read."""
    import r7
    monkeypatch.setattr(r7, "qc_primary_v7", lambda: (_ for _ in ()).throw(AssertionError("the v7 QC must not be read for a mission3 cell")))
    _m3a(tmp_path, "m_ok")
    _m3a(tmp_path, "m_fps", camera={"fps_ok": False})
    _m3a(tmp_path, "m_rate", radio={"rate_ok": False})
    _m3a(tmp_path, "m_dev", radio={"egress_dev": "eth0"})
    _m3a(tmp_path, "m_fault", meta={"radio_link_fault": True})
    cells = _cat(tmp_path)
    q = _qc(cells)
    assert q["primary"].all()
    assert list(lockbox6.scorable(cells, q)["cell_id"].sort_values()) == sorted(cells["cell_id"])            # without the filters every cell is scorable
    s = lockbox6.scorable(cells, q, peripheral_filters=True)
    assert list(s["cell_id"]) == ["m_ok"]
    why = dict(s.attrs["dropped"])
    assert "phase 1 camera: fps_ok" in why["m_fps"] and "phase 2 radio: rate_ok" in why["m_rate"] and "egress_dev" in why["m_dev"]
    assert "radio_link_fault" in why["m_fault"]


def test_image_truth_is_keyed_by_model_size_and_quant(tmp_path):
    sh.image_cell(tmp_path, "lockbox6", "a1", "resnet50", e_mJ=100.0, repeat=1)
    sh.image_cell(tmp_path, "lockbox6", "a2", "resnet50", e_mJ=120.0, repeat=2)
    sh.image_cell(tmp_path, "lockbox6", "i1", "resnet50", quant="int8-dynamic", e_mJ=60.0)
    sh.image_cell(tmp_path, "lockbox6", "s1", "resnet50", imgsz=288, e_mJ=200.0)
    cells = _cat(tmp_path)
    t = lockbox6.image_truth(cells, derive.derive_all(cells), _qc(cells)).set_index(["base_model", "imgsz", "quant"])
    assert len(t) == 3
    assert t.loc[("resnet50", 224, "fp32"), "energy_mJ"] == pytest.approx(110.0) and t.loc[("resnet50", 224, "fp32"), "n_cells"] == 2
    assert t.loc[("resnet50", 224, "int8-dynamic"), "energy_mJ"] == pytest.approx(60.0) and t.loc[("resnet50", 288, "fp32"), "energy_mJ"] == pytest.approx(200.0)
    assert t.loc[("resnet50", 224, "fp32"), "cell_ids"] == "a1;a2"


def _pred_rows():
    base = dict(config_key="k", imgsz=224, cpu_mhz=2400, precision="fp32", seen_family=True, quote_tier="", flagged=False, novelty=0.0, change="",
                latency_ms=10.0, p7_2_status="", lo=float("nan"), hi=float("nan"), pred=float("nan"))
    def row(i, model, quant, group, request, tier, role, pred, lo, hi, un, **kw):
        return {**base, "id": i, "model": model, "quant": quant, "group": group, "request": request, "tier": tier, "quote_tier": tier, "role": role,
                "family": "f", "reason": kw.pop("reason", ""), "pred": pred, "lo": lo, "hi": hi, "pred_unrestricted": un, "lo_unrestricted": 0.8 * un,
                "hi_unrestricted": 1.2 * un, **kw}
    return pd.DataFrame([
        row("L01", "resnet50", "fp32", "core", "spec", "blind-supported", "gated", 100.0, 80.0, 120.0, 100.0),
        row("L01", "resnet50", "fp32", "core", "timed", "calibrated", "gated", 130.0, 100.0, 160.0, 130.0, p7_2_status="nominal"),
        row("L02", "resnet50", "int8-dynamic", "core", "spec", "refuse", "exploratory", float("nan"), float("nan"), float("nan"), 75.0,
            reason="int8 refused"),
        row("L02", "resnet50", "int8-dynamic", "core", "timed", "refuse", "exploratory", float("nan"), float("nan"), float("nan"), 75.0, reason="int8 refused"),
        row("L03", "vgg16", "fp32", "core", "spec", "wide", "exploratory", 500.0, 400.0, 600.0, 500.0),
        row("L03", "vgg16", "fp32", "core", "timed", "calibrated", "gated", 500.0, 400.0, 600.0, 500.0, p7_2_status="nominal")])


def test_energy_frame_keys_on_tier_and_role_not_on_numbers(tmp_path):
    sh.image_cell(tmp_path, "lockbox6", "a1", "resnet50", e_mJ=100.0, repeat=1)
    sh.image_cell(tmp_path, "lockbox6", "a2", "resnet50", e_mJ=120.0, repeat=2)
    sh.image_cell(tmp_path, "lockbox6", "i1", "resnet50", quant="int8-dynamic", e_mJ=60.0)
    cells = _cat(tmp_path)
    truth = lockbox6.image_truth(cells, derive.derive_all(cells), _qc(cells))
    e = lockbox6.energy_frame(_pred_rows(), truth).set_index(["id", "request"])
    assert list(lockbox6.energy_frame(_pred_rows(), truth).columns) == lockbox6.ENERGY_COLS
    a = e.loc[("L01", "spec")]
    assert a["truth"] == pytest.approx(110.0) and a["ape"] == pytest.approx(10 / 110) and bool(a["covered"])
    assert a["role"] == "gated" and a["n_cells"] == 2 and e.loc[("L01", "timed"), "p7_2_status"] == "nominal"
    r = e.loc[("L02", "spec")]                                               # refused: the frozen number is absent, the unrestricted one is exploratory
    assert r["tier"] == "refuse" and r["role"] == "exploratory" and np.isnan(r["ape"]) and r["ape_unrestricted"] == pytest.approx(75 / 60 - 1)
    assert bool(r["covered_unrestricted"])                                                           # 60 is the lower end of 0.8 * 75 .. 1.2 * 75
    w = e.loc[("L03", "spec")]                                               # no scorable cell for vgg16: NaN truth, n_cells 0
    assert w["n_cells"] == 0 and np.isnan(w["truth"]) and np.isnan(w["ape"]) and w["role"] == "exploratory"
    assert np.isnan(e.loc[("L03", "timed"), "ape"]) and e.loc[("L03", "timed"), "role"] == "gated"   # gated and not scored -> the gate says NaN


def _mpred(profile="M3C", group="core", spec=("blind-supported", "gated", 36.0, 30.0, 42.0), timed=("calibrated", "gated", 36.0, 33.0, 39.0)):
    rows = []
    for request, (tier, role, e, lo, hi) in (("spec", spec), ("timed", timed)):
        common = {"request": request, "tier": tier, "quote_tier": tier, "group": group, "role": role, "complete": True,
                  "p7_2_status": "nominal" if tier == "calibrated" else ""}
        rows += [{"profile": profile, "i": 0, "label": "mission:0:idle", "kind": "idle", "model": None, "imgsz": None, "E_J": 20.0, "lo_J": 19.0, "hi_J": 21.0,
                  "duration_s": 5.0, "Wh": np.nan, "board_J": np.nan, "flags": "", **common},
                 {"profile": profile, "i": 1, "label": "mission:1:infer", "kind": "infer", "model": "resnet50", "imgsz": 224, "E_J": e - 20, "lo_J": lo - 20,
                  "hi_J": hi - 20, "duration_s": 2.0, "Wh": np.nan, "board_J": np.nan, "flags": "", **common},
                 {"profile": profile, "i": np.nan, "label": "TOTAL", "kind": "TOTAL", "model": None, "imgsz": None, "E_J": e, "lo_J": lo, "hi_J": hi,
                  "duration_s": 7.0, "Wh": e / 3600, "board_J": e, "flags": "soak", **common}]
    return pd.DataFrame(rows)


def _m3c(tmp_path, cid, infer_W=8.0, repeat=1, **kw):
    segs = [("sync:start", 1.0, 5.0), ("mission:0:idle", 5.0, 4.0), ("mission:1:infer", 2.0, infer_W), ("sync:end", 1.0, 5.0)]
    return sh.mission_cell(tmp_path, "mission3", cid, "M3C", [IDLE, INFER], segs, repeat=repeat, **kw)


def test_mission_frame_truth_coverage_half_width_and_a_nan_row_for_a_profile_without_cells(tmp_path):
    _m3c(tmp_path, "m1", infer_W=8.0)                                        # 20 + 16 = 36 J
    _m3c(tmp_path, "m2", infer_W=11.0, repeat=2)                             # 20 + 22 = 42 J (inside 30..42), ape 36/42 - 1
    cells = _cat(tmp_path)
    mp = pd.concat([_mpred(), _mpred("M3A", "core")])
    f = lockbox6.mission_frame(cells, mp, "mission3")
    assert list(f.columns) == lockbox6.MISSION_FRAME_COLS
    g = f.set_index(["mission", "cell_id", "request"])
    a = g.loc[("M3C", "m1", "spec")]
    assert a["truth_J"] == pytest.approx(36.0, abs=0.05) and a["ape"] == pytest.approx(0.0, abs=2e-3) and a["covered"] and a["half_width_rel"] == pytest.approx(6 / 36)
    b = g.loc[("M3C", "m2", "timed")]
    assert b["truth_J"] == pytest.approx(42.0, abs=0.05) and not b["covered"] and b["ape"] == pytest.approx(abs(36 / 42 - 1), abs=2e-3) and b["p7_2_status"] == "nominal"
    assert b["role"] == "gated" and b["tier"] == "calibrated" and b["group"] == "core"
    n = f[(f["mission"] == "M3A")]                                           # no scorable cell: one NaN row per request
    assert len(n) == 2 and (n["cell_id"] == "").all() and n["truth_J"].isna().all() and n["covered"].isna().all() and (n["role"] == "gated").all()
    with pytest.raises(lb.LockboxError, match="no frozen prediction"):
        lockbox6.mission_frame(cells, _mpred("OTHER"), "mission3")


def test_mission_frame_idle_only_profile_has_tier_none_and_is_exploratory(tmp_path):
    sh.mission_cell(tmp_path, "mission3", "idle1", "IDLE", [IDLE], [("sync:start", 1.0, 5.0), ("mission:0:idle", 5.0, 4.0), ("sync:end", 1.0, 5.0)])
    mp = _mpred("IDLE", spec=("none", "exploratory", 20.0, 19.0, 21.0), timed=("none", "exploratory", 20.0, 19.0, 21.0))
    f = lockbox6.mission_frame(_cat(tmp_path), mp, "mission3")
    assert set(f["tier"]) == {"none"} and set(f["role"]) == {"exploratory"} and f["truth_J"].iloc[0] == pytest.approx(20.0, abs=0.05)
    assert lockbox6.refusal_frame(pd.DataFrame(columns=lockbox6.ENERGY_COLS), f).empty                   # tier none is not a refusal


def test_phase_frame_and_kind_table(tmp_path):
    _m3c(tmp_path, "m1")
    ph = lockbox6.phase_frame(_cat(tmp_path), _mpred(), "mission3")
    assert list(ph.columns) == lockbox6.PHASE_COLS and len(ph) == 4
    r = ph[(ph["request"] == "spec") & (ph["label"] == "mission:1:infer")].iloc[0]
    assert r["truth_J"] == pytest.approx(16.0, abs=0.05) and r["pred_J"] == pytest.approx(16.0) and r["err_pct"] == pytest.approx(0.0, abs=0.5)
    assert set(lockbox4.kind_table(ph[ph["request"] == "spec"])["kind"]) == {"idle", "infer"}


def test_peak_frame_labels_ids_and_nan_rows(tmp_path):
    _m3c(tmp_path, "m1")
    sh.image_cell(tmp_path, "lockbox6", "a1", "resnet50", spike=12.0)
    cells = _cat(tmp_path)
    img = cells[cells["source"] == "lockbox6"].assign(pred_id="L01", group="core")
    mis = cells[cells["source"] == "mission3"].assign(pred_id="M3C", group="core")
    pp = pd.DataFrame([{"holdout": "lockbox6", "id": i, "request": r, "tier": t, "role": "gated", "pred_peak_W": w}
                       for i, r, t, w in (("L01", "spec", "blind-supported", 13.0), ("L01", "timed", "calibrated", 11.0), ("L09", "spec", "wide", 9.0))])
    f = lockbox6.peak_frame(img, pp, ("forward",), "lockbox6").set_index(["id", "request"])
    assert list(lockbox6.peak_frame(img, pp, ("forward",)).columns) == lockbox6.PEAK_FRAME_COLS
    assert f.loc[("L01", "spec"), "meas_peak_W"] == pytest.approx(12.0) and f.loc[("L01", "spec"), "covered"]
    assert not f.loc[("L01", "timed"), "covered"]                                             # measured 12 > predicted 11
    assert f.loc[("L09", "spec"), "cell_id"] == "" and np.isnan(f.loc[("L09", "spec"), "covered"])
    pm = pd.DataFrame([{"holdout": "mission3", "id": "M3C", "request": "spec", "tier": "blind-supported", "role": "gated", "pred_peak_W": 14.0}])
    m = lockbox6.peak_frame(mis, pm, ("mission:*",))
    assert m.iloc[0]["meas_peak_W"] == pytest.approx(15.0) and not m.iloc[0]["covered"] and m.iloc[0]["holdout"] == "mission3"
    assert np.isnan(lockbox6.measured_peak_W(img.iloc[0]["path"], ("nope",)))


def test_check_started_after(tmp_path):
    sh.image_cell(tmp_path, "lockbox6", "a", "resnet50", t0=1_000)
    sh.image_cell(tmp_path, "lockbox6", "b", "resnet50", repeat=2, t0=9_000)
    cells = _cat(tmp_path)
    assert lockbox6.check_started_after(cells, 500) == []
    with pytest.raises(lb.LockboxError, match="started before the freeze"):
        lockbox6.check_started_after(cells, 5_000)
    assert lockbox6.check_started_after(cells, 5_000, sealed="ab" * 32) == ["a"]                    # Ruling 82: a sealed freeze follows the measurement


def test_refusal_check():
    p = _pred_rows()
    ok = {(r.id, r.request): r.tier for r in p.itertuples()}
    lockbox6.refusal_check(p, ok)
    lockbox6.refusal_check(p, lambda r: r["tier"])
    with pytest.raises(lb.LockboxError, match=r"refusal correctness.*L02/spec: frozen 'refuse', recomputed 'wide'"):
        lockbox6.refusal_check(p, {**ok, ("L02", "spec"): "wide"})
    with pytest.raises(lb.LockboxError, match="recomputed None"):
        lockbox6.refusal_check(p, {k: v for k, v in ok.items() if k != ("L01", "spec")})
    mp = _mpred().rename(columns={"profile": "id"})                                                    # several rows per (profile, request) collapse
    lockbox6.refusal_check(mp, {("M3C", "spec"): "blind-supported", ("M3C", "timed"): "calibrated"})


def test_write_frames_writes_once(tmp_path):
    out = tmp_path / "o"
    paths = lockbox6.write_frames({"energy": pd.DataFrame({"a": [1]}), "peaks": pd.DataFrame({"b": [2]})}, "lockbox6", out)
    assert paths["energy"] == out / "lockbox6_energy.csv" and pd.read_csv(paths["peaks"])["b"].tolist() == [2]
    with pytest.raises(lb.LockboxError, match="exists"):
        lockbox6.write_frames({"energy": pd.DataFrame({"a": [1]})}, "lockbox6", out)


def test_refusal_and_exploratory_frames_carry_the_exploratory_ape(tmp_path):
    sh.image_cell(tmp_path, "lockbox6", "i1", "resnet50", quant="int8-dynamic", e_mJ=60.0)
    cells = _cat(tmp_path)
    e = lockbox6.energy_frame(_pred_rows(), lockbox6.image_truth(cells, derive.derive_all(cells), _qc(cells)))
    r = lockbox6.refusal_frame(e, pd.DataFrame(columns=lockbox6.MISSION_FRAME_COLS))
    assert set(r["id"]) == {"L02"} and set(r["tier"]) == {"refuse"} and (r["reason"] == "int8 refused").all()
    assert r["ape_unrestricted"].iloc[0] == pytest.approx(75 / 60 - 1)
    x = lockbox6.exploratory_frame(e)
    assert set(x["tier"]) == {"refuse", "wide"} and set(x["id"]) == {"L02", "L03"}


# ------------------------------------------------------------------ the scorer end to end on a synthetic freeze

def _sealed_manifest(root: Path, fz: Path, skip=()) -> str:
    """The sealed manifest of the synthetic cells (`sha256sum` lines `<hex>  ./<cell_id>/<file>` of every file, as the EliteBook command writes
    it), copied to the frozen folder; returns its sha256."""
    lines = []
    for f in sorted(p for p in root.rglob("*") if p.is_file() and p.parent.parent.name == "cells" and p.parent.name not in skip):
        lines.append(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  ./{f.parent.name}/{f.name}")
    lines.append(f"{'1' * 64}  ./p7chain.log")
    (fz / lockbox6.FILES["sealed"]).write_text("\n".join(lines) + "\n")
    return hashlib.sha256((fz / lockbox6.FILES["sealed"]).read_bytes()).hexdigest()


def _freeze_dir(tmp_path, monkeypatch, frozen_at=5 * 10**12, sealed="ab" * 32, tiers_ok=True, peak_role="gated", manifest_skip=()):
    """A synthetic frozen folder (the freeze's file names and manifest keys), synthetic cells under a tmp data root, and the seams
    (`_bundle`, `recompute_tiers`, the code pin) replaced: the scorer's own logic runs on real catalogue / derive / QC / trace code."""
    root = tmp_path / "root"
    root.mkdir(parents=True)
    monkeypatch.setenv("ANALYTICS_DATA", str(root))
    sh.image_cell(root, "lockbox6", "l6_a1", "resnet50", e_mJ=100.0, repeat=1)
    sh.image_cell(root, "lockbox6", "l6_a2", "resnet50", e_mJ=120.0, repeat=2)
    sh.image_cell(root, "lockbox6", "l6_i1", "resnet50", quant="int8-dynamic", e_mJ=60.0)
    _m3c(root, "m3_c1", infer_W=8.0)
    _m3c(root, "m3_c2", infer_W=9.0, repeat=2)
    _m3a(root, "m3_a1", camera={"fps_ok": False})                                                   # fails the P5 filters: M3A has no scorable cell
    fz = tmp_path / "frozen"
    fz.mkdir(parents=True)
    pred, mp = _pred_rows(), pd.concat([_mpred(), _mpred("M3A", "core")])
    pred.to_csv(fz / lockbox6.FILES["pred"], index=False)
    mp.to_csv(fz / lockbox6.FILES["mission"], index=False)
    pp = pd.DataFrame([{"holdout": "lockbox6", "id": i, "request": r, "tier": t, "role": ro, "pred_peak_W": w}
                       for i, r, t, ro, w in (("L01", "spec", "blind-supported", "gated", 13.0), ("L01", "timed", "calibrated", "gated", 11.0))]
                      + [{"holdout": "mission3", "id": i, "request": r, "tier": t, "role": "gated", "pred_peak_W": w}
                         for i, r, t, w in (("M3C", "spec", "blind-supported", 16.0), ("M3C", "timed", "calibrated", 14.0))])
    pp.loc[(pp["id"] == "L01") & (pp["request"] == "spec"), "role"] = peak_role
    pp.to_csv(fz / lockbox6.FILES["peaks"], index=False)
    pd.DataFrame({"id": ["L01"]}).to_csv(fz / lockbox6.FILES["expected"], index=False)
    rules = {"margin": 0.25, "llm_calibrated_enabled": False, "int8_enabled": True}
    (fz / lockbox6.FILES["rules"]).write_text(json.dumps(rules))
    sha = lockbox6._sha
    sealed_sha = _sealed_manifest(root, fz, manifest_skip) if sealed else ""
    if not sealed:
        (fz / lockbox6.FILES["sealed"]).unlink(missing_ok=True)
    man = {"frozen_at_ns": frozen_at, "margin": 0.25, "sealed_sha": sealed_sha, "rules": rules, "code": {"files": {}, "dependency_files": {}},
           "rules_json": {"sha256": sha(fz / lockbox6.FILES["rules"])}, "missions": {},
           "predictions": {k: {"sha256": sha(fz / lockbox6.FILES[k])} for k in ("pred", "mission", "peaks", "expected")}}
    (fz / lockbox6.FILES["manifest"]).write_text(json.dumps(man))
    monkeypatch.setattr(lockbox6, "_bundle", lambda m: {"rules": rules})
    cfg = {(r.id, r.request): r.tier for r in pred.itertuples()}
    mis = {("M3C", "spec"): "blind-supported", ("M3C", "timed"): "calibrated", ("M3A", "spec"): "blind-supported", ("M3A", "timed"): "calibrated"}
    if not tiers_ok:
        cfg[("L03", "spec")] = "blind-supported"
    monkeypatch.setattr(lockbox6, "recompute_tiers", lambda *a, **k: (cfg, mis))
    monkeypatch.setattr(checks, "check_code", lambda pin, allow: {"changed_files": [], "relation": "same", "config_changed": False, "commit": "x"})
    monkeypatch.setattr(runlog, "append", lambda rec, *a, **k: None)
    return fz, tmp_path / "out"


import lockbox_checks as checks                                                                         # noqa: E402


def test_score_writes_the_frames_and_the_report(tmp_path, monkeypatch):
    fz, out = _freeze_dir(tmp_path, monkeypatch)
    res = lockbox6.score(7, frozen=fz, out=out)
    for n in ("energy", "missions", "peaks", "refusals", "exploratory"):
        assert (out / f"lockbox6_{n}.csv").is_file()
    assert (out / "mission3_phase_scores.csv").is_file() and (out / "lockbox6.md").is_file()
    e = pd.read_csv(out / "lockbox6_energy.csv").set_index(["id", "request"])
    assert e.loc[("L01", "spec"), "truth"] == pytest.approx(110.0) and e.loc[("L01", "spec"), "role"] == "gated"
    assert e.loc[("L01", "timed"), "p7_2_status"] == "nominal" and e.loc[("L03", "spec"), "role"] == "exploratory"
    m = pd.read_csv(out / "lockbox6_missions.csv")
    c = m[(m["mission"] == "M3C") & (m["request"] == "spec")].set_index("cell_id")
    assert c.loc["m3_c1", "truth_J"] == pytest.approx(36.0, abs=0.05) and c.loc["m3_c2", "truth_J"] == pytest.approx(38.0, abs=0.05) and c["covered"].all()
    a = m[m["mission"] == "M3A"]
    assert len(a) == 2 and a["truth_J"].isna().all()                                                 # the P5 filter left M3A without a cell
    pk = pd.read_csv(out / "lockbox6_peaks.csv")
    assert set(pk["holdout"]) == {"lockbox6", "mission3"} and not pk[(pk["id"] == "L01") & (pk["request"] == "timed")]["covered"].iloc[0]
    assert pk[(pk["id"] == "M3C") & (pk["request"] == "timed")]["p7_2_status"].iloc[0] == "nominal"
    txt = (out / "lockbox6.md").read_text()
    assert txt.startswith("prereg_commit ") and "confirmatory" in txt and "measured sealed before the freeze" in txt
    assert "l6_i1" not in res["dropped"] and any("m3_a1" in c for c, _ in res["dropped"]) and "fps_ok" in txt and "P5-b" in txt and "not met" in txt
    assert "int8 refused" in txt and "Phase-kind errors" in txt
    # the written files are what battery-ready reads: lockbox 6 is scored, the LLM holdout is not
    fr = tiers.read_score_frames(out)
    assert fr["scored"] == {"lockbox6"}


def test_score_is_refused_twice_and_on_a_changed_frozen_file(tmp_path, monkeypatch):
    fz, out = _freeze_dir(tmp_path, monkeypatch)
    with open(fz / lockbox6.FILES["pred"], "a") as fh:
        fh.write("\n")
    with pytest.raises(lb.LockboxError, match="changed since the freeze"):
        lockbox6.score(7, frozen=fz, out=out)
    fz, out = _freeze_dir(tmp_path / "b", monkeypatch)
    lockbox6.score(7, frozen=fz, out=out)
    with pytest.raises(lb.LockboxError, match="lockbox 6 is scored once"):
        lockbox6.score(7, frozen=fz, out=out)


def test_score_refuses_a_changed_code_pin_unless_allowed(tmp_path, monkeypatch):
    fz, out = _freeze_dir(tmp_path, monkeypatch)
    def pinned(pin, allow):
        if not allow:
            raise lb.LockboxError("the scoring code is not the code of `lockbox-predict`")
        return {"changed_files": ["analytics/lockbox6.py"], "relation": "same", "config_changed": False, "commit": "x"}
    monkeypatch.setattr(checks, "check_code", pinned)
    with pytest.raises(lb.LockboxError, match="scoring code"):
        lockbox6.score(7, frozen=fz, out=out)
    res = lockbox6.score(7, allow_code_change=True, frozen=fz, out=out)
    assert res["label"].startswith("EXPLORATORY") and "exploratory" in (out / "lockbox6.md").read_text().splitlines()[0]


def test_score_aborts_on_a_refusal_correctness_difference_and_writes_nothing(tmp_path, monkeypatch):
    fz, out = _freeze_dir(tmp_path, monkeypatch, tiers_ok=False)
    with pytest.raises(lb.LockboxError, match="refusal correctness"):
        lockbox6.score(7, frozen=fz, out=out)
    assert not out.exists()


def test_score_started_before_the_freeze_needs_a_sealed_record(tmp_path, monkeypatch):
    fz, out = _freeze_dir(tmp_path, monkeypatch, sealed="")
    with pytest.raises(lb.LockboxError, match="started before the freeze"):
        lockbox6.score(7, frozen=fz, out=out)
    assert not out.exists()
    fz, out = _freeze_dir(tmp_path / "late", monkeypatch, frozen_at=10**9, sealed="")           # a freeze that precedes every cell is fine unsealed
    assert lockbox6.score(7, frozen=fz, out=out)["label"].startswith("confirmatory")


def test_score_refuses_without_a_freeze_or_without_cells(tmp_path, monkeypatch):
    monkeypatch.setenv("ANALYTICS_DATA", str(tmp_path / "root"))
    with pytest.raises(lb.LockboxError, match="freeze lockbox 6 first"):
        lockbox6.score(7, frozen=tmp_path / "nope", out=tmp_path / "out")
    fz, out = _freeze_dir(tmp_path / "c", monkeypatch)
    import shutil
    shutil.rmtree(tmp_path / "c" / "root" / "mission3")
    with pytest.raises(lb.LockboxError, match="no mission3 cells"):
        lockbox6.score(7, frozen=fz, out=out)


def test_score_honours_p7_exclusions(tmp_path, monkeypatch):
    fz, out = _freeze_dir(tmp_path, monkeypatch)
    ex = tmp_path / "ex.json"
    ex.write_text(json.dumps({"cells": {"l6_a2": {"reason": "ssh login"}}}))
    monkeypatch.setattr(lockbox6, "EXCLUSIONS", ex)
    lockbox6.score(7, frozen=fz, out=out)
    e = pd.read_csv(out / "lockbox6_energy.csv").set_index(["id", "request"])
    assert e.loc[("L01", "spec"), "truth"] == pytest.approx(100.0) and e.loc[("L01", "spec"), "n_cells"] == 1
    assert "l6_a2" in (out / "lockbox6.md").read_text()


def test_score_cli(tmp_path, monkeypatch, capsys):
    fz, out = _freeze_dir(tmp_path, monkeypatch)
    monkeypatch.setattr(lockbox6, "OUT", fz)
    monkeypatch.setattr(lockbox6, "SCORE_OUT", out)
    assert lockbox6.main(["score"]) == 0 and "confirmatory" in capsys.readouterr().out
    assert lockbox6.main(["score"]) == 1 and "scored once" in capsys.readouterr().err


def test_the_helpers_lmhold_will_import_are_public():
    for n in ("holdout_cells", "holdout_qc", "scorable", "image_truth", "mission_frame", "peak_frame", "check_started_after", "refusal_check",
              "write_frames"):
        assert callable(getattr(lockbox6, n)), n


# ------------------------------------------------------------------ real data (skipped until Task 19 copies the sealed holdout)

def test_real_holdout_qc_runs_and_every_configuration_has_a_primary_cell(real_p7):
    cat = data.catalogue()
    cells = lockbox6.holdout_cells(cat, ("lockbox6", "mission3"), lockbox6.load_exclusions())
    q = lockbox6.holdout_qc(cells, derive.derive_all(cells))
    assert len(q) == len(cells) and q["unknown_phases"].eq("").all()
    s = lockbox6.scorable(cells, q, peripheral_filters=True)
    li = s[s["source"] == "lockbox6"]
    pred = pd.read_csv(lockbox6.OUT / lockbox6.FILES["pred"])
    have = {(c.base_model, int(c.imgsz), c.quant) for c in li.itertuples()}
    miss = sorted({f"{r.id} {r.model}@{r.imgsz} {r.quant}" for r in pred.itertuples() if (r.model, int(r.imgsz), r.quant) not in have})
    assert not miss, f"configurations with no scorable cell (re-run before Task 20): {miss}"
    prof = {_n for _n in s[s["source"] == "mission3"]["path"].map(lockbox6._mission_name)}
    assert prof >= set(lockbox6.MISSIONS), f"mission profiles with no scorable cell: {sorted(set(lockbox6.MISSIONS) - prof)}"


def test_recompute_tiers_uses_the_frozen_context_and_rules(tmp_path):
    """`recompute_tiers` on the synthetic R7 bundle of test_r7freeze: spec rows are tiered by `r7freeze.predict_per_image`; refusing int8 (P3-a not
    met) flips an int8 row to refuse, which `refusal_check` then reports against a frozen blind-supported row."""
    from test_r7freeze import synth_bundle
    for d in ("img", "mis"):
        (tmp_path / d).mkdir()
    man = {"timing": {"images": {"dir": str(tmp_path / "img"), "files": {}}, "missions": {"dir": str(tmp_path / "mis"), "files": {}}}}
    pred = _pred_rows().iloc[:1].assign(id="L01", model="shufv2x05", imgsz=224, quant="fp32", request="spec", tier="blind-supported")
    cfg, mis = lockbox6.recompute_tiers(synth_bundle(), man, pred, _mpred().iloc[:0])
    assert cfg == {("L01", "spec"): "blind-supported"} and mis == {}
    lockbox6.refusal_check(pred, cfg)
    i8 = pred.assign(quant="int8", id="L02")
    cfg8, _ = lockbox6.recompute_tiers(synth_bundle(P3_a="not met"), man, i8, _mpred().iloc[:0])
    assert cfg8 == {("L02", "spec"): "refuse"}
    with pytest.raises(lb.LockboxError, match="refusal correctness"):
        lockbox6.refusal_check(i8, cfg8)                                     # the frozen row says blind-supported


# ================================================================== Task 11 fix round 1

# ---- I3 / Ruling 102: every scored cell is provably a sealed cell

def _sealed_cells(tmp_path):
    for i, n in enumerate(("a", "b")):
        sh.image_cell(tmp_path, "lockbox6", n, "resnet50", repeat=i + 1)
    cells = _cat(tmp_path)
    fz = tmp_path / "fz"
    fz.mkdir()
    sha = _sealed_manifest(tmp_path, fz)
    return cells, fz / lockbox6.FILES["sealed"], sha


def test_verify_sealed_cells_accepts_the_sealed_set(tmp_path):
    cells, m, sha = _sealed_cells(tmp_path)
    lockbox6.verify_sealed_cells(cells, m, sha)
    assert m.read_text().splitlines()[0].split("  ")[1].startswith("./")


def test_verify_sealed_cells_refuses_a_tampered_run_meta(tmp_path):
    cells, m, sha = _sealed_cells(tmp_path)
    p = Path(cells.iloc[0]["path"]) / "run_meta.json"
    p.write_text(p.read_text().replace("resnet50", "resnet51", 1))
    with pytest.raises(lb.LockboxError, match=rf"run_meta.json of \['{cells.iloc[0]['cell_id']}'\] differs from the sealed manifest"):
        lockbox6.verify_sealed_cells(cells, m, sha)


def test_verify_sealed_cells_refuses_a_cell_not_in_the_manifest(tmp_path):
    cells, m, sha = _sealed_cells(tmp_path)
    sh.image_cell(tmp_path, "lockbox6", "stranger", "resnet50", repeat=3)
    with pytest.raises(lb.LockboxError, match=r"not in the sealed manifest.*stranger"):
        lockbox6.verify_sealed_cells(_cat(tmp_path), m, sha)


def _set_t0(cell_path, t0):
    f = Path(cell_path) / "run_meta.json"
    d = json.loads(f.read_text())
    d["t0_real_ns"] = t0
    f.write_text(json.dumps(d))


def test_verify_sealed_cells_ruling_106_mix_of_sealed_and_post_freeze_cells(tmp_path):
    cells, m, sha = _sealed_cells(tmp_path)
    t0s = {c.cell_id: int(data.read_meta(c.path)["t0_real_ns"]) for c in cells.itertuples()}
    freeze_at = max(t0s.values()) + 1
    lockbox6.verify_sealed_cells(cells, m, sha, freeze_at)                                        # every cell pre-freeze and sealed
    sh.image_cell(tmp_path, "lockbox6", "late", "resnet50", repeat=3, t0=freeze_at + 10**9)         # measured after the freeze: no entry
    mixed = _cat(tmp_path)
    lockbox6.verify_sealed_cells(mixed, m, sha, freeze_at)
    with pytest.raises(lb.LockboxError, match=r"not in the sealed manifest.*late"):                   # without a freeze time every cell must be sealed
        lockbox6.verify_sealed_cells(mixed, m, sha)
    # a pre-freeze cell missing from the manifest raises
    with pytest.raises(lb.LockboxError, match=r"not in the sealed manifest.*late"):
        lockbox6.verify_sealed_cells(mixed, m, sha, freeze_at + 10**10)
    # a post-freeze cell listed in the manifest raises (the manifest was made after it ran)
    fz2 = tmp_path / "fz2"
    fz2.mkdir()
    sha2 = _sealed_manifest(tmp_path, fz2)
    with pytest.raises(lb.LockboxError, match=r"started after the freeze are listed.*late"):
        lockbox6.verify_sealed_cells(mixed, fz2 / lockbox6.FILES["sealed"], sha2, freeze_at)


def test_score_accepts_a_mix_of_sealed_and_post_freeze_cells_and_refuses_the_two_bad_mixes(tmp_path, monkeypatch):
    fz, out = _freeze_dir(tmp_path, monkeypatch, manifest_skip=("m3_c2",))
    cell = tmp_path / "root" / "mission3" / "cells" / "m3_c2"
    _set_t0(cell, 6 * 10**12)                                                                       # frozen_at is 5e12: measured after the freeze, no entry
    assert lockbox6.score(7, frozen=fz, out=out)["label"].startswith("confirmatory")
    fz, out = _freeze_dir(tmp_path / "b", monkeypatch, manifest_skip=("m3_c2",))                    # pre-freeze cell with no entry
    with pytest.raises(lb.LockboxError, match=r"not in the sealed manifest.*m3_c2"):
        lockbox6.score(7, frozen=fz, out=out)
    fz, out = _freeze_dir(tmp_path / "c", monkeypatch)                                              # post-freeze cell that the manifest lists
    f = tmp_path / "c" / "root" / "mission3" / "cells" / "m3_c2"
    _set_t0(f, 6 * 10**12)
    lines = (fz / lockbox6.FILES["sealed"]).read_text().splitlines()
    lines = [ln for ln in lines if "./m3_c2/run_meta.json" not in ln] + [f"{lockbox6._sha(f / 'run_meta.json')}  ./m3_c2/run_meta.json"]
    (fz / lockbox6.FILES["sealed"]).write_text("\n".join(lines) + "\n")
    mp = fz / lockbox6.FILES["manifest"]
    d = json.loads(mp.read_text())
    d["sealed_sha"] = lockbox6._sha(fz / lockbox6.FILES["sealed"])
    mp.write_text(json.dumps(d))
    with pytest.raises(lb.LockboxError, match=r"started after the freeze are listed.*m3_c2"):
        lockbox6.score(7, frozen=fz, out=out)
    assert not out.exists()


def test_verify_sealed_cells_refuses_a_manifest_whose_sha_differs(tmp_path):
    cells, m, sha = _sealed_cells(tmp_path)
    with pytest.raises(lb.LockboxError, match="sha256 of the sealed manifest"):
        lockbox6.verify_sealed_cells(cells, m, "cd" * 32)
    m.write_text(m.read_text() + f"{'2' * 64}  ./extra/run_meta.json\n")                  # an edited manifest no longer has the frozen sha
    with pytest.raises(lb.LockboxError, match="sha256 of the sealed manifest"):
        lockbox6.verify_sealed_cells(cells, m, sha)
    with pytest.raises(lb.LockboxError, match="does not exist"):
        lockbox6.verify_sealed_cells(cells, m.parent / "gone", sha)


def test_verify_sealed_cells_refuses_an_unparsable_manifest(tmp_path):
    cells, m, sha = _sealed_cells(tmp_path)
    m.write_text("garbage\n")
    with pytest.raises(lb.LockboxError, match="not a sha256sum line"):
        lockbox6.verify_sealed_cells(cells, m, hashlib.sha256(m.read_bytes()).hexdigest())


def test_score_verifies_the_sealed_link_before_deriving(tmp_path, monkeypatch):
    fz, out = _freeze_dir(tmp_path, monkeypatch)
    meta = next((tmp_path / "root" / "lockbox6" / "cells").iterdir()) / "run_meta.json"
    meta.write_text(meta.read_text().replace('"threads": 4', '"threads": 3'))
    monkeypatch.setattr(derive, "derive_all", lambda *a, **k: (_ for _ in ()).throw(AssertionError("derive ran before the sealed check")))
    with pytest.raises(lb.LockboxError, match="differs from the sealed manifest"):
        lockbox6.score(7, frozen=fz, out=out)
    assert not out.exists()


def test_score_refuses_a_cell_that_is_not_sealed_and_a_changed_manifest(tmp_path, monkeypatch):
    fz, out = _freeze_dir(tmp_path, monkeypatch, manifest_skip=("m3_c2",))
    with pytest.raises(lb.LockboxError, match=r"not in the sealed manifest.*m3_c2"):
        lockbox6.score(7, frozen=fz, out=out)
    fz, out = _freeze_dir(tmp_path / "b", monkeypatch)
    with open(fz / lockbox6.FILES["sealed"], "a") as fh:
        fh.write(f"{'3' * 64}  ./x/run_meta.json\n")
    with pytest.raises(lb.LockboxError, match="sha256 of the sealed manifest"):
        lockbox6.score(7, frozen=fz, out=out)


# ---- I1: the exploratory label reaches the frames and battery-ready

def test_an_exploratory_score_labels_the_frames_the_flags_and_the_cli(tmp_path, monkeypatch, capsys):
    import cli
    fz, out = _freeze_dir(tmp_path, monkeypatch)
    monkeypatch.setattr(checks, "check_code", lambda pin, allow: {"changed_files": ["analytics/lockbox6.py"], "relation": "same", "config_changed": False, "commit": "x"})
    res = lockbox6.score(7, allow_code_change=True, frozen=fz, out=out)
    meta = json.loads((out / "lockbox6_score_meta.json").read_text())
    assert meta["exploratory"] is True and "lockbox6.py" in meta["label"]
    fr = tiers.read_score_frames(out)
    assert fr["exploratory"] is True and fr["exploratory_label"].startswith("EXPLORATORY")
    r = tiers.split_flags(fr)
    assert all(v["exploratory"] and "exploratory" in v["note"] and "allow-code-change" in v["note"] for v in r.values())
    assert cli.main(["battery-ready", "--round", "r7", "--scores", str(out)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines and all("exploratory" in ln.lower() for ln in lines)
    assert not any(ln.rstrip().endswith(("true", "false")) for ln in lines)                        # never a bare BATTERY_READY_* = true
    assert res["label"].startswith("EXPLORATORY")


def test_a_confirmatory_score_has_no_exploratory_label(tmp_path, monkeypatch, capsys):
    import cli
    fz, out = _freeze_dir(tmp_path, monkeypatch)
    lockbox6.score(7, frozen=fz, out=out)
    assert json.loads((out / "lockbox6_score_meta.json").read_text())["exploratory"] is False
    fr = tiers.read_score_frames(out)
    assert fr["exploratory"] is False and not any(v["exploratory"] for v in tiers.split_flags(fr).values())
    assert cli.main(["battery-ready", "--round", "r7", "--scores", str(out)]) == 0
    assert "exploratory" not in capsys.readouterr().out.lower()
    (out / "lockbox6_score_meta.json").unlink()                                   # N2: no sidecar -> never confirmatory
    fr = tiers.read_score_frames(out)
    assert fr["exploratory"] is True and all(v["exploratory"] for v in tiers.split_flags(fr).values())
    assert cli.main(["battery-ready", "--round", "r7", "--scores", str(out)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines and all("[EXPLORATORY]" in ln for ln in lines)


# ---- I2: recompute_tiers on the timed request, the mission branch and a tamper

def _fake_timings(monkeypatch, sha="aa"):
    """`calibrated.load_timing` returns one shufv2x05 record whose sha256 is `sha` (the files on disk now)."""
    import dataclasses
    from test_r7freeze import rec
    monkeypatch.setattr(calibrated, "load_timing", lambda path, warns=None, quants=None, **k: {("shufv2x05", 224, "fp32"): dataclasses.replace(rec("shufv2x05"), sha256=sha)})


def _rman(tmp_path, sha="aa"):
    for d in ("img", "mis"):
        (tmp_path / d).mkdir(exist_ok=True)
    f = {"shufv2x05|224|fp32": {"path": "x.json", "sha256": sha}}
    return {"timing": {"images": {"dir": str(tmp_path / "img"), "files": f}, "missions": {"dir": str(tmp_path / "mis"), "files": f}}}


def test_recompute_tiers_timed_request_is_calibrated_per_clock(tmp_path, monkeypatch):
    from test_r7freeze import synth_bundle
    _fake_timings(monkeypatch)
    pred = _pred_rows().iloc[:2].assign(model="shufv2x05", imgsz=224, quant="fp32", id="L01")
    pred.loc[:, "request"] = ["spec", "timed"]
    cfg, _ = lockbox6.recompute_tiers(synth_bundle(), _rman(tmp_path), pred, _mpred().iloc[:0])
    assert cfg == {("L01", "spec"): "blind-supported", ("L01", "timed"): "calibrated"}
    cfg, _ = lockbox6.recompute_tiers(synth_bundle(), _rman(tmp_path), pred.assign(cpu_mhz=[2400, 1500]), _mpred().iloc[:0])
    assert set(cfg) == {("L01", "spec"), ("L01", "timed")}                                       # two clocks are two groups, both tiered


def test_recompute_tiers_mission_branch(tmp_path, monkeypatch):
    from test_r7freeze import synth_bundle
    _fake_timings(monkeypatch)
    prof = {"name": "M3C", "rig": "nov2026", "cpu_mhz": 2400, "fan_mode": "full",
            "phases": [{"kind": "idle", "duration_s": 5}, {"kind": "swap", "model": "shufv2x05", "imgsz": 224},
                       {"kind": "infer", "model": "shufv2x05", "imgsz": 224, "n_images": 5}]}
    idle = {**prof, "name": "IDLE", "phases": [{"kind": "idle", "duration_s": 5}]}
    monkeypatch.setattr(lockbox6, "mission_clocks", lambda: {"M3C": 2400, "IDLE": 2400})
    monkeypatch.setattr(lockbox6, "load_profile_file", lambda n, c: (prof if n == "M3C" else idle, "sha"))
    mp = pd.concat([_mpred("M3C"), _mpred("IDLE")])
    _, mis = lockbox6.recompute_tiers(synth_bundle(), _rman(tmp_path), _pred_rows().iloc[:0], mp)
    assert mis[("M3C", "spec")] == "blind-supported" and mis[("M3C", "timed")] == "calibrated"
    assert mis[("IDLE", "spec")] == "none" and mis[("IDLE", "timed")] == "none"                         # no model phase: tier none, not an error
    lockbox6.refusal_check(mp.rename(columns={"profile": "id"}).assign(tier=lambda d: [mis[(i, r)] for i, r in zip(d["id"], d["request"])]),
                           {(k[0], k[1]): v for k, v in mis.items()})


def test_recompute_tiers_refuses_a_timing_file_changed_since_the_freeze(tmp_path, monkeypatch):
    from test_r7freeze import synth_bundle
    _fake_timings(monkeypatch, sha="bb")                                                           # on disk now
    pred = _pred_rows().iloc[:1].assign(model="shufv2x05", imgsz=224, quant="fp32", request="timed")
    with pytest.raises(lb.LockboxError, match="timing files of .*shufv2x05.* changed since the freeze"):
        lockbox6.recompute_tiers(synth_bundle(), _rman(tmp_path, sha="aa"), pred, _mpred().iloc[:0])     # the manifest says aa


# ---- M2, M3, M6

def test_an_image_cell_with_no_frozen_configuration_is_an_error(tmp_path, monkeypatch):
    fz, out = _freeze_dir(tmp_path, monkeypatch)
    sh.image_cell(tmp_path / "root", "lockbox6", "l6_x", "alexnet", repeat=5)
    _sealed_manifest(tmp_path / "root", fz)
    man = json.loads((fz / lockbox6.FILES["manifest"]).read_text())
    man["sealed_sha"] = hashlib.sha256((fz / lockbox6.FILES["sealed"]).read_bytes()).hexdigest()
    (fz / lockbox6.FILES["manifest"]).write_text(json.dumps(man))
    with pytest.raises(lb.LockboxError, match="l6_x.*no frozen configuration"):
        lockbox6.score(7, frozen=fz, out=out)
    assert not out.exists()


def test_peak_rows_are_checked_against_the_recomputed_tier_and_the_frozen_role(tmp_path, monkeypatch):
    fz, out = _freeze_dir(tmp_path, monkeypatch, peak_role="exploratory")
    with pytest.raises(lb.LockboxError, match="peak row L01/spec"):
        lockbox6.score(7, frozen=fz, out=out)
    pp = pd.read_csv(fz / lockbox6.FILES["peaks"])
    pred, mp = _pred_rows(), _mpred()
    lockbox6.refusal_check(pp.iloc[:0], {})
    ok = {(r.id, r.request): r.tier for r in pred.itertuples()} | {("M3C", "spec"): "blind-supported", ("M3C", "timed"): "calibrated"}
    roles = {(r.id, r.request): r.role for r in pred.itertuples()} | {("M3C", "spec"): "gated", ("M3C", "timed"): "gated"}
    good = pp.assign(role="gated")
    lockbox6.peak_check(good, ok, roles)
    with pytest.raises(lb.LockboxError, match="peak row L01/timed.*tier"):
        lockbox6.peak_check(good, {**ok, ("L01", "timed"): "wide"}, roles)


def test_a_crash_while_writing_leaves_nothing_in_the_output_folder(tmp_path, monkeypatch):
    fz, out = _freeze_dir(tmp_path, monkeypatch)
    real = lockbox6.write_frames
    def crash(frames, prefix, folder):
        real(frames, prefix, folder)
        raise OSError("disk full")
    monkeypatch.setattr(lockbox6, "write_frames", crash)
    with pytest.raises(OSError):
        lockbox6.score(7, frozen=fz, out=out)
    assert not out.exists() or list(out.iterdir()) == []
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".")]                          # no temp folder left behind
    monkeypatch.setattr(lockbox6, "write_frames", real)
    lockbox6.score(7, frozen=fz, out=out)                                                        # a rerun is not blocked by the crash
    assert (out / "lockbox6.md").is_file()


def test_score_docstring_states_the_freeze_after_code_rule():
    d = lockbox6.score.__doc__
    assert "after the last analytics code commit" in d and "uv.lock" in d and "config.toml" in d
