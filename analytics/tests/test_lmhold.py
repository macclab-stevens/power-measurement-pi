"""R7 Phase 7 Task 12 (freeze half): `lmhold.py freeze` on a synthetic LM fit, synthetic timing files and the synthetic R7 bundle of
test_r7freeze: refusals, the row-status table row by row under four rule sets, the numbers, P7-2 status, peaks, the manifest, the
CLI, and (real_v7) the real LM, the real holdout timing files and the real rules. No real freeze runs here: every output folder is
a tmp_path."""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import lm
import lmhold
import lockbox as lb
import lockbox4
import lockbox6
import mission
import r7freeze
import runlog
import synth_holdout as sh
import tiers
from test_lockbox4 import _lm_json
from test_r7freeze import synth_bundle

REG_CFGS, REG_GENS, _ = lmhold.registry()
SPEC_BLIND = {"danube3-500m", "llama-160m", "gemma-3-1b"}          # P7-1 expected support (the freeze computes it; qwen3 is wide)
PRE_CAL, DEC_CAL = (2.0, 10.0), (1.5, 3.0)                          # (scale, offset_ms) of the fixture calibration, per mode
P7_2 = [{"holdout": "lockbox6", "timing_end": "2026-12-04T22:00", "monsoon_start": "2026-12-05T02:00", "monsoon_end": "2026-12-05T10:00"},
        {"holdout": "mission3", "timing_end": "2026-12-04T22:00", "monsoon_start": "2026-12-05T02:00", "monsoon_end": "2026-12-05T10:00"},
        {"holdout": "lmhold", "timing_end": "2026-12-04T22:00", "monsoon_start": "2026-12-05T02:00", "monsoon_end": "2026-12-05T10:00"},
        {"holdout": "lmgen", "timing_end": "2026-12-05T03:10", "monsoon_start": "2026-12-05T04:00", "monsoon_end": "2026-12-05T10:00"}]
STARTED = "2026-12-03T10:00:00+00:00"                                # the fixture timing files' started_utc: before every timing_end of P7_2
SET_ALL = {}
SET_REAL = {"P4_a": "not met"}                                      # the real exit file: P4-a not met, P4-b and P4-c met
SET_NOCAL = {"P4_c": "not met"}
SET_NONE = {"P4_a": "not met", "P4_b": "not met", "P4_c": "not met"}


def raw_ms(i: int, mode: str, seq: int) -> float:
    """The fixture timing frame mean of configuration index `i`: prefill 3 + i ms per token, decode 40 + 2 i ms per token."""
    return (3.0 + i) * seq if mode == "prefill" else 40.0 + 2.0 * i


def write_timing(d: Path, skip=()) -> None:
    d.mkdir(parents=True, exist_ok=True)
    for i, (cid, stem, quant, seq, mhz) in enumerate(REG_CFGS):
        for mode in ("prefill", "decode"):
            if (cid, mode) in skip or cid in skip:
                continue
            (d / f"{stem}_{quant}_s{seq}_cpu{mhz}_{mode}_t4_b1.json").write_text(json.dumps({
                "schema": "r7-timing-1", "model": f"hf-config:{stem}", "task": "lm", "mode": mode, "seq": seq, "gen": 32, "quant": quant,
                "threads": 4, "batch": 1, "cpu_mhz_requested": mhz, "arm_mhz_max": mhz, "refused": False,
                "latency_ms_per_frame": {"mean": raw_ms(i, mode, seq), "n": 5}, "started_utc": STARTED}))


def cal_token_ms(i: int, mode: str, seq: int) -> float:
    s, o = PRE_CAL if mode == "prefill" else DEC_CAL
    return (s * raw_ms(i, mode, seq) + o) / (seq if mode == "prefill" else 1)


def p7_status(rows) -> dict:
    return {r["holdout"]: r7freeze.p7_2_status(r["timing_end"], r["monsoon_start"], r["monsoon_end"]) for r in rows}


def freeze_man(base, frozen, calp, lm_model, status) -> dict:
    """The records of the Task 10 freeze manifest that the LLM freeze verifies (Ruling 99): lm_model.json, lm_table.csv, the peak model, matrix_v8.py,
    the holdout HF configs and G1-G3 profiles (`lmhold_inputs`), the sealed sha and the P7-2 statuses."""
    sha = lmhold.runlog.file_hash
    rec = lambda p: {"path": str(p), "sha256": sha(p)}                                  # noqa: E731
    lmj = Path(lm.R7_LM_JSON)
    host_cfgs, host_gens, mpath = lmhold.registry()
    return {"inputs": {"lm_model": rec(lmj), "lm_table": rec(lmj.parent / json.loads(lmj.read_text())["lm_table"])},
            "peak_model": rec(frozen / "peak_model_r7.csv"), "matrix_v8": rec(mpath), "sealed_sha": "ab" * 32, "p7_2_status": dict(status),
            "lmhold_inputs": {"hf_config": {s: rec(lm.CONFIG_DIR / f"{s}.json") for s in lmhold.pin_stems(host_cfgs)},
                              "profiles": {g[0]: rec(lmhold.MISSION_DIR / f"{g[0]}.json") for g in host_gens}}}


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A factory: world(**exit_status) builds the synthetic inputs of one freeze and returns a namespace of paths."""
    n = []

    def make(skip=(), p7_2=P7_2, **status):
        base = tmp_path / f"w{len(n)}"                                          # one directory per call: a test may build two worlds
        n.append(base)
        (base / "data").mkdir(parents=True)
        monkeypatch.setenv("ANALYTICS_DATA", str(base / "data"))
        lm_model = _lm_json(base, monkeypatch, ok=status.get("P4_c", "met") == "met")
        bundle = synth_bundle(**status)
        frozen, out = base / "frozen", base / "frozen_llm"
        frozen.mkdir(exist_ok=True)
        (frozen / "rules.json").write_text(json.dumps(bundle["rules"]))
        peak = pd.DataFrame([{"family": f, "kind": k, "r_p99_10ms": 1.1, "r_max_1ms": r, "n_cells": 10}
                             for f, k, r in (("llm", "prefill", 1.4), ("llm", "decode", 1.2), ("*", "prefill", 1.5), ("*", "decode", 1.3))])
        peak.to_csv(frozen / "peak_model_r7.csv", index=False)
        tdir = base / "timing"
        write_timing(tdir, skip)
        calp = base / "lm_cal.json"
        calp.write_text(json.dumps({"schema": lm.LM_CAL_SCHEMA, "modes": {m: {"scale": s, "offset_ms": o, "rel": 0.05, "n": 30}
                                                                          for m, (s, o) in (("prefill", PRE_CAL), ("decode", DEC_CAL))}}))
        bundle["calibration"] = {**bundle["calibration"], "lm": {"path": str(calp), "sha256": lm.load_lm_timing_calibration(calp)["sha256"]}}
        bundle["man"] = freeze_man(base, frozen, calp, lm_model, status=p7_status(p7_2))
        monkeypatch.setattr(lmhold, "OUT", out)
        monkeypatch.setattr(lmhold, "FROZEN", frozen)
        monkeypatch.setattr(r7freeze, "load_bundle", lambda manifest=None: bundle)
        log = []
        monkeypatch.setattr(lmhold.runlog, "append", lambda rec, path=None: log.append(rec) or rec)
        return type("W", (), {"base": base, "out": out, "frozen": frozen, "tdir": tdir, "cal": calp, "bundle": bundle, "lm": lm_model, "log": log,
                              "p7_2": p7_2, "args": dict(timing_lm=tdir, lm_calibration=calp, p7_2=p7_2)})
    return make


def run(w, **kw):
    return lmhold.freeze(**{**w.args, **kw})


# ------------------------------------------------------------------ refusals

def test_registry_is_the_pre_registered_one():
    assert [c[0] for c in REG_CFGS] == [f"H{i:02d}" for i in range(1, 13)] and len({c[1] for c in REG_CFGS}) == 4
    assert [g[0] for g in REG_GENS] == ["G1", "G2", "G3"]


def test_refuses_when_lmhold_cells_exist(world):
    w = world()
    (w.base / "data" / "lmhold" / "cells" / "lmhold_x_r01").mkdir(parents=True)
    with pytest.raises(lb.LockboxError, match="lmhold cells already exist"):
        run(w)
    assert not w.out.exists()


@pytest.mark.parametrize("name", lmhold.OUT_NAMES)
def test_refuses_when_a_frozen_llm_file_exists(world, name):
    w = world()
    w.out.mkdir()
    (w.out / name).write_text("x")
    with pytest.raises(lb.LockboxError, match="committed record"):
        run(w)


@pytest.mark.parametrize("name", ["rules.json", "peak_model_r7.csv"])
def test_refuses_without_the_cnn_vit_freeze(world, name):
    w = world()
    (w.frozen / name).unlink()
    with pytest.raises(lb.LockboxError, match="run the CNN / ViT freeze"):
        run(w)
    assert not w.out.exists()


def test_refuses_a_peak_model_without_the_llm_kinds(world):
    w = world()
    pd.read_csv(w.frozen / "peak_model_r7.csv").query("kind == 'infer' or family == 'x'").to_csv(w.frozen / "peak_model_r7.csv", index=False)
    w.bundle["man"]["peak_model"]["sha256"] = lmhold.runlog.file_hash(w.frozen / "peak_model_r7.csv")     # the pin follows the edit: the gap is what refuses
    with pytest.raises(lb.LockboxError, match="no row for kind prefill"):
        run(w)
    assert not (w.out / "lmhold_predictions.csv").exists()


def test_refuses_a_margin_other_than_the_frozen_one(world):
    w = world()
    with pytest.raises(lb.LockboxError, match="one margin per freeze"):
        run(w, margin=0.3)


def test_refuses_a_foreign_rules_file_and_a_bundle_with_other_rules(world):
    w = world()
    (w.frozen / "rules.json").write_text(json.dumps({"schema": "nope"}))
    with pytest.raises(lb.LockboxError, match="unreadable or not a"):
        run(w)
    w = world()
    (w.frozen / "rules.json").write_text(json.dumps(synth_bundle(P4_a="not met")["rules"]))
    with pytest.raises(lb.LockboxError, match="bundle's rules differ"):
        run(w)


def test_refuses_lm_model_missing_or_disagreeing_with_the_rules(world, monkeypatch, tmp_path):
    w = world()
    monkeypatch.setattr(lm, "R7_LM_JSON", tmp_path / "nowhere" / "lm_model.json")
    with pytest.raises(lb.LockboxError, match="R7 LM is missing"):
        run(w)
    w = world()
    (w.frozen / "rules.json").write_text(json.dumps({**w.bundle["rules"], "llm_calibrated_enabled": False}))
    w.bundle["rules"]["llm_calibrated_enabled"] = False                       # the bundle agrees with the file; lm_model.json (P4-c met) does not
    with pytest.raises(lb.LockboxError, match="calibrated_ok"):
        run(w)


def test_refuses_missing_calibration_timing_and_p7_2(world, tmp_path, monkeypatch):
    w = world()
    with pytest.raises(lb.LockboxError, match="unreadable or invalid"):
        run(w, lm_calibration=tmp_path / "missing.json")
    with pytest.raises(lb.LockboxError):                                       # a missing folder
        run(w, timing_lm=tmp_path / "no_such_timing")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(lb.LockboxError, match="no usable LM timing"):
        run(w, timing_lm=empty)
    for rows, match in (([r for r in P7_2 if r["holdout"] != "lmgen"], "no row for lmgen"), ([], "need a list"),
                        ([{**P7_2[2], "monsoon_start": "2026-12-05T02:00+00:00"}, *P7_2[3:]], "unusable")):
        with pytest.raises(lb.LockboxError, match=match):
            run(w, p7_2=rows)
    w.bundle["man"].pop("p7_2_status")
    with pytest.raises(lb.LockboxError, match="no P7-2 timestamps"):
        run(w, p7_2=None)
    assert not w.out.exists()                                                  # no refusal wrote anything


def test_p7_2_defaults_to_the_cnn_vit_manifest_statuses_and_accepts_a_json_file(world, tmp_path):
    """Task 10's manifest records `p7_2_status` ({holdout: status}), not the timestamps: the default reads those statuses (timing_end is then not
    cross-checked, and the manifest says so); explicit rows must agree with them."""
    w = world()
    m = run(w, p7_2=None)["manifest"]
    assert m["p7_2_status"] == {"lockbox6": "nominal", "mission3": "nominal", "lmhold": "nominal", "lmgen": "not met"}
    assert m["p7_2"] == [] and m["p7_2_timing_end_checked"] is False
    f = tmp_path / "p7_2.json"
    f.write_text(json.dumps({"p7_2": P7_2}))
    shutil.rmtree(w.out)
    m2 = run(w, p7_2=str(f))["manifest"]
    assert m2["p7_2_status"] == m["p7_2_status"] and m2["p7_2_timing_end_checked"] is True and len(m2["p7_2"]) == 4


def test_p7_2_default_refuses_a_manifest_without_the_two_statuses(world):
    w = world()
    w.bundle["man"]["p7_2_status"] = {"lockbox6": "met", "mission3": "met"}
    with pytest.raises(lb.LockboxError, match="no P7-2 status for lmhold, lmgen"):
        run(w, p7_2=None)
    del w.bundle["man"]["p7_2_status"]
    with pytest.raises(lb.LockboxError, match="no P7-2 timestamps"):
        run(w, p7_2=None)
    assert not w.out.exists()


def test_explicit_p7_2_rows_must_agree_with_the_manifest_statuses(world):
    w = world()
    rows = [{**r, "timing_end": "2026-12-03T12:00"} if r["holdout"] == "lmhold" else r for r in P7_2]       # "met" here, "nominal" in the manifest
    with pytest.raises(lb.LockboxError, match="lmhold.*met.*manifest.*nominal"):
        run(w, p7_2=rows)
    assert not w.out.exists()


def test_duplicate_p7_2_rows_raise(world):
    w = world()
    with pytest.raises(lb.LockboxError, match="two rows for lmhold"):
        run(w, p7_2=[*P7_2, {**P7_2[2], "timing_end": "2026-12-03T12:00"}])
    assert not w.out.exists()


@pytest.mark.parametrize("holdout,end", [("lmhold", "2026-12-03T09:00"), ("lmgen", "2026-12-03T09:59")])
def test_timing_end_before_the_latest_timing_file_start_is_refused(world, holdout, end):
    w = world()
    rows = [{**r, "timing_end": end, "monsoon_start": "2026-12-05T02:00"} if r["holdout"] == holdout else r for r in P7_2]
    with pytest.raises(lb.LockboxError, match=f"{holdout}.*timing_end.*before.*started_utc"):
        run(w, p7_2=rows)
    assert not w.out.exists()


def test_timing_end_is_checked_per_holdout_against_its_own_records(world, tmp_path):
    """lmhold is checked against the H01-H12 files, lmgen against those G1-G3 use: a later file for a configuration only G2 uses moves lmgen's bound."""
    w = world()
    f = next(w.tdir.glob("gemma-3-1b_fp32_s128_cpu2000_prefill_*.json"))            # H12 = G2's timing
    d = json.loads(f.read_text())
    d["started_utc"] = "2026-12-05T03:30:00+00:00"                                   # after lmgen's timing_end 03:10, before nothing else
    f.write_text(json.dumps(d))
    with pytest.raises(lb.LockboxError, match="lmhold.*timing_end"):                  # H12 belongs to both holdouts
        run(w)


# ------------------------------------------------------------------ Ruling 99: pins against the CNN / ViT manifest

def _break(w, what):
    m = w.bundle["man"]
    if what == "lm_model":
        m["inputs"]["lm_model"]["sha256"] = "0" * 64
    elif what == "lm_table":
        m["inputs"]["lm_table"]["sha256"] = "0" * 64
    elif what == "peak_model":
        m["peak_model"]["sha256"] = "0" * 64
    elif what == "matrix_v8":
        m["matrix_v8"]["sha256"] = "0" * 64
    elif what.startswith("hf_config/"):
        m["lmhold_inputs"]["hf_config"][what.split("/")[1]]["sha256"] = "0" * 64
    elif what.startswith("profile/"):
        m["lmhold_inputs"]["profiles"][what.split("/")[1]]["sha256"] = "0" * 64


PINS = ["lm_model", "lm_table", "peak_model", "matrix_v8", *[f"hf_config/{s}" for s in ("danube3-500m", "llama-160m", "qwen3-0.6b", "gemma-3-1b")],
        *[f"profile/G{i}" for i in (1, 2, 3)]]


@pytest.mark.parametrize("pin", PINS)
def test_freeze_refuses_an_input_that_differs_from_the_cnn_vit_manifest_record(world, pin):
    w = world()
    _break(w, pin)
    with pytest.raises(lb.LockboxError, match=r"differs from the CNN / ViT freeze manifest.*" + pin.split("/")[-1]):
        run(w)
    assert not w.out.exists()


@pytest.mark.parametrize("pin", ["inputs", "peak_model", "matrix_v8", "lmhold_inputs"])
def test_freeze_refuses_a_manifest_without_a_record(world, pin):
    w = world()
    del w.bundle["man"][pin]
    with pytest.raises(lb.LockboxError, match=f"no record.*{pin}"):
        run(w)
    assert not w.out.exists()


def test_freeze_refuses_a_manifest_without_the_holdout_stem_or_profile_record(world):
    w = world()
    del w.bundle["man"]["lmhold_inputs"]["hf_config"]["gemma-3-1b"]
    with pytest.raises(lb.LockboxError, match="no record.*hf_config/gemma-3-1b"):
        run(w)
    w = world()
    del w.bundle["man"]["lmhold_inputs"]["profiles"]["G2"]
    with pytest.raises(lb.LockboxError, match="no record.*profile G2"):
        run(w)


def test_freeze_pins_the_training_stem_configs(world):
    w = world()
    stem = sorted(r7freeze.LM_TRAIN_STEMS)[0]
    assert stem in w.bundle["man"]["lmhold_inputs"]["hf_config"]
    del w.bundle["man"]["lmhold_inputs"]["hf_config"][stem]
    with pytest.raises(lb.LockboxError, match=f"no record.*hf_config/{stem}"):
        run(w)
    assert set(lockbox6.lmhold_input_records()["hf_config"]) >= set(r7freeze.LM_TRAIN_STEMS)


def test_freeze_lists_every_mismatch_not_just_the_first(world):
    w = world()
    _break(w, "lm_model")
    _break(w, "matrix_v8")
    with pytest.raises(lb.LockboxError) as e:
        run(w)
    assert "lm_model" in str(e.value) and "matrix_v8" in str(e.value)


def test_a_changed_input_file_is_caught_not_only_a_changed_record(world):
    w = world()
    p = lmhold.MISSION_DIR / "G1.json"
    sha = w.bundle["man"]["lmhold_inputs"]["profiles"]["G1"]["sha256"]
    assert sha == lmhold.runlog.file_hash(p)                                   # the fixture's record is the live file's
    w.bundle["man"]["peak_model"]["sha256"] = lmhold.runlog.file_hash(w.frozen / "rules.json")     # another file's sha
    with pytest.raises(lb.LockboxError, match="peak_model"):
        run(w)


def test_freeze_asserts_the_bundle_has_a_calibration_lm_record(world):
    w = world()
    w.bundle["calibration"]["lm"] = None
    with pytest.raises(lb.LockboxError, match="calibration.lm"):
        run(w)
    assert not w.out.exists()


def test_freeze_refuses_an_lm_calibration_that_differs_from_the_bundle_record(world, tmp_path):
    w = world()
    other = tmp_path / "other_cal.json"
    other.write_text(json.dumps({"schema": lm.LM_CAL_SCHEMA, "modes": {m: {"scale": s + 0.1, "offset_ms": o, "rel": 0.05, "n": 30}
                                                                       for m, (s, o) in (("prefill", PRE_CAL), ("decode", DEC_CAL))}}))
    with pytest.raises(lb.LockboxError, match="differs from the frozen"):
        run(w, lm_calibration=other)
    assert not w.out.exists()


def test_freeze_records_the_sealed_sha_and_refuses_a_manifest_without_one(world):
    w = world()
    assert run(w)["manifest"]["sealed_sha"] == "ab" * 32
    w = world()
    w.bundle["man"]["sealed_sha"] = ""
    with pytest.raises(lb.LockboxError, match="sealed_sha"):
        run(w)


def test_a_timing_record_with_an_uncalibrated_mode_is_refused_and_listed(world):
    """A calibration with no `decode` map leaves decode raw: the record is not calibrated, so no timed row is gated on it (Minor 3)."""
    w = world()
    w.cal.write_text(json.dumps({"schema": lm.LM_CAL_SCHEMA, "modes": {"prefill": {"scale": 2.0, "offset_ms": 10.0, "rel": 0.05, "n": 30}, "decode": None}}))
    w.bundle["calibration"]["lm"] = {"path": str(w.cal), "sha256": lm.load_lm_timing_calibration(w.cal)["sha256"]}
    out = run(w)
    assert not len(out["pred"][out["pred"]["request"] == "timed"]) and len(out["pred"][out["pred"]["request"] == "spec"]) == 24
    absent = out["manifest"]["no_timed_request"]
    assert len(absent) == 12 + 3 and all("not calibrated" in a for a in absent)
    g = out["gen"]
    assert not len(g[g["request"] == "timed"]) and out["manifest"]["counts"]["timed_rows"] == 0


# ------------------------------------------------------------------ the row-status table, row by row

def expected(stem: str, request: str, rules: dict) -> tuple:
    """(tier, role) of a configuration row from the P7-4 / P7-5 table, written out by hand."""
    if request == "spec":
        if stem in SPEC_BLIND:
            return tiers.BLIND, "gated" if rules["llm_blind_candidate"] else "exploratory"
        return tiers.WIDE, "exploratory"
    return (tiers.CALIBRATED, "gated") if rules["llm_calibrated_enabled"] else (tiers.REFUSE, "exploratory")


@pytest.mark.parametrize("status,blind,cal", [(SET_ALL, True, True), (SET_REAL, False, True), (SET_NOCAL, True, False), (SET_NONE, False, False)])
def test_row_status_table_under_four_rule_sets(world, status, blind, cal):
    w = world(**status)
    out = run(w)
    rules = json.loads((w.frozen / "rules.json").read_text())
    assert (rules["llm_blind_candidate"], rules["llm_calibrated_enabled"]) == (blind, cal)
    pred = out["pred"]
    assert len(pred) == 12 * 2 * 2 and set(pred["phase"]) == {"prefill", "decode"}
    for r in pred.itertuples():
        tier, role = expected(r.model, r.request, rules)
        assert (r.tier, r.role) == (tier, role), (r.id, r.request, r.phase)
        assert r.quote_tier == (tiers.REFUSE if r.request == "spec" or not cal else tiers.CALIBRATED)
        assert r.group == "llm" and r.holdout == "lmhold" and r.threads == 4 and r.gen == 32
    spec = pred[pred["request"] == "spec"]
    assert set(spec["quote_reason"]) == {tiers.LLM_BLIND_REFUSE}                     # Ruling 33: every spec LLM row is refused by the quote path
    cand = spec[(spec["tier"] == tiers.BLIND) & (not blind)]
    assert cand["reason"].str.contains("candidate").all() and len(cand) == (0 if blind else 2 * 9)
    assert out["manifest"]["counts"]["gated"] == int((pred["role"] == "gated").sum()) == 2 * (9 * blind + 12 * cal)
    assert out["manifest"]["expected_support_mismatch"] == {}                       # danube3 / llama-160m / gemma-3-1b blind, qwen3 wide


@pytest.mark.parametrize("status,blind,cal", [(SET_ALL, True, True), (SET_REAL, False, True), (SET_NOCAL, True, False), (SET_NONE, False, False)])
def test_generate_missions_under_four_rule_sets(world, status, blind, cal):
    w = world(**status)
    g = run(w)["gen"]
    tot = g[g["label"] == lockbox4.TOTAL].set_index(["profile", "request"])
    assert len(tot) == 6 and set(g["group"]) == {"llm"} and set(g["holdout"]) == {"lmgen"}
    for (name, request), r in tot.iterrows():
        assert r["complete"] == (request == "spec" or cal)
        assert r["tier"] == {("spec", True): tiers.BLIND, ("timed", True): tiers.CALIBRATED}.get((request, bool(r["complete"])), tiers.REFUSE)
        gated = r["complete"] and ((request == "spec" and blind) or (request == "timed" and cal))
        assert r["role"] == ("gated" if gated else "exploratory"), (name, request)
        assert r["quote_tier"] == (tiers.CALIBRATED if request == "timed" and cal else tiers.REFUSE)      # the quote path refuses blind LLM missions
        assert np.isfinite(r["E_J"]) and r["E_J"] > 0 and r["lo_J"] < r["E_J"] < r["hi_J"]
        assert r["E_J_unrestricted"] > 0 and r["numbers_from"] == ("frozen" if r["complete"] else "unrestricted")
        assert r["p7_2_status"] == ("not met" if request == "timed" else lmhold.NOT_APPLICABLE)
    if not cal:                                                                 # refused: the frozen numbers are the unrestricted calibrated ones
        t = tot.xs("timed", level="request")
        assert (t["E_J_unrestricted"] == t["E_J"]).all() and (t["tier"] == tiers.REFUSE).all()


def test_unrestricted_numbers_do_not_depend_on_the_rules(world, tmp_path):
    a = run(world())["gen"]
    ta = a[(a["label"] == lockbox4.TOTAL)].set_index(["profile", "request"])
    b = run(world(**SET_NOCAL))["gen"]
    tb = b[(b["label"] == lockbox4.TOTAL)].set_index(["profile", "request"])
    np.testing.assert_allclose(tb["E_J_unrestricted"], ta["E_J_unrestricted"])
    np.testing.assert_allclose(tb["E_J"], ta["E_J"])                                    # numbers_from "unrestricted" gives the calibrated mission
    assert (ta["numbers_from"] == "frozen").all() and set(tb.xs("timed", level="request")["numbers_from"]) == {"unrestricted"}


# ------------------------------------------------------------------ the numbers

def test_config_rows_numbers_band_and_status(world):
    w = world()
    pred = run(w)["pred"]
    band = w.lm.band_
    for i, (cid, stem, quant, seq, mhz) in enumerate(REG_CFGS):
        p = w.lm.predict(stem, quant, seq, mhz, 4)
        for ph in ("prefill", "decode"):
            s = pred[(pred["id"] == cid) & (pred["request"] == "spec") & (pred["phase"] == ph)].iloc[0]
            assert s["pred_ms_per_token"] == pytest.approx(p[f"{ph}_ms_per_token"]) and s["pred_P_W"] == pytest.approx(p[f"{ph}_P_W"])
            assert s["pred_mJ_per_token"] == pytest.approx(p[f"{ph}_mJ_per_token"])
            assert (s["lo_mJ_per_token"], s["hi_mJ_per_token"]) == pytest.approx((s["pred_mJ_per_token"] * (1 - band), s["pred_mJ_per_token"] * (1 + band)))
            assert s["pred_unrestricted_mJ_per_token"] == s["pred_mJ_per_token"] and s["p7_2_status"] == lmhold.NOT_APPLICABLE
            assert s["config_key"] == f"{stem}|{quant}|{seq}|32|{mhz}|4" and "not in training data" in s["flags"]
            t = pred[(pred["id"] == cid) & (pred["request"] == "timed") & (pred["phase"] == ph)].iloc[0]
            ms = cal_token_ms(i, ph, seq)                           # the timing record mapped through the affine calibration, per token
            assert t["pred_ms_per_token"] == pytest.approx(ms) and t["pred_P_W"] == pytest.approx(p[f"{ph}_P_W"])    # the power stays the model's
            assert t["pred_mJ_per_token"] == pytest.approx(ms * p[f"{ph}_P_W"])
            assert t["p7_2_status"] == "nominal"
            assert "LM timing calibrated (" in t["flags"] and mission.LM_CALIBRATED_BAND in t["flags"] and t["band_source"] == "lomo"


def test_timed_prefill_is_per_request_and_decode_per_token_ruling_68a(world):
    """The Pi record's prefill latency is a per-request frame time and its decode latency a per-token one: the prefill rate is /seq."""
    w = world()
    pred = run(w)["pred"]
    r = pred[(pred["id"] == "H01") & (pred["request"] == "timed")].set_index("phase")
    assert r.loc["prefill", "pred_ms_per_token"] == pytest.approx((PRE_CAL[0] * raw_ms(0, "prefill", 256) + PRE_CAL[1]) / 256)
    assert r.loc["decode", "pred_ms_per_token"] == pytest.approx(DEC_CAL[0] * raw_ms(0, "decode", 256) + DEC_CAL[1])


def test_p7_2_status_per_holdout_on_timed_rows(world):
    w = world()
    out = run(w)
    t = out["pred"][out["pred"]["request"] == "timed"]
    assert set(t["p7_2_status"]) == {"nominal"} and set(out["pred"][out["pred"]["request"] == "spec"]["p7_2_status"]) == {lmhold.NOT_APPLICABLE}
    g = out["gen"]
    assert set(g[g["request"] == "timed"]["p7_2_status"]) == {"not met"} and set(g[g["request"] == "spec"]["p7_2_status"]) == {lmhold.NOT_APPLICABLE}
    assert set(out["peaks"][out["peaks"]["request"] == "timed"]["p7_2_status"]) == {"nominal", "not met"}
    assert out["manifest"]["p7_2_status"] == {"lockbox6": "nominal", "mission3": "nominal", "lmhold": "nominal", "lmgen": "not met"}
    met = [{**r, "timing_end": "2026-12-03T12:00"} if r["holdout"] == "lmhold" else r for r in P7_2]
    shutil.rmtree(w.out)
    w.bundle["man"]["p7_2_status"]["lmhold"] = "met"                         # the manifest of that freeze would say so
    t2 = run(w, p7_2=met)["pred"]
    assert set(t2[t2["request"] == "timed"]["p7_2_status"]) == {"met"}


def test_a_missing_timing_record_means_no_timed_request(world):
    w = world(skip=({("H06", "decode"), "H12"}))
    out = run(w)
    pred = out["pred"]
    assert not len(pred[(pred["id"] == "H06") & (pred["request"] == "timed")]) and len(pred[(pred["id"] == "H06") & (pred["request"] == "spec")]) == 2
    assert not len(pred[(pred["id"] == "H12") & (pred["request"] == "timed")])
    absent = out["manifest"]["no_timed_request"]
    assert any(a.startswith("H06 timed") and "one mode missing" in a for a in absent) and any(a.startswith("H12 timed") for a in absent)
    g = out["gen"]
    assert not len(g[(g["profile"] == "G2") & (g["request"] == "timed")]) and len(g[(g["profile"] == "G2") & (g["request"] == "spec")])
    assert any(a.startswith("G2 timed") for a in absent)                      # G2 is gemma-3-1b fp32 128 @2000 = H12's timing


def test_generate_mission_matches_a_direct_composition(world):
    w = world()
    g = run(w)["gen"]
    name, mhz, stem, quant, seq, gen = REG_GENS[2]                              # G3: llama-160m fp32 256 / 128 @2400
    prof = mission.expand_profile(json.loads((lmhold.MISSION_DIR / f"{name}.json").read_text()), mhz, "full", "nov2026", "swap", quant=quant)
    spec = r7freeze.predict_mission(prof, w.bundle, lm=w.lm, request="spec", llm_blind_candidate=True)
    row = g[(g["profile"] == name) & (g["request"] == "spec") & (g["label"] == lockbox4.TOTAL)].iloc[0]
    assert row["E_J"] == pytest.approx(spec["E_J"]) and row["tier"] == spec["mission_tier"] == tiers.BLIND
    lmt = lm.load_lm_timing(w.tdir, [], calibration=lm.load_lm_timing_calibration(w.cal))
    timed = r7freeze.predict_mission(prof, w.bundle, lm=w.lm, request="timed", lm_timings=lmt)
    trow = g[(g["profile"] == name) & (g["request"] == "timed") & (g["label"] == lockbox4.TOTAL)].iloc[0]
    assert trow["E_J"] == pytest.approx(timed["E_J"]) and trow["tier"] == timed["mission_tier"] == tiers.CALIBRATED
    assert "LM timing calibrated (" in trow["flags"] and trow["numbers_from"] == "frozen"
    gen_rows = g[(g["profile"] == name) & (g["request"] == "timed") & (g["kind"] == "generate")]
    assert len(gen_rows) == 1 and gen_rows.iloc[0]["model"] == "hf-config:llama-160m"


def test_peaks_are_mean_power_times_the_frozen_ratio(world):
    w = world()
    out = run(w)
    pk = out["peaks"]
    c = pk[pk["holdout"] == "lmhold"]
    assert len(c) == 12 * 2 * 2 and set(c["family"]) == {"llm"}
    pred = out["pred"].set_index(["id", "request", "phase"])
    for r in c.itertuples():
        assert r.pred_mean_W == pred.loc[(r.id, r.request, r.phase), "pred_P_W"]
        assert r.pred_peak_W == pytest.approx(r.pred_mean_W * {"prefill": 1.4, "decode": 1.2}[r.phase]) and r.r_max_1ms == {"prefill": 1.4, "decode": 1.2}[r.phase]
        assert (r.tier, r.role) == tuple(pred.loc[(r.id, r.request, r.phase), ["tier", "role"]])
    m = pk[pk["holdout"] == "lmgen"]
    assert sorted(set(m["id"])) == ["G1", "G2", "G3"] and (m["phase"] == "mission").all() and (m["pred_peak_W"] > m["pred_mean_W"]).all()


# ------------------------------------------------------------------ outputs and manifest

def test_files_columns_manifest_and_runlog(world):
    w = world(**SET_REAL)
    out = run(w)
    assert sorted(p.name for p in w.out.iterdir()) == sorted(lmhold.OUT_NAMES)
    assert list(pd.read_csv(w.out / "lmhold_predictions.csv").columns) == lmhold.PRED_COLS
    assert list(pd.read_csv(w.out / "lmgen_predictions.csv").columns) == lmhold.GEN_COLS
    assert list(pd.read_csv(w.out / "lmhold_peak_predictions.csv").columns) == lmhold.PEAK_COLS
    assert set(lockbox4.MISSION_COLS) <= set(lmhold.GEN_COLS) and len(pd.read_csv(w.out / "lmhold_predictions.csv")) == 48
    for n in ("lmhold_predictions.csv", "lmgen_predictions.csv", "lmhold_peak_predictions.csv"):       # a status survives the CSV (no NA token)
        assert pd.read_csv(w.out / n)["p7_2_status"].notna().all()
    man = json.loads((w.out / "lmhold_frozen.json").read_text())
    assert man["schema"] == lmhold.SCHEMA and man["margin"] == 0.25 and man["prereg_commit"] == r7freeze.PREREG_COMMIT
    assert man["rules"]["llm_blind_candidate"] is False and man["rules"]["llm_calibrated_enabled"] is True
    assert man["rules_file"]["sha256"] == lmhold.runlog.file_hash(w.frozen / "rules.json")
    assert man["peak_model"]["sha256"] == lmhold.runlog.file_hash(w.frozen / "peak_model_r7.csv")
    assert man["lm_calibration"]["sha256"] == lm.load_lm_timing_calibration(w.cal)["sha256"] and man["lm_calibration"]["path"] == str(w.cal)
    assert man["lm_model"]["lm_table_sha256"] == w.lm.r7_meta_["lm_table_sha256"] and len(man["timing"]["files"]) == 24
    assert man["predictions_sha256"] == lmhold.runlog.file_hash(w.out / "lmhold_predictions.csv")
    assert man["gen_predictions_sha256"] == lmhold.runlog.file_hash(w.out / "lmgen_predictions.csv")
    assert set(man["hf_configs"]) == {"danube3-500m", "llama-160m", "qwen3-0.6b", "gemma-3-1b"} and set(man["code"]) >= {"commit", "code_sha256"}
    assert [g["profile"] for g in man["generate"]] == ["G1", "G2", "G3"] and all(len(g["sha256"]) == 64 for g in man["generate"])
    assert len(man["matrix_v8"]["sha256"]) == 64 and man["no_timed_request"] == [] and man["p7_2"][2]["status"] == "nominal"
    assert w.log[0]["command"] == "lmhold-freeze" and w.log[0]["rules"] == {"llm_blind_candidate": False, "llm_calibrated_enabled": True}
    assert out["manifest"]["counts"] == man["counts"]
    with pytest.raises(lb.LockboxError, match="committed record"):                  # a second freeze is refused
        run(w)


def test_rules_are_read_from_the_file_not_hard_coded(world):
    """The same inputs with the file's llm_blind_candidate flipped change every spec role and nothing else."""
    a = run(world(**SET_ALL))["pred"]
    b = run(world(**SET_REAL))["pred"]
    d = a.merge(b, on=["id", "request", "phase", "model"], suffixes=("_a", "_b"))
    assert (d.loc[d["request"] == "timed", ["role_a", "tier_a"]].values == d.loc[d["request"] == "timed", ["role_b", "tier_b"]].values).all()
    s = d[d["request"] == "spec"]
    assert (s["tier_a"] == s["tier_b"]).all() and set(s.loc[s["role_a"] != s["role_b"], "model"]) == SPEC_BLIND
    np.testing.assert_allclose(a["pred_mJ_per_token"], b["pred_mJ_per_token"])


# ------------------------------------------------------------------ CLI

def test_cli_defaults_and_errors(world, monkeypatch, capsys, tmp_path):
    seen = {}
    monkeypatch.setattr(lmhold, "freeze", lambda *a: seen.setdefault("args", a) and {"pred": pd.DataFrame(columns=lmhold.PRED_COLS), "gen": pd.DataFrame(columns=lmhold.GEN_COLS),
                                                                                      "manifest": {"no_timed_request": [], "expected_support_mismatch": {}}})
    monkeypatch.setattr(pd.DataFrame, "to_string", lambda self, **k: "")
    assert lmhold.main(["freeze"]) == 0 and seen["args"] == (0.25, None, None, None)
    monkeypatch.setenv("ANALYTICS_DATA", "/data/root")
    assert lmhold.timing_dir() == Path("/data/root/r7/timing/p7_d2/lm_holdout")
    assert lmhold.default_calibration() == r7freeze.OUT_P7 / "lm_timing_calibration.json" == lm.LM_TIMING_CALIBRATION
    seen.clear()
    assert lmhold.main(["freeze", "--margin", "0.2", "--timing-lm", "T", "--lm-calibration", "C", "--p7-2", "P"]) == 0
    assert seen["args"] == (0.2, "T", "C", "P")
    monkeypatch.setattr(lmhold, "freeze", lambda *a: (_ for _ in ()).throw(lb.LockboxError("boom")))
    assert lmhold.main(["freeze"]) == 1 and "error: boom" in capsys.readouterr().err


def test_cli_end_to_end_prints_tiers_and_the_commit_instruction(world, capsys):
    w = world(**SET_REAL)
    p = w.base / "p7.json"
    p.write_text(json.dumps(P7_2))
    rc = lmhold.main(["freeze", "--timing-lm", str(w.tdir), "--lm-calibration", str(w.cal), "--p7-2", str(p)])
    out = capsys.readouterr().out
    assert rc == 0 and "blind-supported" in out and "calibrated" in out and "tag r7-llm-frozen" in out and "G1" in out


# ------------------------------------------------------------------ score (Task 12b), on a synthetic freeze and synthetic cells

@pytest.fixture
def scoring(world, monkeypatch, tmp_path):
    """world + seams for score: a pass-through code pin, the sealed-manifest helper, the score folder."""
    monkeypatch.setattr(lmhold.checks, "check_code", lambda pin, allow: {"changed_files": ["analytics/lmhold.py"] if allow else [], "relation": "same",
                                                                       "config_changed": False, "commit": "x"})
    n = []
    monkeypatch.setattr(lmhold, "EXCLUSIONS", tmp_path / "none.json", raising=False)
    monkeypatch.setattr(lockbox6, "EXCLUSIONS", tmp_path / "none.json")

    def make(factor=1.1, skip=(), gens=True, **status):
        w = world(**status)
        out = run(w)
        pred = out["pred"]
        root = w.base / "data"
        spec = pred[pred["request"] == "spec"].set_index(["id", "phase"])["pred_mJ_per_token"]
        for cid, stem, quant, seq, mhz in REG_CFGS:
            if cid in skip:
                continue
            for rep in (1, 2):
                sh.lm_cell(root, "lmhold", f"lmhold_{cid}_r{rep:02d}", stem, quant, seq, 32, mhz, rep, pre=(factor * spec[(cid, "prefill")] * seq, 500.0),
                           dec=(factor * spec[(cid, "decode")], 30.0))
        if gens:
            for name, mhz, stem, quant, seq, g in REG_GENS:
                segs = [("sync:start", 1.0, 5.0), ("mission:0:idle", 5.0, 4.0), ("mission:1:generate", 2.0, 10.0), ("sync:end", 1.0, 5.0)]
                sh.mission_cell(root, "lmhold", f"lmgen_{name}_{mhz}_r00", name, [{"kind": "idle", "duration_s": 5.0}, {"kind": "generate", "model": stem}],
                                segs, mhz=mhz)
        (root / "lmhold" / "cells").mkdir(parents=True, exist_ok=True)
        w.sealed = seal(w)
        n.append(0)
        w.score_out = tmp_path / f"score{len(n)}"
        return w, out
    return make


def seal(w, drop=(), tamper=None) -> Path:
    """The sealed-data manifest of the cells now under the data root, in sha256sum format, copied to `frozen/p7_sealed_manifest.sha256` as the CNN /
    ViT freeze does; its sha256 is written into the LLM freeze manifest as `sealed_sha`."""
    cells = sorted((w.base / "data" / "lmhold" / "cells").iterdir())
    lines = [f"{'0' * 64 if c.name == tamper else lmhold.runlog.file_hash(c / 'run_meta.json')}  ./{c.name}/run_meta.json"
             for c in cells if c.name not in drop]
    p = w.frozen / lockbox6.FILES["sealed"]
    p.write_text("\n".join(lines) + "\n")
    mp = w.out / "lmhold_frozen.json"
    man = json.loads(mp.read_text())
    man["sealed_sha"] = lmhold.runlog.file_hash(p)
    mp.write_text(json.dumps(man))
    return p


def do_score(w, **kw):
    return lmhold.score(frozen=w.out, out=w.score_out, **kw)


def test_score_writes_the_frames_and_the_report(scoring):
    w, fr = scoring(**SET_ALL)
    res = do_score(w)
    for n in ("energy", "missions", "peaks", "refusals"):
        assert (w.score_out / f"lmhold_{n}.csv").is_file()
    assert (w.score_out / "lmhold.md").is_file() and res["label"].startswith("confirmatory")
    e = pd.read_csv(w.score_out / "lmhold_energy.csv", keep_default_na=False)
    assert list(e.columns) == lmhold.ENERGY_COLS and len(e) == len(fr["pred"]) == 48
    pred = fr["pred"].set_index(["id", "request", "phase"])
    for r in e.itertuples():
        f = pred.loc[(r.id, r.request, r.phase)]
        spec = pred.loc[(r.id, "spec", r.phase)]["pred_mJ_per_token"]
        assert (r.tier, r.role, r.p7_2_status, r.quote_tier) == (f["tier"], f["role"], f["p7_2_status"], f["quote_tier"])
        assert r.truth == pytest.approx(1.1 * spec) and r.n_cells == 2 and r.group == "llm"
        assert r.ape == pytest.approx(abs(f["pred_mJ_per_token"] / (1.1 * spec) - 1))
        assert bool(r.covered) == (f["lo_mJ_per_token"] <= 1.1 * spec <= f["hi_mJ_per_token"])
    s = e[e["request"] == "spec"]
    assert np.allclose(s["ape"], abs(1 / 1.1 - 1)) and set(s["holdout"]) == {"lmhold"}
    m = pd.read_csv(w.score_out / "lmhold_missions.csv", keep_default_na=False)
    assert set(m["holdout"]) == {"lmgen"} and len(m) == 6 and set(m["mission"]) == {"G1", "G2", "G3"} and (m["group"] == "llm").all()
    tot = fr["gen"][fr["gen"]["label"] == lockbox4.TOTAL].set_index(["profile", "request"])
    for r in m.itertuples():
        f = tot.loc[(r.mission, r.request)]
        assert r.truth_J == pytest.approx(40.0, abs=0.1) and r.pred_J == pytest.approx(f["E_J"]) and (r.tier, r.role) == (f["tier"], f["role"])
        assert r.half_width_rel == pytest.approx((f["hi_J"] - f["lo_J"]) / (2 * f["E_J"]))
    pk = pd.read_csv(w.score_out / "lmhold_peaks.csv", keep_default_na=False)
    c = pk[pk["holdout"] == "lmhold"]
    assert len(c) == 12 * 2 * 2 and set(c["group"]) == {"llm"}                       # 12 configurations x 2 requests x 2 cells
    assert np.allclose(c["meas_peak_W"], 11.0)                                       # the prefill spike, the larger of the two labels
    for r in c.itertuples():
        want = fr["peaks"][(fr["peaks"]["id"] == r.id) & (fr["peaks"]["request"] == r.request)]["pred_peak_W"].max()
        assert r.pred_peak_W == pytest.approx(want) and bool(r.covered) == (11.0 <= want)
    g = pk[pk["holdout"] == "lmgen"]
    assert sorted(set(g["id"])) == ["G1", "G2", "G3"] and np.allclose(g["meas_peak_W"], 15.0)
    txt = (w.score_out / "lmhold.md").read_text()
    assert txt.startswith("prereg_commit ") and "run_meta.json sha256 of its sealed entry (Ruling 102)" in txt and "BATTERY_READY_LLM" in txt
    assert "Ruling 97" in txt and w.log[-1]["command"] == "lmhold-score"


def test_score_frames_are_the_ones_battery_ready_reads(scoring):
    w, fr = scoring(**SET_ALL)
    do_score(w)
    got = tiers.read_score_frames(w.score_out)
    assert got["scored"] == {"lmhold"} and {"holdout", "id", "role", "request", "tier", "group", "ape"} <= set(got["energy"].columns)
    assert {"role", "request", "tier", "group", "covered", "half_width_rel"} <= set(got["missions"].columns)
    assert {"role", "request", "tier", "group", "covered"} <= set(got["peaks"].columns)
    fl = tiers.split_flags(got, 0.25, 0.25)["BATTERY_READY_LLM"]
    blind = next(g for g in fl["gates"] if g["gate"] == "G-blind")
    assert blind["passed"] and "n 9" in blind["value"] and "worst 9.1 %" in blind["value"]            # 9 blind configurations: |1/1.1 - 1| = 9.09 %
    band = next(g for g in fl["gates"] if g["gate"] == "G-band")
    assert "n 3" in band["value"] and "not applicable 3" in band["value"]                              # spec rows carry the status "not applicable" (Ruling 94)
    cal = tiers.split_flags(got, 0.25, 0.25)["BATTERY_READY_CALIBRATED"]
    assert "lockbox6 not scored" in cal["gates"][0]["value"]


def test_score_writes_a_meta_sidecar_and_a_missing_one_is_exploratory(scoring):
    w, _ = scoring(**SET_ALL)
    do_score(w)
    meta = json.loads((w.score_out / "lmhold_score_meta.json").read_text())
    assert meta["exploratory"] is False
    got = tiers.read_score_frames(w.score_out)
    assert got["exploratory"] is False and not any(v["exploratory"] for v in tiers.split_flags(got, 0.25, 0.25).values())
    (w.score_out / "lmhold_score_meta.json").unlink()                                 # N2: fail safe
    got = tiers.read_score_frames(w.score_out)
    assert got["exploratory"] is True and all(v["exploratory"] for v in tiers.split_flags(got, 0.25, 0.25).values())


def test_a_code_changed_lmhold_score_labels_the_llm_flag_exploratory(scoring, capsys):
    import cli
    w, _ = scoring(**SET_ALL)
    do_score(w, allow_code_change=True)
    meta = json.loads((w.score_out / "lmhold_score_meta.json").read_text())
    assert meta["exploratory"] is True and meta["label"].startswith("EXPLORATORY")
    fl = tiers.split_flags(tiers.read_score_frames(w.score_out), 0.25, 0.25)
    assert fl["BATTERY_READY_LLM"]["exploratory"] is True
    assert cli.main(["battery-ready", "--round", "r7", "--scores", str(w.score_out)]) == 0
    llm = [ln for ln in capsys.readouterr().out.splitlines() if "BATTERY_READY_LLM" in ln]
    assert llm and all("[EXPLORATORY]" in ln for ln in llm)


def test_an_unreadable_r7_lm_is_a_clean_error_in_freeze_and_score(scoring, monkeypatch, capsys):
    w, _ = scoring(**SET_ALL)
    monkeypatch.setattr(lm, "load_r7_lm", lambda *a, **k: (_ for _ in ()).throw(ValueError("bad json")))
    monkeypatch.setattr(lmhold, "OUT", w.out)
    monkeypatch.setattr(lmhold, "SCORE_OUT", w.score_out)
    assert lmhold.main(["score"]) == 1 and "bad json" in capsys.readouterr().err
    with pytest.raises(lb.LockboxError, match="unreadable.*bad json"):
        lmhold._load_r7_lm()


def test_lm_has_a_public_utc_parser():
    assert lm.parse_utc("2026-12-03T10:00:00").tzinfo is not None and lm.parse_utc("2026-12-03T10:00:00+02:00").utcoffset().total_seconds() == 7200


def test_the_role_decides_not_the_numbers(scoring):
    """Spec rows are exploratory when P4-a is not met: a perfect score never makes them a gate; and a gated row with no cell is a NaN row that fails its gate."""
    w, _ = scoring(factor=1.0, **SET_REAL)
    do_score(w)
    fl = tiers.split_flags(tiers.read_score_frames(w.score_out), 0.25, 0.25)
    blind = next(g for g in fl["BATTERY_READY_LLM"]["gates"] if g["gate"] == "G-blind")
    assert not blind["passed"] and "no gated spec blind-supported rows" in blind["value"]
    e = pd.read_csv(w.score_out / "lmhold_energy.csv", keep_default_na=False)
    assert ((e["request"] == "spec") & (e["role"] == "gated")).sum() == 0 and np.allclose(e[e["request"] == "spec"]["ape"], 0)
    w2, _ = scoring(factor=1.0, skip=("H01",), **SET_ALL)
    do_score(w2)
    e2 = pd.read_csv(w2.score_out / "lmhold_energy.csv")
    h = e2[e2["id"] == "H01"]
    assert (h["n_cells"] == 0).all() and h["truth"].isna().all() and h["ape"].isna().all() and (h[h["request"] == "spec"]["role"] == "gated").all()
    blind2 = next(g for g in tiers.split_flags(tiers.read_score_frames(w2.score_out), 0.25, 0.25)["BATTERY_READY_LLM"]["gates"] if g["gate"] == "G-blind")
    assert not blind2["passed"] and "NaN or missing" in blind2["value"]


def test_exploratory_and_refused_rows_carry_the_unrestricted_ape(scoring):
    w, fr = scoring(**SET_NOCAL)                                             # P4-c not met: timed rows refuse, exploratory
    do_score(w)
    ref = pd.read_csv(w.score_out / "lmhold_refusals.csv")
    t = ref[ref["kind"] == "energy"]
    assert len(t) == 24 and set(t["request"]) == {"timed"} and set(t["tier"]) == {"refuse"} and t["ape_unrestricted"].notna().all()
    assert (t["reason"].str.contains("calibrated LLM check")).all()
    assert set(ref[ref["kind"] == "mission"]["request"]) == {"timed"}
    e = pd.read_csv(w.score_out / "lmhold_energy.csv")
    assert (e[(e["request"] == "timed")]["role"] == "exploratory").all()
    txt = (w.score_out / "lmhold.md").read_text()
    assert "Exploratory energy rows" in txt and "Refusals" in txt


def test_truth_reads_lmhold_only_and_drops_unscorable_cells(scoring):
    w, fr = scoring()
    root = w.base / "data"
    spec = fr["pred"][fr["pred"]["request"] == "spec"].set_index(["id", "phase"])["pred_mJ_per_token"]
    cid, stem, quant, seq, mhz = REG_CFGS[0]
    sh.lm_cell(root, "v3", "train_H01", stem, quant, seq, 32, mhz, 9, pre=(1.0, 500.0), dec=(1.0, 30.0))                  # a training cell: never read
    sh.lm_cell(root, "lmhold", "lmhold_H01_r03", stem, quant, seq, 32, mhz, 3, pre=(1.0, 500.0), dec=(1.0, 30.0), throttled=True)   # not QC-primary
    sh.lm_cell(root, "lmhold", "lmhold_H01_r04", stem, quant, seq, 32, mhz, 4, pre=(1.0, 500.0), dec=(1.0, 30.0), passes=False)    # alignment fails
    w.sealed = seal(w)
    res = do_score(w)
    e = pd.read_csv(w.score_out / "lmhold_energy.csv")
    h = e[(e["id"] == "H01") & (e["request"] == "spec") & (e["phase"] == "prefill")].iloc[0]
    assert h["n_cells"] == 2 and h["truth"] == pytest.approx(1.1 * spec[("H01", "prefill")])
    dropped = dict(res["dropped"])
    assert set(dropped) == {"lmhold_H01_r03", "lmhold_H01_r04"} and "alignment" in dropped["lmhold_H01_r04"]
    assert "lmhold_H01_r03" in (w.score_out / "lmhold.md").read_text()


def test_score_honours_p7_exclusions(scoring, monkeypatch, tmp_path):
    w, _ = scoring()
    ex = tmp_path / "ex.json"
    ex.write_text(json.dumps({"cells": {"lmhold_H02_r02": {"reason": "ssh login"}}}))
    monkeypatch.setattr(lockbox6, "EXCLUSIONS", ex)
    do_score(w)
    e = pd.read_csv(w.score_out / "lmhold_energy.csv")
    assert (e[e["id"] == "H02"]["n_cells"] == 1).all() and (e[e["id"] == "H03"]["n_cells"] == 2).all()
    assert "lmhold_H02_r02" in (w.score_out / "lmhold.md").read_text()


# the frozen files and the code pin

def test_score_is_refused_twice_and_on_a_changed_frozen_file(scoring):
    w, _ = scoring()
    do_score(w)
    with pytest.raises(lb.LockboxError, match="scored once"):
        do_score(w)
    w2, _ = scoring()
    with open(w2.out / "lmhold_predictions.csv", "a") as fh:
        fh.write("\n")
    with pytest.raises(lb.LockboxError, match="changed since the freeze"):
        do_score(w2)
    assert not w2.score_out.exists() or not (w2.score_out / "lmhold.md").exists()


def test_score_refuses_changed_rules_and_changed_lm_model(scoring):
    w, _ = scoring()
    (w.frozen / "rules.json").write_text((w.frozen / "rules.json").read_text() + " ")
    with pytest.raises(lb.LockboxError, match="rules.json changed"):
        do_score(w)
    w, _ = scoring()
    Path(lm.R7_LM_JSON).write_text(Path(lm.R7_LM_JSON).read_text() + " ")
    with pytest.raises(lb.LockboxError, match="changed since the LLM freeze"):
        do_score(w)


def test_score_refuses_a_changed_code_pin_unless_allowed(scoring, monkeypatch):
    w, _ = scoring()

    def pinned(pin, allow):
        if not allow:
            raise lb.LockboxError("the scoring code is not the code of `lockbox-predict`")
        return {"changed_files": ["analytics/lmhold.py"], "relation": "same", "config_changed": False, "commit": "x"}
    monkeypatch.setattr(lmhold.checks, "check_code", pinned)
    with pytest.raises(lb.LockboxError, match="scoring code"):
        do_score(w)
    res = do_score(w, allow_code_change=True)
    assert res["label"].startswith("EXPLORATORY") and "exploratory" in (w.score_out / "lmhold.md").read_text().splitlines()[0]


def test_score_refusal_correctness_aborts_and_writes_nothing(scoring, monkeypatch):
    w, _ = scoring()
    real = lmhold._tier_pair

    def other(request, stem, *a, **k):
        t, q = real(request, stem, *a, **k)
        return (tiers.Tier(tiers.WIDE, "x"), q) if (request, stem) == ("spec", "llama-160m") else (t, q)
    monkeypatch.setattr(lmhold, "_tier_pair", other)
    with pytest.raises(lb.LockboxError, match=r"refusal correctness.*H04/spec"):
        do_score(w)
    assert not w.score_out.exists()


def test_score_refusal_correctness_on_missions(scoring, monkeypatch):
    w, _ = scoring()
    real = r7freeze.predict_mission

    def other(prof, bundle, **kw):
        res = real(prof, bundle, **kw)
        return {**res, "mission_tier": tiers.WIDE} if kw["request"] == "spec" else res
    monkeypatch.setattr(r7freeze, "predict_mission", other)
    with pytest.raises(lb.LockboxError, match=r"refusal correctness.*G1/spec"):
        do_score(w)
    assert not w.score_out.exists()


def test_score_recomputes_from_the_frozen_timing_and_calibration(scoring):
    w, _ = scoring()
    f = next(w.tdir.glob("llama-160m_fp32_s256_cpu2400_decode_*.json"))
    d = json.loads(f.read_text())
    d["latency_ms_per_frame"]["mean"] += 1.0
    f.write_text(json.dumps(d))
    with pytest.raises(lb.LockboxError, match="timing files differ"):
        do_score(w)
    w, _ = scoring()
    w.cal.write_text(w.cal.read_text() + " ")
    with pytest.raises(lb.LockboxError, match="differs from the frozen"):
        do_score(w)


def test_score_refuses_a_changed_pinned_input(scoring):
    w, _ = scoring()
    w.bundle["man"]["matrix_v8"]["sha256"] = "0" * 64
    with pytest.raises(lb.LockboxError, match="differs from the CNN / ViT freeze manifest.*matrix_v8"):
        do_score(w)


def test_score_refuses_without_a_freeze_or_cells(scoring, tmp_path, monkeypatch):
    with pytest.raises(lb.LockboxError, match="freeze the LLM holdout first"):
        lmhold.score(frozen=tmp_path / "nope", out=tmp_path / "o")
    w, _ = scoring(skip=tuple(c[0] for c in REG_CFGS), gens=False)
    monkeypatch.setattr(lmhold, "_catalogue", lambda: pd.DataFrame({"source": pd.Series([], dtype=str), "cell_id": pd.Series([], dtype=str)}))
    with pytest.raises(lb.LockboxError, match="no lmhold cells"):
        do_score(w)


def test_score_refuses_a_freeze_that_records_no_sealed_sha(scoring):
    w, _ = scoring()
    mp = w.out / "lmhold_frozen.json"
    man = json.loads(mp.read_text())
    man["sealed_sha"] = ""
    mp.write_text(json.dumps(man))
    with pytest.raises(lb.LockboxError, match="frozen sha256"):
        do_score(w)


# Ruling 102

def test_every_holdout_cell_must_be_a_sealed_cell(scoring):
    w, _ = scoring()
    w.sealed.unlink()
    with pytest.raises(lb.LockboxError, match="does not exist"):
        do_score(w)
    w.sealed = seal(w)
    w.sealed.write_text(w.sealed.read_text() + " ")                            # not the manifest the freeze recorded
    with pytest.raises(lb.LockboxError, match="frozen sha256"):
        do_score(w)
    w.sealed = seal(w, tamper="lmhold_H03_r01")
    with pytest.raises(lb.LockboxError, match=r"run_meta.json of .*lmhold_H03_r01.* differs"):
        do_score(w)
    w.sealed = seal(w, drop=("lmgen_G2_2000_r00",))
    with pytest.raises(lb.LockboxError, match=r"not in the sealed manifest.*lmgen_G2_2000_r00"):
        do_score(w)
    assert not w.score_out.exists()
    w.sealed = seal(w)
    do_score(w)


def test_score_accepts_post_freeze_cells_outside_the_manifest_and_refuses_a_listed_one(scoring):
    """Ruling 106: a cell that started after the freeze needs no sealed entry and must not have one."""
    w, _ = scoring()
    frozen_at = json.loads((w.out / "lmhold_frozen.json").read_text())["frozen_at_ns"]
    cell = w.base / "data" / "lmhold" / "cells" / "lmhold_H03_r01"
    d = json.loads((cell / "run_meta.json").read_text())
    d["t0_real_ns"] = frozen_at + 10**9
    (cell / "run_meta.json").write_text(json.dumps(d))
    w.sealed = seal(w)                                                                   # the manifest lists it: made after the cell ran
    with pytest.raises(lb.LockboxError, match=r"started after the freeze are listed.*lmhold_H03_r01"):
        do_score(w)
    w.sealed = seal(w, drop=("lmhold_H03_r01",))
    assert not w.score_out.exists()
    do_score(w)
    assert (w.score_out / "lmhold.md").is_file()


def test_a_cell_edited_after_sealing_is_refused(scoring):
    w, _ = scoring()
    f = w.base / "data" / "lmhold" / "cells" / "lmhold_H05_r02" / "run_meta.json"
    d = json.loads(f.read_text())
    d["max_temp_C"] = 61.0
    f.write_text(json.dumps(d))
    with pytest.raises(lb.LockboxError, match="lmhold_H05_r02"):
        do_score(w)


def test_score_uses_the_shared_helper_before_any_derive(scoring, monkeypatch):
    seen = {}
    monkeypatch.setattr(lockbox6, "verify_sealed_cells", lambda cells, manifest, sha, at=None: seen.update(ids=sorted(cells["cell_id"]), manifest=manifest, sha=sha),
                        raising=False)
    w, _ = scoring()
    do_score(w)
    assert len(seen["ids"]) == 24 + 3 and seen["manifest"] == w.frozen / "p7_sealed_manifest.sha256" and seen["sha"] == lmhold.runlog.file_hash(w.sealed)
    w, _ = scoring()
    monkeypatch.setattr(lockbox6, "verify_sealed_cells", lambda cells, m, sha, at=None: (_ for _ in ()).throw(lb.LockboxError("shared helper says no")), raising=False)
    monkeypatch.setattr(lmhold.derive, "derive_all", lambda c: (_ for _ in ()).throw(AssertionError("derive ran before the sealed check")))
    with pytest.raises(lb.LockboxError, match="shared helper says no"):
        do_score(w)


def test_score_cli(scoring, monkeypatch, capsys):
    w, _ = scoring()
    monkeypatch.setattr(lmhold, "OUT", w.out)
    monkeypatch.setattr(lmhold, "SCORE_OUT", w.score_out)
    assert lmhold.main(["score"]) == 0 and "confirmatory" in capsys.readouterr().out
    assert lmhold.main(["score"]) == 1 and "scored once" in capsys.readouterr().err
    monkeypatch.setattr(lmhold, "score", lambda *a, **k: (_ for _ in ()).throw(lb.LockboxError("boom")))
    assert lmhold.main(["score"]) == 1 and "error: boom" in capsys.readouterr().err


def test_cli_arguments_reach_freeze_and_score(monkeypatch, capsys):
    """Parser level only: freeze and score are stubbed, nothing is frozen or scored."""
    seen = {}
    monkeypatch.setattr(lmhold, "freeze", lambda *a, **k: (seen.update(freeze=a), (_ for _ in ()).throw(lb.LockboxError("stub")))[1])
    assert lmhold.main(["freeze", "--p7-2", "F.json"]) == 1 and "error: stub" in capsys.readouterr().err
    assert seen["freeze"] == (lmhold.DEFAULT_MARGIN, None, None, "F.json")
    monkeypatch.setattr(lmhold, "score", lambda *a, **k: (seen.update(score=a), (_ for _ in ()).throw(lb.LockboxError("stub")))[1])
    assert lmhold.main(["score"]) == 1 and seen["score"] == (False,)
    assert lmhold.main(["score", "--allow-code-change"]) == 1 and seen["score"] == (True,)


# ------------------------------------------------------------------ real data

def test_real_lm_predicts_the_12_holdout_configurations_and_describe_matches_task_2(real_v7):
    model = lm.load_r7_lm()
    assert model is not None
    for cid, stem, quant, seq, mhz in REG_CFGS:
        p = model.predict(stem, quant, seq, mhz, 4)
        assert all(np.isfinite(v) and v > 0 for k, v in p.items() if k != "seq"), cid
        assert p["prefill_mJ_per_token"] == pytest.approx(p["prefill_ms_per_token"] * p["prefill_P_W"])
    want = {"danube3-500m": (513590784, 464388096, 2054363136), "llama-160m": (162417408, 137822208, 649669632),
            "qwen3-0.6b": (596042752, 595984384, 2384171008), "gemma-3-1b": (999885952, 999751680, 3999543808)}
    for stem, (params, linear, resident) in want.items():
        d = lm.describe(stem, "fp32", 256)
        assert (d["params"], d["linear_params"], d["resident_bytes"]) == (params, linear, resident)
    assert model.r7_meta_["calibrated_ok"] is True


def test_real_rules_and_support_rule_expectations(real_v7):
    rules = r7freeze.freeze_rules(r7freeze.load_exit_checks(), None, 0.25)
    assert rules["llm_blind_candidate"] is False and rules["llm_calibrated_enabled"] is True      # P4-a not met, P4-c met
    ctx = tiers.Context(**tiers.lm_context(lm.load_r7_lm(), {}, 2400), **r7freeze.lm_support_fields())
    got = {c[1]: tiers.llm_blind_support(c[1], c[2], c[3], c[4], ctx).tier for c in REG_CFGS}
    assert got == lmhold.EXPECTED_SUPPORT


def test_real_holdout_timing_files_give_per_token_rates(real_v7):
    d = lmhold.timing_dir()
    if not d.is_dir():
        pytest.skip("real lm_holdout timing folder not present")
    notes: list = []
    lmt = lm.load_lm_timing(d, notes)
    assert len(lmt) == 12 and all(r.complete for r in lmt.values()), notes
    for cid, stem, quant, seq, mhz in REG_CFGS:
        rec = lmt[(stem, seq, quant, mhz)]
        pre = json.loads(next(d.glob(f"{stem}_{quant}_s{seq}_cpu{mhz}_prefill_*.json")).read_text())
        dec = json.loads(next(d.glob(f"{stem}_{quant}_s{seq}_cpu{mhz}_decode_*.json")).read_text())
        assert rec.prefill_ms_per_token == pytest.approx(pre["latency_ms_per_frame"]["mean"] / seq)      # Ruling 68a: per request / seq
        assert rec.decode_ms_per_token == pytest.approx(dec["latency_ms_per_frame"]["mean"])             # per token
        assert rec.decode_ms_per_token < rec.prefill_ms_per_token * seq
