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
import mission
import r7freeze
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
                "latency_ms_per_frame": {"mean": raw_ms(i, mode, seq), "n": 5}, "started_utc": "2026-12-05T04:28:57+00:00"}))


def cal_token_ms(i: int, mode: str, seq: int) -> float:
    s, o = PRE_CAL if mode == "prefill" else DEC_CAL
    return (s * raw_ms(i, mode, seq) + o) / (seq if mode == "prefill" else 1)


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
    monkeypatch.setattr(r7freeze, "MANIFEST", tmp_path / "no_manifest.json")
    with pytest.raises(lb.LockboxError, match="no P7-2 timestamps"):
        run(w, p7_2=None)
    assert not w.out.exists()                                                  # no refusal wrote anything


def test_p7_2_defaults_to_the_cnn_vit_manifest_and_accepts_a_json_file(world, tmp_path, monkeypatch):
    w = world()
    mp = tmp_path / "lockbox6_frozen.json"
    mp.write_text(json.dumps({"p7_2": P7_2}))
    monkeypatch.setattr(r7freeze, "MANIFEST", mp)
    m = run(w, p7_2=None)["manifest"]
    assert m["p7_2_status"] == {"lockbox6": "nominal", "mission3": "nominal", "lmhold": "nominal", "lmgen": "not met"}
    f = tmp_path / "p7_2.json"
    f.write_text(json.dumps({"p7_2": P7_2}))
    shutil.rmtree(w.out)
    assert run(w, p7_2=str(f))["manifest"]["p7_2_status"] == m["p7_2_status"]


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


def test_score_is_a_stub_naming_task_11():
    with pytest.raises(NotImplementedError, match="Task 11"):
        lmhold.score()
    with pytest.raises(NotImplementedError, match="Task 11"):
        lmhold.main(["score"])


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
