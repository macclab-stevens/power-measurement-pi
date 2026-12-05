"""R7 tiers (Task 15): each tier rule, the gate arithmetic in M, the split flags, the not-scored message, R6 output unchanged."""
import dataclasses

import pandas as pd
import pytest

import cli
import mission
import tiers
from tiers import Context, Request


def _rec():
    return object()


CTX = Context(timings={("resnet18", 224, "fp32"): _rec(), ("resnet18", 224, "fp16"): _rec()},
              train_models=frozenset({"yolov8n", "resnet34", "mbv2"}), macs_lo=1e8, macs_hi=1e11,
              trained_classes=frozenset({"conv_kxk", "conv_1x1", "act"}))


def graph(**fl):
    return pd.DataFrame({"op_class": list(fl), "flops": list(fl.values())})


def blind(**kw):
    return tiers.tier_of(Request(**{"model": "resnet50", "macs": 4e9, **kw}), CTX)


def test_calibrated_with_timing_but_a_timed_fp16_is_refused():
    assert tiers.tier_of(Request("resnet18"), CTX).tier == "calibrated"
    t = tiers.tier_of(Request("resnet18", quant="fp16"), CTX)           # Ruling 34 (amends 28): a timing does not unlock it
    assert t.tier == "refuse" and "precision fp16 is not a training precision" in t.reason
    assert tiers.tier_of(Request("resnet18", quant="int8-static"), CTX).tier == "refuse"


def test_precision_refusal_is_one_shared_rule():
    r = tiers.precision_refusal("int8", frozenset({"fp32"}), timed=True)
    assert r == "precision int8 is not a training precision of the frozen bundle (refuse; tiers.tier_of)"
    assert tiers.precision_refusal("int8-static", {"fp32"}) .startswith("precision int8-static is not")
    assert tiers.precision_refusal("fp32", {"fp32"}) is None and tiers.precision_refusal("fp16", {"fp16", "fp32"}) is None
    assert tiers.precision_refusal("int8-dynamic", {"int8", "fp32"}) is None      # int8-* normalise to int8
    assert tiers.tier_of(Request("resnet50", macs=4e9, quant="fp16"), CTX).reason == tiers.precision_refusal("fp16", CTX.train_precisions)


def test_blind_supported_and_unchecked():
    t = blind()
    assert t.tier == "blind-supported" and t.unchecked == ("op-class coverage",)
    t = blind(op_graph=graph(conv_kxk=995.0, other=5.0))
    assert t.tier == "blind-supported" and t.unchecked == ()


def test_wide_rules():
    assert blind(model="vitb16").tier == "wide"                      # family not in training
    assert blind(novel=True).tier == "wide"
    assert blind(macs=1e12).tier == "wide"
    t = blind(macs=float("nan"))                                     # M12: not a misleading "outside the training range"
    assert t.tier == "wide" and t.reason == "MACs unknown"
    assert blind(op_graph=graph(conv_kxk=90.0, other=10.0)).tier == "wide"
    t = blind(unseen_classes=("scan",))                              # Ruling 23
    assert t.tier == "wide" and "scan" in t.reason


def test_refuse_rules_name_the_rule():
    for kw, word in ((dict(quant="fp16"), "precision"), (dict(threads=2), "threads"), (dict(batch=8), "batch"),
                     (dict(llm=True), "llm-without-lm-data")):
        t = blind(**kw)
        assert t.tier == "refuse" and word in t.reason
    assert tiers.tier_of(Request("resnet18", threads=1), CTX).tier == "refuse"     # timing does not rescue threads
    assert blind(llm=True).reason.endswith(mission.NO_LM_DATA)


def test_cli_not_scored(tmp_path, capsys):
    assert cli.main(["battery-ready", "--round", "r7", "--scores", str(tmp_path)]) == 0
    assert capsys.readouterr().out.strip() == "not scored yet (lockbox 6 not measured)"


def test_fp16_flag_text():
    assert mission.FP16_FLAG.startswith("fp16 speed on the Pi 5 CPU is model-dependent")
    assert "200x slower" in mission.FP16_FLAG and mission.FP16_FLAG.endswith("(Phase 3)")
    assert "calibrated tier" not in mission.FP16_FLAG


# ---- fix round 1 ---------------------------------------------------------------------------------------------------------------
LMCTX = Context(timings=CTX.timings, train_models=CTX.train_models, macs_lo=1e8, macs_hi=1e11, lm_has_data=True,
                lm_timings={("smollm2-135m", 128, "fp32"): _rec()})


def test_llm_ruling_33():
    timed = Request("smollm2-135m", llm=True, seq=128)
    t = tiers.tier_of(timed, CTX)                                     # no LM data: refuse first, even when timed
    assert t.tier == "refuse" and "llm-without-lm-data" in t.reason
    assert tiers.tier_of(timed, LMCTX).tier == "calibrated"
    t = tiers.tier_of(Request("smollm2-135m", llm=True, seq=256), LMCTX)
    assert t.tier == "refuse" and t.reason == "blind LLM not confirmed (LLM holdout pending)"
    t = tiers.tier_of(Request("resnet50", llm=True, macs=4e9, seq=128), LMCTX)   # never reaches the vision checks
    assert t.tier == "refuse" and "LLM holdout" in t.reason
    assert tiers.tier_of(Request("smollm2-135m", llm=True, seq=128, threads=2), LMCTX).tier == "refuse"


def test_more_tier_rules():
    assert blind(macs=1e7).tier == "wide"                                        # below the training range
    big = 1e9
    assert blind(op_graph=graph(conv_kxk=0.99 * big, other=0.01 * big)).tier == "blind-supported"   # exactly 99 %
    assert blind(op_graph=graph(conv_kxk=0.989 * big, other=0.011 * big)).tier == "wide"
    t = tiers.tier_of(Request("resnet18", batch=4), CTX)                         # batch refused even with a timing record
    assert t.tier == "refuse" and "batch" in t.reason


def test_fp16_flag_full_text():
    assert mission.FP16_FLAG == ("fp16 speed on the Pi 5 CPU is model-dependent (resnet18 ran 1.6x faster, vit_b_16 about 200x "
                                 "slower than fp32); fp16 is not quoted until fp16 power data exists (Phase 3)")


# ---- Task 6: the LM model and LM timings in the quote path (Ruling 33, protocol P4 "On a miss", S8, S9) -------------------------
class _Rec:
    """An LM timing record stand-in; `complete` is derived from the modes like lm.LMTiming's."""

    def __init__(self, pre=2.0, dec=40.0):
        self.prefill_ms_per_token, self.decode_ms_per_token = pre, dec

    @property
    def complete(self):
        import lm
        return lm.rate_usable(self.prefill_ms_per_token) and lm.rate_usable(self.decode_ms_per_token)


def _lmctx(rec=None, quants=frozenset({"fp32", "int8-dynamic"}), ok=True):
    return Context(lm_has_data=True, lm_quants=quants, lm_calibrated_ok=ok,
                   lm_timings={} if rec is None else {("smollm2-135m", 128, "fp32"): rec})


def _greq(**kw):
    return Request(**{"model": "smollm2-135m", "llm": True, "seq": 128, **kw})


ONE_SOURCE = "a calibrated generate phase needs both from one source"


def test_lm_tier_rules_in_order():
    assert tiers.tier_of(_greq(), _lmctx()).reason == tiers.LLM_BLIND_REFUSE                 # no timing: blind stays refused
    t = tiers.tier_of(_greq(), _lmctx(_Rec()))
    assert (t.tier, t.reason) == ("calibrated", "valid LM timing record")
    t = tiers.tier_of(_greq(quant="bf16"), _lmctx(_Rec()))
    assert t.tier == "refuse" and t.reason == "LM precision bf16 is not a training precision"
    t = tiers.tier_of(_greq(), _lmctx(_Rec(), ok=False))
    assert t.tier == "refuse" and t.reason == "calibrated LLM check not met (Phase 4)"
    assert tiers.tier_of(_greq(), _lmctx(ok=False)).reason == tiers.LLM_BLIND_REFUSE          # blind is refused whatever P4 says
    assert tiers.tier_of(_greq(quant="bf16"), Context(lm_has_data=True)).reason == tiers.LLM_BLIND_REFUSE   # no gated set: old rule


@pytest.mark.parametrize("pre,dec,missing", [(None, 40.0, "prefill"), (2.0, None, "decode")])
def test_s8_incomplete_record_is_refused_naming_the_missing_mode(pre, dec, missing):
    t = tiers.tier_of(_greq(), _lmctx(_Rec(pre, dec)))
    assert t.tier == "refuse" and f"lacks {missing} (both modes needed)" in t.reason and "smollm2-135m seq 128 fp32" in t.reason


def test_s8_both_profile_rates_without_a_record_are_calibrated_from_the_profile():
    t = tiers.tier_of(_greq(profile_rates=2), _lmctx())
    assert (t.tier, t.reason) == ("calibrated", "LM rates from the profile")


def test_s8_both_profile_rates_beat_a_complete_record_and_an_incomplete_one():
    for rec in (_Rec(), _Rec(None, 40.0)):
        t = tiers.tier_of(_greq(profile_rates=2), _lmctx(rec))
        assert (t.tier, t.reason) == ("calibrated", "LM rates from the profile")
    assert tiers.tier_of(_greq(profile_rates=2), _lmctx(ok=False)).reason == "calibrated LLM check not met (Phase 4)"


def test_s8_one_profile_rate_is_refused_with_and_without_a_record():
    for rec in (None, _Rec()):                     # the second is the mix: one profile rate and a complete timing record
        t = tiers.tier_of(_greq(profile_rates=1), _lmctx(rec))
        assert t.tier == "refuse" and ONE_SOURCE in t.reason and "tokens_per_s / prefill_tokens_per_s" in t.reason


def test_lm_ondemand_clock_refuses_whatever_the_rates():
    ctx = dataclasses.replace(_lmctx(_Rec()), lm_pinned=False)
    for pr in (0, 1, 2):
        t = tiers.tier_of(_greq(profile_rates=pr), ctx)
        assert t.tier == "refuse" and "needs a pinned cpu_mhz" in t.reason
    assert tiers.tier_of(_greq(quant="bf16"), ctx).reason.startswith("LM precision")        # the precision gate still comes first


def test_one_definition_of_a_usable_rate():
    import lm
    zero = lm.LMTiming("smollm2-135m", 128, "fp32", 2400, 0.0, 40.0, (), "x")
    assert not zero.complete and lm.LMTiming("smollm2-135m", 128, "fp32", 2400, 2.0, 40.0, (), "x").complete
    assert not lm.rate_usable(None) and not lm.rate_usable(0.0) and lm.rate_usable(0.1)
    ctx = _lmctx(zero)
    t = tiers.tier_of(_greq(), ctx)
    assert t.tier == "refuse" and "lacks prefill" in t.reason
    gen = {"kind": "generate", "model": "smollm2-135m", "prompt_tokens": 128, "new_tokens": 32}
    with pytest.raises(ValueError, match="prefill"):
        tiers.with_lm_rates([gen], ctx, {})


def test_lm_object_records_count_as_complete():
    assert tiers.tier_of(_greq(), _lmctx(object())).tier == "calibrated"


def test_request_of_generate_and_model_phases():
    gen = {"kind": "generate", "model": "hf-config:smollm2-135m", "prompt_tokens": 128, "new_tokens": 32, "tokens_per_s": 20.0}
    r = tiers.request_of(gen)       # macs is NaN (unequal to itself): compare it apart
    assert dataclasses.replace(r, macs=0.0) == Request(model="smollm2-135m", llm=True, seq=128, quant="fp32", threads=4, batch=1,
                                                       macs=0.0, profile_rates=1) and r.macs != r.macs
    r = tiers.request_of({**gen, "quant": "int8-dynamic", "threads": 2, "prefill_tokens_per_s": 300.0, "tokens_per_s": 20.0})
    assert (r.quant, r.threads, r.profile_rates) == ("int8-dynamic", 2, 2) and tiers.request_of({**gen, "tokens_per_s": 0}).profile_rates == 0
    r = tiers.request_of({"kind": "infer", "model": "resnet18", "imgsz": 288, "quant": "fp16", "batch": 2}, macs=3e9, novel=True)
    assert r == Request(model="resnet18", imgsz=288, quant="fp16", threads=4, batch=2, macs=3e9, novel=True)
    assert tiers.request_of({"kind": "load", "model": "resnet18", "imgsz": 224}).quant == "fp32"
    with pytest.raises(ValueError, match="idle"):
        tiers.request_of({"kind": "idle", "duration_s": 5})


def test_refused_phases_with_ctx_tiers_generate_phases():
    gen = {"kind": "generate", "model": "smollm2-135m", "prompt_tokens": 128, "new_tokens": 32}
    phases = [{"kind": "idle", "duration_s": 1}, gen, {**gen, "quant": "bf16"}]
    assert tiers.refused_phases(phases, {"fp32"}) == {}                                       # without ctx: unchanged
    got = tiers.refused_phases(phases, {"fp32"}, _lmctx(_Rec()))
    assert list(got) == [2] and "LM precision bf16" in got[2]
    got = tiers.refused_phases(phases, {"fp32"}, _lmctx())
    assert got == {1: tiers.LLM_BLIND_REFUSE, 2: "LM precision bf16 is not a training precision"}
    assert tiers.refused_phases(phases, {"fp32"}, Context())[1].endswith(mission.NO_LM_DATA)


def test_with_lm_rates_fills_from_the_record_and_flags_once():
    gen = {"kind": "generate", "model": "smollm2-135m", "prompt_tokens": 128, "new_tokens": 32}
    phases = [gen, {"kind": "idle", "duration_s": 1}, {**gen}, {**gen, "quant": "bf16"}]
    out, flags = tiers.with_lm_rates(phases, _lmctx(_Rec(2.0, 40.0)), {3: "refused"})
    assert out[0]["tokens_per_s"] == pytest.approx(25.0) and out[0]["prefill_tokens_per_s"] == pytest.approx(500.0)
    assert out[2] == out[0] and out[1] == phases[1] and out[3] == phases[3] and "tokens_per_s" not in phases[0]   # copies
    assert flags == ["LM timing scale uncalibrated (timing.py vs trace latency not measured for LM)"]


def test_with_lm_rates_profile_rates_stay_and_get_their_flag():
    gen = {"kind": "generate", "model": "smollm2-135m", "prompt_tokens": 128, "new_tokens": 32, "tokens_per_s": 20.0,
           "prefill_tokens_per_s": 300.0}
    out, flags = tiers.with_lm_rates([gen], _lmctx(_Rec()), {})
    assert out == [gen] and flags == ["LM rates from the profile (no timing record used)"]


@pytest.mark.parametrize("rec,extra,word", [(_Rec(None, 40.0), {}, "prefill"), (_Rec(2.0, None), {}, "decode"),
                                            (None, {}, "prefill"), (_Rec(), {"tokens_per_s": 20.0}, "prefill_tokens_per_s")])
def test_with_lm_rates_never_divides_by_none(rec, extra, word):
    gen = {"kind": "generate", "model": "smollm2-135m", "prompt_tokens": 128, "new_tokens": 32, **extra}
    with pytest.raises(ValueError, match=word):
        tiers.with_lm_rates([gen], _lmctx(rec), {})


def test_quote_context_reads_the_lm_model_and_the_clock_matching_records():
    import types
    ctx_in = types.SimpleNamespace(train_models=["a", "b"], new={"energy_mJ": {"model": types.SimpleNamespace(macs_lo=1.0, macs_hi=9.0)}})
    bundle = {"ctx": ctx_in, "man": {}}
    lmm = types.SimpleNamespace(r7_meta_={"gated_quants": ["fp32", "int8-dynamic"], "calibrated_ok": False})
    r1, r2 = _Rec(), _Rec(3.0, 30.0)
    c = tiers.quote_context(bundle, lm_model=lmm, lm_timings={("m", 128, "fp32", 2400): r1, ("m", 128, "fp32", 1500): r2}, cpu_mhz=2400)
    assert c.train_models == frozenset({"a", "b"}) and c.train_precisions == frozenset({"fp32"}) and (c.macs_lo, c.macs_hi) == (1.0, 9.0)
    assert c.lm_has_data and c.lm_quants == frozenset({"fp32", "int8-dynamic"}) and c.lm_calibrated_ok is False
    assert c.lm_timings == {("m", 128, "fp32"): r1}
    c = tiers.quote_context({"ctx": types.SimpleNamespace(train_models=[], new={"energy_mJ": {"model": object()}}),
                             "man": {"fixed": {"precision": "fp16"}}}, cpu_mhz=2400)
    assert (c.macs_lo, c.macs_hi) == (0.0, float("inf")) and not c.lm_has_data and c.train_precisions == frozenset({"fp16"})
    assert c.lm_quants == frozenset() and c.lm_calibrated_ok and c.lm_timings == {}
    with pytest.raises(ValueError, match="r7_meta_"):
        tiers.quote_context(bundle, lm_model=object(), cpu_mhz=2400)      # M8: no r7_meta_ never defaults
    od = tiers.quote_context(bundle, lm_timings={("m", 128, "fp32", 2400): r1}, cpu_mhz="ondemand")
    assert od.lm_timings == {} and not od.lm_pinned and c.lm_pinned


def test_feature_key_and_the_row_key_alias():
    import lockbox4
    r = type("R", (), {"base_model": "m", "imgsz": 224.0, "precision": "fp32"})()
    assert mission.feature_key(r) == ("m", 224) and lockbox4.row_key(r) == mission.feature_key(r)
    r.precision = "fp16"
    assert lockbox4.row_key(r) == ("m", 224, "fp16") and lockbox4.row_key is mission.feature_key
    import ast
    src = (tiers.__file__)
    tree = ast.parse(open(src).read())
    assert not [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom)) and "lockbox4" in ast.dump(n)]


# ------------------------------------------------------------------ Task 7: tier_of in every quote

def _feats(*rows):
    """Feature rows as `predict_per_image` returns them: base_model, imgsz, precision, macs."""
    return pd.DataFrame([{"base_model": m, "imgsz": s, "precision": p, "macs": x} for m, s, p, x in rows])


def _pi(flagged=False):
    return mission.PerImage(1.0, 0.9, 1.1, 10.0, 9.0, 11.0, flagged)


def test_quote_tiers_calibrated_blind_wide_and_refused_on_a_synthetic_profile():
    inf = lambda m, **kw: {"kind": "infer", "model": m, "imgsz": 224, "n_images": 1, **kw}   # noqa: E731
    phases = [{"kind": "idle", "duration_s": 5},
              {"kind": "load", "model": "resnet18", "imgsz": 224},             # 1 calibrated (timing record)
              inf("resnet18"),                                                # 2 calibrated
              inf("resnet34"),                                                # 3 seen family, in range: blind-supported, unchecked
              inf("squeezenet11"),                                            # 4 family not in the training table: wide
              inf("resnet34", batch=2),                                       # 5 batch 2: refuse
              inf("resnet34", quant="fp16"),                                  # 6 already refused by precision: not re-tiered
              {"kind": "generate", "model": "smollm2-135m", "prompt_tokens": 128, "new_tokens": 8,
               "tokens_per_s": 20.0, "prefill_tokens_per_s": 300.0}]          # 7 both profile rates: calibrated
    pi = {("resnet18", 224): _pi(), ("resnet34", 224): _pi(), ("squeezenet11", 224): _pi(True)}
    feats = _feats(("resnet18", 224, "fp32", 2e9), ("resnet34", 224, "fp32", 3.6e9), ("squeezenet11", 224, "fp32", 3.5e8))
    ctx = dataclasses.replace(CTX, train_models=frozenset({"resnet18", "resnet34"}), lm_has_data=True)
    got = tiers.quote_tiers(phases, pi, feats, ctx, {6: "precision fp16 is not a training precision"})
    assert sorted(got) == [1, 2, 3, 4, 5, 7]                                  # no idle, no refused index
    assert got[1].tier == got[2].tier == tiers.CALIBRATED
    assert got[3].tier == tiers.BLIND and got[3].unchecked == ("op-class coverage",) and "unchecked" in got[3].reason
    assert got[4].tier == tiers.WIDE and "family" in got[4].reason
    assert got[5].tier == tiers.REFUSE and "batch 2" in got[5].reason
    assert got[7].tier == tiers.CALIBRATED and got[7].reason == "LM rates from the profile"
    pt, refuse = tiers.tier_records({6: "precision fp16 is not a training precision"}, got)
    assert pt[6] == tiers.Tier(tiers.REFUSE, "precision fp16 is not a training precision")       # keeps its reason
    assert set(refuse) == {5, 6} and "batch 2" in refuse[5]                                        # the batch refusal joins `refuse`
    rec = tiers.tiers_result(pt)
    assert rec[3] == {"tier": "blind-supported", "reason": got[3].reason, "unchecked": ("op-class coverage",)} and rec[6]["tier"] == "refuse"


def test_quote_tiers_macs_outside_the_range_and_a_missing_per_image_entry():
    phases = [{"kind": "infer", "model": "resnet34", "imgsz": 224, "n_images": 1}, {"kind": "swap", "model": "resnet34", "imgsz": 288}]
    got = tiers.quote_tiers(phases, {("resnet34", 224): _pi()}, _feats(("resnet34", 224, "fp32", 9e12)), CTX, {})
    assert list(got) == [0] and got[0].tier == tiers.WIDE and "outside the training range" in got[0].reason   # swap 288: no entry, skipped


def test_import_tiers_does_not_import_lockbox4():
    import subprocess
    import sys
    r = subprocess.run([sys.executable, "-c", "import sys, tiers; sys.exit('lockbox4' in sys.modules)"], cwd=str(__import__("settings").HERE))
    assert r.returncode == 0


# ------------------------------------------------------------------ final fix round: M3, M8, X3

def _pi_n(flagged, novelty):
    return mission.PerImage(1.0, 0.9, 1.1, 10.0, 9.0, 11.0, flagged, novelty)


def test_macs_range_miss_has_its_own_reason_and_novelty_keeps_its_own():
    """M3: on the R6 path `flagged` is also set for MACs extrapolation; the reason must say which it was, the tier stays wide."""
    ph = [{"kind": "infer", "model": "resnet34", "imgsz": 224, "n_images": 1}]
    big = _feats(("resnet34", 224, "fp32", 9e12))
    ctx = dataclasses.replace(CTX, novelty_threshold=2.0)
    only_macs = tiers.quote_tiers(ph, {("resnet34", 224): _pi_n(True, 0.5)}, big, ctx, {})[0]       # flagged by the guard, not novel
    assert only_macs.tier == tiers.WIDE and "outside the training range" in only_macs.reason and "novelty" not in only_macs.reason
    novel = tiers.quote_tiers(ph, {("resnet34", 224): _pi_n(True, 3.0)}, big, ctx, {})[0]            # novel and out of range: novelty
    assert novel.tier == tiers.WIDE and novel.reason == "novelty flag set"
    inside = tiers.quote_tiers(ph, {("resnet34", 224): _pi_n(True, 3.0)}, _feats(("resnet34", 224, "fp32", 3.6e9)), ctx, {})[0]
    assert inside.tier == tiers.WIDE and inside.reason == "novelty flag set"
    unknown = tiers.quote_tiers(ph, {("resnet34", 224): _pi_n(True, 0.5)}, big, CTX, {})[0]          # no threshold known: the MACs reason
    assert unknown.tier == tiers.WIDE and "outside the training range" in unknown.reason


def test_quote_context_carries_the_bundle_novelty_threshold():
    import types
    b = {"ctx": types.SimpleNamespace(train_models=[], threshold=1.5, new={"energy_mJ": {"model": object()}}), "man": {}}
    assert tiers.quote_context(b, cpu_mhz=2400).novelty_threshold == 1.5
    b["ctx"].threshold = None
    del b["ctx"].threshold
    assert tiers.quote_context(b, cpu_mhz=2400).novelty_threshold is None


def test_lm_context_is_the_one_builder_of_the_lm_fields():
    import types
    lmm = types.SimpleNamespace(r7_meta_={"gated_quants": ["fp32", "int8-dynamic"], "calibrated_ok": False})
    r1, r2 = _Rec(), _Rec(3.0, 30.0)
    f = tiers.lm_context(lmm, {("m", 128, "fp32", 2400): r1, ("m", 128, "fp32", 1500): r2}, 2400)
    assert f == {"lm_has_data": True, "lm_quants": frozenset({"fp32", "int8-dynamic"}), "lm_calibrated_ok": False, "lm_pinned": True,
                 "lm_timings": {("m", 128, "fp32"): r1}}
    assert dataclasses.replace(CTX, **f).lm_timings == f["lm_timings"]
    od = tiers.lm_context(lmm, {("m", 128, "fp32", 2400): r1}, "ondemand")
    assert od["lm_pinned"] is False and od["lm_timings"] == {}
    none = tiers.lm_context(None, None, 2400)
    assert none["lm_has_data"] is False and none["lm_quants"] == frozenset() and none["lm_timings"] == {}


@pytest.mark.parametrize("meta", [{}, {"gated_quants": ["fp32"]}, {"calibrated_ok": True}])
def test_lm_context_raises_on_missing_meta_instead_of_defaulting(meta):
    """M8: an LM model's meta without calibrated_ok or gated_quants (lm_quants) never defaults, least of all to calibrated_ok True."""
    import types
    with pytest.raises(ValueError, match="calibrated_ok|gated_quants"):
        tiers.lm_context(types.SimpleNamespace(r7_meta_=meta), {}, 2400)
    with pytest.raises(ValueError, match="r7_meta_"):
        tiers.lm_context(object(), {}, 2400)


# ------------------------------------------------------------------ Phase 7 Task 5: ViT cap, LLM support rule

VIT_CAP = dataclasses.replace(CTX, capped_families=frozenset({"vit", "swin", "maxvit"}),
                              capped_reason="ViT-family power unconfirmed (P3-b not met)",
                              timings={**CTX.timings, ("swint", 224, "fp32"): _rec()}, train_models=CTX.train_models | {"swint", "vitb16"})


def test_vit_cap_is_wide_for_spec_and_timed_requests():
    for model in ("swint", "vitb16", "maxvitt", "swinv2s"):
        t = tiers.tier_of(Request(model, macs=4e9), VIT_CAP)
        assert t.tier == "wide" and t.reason == "ViT-family power unconfirmed (P3-b not met)", model
    timed = tiers.tier_of(Request("swint", macs=4e9), VIT_CAP)              # a valid timing record does not lift the cap
    assert timed.tier == "wide" and "P3-b" in timed.reason


def test_vit_cap_precedence_and_unaffected_requests():
    assert tiers.tier_of(Request("swint", threads=2), VIT_CAP).tier == "refuse"            # refuse rules come first
    assert tiers.tier_of(Request("swint", quant="int8-dynamic"), VIT_CAP).tier == "refuse"  # the precision refusal too
    assert tiers.tier_of(Request("resnet18"), VIT_CAP).tier == "calibrated"                # a CNN is unaffected
    assert tiers.tier_of(Request("resnet50", macs=4e9), VIT_CAP).tier == tiers.tier_of(Request("resnet50", macs=4e9), CTX).tier


def test_default_context_has_no_cap_and_the_default_lm_fields_are_open():
    c = Context()
    assert c.capped_families == frozenset() and c.capped_reason == "" and c.lm_model_types == frozenset()
    assert c.lm_linear_range == (0.0, float("inf")) and c.lm_seq_range == (0, float("inf"))
    assert tiers.tier_of(Request("swint", macs=4e9), dataclasses.replace(CTX, train_models=CTX.train_models | {"swint"})).tier == "blind-supported"


def _lm_ctx(**kw):
    import r7freeze
    return Context(lm_has_data=True, **r7freeze.lm_support_fields(), **kw)


@pytest.mark.parametrize("stem,verdict", [("danube3-500m", "blind-supported"), ("llama-160m", "blind-supported"), ("gemma-3-1b", "blind-supported"),
                                          ("qwen3-0.6b", "wide")])
def test_llm_blind_support_on_the_holdout_configs(stem, verdict):
    t = tiers.llm_blind_support(stem, "fp32", 256, 2400, _lm_ctx())
    assert t.tier == verdict
    if verdict == "wide":
        assert "model_type" in t.reason and "qwen3" in t.reason


def test_llm_blind_support_rules():
    ctx = _lm_ctx()
    ok = lambda **kw: tiers.llm_blind_support(**{"model": "llama-160m", "quant": "fp32", "seq": 128, "cpu_mhz": 2000, "ctx": ctx, **kw})
    assert ok().tier == "blind-supported" and ok(quant="int8-dynamic", cpu_mhz=1500, seq=512).tier == "blind-supported"
    assert ok(seq=1024).tier == "wide" and ok(seq=16).tier == "wide" and ok(seq=32).tier == "blind-supported"
    assert ok(quant="int8-static").tier == "refuse" and ok(quant="bf16").tier == "refuse"
    assert ok(threads=2).tier == "refuse" and ok(batch=2).tier == "refuse"
    assert ok(cpu_mhz="ondemand").tier == "wide" and ok(cpu_mhz=1800).tier == "wide"
    assert ok(cpu_mhz="2400").tier == "blind-supported"
    big = ok(model="tinyllama-1.1b")
    assert big.tier == "blind-supported"                                            # a training stem lies inside its own range
    assert tiers.llm_blind_support("llama-160m", "bf16", 128, 2000, dataclasses.replace(ctx, lm_quants=frozenset({"fp32", "bf16"}))).tier \
        == "blind-supported"                                                        # bf16 is allowed when the model gates it
    assert ok(model="hf-config:llama-160m").tier == "blind-supported"
    assert tiers.llm_blind_support("llama-160m", "fp32", 128, 2000, Context()).tier == "wide"       # no trained model type: wide
    # the range edges: a model just outside [min, max] of the training stems is wide
    lo, hi = ctx.lm_linear_range
    assert tiers.llm_blind_support("llama-160m", "fp32", 128, 2000, dataclasses.replace(ctx, lm_linear_range=(lo, 1.0e8))).tier == "wide"


def test_llm_quote_path_still_refuses_a_blind_llm():
    ctx = dataclasses.replace(_lm_ctx(), lm_quants=frozenset({"fp32", "int8-dynamic"}))
    t = tiers.tier_of(Request("llama-160m", llm=True, seq=128, quant="fp32"), ctx)
    assert t.tier == "refuse" and t.reason == tiers.LLM_BLIND_REFUSE


def test_with_lm_rates_calibrated_record_drops_the_uncalibrated_flag_and_names_the_file_sha():
    """Task 8: a record calibrated by `lm-calibrated-check` carries its file sha; the 'scale uncalibrated' flag goes, 'LM timing
    calibrated (<sha>)' comes, once; an uncalibrated record in the same quote keeps the old flag."""
    import lm
    gen = {"kind": "generate", "model": "smollm2-135m", "prompt_tokens": 128, "new_tokens": 32}
    sha = "ab12cd34ef56" + "0" * 52
    rec = lm.LMTiming("smollm2-135m", 128, "fp32", 2400, 2.0, 40.0, (), "x", calibrated=True, calibration_sha256=sha)
    out, flags = tiers.with_lm_rates([gen, {**gen}], _lmctx(rec), {})
    assert flags == [f"LM timing calibrated ({sha[:12]})"] and out[0]["tokens_per_s"] == pytest.approx(25.0)
    plain = lm.LMTiming("smollm2-135m", 128, "fp32", 2400, 2.0, 40.0, (), "x")
    assert not plain.calibrated and plain.calibration_sha256 is None
    assert tiers.with_lm_rates([gen], _lmctx(plain), {})[1] == [tiers.LM_SCALE_FLAG]


# ---- Task 11: split_flags, the P7-6 table exactly ------------------------------------------------------------------------------
def _en(group, request, tier, ape, n=3, role="gated", holdout="lockbox6", p7="", start=0):
    return pd.DataFrame({"holdout": holdout, "id": [f"{group}{request[0]}{tier[0]}{i + start}" for i in range(n)], "group": group,
                         "request": request, "tier": tier, "role": role, "ape": ape, "p7_2_status": p7})


def _ms(group, request, tier, n=10, cov=1.0, hw=0.05, role="gated", holdout="mission3", p7=""):
    return pd.DataFrame({"holdout": holdout, "cell_id": [f"{group}{request}{tier}{i}" for i in range(n)], "group": group, "request": request,
                         "tier": tier, "role": role, "covered": [i < cov * n for i in range(n)], "half_width_rel": hw, "p7_2_status": p7})


def _pk(group, request, tier, n=10, cov=1.0, role="gated", holdout="lockbox6", p7=""):
    d = _ms(group, request, tier, n, cov, role=role, holdout=holdout, p7=p7)
    return d.drop(columns=["half_width_rel"])


def good(cal=0.12, blind_=0.24, cov=1.0, hw=0.05, peak=1.0, groups=tiers.GROUPS, scored=("lockbox6", "lmhold")):
    """Frames in which every flag is met: per group blind spec rows, calibrated timed rows, mission and peak cells."""
    en = pd.concat([_en(g, "spec", "blind-supported", blind_) for g in groups] + [_en(g, "timed", "calibrated", cal) for g in groups])
    ms = pd.concat([_ms(g, r, t, cov=cov, hw=hw) for g in groups for r, t in (("spec", "blind-supported"), ("timed", "calibrated"))])
    pk = pd.concat([_pk(g, r, t, cov=peak) for g in groups for r, t in (("spec", "blind-supported"), ("timed", "calibrated"))])
    return {"energy": en, "missions": ms, "peaks": pk, "scored": set(scored), "llm_calibrated_enabled": True}


def flags(fr, **kw):
    return tiers.split_flags(fr, **kw)


def ready(fr, name, **kw):
    return flags(fr, **kw)[f"BATTERY_READY_{name}"]["ready"]


def test_every_flag_met_on_good_frames():
    r = flags(good())
    assert [k for k, v in r.items() if v["ready"]] == [f"BATTERY_READY_{g}" for g in ("CALIBRATED", "CORE", "VIT", "LLM")]
    assert [g["gate"] for g in r["BATTERY_READY_CORE"]["gates"]] == ["G-blind", "G-band", "G-peak"]
    assert [g["gate"] for g in r["BATTERY_READY_CALIBRATED"]["gates"]] == ["G-cal", "G-band", "G-peak"]


def test_gate_arithmetic_in_m_and_bounds():
    assert ready(good(cal=0.125), "CALIBRATED") and not ready(good(cal=0.1251), "CALIBRATED")      # M / 2 inclusive
    assert ready(good(blind_=0.25), "CORE") and not ready(good(blind_=0.2501), "CORE")             # M inclusive
    assert ready(good(blind_=0.35), "CORE", m=0.40, frozen_m=0.40)                                 # M is a parameter
    assert ready(good(cov=0.8), "CORE") and not ready(good(cov=0.7), "CORE")                       # 80 % band coverage
    assert ready(good(hw=0.25 / 3), "CORE") and not ready(good(hw=0.0834), "CORE")                 # median half-width M / 3
    assert ready(good(peak=0.9), "VIT") and not ready(good(peak=0.8), "VIT")                       # 90 % peak coverage
    assert not ready(good(peak=0.8), "CALIBRATED") and not ready(good(cov=0.7), "CALIBRATED")


def test_median_not_mean_half_width():
    fr = good()
    ms = _ms("core", "spec", "blind-supported", n=10)
    ms["half_width_rel"] = [0.01] * 8 + [0.9, 0.9]                        # mean 0.188 > M/3, median 0.01
    fr["missions"] = pd.concat([ms, fr["missions"][~((fr["missions"]["group"] == "core") & (fr["missions"]["request"] == "spec"))]])
    assert flags(fr)["BATTERY_READY_CORE"]["gates"][1]["passed"]


def test_flags_are_independent_and_filter_by_group():
    fr = good()
    fr["energy"].loc[(fr["energy"]["group"] == "vit") & (fr["energy"]["request"] == "spec"), "ape"] = 0.5
    r = flags(fr)
    assert [k for k, v in r.items() if not v["ready"]] == ["BATTERY_READY_VIT"]
    fr = good(groups=("core", "vit"))                                   # a group with no rows is not evaluable, not ready
    r = flags(fr)["BATTERY_READY_LLM"]
    assert not r["ready"] and all(g["value"].startswith("not evaluable") for g in r["gates"])


def test_the_request_and_tier_filters_of_each_flag():
    fr = good()
    bad = _en("core", "timed", "calibrated", 0.9, start=10)             # a bad calibrated row never enters CORE (spec rows only)
    fr["energy"] = pd.concat([fr["energy"], bad])
    assert ready(fr, "CORE") and not ready(fr, "CALIBRATED")
    fr = good()
    fr["energy"] = pd.concat([fr["energy"], _en("core", "spec", "blind-supported", 0.9, start=10)])   # a bad blind row never enters CALIBRATED
    assert ready(fr, "CALIBRATED") and not ready(fr, "CORE")
    fr = good()
    fr["energy"] = pd.concat([fr["energy"], _en("core", "timed", "blind-supported", 0.9, start=20)])  # a timed blind row enters neither
    assert all(v["ready"] for v in flags(fr).values())


def test_wide_refuse_and_exploratory_rows_never_enter_a_statistic():
    fr = good()
    junk = [_en("core", "spec", "wide", 0.9, start=30), _en("core", "spec", "refuse", 0.9, start=40),
            _en("core", "spec", "blind-supported", 0.9, role="exploratory", start=50),
            _en("core", "timed", "calibrated", 0.9, role="exploratory", start=60)]
    fr["energy"] = pd.concat([fr["energy"], *junk])
    fr["missions"] = pd.concat([fr["missions"], _ms("core", "spec", "wide", cov=0.0), _ms("core", "spec", "blind-supported", cov=0.0, role="exploratory"),
                                _ms("core", "timed", "calibrated", cov=0.0, role="exploratory")])
    fr["peaks"] = pd.concat([fr["peaks"], _pk("core", "spec", "refuse", cov=0.0), _pk("core", "timed", "calibrated", cov=0.0, role="exploratory")])
    assert all(v["ready"] for v in flags(fr).values())


def test_role_not_numbers_decides():
    """A refused row that carries numbers (its unrestricted prediction) stays out; a gated row without a number fails the gate."""
    fr = good()
    nan = _en("core", "spec", "blind-supported", float("nan"), n=1, start=70)
    fr["energy"] = pd.concat([fr["energy"], nan])
    r = flags(fr)["BATTERY_READY_CORE"]
    assert not r["ready"] and "NaN" in r["gates"][0]["value"] and r["gates"][0]["gate"] == "G-blind"


def test_n_min_and_not_evaluable_values():
    fr = good()
    fr["energy"] = fr["energy"][~((fr["energy"]["group"] == "core") & (fr["energy"]["request"] == "spec"))]
    fr["energy"] = pd.concat([fr["energy"], _en("core", "spec", "blind-supported", 0.01, n=2, start=80)])      # 2 configurations < N_MIN
    g = flags(fr)["BATTERY_READY_CORE"]["gates"][0]
    assert not g["passed"] and g["value"].startswith("not evaluable") and "2" in g["value"]
    fr["energy"] = pd.concat([fr["energy"], _en("core", "spec", "blind-supported", 0.01, n=1, start=90)])      # 3 are enough
    assert flags(fr)["BATTERY_READY_CORE"]["gates"][0]["passed"]
    fr = good()
    fr["missions"] = pd.concat([_ms("core", "spec", "blind-supported", n=2),
                                fr["missions"][~((fr["missions"]["group"] == "core") & (fr["missions"]["request"] == "spec"))]])
    g = flags(fr)["BATTERY_READY_CORE"]["gates"][1]
    assert not g["passed"] and g["value"].startswith("not evaluable")
    fr = good()
    fr["peaks"] = fr["peaks"][~((fr["peaks"]["group"] == "core") & (fr["peaks"]["request"] == "spec"))]
    g = flags(fr)["BATTERY_READY_CORE"]["gates"][2]
    assert not g["passed"] and g["value"].startswith("not evaluable")


def test_an_llm_configuration_counts_once_with_two_phase_rows():
    fr = good()
    llm = _en("llm", "spec", "blind-supported", 0.1, n=2)
    llm2 = llm.assign(phase="decode")
    fr["energy"] = pd.concat([fr["energy"][~((fr["energy"]["group"] == "llm") & (fr["energy"]["request"] == "spec"))], llm.assign(phase="prefill"), llm2])
    g = flags(fr)["BATTERY_READY_LLM"]["gates"][0]
    assert not g["passed"] and g["value"].startswith("not evaluable")                  # 4 rows, 2 configurations
    fr["energy"] = pd.concat([fr["energy"], _en("llm", "spec", "blind-supported", 0.1, n=1, start=5)])
    assert flags(fr)["BATTERY_READY_LLM"]["gates"][0]["passed"]


def test_frames_without_tier_request_or_role_make_every_gate_not_evaluable():
    for drop in ("tier", "request", "role"):
        fr = good()
        fr = {**fr, **{k: fr[k].drop(columns=[drop]) for k in ("energy", "missions", "peaks")}}
        r = flags(fr)
        assert not any(v["ready"] for v in r.values())
        for v in r.values():
            assert all(g["value"].startswith("not evaluable") and drop in g["value"] for g in v["gates"])
    assert not tiers.split_flags({}) ["BATTERY_READY_CORE"]["ready"]


def test_nan_in_a_gated_row_fails_with_a_reason():
    fr = good()
    fr["missions"] = fr["missions"].astype({"covered": float})
    fr["missions"].loc[fr["missions"].index[0], "covered"] = float("nan")             # core spec mission row
    g = flags(fr)["BATTERY_READY_CORE"]["gates"][1]
    assert not g["passed"] and "NaN" in g["value"]
    fr = good()
    fr["peaks"] = fr["peaks"].astype({"covered": float})
    fr["peaks"].loc[fr["peaks"].index[0], "covered"] = float("nan")
    assert not ready(fr, "CORE") and "NaN" in flags(fr)["BATTERY_READY_CORE"]["gates"][2]["value"]
    fr = good()
    fr["energy"].loc[fr["energy"].index[-1], "ape"] = float("nan")                      # a calibrated row
    assert not ready(fr, "CALIBRATED")


def test_tier_alias_blind():
    fr = good()
    fr["energy"]["tier"] = fr["energy"]["tier"].replace({"blind-supported": "blind"})
    assert ready(fr, "CORE")


def test_holdout_not_scored_message():
    fr = good(scored=("lockbox6",))
    r = flags(fr)["BATTERY_READY_LLM"]
    assert not r["ready"] and all(g["value"] == "not evaluable: lmhold not scored" for g in r["gates"])
    assert ready(fr, "CORE") and ready(fr, "VIT")
    assert not ready(fr, "CALIBRATED") and "lmhold not scored" in flags(fr)["BATTERY_READY_CALIBRATED"]["gates"][0]["value"]
    fr["llm_calibrated_enabled"] = False                                                 # P4-c not met: the LLM holdout is not needed
    assert ready(fr, "CALIBRATED")
    r = flags(good(scored=("lmhold",)))["BATTERY_READY_CORE"]
    assert not r["ready"] and "lockbox6 not scored" in r["gates"][0]["value"]


def test_margin_other_than_the_frozen_one_is_exploratory():
    r = flags(good(blind_=0.35), m=0.40, frozen_m=0.25)["BATTERY_READY_CORE"]
    assert r["ready"] and r["exploratory"] and "exploratory" in r["note"]
    r = flags(good(), m=0.25, frozen_m=0.25)["BATTERY_READY_CORE"]
    assert not r["exploratory"] and r["note"] == ""


def test_p7_2_status_is_reported_with_the_calibrated_gates():
    fr = good()
    fr["energy"].loc[fr["energy"]["request"] == "timed", "p7_2_status"] = "nominal"
    fr["missions"].loc[fr["missions"]["request"] == "timed", "p7_2_status"] = "not met"
    r = flags(fr)["BATTERY_READY_CALIBRATED"]
    assert r["ready"]                                                                   # the value is computed as pre-registered, the label is added
    cal, band, peak = r["gates"]
    assert cal["p7_2"] == {"nominal": 9} and "nominal" in cal["value"]
    assert band["p7_2"] == {"not met": 30} and "not met" in band["value"]
    assert peak["p7_2"] == {} and flags(fr)["BATTERY_READY_CORE"]["gates"][0]["p7_2"] == {}


def sidecar(d, prefix, exploratory=False):
    """The `<set>_score_meta.json` a real score writes next to its frames (a missing one makes the set exploratory)."""
    import json
    (d / f"{prefix}_score_meta.json").write_text(json.dumps({"exploratory": exploratory, "label": "x"}))


def test_a_missing_score_meta_sidecar_labels_every_flag_exploratory(tmp_path, capsys):
    fr = good(scored=())
    for prefix, pick in (("lockbox6", lambda g: g != "llm"), ("lmhold", lambda g: g == "llm")):
        d = tmp_path / prefix
        d.mkdir()
        for k in ("energy", "missions", "peaks"):
            fr[k][fr[k]["group"].map(pick)].assign(holdout=prefix).to_csv(d / f"{prefix}_{k}.csv", index=False)
        sidecar(d, prefix)
        got = tiers.read_score_frames(d)
        assert got["exploratory"] is False and not any(v["exploratory"] for v in flags(got).values())      # present, false: confirmatory
        (d / f"{prefix}_score_meta.json").unlink()
        got = tiers.read_score_frames(d)
        assert got["scored"] == {prefix} and got["exploratory"] is True and "score_meta" in got["exploratory_label"]
        assert all(v["exploratory"] for v in flags(got).values())
        assert cli.main(["battery-ready", "--round", "r7", "--scores", str(d)]) == 0
        lines = capsys.readouterr().out.splitlines()
        assert lines and all("[EXPLORATORY]" in ln for ln in lines)


def test_read_score_frames_concatenates_and_reports_missing_sets(tmp_path):
    assert tiers.read_score_frames(tmp_path) is None
    fr = good(scored=())
    for k in ("energy", "missions", "peaks"):
        fr[k][fr[k]["group"] != "llm"].to_csv(tmp_path / f"lockbox6_{k}.csv", index=False)
    sidecar(tmp_path, "lockbox6")
    got = tiers.read_score_frames(tmp_path)
    assert got["scored"] == {"lockbox6"} and set(got["energy"]["group"]) == {"core", "vit"}
    assert ready(got, "CORE") and not ready(got, "LLM") and "lmhold not scored" in flags(got)["BATTERY_READY_LLM"]["gates"][0]["value"]
    for k in ("energy", "missions", "peaks"):
        fr[k][fr[k]["group"] == "llm"].assign(holdout="lmhold").to_csv(tmp_path / f"lmhold_{k}.csv", index=False)
    sidecar(tmp_path, "lmhold")
    got = tiers.read_score_frames(tmp_path)
    assert got["scored"] == {"lockbox6", "lmhold"} and set(got["energy"]["group"]) == {"core", "vit", "llm"}
    assert all(v["ready"] for v in flags(got).values())
    (tmp_path / "lmhold_peaks.csv").unlink()                                             # a partial set is reported per gate, not read
    got = tiers.read_score_frames(tmp_path)
    assert got["scored"] == {"lockbox6"}


def test_read_score_frames_reads_the_frozen_margin_and_p4c(tmp_path):
    import json
    for k, df in good(scored=()).items():
        if k in ("energy", "missions", "peaks"):
            df.to_csv(tmp_path / f"lockbox6_{k}.csv", index=False)
    sidecar(tmp_path, "lockbox6")
    (tmp_path / "frozen").mkdir()
    (tmp_path / "frozen" / "rules.json").write_text(json.dumps({"margin": 0.3, "llm_calibrated_enabled": False}))
    got = tiers.read_score_frames(tmp_path)
    assert got["frozen_m"] == 0.3 and got["llm_calibrated_enabled"] is False
    assert tiers.read_score_frames(tmp_path.parent / "nowhere") is None


def test_cli_scored_prints_four_flags_and_labels(tmp_path, capsys):
    for k, df in good(scored=()).items():
        if k in ("energy", "missions", "peaks"):
            df[df["group"] != "llm"].to_csv(tmp_path / f"lockbox6_{k}.csv", index=False)
    sidecar(tmp_path, "lockbox6")
    assert cli.main(["battery-ready", "--round", "r7", "--scores", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "BATTERY_READY_CORE: true" in out and "BATTERY_READY_VIT: true" in out
    assert "BATTERY_READY_LLM: false" in out and "BATTERY_READY_CALIBRATED: false" in out and "lmhold not scored" in out
    assert cli.main(["battery-ready", "--round", "r7", "--scores", str(tmp_path), "--margin", "0.4"]) == 0
    assert "exploratory" in capsys.readouterr().out


def test_cli_margin_defaults_to_the_frozen_m(tmp_path, capsys):
    import json
    for k, df in good(blind_=0.30, scored=()).items():
        if k in ("energy", "missions", "peaks"):
            df.to_csv(tmp_path / f"lockbox6_{k}.csv", index=False)
    sidecar(tmp_path, "lockbox6")
    (tmp_path / "frozen").mkdir()
    (tmp_path / "frozen" / "rules.json").write_text(json.dumps({"margin": 0.4, "llm_calibrated_enabled": False}))
    assert cli.main(["battery-ready", "--round", "r7", "--scores", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "BATTERY_READY_CORE: true" in out and "exploratory" not in out        # M = 0.4 is the frozen one here
