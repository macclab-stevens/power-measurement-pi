"""R8 tiers tests (Task 9): P8-4 precedence matrix, D3=B mission scope, additive split_flags / read_score_frames."""
import json

import pandas as pd
import pytest

import mode_a_models as mm
import r7freeze
import tiers
import tiers_r8 as t8

FAM = {
    "resnet50": "resnet",
    "shufv2x15": "mobile",
    "yolo11n": "yolo",
    "swint": "swin",
    "swins": "swin",
    "vitb16": "vit",
    "vitb32": "vit",
    "alexnet": "alexnet",
    "swinv2b": "swin",
}


@pytest.fixture(autouse=True)
def _patch_family(monkeypatch):
    monkeypatch.setattr(mm, "FAMILY", {**mm.FAMILY, **FAM})


def RULES(*, int8_cal_enabled=False, int8_blind_enabled=False, vit_supported=False, soak_enabled=True):
    return {
        "schema": t8.R8_RULES_SCHEMA,
        "statuses": {},
        "int8_cal_enabled": int8_cal_enabled,
        "int8_blind_enabled": int8_blind_enabled,
        "vit_supported": vit_supported,
        "llm_blind_candidate": False,
        "llm_calibrated_enabled": False,
        "fp16_enabled": False,
        "seen_band": "conformal",
        "peak_q": 0.975,
        "soak_enabled": soak_enabled,
        "train_precisions": ["fp32"],
        "capped_families": [] if vit_supported else ["vit", "swin", "maxvit"],
        "margin": 0.25,
    }


def _frames(scored):
    en = pd.DataFrame(columns=["holdout", "id", "group", "request", "tier", "role", "ape", "p7_2_status"])
    ms = pd.DataFrame(columns=["holdout", "group", "request", "tier", "role", "covered", "half_width_rel", "p7_2_status"])
    pk = pd.DataFrame(columns=["holdout", "group", "request", "tier", "role", "covered", "p7_2_status"])
    return {"energy": en, "missions": ms, "peaks": pk, "scored": set(scored)}


def ctx(**kw):
    base = tiers.Context(
        train_models=frozenset(FAM) - {"swinv2b", "shufv2x15"} | {"mbv2"},
        train_precisions=frozenset({"fp32"}),
        macs_lo=4e7,
        macs_hi=8e10,
        trained_classes=frozenset({"conv", "linear"}),
    )
    return t8.tier_context_r8(
        base,
        RULES(**kw),
        {("resnet", "int8-static"), ("mobile", "int8-static"), ("swin", "int8-dynamic"), ("vit", "int8-dynamic")},
        timings={
            ("resnet50", 288, "int8-static"): object(),
            ("swins", 288, "int8-dynamic"): object(),
            ("swins", 224, "fp32"): object(),
            ("alexnet", 224, "int8-dynamic"): object(),
            ("vitb32", 320, "int8-static"): object(),
            ("shufv2x15", 224, "int8-static"): object(),
            ("shufv2x15", 224, "fp16"): object(),
        },
    )


A = dict(int8_cal_enabled=True, int8_blind_enabled=False, vit_supported=True)
B = dict(int8_cal_enabled=False, int8_blind_enabled=False, vit_supported=False)
MATRIX = [  # model, imgsz, quant, timed, tier under rules A, tier under rules B
    ("resnet50", 224, "fp32", False, "blind-supported", "blind-supported"),
    ("resnet50", 288, "int8-static", True, "calibrated", "refuse"),
    ("resnet50", 288, "int8-static", False, "refuse", "refuse"),
    ("alexnet", 224, "int8-dynamic", True, "refuse", "refuse"),
    ("swins", 288, "int8-dynamic", True, "calibrated", "refuse"),
    ("swins", 224, "fp32", True, "calibrated", "wide"),
    ("vitb32", 320, "int8-static", True, "refuse", "refuse"),
    ("shufv2x15", 224, "fp16", True, "refuse", "refuse"),
    ("shufv2x15", 224, "int8-static", True, "calibrated", "refuse"),
    ("swinv2b", 224, "fp32", False, "blind-supported", "wide"),
]


@pytest.mark.parametrize("model,imgsz,quant,timed,a,b", MATRIX)
def test_tier_matrix_r8(model, imgsz, quant, timed, a, b):
    for kw, want in ((A, a), (B, b)):
        req = tiers.Request(model=model, imgsz=imgsz, quant=quant, macs=1e9)
        assert t8.tier_of_r8(req, ctx(**kw), timed).tier == want, (model, quant, kw)


def test_blind_int8_unlocks_only_with_p3a():
    c = ctx(int8_cal_enabled=True, int8_blind_enabled=True, vit_supported=True)
    assert t8.tier_of_r8(tiers.Request(model="resnet50", imgsz=224, quant="int8-static", macs=1e9), c, False).tier == "blind-supported"
    # Even when a timing record exists in ctx.timings, timed=False stays blind-supported (never calibrated)
    assert t8.tier_of_r8(tiers.Request(model="resnet50", imgsz=288, quant="int8-static", macs=1e9), c, False).tier == "blind-supported"


def test_vit_cap_and_untrained_int8_family_precedence():
    # P3-b missed caps timed ViT int8-dynamic at wide even when P3-a_cal is met
    c = ctx(int8_cal_enabled=True, int8_blind_enabled=False, vit_supported=False)
    assert t8.tier_of_r8(tiers.Request(model="swins", imgsz=288, quant="int8-dynamic", macs=1e9), c, True).tier == "wide"
    # Family not in int8_families is refused even when P3-a_cal is met
    c_no_mob = t8.tier_context_r8(
        tiers.Context(train_models=frozenset({"resnet50"}), macs_lo=4e7, macs_hi=8e10),
        RULES(**A),
        {("resnet", "int8-static")},
        timings={("shufv2x15", 224, "int8-static"): object()},
    )
    assert t8.tier_of_r8(tiers.Request(model="shufv2x15", imgsz=224, quant="int8-static", macs=1e9), c_no_mob, True).tier == "refuse"


def test_thread_and_batch_refusals_survive():
    assert t8.tier_of_r8(tiers.Request(model="resnet50", threads=1, macs=1e9), ctx(**A), False).tier == "refuse"
    assert t8.tier_of_r8(tiers.Request(model="resnet50", batch=2, macs=1e9), ctx(**A), False).tier == "refuse"


def test_fp16_refusal_precedes_threads_and_batch():
    t = t8.tier_of_r8(tiers.Request(model="shufv2x15", imgsz=224, quant="fp16", threads=2, batch=2, macs=1e9), ctx(**A), True)
    assert t.tier == "refuse" and "fp16" in t.reason and "threads" not in t.reason and "batch" not in t.reason


def test_tier_context_r8_vit_rules_fail_closed():
    base = tiers.Context(train_models=frozenset({"swins"}), macs_lo=4e7, macs_hi=8e10)
    with pytest.raises(ValueError, match="capped_families") as exc_info:
        t8.tier_context_r8(base, {"schema": t8.R8_RULES_SCHEMA}, set())
    assert "vit_supported" in str(exc_info.value)

    c_false = t8.tier_context_r8(base, {"vit_supported": False}, set())
    assert c_false.capped_families == frozenset(r7freeze.VIT_FAMILIES)
    assert t8.tier_of_r8(tiers.Request(model="swins", imgsz=224, quant="fp32", macs=1e9), c_false, False).tier == "wide"

    c_true = t8.tier_context_r8(base, {"vit_supported": True}, set())
    assert c_true.capped_families == frozenset()
    assert t8.tier_of_r8(tiers.Request(model="swins", imgsz=224, quant="fp32", macs=1e9), c_true, False).tier == "blind-supported"


def test_timed_int8_without_timing_record_treated_as_not_timed():
    # (resnet50, 224, int8-static) has no entry in ctx().timings; only 288 does
    req = tiers.Request(model="resnet50", imgsz=224, quant="int8-static", macs=1e9)
    t_disabled = t8.tier_of_r8(req, ctx(int8_cal_enabled=True, int8_blind_enabled=False, vit_supported=True), True)
    assert t_disabled.tier == "refuse" and "blind int8 is disabled" in t_disabled.reason

    for cal_ok in (True, False):
        c_enabled = ctx(int8_cal_enabled=cal_ok, int8_blind_enabled=True, vit_supported=True)
        t_enabled = t8.tier_of_r8(req, c_enabled, True)
        assert t_enabled.tier == "blind-supported"


def test_mission_scope_tier_d3_b():
    assert t8.mission_scope_tier(2160, ctx(**A, soak_enabled=False)).tier == "wide" and t8.mission_scope_tier(2160, ctx(**A)) is None
    assert t8.mission_scope_tier(1800, ctx(**A, soak_enabled=False)) is None


def test_split_flags_default_holdout_sets_unchanged():
    f = _frames(["lockbox6"])  # one scored set only
    out = tiers.split_flags(f)
    assert out["BATTERY_READY_LLM"]["gates"][0]["value"].endswith("lmhold not scored")
    out8 = tiers.split_flags(_frames(["lockbox7"]), holdout_sets=("lockbox7", "lmhold2"))
    assert out8["BATTERY_READY_LLM"]["gates"][0]["value"].endswith("lmhold2 not scored")


def test_read_score_frames_prefixes(tmp_path):
    for p in ("lockbox7", "lmhold2"):
        for k in ("energy", "missions", "peaks"):
            pd.DataFrame({"holdout": [p]}).to_csv(tmp_path / f"{p}_{k}.csv", index=False)
        (tmp_path / f"{p}_score_meta.json").write_text(json.dumps({"exploratory": False}))
    f = tiers.read_score_frames(tmp_path, prefixes=("lockbox7", "lmhold2"))
    assert f["scored"] == {"lockbox7", "lmhold2"} and tiers.read_score_frames(tmp_path) is None
