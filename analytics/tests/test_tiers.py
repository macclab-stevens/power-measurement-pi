"""R7 tiers (Task 15): each tier rule, the gate arithmetic in M, the split flags, the not-scored message, R6 output unchanged."""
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


def test_calibrated_with_timing_even_fp16():
    assert tiers.tier_of(Request("resnet18"), CTX).tier == "calibrated"
    assert tiers.tier_of(Request("resnet18", quant="fp16"), CTX).tier == "calibrated"


def test_blind_supported_and_unchecked():
    t = blind()
    assert t.tier == "blind-supported" and t.unchecked == ("op-class coverage",)
    t = blind(op_graph=graph(conv_kxk=995.0, other=5.0))
    assert t.tier == "blind-supported" and t.unchecked == ()


def test_wide_rules():
    assert blind(model="vitb16").tier == "wide"                      # family not in training
    assert blind(novel=True).tier == "wide"
    assert blind(macs=1e12).tier == "wide"
    assert blind(macs=float("nan")).tier == "wide"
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


def frames(cal=0.12, blind_=0.24, cov=0.85, hw=0.08, peak=0.95):
    en = pd.DataFrame({"group": ["core", "vit", "llm"] * 2, "tier": ["calibrated"] * 3 + ["blind"] * 3,
                       "ape": [0.01, cal, 0.02, blind_, 0.1, 0.1]})
    n = 20
    ms = pd.DataFrame({"group": ["core"] * n + ["vit"] * n + ["llm"] * n, "covered": [i < cov * n for i in range(n)] * 3,
                       "half_width_rel": [hw] * (3 * n)})
    pk = pd.DataFrame({"group": ["core"] * n + ["vit"] * n + ["llm"] * n, "covered": [i < peak * n for i in range(n)] * 3})
    return {"energy": en, "missions": ms, "peaks": pk}


def test_gate_arithmetic_in_m():
    assert all(r["ready"] for r in tiers.split_flags(frames()).values())
    f = lambda **k: tiers.split_flags(frames(**k))                         # noqa: E731
    assert f(cal=0.125)["BATTERY_READY_CALIBRATED"]["ready"]               # M/2 = 0.125 inclusive
    assert not f(cal=0.13)["BATTERY_READY_CALIBRATED"]["ready"]
    assert not f(blind_=0.26)["BATTERY_READY_CORE"]["ready"] and f(blind_=0.26)["BATTERY_READY_VIT"]["ready"]
    assert not f(cov=0.75)["BATTERY_READY_CORE"]["ready"]
    assert not f(hw=0.09)["BATTERY_READY_CORE"]["ready"] and f(hw=0.08)["BATTERY_READY_CORE"]["ready"]  # M/3 = 0.0833
    assert not f(peak=0.85)["BATTERY_READY_LLM"]["ready"]
    assert tiers.split_flags(frames(blind_=0.35), m=0.40)["BATTERY_READY_CORE"]["ready"]   # M is a parameter


def test_split_flags_are_independent():
    fr = frames()
    fr["energy"].loc[(fr["energy"]["group"] == "vit") & (fr["energy"]["tier"] == "blind"), "ape"] = 0.5
    r = tiers.split_flags(fr)
    assert [k for k, v in r.items() if not v["ready"]] == ["BATTERY_READY_VIT"]
    fr["energy"] = fr["energy"][fr["energy"]["group"] != "llm"]            # a group with no rows is not ready
    assert not tiers.split_flags(fr)["BATTERY_READY_LLM"]["ready"]


def test_cli_not_scored(tmp_path, capsys):
    assert cli.main(["battery-ready", "--round", "r7", "--scores", str(tmp_path)]) == 0
    assert capsys.readouterr().out.strip() == "not scored yet (lockbox 6 not measured)"


def test_cli_scored_prints_four_flags(tmp_path, capsys):
    for k, df in frames().items():
        df.to_csv(tmp_path / tiers.SCORE_FILES[k], index=False)
    assert cli.main(["battery-ready", "--round", "r7", "--scores", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    for g in ("CALIBRATED", "CORE", "VIT", "LLM"):
        assert f"BATTERY_READY_{g}: true" in out


def test_fp16_flag_text():
    assert mission.FP16_FLAG.startswith("fp16 speed on the Pi 5 CPU is model-dependent")
    assert "200x slower" in mission.FP16_FLAG and mission.FP16_FLAG.endswith("(calibrated tier)")
