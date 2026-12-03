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


@pytest.mark.parametrize("col,val", [("ape", float("nan")), ("covered", float("nan")), ("half_width_rel", float("nan"))])
def test_nan_fails_gate_with_reason(col, val):
    fr = frames()
    key = "energy" if col == "ape" else "missions" if col == "half_width_rel" else "peaks"
    if col == "covered":
        fr["missions"] = fr["missions"].astype({"covered": float})
        fr["missions"].loc[0, "covered"] = val                                  # core group's mission row
        r = tiers.split_flags(fr)["BATTERY_READY_CORE"]
    else:
        fr[key] = fr[key].astype({col: float})
        fr[key].loc[fr[key].index[0] if key != "energy" else 3, col] = val       # core blind row for energy
        r = tiers.split_flags(fr)["BATTERY_READY_CORE"]
    assert not r["ready"] and any("NaN" in g["value"] for g in r["gates"] if not g["passed"])


def test_nan_peak_covered_and_calibrated_ape():
    fr = frames()
    fr["peaks"] = fr["peaks"].astype({"covered": float})
    fr["peaks"].loc[0, "covered"] = float("nan")
    assert not tiers.split_flags(fr)["BATTERY_READY_CORE"]["ready"]
    fr = frames()
    fr["energy"].loc[0, "ape"] = float("nan")
    assert not tiers.split_flags(fr)["BATTERY_READY_CALIBRATED"]["ready"]


def test_calibrated_uses_tier_column_or_pools():
    fr = frames()
    r = tiers.split_flags(fr)["BATTERY_READY_CALIBRATED"]
    assert r["note"] == "pooled across tiers"
    fr["missions"]["tier"] = ["blind"] * 20 + ["calibrated"] * 40
    fr["peaks"]["tier"] = ["blind"] * 20 + ["calibrated"] * 40
    fr["missions"].loc[:19, "covered"] = False                                  # bad rows are all blind
    r = tiers.split_flags(fr)["BATTERY_READY_CALIBRATED"]
    assert r["ready"] and r["note"] == ""
    fr["missions"].loc[20:, "covered"] = False                                  # now the calibrated rows are bad
    assert not tiers.split_flags(fr)["BATTERY_READY_CALIBRATED"]["ready"]


def test_tier_aliases_in_energy_frame():
    fr = frames()
    fr["energy"]["tier"] = fr["energy"]["tier"].replace({"blind": "blind-supported"})
    assert tiers.split_flags(fr)["BATTERY_READY_CORE"]["ready"]
    fr["energy"].loc[3, "ape"] = 0.3
    assert not tiers.split_flags(fr)["BATTERY_READY_CORE"]["ready"]


def _band_frames(covered_n, n=10, hw=0.08, hws=None, group="core"):
    ms = pd.DataFrame({"group": group, "covered": [i < covered_n for i in range(n)],
                       "half_width_rel": hws if hws is not None else [hw] * n})
    pk = pd.DataFrame({"group": group, "covered": [i < covered_n for i in range(n)]})
    en = pd.DataFrame({"group": [group] * 2, "tier": ["calibrated", "blind"], "ape": [0.01, 0.01]})
    return {"energy": en, "missions": ms, "peaks": pk}


def test_boundaries_exact():
    r = lambda fr, f="BATTERY_READY_CORE": tiers.split_flags(fr)[f]       # noqa: E731
    assert [g["passed"] for g in r(_band_frames(8))["gates"]][1] is True          # 80 % band coverage
    assert [g["passed"] for g in r(_band_frames(7, n=10))["gates"]][1] is False
    assert [g["passed"] for g in r(_band_frames(9))["gates"]][2] is True          # 90 % peak coverage
    assert [g["passed"] for g in r(_band_frames(89, n=100))["gates"]][2] is False
    assert [g["passed"] for g in r(_band_frames(10, hw=0.25 / 3))["gates"]][1] is True   # half-width exactly M/3
    assert [g["passed"] for g in r(_band_frames(10, hw=0.0834))["gates"]][1] is False


def test_median_not_mean_half_width():
    fr = _band_frames(10, hws=[0.01] * 8 + [0.9, 0.9])                  # mean 0.188 > M/3, median 0.01
    assert tiers.split_flags(fr)["BATTERY_READY_CORE"]["gates"][1]["passed"]


def test_group_filtering_differs():
    fr = _band_frames(10)
    fr["missions"] = pd.concat([fr["missions"], pd.DataFrame({"group": "vit", "covered": [False] * 5, "half_width_rel": 0.5})])
    fr["peaks"] = pd.concat([fr["peaks"], pd.DataFrame({"group": "vit", "covered": [False] * 5})])
    fr["energy"] = pd.concat([fr["energy"], pd.DataFrame({"group": ["vit"], "tier": ["blind"], "ape": [0.01]})])
    r = tiers.split_flags(fr)
    assert r["BATTERY_READY_CORE"]["ready"] and not r["BATTERY_READY_VIT"]["ready"]


def test_calibrated_band_and_peak_gates():
    r = tiers.split_flags(_band_frames(10))["BATTERY_READY_CALIBRATED"]
    assert r["ready"] and [g["gate"] for g in r["gates"]] == ["G-cal", "G-band", "G-peak"]
    assert not tiers.split_flags(_band_frames(7))["BATTERY_READY_CALIBRATED"]["gates"][1]["passed"]
    assert not tiers.split_flags(_band_frames(8))["BATTERY_READY_CALIBRATED"]["gates"][2]["passed"]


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


def test_energy_gates_need_the_tier_column():
    """M3: an energy frame without `tier` must not pool blind and calibrated rows."""
    fr = frames()
    no_tier = {**fr, "energy": fr["energy"].drop(columns=["tier"])}
    flags = tiers.split_flags(no_tier)
    g = flags["BATTERY_READY_CALIBRATED"]["gates"][0]
    assert g["gate"] == "G-cal" and not g["passed"] and "tier" in g["value"]
    assert not flags["BATTERY_READY_CORE"]["gates"][0]["passed"] and "tier" in flags["BATTERY_READY_CORE"]["gates"][0]["value"]
    assert tiers.split_flags(fr)["BATTERY_READY_CALIBRATED"]["gates"][0]["passed"]
