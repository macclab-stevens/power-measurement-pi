"""R7 Phase 7 Task 5: the pre-registration guard, the mechanical freeze rules (P7-4), the mission tier / group and the wide band
(P7-5), the lockbox-6 registry and FAMILY labels (P7-1). Nothing here fits or reads a holdout."""
import dataclasses
import math
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import data
import lm
import mission
import mode_a_models
import r7
import r7freeze
import tiers
from tiers import Tier

REPO = Path(__file__).resolve().parents[2]
PLAN_REL = "docs/superpowers/plans/2026-12-04-r7-phase7.md"
CRITERIA = ("P3-a", "P3-b", "P4-a", "P4-b", "P4-c", "P5-a")


def git_show(rev: str) -> str:
    return subprocess.run(["git", "show", f"{rev}:{PLAN_REL}"], cwd=REPO, check=True, capture_output=True, text=True).stdout


def exits(**status) -> pd.DataFrame:
    """A synthetic exit_checks frame: every criterion `met` unless `status` (P3_a=... keyword with `_` for `-`) says otherwise."""
    st = {c: "met" for c in CRITERIA} | {"P5-b": "deferred"} | {k.replace("_", "-"): v for k, v in status.items()}
    return pd.DataFrame({"criterion_id": list(st), "status": list(st.values())})


PERIPHERAL = pd.DataFrame({
    "kind": ["camera", "camera", "radio", "radio"], "fps": [15.0, 5.0, np.nan, np.nan], "mode": [np.nan, np.nan, "tx", "idle"],
    "mbps": [np.nan, np.nan, 5.0, 0.0], "cpu_mhz": [2400, 1500, 2400, 2400], "reproducible": [True, False, "True", "False"]})


# ------------------------------------------------------------------ pre-registration guard

def test_prereg_section_is_pinned_to_the_rev_1_commit():
    assert r7freeze.PLAN == REPO / PLAN_REL and r7freeze.PREREG_COMMIT == "2852555457d39d77853e3e071fb1389ca639de7b"
    now, then = r7freeze.prereg_section(git_show("HEAD")), r7freeze.prereg_section(git_show(r7freeze.PREREG_COMMIT))
    assert then.startswith(r7freeze.PREREG_HEADING) and now == then
    assert "#### P7-1." in then and "#### P7-7." in then and "### Task 1" not in then and not then.rstrip().endswith("---")
    assert r7freeze.prereg_section(r7freeze.PLAN.read_text()).startswith("### Pre-registered Phase 7 protocol")


def test_prereg_section_rule_and_header_line():
    text = "a\n### Pre-registered Phase 7 protocol\nrule\n\n---\n\n### Task 1: x\nbody\n"
    assert r7freeze.prereg_section(text) == "### Pre-registered Phase 7 protocol\nrule\n\n"
    with pytest.raises(ValueError):
        r7freeze.prereg_section("### Pre-registered Phase 7 protocol\nno end\n")
    h = r7freeze.header_line()
    assert h.startswith(f"prereg_commit {r7freeze.PREREG_COMMIT} plan docs/superpowers/plans/2026-12-04-r7-phase7.md")
    assert f"protocol_commit {r7.PROTOCOL_COMMIT}" in h and "exploratory" not in h
    assert r7freeze.header_line("exploratory").endswith(" exploratory")


def test_constants():
    assert (r7freeze.N_MIN, r7freeze.MARGIN) == (3, 0.25) and r7freeze.VIT_FAMILIES == r7.VIT_FAMILIES
    assert r7freeze.OUT_FROZEN == r7.OUT / "frozen" and r7freeze.OUT_FROZEN_LLM == r7.OUT / "frozen_llm"
    assert r7freeze.OUT_P7 == r7.OUT / "p7"


# ------------------------------------------------------------------ freeze_rules (P7-4)

def test_all_met():
    r = r7freeze.freeze_rules(exits(), PERIPHERAL, 0.25)
    assert r["schema"] == "r7-p7-rules-1" and r["margin"] == 0.25
    assert r["int8_enabled"] and r["train_precisions"] == ["fp32", "int8"] and r["vit_supported"] and r["capped_families"] == []
    assert r["llm_blind_candidate"] and r["llm_calibrated_enabled"] and r["fp16_enabled"] is False
    assert r["statuses"] == {c: "met" for c in CRITERIA}


@pytest.mark.parametrize("status", ["not met", "not evaluable", "deferred"])
def test_each_criterion_disables_only_its_capability(status):
    base = r7freeze.freeze_rules(exits(), PERIPHERAL, 0.25)
    a = r7freeze.freeze_rules(exits(P3_a=status), PERIPHERAL, 0.25)
    assert not a["int8_enabled"] and a["train_precisions"] == ["fp32"] and a["statuses"]["P3-a"] == status
    assert a["vit_supported"] and a["llm_blind_candidate"] and a["llm_calibrated_enabled"]
    b = r7freeze.freeze_rules(exits(P3_b=status), PERIPHERAL, 0.25)
    assert not b["vit_supported"] and b["capped_families"] == ["vit", "swin", "maxvit"] and b["int8_enabled"]
    for crit in ("P4-a", "P4-b"):                              # either one off disables the blind-LLM candidate
        c = r7freeze.freeze_rules(exits(**{crit: status}), PERIPHERAL, 0.25)
        assert not c["llm_blind_candidate"] and c["llm_calibrated_enabled"] and c["int8_enabled"]
    d = r7freeze.freeze_rules(exits(P4_c=status), PERIPHERAL, 0.25)
    assert not d["llm_calibrated_enabled"] and d["llm_blind_candidate"]
    e = r7freeze.freeze_rules(exits(P5_a=status), PERIPHERAL, 0.25)
    assert e["peripheral_reproducible"] == base["peripheral_reproducible"] and e["statuses"]["P5-a"] == status
    assert not any(e[k] != base[k] for k in ("int8_enabled", "vit_supported", "llm_blind_candidate", "llm_calibrated_enabled"))


def test_status_must_be_exactly_met():
    assert not r7freeze.freeze_rules(exits(P3_a="Met"), PERIPHERAL, 0.25)["int8_enabled"]
    assert not r7freeze.freeze_rules(exits(P3_a="met "), PERIPHERAL, 0.25)["int8_enabled"]


def test_missing_criterion_or_exit_file_raises(tmp_path):
    for crit in CRITERIA:
        with pytest.raises(ValueError, match=crit):
            r7freeze.freeze_rules(exits()[lambda d: d.criterion_id != crit], PERIPHERAL, 0.25)
    with pytest.raises(ValueError):
        r7freeze.freeze_rules(None, PERIPHERAL, 0.25)
    with pytest.raises(ValueError, match="P3-a"):
        r7freeze.freeze_rules(pd.concat([exits(), exits()]), PERIPHERAL, 0.25)        # a duplicate row is ambiguous
    with pytest.raises(FileNotFoundError):
        r7freeze.load_exit_checks(tmp_path / "nope.csv")


def test_fp16_never_enabled_and_margin_is_recorded():
    assert r7freeze.freeze_rules(exits(), None, 0.3)["margin"] == 0.3
    assert r7freeze.freeze_rules(exits(), None, 0.3)["fp16_enabled"] is False


def test_peripheral_reproducible_per_unit():
    r = r7freeze.freeze_rules(exits(), PERIPHERAL, 0.25)["peripheral_reproducible"]
    assert r == {"camera|15|||2400": True, "camera|5|||1500": False, "radio||tx|5|2400": True, "radio||idle|0|2400": False}
    assert r7freeze.freeze_rules(exits(), None, 0.25)["peripheral_reproducible"] == {}


def test_unit_key_one_formatter_for_csv_rows_and_run_time_phases():
    real = pd.read_csv(r7.OUT / "peripheral_power.csv")
    keys = {r7freeze.unit_key(row) for _, row in real.iterrows()}
    assert {"camera|15|||2400", "camera|5|||1500", "radio||tx|5|2400", "radio||idle|0|2400"} <= keys and len(keys) == len(real)
    row = real[(real.kind == "radio") & (real["mode"] == "idle")].iloc[0]
    assert float(row["mbps"]) == 0.0                                   # the CSV stores 0.0
    ph_idle = {"kind": "radio", "mode": "idle", "duration_s": 60}      # a run-time radio-idle phase has no mbps
    assert r7freeze.phase_unit_key(real, ph_idle, 2400) == r7freeze.unit_key(row) == "radio||idle|0|2400"
    assert r7freeze.phase_unit_key(real, {"kind": "radio", "mode": "tx", "mbps": 5, "duration_s": 30}, 2400) == "radio||tx|5|2400"
    assert r7freeze.phase_unit_key(real, {"kind": "camera", "fps": 15, "duration_s": 60}, "2400") == "camera|15|||2400"
    assert r7freeze.phase_unit_key(real, {"kind": "camera", "fps": 7, "duration_s": 60}, 2400) is None
    assert r7freeze.phase_unit_key(real, ph_idle, "ondemand") is None


def test_real_exit_checks_file():
    ex = r7freeze.load_exit_checks()
    assert list(ex.columns) == r7.EXIT_COLUMNS
    r = r7freeze.freeze_rules(ex, pd.read_csv(r7.OUT / "peripheral_power.csv"), r7freeze.MARGIN)
    st = dict(zip(ex.criterion_id, ex.status))               # whatever the file says, nothing is hard-coded
    assert r["statuses"] == {c: st[c] for c in CRITERIA}
    assert r["int8_enabled"] == (st["P3-a"] == "met") and r["vit_supported"] == (st["P3-b"] == "met")
    assert r["llm_blind_candidate"] == (st["P4-a"] == "met" and st["P4-b"] == "met")
    assert r["llm_calibrated_enabled"] == (st["P4-c"] == "met")
    assert len(r["peripheral_reproducible"]) == 10 and all(r["peripheral_reproducible"].values())
    assert r["capped_families"] == ([] if st["P3-b"] == "met" else ["vit", "swin", "maxvit"])


# ------------------------------------------------------------------ mission tier and group (P7-5)

def T(name):
    return Tier(name, "")


def test_mission_tier_is_the_lowest_phase_tier():
    cal, bl, wd, rf = tiers.CALIBRATED, tiers.BLIND, tiers.WIDE, tiers.REFUSE
    assert r7freeze.mission_tier({0: T(cal), 1: T(cal)}, True) == cal
    assert r7freeze.mission_tier({0: T(cal), 1: T(bl)}, True) == bl
    assert r7freeze.mission_tier({0: T(bl), 1: T(wd), 2: T(cal)}, True) == wd
    assert r7freeze.mission_tier({0: T(wd), 1: T(rf)}, True) == rf
    assert r7freeze.mission_tier({0: T(cal)}, False) == rf             # incomplete: not sized (Ruling 36)
    assert r7freeze.mission_tier({0: {"tier": bl, "reason": "", "unchecked": ()}, 1: T(cal)}, True) == bl   # tiers_result records
    with pytest.raises(ValueError):
        r7freeze.mission_tier({}, True)


def test_mission_group():
    m = lambda name: {"kind": "infer", "model": name, "imgsz": 224, "n_images": 5}
    gen = {"kind": "generate", "model": "hf-config:llama-160m", "prompt_tokens": 256, "new_tokens": 8}
    idle = {"kind": "idle", "duration_s": 5}
    assert r7freeze.mission_group([idle, m("resnet50"), m("yolo11s")]) == "core"
    assert r7freeze.mission_group([idle, m("swint"), m("vitb16")]) == "vit"
    assert r7freeze.mission_group([m("maxvitt")]) == "vit" and r7freeze.mission_group([m("swinv2s")]) == "vit"
    assert r7freeze.mission_group([m("swint"), gen]) == "llm"          # a generate phase wins
    assert r7freeze.mission_group([{"kind": "load", "model": "vitb32", "imgsz": 224}, idle]) == "vit"
    assert r7freeze.mission_group([idle]) == "core"


# ------------------------------------------------------------------ wide band (P7-5)

def test_widen_raises_the_log_half_widths_to_log_one_plus_m():
    pi = mission.PerImage(e_mJ=100.0, e_lo_mJ=95.0, e_hi_mJ=110.0, t_ms=50.0, t_lo_ms=40.0, t_hi_ms=80.0, flagged=True, novelty=2.0,
                          tier="blind")
    w = r7freeze.widen(pi, 0.25)
    assert w.e_lo_mJ == pytest.approx(100 / 1.25) and w.e_hi_mJ == pytest.approx(125.0)
    assert w.t_lo_ms == pytest.approx(40.0) and w.t_hi_ms == pytest.approx(80.0)        # already wider than log(1.25): untouched
    assert w.e_mJ == 100.0 and w.t_ms == 50.0 and w.flagged and w.novelty == 2.0 and w.tier == "blind"
    assert math.log(w.e_hi_mJ / w.e_mJ) == pytest.approx(math.log(1.25)) and math.log(w.e_mJ / w.e_lo_mJ) == pytest.approx(math.log(1.25))
    assert r7freeze.widen(w, 0.25) == w                                                  # idempotent
    assert r7freeze.WIDE_FLAG == "wide tier: band widened to at least ±M"
    assert dataclasses.is_dataclass(w)


def test_widen_is_per_side_and_leaves_nan_alone():
    pi = mission.PerImage(10.0, 1.0, 11.0, float("nan"), float("nan"), float("nan"))
    w = r7freeze.widen(pi, 0.5)
    assert w.e_lo_mJ == 1.0 and w.e_hi_mJ == pytest.approx(15.0) and math.isnan(w.t_lo_ms) and math.isnan(w.t_hi_ms)


# ------------------------------------------------------------------ sources, FAMILY, lockbox-6 registry

def test_sources_tails():
    assert data.SOURCES[-7:] == ("v6", "lockbox5", "mission2", "v7", "lockbox6", "mission3", "lmhold")
    assert set(("lockbox6", "mission3", "lmhold")) <= set(data.HOLDOUT_SOURCES) and "v7" not in data.HOLDOUT_SOURCES
    assert data.HOLDOUT_SOURCES[-3:] == ("lockbox6", "mission3", "lmhold")


OLD_FAMILY = {**{m: "yolo" for m in ("yolov8n", "yolov8s", "yolov8m", "yolo11n", "yolo11s", "yolo11m", "yolo12n", "yolo12s", "yolo12m", "yolov8l")},
              **{m: "mobile" for m in ("mbv3", "mbv3l", "mbv2", "shufv2", "effb0", "effb1", "effb2", "shufv2x05", "shufv2x15", "mnasnet10",
                                       "mnasnet05", "effv2s")},
              **{m: "regnet" for m in ("regnetx400", "regnety800")}, **{m: "resnet" for m in ("resnet18", "resnet34", "resnet50", "resnext50")},
              **{m: "convnext" for m in ("convnextt", "convnexts")}, **{m: "vit" for m in ("vitb16", "vitb32", "vitl32")},
              **{m: "swin" for m in ("swint", "swins", "swinv2t")}, **{m: "squeezenet" for m in ("squeezenet11", "squeezenet10")},
              "maxvitt": "maxvit"}
P7_FAMILY = {"resnet101": "resnet", "wresnet50": "resnet", "resnext101": "resnet", "resnext101x64": "resnet", "regnety16": "regnet",
             "effb3": "mobile", "shufv2x20": "mobile", "swinv2s": "swin", "swinb": "swin", "vgg16": "vgg", "vgg11": "vgg",
             "inceptionv3": "inception", "alexnet": "alexnet"}


def test_family_labels_are_new_keys_only():
    assert all(mode_a_models.FAMILY[k] == v for k, v in OLD_FAMILY.items())
    assert {k: v for k, v in mode_a_models.FAMILY.items() if k not in OLD_FAMILY} == P7_FAMILY
    assert all(mode_a_models.family_of(k) == v for k, v in P7_FAMILY.items())


def test_lockbox6_registry_is_pinned():
    L = r7freeze.LOCKBOX6
    assert len(L) == 20 and [c[0] for c in L] == [f"L{i:02d}" for i in range(1, 21)]
    assert [c[2] for c in L] == ["resnet101", "regnety16", "effb3", "wresnet50", "yolo12s", "resnet50", "resnext101", "shufv2x20", "alexnet",
                                 "alexnet", "vgg16", "vgg11", "inceptionv3", "inceptionv3", "swinv2s", "swinb", "vitb16", "maxvitt", "vitb32",
                                 "swint"]
    assert [c[4] for c in L].count(2400) == 9 and [c[4] for c in L].count(2000) == 6 and [c[4] for c in L].count(1500) == 5
    assert [c[6] for c in L] == ["core"] * 14 + ["vit"] * 6
    assert r7freeze.SEEN_FAMILY_PREREG == {c[0]: not (9 <= int(c[0][1:]) <= 14) for c in L}
    assert sum(r7freeze.SEEN_FAMILY_PREREG.values()) == 14


def test_seen_family_prereg_agrees_with_the_training_table():
    """P7-1: the freeze refuses when `family_of` over the frozen training table (ingest table + lockbox 5) disagrees."""
    import lockbox5
    train = set(pd.read_csv(r7.OUT / "mode_a_configs_r7.csv")["base_model"]) | {m for m, _, _ in lockbox5.CONFIGS}
    train_fams = {mode_a_models.family_of(m) for m in train}
    for cid, _, short, imgsz, mhz, var, grp in r7freeze.LOCKBOX6:
        assert (mode_a_models.family_of(short) in train_fams) == r7freeze.SEEN_FAMILY_PREREG[cid], cid
        assert short not in train or cid in ("L05", "L06", "L17", "L18", "L19", "L20"), cid     # "seen model" rows are new sizes
        if short in ("alexnet", "vgg16", "vgg11", "inceptionv3"):
            assert short not in train
