"""R7 Phase 7 Task 5: the pre-registration guard, the mechanical freeze rules (P7-4), the mission tier / group and the wide band
(P7-5), the lockbox-6 registry and FAMILY labels (P7-1). Nothing here fits or reads a holdout."""
import dataclasses
import hashlib
import json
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
    assert data.SOURCES[10:17] == ("v6", "lockbox5", "mission2", "v7", "lockbox6", "mission3", "lmhold")
    assert set(("lockbox6", "mission3", "lmhold")) <= set(data.HOLDOUT_SOURCES) and "v7" not in data.HOLDOUT_SOURCES
    assert data.HOLDOUT_SOURCES[7:10] == ("lockbox6", "mission3", "lmhold")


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
    r8_holdout2 = {"resnet152", "wresnet101", "mnasnet13", "vgg19", "swinv2b", "vitl16", "yolo11n-seg"}                     # R8 Task 3 adds the holdout-2 labels
    assert {k: v for k, v in mode_a_models.FAMILY.items() if k not in OLD_FAMILY and k not in r8_holdout2} == P7_FAMILY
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


# ================================================================== Task 6: the frozen table, R7 feature rows, R7 per-image quotes

import calibrated  # noqa: E402
import lockbox as lb  # noqa: E402
import lockbox4  # noqa: E402
import settings  # noqa: E402
import static  # noqa: E402

ROW_NON_FEATURES = {"config_key", "variant", "n_quantized_modules", "cell_id"}


@pytest.fixture(scope="module")
def frozen_world():
    """(frozen table, descriptor, catalogue) on the real data; skipped without the v7 cells."""
    root = settings.data_root()
    if not (root / "v7" / "cells").is_dir() or not (root / "lockbox5" / "cells").is_dir():
        pytest.skip("real v7 / lockbox5 datasets not present")
    cat = data.catalogue()
    t, desc = r7freeze.build_frozen_table((cat, __import__("derive").derive_all(cat, cache=True)))
    return t, desc, cat


def test_lockbox5_models_are_pinned_and_the_frozen_constants_follow_r7():
    assert r7freeze.lockbox5_models() == ["yolov8l", "mnasnet05", "squeezenet10", "resnext50", "effv2s", "swinv2t"]
    assert r7freeze.LOCKBOX5_MODELS == r7freeze.lockbox5_models()
    assert r7freeze.FROZEN_SOURCES == r7.TRAIN_SOURCES + ("lockbox5",)
    assert r7freeze.FROZEN_MODELS == r7.MODELS + r7freeze.LOCKBOX5_MODELS
    assert r7freeze.FROZEN_STATIC_DIRS == r7.STATIC_DIRS + ("lockbox5_static",)
    assert r7freeze.FROZEN_HOLDOUTS == ("lockbox", "lockbox6", "mission3", "lmhold")
    assert not {"lockbox6", "mission3", "lmhold", "lockbox", "mission2", "v1", "v2"} & set(r7freeze.FROZEN_SOURCES)
    assert "lockbox6_static" not in r7freeze.FROZEN_STATIC_DIRS and r7freeze.FROZEN_PARAMS_EXTRA == (static.PARAMS_L5_CSV,)


def test_check_frozen_table_refuses_prefix_and_holdout_cells():
    """Ruling 80, on cell ids through the table's cell_ids column."""
    cat = pd.DataFrame({"cell_id": ["a", "b", "c", "d", "e", "f"], "source": ["v4", "v2", "lockbox", "lockbox6", "v1", "mission2"]})
    r7freeze.check_frozen_table(pd.DataFrame({"cell_ids": ["a;a"]}), cat)
    for bad in ("b", "c", "d", "e", "f", "zz"):
        with pytest.raises(ValueError, match="must not"):
            r7freeze.check_frozen_table(pd.DataFrame({"cell_ids": [f"a;{bad}"]}), cat)


def test_real_frozen_table_composition(frozen_world):
    t, desc, cat = frozen_world
    ingest = pd.read_csv(r7.TABLE)
    assert len(ingest) == 153 and len(t) == 159 and t["config_key"].is_unique
    l5 = t[t["base_model"].isin(r7freeze.LOCKBOX5_MODELS)]
    assert len(l5) == 6 and int(l5["n_cells"].sum()) == 18 and set(l5["base_model"]) == set(r7freeze.LOCKBOX5_MODELS)
    assert t["base_model"].nunique() == 41 and len(desc) == 41 and set(desc.index) == set(t["base_model"])
    assert t["precision"].value_counts().to_dict() == {"fp32": 119, "int8": 36, "fp16": 4}
    rest = t[~t["base_model"].isin(r7freeze.LOCKBOX5_MODELS)].set_index("config_key")
    assert set(rest.index) == set(ingest["config_key"])
    ing = ingest.set_index("config_key").loc[rest.index]
    for c in ingest.columns:
        if c == "config_key":
            continue
        if not pd.api.types.is_numeric_dtype(ingest[c]):
            assert (rest[c].astype(str) == ing[c].astype(str)).all(), c
        else:
            np.testing.assert_allclose(rest[c].astype(float), ing[c].astype(float), rtol=1e-9, err_msg=c)


def test_real_frozen_table_has_no_holdout_or_prefix_cell(frozen_world):
    """Ruling 80: no cell of v1, v2 or lockbox (pre-fix, pre-R4), none of lockbox 6, mission 3, the LLM holdout or mission 2."""
    t, _, cat = frozen_world
    src = dict(zip(cat["cell_id"], cat["source"]))
    ids = ";".join(t["cell_ids"]).split(";")
    assert len(ids) == len(set(ids)) == 357 and all(i in src for i in ids)
    used = {src[i] for i in ids}
    assert used <= set(r7freeze.FROZEN_SOURCES)
    assert not used & {"v1", "v2", "lockbox", "lockbox6", "mission3", "lmhold", "mission2"}
    assert "lockbox5" in used and sum(1 for i in ids if src[i] == "lockbox5") == 18


def test_real_feature_rows_reproduce_every_training_configuration(frozen_world):
    t, _, _ = frozen_world
    fit = t[(t["threads"] == 4) & (t["batch"] == 1) & (t["layer_hooks"] == "off")].reset_index(drop=True)
    rows = r7freeze.r7_feature_rows([(r.base_model, r.imgsz, r.cpu_mhz, r.quant) for r in fit.itertuples()])
    assert len(rows) == len(fit) > 100       # config_key itself differs: a training row's variant is the Pi variant string
    cols = [c for c in rows.columns if c not in ROW_NON_FEATURES]
    num = [c for c in cols if pd.api.types.is_numeric_dtype(fit[c])]
    assert {"log_macs", "log_weight_bytes", "quant_mac_share", "v2f", "macs_total", "params", "is_int8", "log_n_calls"} <= set(num)
    for c in num:
        np.testing.assert_allclose(rows[c].astype(float), fit[c].astype(float), rtol=1e-9, err_msg=c)
    for c in set(cols) - set(num):
        assert (rows[c].astype(str) == fit[c].astype(str)).all(), c
    # Ruling 25: 0 for fp32 / fp16, the Linear count (= the Pi's) for int8-dynamic; int8-static is the approximation
    q = rows["quant"]
    assert (rows.loc[q.isin(["fp32", "fp16"]), "n_quantized_modules"] == 0).all()
    d = q == "int8-dynamic"
    assert (rows.loc[d, "n_quantized_modules"] == fit.loc[d, "n_quantized_modules"]).all()
    assert (rows.loc[q == "int8-static", "n_quantized_modules"] > 0).all()


def _l6_configs(substitutes: bool = True) -> list:
    cfg = [(short, imgsz, mhz, r7freeze.QUANT_OF_VARIANT[v]) for _, _, short, imgsz, mhz, v, _ in r7freeze.LOCKBOX6]
    if substitutes:
        import matrix_v8
        cfg += [(short, imgsz, mhz, r7freeze.QUANT_OF_VARIANT[v]) for _, (_, short, imgsz, mhz, v) in sorted(matrix_v8.SUBSTITUTES.items())]
    return cfg


def test_real_lockbox6_feature_rows_are_finite_and_int8_shares_are_sane(frozen_world):
    cfgs = _l6_configs()
    assert len(cfgs) == 24
    rows = r7freeze.r7_feature_rows(cfgs)
    assert len(rows) == 24
    num = rows.select_dtypes("number")
    assert np.isfinite(num.to_numpy(float)).all()
    i8 = rows[rows["precision"] == "int8"]
    assert len(i8) == 7 + 3                                             # 7 int8 configurations of P7-1 + 3 int8 substitutes (L18's is fp32)
    assert ((i8["quant_mac_share"] > 0) & (i8["quant_mac_share"] <= 1)).all()
    assert (rows.loc[rows["precision"] == "fp32", "quant_mac_share"] == 0).all()
    alex = rows[(rows["base_model"] == "alexnet") & (rows["quant"] == "int8-dynamic")]
    assert len(alex) == 1 and 0 < alex["quant_mac_share"].iloc[0] < 0.2
    assert (rows["threads"] == 4).all() and (rows["batch"] == 1).all() and (rows["layer_hooks"] == "off").all()
    assert (rows["weight_bytes"] <= 4 * rows["params"] + 1e-6).all()
    # a seen model of the frozen table is read from the frozen static table, a new one from lockbox6_static: both whole-model counts
    assert rows.loc[rows["base_model"] == "resnet101", "params"].iloc[0] == 44549160
    pd.set_option("display.width", 250)
    print(rows[["base_model", "imgsz", "cpu_mhz", "quant", "macs", "macs_total", "params", "weight_bytes", "quant_mac_share",
                "n_quantized_modules"]].to_string())


# ------------------------------------------------------------------ synthetic R7 context: tiers, bands, int8-aware calibrated quotes

class _Lin:
    """energy / latency stand-in: k x whole-model GMACs, times 0.9 on an int8 row (an int8-aware model)."""

    def __init__(self, k):
        self.k = k

    def predict(self, f):
        return np.asarray(f["macs_total"], float) / 1e9 * self.k * (1.0 - 0.1 * np.asarray(f["is_int8"], float))


class _Pwr:
    """mean_P_W stand-in that reads the precision features: lower power with int8 and with a larger quantized MAC share."""

    def predict(self, f):
        return 5.0 - 1.0 * np.asarray(f["is_int8"], float) - 0.5 * np.asarray(f["quant_mac_share"], float) + 0.01 * np.asarray(f["log_weight_bytes"], float)


L5_TRAIN = ["shufv2x05", "mnasnet10", "regnetx400", "googlenet", "densenet121", "regnety800", "shufv2x15", "squeezenet11", "vitl32"]
CAL = {"scale": 1.0, "offset_ms": 0.0, "rel": 0.03, "transfer_rel": None, "sha256": "abc", "flags": []}


def synth_static():
    feats = {}
    for d in ("v5_static", "lockbox4_static"):
        for k, lt in static.static_layer_tables(settings.HERE / d).items():
            feats[k] = static.features_from_layer_table(lt)
    st = pd.DataFrame.from_dict(feats, orient="index")
    st.index = pd.MultiIndex.from_tuples(st.index, names=["base_model", "imgsz"])
    st = static.add_flops(st.sort_index())
    return st.assign(params_layer=st["params"], params_total=st["params"])


def synth_ctx(threshold=1e9, macs_range=(1e7, 5e10), classes=frozenset(), dirs=()):
    st = synth_static()
    sel = lambda k: {"energy_mJ": {"model": _Lin(k), "qcf": 0.10, "qcf_physics": 0.30},                    # noqa: E731
                     "latency_ms": {"model": _Lin(0.6 * k), "qcf": 0.20, "qcf_physics": 0.40}}
    return r7freeze.R7Ctx(sel(40.0), sel(100.0), L5_TRAIN, static.model_descriptor(st), threshold, macs_range, dict(CAL), (_Pwr(), 0.05),
                          static_table=st, trained_classes=classes, op_graph_dirs=dirs)


def rec(model, quant="fp32", mean=80.0, clock=2400, imgsz=224):
    return calibrated.TimingRecord(model, imgsz, quant, mean, mean - 1, clock, "x.json", "sha", "2026-12-01T10:00:00+00:00")


def rules(**status):
    return r7freeze.freeze_rules(exits(**status), PERIPHERAL, 0.25)


def test_r7_feature_rows_use_the_frozen_table_then_lockbox6_static():
    ctx = synth_ctx()
    rows = r7freeze.r7_feature_rows([("shufv2x05", 224, 2400, "fp32"), ("shufv2x05", 224, 2400, "int8-dynamic"),
                                     ("alexnet", 224, 2000, "int8-dynamic"), ("alexnet", 224, 2000, "fp32")], ctx.static_table)
    assert np.isfinite(rows.select_dtypes("number").to_numpy(float)).all() and rows["cpu_mhz"].tolist() == [2400, 2400, 2000, 2000]
    a8, a32 = rows.iloc[2], rows.iloc[3]
    assert a32["quant_mac_share"] == 0 and 0 < a8["quant_mac_share"] < 0.2 and a8["weight_bytes"] < a32["weight_bytes"] == 4 * a32["params"]
    assert a8["params"] == 61100840 and a8["n_quantized_modules"] == 3 and a32["n_quantized_modules"] == 0
    s = rows.iloc[1]
    assert s["precision"] == "int8" and s["quant"] == "int8-dynamic" and s["is_int8"] == 1 and 0 < s["quant_mac_share"] <= 1
    with pytest.raises(ValueError, match="unknown quant"):
        r7freeze.r7_feature_rows([("shufv2x05", 224, 2400, "int4")], ctx.static_table)
    with pytest.raises(lb.LockboxError, match="no static features"):
        r7freeze.r7_feature_rows([("nosuchmodel", 224, 2400, "fp32")], ctx.static_table)


def test_blind_per_image_is_int8_aware_and_uses_the_regime_and_bands():
    ctx = synth_ctx()
    out, feats = r7freeze.blind_per_image(ctx, [("shufv2x05", 224), ("shufv2x05", 224, "int8-static"), ("alexnet", 224)], 2400)
    f32, i8, al = out[("shufv2x05", 224, "fp32")], out[("shufv2x05", 224, "int8-static")], out[("alexnet", 224, "fp32")]
    assert i8.e_mJ == pytest.approx(0.9 * f32.e_mJ) and f32.tier == "blind" and not f32.flagged
    assert f32.e_hi_mJ == pytest.approx(f32.e_mJ * np.exp(0.10)) and f32.t_lo_ms == pytest.approx(f32.t_ms * np.exp(-0.20))
    macs = float(feats.loc[feats["base_model"] == "alexnet", "macs_total"].iloc[0])
    assert al.e_mJ == pytest.approx(macs / 1e9 * 100.0) and al.novelty > 0           # the new-model regime
    out2, _ = r7freeze.blind_per_image(synth_ctx(threshold=0.0), [("alexnet", 224)], 2400)
    assert out2[("alexnet", 224, "fp32")].flagged
    guard = lambda sel: {t: {**v, "model": mm.ExtrapolationGuard(v["model"], v["model"], 1e7, 1e8)} for t, v in sel.items()}   # noqa: E731
    ctx.seen = guard(ctx.seen)
    g, _ = r7freeze.blind_per_image(ctx, [("shufv2x05", 224), ("googlenet", 224)], 2400)
    assert not g[("shufv2x05", 224, "fp32")].flagged and g[("shufv2x05", 224, "fp32")].e_hi_mJ == pytest.approx(
        g[("shufv2x05", 224, "fp32")].e_mJ * np.exp(0.10))
    ge = g[("googlenet", 224, "fp32")]                                                # MACs above 1e8: extrapolated, M4Physics's band
    assert ge.flagged and ge.e_hi_mJ == pytest.approx(ge.e_mJ * np.exp(0.30)) and ge.t_hi_ms == pytest.approx(ge.t_ms * np.exp(0.40))


import mode_a_models as mm  # noqa: E402


def test_predict_per_image_tiers_for_the_p7_4_rule_combinations():
    ctx = synth_ctx()
    keys = [("shufv2x05", 224), ("shufv2x05", 224, "int8-static"), ("vitl32", 224), ("alexnet", 224), ("shufv2x05", 224, "fp16")]
    M = 0.25
    # every exit met: int8 on, ViT supported
    q, feats, tier, unr = r7freeze.predict_per_image(ctx, keys, 2400, rules())
    T = lambda m, qn="fp32": tier[(m, 224, qn)]                                                          # noqa: E731
    assert T("shufv2x05").tier == tiers.BLIND and T("shufv2x05", "int8-static").tier == tiers.BLIND
    assert T("vitl32").tier == tiers.BLIND
    assert T("alexnet").tier == tiers.WIDE and "family alexnet" in T("alexnet").reason
    assert T("shufv2x05", "fp16").tier == tiers.REFUSE and ("shufv2x05", 224, "fp16") not in q
    assert set(q) == set(tier) - {("shufv2x05", 224, "fp16")} and set(unr) == set(tier)
    assert all(np.isfinite([p.e_mJ, p.e_lo_mJ, p.e_hi_mJ, p.t_ms]).all() for p in unr.values())          # refused rows keep a prediction
    # int8 off (P3-a not met): the int8 key is refused, quoted nowhere, but its unrestricted prediction is there and finite
    q, _, tier, unr = r7freeze.predict_per_image(ctx, keys, 2400, rules(P3_a="not met"))
    k8 = ("shufv2x05", 224, "int8-static")
    assert tier[k8].tier == tiers.REFUSE and "not a training precision" in tier[k8].reason and k8 not in q
    assert np.isfinite(unr[k8].e_mJ) and unr[k8].e_mJ == pytest.approx(0.9 * unr[("shufv2x05", 224, "fp32")].e_mJ)
    assert tier[("shufv2x05", 224, "fp32")].tier == tiers.BLIND
    # ViT capped (P3-b not met): wide with the reason, widened to at least +-M in the quote, not in the unrestricted prediction
    q, _, tier, unr = r7freeze.predict_per_image(ctx, keys, 2400, rules(P3_b="not met"))
    kv = ("vitl32", 224, "fp32")
    assert tier[kv].tier == tiers.WIDE and tier[kv].reason == r7freeze.VIT_CAP_REASON
    assert q[kv].e_lo_mJ <= q[kv].e_mJ / (1 + M) + 1e-9 and q[kv].e_hi_mJ >= q[kv].e_mJ * (1 + M) - 1e-9
    assert q[kv].t_lo_ms <= q[kv].t_ms / (1 + M) + 1e-9 and q[kv].t_hi_ms >= q[kv].t_ms * (1 + M) - 1e-9
    assert unr[kv].e_hi_mJ == pytest.approx(unr[kv].e_mJ * np.exp(0.10)) and unr[kv].e_hi_mJ < q[kv].e_hi_mJ
    # unseen family: wide and widened
    ka = ("alexnet", 224, "fp32")
    assert q[ka].e_hi_mJ >= q[ka].e_mJ * (1 + M) - 1e-9 and q[ka].e_hi_mJ > unr[ka].e_hi_mJ
    # a blind-supported key keeps the unrestricted quote unchanged
    assert q[("shufv2x05", 224, "fp32")] == unr[("shufv2x05", 224, "fp32")]
    assert q[("shufv2x05", 224, "fp32")].tier == "blind"


def test_predict_per_image_timed_request_is_calibrated_where_a_record_exists():
    ctx = synth_ctx()
    t = {("shufv2x05", 224, "fp32"): rec("shufv2x05"), ("shufv2x05", 224, "int8-dynamic"): rec("shufv2x05", "int8-dynamic", 50.0),
         ("vitl32", 224, "fp32"): rec("vitl32", mean=300.0), ("alexnet", 224, "fp32"): rec("alexnet", mean=40.0)}
    keys = [("shufv2x05", 224), ("shufv2x05", 224, "int8-dynamic"), ("vitl32", 224), ("alexnet", 224), ("googlenet", 224)]
    q, _, tier, unr = r7freeze.predict_per_image(ctx, keys, 2400, rules(), t, request="timed")
    assert tier[("shufv2x05", 224, "fp32")].tier == tiers.CALIBRATED and q[("shufv2x05", 224, "fp32")].tier == "calibrated"
    assert q[("shufv2x05", 224, "fp32")].t_ms == pytest.approx(80.0)
    assert tier[("shufv2x05", 224, "int8-dynamic")].tier == tiers.CALIBRATED and q[("shufv2x05", 224, "int8-dynamic")].t_ms == pytest.approx(50.0)
    assert tier[("alexnet", 224, "fp32")].tier == tiers.CALIBRATED                                      # unseen family: the timing lifts it
    assert q[("alexnet", 224, "fp32")].novelty > 0 and unr[("alexnet", 224, "fp32")].tier == "calibrated"
    assert tier[("googlenet", 224, "fp32")].tier == tiers.BLIND and q[("googlenet", 224, "fp32")].tier == "blind"   # no record: blind
    # a spec request never uses the records
    qs, _, ts, _ = r7freeze.predict_per_image(ctx, keys, 2400, rules(), t)
    assert ts[("shufv2x05", 224, "fp32")].tier == tiers.BLIND and qs[("shufv2x05", 224, "fp32")].tier == "blind"
    # int8 off: the timed int8 key is refused, its unrestricted calibrated prediction stays; ViT capped: wide even with a timing file
    q, _, tier, unr = r7freeze.predict_per_image(ctx, keys, 2400, rules(P3_a="not met", P3_b="not met"), t, request="timed")
    k8, kv = ("shufv2x05", 224, "int8-dynamic"), ("vitl32", 224, "fp32")
    assert tier[k8].tier == tiers.REFUSE and k8 not in q and unr[k8].tier == "calibrated" and np.isfinite(unr[k8].e_mJ)
    assert tier[kv].tier == tiers.WIDE and tier[kv].reason == r7freeze.VIT_CAP_REASON and unr[kv].tier == "calibrated"
    assert q[kv].e_hi_mJ >= q[kv].e_mJ * 1.25 - 1e-9
    with pytest.raises(ValueError, match="request"):
        r7freeze.predict_per_image(ctx, keys, 2400, rules(), request="x")


def test_predict_per_image_op_class_coverage_comes_from_the_op_graph_folders(tmp_path):
    ctx = synth_ctx(classes=frozenset({"conv"}), dirs=(tmp_path,))
    g = pd.DataFrame({"name": ["a", "b"], "input_shapes": ["[]", "[]"], "op_class": ["conv", "weird"], "calls": [1, 1],
                      "flops": [90.0, 10.0], "bytes": [1.0, 1.0], "cpu_time_ms": [1.0, 1.0], "profiler_flops": [0.0, 0.0]})
    g.to_csv(tmp_path / "shufv2x05_224.csv", index=False)
    monkey = pytest.MonkeyPatch()
    monkey.setattr(r7freeze.opdata, "load_op_graph", lambda p: pd.read_csv(p))
    try:
        _, _, tier, _ = r7freeze.predict_per_image(ctx, [("shufv2x05", 224), ("mnasnet10", 224)], 2400, rules())
    finally:
        monkey.undo()
    assert tier[("shufv2x05", 224, "fp32")].tier == tiers.WIDE and "90.0 %" in tier[("shufv2x05", 224, "fp32")].reason
    assert tier[("mnasnet10", 224, "fp32")].tier == tiers.BLIND and tier[("mnasnet10", 224, "fp32")].unchecked == ("op-class coverage",)


def test_b1_calibrated_r7_power_reads_the_precision_features_and_ignores_the_rules():
    ctx = synth_ctx()
    t = {("shufv2x05", 224, "fp32"): rec("shufv2x05"), ("shufv2x05", 224, "int8-dynamic"): rec("shufv2x05", "int8-dynamic", 80.0)}
    out, notes = r7freeze.predict_per_image_calibrated_r7(ctx, [("shufv2x05", 224, "fp32"), ("shufv2x05", 224, "int8-dynamic"),
                                                                 ("googlenet", 224, "fp32")], 2400, t)
    f, i = out[("shufv2x05", 224, "fp32")], out[("shufv2x05", 224, "int8-dynamic")]
    assert set(out) == set(t) and f.t_ms == i.t_ms == pytest.approx(80.0)                          # no record: left to the blind path
    rows = r7freeze.r7_feature_rows([("shufv2x05", 224, 2400, "fp32"), ("shufv2x05", 224, 2400, "int8-dynamic")], ctx.static_table)
    P = _Pwr().predict(rows)
    assert f.e_mJ == pytest.approx(80.0 * P[0]) and i.e_mJ == pytest.approx(80.0 * P[1]) and i.e_mJ != pytest.approx(f.e_mJ)
    assert i.e_mJ < f.e_mJ and np.isfinite(i.e_mJ)
    q = np.hypot(0.05, np.log(1.03))
    assert i.e_lo_mJ == pytest.approx(i.e_mJ * np.exp(-q)) and i.t_hi_ms == pytest.approx(80.0 * 1.03)
    assert notes["flags"] == [] and notes["calibration_sha256"] == "abc" and notes["sources"][("shufv2x05", 224, "int8-dynamic")]["sha256"] == "sha"
    # an explicit calibration and a clock transfer by the R7 bundle's latency ratio; the int8 key's own latency model is used
    cal = {"scale": 1.02, "offset_ms": 1.0, "rel": 0.05, "transfer_rel": 0.06, "sha256": "z", "flags": []}
    t2 = {("shufv2x05", 224, "int8-dynamic"): rec("shufv2x05", "int8-dynamic", 80.0, clock=2400)}
    o2, n2 = r7freeze.predict_per_image_calibrated_r7(ctx, [("shufv2x05", 224, "int8-dynamic")], 1500, t2, cal)
    pi = o2[("shufv2x05", 224, "int8-dynamic")]
    assert pi.t_ms == pytest.approx(80.0 * 1.02 + 1.0) and pi.t_hi_ms == pytest.approx(pi.t_ms * 1.06)      # the fake latency has no clock term: ratio 1
    assert any("clock-transferred latency (timed at 2400 MHz)" in x and "int8-dynamic" in x and "measured transfer spread" in x for x in n2["flags"])
    # the rules are not an input: a request refused elsewhere (int8 off) still has this finite prediction (`predict_per_image` test)
    assert out == r7freeze.predict_per_image_calibrated_r7(ctx, list(t), 2400, t)[0]


def test_b1_r6_calibrated_path_is_unchanged_and_never_reads_the_r7_context():
    import inspect
    src = inspect.getsource(calibrated.predict_per_image_calibrated)
    assert "quants" not in src and "r7freeze" not in src and calibrated.load_timing.__defaults__[-1] == ("fp32",)
    assert calibrated.load_timing_by_clock.__defaults__[-1] == ("fp32",)


# ------------------------------------------------------------------ Task 8b: one MARGIN, the capped reason, the timing-warning text

def test_one_margin_and_the_context_builder_sets_the_capped_reason():
    assert r7freeze.MARGIN is tiers.MARGIN                              # Ruling 85: one number, not two that must agree
    ctx = synth_ctx()
    capped = r7freeze.tier_context(ctx, rules(P3_b="not met"))
    assert capped.capped_families and capped.capped_reason == r7freeze.VIT_CAP_REASON
    free = r7freeze.tier_context(ctx, rules())
    assert not free.capped_families and free.capped_reason == ""


def test_timing_warning_names_the_quants_it_accepts(tmp_path):
    import json
    d = {"schema": "r7-timing-1", "model": "resnet50.pt", "task": "image", "imgsz": 224, "quant": "int8-static", "threads": 4, "batch": 1,
         "cpu_mhz_requested": 2400, "arm_mhz_max": 2400, "refused": False, "latency_ms_per_image": {"mean": 50.0, "median": 50.0, "n": 5},
         "started_utc": "2026-12-04T10:00:00+00:00", "clock_mhz": 2400}
    (tmp_path / "t.json").write_text(json.dumps(d))
    w = []
    calibrated.load_timing(tmp_path, w)                                  # R6 default: the text it always had
    assert w and "(fp32 only)" in w[0]
    w = []
    calibrated.load_timing(tmp_path, w, quants=("fp32", "int8-dynamic"))
    assert w and "(fp32, int8-dynamic only)" in w[0] and "fp32 only" not in w[0]
    w = []
    assert list(calibrated.load_timing(tmp_path, w, quants=r7freeze.TIMING_QUANTS)) == [("resnet50", 224, "int8-static")] and not w


# ------------------------------------------------------------------ Task 8b: R7 training builders (explicit sources)

def _cat(rows):
    base = dict(task="image", serve_fps=np.nan, soak_minutes=np.nan, concurrent_mode=np.nan, governor="pinned", fan_mode="full",
                layer_hooks="off", path="", imgsz=224, batch=1, threads=4, rig="nov2026", precision="fp32", quant="fp32", cpu_mhz=2400)
    return pd.DataFrame([{**base, "variant": r["base_model"], **r} for r in rows])


def test_train_idle_table_r7_uses_only_its_sources_and_record_cells():
    cat = _cat([{"cell_id": "a", "source": "v5", "base_model": "m"}, {"cell_id": "b", "source": "v5", "base_model": "m"},
                {"cell_id": "c", "source": "v4", "base_model": "m"}, {"cell_id": "d", "source": "v5", "base_model": "m"},
                {"cell_id": "e", "source": "v5", "base_model": "m"},
                {"cell_id": "r7q_x", "source": "v7", "base_model": "m"}, {"cell_id": "r7p_duty_y", "source": "v7", "base_model": "m"},
                {"cell_id": "f", "source": "v5", "base_model": "m", "cpu_mhz": 1500}])
    der = pd.DataFrame({"cell_id": ["a", "b", "c", "d", "e", "r7q_x", "r7p_duty_y", "f"],
                        "baseline_W": [2.0, 2.2, 9.0, np.nan, 2.4, 2.4, 9.0, 1.9]})
    ok = {"a", "b", "c", "d", "r7q_x", "r7p_duty_y", "f"}                # e is not QC-primary, d has no baseline
    t = r7freeze.train_idle_table_r7(cat, der, ok, sources=("v5", "v7"))
    hi = t[t["cpu_key"] == "2400"].iloc[0]
    assert hi["n"] == 3 and hi["P_idle_W"] == pytest.approx(2.2)          # a, b, r7q_x: c (other source), d, e, the duty cell (not record) out
    assert t[t["cpu_key"] == "1500"].iloc[0]["n"] == 1
    t4 = r7freeze.train_idle_table_r7(cat, der, ok, sources=("v4",))
    assert len(t4) == 1 and t4.iloc[0]["P_idle_W"] == 9.0                  # another source, same rule
    with pytest.raises(lb.LockboxError, match="no QC-primary"):
        r7freeze.train_idle_table_r7(cat, der, set(), sources=("v5",))
    # the R6 builders are untouched: lockbox4's filter is r5.TRAIN_SOURCES, so the v7 cells never reach it
    r5t = lockbox4.train_idle_table(cat, der, ok)
    assert r5t[r5t["cpu_key"] == "2400"].iloc[0]["n"] == 3 and r5t[r5t["cpu_key"] == "2400"].iloc[0]["P_idle_W"] == pytest.approx(2.2)


@pytest.mark.parametrize("bad", ["v1", "v2", "lockbox", "lockbox6", "mission3", "lmhold"])
def test_r7_builders_refuse_prefix_and_holdout_sources(bad):                   # Ruling 80 / g: the bundle never trains on them
    cat, der = _cat([{"cell_id": "a", "source": "v5", "base_model": "m"}]), pd.DataFrame({"cell_id": ["a"], "baseline_W": [2.0]})
    with pytest.raises(lb.LockboxError, match="Ruling 80"):
        r7freeze.train_idle_table_r7(cat, der, {"a"}, sources=("v5", bad))
    with pytest.raises(lb.LockboxError, match="Ruling 80"):
        r7freeze.fit_swap_idle_r7(cat, pd.DataFrame(), {}, sources=("v6", bad))
    assert not set(r7freeze.R7_MISSION_SOURCES) & (set(r7freeze.PREFIX_SOURCES) | set(r7freeze.FROZEN_HOLDOUTS))
    assert r7freeze.R7_MISSION_SOURCES == mission.TRAIN_MISSION_SOURCES + ("mission2",)


def test_cold_start_model_r7_reads_the_frozen_cells_and_the_table_params(monkeypatch):
    names = ["yolov8n", "yolov8s", "yolov8m", "yolo11n", "yolo11s"]
    rows = [{"cell_id": f"c{i}", "source": "v5", "base_model": m} for i, m in enumerate(names)]
    rows += [{"cell_id": "other", "source": "v6", "base_model": "yolov8n"},          # a source outside FROZEN_SOURCES
             {"cell_id": "hold", "source": "lockbox5", "base_model": "yolov8l"},       # frozen source, not QC-primary here
             {"cell_id": "notmodel", "source": "v5", "base_model": "notamodel"}]
    cat = _cat(rows)
    params = {m: 2e6 * (i + 1) for i, m in enumerate(names)}
    table = pd.DataFrame([{"config_key": tables.config_key(r), "params": params[r["base_model"]]} for _, r in cat.iterrows()
                          if r["base_model"] in params])
    seen = []

    def fake(path):
        seen.append(path)
        return pd.DataFrame({"phase": ["load_weights", "first:forward", "forward"], "E_J": [2.0, 1.0, 50.0], "dur_s": [1.0, 0.5, 9.0]})
    cat["path"] = cat["cell_id"]
    monkeypatch.setattr(mission, "cell_phase_energy", fake)
    ok = set(cat["cell_id"]) - {"hold"}
    m = r7freeze.cold_start_model_r7(cat, pd.DataFrame(), table, ok)
    assert sorted(seen) == sorted(f"c{i}" for i in range(5))                           # the other source / the not-ok / the non-model cell never read
    assert {k[0] for k in m.params} == set(names) and m.params[("yolov8s", 224)] == 4e6   # params from the table, whole-model basis
    assert isinstance(m, mission.LoadModel) and m.predict("yolov8n", 224, "fp32", 2400).E_J == pytest.approx(3.0, rel=1e-6)
    assert not hasattr(m, "sources")


def test_fit_swap_idle_r7_defaults_to_the_r7_mission_sources_and_the_frozen_params(monkeypatch):
    got = {}
    monkeypatch.setattr(lockbox5, "mission_cells", lambda cat, sources: got.setdefault("sources", tuple(sources)) and pd.DataFrame({"cell_id": ["m1"]}))
    rows = lambda: pd.DataFrame([{"cell_id": "m1", "base_model": m, "imgsz": 224, "params": p, "precision": "fp32", "cpu_mhz": 2400,
                                  "E_load_J": 2.0 * p / 1e6, "t_load_s": 0.5 * p / 1e6, "first_use": False, "load_idx": i}
                                 for i, (m, p) in enumerate((("a", 2e6), ("b", 5e6), ("c", 11e6), ("d", 25e6)))])
    idle_rows = pd.DataFrame([{"cell_id": f"m{j}", "label": f"mission:{j}:idle", "cpu_key": "2400", "t_s": t, "w_s": 0.1, "P_W": 4.9 * (0.9 + 0.1 * np.exp(-t / 20)),
                               "P0_W": 4.9} for j in range(4) for t in np.arange(0.0, 20.0, 0.1)])
    seenp = {}
    monkeypatch.setattr(mission, "swap_rows", lambda mc, params: seenp.setdefault("params", params) and rows())
    monkeypatch.setattr(mission, "swap_training", lambda r: r)
    monkeypatch.setattr(mission, "idle_rows", lambda mc, idle: idle_rows)
    frozen_params = {("a", 224): 2e6}
    sm, im, mc, sw, ir = r7freeze.fit_swap_idle_r7(pd.DataFrame(), pd.DataFrame(), frozen_params)
    assert got["sources"] == ("mission", "v6", "mission2") and seenp["params"] is frozen_params
    assert isinstance(sm, mission.LoadModel) and isinstance(im, mission.IdleModel) and len(sw) == 4
    monkeypatch.setattr(mission, "swap_rows", lambda mc, params: pd.DataFrame())
    with pytest.raises(lb.LockboxError, match="no swap or no idle"):
        r7freeze.fit_swap_idle_r7(pd.DataFrame(), pd.DataFrame(), frozen_params)
    explicit = r7freeze.fit_swap_idle_r7.__defaults__
    assert explicit[-1] == r7freeze.R7_MISSION_SOURCES


def test_r7_builders_on_the_real_catalogue(frozen_world):
    """The three builders on the real post-fix data: the idle table and the cold-start rows come from the frozen sources only,
    the swap / idle models from the R7 mission sources (training, spent)."""
    import derive
    t, _, cat = frozen_world
    der = derive.derive_all(cat, cache=True)
    ok = r7freeze.frozen_qc_primary(cat, der)
    idle = r7freeze.train_idle_table_r7(cat, der, ok)
    assert {"rig", "cpu_key", "fan_mode", "P_idle_W", "n", "iqr_W"} <= set(idle.columns) and np.isfinite(idle["P_idle_W"]).all()
    assert ((idle["rig"] == "nov2026") & (idle["fan_mode"] == "full") & (idle["cpu_key"] == "2400")).any()
    cold = r7freeze.cold_start_model_r7(cat, der, t, ok)
    assert {k[0] for k in cold.params} <= set(r7freeze.FROZEN_MODELS) and len(cold.params) >= 30
    sm, im, mc, sw, ir = r7freeze.fit_swap_idle_r7(cat, idle, mission.table_params(t))
    assert set(mc["source"]) <= set(r7freeze.R7_MISSION_SOURCES) and "mission2" in set(mc["source"])
    assert len(sw) > 0 and len(ir) > 0
    prefix = cat[cat["source"].isin(r7freeze.PREFIX_SOURCES + r7freeze.FROZEN_HOLDOUTS)]["cell_id"]
    assert not set(mc["cell_id"]) & set(prefix)


# ------------------------------------------------------------------ Task 8b: the R7 bundle (save / load) and the composer

import json  # noqa: E402

import lockbox5  # noqa: E402
import tables  # noqa: E402

IDLE7 = pd.DataFrame([{"rig": "nov2026", "cpu_key": k, "fan_mode": "full", "P_idle_W": p, "n": 10, "iqr_W": 0.05}
                      for k, p in (("2400", 4.9), ("2000", 4.4), ("1500", 3.9), ("ondemand", 4.0))])
R6IDLE = IDLE7.assign(P_idle_W=IDLE7["P_idle_W"] - 0.1)                 # a different table: the Wi-Fi delta is against it
PERI = pd.DataFrame([
    {"kind": "radio", "fps": np.nan, "mode": "idle", "mbps": 0.0, "cpu_mhz": 2400, "P_W": 5.4, "lo_W": 5.3, "hi_W": 5.5, "startup_s": 0.0, "startup_J": 0.0},
    {"kind": "radio", "fps": np.nan, "mode": "tx", "mbps": 5.0, "cpu_mhz": 2400, "P_W": 6.0, "lo_W": 5.9, "hi_W": 6.1, "startup_s": 0.0, "startup_J": 0.0},
    {"kind": "camera", "fps": 15.0, "mode": np.nan, "mbps": np.nan, "cpu_mhz": 2400, "P_W": 5.2, "lo_W": 5.1, "hi_W": 5.3, "startup_s": 1.0, "startup_J": 6.0}])
ALL_FIELDS = {"ctx", "load_model", "swap_model", "idle_model", "idle", "offsets", "share", "rules", "calibration", "peak_model", "peripheral", "man"}


def _lm_models():
    rows = [{"base_model": m, "imgsz": 224, "params": p, "precision": "fp32", "cpu_mhz": 2400, "E_load_J": 2.0 * p / 1e6, "t_load_s": 0.5 * p / 1e6}
            for m, p in (("a", 2e6), ("b", 5e6), ("c", 11e6), ("d", 25e6), ("e", 40e6))]
    return mission.LoadModel.fit(pd.DataFrame(rows)), mission.LoadModel.fit(pd.DataFrame(rows).assign(E_load_J=lambda d: 0.4 * d["E_load_J"]))


def synth_bundle(**status) -> dict:
    ld, sw = _lm_models()
    return {"ctx": synth_ctx(), "load_model": ld, "swap_model": sw, "idle_model": mission.IdleModel({"2400": (0.9, 30.0)}, (0.9, 30.0), 0.1, {"2400": 5}),
            "idle": IDLE7, "offsets": {}, "share": {"nov2026": 0.07}, "rules": rules(**status), "r6_idle": R6IDLE,
            "peripheral": None, "peak_model": None, "calibration": {"image": dict(CAL), "lm": None}, "man": {}}


def _freeze_to(tmp_path, monkeypatch, bundle=None, **extra) -> dict:
    """save_bundle into tmp_path, write the manifest the freeze would, point MANIFEST at it."""
    monkeypatch.setenv("ANALYTICS_DATA", str(tmp_path))
    b = bundle or synth_bundle()
    d = tmp_path / "frozen"
    d.mkdir(exist_ok=True)
    def rec(name, text):
        (d / name).write_text(text)
        return {"path": str(d / name), "sha256": hashlib.sha256((d / name).read_bytes()).hexdigest()}
    cal = dict(b["ctx"].calibration)
    cf = rec("timing_calibration_p7.json", json.dumps({"scale": 1.0, "rel": 0.03}))
    cal["sha256"] = cf["sha256"]
    b = {**b, "ctx": dataclasses.replace(b["ctx"], calibration=cal),
         "peak_model_file": rec("peak_model_r7.csv", "family,kind,r_p99_10ms,r_max_1ms,n_cells\n"),
         "peripheral_file": rec("peripheral_power.csv", "kind,fps,mode,mbps,cpu_mhz,P_W\nradio,,idle,0,2400,5.4\n"),
         "inputs": {k: rec(k.replace("/", "_") + ".dat", "x\n") for k in ("lm_model", "lm_table", "static_flops_l6", "static_params_l6", "hf_config/a")},
         "calibration": {"image_file": cf, "lm": (b.get("calibration") or {}).get("lm") or rec("lm_cal.json", "{}")}}
    man = {**r7freeze.save_bundle(b), **extra}
    p = d / "lockbox6_frozen.json"
    p.write_text(json.dumps(man))
    monkeypatch.setattr(r7freeze, "MANIFEST", p)
    return man


PROF = {"name": "T", "rig": "nov2026", "cpu_mhz": 2400, "fan_mode": "full", "phases": [
    {"kind": "idle", "duration_s": 10}, {"kind": "swap", "model": "shufv2x05", "imgsz": 224},
    {"kind": "repeat", "times": 2, "phases": [{"kind": "infer", "model": "shufv2x05", "imgsz": 224, "n_images": 10, "gap_s": 0.5},
                                              {"kind": "idle", "duration_s": 5}]}]}


def test_save_and_load_bundle_round_trip(tmp_path, monkeypatch):
    b = synth_bundle()
    man = _freeze_to(tmp_path, monkeypatch, b)
    assert {"seen_model", "mode_a", "power", "load_model", "swap_model", "idle_model", "bundle", "threshold", "macs_range", "rules",
            "calibration"} <= set(man)
    recs = [r for g in ("seen_model", "mode_a") for r in man[g].values()] + [man[k] for k in ("power", "load_model", "swap_model", "idle_model", "bundle")]
    assert all(Path(r["path"]).is_file() and len(r["sha256"]) == 64 and "lockbox6_r7" in r["path"] for r in recs)
    assert all({"qcf", "qcf_physics", "macs_range"} <= set(r) for r in man["seen_model"].values())
    json.dumps(man)                                                      # the records are JSON
    out = r7freeze.load_bundle()
    assert ALL_FIELDS <= set(out) and out["rules"] == b["rules"] and out["man"]["threshold"] == man["threshold"]
    ref = r7freeze.predict_mission(PROF, b)
    got = r7freeze.predict_mission(PROF, out)
    for k in ("E_J", "lo_J", "hi_J", "duration_s", "board_J", "complete", "mission_tier", "group", "flags"):
        assert got[k] == ref[k], k
    assert got["per_image"] == ref["per_image"] and got["tiers"] == ref["tiers"]
    c0, c1 = b["ctx"], out["ctx"]
    assert c1.threshold == c0.threshold and c1.macs_range == c0.macs_range and c1.train_models == c0.train_models
    assert c1.seen["energy_mJ"]["qcf_physics"] == 0.30 and {**c1.calibration, "sha256": 0} == {**c0.calibration, "sha256": 0} and c1.rig == c0.rig
    assert out["idle"].equals(b["idle"]) and out["share"] == b["share"]


def test_load_bundle_refuses_a_changed_pickle_and_a_missing_manifest(tmp_path, monkeypatch):
    man = _freeze_to(tmp_path, monkeypatch)
    for grp, key in (("seen_model", "energy_mJ/AUTO_R6"), ("mode_a", "latency_ms/AUTO_R6")):
        p = Path(man[grp][key]["path"])
        orig = p.read_bytes()
        p.write_bytes(orig + b"x")
        with pytest.raises(lb.LockboxError, match="changed since the freeze"):
            r7freeze.load_bundle()
        p.write_bytes(orig)
    Path(man["power"]["path"]).write_bytes(b"junk")
    with pytest.raises(lb.LockboxError, match="changed since the freeze"):
        r7freeze.load_bundle()
    monkeypatch.setattr(r7freeze, "MANIFEST", tmp_path / "nope.json")
    with pytest.raises(lb.LockboxError, match=r"R7 bundle not frozen: run lockbox6\.py freeze"):
        r7freeze.load_bundle()
    assert r7freeze.MANIFEST.name == "nope.json" and r7freeze.OUT_FROZEN / "lockbox6_frozen.json" != r7freeze.MANIFEST


def test_load_bundle_default_manifest_is_resolved_at_call_time_and_needs_rules(tmp_path, monkeypatch):
    assert r7freeze.MANIFEST == r7freeze.OUT_FROZEN / "lockbox6_frozen.json"
    man = _freeze_to(tmp_path, monkeypatch)
    p = r7freeze.MANIFEST
    p.write_text(json.dumps({k: v for k, v in man.items() if k != "rules"}))
    with pytest.raises(lb.LockboxError, match="no rules"):
        r7freeze.load_bundle(p)
    p.write_text(json.dumps({**man, "peak_model": {"path": str(tmp_path / "gone.csv"), "sha256": "0" * 64}}))
    with pytest.raises(lb.LockboxError, match="changed since the freeze"):
        r7freeze.load_bundle()


def _hand_compose(b, prof_phases=None):
    """mission.compose of PROF through the pieces, written out (no predict_mission): the R7 per-image quote, the swap model with the
    feature rows' params and weight_bytes, the idle table and idle-decay model."""
    ctx, rl = b["ctx"], b["rules"]
    prof = {**PROF, "phases": mission.expand_repeats(PROF["phases"])}
    q, feats, tier, _ = r7freeze.predict_per_image(ctx, [("shufv2x05", 224, "fp32")], 2400, rl)
    r = feats.iloc[0]
    sw = b["swap_model"].predict("shufv2x05", 224, "fp32", 2400, params=float(r["params"]), weight_bytes=float(r["weight_bytes"]))
    idle = lockbox4.idle_for(b["idle"], prof)
    return mission.compose(prof, {("shufv2x05", 224): q[("shufv2x05", 224, "fp32")]}, {}, idle, None, swaps={("shufv2x05", 224): sw},
                           idle_model=b["idle_model"])


def test_predict_mission_equals_the_hand_composition():
    b = synth_bundle()
    ref, res = _hand_compose(b), r7freeze.predict_mission(PROF, b)
    for k in ("E_J", "lo_J", "hi_J", "Wh", "duration_s", "complete"):
        assert res[k] == pytest.approx(ref[k], rel=1e-12), k
    assert [p["E_J"] for p in res["phases"]] == pytest.approx([p["E_J"] for p in ref["phases"]])
    assert res["complete"] and res["group"] == "core" and res["mission_tier"] == tiers.BLIND
    assert set(res["tiers"]) == {1, 2, 4} and all(t["tier"] == tiers.BLIND for t in res["tiers"].values())    # the swap and both infers
    assert res["board_J"] == pytest.approx(res["E_J"] * (1 - 0.07)) and res["harness_share"] == 0.07
    assert ("shufv2x05", 224) in res["per_image"] and res["profile"]["phases"][1]["kind"] == "swap"
    assert "wifi_assoc_J" not in res
    with pytest.raises(ValueError, match="request"):
        r7freeze.predict_mission(PROF, b, request="x")


def _p(*phases, mhz=2400):
    return {"name": "P", "rig": "nov2026", "cpu_mhz": mhz, "fan_mode": "full", "phases": list(phases)}


def test_predict_mission_int8_follows_the_rules():
    ph = [{"kind": "swap", "model": "shufv2x05", "imgsz": 224, "quant": "int8"},
          {"kind": "infer", "model": "shufv2x05", "imgsz": 224, "quant": "int8", "n_images": 5}]
    on = r7freeze.predict_mission(_p(*ph), synth_bundle())
    assert on["complete"] and ("shufv2x05", 224, "int8") in on["per_image"] and on["mission_tier"] == tiers.BLIND
    off = r7freeze.predict_mission(_p(*ph), synth_bundle(P3_a="not met"))
    assert not off["complete"] and off["mission_tier"] == tiers.REFUSE and off["E_J"] == 0.0
    assert [off["tiers"][i]["tier"] for i in (0, 1)] == [tiers.REFUSE] * 2 and "not a training precision" in off["tiers"][0]["reason"]
    assert off["phases"][0]["E_J"] is None and "not a training precision" in off["phases"][0]["reason"]
    fp16 = r7freeze.predict_mission(_p({"kind": "infer", "model": "shufv2x05", "imgsz": 224, "quant": "fp16", "n_images": 3}), synth_bundle())
    assert not fp16["complete"] and fp16["tiers"][0]["tier"] == tiers.REFUSE
    thr = r7freeze.predict_mission(_p({"kind": "swap", "model": "shufv2x05", "imgsz": 224},
                                      {"kind": "infer", "model": "shufv2x05", "imgsz": 224, "n_images": 3, "batch": 2}), synth_bundle())
    assert not thr["complete"] and "batch" in thr["tiers"][1]["reason"] and thr["tiers"][0]["tier"] == tiers.BLIND


def test_predict_mission_wide_phases_are_widened_and_set_the_mission_tier():
    M = 0.25
    ph = [{"kind": "swap", "model": "vitl32", "imgsz": 224}, {"kind": "infer", "model": "vitl32", "imgsz": 224, "n_images": 5}]
    capped = r7freeze.predict_mission(_p(*ph), synth_bundle(P3_b="not met"))
    assert capped["complete"] and capped["mission_tier"] == tiers.WIDE and capped["group"] == "vit"
    t = capped["tiers"][1]
    assert t["tier"] == tiers.WIDE and t["reason"] == r7freeze.VIT_CAP_REASON
    pi = capped["per_image"][("vitl32", 224)]
    assert pi.e_hi_mJ >= pi.e_mJ * (1 + M) - 1e-9 and pi.e_lo_mJ <= pi.e_mJ / (1 + M) + 1e-9 and pi.t_hi_ms >= pi.t_ms * (1 + M) - 1e-9
    free = r7freeze.predict_mission(_p(*ph), synth_bundle())
    assert free["mission_tier"] == tiers.BLIND and free["per_image"][("vitl32", 224)].e_hi_mJ < pi.e_hi_mJ
    assert capped["E_J"] == pytest.approx(free["E_J"]) and capped["hi_J"] > free["hi_J"] and capped["lo_J"] < free["lo_J"]
    assert r7freeze.WIDE_FLAG in capped["flags"] and r7freeze.WIDE_FLAG not in free["flags"]
    mixed = r7freeze.predict_mission(_p(*ph, {"kind": "swap", "model": "shufv2x05", "imgsz": 224},
                                        {"kind": "infer", "model": "shufv2x05", "imgsz": 224, "n_images": 5}), synth_bundle(P3_b="not met"))
    assert mixed["mission_tier"] == tiers.WIDE and mixed["tiers"][3]["tier"] == tiers.BLIND          # the lowest phase tier
    unseen = r7freeze.predict_mission(_p({"kind": "swap", "model": "alexnet", "imgsz": 224}), synth_bundle())
    assert unseen["mission_tier"] == tiers.WIDE and "family alexnet" in unseen["tiers"][0]["reason"]


def test_predict_mission_timed_request_calibrates_the_timed_model_only():
    ph = [{"kind": "swap", "model": "shufv2x05", "imgsz": 224}, {"kind": "infer", "model": "shufv2x05", "imgsz": 224, "n_images": 5},
          {"kind": "swap", "model": "googlenet", "imgsz": 224}, {"kind": "infer", "model": "googlenet", "imgsz": 224, "n_images": 5}]
    t = {("shufv2x05", 224, "fp32"): rec("shufv2x05", mean=80.0)}
    b = synth_bundle()
    timed = r7freeze.predict_mission(_p(*ph), b, timings=t, request="timed")
    assert timed["tiers"][1]["tier"] == tiers.CALIBRATED and timed["tiers"][3]["tier"] == tiers.BLIND
    assert timed["per_image"][("shufv2x05", 224)].tier == "calibrated" and timed["per_image"][("shufv2x05", 224)].t_ms == pytest.approx(80.0)
    assert timed["mission_tier"] == tiers.BLIND                                                   # calibrated > blind: the lowest wins
    spec = r7freeze.predict_mission(_p(*ph), b, timings=t, request="spec")
    assert spec["per_image"][("shufv2x05", 224)].tier == "blind" and spec["tiers"][1]["tier"] == tiers.BLIND
    only = r7freeze.predict_mission(_p(*ph[:2]), b, timings=t, request="timed")
    assert only["mission_tier"] == tiers.CALIBRATED


def test_predict_mission_wifi_term_only_for_a_radio_profile():
    radio = _p({"kind": "idle", "duration_s": 60}, {"kind": "radio", "mode": "tx", "mbps": 5.0, "duration_s": 30},
               {"kind": "radio", "mode": "idle", "duration_s": 20}, {"kind": "idle", "duration_s": 40})
    plain = _p({"kind": "idle", "duration_s": 60}, {"kind": "camera", "fps": 15, "duration_s": 30})
    b = {**synth_bundle(), "peripheral": PERI}
    res, ref = r7freeze.predict_mission(radio, b), None
    delta = 5.4 - (4.9 - 0.1)                                                  # radio idle - the R6 frozen fan-full idle (r6_idle, not the R7 table)
    assert any("Wi-Fi associated for the whole mission" in f for f in res["flags"]) and not any("priced with Wi-Fi off" in f for f in res["flags"])
    assert res["wifi_assoc_J"] == pytest.approx(delta * 100.0)                 # the non-radio seconds: 60 + 40
    off = mission.compose({**radio, "phases": mission.expand_repeats(radio["phases"])}, {}, {}, lockbox4.idle_for(IDLE7, radio), None,
                          idle_model=b["idle_model"], peripheral=PERI, wifi_idle_W=4.8)
    assert res["E_J"] == pytest.approx(off["E_J"] + delta * 100.0) and res["duration_s"] == pytest.approx(off["duration_s"])
    cam = r7freeze.predict_mission(plain, b)
    assert not any("Wi-Fi" in f for f in cam["flags"]) and "wifi_assoc_J" not in cam
    nor6 = r7freeze.predict_mission(radio, {**b, "r6_idle": None})              # no R6 idle: the term is not computed, and says so
    assert any("not computed" in f for f in nor6["flags"]) and "wifi_assoc_J" not in nor6
    assert res["mission_tier"] is None or res["mission_tier"] in (tiers.BLIND, tiers.CALIBRATED)


def test_explain_footnotes_the_wifi_term(tmp_path):
    radio = _p({"kind": "idle", "duration_s": 60}, {"kind": "radio", "mode": "tx", "mbps": 5.0, "duration_s": 30})
    res = r7freeze.predict_mission(radio, {**synth_bundle(), "peripheral": PERI})
    shares = sum(p["share_pct"] for p in res["phases"])
    assert shares < 100.0 - 1.0 and res["wifi_assoc_J"] > 0
    text = lockbox4.explain(res)
    assert "Wi-Fi association term" in text and f"{res['wifi_assoc_J']:.2f} J" in text and "not a phase" in text
    plain = lockbox4.explain(r7freeze.predict_mission(_p({"kind": "idle", "duration_s": 60}), synth_bundle()))
    assert "Wi-Fi association term" not in plain


# ---- generate phases: the quote path and the llm_blind_candidate path

def _gen(**kw):
    return {"kind": "generate", "model": "hf-config:smollm2-135m", "quant": "fp32", "prompt_tokens": 128, "new_tokens": 32, **kw}


@pytest.fixture
def lm_env(tmp_path, monkeypatch):
    from test_lockbox4 import _lm_json
    return _lm_json(tmp_path, monkeypatch)


def test_generate_without_rates_is_refused_on_the_quote_path_and_blind_priced_as_a_candidate(lm_env):
    b, prof = synth_bundle(), _p({"kind": "idle", "duration_s": 5}, _gen())
    r = r7freeze.predict_mission(prof, b, lm=lm_env)
    assert not r["complete"] and r["tiers"][1]["tier"] == tiers.REFUSE and r["tiers"][1]["reason"] == tiers.LLM_BLIND_REFUSE
    assert r["mission_tier"] == tiers.REFUSE and r["group"] == "llm"
    c = r7freeze.predict_mission(prof, b, lm=lm_env, llm_blind_candidate=True)
    assert c["complete"] and c["tiers"][1]["tier"] == tiers.BLIND and c["phases"][1]["tier"] == "blind" and c["mission_tier"] == tiers.BLIND
    assert c["phases"][1]["E_J"] > 0 and c["group"] == "llm" and not any("timing" in f for f in c["flags"])
    pre, dec = lm_env.predict("smollm2-135m", "fp32", 128, 2400), lm_env.predict("smollm2-135m", "fp32", 128 + 16, 2400)
    assert c["phases"][1]["E_J"] == pytest.approx((128 * pre["prefill_mJ_per_token"] + 32 * dec["decode_mJ_per_token"]) / 1000.0)
    assert "tokens_per_s" not in c["profile"]["phases"][1]                      # with_lm_rates never touched it (and never raised)
    # without an LM model there is nothing to price with: refused whatever the flag says
    nolm = r7freeze.predict_mission(prof, b, lm=None, llm_blind_candidate=True)
    assert not nolm["complete"] and "no LM training data" in nolm["tiers"][1]["reason"]


def test_llm_blind_candidate_takes_its_tier_from_the_support_rule(lm_env):
    b = synth_bundle()
    wide = r7freeze.predict_mission(_p(_gen(model="hf-config:qwen3-0.6b")), b, lm=lm_env, llm_blind_candidate=True)
    assert wide["complete"] and wide["tiers"][0]["tier"] == tiers.WIDE and "model_type" in wide["tiers"][0]["reason"]
    assert wide["mission_tier"] == tiers.WIDE
    seq = r7freeze.predict_mission(_p(_gen(prompt_tokens=1024)), b, lm=lm_env, llm_blind_candidate=True)
    assert seq["tiers"][0]["tier"] == tiers.WIDE and "seq 1024" in seq["tiers"][0]["reason"]
    for kw, why in (({"quant": "bf16"}, "bf16"), ({"threads": 8}, "threads")):
        r = r7freeze.predict_mission(_p(_gen(**kw)), b, lm=lm_env, llm_blind_candidate=True)
        assert not r["complete"] and r["tiers"][0]["tier"] == tiers.REFUSE and why in r["tiers"][0]["reason"]
    od = r7freeze.predict_mission(_p(_gen(), mhz="ondemand"), b, lm=lm_env, llm_blind_candidate=True)   # no pinned clock: refused, not a crash
    assert not od["complete"] and "pinned" in od["tiers"][0]["reason"]
    one = r7freeze.predict_mission(_p(_gen(tokens_per_s=25.0)), b, lm=lm_env, llm_blind_candidate=True)  # a half-rated phase stays refused
    assert not one["complete"] and "both from one source" in one["tiers"][0]["reason"]
    both = r7freeze.predict_mission(_p(_gen(tokens_per_s=25.0, prefill_tokens_per_s=500.0)), b, lm=lm_env, llm_blind_candidate=True)
    assert both["complete"] and both["tiers"][0]["tier"] == tiers.CALIBRATED and both["phases"][0]["tier"] == "calibrated"


def _lm_cal_file(tmp_path, scale=2.0):
    p = tmp_path / "lm_cal.json"
    mode = {"scale": scale, "offset_ms": 0.0, "rel": 0.1, "n": 30}
    p.write_text(json.dumps({"schema": lm.LM_CAL_SCHEMA, "modes": {"prefill": mode, "decode": mode}}))
    return p


def test_timed_generate_uses_the_calibration_of_the_bundle(lm_env, tmp_path, monkeypatch):
    from test_lockbox4 import _lm_timing_dir
    d = _lm_timing_dir(tmp_path)
    calp = _lm_cal_file(tmp_path)
    rec_ = {"path": str(calp), "sha256": lm.load_lm_timing_calibration(calp)["sha256"]}
    b = {**synth_bundle(), "calibration": {"image": dict(CAL), "lm": rec_}}
    prof = _p({"kind": "idle", "duration_s": 5}, _gen())
    with pytest.raises(lb.LockboxError, match="not the frozen"):          # Ruling 96: raw timings are refused when the bundle froze a calibration
        r7freeze.predict_mission(prof, b, lm=lm_env, lm_timings=lm.load_lm_timing(d), request="timed")
    raw = r7freeze.predict_mission(prof, {**b, "calibration": {"image": dict(CAL), "lm": None}}, lm=lm_env, lm_timings=lm.load_lm_timing(d), request="timed")
    assert raw["complete"] and any(f.startswith("LM timing scale uncalibrated") for f in raw["flags"])
    notes: list = []
    lmt = r7freeze.load_lm_timings(d, notes, b)
    assert next(iter(lmt.values())).calibrated and next(iter(lmt.values())).calibration_sha256 == rec_["sha256"]
    cal = r7freeze.predict_mission(prof, b, lm=lm_env, lm_timings=lmt, request="timed")
    assert cal["complete"] and cal["tiers"][1]["tier"] == tiers.CALIBRATED and cal["mission_tier"] == tiers.CALIBRATED
    assert any(f == f"LM timing calibrated ({rec_['sha256'][:12]})" for f in cal["flags"]) and not any("uncalibrated" in f for f in cal["flags"])
    assert cal["phases"][1]["duration_s"] == pytest.approx(2.0 * raw["phases"][1]["duration_s"])     # the affine scale (2.0) reached the rates
    spec = r7freeze.predict_mission(prof, b, lm=lm_env, lm_timings=lmt, request="spec")             # a spec request never uses timing records
    assert not spec["complete"] and spec["tiers"][1]["reason"] == tiers.LLM_BLIND_REFUSE
    both = r7freeze.predict_mission(prof, b, lm=lm_env, lm_timings=lmt, request="timed", llm_blind_candidate=True)
    assert both["tiers"][1]["tier"] == tiers.CALIBRATED                                              # a record outranks the blind candidate
    # the frozen file is the one: a changed or missing calibration is refused, never silently replaced by raw timing
    calp.write_text(calp.read_text().replace("2.0", "2.5"))
    with pytest.raises(lb.LockboxError, match="differs from the frozen"):
        r7freeze.lm_calibration(b)
    calp.unlink()
    with pytest.raises(lb.LockboxError, match="unreadable or invalid"):
        r7freeze.lm_calibration(b)
    monkeypatch.setattr(lm, "LM_TIMING_CALIBRATION", tmp_path / "default_missing.json")
    with pytest.raises(lb.LockboxError, match="unreadable or invalid"):
        r7freeze.lm_calibration(synth_bundle())                                                      # no record in the bundle: the default path
    over = _lm_cal_file(tmp_path, 1.5)
    assert r7freeze.lm_calibration(synth_bundle(), over)["modes"]["decode"]["scale"] == 1.5           # an explicit path where nothing is frozen


def test_the_composer_reuses_the_tiers_lm_context_and_the_one_tier_path():
    import inspect
    src = inspect.getsource(r7freeze.predict_mission)
    assert "tiers.lm_context(" in src and "lm_has_data" not in src.replace("tctx.lm_has_data", "")        # X3: no second copy of the LM-side fields
    assert "tiers.refused_phases(" in src and "tiers.with_lm_rates(" in src and "tiers.llm_blind_support(" in src


# ------------------------------------------------------------------ PROTOCOL final amendment (Task 9)

SHA = {"table_sha": "ab" * 32, "exit_sha": "cd" * 32}
MAN = {"date": "2026-12-05", "prereg_commit": "2852555457d39d77853e3e071fb1389ca639de7b", "table_file": "frozen/table.parquet",
       **SHA, "n_configs": 321, "n_models": 17, "changes": "none",
       "timing_day": {"start": "2026-12-04T21:37", "end": "2026-12-05T03:10"},
       "cross_day": {"d1": "2026-12-02", "d2": "2026-12-04"},
       "p7_2": [{"holdout": "lockbox6", "timing_end": "2026-12-04T23:50", "monsoon_start": "2026-12-05T01:05", "monsoon_end": "2026-12-05T20:00"},
                {"holdout": "lmhold", "timing_end": "2026-12-05T03:10", "monsoon_start": "2026-12-05T21:00", "monsoon_end": "2026-12-06T06:00"},
                {"holdout": "mission3", "timing_end": "2026-12-04T23:50", "monsoon_start": "2026-12-05T01:05", "monsoon_end": "2026-12-05T20:00"},
                {"holdout": "lmgen", "timing_end": "2026-12-05T03:10", "monsoon_start": "2026-12-05T21:00", "monsoon_end": "2026-12-06T06:00"}]}
GOOD_P72 = [{"holdout": h, "timing_end": "2026-12-04T10:00", "monsoon_start": "2026-12-06T09:00", "monsoon_end": "2026-12-06T20:00"}
            for h in ("lockbox6", "mission3", "lmhold", "lmgen")]
NOT_MET = {c: "not met" for c in ("P3_a", "P3_b", "P4_a", "P4_b", "P4_c")}


def amend(rules=None, **man):
    return r7freeze.protocol_amendment(rules or r7freeze.freeze_rules(exits(), PERIPHERAL, 0.25), {**MAN, **man})


def flat(t):
    return " ".join(t.split())


def test_amendment_fields_filled_and_no_braces():
    t = amend()
    assert "{" not in t and "}" not in t
    for v in ("2026-12-05", MAN["prereg_commit"], "frozen/table.parquet", "ab" * 32, "cd" * 32, "321 configurations", "17 base models"):
        assert v in t
    assert "M = 25 % (the default; Ruling 58)" in t and "`--bundle r7` selects R7" in t and t.startswith("- **2026-12-05, R7 final form")
    assert "Changes before the freeze: none." in t


def test_amendment_margin_label_only_for_the_default():
    t = amend(r7freeze.freeze_rules(exits(), PERIPHERAL, 0.30))
    assert "M = 30 %" in t and "Ruling 58" not in t.split("M = 30 %")[1][:40]


def test_amendment_all_met_wording():
    t = flat(amend())
    assert "int8 enabled (P3-a met)" in t and "follow the general rules (P3-b met)" in t
    assert "gated candidates" in t and "calibrated LLM enabled (P4-c met)" in t
    assert "BATTERY_READY_VIT has no gated rows" not in t and "int8 rows" not in t


def test_amendment_all_not_met_wording_and_consequences():
    t = flat(amend(r7freeze.freeze_rules(exits(**NOT_MET), PERIPHERAL, 0.25)))
    assert "int8 refused (P3-a not met)" in t and "capped at wide (P3-b not met)" in t
    assert "exploratory (P4-a not met, P4-b not met)" in t and "calibrated LLM refused (P4-c not met)" in t
    assert "enabled (P3-a" not in t
    assert "are scored for refusal correctness and are exploratory" in t
    assert "BATTERY_READY_VIT is not evaluable" in t and "BATTERY_READY_LLM is not evaluable" in t
    assert "timed LLM requests are refused" in t


def test_amendment_not_evaluable_and_deferred_statuses_print():
    t = flat(amend(r7freeze.freeze_rules(exits(P3_a="not evaluable", P4_c="deferred"), PERIPHERAL, 0.25)))
    assert "int8 refused (P3-a not evaluable)" in t and "calibrated LLM refused (P4-c deferred)" in t


def test_amendment_real_outcome_combination():
    """The committed exit_checks.csv: int8 and ViT not met, P4-a not met with P4-b met, P4-c met."""
    r = r7freeze.freeze_rules(r7freeze.load_exit_checks(), None, 0.25)
    t = flat(amend(r))
    assert "int8 refused (P3-a not met)" in t and "capped at wide (P3-b not met)" in t
    assert "blind LLM exploratory (P4-a not met, P4-b met)" in t and "calibrated LLM enabled (P4-c met)" in t
    assert "BATTERY_READY_VIT is not evaluable" in t and "BATTERY_READY_LLM is not evaluable" in t
    assert "scores blind candidates" not in t and "no LLM blind candidate" in t


def test_amendment_blind_candidates_wording_follows_rules():
    assert "the LLM holdout scores blind candidates under the LLM support rule" in flat(amend())


def test_amendment_peripheral_units_listed():
    r = r7freeze.freeze_rules(exits(), PERIPHERAL, 0.25)
    r["peripheral_reproducible"] = {"camera:a": False, "radio:b": False, "radio:c": True}
    assert "not reproducible: camera:a, radio:b." in flat(amend(r))
    r["peripheral_reproducible"] = {"radio:b": True}
    t = flat(amend(r))
    assert "not reproducible: none." in t and "every peripheral unit it uses is reproducible" in t


def test_amendment_changes_list():
    assert "Changes before the freeze: A; B." in flat(amend(changes=["A", "B"]))


def test_amendment_sealing_procedure_exact():
    t = flat(amend())
    for s in ("stays on the EliteBook in runs/p7", "until both tags exist", "orchestrator pass/fail/stage lines", "re-run failures",
              "sha256 manifest of runs/p7", "recorded in the freeze commit message and in PROTOCOL.md",
              "requires a ruling made without reading cell data", "replaces freeze-before-measure for this round only", "Ruling 82",
              "for this Pi 5 unit", "the M3A radio block", "G1-G3", "the freeze fills this field"):
        assert s in t, s
    assert "was not read" not in t and "every P7-2 condition held" not in t
    assert "ef" * 32 in amend(sealed_sha="ef" * 32) and "the freeze fills this field" not in amend(sealed_sha="ef" * 32)


def test_p7_2_status_per_holdout_and_times():
    t = flat(amend())
    assert "timing day 2026-12-04T21:37 to 2026-12-05T03:10" in t and "d1 2026-12-02, d2 2026-12-04" in t
    assert "lockbox6: nominal" in t and "timing ended 2026-12-04T23:50, Monsoon cells 2026-12-05T01:05 to 2026-12-05T20:00" in t
    assert "lmhold: not met" in t and "same calendar day" in t
    assert "optimistic relative to the pre-registered design" in t and "flagged" in t


def test_p7_2_met_has_no_consequence_sentence():
    t = flat(amend(p7_2=GOOD_P72))
    assert "lockbox6: met" in t and "optimistic" not in t


def test_p7_2_classifier():
    f = r7freeze.p7_2_status
    assert f("2026-12-04T10:00", "2026-12-06T09:00", "2026-12-06T20:00") == "met"
    assert f("2026-12-04T23:50", "2026-12-05T01:05", "2026-12-05T20:00") == "nominal"
    assert f("2026-12-05T03:10", "2026-12-05T21:00", "2026-12-06T06:00") == "not met"
    assert f("2026-12-04T10:00", "2026-12-04T08:00", "2026-12-04T20:00") == "not met"


def test_p7_2_after_session_start_and_tz_guard():
    f = r7freeze.p7_2_status
    assert f("2026-12-07T10:00", "2026-12-05T01:00", "2026-12-05T20:00") == "not met"      # timing ended after the session
    assert f("2026-12-04T10:00", "2026-12-05T01:00", "2026-12-05T20:00") == "nominal"      # 15 h before
    assert f("2026-12-04T10:00+00:00", "2026-12-06T01:00+00:00", "2026-12-06T20:00+00:00") == "met"
    with pytest.raises(ValueError):
        f("2026-12-04T10:00", "2026-12-06T01:00+00:00", "2026-12-06T20:00+00:00")


def test_amendment_requires_every_holdout_and_states_the_day_move():
    assert "The timing day moved from Dec 6 to Dec 4 (Ruling 81)" in flat(amend())
    with pytest.raises(ValueError, match="lmgen"):
        amend(p7_2=[r for r in MAN["p7_2"] if r["holdout"] != "lmgen"])


def test_amendment_rejects_bad_inputs():
    with pytest.raises(ValueError):
        amend(table_sha="")
    with pytest.raises(ValueError):
        amend(exit_sha="xyz")
    with pytest.raises(ValueError):
        amend(sealed_sha="short")
    with pytest.raises(KeyError):
        r7freeze.protocol_amendment(r7freeze.freeze_rules(exits(), PERIPHERAL, 0.25), {k: v for k, v in MAN.items() if k != "p7_2"})


def test_docs_battery_ready_r7_section():
    t = flat((REPO / "docs" / "battery-ready.md").read_text())
    sec = t[t.index("## R7 final form"):]
    for s in ("for this Pi 5 unit", "stays on the EliteBook in runs/p7", "orchestrator pass/fail/stage lines",
              "requires a ruling made without reading cell data", "recorded in the freeze commit message and in PROTOCOL.md",
              "measured before the freeze", "not evaluable"):
        assert s in sec, s
    assert "tier_of` is not wired into `mission-predict` yet" not in t and "In the R6 default" not in t
    assert "the R7 quote path added by Task 8b" in sec


# ------------------------------------------------------------------ Ruling 96: strict load_bundle, inputs pinned, calibrated LM timings only

@pytest.mark.parametrize("drop", ["peripheral", "peak_model", "inputs", ("calibration", "image_file"), ("calibration", "lm")])
def test_load_bundle_raises_when_a_record_is_missing(tmp_path, monkeypatch, drop):
    man = _freeze_to(tmp_path, monkeypatch)
    r7freeze.load_bundle()                                              # complete: loads
    if isinstance(drop, tuple):
        man = {**man, drop[0]: {**man[drop[0]], drop[1]: None}}
    else:
        man = {k: v for k, v in man.items() if k != drop}
    r7freeze.MANIFEST.write_text(json.dumps(man))
    with pytest.raises(lb.LockboxError, match="not a complete R7 freeze"):
        r7freeze.load_bundle()


def test_load_bundle_raises_for_a_tampered_pinned_file(tmp_path, monkeypatch):
    man = _freeze_to(tmp_path, monkeypatch)
    recs = [man["peripheral"], man["peak_model"], man["calibration"]["image_file"], man["calibration"]["lm"], man["inputs"]["lm_table"]]
    for r in recs:
        p = Path(r["path"])
        orig = p.read_bytes()
        p.write_bytes(orig + b"#")
        with pytest.raises(lb.LockboxError, match="changed since the freeze"):
            r7freeze.load_bundle()
        p.write_bytes(orig)
    r7freeze.load_bundle()
    bad = {**man, "calibration": {**man["calibration"], "image": {**man["calibration"]["image"], "sha256": "0" * 64}}}
    r7freeze.MANIFEST.write_text(json.dumps(bad))
    with pytest.raises(lb.LockboxError, match="image calibration"):
        r7freeze.load_bundle()


# ---- Ruling 98: fan auto / off is refused by the R7 bundle, not an error

FAN_REASON = "fan auto/off not supported in the R7 bundle: fan offsets exist only in pre-fix data excluded by the user's decision, Ruling 80"


@pytest.mark.parametrize("fan", ["auto", "off"])
def test_predict_mission_refuses_a_fan_other_than_full_with_a_clear_reason(fan):
    ph = [{"kind": "idle", "duration_s": 10}, {"kind": "swap", "model": "shufv2x05", "imgsz": 224},
          {"kind": "infer", "model": "shufv2x05", "imgsz": 224, "n_images": 5}]
    r = r7freeze.predict_mission({**_p(*ph), "fan_mode": fan}, synth_bundle())
    assert not r["complete"] and r["mission_tier"] == tiers.REFUSE and r["E_J"] == 0.0
    assert [r["tiers"][i]["tier"] for i in (1, 2)] == [tiers.REFUSE] * 2 and all(r["tiers"][i]["reason"] == FAN_REASON for i in (1, 2))
    assert FAN_REASON in " ".join(r["flags"]) and r["phases"][1]["reason"] == FAN_REASON
    ok = r7freeze.predict_mission(_p(*ph), synth_bundle())                         # fan full is unchanged
    assert ok["complete"] and ok["mission_tier"] == tiers.BLIND
    idle = r7freeze.predict_mission({**_p({"kind": "idle", "duration_s": 10}), "fan_mode": fan}, synth_bundle())      # idle-only: no tier, not priced
    assert idle["mission_tier"] is None and not idle["complete"] and idle["phases"][0]["reason"] == FAN_REASON


def test_the_r6_offsets_check_still_raises_for_a_fan_without_offsets():
    with pytest.raises(lb.LockboxError, match="no measured fan offsets"):
        lockbox4.check_offsets({"fan_mode": "auto"}, None)


def test_load_bundle_needs_the_fixed_input_records_and_two_real_calibration_shas(tmp_path, monkeypatch):
    man = _freeze_to(tmp_path, monkeypatch)
    for k in ("lm_model", "lm_table", "static_flops_l6", "static_params_l6", "hf_config/a"):
        r7freeze.MANIFEST.write_text(json.dumps({**man, "inputs": {i: v for i, v in man["inputs"].items() if i != k}}))
        with pytest.raises(lb.LockboxError, match="inputs"):
            r7freeze.load_bundle()
    for img in (None, ""):                                  # both sides None / empty must not compare equal
        cal = {**man["calibration"], "image": {**man["calibration"]["image"], "sha256": img}, "image_file": {**man["calibration"]["image_file"], "sha256": img}}
        r7freeze.MANIFEST.write_text(json.dumps({**man, "calibration": cal}))
        with pytest.raises(lb.LockboxError, match="image calibration"):
            r7freeze.load_bundle()


def test_save_bundle_can_write_its_pickles_under_another_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("ANALYTICS_DATA", str(tmp_path / "root"))
    man = r7freeze.save_bundle(synth_bundle(), models_dir=tmp_path / "dry")
    recs = [r for g in ("seen_model", "mode_a") for r in man[g].values()] + [man[k] for k in ("power", "load_model", "swap_model", "idle_model", "bundle")]
    assert all(Path(r["path"]).parent == tmp_path / "dry" for r in recs) and not (tmp_path / "root").exists()
