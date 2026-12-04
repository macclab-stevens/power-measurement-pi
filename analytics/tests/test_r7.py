"""R7 ingest (r7.py): the v7 catalogue entry, the record-of-measurement filter (protocol P0), the opt-in v7 QC labels and the
derive check. Synthetic tests first, then the real v7 cells (fixture real_v7)."""
import hashlib
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import data
import derive
import qc
import r7
import settings
import static
from conftest import make_cell

PLAN_REL = "docs/superpowers/plans/2026-12-03-r7-ingest.md"
REPO = Path(__file__).resolve().parents[2]


def git_show(rev: str) -> str:
    return subprocess.run(["git", "show", f"{rev}:{PLAN_REL}"], cwd=REPO, check=True, capture_output=True,
                          text=True).stdout


# ------------------------------------------------------------------ data.py and qc.py

def test_sources_end_with_v7_and_v7_rows_are_never_eligible(tmp_path):
    assert data.SOURCES[-4:] == ("v6", "lockbox5", "mission2", "v7") and data.R7_SOURCES == ("v7",)
    assert "v7" not in data.HOLDOUT_SOURCES
    assert "yolo11n" in data.VISION_MODELS
    make_cell(tmp_path, "v7", "r7q_yolo11n_640_2400_r00", meta={"variant": "yolo11n", "layer_hooks": "off"},
              index={"model_key": "yolo11n"})
    make_cell(tmp_path, "v3", "v3_yolo11n_2400_r00", meta={"variant": "yolo11n"}, index={"model_key": "yolo11n"})
    cat = data.catalogue(tmp_path).set_index("cell_id")
    assert not cat.loc["r7q_yolo11n_640_2400_r00", "mode_a_eligible"]
    assert not cat.loc["r7q_yolo11n_640_2400_r00", "mode_l_eligible"]
    assert cat.loc["v3_yolo11n_2400_r00", "mode_a_eligible"]          # the R1-R6 rule is unchanged


def test_v7_known_labels_are_opt_in():
    for lab in ("mission:0:camera", "done"):
        assert not qc.is_known_phase(lab)
        assert qc.is_known_phase(lab, known=qc.R7_KNOWN)
    assert qc.is_known_phase("forward", known=qc.R7_KNOWN) and not qc.is_known_phase("mystery", known=qc.R7_KNOWN)
    assert qc.label_family("mission:0:camera", qc.R7_KNOWN) == "mission:*"
    assert qc.label_family("mission:0:camera") == "mission:0:camera"
    assert qc.label_family("first:abc", qc.R7_KNOWN) == "first:*"
    assert "done" not in qc.KNOWN_PHASES and "mission:" not in qc.KNOWN_PREFIXES


# ------------------------------------------------------------------ r7.py, synthetic

def test_exit_row_has_exactly_the_exit_columns():
    f = dict(criterion_id="P3-a", phase="P3", criterion="c", statistic="s", value_pct=1.0, bound_pct=10.0,
             status="met", n=36, protocol_ref="P3", evidence="e", note="")
    assert list(r7.exit_row(**f)) == r7.EXIT_COLUMNS
    assert r7.EXIT_STATUSES == ("met", "not met", "not evaluable", "deferred")
    with pytest.raises(ValueError):
        r7.exit_row(**{**f, "status": "passed"})
    with pytest.raises(ValueError):
        r7.exit_row(**{k: v for k, v in f.items() if k != "note"})
    with pytest.raises(ValueError):
        r7.exit_row(**f, extra=1)


def test_header_line_carries_the_protocol_commit():
    assert r7.PROTOCOL_COMMIT == "58d64e524279359f3f97f787b9f9abdea850008f"
    h = r7.header_line()
    assert "\n" not in h and r7.PROTOCOL_COMMIT in h and "2026-12-03-r7-ingest.md" in h and "exploratory" not in h
    assert "exploratory" in r7.header_line("exploratory")


def test_protocol_section_is_pinned_to_the_rev_1_commit():
    now, then = r7.protocol_section(git_show("HEAD")), r7.protocol_section(git_show(r7.PROTOCOL_COMMIT))
    assert now and then.startswith("### Pre-registered evaluation protocol")
    assert now == then
    assert "### Task 1" not in then and "#### P0." in then


def test_group_and_kind():
    assert r7.group_of("r7lmh_smollm2-135m_fp32_s128_2400_r00") == "r7lmh"
    assert r7.group_of("r7lmhn_qwen2.5-0.5b_fp32_s512_2400_r00") == "r7lmhn"
    assert r7.kind_of("r7p_camera_fps15_2400_r00") == "camera"
    assert r7.kind_of("r7p_duty_resnet18_fps5_2400_r00") == "duty"


def _cells() -> pd.DataFrame:
    def lm(cid, quant, mhz, stem="smollm2-135m", seq=128):
        return dict(cell_id=cid, quant=quant, cpu_mhz=mhz, stem=stem, seq=seq, task="lm")
    rows = [
        lm("r7lm_smollm2-135m_fp32_s128_2400_r00", "fp32", 2400),                 # hot, kept in r7lm: exploratory
        lm("r7lmh_smollm2-135m_fp32_s128_2400_r00", "fp32", 2400),                # hot record
        lm("r7lmh_qwen2.5-0.5b_fp32_s512_2400_r01", "fp32", 2400, "qwen2.5-0.5b", 512),   # Ruling 48: exploratory
        lm("r7lmhn_qwen2.5-0.5b_fp32_s512_2400_r00", "fp32", 2400, "qwen2.5-0.5b", 512),  # Ruling 48: record
        lm("r7lm_smollm2-360m_int8d_s512_2400_r01", "int8-dynamic", 2400, "smollm2-360m", 512),   # excluded
        lm("r7lm_smollm2-360m_int8d_s512_2400_r02", "int8-dynamic", 2400, "smollm2-360m", 512),   # its replacement
        lm("r7lmprobe_qwen2.5-0.5b_int8d_s512_2400_r00", "int8-dynamic", 2400, "qwen2.5-0.5b", 512),
        lm("r7lm_smollm2-135m_bf16_s128_2400_r00", "bf16", 2400),
        lm("r7lm_smollm2-135m_fp32_s128_1500_r00", "fp32", 1500),
        dict(cell_id="r7p_camera_fps15_2400_r00", quant="fp32", cpu_mhz=2400, task="image"),
        dict(cell_id="r7p_radio_tx5_2400_r00", quant="fp32", cpu_mhz=2400, task="image"),
        dict(cell_id="r7p_duty_resnet18_fps5_2400_r00", quant="fp32", cpu_mhz=2400, task="image"),
        dict(cell_id="r7q_vitb16_288_fp16_2400_r00", quant="fp16", cpu_mhz=2400, task="image"),
    ]
    return pd.DataFrame(rows)


def test_record_status_applies_every_p0_rule():
    excl = {"r7lm_smollm2-360m_int8d_s512_2400_r01": {"reason": "ssh"}}
    st = r7.record_status(_cells(), excl).set_index("cell_id")
    assert list(r7.record_status(_cells(), excl).columns) == ["cell_id", "group", "kind", "unit", "status", "role",
                                                              "reason"]
    want = {
        "r7lm_smollm2-135m_fp32_s128_2400_r00": ("exploratory", "none", "Ruling 43"),
        "r7lmh_smollm2-135m_fp32_s128_2400_r00": ("record", "p4", "Ruling 43"),
        "r7lmh_qwen2.5-0.5b_fp32_s512_2400_r01": ("exploratory", "none", "Ruling 48"),
        "r7lmhn_qwen2.5-0.5b_fp32_s512_2400_r00": ("record", "p4", "Ruling 48"),
        "r7lm_smollm2-360m_int8d_s512_2400_r01": ("excluded", "none", "Ruling 47"),
        "r7lm_smollm2-360m_int8d_s512_2400_r02": ("record", "p4", ""),
        "r7lmprobe_qwen2.5-0.5b_int8d_s512_2400_r00": ("exploratory", "none", "probe"),
        "r7lm_smollm2-135m_bf16_s128_2400_r00": ("record", "p4-bf16", ""),
        "r7lm_smollm2-135m_fp32_s128_1500_r00": ("record", "p4", ""),
        "r7p_camera_fps15_2400_r00": ("record", "p5", ""),
        "r7p_radio_tx5_2400_r00": ("record", "p5", ""),
        "r7p_duty_resnet18_fps5_2400_r00": ("exploratory", "none", "Ruling 30"),
        "r7q_vitb16_288_fp16_2400_r00": ("record", "p3", ""),
    }
    assert set(st.index) == set(want)
    for cid, (status, role, why) in want.items():
        assert (st.loc[cid, "status"], st.loc[cid, "role"]) == (status, role), cid
        assert why in st.loc[cid, "reason"], cid
    assert st.loc["r7lmh_smollm2-135m_fp32_s128_2400_r00", "unit"] == ("smollm2-135m", "fp32", 128, 2400)
    assert st.loc["r7p_camera_fps15_2400_r00", "kind"] == "camera"


def test_check_pins_raises_on_a_tampered_file(tmp_path):
    for name in r7.V7_PINS:
        (tmp_path / "v7").mkdir(exist_ok=True)
        (tmp_path / "v7" / name).write_text("tampered")
    with pytest.raises(ValueError, match="dataset_index.csv"):
        r7.check_pins(tmp_path)


def test_qc_primary_v7_needs_the_ingest_output(tmp_path, monkeypatch):
    monkeypatch.setattr(r7, "OUT", tmp_path)
    with pytest.raises(FileNotFoundError, match="r7.py ingest"):
        r7.qc_primary_v7()
    pd.DataFrame({"cell_id": ["a", "b"], "primary": [True, False]}).to_csv(tmp_path / "qc_v7.csv", index=False)
    assert r7.qc_primary_v7() == {"a"}


def test_derive_check_compares_raw_with_derived_json(tmp_path):
    cell = make_cell(tmp_path, "v7", "r7lmh_x_fp32_s32_2400_r00",
                     derived={"batch": 1, "by_mode": {"prefill": {"energy_per_frame_mJ": 100.0,
                                                                 "latency_ms_per_frame": 10.0},
                                                      "decode": {"energy_per_frame_mJ": 50.0,
                                                                 "latency_ms_per_frame": 5.0}}})
    cells = pd.DataFrame({"cell_id": ["r7lmh_x_fp32_s32_2400_r00"], "path": [str(cell)]})
    der = pd.DataFrame({"cell_id": ["r7lmh_x_fp32_s32_2400_r00"] * 2, "mode": ["prefill", "decode"], "batch": 1,
                        "n_frames": [3, 6], "energy_mJ_per_image_raw": [100.01, 50.0],
                        "latency_ms_per_image_raw": [10.0, 5.0], "energy_mJ_per_image": [101.0, 50.0]})
    chk = r7.derive_check(cells, der).set_index("mode")
    assert not chk["missing"].any()
    assert chk.loc["prefill", "energy_rel_diff"] == pytest.approx(1e-4, rel=1e-3)
    assert chk.loc["decode", "energy_rel_diff"] == 0 and chk.loc["decode", "latency_rel_diff"] == 0
    assert chk.loc["prefill", "energy_excl_rel_diff"] == pytest.approx(0.01, rel=1e-6)


def test_derive_check_flags_a_missing_derive_row(tmp_path):
    cell = make_cell(tmp_path, "v7", "r7lmh_y_fp32_s32_2400_r00",
                     derived={"batch": 1, "by_mode": {"prefill": {"energy_per_frame_mJ": 1.0, "latency_ms_per_frame": 1.0}}})
    cells = pd.DataFrame({"cell_id": ["r7lmh_y_fp32_s32_2400_r00"], "path": [str(cell)]})
    der = pd.DataFrame({"cell_id": ["other"], "mode": ["prefill"]})
    chk = r7.derive_check(cells, der)
    assert len(chk) == 1 and bool(chk.loc[0, "missing"]) and np.isnan(chk.loc[0, "energy_rel_diff"])


def test_ruling_47_reason_is_not_truncated():
    long = "x" * 200
    st = r7.record_status(_cells(), {"r7lm_smollm2-360m_int8d_s512_2400_r01": {"reason": long, "replacement": "_r02"}})
    assert long in st.set_index("cell_id").loc["r7lm_smollm2-360m_int8d_s512_2400_r01", "reason"]


def _mixed_cat(tmp_path):
    make_cell(tmp_path, "v3", "v3_yolo11n_2400_r00", meta={"variant": "yolo11n"}, index={"model_key": "yolo11n"})
    make_cell(tmp_path, "v7", "r7q_yolo11n_640_2400_r00", meta={"variant": "yolo11n"}, index={"model_key": "yolo11n"})
    make_cell(tmp_path, "lockbox", "lb_yolo11n_2400_r00", meta={"variant": "yolo11n"}, index={"model_key": "yolo11n"})
    return data.catalogue(tmp_path)


def test_r6_cells_drop_v7_and_cli_qc_and_deploy_use_it(tmp_path, monkeypatch):
    import cli
    import deploy
    cat = _mixed_cat(tmp_path)
    assert set(data.training_cells(cat)["cell_id"]) == {"v3_yolo11n_2400_r00", "r7q_yolo11n_640_2400_r00"}
    assert list(data.r6_cells(cat)["cell_id"]) == ["v3_yolo11n_2400_r00"]
    assert list(deploy._primary(cat, None)["cell_id"]) == ["v3_yolo11n_2400_r00"]
    # the cells `cli.py qc` would QC: capture what it hands to qc.run_qc (nothing is written to the tracked report)
    seen = {}

    class Stop(Exception):
        pass

    def fake_run_qc(c, der, bounds, known=None):
        seen["ids"], seen["known"] = list(c["cell_id"]), known
        raise Stop

    monkeypatch.setattr(cli, "REPORTS", tmp_path / "reports")
    monkeypatch.setattr(data, "catalogue", lambda: cat)
    monkeypatch.setattr(derive, "derive_all", lambda c, **k: pd.DataFrame())
    monkeypatch.setattr(qc, "run_qc", fake_run_qc)
    with pytest.raises(Stop):
        cli.cmd_qc(None)
    assert seen == {"ids": ["v3_yolo11n_2400_r00"], "known": None}
    assert not (tmp_path / "reports" / "qc_cells.csv").exists()


# ------------------------------------------------------------------ real v7

@pytest.fixture(scope="module")
def v7_world():
    """(catalogue, derive rows) of the v7 cells only, derived once per module."""
    root = settings.data_root()
    if not (root / "v7" / "cells").is_dir():
        pytest.skip("real v7 dataset not present")
    cat = data.catalogue()
    cat = cat[cat["source"] == "v7"].reset_index(drop=True)
    return cat, derive.derive_all(cat)


def test_real_pins(real_v7):
    r7.check_pins()


def test_real_v7_catalogue(real_v7, v7_world):
    cat, _ = v7_world
    assert len(cat) == 254
    assert cat["cell_id"].map(r7.group_of).value_counts().to_dict() == {
        "r7q": 100, "r7lm": 96, "r7lmh": 29, "r7lmhn": 2, "r7lmprobe": 1, "r7p": 26}
    assert not cat["mode_a_eligible"].any() and not cat["mode_l_eligible"].any()
    v = r7.v7_cells(cat)
    lm = v[v["task"] == "lm"]
    assert {"group", "kind", "stem", "seq", "gen", "unit"} <= set(v.columns) and len(lm) == 128
    assert set(lm["quant"]) == {"fp32", "int8-dynamic", "bf16"}


def test_real_record_status_matches_p0(real_v7, v7_world):
    cat, _ = v7_world
    st = r7.record_status(r7.v7_cells(cat), r7.load_exclusions())
    n = lambda **kw: int(np.all([st[k] == v for k, v in kw.items()], axis=0).sum())
    assert len(st) == 254
    assert n(status="excluded") == 1
    lm = st[st["group"].str.startswith("r7lm")]
    rec = lm[lm["status"] == "record"]
    assert len(rec) == 104 and rec["unit"].nunique() == 52 and (rec.groupby("unit").size() == 2).all()
    cells = r7.v7_cells(cat).set_index("cell_id")
    q = rec["cell_id"].map(cells["quant"])
    mhz = rec["cell_id"].map(cells["cpu_mhz"])
    assert rec[q == "int8-dynamic"]["unit"].nunique() == 25
    assert rec[(q == "fp32") & mhz.isin([1500, 2000])]["unit"].nunique() == 10
    assert rec[(q == "fp32") & (mhz == 2400)]["unit"].nunique() == 15
    assert rec[q == "bf16"]["unit"].nunique() == 2
    expl = lm[lm["status"] == "exploratory"]
    assert len(expl) == 23
    assert set(expl["cell_id"]) >= {"r7lmh_qwen2.5-0.5b_fp32_s512_2400_r01",
                                    "r7lmprobe_qwen2.5-0.5b_int8d_s512_2400_r00"}
    assert (expl["group"] == "r7lm").sum() == 21
    assert n(group="r7q", status="record") == 100
    assert n(group="r7p", kind="camera", status="record") == 12
    assert n(group="r7p", kind="radio", status="record") == 8
    assert n(group="r7p", kind="duty", status="exploratory") == 6
    assert st["status"].value_counts().to_dict() == {"record": 224, "exploratory": 29, "excluded": 1}


def test_real_derive_matches_derived_json(real_v7, v7_world):
    cat, der = v7_world
    r = der[der["cell_id"] == "r7lmh_smollm2-135m_fp32_s128_2400_r00"].set_index("mode")
    for mode, frames, mj, ms, w in (("prefill", 19, 7094.370, 600.490, 11.814), ("decode", 38, 2800.049, 309.422, 9.049)):
        assert r.loc[mode, "n_frames"] == frames
        assert r.loc[mode, "energy_mJ_per_image_raw"] == pytest.approx(mj, rel=1e-3)
        assert r.loc[mode, "latency_ms_per_image_raw"] == pytest.approx(ms, rel=1e-3)
        assert r.loc[mode, "mean_P_W"] == pytest.approx(w, rel=1e-3)
    lmc = r7.v7_cells(cat)
    lmc = lmc[lmc["task"] == "lm"]
    chk = r7.derive_check(lmc, der)
    assert len(chk) == 256
    assert not chk["missing"].any()
    assert chk["energy_rel_diff"].max() < 1e-3 and chk["latency_rel_diff"].max() < 1e-3


def test_real_v7_qc_labels(real_v7, v7_world):
    cat, der = v7_world
    q = r7.qc_v7(cat, der).set_index("cell_id")
    assert q.loc["r7p_camera_fps15_2400_r00", "unknown_phases"] == ""
    assert "Q6" not in q.loc["r7p_camera_fps15_2400_r00", "rules"]
    assert bool(q.loc["r7lm_smollm2-360m_fp32_s128_1500_r00", "primary"])
    st = r7.record_status(r7.v7_cells(cat), r7.load_exclusions()).set_index("cell_id")
    bad = [c for c in st.index[st["status"] == "record"] if not q.loc[c, "primary"]]
    assert bad == [], f"record cells that are not QC-primary: {bad}"


def test_r6_qc_is_unchanged_for_the_v3_done_cell(real_v7):
    cat = data.catalogue()
    row = cat[cat["cell_id"] == "v3cal_yolo12n_640_t4_hon_2400_r02"].iloc[0]
    der = derive.derive_all(cat[cat["cell_id"] == row["cell_id"]])
    r = qc.qc_cell(row, der, qc.bounds_from_cfg())
    assert r["rules"] == "Q6" and r["unknown_phases"] == "done" and not r["include"] and not r["primary"]
    old = pd.read_csv(settings.HERE / "reports" / "qc_cells.csv").set_index("cell_id").loc[row["cell_id"]]
    assert (old["rules"], old["unknown_phases"], bool(old["include"]), bool(old["primary"])) == (
        r["rules"], r["unknown_phases"], r["include"], r["primary"])
    # with the v7 labels the same cell would pass: the opt-in changes only the labels it names
    r2 = qc.qc_cell(row, der, qc.bounds_from_cfg(), known=qc.R7_KNOWN)
    assert r2["unknown_phases"] == ""


def test_ingest_cli_writes_the_four_outputs(real_v7, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(r7, "OUT", tmp_path)
    assert r7.main(["ingest"]) == 0
    for f in ("qc_v7.csv", "qc_v7.md", "v7_ledger.csv", "v7_derive_check.csv"):
        assert (tmp_path / f).is_file(), f
    assert (tmp_path / "qc_v7.md").read_text().startswith("protocol_commit " + r7.PROTOCOL_COMMIT)
    led = pd.read_csv(tmp_path / "v7_ledger.csv")
    assert len(led) == 254 and {"status", "role", "include", "primary", "rules"} <= set(led.columns)
    r = led.set_index("cell_id").loc["r7lmh_smollm2-135m_fp32_s128_2400_r00"]
    assert (r["stem"], r["quant"], r["seq"], r["cpu_mhz"]) == ("smollm2-135m", "fp32", 128, 2400)
    q = led.set_index("cell_id").loc["r7q_" + led["cell_id"][led["group"] == "r7q"].iloc[0].split("_", 1)[1]]
    assert q[["stem", "quant", "seq", "cpu_mhz"]].isna().all()
    assert "worst" in capsys.readouterr().out


# ------------------------------------------------------------------ Task 2: the R7 Mode A table

def _dcat(rows):
    base = {"task": "image", "base_model": "resnet18", "serve_fps": np.nan, "soak_minutes": np.nan,
            "concurrent_mode": np.nan, "governor": "pinned", "fan_mode": "full", "layer_hooks": "off", "quant": "fp32",
            "cpu_mhz": 2400, "mode_a_eligible": False}
    return pd.DataFrame([{**base, **r} for r in rows])


def test_r7_constants_and_static_dirs():
    import r6
    assert r7.TRAIN_SOURCES == r6.TRAIN_SOURCES + ("v7",) and r7.HOLDOUTS == r6.HOLDOUTS == ("lockbox", "lockbox5", "mission2")
    assert r7.MODELS == r6.MODELS and {"resnet50", "mbv2", "mbv3l", "googlenet", "shufv2"} <= set(r7.MODELS)
    assert r7.STATIC_DIRS == r6.STATIC_DIRS + ("v7_static",)


def test_deploy_cells_keeps_r6_sources_and_v7_record_r7q_only():
    cat = _dcat([
        {"cell_id": "r7q_resnet18_224_fp32_2400_r00", "source": "v7"},
        {"cell_id": "v4_resnet18_2400_r00", "source": "v4"},
        {"cell_id": "r7p_camera_resnet18_r00", "source": "v7"},
        {"cell_id": "r7lm_smollm2-135m_fp32_s32_1500_r00", "source": "v7", "task": "lm"},
        {"cell_id": "lb5_resnet18_2400_r00", "source": "lockbox5"},
        {"cell_id": "r7q_other_224_fp32_2400_r00", "source": "v7", "base_model": "notamodel"},
        {"cell_id": "v4_serve_2400_r00", "source": "v4", "serve_fps": 5.0},
        {"cell_id": "v4_hooks_2400_r00", "source": "v4", "layer_hooks": "on"}])
    out = r7.deploy_cells(cat)
    assert list(out["cell_id"]) == ["r7q_resnet18_224_fp32_2400_r00", "v4_resnet18_2400_r00"]
    assert out["mode_a_eligible"].all()


def test_deploy_cells_drops_an_exploratory_or_excluded_r7q_cell(monkeypatch):
    cat = _dcat([{"cell_id": "r7q_a_r00", "source": "v7"}, {"cell_id": "r7q_b_r00", "source": "v7"}])
    monkeypatch.setattr(r7, "load_exclusions", lambda: {"r7q_b_r00": {"reason": "x", "replacement": None}})
    assert list(r7.deploy_cells(cat)["cell_id"]) == ["r7q_a_r00"]


def test_qc_primary_is_the_union_of_r6_and_v7(monkeypatch):
    import r6
    monkeypatch.setattr(r6, "_qc_primary", lambda cat, der: {"a"})
    monkeypatch.setattr(r7, "qc_primary_v7", lambda: {"b"})
    assert r7.qc_primary(None, None) == {"a", "b"}


def test_real_missing_static_is_empty(real_v7):
    assert r7.missing_static(data.catalogue()) == []


def test_real_int8_dynamic_linear_rows_equal_pi_quantized_modules(real_v7):
    cat = data.catalogue()
    v = cat[(cat["source"] == "v7") & (cat["quant"] == "int8-dynamic") & cat["cell_id"].str.startswith("r7q")]
    want = v.drop_duplicates(["base_model", "imgsz"]).set_index(["base_model", "imgsz"])["n_quantized_modules"]
    assert {k: int(n) for k, n in want.items()} == {("vitb16", 224): 25, ("vitb32", 224): 25, ("swint", 224): 28,
                                                    ("swins", 224): 52}
    st = r7.static_features(cat)
    for k, n in want.items():
        assert int(st.loc[k, "n_linear"]) == int(n)         # leaf Linear rows of the fp32 layer table


@pytest.fixture(scope="module")
def r7_table():
    root = settings.data_root()
    if not (root / "v7" / "cells").is_dir():
        pytest.skip("real v7 dataset not present")
    return r7.build_table()


def test_real_deploy_cells_keep_the_100_r7q_cells(real_v7):
    d = r7.deploy_cells(data.catalogue())
    assert int((d["source"] == "v7").sum()) == 100 and d.loc[d["source"] == "v7", "cell_id"].str.startswith("r7q_").all()


def test_real_table_composition_is_p3(r7_table):
    t, desc = r7_table
    assert len(t) == 153 and t["base_model"].nunique() == 35
    assert t["precision"].value_counts().to_dict() == {"fp32": 113, "int8": 36, "fp16": 4}
    assert t["config_key"].is_unique and len(desc) == 35
    assert set(t.loc[t["precision"] == "int8", "quant"]) == {"int8-static", "int8-dynamic"}


def test_real_table_reproduces_r6_rows_except_params_and_weight_bytes(r7_table):
    """Ruling 55: params / weight_bytes (and their logs) are whole-model in the R7 table; every measured column is R6's."""
    t, _ = r7_table
    import r6
    old = pd.read_csv(r6.TABLE).set_index("config_key")
    new = t.set_index("config_key")
    assert set(old.index) <= set(new.index)
    cols = ["energy_mJ", "latency_ms", "mean_P_W", "n_cells", "macs"]
    pool = [k for k in old.index if new.loc[k, "n_cells"] != old.loc[k, "n_cells"]]
    assert len(pool) == 1 and "yolo11n_fp16|fp16|640|1|4|2400" in pool[0] and new.loc[pool[0], "n_cells"] == 4
    same = [k for k in old.index if k not in pool]
    for c in cols:
        np.testing.assert_allclose(new.loc[same, c].astype(float), old.loc[same, c].astype(float), rtol=1e-9)
    np.testing.assert_allclose(new.loc[pool, "macs"].astype(float), old.loc[pool, "macs"].astype(float), rtol=1e-9)
    # the layer table's parameter count is kept as params_layer and is R6's `params`
    np.testing.assert_allclose(new.loc[old.index, "params_layer"].astype(float), old["params"].astype(float), rtol=1e-9)
    fp32 = [k for k in old.index if old.loc[k, "precision"] == "fp32"]
    np.testing.assert_allclose(new.loc[fp32, "weight_bytes"].astype(float), 4 * new.loc[fp32, "params"].astype(float), rtol=1e-12)
    low = [k for k in old.index if old.loc[k, "precision"] != "fp32"]
    assert len(low) == 5 and (new.loc[low, "weight_bytes"] < 4 * new.loc[low, "params"]).all()


def test_real_vit_params_are_whole_model_and_weight_bytes_follow(r7_table):
    t, _ = r7_table
    pt = pd.read_csv(static.PARAMS_R7_CSV).set_index(["base_model", "imgsz"])["params_total"]
    assert pt[("vitb16", 224)] == 86_567_656            # torchvision vit_b_16 (tools/.venv)
    r = t[(t["base_model"] == "vitb16") & (t["imgsz"] == 224) & (t["precision"] == "fp32")].iloc[0]
    assert r["params"] == pt[("vitb16", 224)] and r["weight_bytes"] == 4 * pt[("vitb16", 224)]
    assert r["params_layer"] < 0.7 * r["params"]
    assert np.log(r["params"]) == pytest.approx(r["log_params"])
    assert all(t.loc[i, "params"] == pt[(t.loc[i, "base_model"], int(t.loc[i, "imgsz"]))] for i in t.index)


def test_real_quant_mac_share_ranges(r7_table):
    t, _ = r7_table
    dyn = t[(t["quant"] == "int8-dynamic") & t["base_model"].isin(["vitb16", "swint"])]
    assert len(dyn) and dyn["quant_mac_share"].between(0.55, 0.75, inclusive="neither").all()
    st = t[(t["quant"] == "int8-static") & (t["base_model"] == "resnet18")]
    assert len(st) and (st["quant_mac_share"] > 0.95).all()
    assert (t.loc[t["precision"] != "int8", "quant_mac_share"] == 0).all()


def test_table_report_fails_loudly_without_the_pooled_row():
    t = pd.DataFrame({"base_model": ["resnet18"], "precision": ["fp32"], "imgsz": [224], "cpu_mhz": [2400], "batch": [1],
                      "cell_ids": ["r7q_a_r00"], "config_key": ["k"], "n_cells": [1]})
    with pytest.raises(ValueError, match="pooled"):
        r7.table_report(t, _dcat([{"cell_id": "r7q_a_r00", "source": "v7"}]), pd.DataFrame({"cell_id": ["r7q_a_r00"], "mode": ["forward"]}))
