"""R7 ingest (r7.py): the v7 catalogue entry, the record-of-measurement filter (protocol P0), the opt-in v7 QC labels and the
derive check. Synthetic tests first, then the real v7 cells (fixture real_v7)."""
import hashlib
import json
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
from test_lockbox5 import frozen  # noqa: F401  (fixture)

PLAN_REL = "docs/superpowers/plans/2026-12-03-r7-ingest.md"
REPO = Path(__file__).resolve().parents[2]


def git_show(rev: str) -> str:
    return subprocess.run(["git", "show", f"{rev}:{PLAN_REL}"], cwd=REPO, check=True, capture_output=True,
                          text=True).stdout


# ------------------------------------------------------------------ data.py and qc.py

def test_sources_end_with_v7_and_v7_rows_are_never_eligible(tmp_path):
    assert data.SOURCES[10:14] == ("v6", "lockbox5", "mission2", "v7") and data.R7_SOURCES == ("v7",)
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


def test_deploy_cells_sources_and_models_keywords_widen_the_filter_and_defaults_are_unchanged():
    cat = _dcat([{"cell_id": "r7q_resnet18_224_fp32_2400_r00", "source": "v7"},
                 {"cell_id": "lb5_yolov8l_2000_r00", "source": "lockbox5", "base_model": "yolov8l"},
                 {"cell_id": "lb5_resnet18_2400_r00", "source": "lockbox5"},
                 {"cell_id": "v4_resnet18_2400_r00", "source": "v4"}])
    assert list(r7.deploy_cells(cat)["cell_id"]) == ["r7q_resnet18_224_fp32_2400_r00", "v4_resnet18_2400_r00"]
    assert list(r7.deploy_cells(cat, sources=r7.TRAIN_SOURCES, models=r7.MODELS)["cell_id"]) == list(r7.deploy_cells(cat)["cell_id"])
    out = r7.deploy_cells(cat, sources=r7.TRAIN_SOURCES + ("lockbox5",), models=list(r7.MODELS) + ["yolov8l"])
    assert sorted(out["cell_id"]) == ["lb5_resnet18_2400_r00", "lb5_yolov8l_2000_r00", "r7q_resnet18_224_fp32_2400_r00",
                                      "v4_resnet18_2400_r00"]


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


# ------------------------------------------------------------------ Task 3: grids, the mode-a CLI, scoring, phase3

import copy
import json

import mode_a
import mode_a_models as mm
import runlog


def test_grids_r7_changes_only_the_m4_power_grid_and_the_copy_is_deep():
    g = r7.GRIDS_R7["M4Physics"]["mean_P_W"]
    assert len(g) == 10 and {(p["alpha"], p["mem_terms"]) for p in g} == {(a, m) for a in (0.01, 0.1, 1, 10, 100) for m in (False, True)}
    assert [p["mem_terms"] for p in g] == [False] * 5 + [True] * 5
    assert len(mm.GRIDS["M4Physics"]["mean_P_W"]) == 5 and all("mem_terms" not in p for p in mm.GRIDS["M4Physics"]["mean_P_W"])
    for name in mm.GRIDS:
        if name == "M4Physics":
            assert {k: v for k, v in r7.GRIDS_R7[name].items() if k != "mean_P_W"} == {k: v for k, v in mm.GRIDS[name].items() if k != "mean_P_W"}
        else:
            assert r7.GRIDS_R7[name] == mm.GRIDS[name]
    assert r7.GRIDS["r7"] is r7.GRIDS_R7 and r7.GRIDS["r6"] is mm.GRIDS
    assert r7.GRIDS_R7["M4Physics"] is not mm.GRIDS["M4Physics"]


def test_runs_table_is_the_protocol_p3_table():
    assert r7.RUNS == {1: ("S-LOMO", "energy_mJ", "r7"), 2: ("S-LOMO", "mean_P_W", "r7"), 3: ("S-LVO", "energy_mJ", "r7"),
                       4: ("S-LVO", "mean_P_W", "r7"), 5: ("S-LOMO", "latency_ms", "r7"), 6: ("S-LVO", "latency_ms", "r7"),
                       7: ("S-LOMO", "energy_mJ", "r6"), 8: ("S-LOMO", "mean_P_W", "r6")}
    assert r7.RUN_ORDER == (2, 1, 4, 3, 5, 6, 8, 7)


def _synth(models=("m0", "m1", "m2", "m3")):
    from test_mode_a import make_dataset
    t, desc = make_dataset(list(models), clocks=(1500, 2400), threads=(4,))
    return t, desc


@pytest.fixture
def run_env(tmp_path, monkeypatch):
    """A tmp derived dir, runlog and report folder, and a small synthetic table behind r7.load_table."""
    monkeypatch.setenv("ANALYTICS_DATA", str(tmp_path))
    log = tmp_path / "runs.jsonl"
    monkeypatch.setattr(runlog, "DEFAULT_LOG", log)
    monkeypatch.setattr(r7, "OUT", tmp_path / "r7out")
    monkeypatch.setattr(r7, "PHASE3_RUNLOG", tmp_path / "phase3_runlog.jsonl")        # not the committed copy of the real runs
    t, desc = _synth()
    sha = hashlib.sha256(t.to_csv(index=False).encode()).hexdigest()
    monkeypatch.setattr(r7, "load_table", lambda: (t, desc, sha))
    return tmp_path, log, t, desc, sha


def test_mode_a_cli_writes_parquet_and_a_full_runlog_line(run_env, monkeypatch):
    tmp, log, t, desc, sha = run_env
    fixed = pd.DataFrame({c: [1.0] for c in mode_a.OUT_COLS})
    fixed["candidate"] = "AUTO_R6"
    fixed["extrapolated"] = True
    calls = {}

    def fake(t_, folds, target, seed, desc_, n_jobs=1, grids=None):
        calls.update(target=target, seed=seed, n_jobs=n_jobs, grids=grids, n_folds=len(folds))
        return fixed
    monkeypatch.setattr(mode_a, "run_split", fake)
    assert r7.main(["mode-a", "--split", "S-LOMO", "--target", "mean_P_W", "--grids", "r7", "--n-jobs", "3"]) == 0
    assert calls["grids"] is r7.GRIDS_R7 and calls["n_jobs"] == 3 and calls["seed"] == settings.seed()
    rec = json.loads(log.read_text().splitlines()[-1])
    for k in ("run_id", "command", "label", "split", "target", "grids", "seed", "table_sha256", "n_folds", "wall_s",
              "protocol_commit", "code_sha256", "commit"):
        assert k in rec, k
    assert (rec["command"], rec["label"], rec["split"], rec["target"], rec["grids"]) == ("mode-a-r7", "monsoon", "S-LOMO", "mean_P_W", "r7")
    assert rec["table_sha256"] == sha and rec["protocol_commit"] == r7.PROTOCOL_COMMIT and rec["n_folds"] == calls["n_folds"] == 4
    pq = settings.derived_dir() / "mode_a_r7" / f"{rec['run_id']}.parquet"
    assert pq.is_file() and len(pd.read_parquet(pq)) == 1


def test_mode_a_cli_rejects_an_unknown_split_or_grid(run_env):
    for bad in (["--split", "RANDOM"], ["--grids", "r8"], ["--target", "power"]):
        args = ["mode-a", "--split", "S-LOMO", "--target", "mean_P_W", "--grids", "r7"]
        i = args.index(bad[0])
        args[i + 1] = bad[1]
        with pytest.raises(SystemExit):
            r7.main(args)


def test_mode_a_end_to_end_on_a_small_synthetic_table(run_env, monkeypatch, capsys):
    """The whole driver (real mode_a.run_split, n_jobs=1) on 4 synthetic models, then mem_terms_picks on its parquet."""
    tmp, log, t, desc, sha = run_env
    small = copy.deepcopy(r7.GRIDS_R7)
    small["M1Ridge"] = [{"alpha": 1.0}]
    small["M2Trees"] = [{"max_depth": 2, "learning_rate": 0.1, "max_iter": 20, "min_samples_leaf": 3}]
    monkeypatch.setitem(r7.GRIDS, "r7", small)
    assert r7.main(["mode-a", "--split", "S-LOMO", "--target", "mean_P_W", "--grids", "r7", "--n-jobs", "1"]) == 0
    assert "AUTO_R6 MdAPE" in capsys.readouterr().out
    rec = r7.latest_run("S-LOMO", "mean_P_W", "r7", sha)
    assert rec is not None and rec["wall_s"] >= 0
    res = pd.read_parquet(rec["path"])
    assert list(res.columns) == mode_a.OUT_COLS and set(res["split"]) == {"S-LOMO"} and res["fold"].nunique() == 4
    picks = r7.mem_terms_picks({2: res})
    assert list(picks["fold"].sort_values()) == sorted(res["fold"].unique()) and picks["mem_terms"].dtype == bool
    assert (picks["run"] == 2).all()
    # phase3_scores / phase3_exit on the driver's own parquet: the synthetic table has no precision / quant / cell_ids, so add them
    tt = t.assign(quant=t["precision"].map({"fp32": "fp32", "int8": "int8-static"}), cell_ids="v3_x_r00")
    tt["imgsz"] = tt["imgsz"].astype(int)
    monkeypatch.setitem(r7.RUNS, 2, ("S-LOMO", "mean_P_W", "r7"))
    sc = r7.phase3_scores({2: res}, tt)
    m4 = sc[(sc["candidate"] == "M4Physics")].set_index("group")
    assert m4.loc["all", "n"] == len(t) and m4.loc["int8", "n"] == (t["precision"] == "int8").sum()
    assert m4.loc["fp32", "n"] == (t["precision"] == "fp32").sum() and "ViT set" not in m4.index   # m0..m3 are no ViT family
    d = res[res["candidate"] == "M4Physics"]
    assert m4.loc["all", "maxape_pct"] == pytest.approx(100 * (d["y_pred"] / d["y_true"] - 1).abs().max())
    assert m4.loc["origin R6", "n"] == len(t) and "origin v7" not in m4.index
    monkeypatch.setitem(r7.P3B, "group", "all")                      # the synthetic models have no ViT rows: score P3-b on all rows
    monkeypatch.setitem(r7.RUNS, 1, ("S-LOMO", "energy_mJ", "r7"))
    sc1 = sc.assign(run=1, candidate=sc["candidate"].replace({"M4Physics": "AUTO_R6"}))
    ex = r7.phase3_exit(pd.concat([sc, sc1]), {1: "a", 2: "b"}).set_index("criterion_id")
    want_b = m4.loc["all", "maxape_pct"]
    assert ex.loc["P3-b", "value_pct"] == pytest.approx(want_b) and ex.loc["P3-b", "status"] == ("met" if want_b <= 8.0 else "not met")
    assert ex.loc["P3-b", "n"] == len(t)


def _log_line(log, **kw):
    rec = {"command": "mode-a-r7", "split": "S-LOMO", "target": "mean_P_W", "grids": "r7", "table_sha256": "A"}
    rec.update(kw)
    with open(log, "a") as fh:
        fh.write(json.dumps(rec) + "\n")


def test_latest_run_picks_the_latest_matching_line_with_a_parquet(run_env):
    tmp, log, *_ = run_env
    out = settings.derived_dir() / "mode_a_r7"
    out.mkdir(parents=True, exist_ok=True)
    for rid in ("old", "new"):
        pd.DataFrame({"a": [1]}).to_parquet(out / f"{rid}.parquet")
    _log_line(log, run_id="old")
    _log_line(log, run_id="other_target", target="energy_mJ")
    _log_line(log, run_id="other_grids", grids="r6")
    _log_line(log, run_id="stale", table_sha256="B")
    _log_line(log, run_id="new")
    _log_line(log, run_id="gone")                                # parquet missing: ignored
    _log_line(log, run_id="r6cmd", command="mode-a-r6")
    r = r7.latest_run("S-LOMO", "mean_P_W", "r7", "A")
    assert r["run_id"] == "new" and Path(r["path"]) == out / "new.parquet"
    assert r7.latest_run("S-LOMO", "mean_P_W", "r7", "B") is None          # "stale" has no parquet either
    assert r7.latest_run("S-LVO", "mean_P_W", "r7", "A") is None


def test_latest_run_reads_the_committed_runlog_too_and_prefers_the_working_log(run_env):
    """I1 (Ruling 76): the Phase 3 run lines are committed in reports/r7/phase3_runlog.jsonl, not in the never-staged runs.jsonl."""
    tmp, log, *_ = run_env
    out = settings.derived_dir() / "mode_a_r7"
    out.mkdir(parents=True, exist_ok=True)
    for rid in ("c1", "c2", "w1"):
        pd.DataFrame({"a": [1]}).to_parquet(out / f"{rid}.parquet")
    _log_line(r7.PHASE3_RUNLOG, run_id="c1", wall_s=1.0)
    _log_line(r7.PHASE3_RUNLOG, run_id="c2", target="energy_mJ", wall_s=2.0)
    r = r7.latest_run("S-LOMO", "mean_P_W", "r7", "A")                                    # no working log at all
    assert r["run_id"] == "c1" and r["wall_s"] == 1.0
    assert r7.latest_run("S-LOMO", "energy_mJ", "r7", "A")["run_id"] == "c2"
    _log_line(log, run_id="c1", wall_s=9.0)                                              # the same run in the working log: its line wins
    r = r7.latest_run("S-LOMO", "mean_P_W", "r7", "A")
    assert r["run_id"] == "c1" and r["wall_s"] == 9.0
    _log_line(log, run_id="w1")                                                          # a later working-log run is the latest
    assert r7.latest_run("S-LOMO", "mean_P_W", "r7", "A")["run_id"] == "w1"
    assert r7.latest_run("S-LOMO", "mean_P_W", "r7", "B") is None


def test_real_phase3_runs_resolve_from_the_committed_runlog_alone(tmp_path, monkeypatch):
    """I1: with an empty working log all eight Phase 3 runs still resolve, to the run ids phase3_exit.csv cites."""
    monkeypatch.setattr(runlog, "DEFAULT_LOG", tmp_path / "empty.jsonl")
    sha = hashlib.sha256(pd.read_csv(r7.TABLE).to_csv(index=False).encode()).hexdigest()          # as load_table computes it
    recs = {n: r7.latest_run(*r7.RUNS[n], sha) for n in r7.RUNS}
    if not (settings.derived_dir() / r7.RUN_DIR).is_dir():
        pytest.skip("the Phase 3 parquets (derived/mode_a_r7) are not present")
    assert all(recs.values()), [n for n, r in recs.items() if r is None]
    ex = pd.read_csv(r7.OUT / "phase3_exit.csv").set_index("criterion_id")
    assert ex.loc["P3-a", "evidence"] == f"run 1 {recs[1]['run_id']}" and ex.loc["P3-b", "evidence"] == f"run 2 {recs[2]['run_id']}"
    lines = [json.loads(l) for l in r7.PHASE3_RUNLOG.read_text().splitlines()]
    assert len(lines) == 8 and {l["command"] for l in lines} == {r7.RUN_COMMAND} and {l["table_sha256"] for l in lines} == {sha}
    assert {l["protocol_commit"] for l in lines} == {"58d64e524279359f3f97f787b9f9abdea850008f"}


def test_stale_runs_are_not_used(run_env):
    tmp, log, t, desc, sha = run_env
    out = settings.derived_dir() / "mode_a_r7"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"a": [1]}).to_parquet(out / "x.parquet")
    _log_line(log, run_id="x", table_sha256="someone-elses-table")
    assert r7.latest_run("S-LOMO", "mean_P_W", "r7", sha) is None


def _res(rows, target="mean_P_W", fold="f0"):
    """rows: (config_key, base_model, candidate, y_true, y_pred[, params])."""
    d = pd.DataFrame([{"split": "S-LOMO", "fold": fold, "config_key": r[0], "base_model": r[1], "candidate": r[2],
                       "target": target, "y_true": r[3], "y_pred": r[4],
                       "params": r[5] if len(r) > 5 else "{}"} for r in rows])
    return d


def test_mem_terms_picks_reads_both_params_shapes():
    p = _res([("a", "m0", "M4Physics", 1, 1, json.dumps({"alpha": 1, "mem_terms": True})),
              ("b", "m0", "M4Physics", 1, 1, json.dumps({"alpha": 1, "mem_terms": True})),
              ("c", "m0", "M1Ridge", 1, 1, json.dumps({"alpha": 1}))], fold="m0")
    p = pd.concat([p, _res([("d", "m1", "M4Physics", 1, 1, json.dumps({"alpha": 1, "mem_terms": False}))], fold="m1")])
    e = _res([("a", "m0", "M4Physics", 1, 1, json.dumps({"latency": {"beta": 1.0}, "power": {"alpha": 1, "mem_terms": True}}))],
             target="energy_mJ", fold="m0")
    e = pd.concat([e, _res([("d", "m1", "M4Physics", 1, 1, json.dumps({"latency": {"beta": 1.0}, "power": {"alpha": 1}}))],
                           target="energy_mJ", fold="m1")])
    lat = _res([("a", "m0", "M4Physics", 1, 1, json.dumps({"beta": 1.0}))], target="latency_ms", fold="m0")
    got = r7.mem_terms_picks({2: p, 1: e, 5: lat}).set_index(["run", "fold"])["mem_terms"]
    assert got.to_dict() == {(1, "m0"): True, (1, "m1"): False, (2, "m0"): True, (2, "m1"): False}   # latency runs have no pick


def _table():
    rows = [("r18", "resnet18", "fp32", "fp32", 224, "lockbox3_r18_r00"),
            ("r18i", "resnet18", "int8", "int8-static", 224, "v3_r18i_r00;r7q_r18i_r00"),
            ("r50i", "resnet50", "int8", "int8-static", 224, "v3_r50i_r00"),
            ("vb16", "vitb16", "fp32", "fp32", 224, "v4_vb16_r00"),
            ("vb16i", "vitb16", "int8", "int8-dynamic", 224, "r7q_vb16i_r00"),
            ("vb288", "vitb16", "fp32", "fp32", 288, "r7q_vb288_r00"),
            ("st288", "swint", "fp32", "fp32", 288, "r7q_st288_r00"),
            ("mv", "maxvitt", "fp32", "fp32", 224, "v4_mv_r00"),
            ("r18h", "resnet18", "fp16", "fp16", 224, "v4_r18h_r00")]
    return pd.DataFrame(rows, columns=["config_key", "base_model", "precision", "quant", "imgsz", "cell_ids"])


def _p3_results():
    """Run 1 (energy, AUTO_R6 and M4Physics) and run 2 (power, M4Physics, AUTO_R6) with known APEs, in percent of y_true=100."""
    t = _table()
    ape = {"AUTO_R6": {"r18": 50, "r18i": 2, "r50i": 4, "vb16i": 6, "r18h": 30, "vb16": 1, "vb288": 3, "st288": 5, "mv": 7},
           "M4Physics": {"r18": 9, "r18i": 90, "r50i": 80, "vb16i": 7, "r18h": 5, "vb16": 4, "vb288": 7.5, "st288": 2, "mv": 6}}
    base = {k: v for k, v in t.set_index("config_key")["base_model"].items()}

    def frame(cands, target, apes):
        parts = []
        for c in cands:
            parts.append(_res([(k, base[k], c, 100.0, 100.0 * (1 + apes[c][k] / 100)) for k in t["config_key"]], target=target))
        return pd.concat(parts, ignore_index=True)
    r1 = frame(["AUTO_R6", "M4Physics"], "energy_mJ", ape)
    r2 = frame(["AUTO_R6", "M4Physics"], "mean_P_W", ape)
    return t, {1: r1, 2: r2}


def test_phase3_scores_groups_and_worst_config():
    t, res = _p3_results()
    s = r7.phase3_scores(res, t)
    assert list(s.columns) == r7.SCORE_COLUMNS
    g = lambda run, cand, grp: s[(s["run"] == run) & (s["candidate"] == cand) & (s["group"] == grp)].iloc[0]   # noqa: E731
    assert g(1, "AUTO_R6", "all")["n"] == 9
    assert g(1, "AUTO_R6", "int8")["n"] == 3 and g(1, "AUTO_R6", "int8")["mdape_pct"] == pytest.approx(4.0)
    assert g(1, "AUTO_R6", "int8")["worst_config"] == "vb16i" and g(1, "AUTO_R6", "int8")["maxape_pct"] == pytest.approx(6.0)
    assert g(1, "AUTO_R6", "int8-static")["n"] == 2 and g(1, "AUTO_R6", "int8-dynamic")["n"] == 1
    assert g(1, "AUTO_R6", "fp16")["n"] == 1 and g(1, "AUTO_R6", "fp32")["n"] == 5
    assert g(1, "AUTO_R6", "origin v7")["n"] == 4 and g(1, "AUTO_R6", "origin R6")["n"] == 5        # r18i has a v3 and an r7q cell: v7
    assert g(1, "AUTO_R6", "ViT set")["n"] == 5 and g(1, "AUTO_R6", "vit-only")["n"] == 3
    assert g(1, "AUTO_R6", "new sizes")["n"] == 2 and g(1, "AUTO_R6", "new sizes")["worst_config"] == "st288"
    assert g(2, "M4Physics", "ViT set")["maxape_pct"] == pytest.approx(7.5)


def test_phase3_exit_uses_the_right_candidate_and_rows():
    t, res = _p3_results()
    ids = {1: "id1", 2: "id2"}
    ex = r7.phase3_exit(r7.phase3_scores(res, t), ids)
    assert list(ex.columns) == r7.EXIT_COLUMNS and list(ex["criterion_id"]) == ["P3-a", "P3-b"]
    a, b = (ex.iloc[0], ex.iloc[1])
    assert a["value_pct"] == pytest.approx(4.0) and a["bound_pct"] == 10.0 and a["status"] == "met" and a["n"] == 3   # AUTO_R6, int8 rows only
    assert b["value_pct"] == pytest.approx(7.5) and b["bound_pct"] == 8.0 and b["status"] == "met" and b["n"] == 5     # M4Physics, vit/swin/maxvit
    assert "id1" in a["evidence"] and "id2" in b["evidence"] and a["protocol_ref"].startswith("P3-a")


def test_phase3_exit_bound_is_inclusive_and_a_miss_is_not_met():
    t, res = _p3_results()
    res[2].loc[(res[2]["candidate"] == "M4Physics") & (res[2]["config_key"] == "vb288"), "y_pred"] = 108.00001
    res[1].loc[(res[1]["candidate"] == "AUTO_R6") & (res[1]["config_key"] == "vb16i"), "y_pred"] = 400.0
    res[1].loc[(res[1]["candidate"] == "AUTO_R6") & (res[1]["config_key"] == "r50i"), "y_pred"] = 400.0
    ex = r7.phase3_exit(r7.phase3_scores(res, t), {1: "a", 2: "b"}).set_index("criterion_id")
    assert ex.loc["P3-b", "status"] == "not met" and ex.loc["P3-a", "status"] == "not met"
    sc = pd.DataFrame([dict(run=1, split="S-LOMO", target="energy_mJ", grids="r7", candidate="AUTO_R6", group="int8", n=36,
                            mdape_pct=10.0, maxape_pct=20.0, worst_config="k"),
                       dict(run=2, split="S-LOMO", target="mean_P_W", grids="r7", candidate="M4Physics", group="ViT set", n=28,
                            mdape_pct=1.0, maxape_pct=8.0, worst_config="k")])
    ex = r7.phase3_exit(sc, {1: "a", 2: "b"}).set_index("criterion_id")
    assert ex.loc["P3-a", "status"] == "met" and ex.loc["P3-b", "status"] == "met"


def test_phase3_exit_refuses_a_missing_run_and_marks_empty_rows_not_evaluable():
    t, res = _p3_results()
    sc = r7.phase3_scores({1: res[1]}, t)
    with pytest.raises(ValueError, match="run 2"):
        r7.phase3_exit(sc, {1: "a"})
    sc = r7.phase3_scores(res, t)
    ex = r7.phase3_exit(sc[sc["group"] != "int8"], {1: "a", 2: "b"}).set_index("criterion_id")
    assert ex.loc["P3-a", "status"] == "not evaluable" and ex.loc["P3-b", "status"] == "met"


def test_phase3_cli_refuses_until_all_eight_runs_exist_and_writes_the_outputs(run_env, monkeypatch, capsys):
    tmp, log, t0, desc, sha = run_env
    t, res = _p3_results()
    monkeypatch.setattr(r7, "load_table", lambda: (t, desc, sha))
    monkeypatch.setattr(r7, "check_pins", lambda *a, **k: None)
    out = settings.derived_dir() / "mode_a_r7"
    out.mkdir(parents=True, exist_ok=True)
    pd.concat([res[1].assign(candidate=res[1]["candidate"])]).to_parquet(out / "r1.parquet")
    _log_line(log, run_id="r1", split="S-LOMO", target="energy_mJ", grids="r7", table_sha256=sha, wall_s=1.0)
    assert r7.main(["phase3"]) == 1
    msg = capsys.readouterr().out
    assert "missing" in msg and "run 2" in msg and not (r7.OUT / "phase3_exit.md").exists()
    # all eight present (the fixture frames stand in for every run; M4Physics params carry mem_terms where the grid had them)
    for n, (split, target, grids) in r7.RUNS.items():
        df = res[1] if target == "energy_mJ" else res[2]
        df = df.assign(target=target, split=split, params=json.dumps({"alpha": 1, "mem_terms": True} if target == "mean_P_W"
                                                                     else {"beta": 1.0} if target == "latency_ms"
                                                                     else {"power": {"alpha": 1, "mem_terms": True}}))
        df.to_parquet(out / f"r{n}.parquet")
        _log_line(log, run_id=f"r{n}", split=split, target=target, grids=grids, table_sha256=sha, wall_s=60.0 * n)
    assert r7.main(["phase3"]) == 0
    for f in ("phase3_scores.csv", "phase3_rows.csv", "phase3_exit.csv", "phase3_exit.md"):
        assert (r7.OUT / f).is_file(), f
    ex = pd.read_csv(r7.OUT / "phase3_exit.csv")
    assert list(ex.columns) == r7.EXIT_COLUMNS and list(ex["criterion_id"]) == ["P3-a", "P3-b"]
    rows = pd.read_csv(r7.OUT / "phase3_rows.csv")
    assert {"config_key", "y_true", "y_pred", "ape", "criterion_id"} <= set(rows.columns) and len(rows) == 3 + 5
    sc = pd.read_csv(r7.OUT / "phase3_scores.csv")
    assert list(sc.columns) == r7.SCORE_COLUMNS and set(sc["run"]) == set(range(1, 9))
    md = (r7.OUT / "phase3_exit.md").read_text()
    assert md.startswith(r7.header_line() + "\n") and "pins OK" in md and sha in md
    assert "Feature notes (rulings before any fit)" in md
    assert "whole-model" in md and "Ruling 55" in md and "Ruling S6/9" in md
    for h in ("P3-a", "P3-b", "S-LOMO", "S-LVO", "mem_terms", "Worst rows", "Losers"):
        assert h in md, h


def test_feature_notes_state_ruling_55():
    n = r7.FEATURE_NOTES
    assert n.startswith("Feature notes (rulings before any fit)") and "55c" in n and "whole-model" in n and "S6/9" in n


def test_real_m4_mem_terms_predicts_a_held_out_model(r7_table):
    """M4Physics with mem_terms on the real R7 table minus resnet50: finite, positive predictions, no _check_converted error."""
    t, _ = r7_table
    test = t[t["base_model"] == "resnet50"]
    m = mm.M4Physics().fit(t[t["base_model"] != "resnet50"].reset_index(drop=True), "mean_P_W", {"alpha": 1, "mem_terms": True})
    p = np.asarray(m.predict(test.reset_index(drop=True)), float)
    assert len(p) == len(test) > 0 and np.isfinite(p).all() and (p > 0).all()


# ------------------------------------------------------------------ Phase 4: the LM fits

def _lomo_frame(ape_by_col):
    n = len(next(iter(ape_by_col.values())))
    f = pd.DataFrame({"model": ["m"] * n, "quant": ["fp32"] * n, "seq": 32, "gen": 32, "cpu_mhz": 2400, "threads": 4})
    for ph in ("decode", "prefill"):
        for s in ("ms", "P", "mJ"):
            f[f"ape_{ph}_{s}"] = ape_by_col.get(f"{ph}_{s}", [0.01] * n)
    return f


def test_pick_rule_l1_needs_more_than_a_tenth_of_a_point(monkeypatch):
    import lm
    cfg = lambda e: _lomo_frame({"decode_mJ": [e] * 3, "prefill_mJ": [e] * 3})        # noqa: E731
    for l1, want in ((0.10, "L0"), (0.0995, "L0"), (0.0985, "L1"), (0.0975, "L1"), (0.20, "L0")):
        frames = {"L0": cfg(0.10), "L1": cfg(l1)}
        monkeypatch.setattr(lm.LMModel, "lomo", classmethod(lambda cls, t, p=None, frames=frames: frames["L1" if p.get("per_quant") else "L0"]))
        _, pick = r7.lm_variants(pd.DataFrame({"quant": ["fp32"]}))
        assert pick["variant"] == want, (l1, pick)
        assert pick["params"] == r7.LM_VARIANTS[want]


def test_lm_variants_declares_exactly_l0_and_l1():
    assert r7.LM_VARIANTS == {"L0": {"alpha": 1.0}, "L1": {"alpha": 1.0, "per_quant": True}}


def test_lm_calibrated_arithmetic_and_single_cell_configs():
    key = dict(model="m", quant="fp32", seq=32, gen=32, cpu_mhz=2400, threads=4)
    cells = pd.DataFrame([
        {**key, "cell_id": "c0", "decode_ms_per_token": 50.0, "decode_mJ_per_token": 400.0, "prefill_ms_per_token": 10.0, "prefill_mJ_per_token": 100.0},
        {**key, "cell_id": "c1", "decode_ms_per_token": 60.0, "decode_mJ_per_token": 450.0, "prefill_ms_per_token": 12.0, "prefill_mJ_per_token": 90.0},
        {**{**key, "seq": 128}, "cell_id": "s0", "decode_ms_per_token": 5.0, "decode_mJ_per_token": 5.0, "prefill_ms_per_token": 5.0, "prefill_mJ_per_token": 5.0}])
    pred = pd.DataFrame([{**key, "pred_decode_P_W": 8.0, "pred_prefill_P_W": 10.0},
                         {**{**key, "seq": 128}, "pred_decode_P_W": 1.0, "pred_prefill_P_W": 1.0}])
    pairs, short = r7.lm_calibrated(cells, pred)
    assert short == [("m", "fp32", 128, 32, 2400, 4)]
    assert len(pairs) == 4 and set(pairs["cell_i"]) == {"c0", "c1"}
    g = pairs.set_index(["phase", "cell_i"])
    # i = c0, j = c1: yhat = 60 ms x 8 W = 480 mJ against y = 400
    assert g.loc[("decode", "c0"), "yhat_mJ"] == pytest.approx(480.0) and g.loc[("decode", "c0"), "ape"] == pytest.approx(0.2)
    # i = c1, j = c0: yhat = 50 x 8 = 400 against 450
    assert g.loc[("decode", "c1"), "ape"] == pytest.approx(abs(400.0 / 450.0 - 1))
    assert g.loc[("prefill", "c0"), "yhat_mJ"] == pytest.approx(120.0) and g.loc[("prefill", "c1"), "yhat_mJ"] == pytest.approx(100.0)


def test_phase4_exit_statuses_and_bounds():
    pairs = pd.DataFrame({"phase": ["decode", "decode", "prefill", "prefill"], "ape": [0.04, 0.05, 0.06, 0.0501]})
    f = _lomo_frame({"decode_ms": [0.10, 0.10], "decode_mJ": [0.0999, 0.0999], "prefill_ms": [0.15, 0.15], "prefill_mJ": [0.1501, 0.1501]})
    ex = r7.phase4_exit(f, pairs, [], "L0")
    assert list(ex.columns) == r7.EXIT_COLUMNS and list(ex["criterion_id"]) == ["P4-a", "P4-b", "P4-c"]
    a, b, c = (r for _, r in ex.iterrows())
    assert a["status"] == "met" and a["value_pct"] == pytest.approx(10.0)            # the larger of the two, inclusive bound
    assert b["status"] == "not met" and b["value_pct"] == pytest.approx(15.01)
    assert c["status"] == "not met" and "repeat-latency surrogate" in c["criterion"] and "repeat-latency surrogate" in c["note"]
    ex2 = r7.phase4_exit(f, pairs.iloc[:0], [("m",)], "L0")
    assert ex2.loc[2, "status"] == "not evaluable"


def test_check_p4_counts_flags_a_difference():
    t = pd.DataFrame({"role": ["p4"] * 50 + ["p4-bf16"] * 2, "n_cells": 2})
    assert r7.check_p4_counts(pd.DataFrame(index=range(104)), t) == []
    assert r7.check_p4_counts(pd.DataFrame(index=range(103)), t) != []
    t.loc[0, "n_cells"] = 1
    assert any("n_cells" in x for x in r7.check_p4_counts(pd.DataFrame(index=range(104)), t))


@pytest.fixture(scope="module")
def lm_world():
    root = settings.data_root()
    if not (root / "v7" / "cells").is_dir():
        pytest.skip("real v7 dataset not present")
    cells, table = r7.lm_record_table()
    return cells, table


def test_real_lm_record_table_counts(real_v7, lm_world):
    cells, table = lm_world
    assert len(table) == 52 and (table["n_cells"] == 2).all() and len(cells) == 104
    assert (table["role"] == "p4").sum() == 50 and (table["role"] == "p4-bf16").sum() == 2
    assert set(table.loc[table["role"] == "p4", "quant"]) == {"fp32", "int8-dynamic"}
    assert r7.check_p4_counts(cells, table) == []
    r = table[(table["model"] == "smollm2-360m") & (table["quant"] == "fp32") & (table["seq"] == 128) & (table["cpu_mhz"] == 1500)]
    assert len(r) == 1 and r["n_cells"].iloc[0] == 2                        # Ruling 52: the _r00 cell is QC-primary
    q = table[(table["model"] == "qwen2.5-0.5b") & (table["quant"] == "fp32") & (table["seq"] == 512) & (table["cpu_mhz"] == 2400)]
    assert len(q) == 1
    c = cells[(cells["model"] == "qwen2.5-0.5b") & (cells["quant"] == "fp32") & (cells["seq"] == 512) & (cells["cpu_mhz"] == 2400)]
    assert sorted(c["cell_id"]) == ["r7lmhn_qwen2.5-0.5b_fp32_s512_2400_r00", "r7lmhn_qwen2.5-0.5b_fp32_s512_2400_r01"]


def test_real_no_exploratory_or_excluded_cell_enters_the_lm_table(real_v7, lm_world):
    """Ruling 53: lm.lm_table alone would take every v7 LM cell; the R7 table must hold only P0 record, primary cells."""
    cells, _ = lm_world
    ids = set(cells["cell_id"])
    assert "r7lm_smollm2-360m_int8d_s512_2400_r01" not in ids and "r7lm_smollm2-360m_int8d_s512_2400_r02" in ids
    assert "r7lmh_qwen2.5-0.5b_fp32_s512_2400_r01" not in ids
    assert not any(i.startswith("r7lmprobe") for i in ids)
    assert not any(i.startswith("r7lm_") and "_fp32_" in i and "_2400_" in i for i in ids)         # the hot class is r7lmh
    allc = r7.lm_cells()
    bad = allc[(allc["status"] != "record") & allc["cell_id"].isin(ids)]
    assert len(bad) == 0
    assert set(allc.loc[allc["status"] != "record", "cell_id"]) - ids      # such cells exist in the full cell table
    assert set(allc.loc[allc["status"] == "record", "cell_id"]) >= ids


def test_real_lm_cli_writes_the_outputs(real_v7, tmp_path, monkeypatch):
    import lm
    (tmp_path / "qc_v7.csv").write_bytes((r7.OUT / "qc_v7.csv").read_bytes())          # the committed QC flags, read from OUT
    monkeypatch.setattr(r7, "OUT", tmp_path)
    assert r7.main(["lm"]) == 0
    for f in ("lm_table.csv", "lm_lomo.csv", "lm_calibrated.csv", "lm_model.json", "lm_exploratory.csv", "phase4_exit.csv", "phase4_exit.md"):
        assert (tmp_path / f).is_file(), f
    assert (tmp_path / "phase4_exit.md").read_text().startswith("protocol_commit " + r7.PROTOCOL_COMMIT)
    ex = pd.read_csv(tmp_path / "phase4_exit.csv")
    assert list(ex.columns) == r7.EXIT_COLUMNS and list(ex["criterion_id"]) == ["P4-a", "P4-b", "P4-c"]
    t = pd.read_csv(tmp_path / "lm_table.csv")
    assert len(t) == 52 and "role" in t.columns
    meta = json.loads((tmp_path / "lm_model.json").read_text())
    assert meta["protocol_commit"] == r7.PROTOCOL_COMMIT and meta["phase4"] == dict(zip(ex["criterion_id"], ex["status"]))
    assert meta["calibrated_ok"] == (meta["phase4"]["P4-c"] == "met")
    m = lm.load_r7_lm(tmp_path / "lm_model.json")
    assert m.band_source_ == "lomo"
    lo = pd.read_csv(tmp_path / "lm_lomo.csv")
    assert set(lo["variant"]) == {"L0", "L1"} and (lo.groupby("variant").size() == 50).all()


def test_phase3_md_sorts_each_losers_table_by_its_criterion_statistic():
    """Ruling 57: P3-a's losers by MdAPE, P3-b's (a MaxAPE criterion) by MaxAPE; the two orders differ here."""
    rows = []
    for run, grp in ((1, "int8"), (2, "ViT set")):
        for cand, md, mx in (("cA", 1.0, 30.0), ("cB", 2.0, 10.0), ("cC", 3.0, 20.0)):
            rows.append(dict(run=run, split="S-LOMO", target="x", grids="r7", candidate=cand, group=grp, n=3, mdape_pct=md,
                             maxape_pct=mx, worst_config="k"))
    sc = pd.DataFrame(rows)
    ex = pd.DataFrame([r7.exit_row(criterion_id=c, phase="3", criterion="c", statistic="s", value_pct=1.0, bound_pct=2.0,
                                   status="met", n=3, protocol_ref=c, evidence="e", note="n") for c in ("P3-a", "P3-b")])
    rw = pd.DataFrame(columns=["criterion_id", "ape", "config_key", "y_true", "y_pred"])
    md = r7.phase3_md(sc, ex, rw, pd.DataFrame(columns=["run", "fold", "mem_terms"]), {n: "i" for n in range(1, 9)}, {}, "sha")
    sec = lambda ref: md.split(f"### {ref}: run")[1].split("###")[0]            # noqa: E731
    order = lambda text: [text.index(f"| {c} |") for c in ("cA", "cB", "cC")]      # noqa: E731
    assert order(sec("P3-a")) == sorted(order(sec("P3-a")))                         # cA, cB, cC by MdAPE
    b = order(sec("P3-b"))
    assert b[1] < b[2] < b[0]                                                       # cB (10), cC (20), cA (30) by MaxAPE


def test_load_lm_timing_does_not_shadow_the_warnings_module():
    import inspect
    import lm
    assert "warnings" not in inspect.signature(lm.load_lm_timing).parameters
    assert "notes" in inspect.signature(lm.load_lm_timing).parameters


def test_real_lm_cli_calls_lm_cells_once_and_marks_exploratory_rows(real_v7, tmp_path, monkeypatch):
    (tmp_path / "qc_v7.csv").write_bytes((r7.OUT / "qc_v7.csv").read_bytes())
    monkeypatch.setattr(r7, "OUT", tmp_path)
    calls = []
    orig = r7.lm_cells
    monkeypatch.setattr(r7, "lm_cells", lambda *a, **k: calls.append(1) or orig(*a, **k))
    assert r7.main(["lm"]) == 0
    assert len(calls) == 1
    ex = pd.read_csv(tmp_path / "lm_exploratory.csv")
    assert "status" in ex.columns and len(ex) > 0 and (ex["status"] == "exploratory").all()


def test_real_pre_registered_pick_is_l1(real_v7, lm_world):
    """Pins the recorded Task 4 result: mean energy MdAPE L1 7.8056 < L0 14.9909, so L1 is picked (margin 0.1 point)."""
    _, table = lm_world
    _, pick = r7.lm_variants(table)
    assert pick["variant"] == "L1"
    assert pick["scores"]["L1"] == pytest.approx(7.8056, abs=5e-5) and pick["scores"]["L0"] == pytest.approx(14.9909, abs=5e-5)


# ------------------------------------------------------------------ Task 8: the exit summary

NAN = float("nan")


def _er(cid, value, bound, status, n=5, **kw):
    return r7.exit_row(criterion_id=cid, phase=cid[1], criterion=f"crit {cid}", statistic=f"stat {cid}", value_pct=value,
                       bound_pct=bound, status=status, n=n, protocol_ref=f"{cid} (protocol)", evidence=f"ev {cid}",
                       note=kw.get("note", f"note {cid}"))


FIXTURE_ROWS = {3: [_er("P3-a", 15.25, 10.0, "not met", note="worst row mbv3l|int8|224"), _er("P3-b", 7.5, 8.0, "met")],
                4: [_er("P4-a", 12.5, 10.0, "not met"), _er("P4-b", 6.1, 15.0, "met"), _er("P4-c", 3.2, 5.0, "met")],
                5: [_er("P5-a", 2.2, 3.0, "met"), _er("P5-b", NAN, NAN, "deferred", n=0)]}


def _exit_env(tmp_path, monkeypatch, skip=(), extra=None):
    """Fixture phase files in tmp_path with r7.OUT pointing there, plus the files the markdown header hashes."""
    monkeypatch.setattr(r7, "OUT", tmp_path)
    for ph, rows in FIXTURE_ROWS.items():
        if ph not in skip:
            df = pd.DataFrame(rows, columns=r7.EXIT_COLUMNS)
            if extra and ph in extra:
                df[extra[ph]] = 1
            df.to_csv(tmp_path / f"phase{ph}_exit.csv", index=False)
    (tmp_path / "lm_model.json").write_text("{}")
    (tmp_path / "peripheral_power.csv").write_text("kind\n")
    pd.DataFrame({"a": [1]}).to_csv(tmp_path / "mode_a_configs_r7.csv", index=False)
    monkeypatch.setattr(r7, "check_pins", lambda *a, **k: None)
    monkeypatch.setattr(r7, "check_peripheral_drift", lambda *a, **k: None)


def test_exit_checks_returns_seven_rows_in_order_copying_statuses(tmp_path, monkeypatch):
    _exit_env(tmp_path, monkeypatch)
    ex = r7.exit_checks()
    assert list(ex["criterion_id"]) == ["P3-a", "P3-b", "P4-a", "P4-b", "P4-c", "P5-a", "P5-b"]
    assert list(ex["status"]) == ["not met", "met", "not met", "met", "met", "met", "deferred"]
    assert list(ex.columns) == r7.EXIT_COLUMNS
    # copied, never recomputed: a status that contradicts its own number is passed through untouched
    pd.DataFrame([_er("P3-a", 1.0, 10.0, "not met"), FIXTURE_ROWS[3][1]], columns=r7.EXIT_COLUMNS).to_csv(tmp_path / "phase3_exit.csv", index=False)
    assert r7.exit_checks().loc[0, "status"] == "not met"


def test_exit_checks_missing_file_or_criterion_or_column_raises_naming_it(tmp_path, monkeypatch):
    _exit_env(tmp_path, monkeypatch, skip=(4,))
    with pytest.raises(FileNotFoundError, match=r"phase4_exit.csv.*Task 4"):
        r7.exit_checks()
    _exit_env(tmp_path, monkeypatch)
    pd.DataFrame(FIXTURE_ROWS[5][:1], columns=r7.EXIT_COLUMNS).to_csv(tmp_path / "phase5_exit.csv", index=False)
    with pytest.raises(ValueError, match=r"phase5_exit.csv.*P5-b.*Task 5"):
        r7.exit_checks()
    _exit_env(tmp_path, monkeypatch, extra={3: "surprise"})
    with pytest.raises(ValueError, match=r"phase3_exit.csv.*surprise"):
        r7.exit_checks()


def test_exit_checks_out_resolves_at_call_time(tmp_path, monkeypatch):
    _exit_env(tmp_path, monkeypatch)
    other = tmp_path / "elsewhere"
    other.mkdir()
    monkeypatch.setattr(r7, "OUT", other)
    assert len(r7.exit_checks(tmp_path)) == 7
    with pytest.raises(FileNotFoundError):
        r7.exit_checks()


def test_consequence_has_a_protocol_text_for_every_criterion():
    assert set(r7.CONSEQUENCE) == {"P3-a", "P3-b", "P4-a", "P4-b", "P4-c", "P5-a", "P5-b"}
    assert "Ruling 34" in r7.CONSEQUENCE["P3-a"] and "bundle stays the quote model" in r7.CONSEQUENCE["P3-a"]
    assert "calibrated LLM check not met (Phase 4)" in r7.CONSEQUENCE["P4-c"]
    assert "Ruling 33" in r7.CONSEQUENCE["P4-a"]
    assert "widened band" in r7.CONSEQUENCE["P5-a"]
    assert "no model iteration" in r7.CONSEQUENCE["P3-a"] and "no model iteration" in r7.CONSEQUENCE["P3-b"]     # protocol P3 "On a miss"
    assert "not met" not in r7.CONSEQUENCE["P5-b"] and "deferred" in r7.CONSEQUENCE["P5-b"]      # no unprotocolled "reads deferred as not met"


def test_exit_checks_cli_writes_csv_and_md_with_consequences_only_for_misses(tmp_path, monkeypatch, capsys):
    _exit_env(tmp_path, monkeypatch)
    assert r7.main(["exit-checks"]) == 0
    csv = pd.read_csv(tmp_path / "exit_checks.csv")
    assert list(csv.columns) == r7.EXIT_COLUMNS and len(csv) == 7
    md = (tmp_path / "exit_checks.md").read_text()
    assert md.splitlines()[0] == r7.header_line()
    for cid, val, bound, status in [("P3-a", "15.25", "10.0", "not met"), ("P3-b", "7.5", "8.0", "met"), ("P4-c", "3.2", "5.0", "met"),
                                    ("P5-b", "", "", "deferred")]:
        row = next(l for l in md.splitlines() if l.startswith(f"| {cid} |"))
        assert val in row and bound in row and f"| {status} |" in row and f"{cid} (protocol)" in row
    import re
    assert len(re.split(r"(?<!\\)\|", next(l for l in md.splitlines() if l.startswith("| P3-a |")))) == 11     # pipes in a note are escaped: 9 cells
    assert "| ID | Phase | Criterion | Statistic | Value | Bound | Status | n | Evidence |" in md
    cons = md.split("## Consequences of a miss")[1].split("\n## ")[0]
    assert "P3-a" in cons and "P4-a" in cons and "P3-b" not in cons and "P4-b" not in cons and "P5-a" not in cons
    assert "P5-b" in md.split("## Open items")[1] and "surrogate" in md.split("## Open items")[1]
    assert "exploratory" in md.split("## Exploratory outputs")[1] and "lm_exploratory.csv" in md and "duty_check.csv" in md
    assert "check_pins() OK" in md and "lm_model.json" in md and "peripheral_power.csv" in md


def test_exit_checks_cli_missing_phase_file_exits_1_and_writes_nothing(tmp_path, monkeypatch, capsys):
    _exit_env(tmp_path, monkeypatch, skip=(3,))
    assert r7.main(["exit-checks"]) == 1
    assert "phase3_exit.csv" in capsys.readouterr().out
    assert not (tmp_path / "exit_checks.csv").exists() and not (tmp_path / "exit_checks.md").exists()


def test_exit_checks_cli_refuses_on_peripheral_drift(tmp_path, monkeypatch, capsys):
    _exit_env(tmp_path, monkeypatch)

    def drift(*a, **k):
        raise ValueError("peripheral_power.csv drifts from a fresh recomputation")
    monkeypatch.setattr(r7, "check_peripheral_drift", drift)
    assert r7.main(["exit-checks"]) == 1
    assert "drifts" in capsys.readouterr().out and not (tmp_path / "exit_checks.csv").exists()


def test_peripheral_drift_guard_compares_the_committed_table_with_a_fresh_one(tmp_path, monkeypatch):
    """Ruling 65: the committed peripheral_power.csv must equal peripheral's builder output, within float tolerance."""
    monkeypatch.setattr(r7, "OUT", tmp_path)
    fresh = pd.DataFrame({"kind": ["camera", "radio"], "fps": [15.0, NAN], "mode": [None, "idle"], "mbps": [NAN, 0.0],
                          "cpu_mhz": [2400, 2400], "P_W": [5.0, 5.1], "reproducible": [True, False]})
    fresh.to_csv(tmp_path / "peripheral_power.csv", index=False)
    r7.check_peripheral_drift(rebuilt=fresh)                                     # equal: silent
    nudged = fresh.assign(P_W=fresh["P_W"] * (1 + 1e-12))
    r7.check_peripheral_drift(rebuilt=nudged)                                    # within float tolerance
    with pytest.raises(ValueError, match=r"peripheral_power.csv.*P_W"):
        r7.check_peripheral_drift(rebuilt=fresh.assign(P_W=[5.0, 5.2]))
    with pytest.raises(ValueError, match="rows"):
        r7.check_peripheral_drift(rebuilt=fresh.iloc[:1])
    with pytest.raises(ValueError, match="reproducible"):
        r7.check_peripheral_drift(rebuilt=fresh.assign(reproducible=[True, True]))


def test_real_exit_checks_on_the_committed_files():
    ex = r7.exit_checks(settings.HERE / "reports" / "r7")
    assert list(ex["criterion_id"]) == ["P3-a", "P3-b", "P4-a", "P4-b", "P4-c", "P5-a", "P5-b"]
    assert ex.set_index("criterion_id").loc["P5-b", "status"] == "deferred"


def test_real_peripheral_table_has_not_drifted(real_v7):
    r7.check_peripheral_drift()


def test_mission_predict_timing_dir_makes_the_timed_phase_calibrated_in_the_tier_output(frozen, tmp_path, capsys, monkeypatch):  # noqa: F811
    """Ruling 74 M1: a valid timing record in a --timing directory shows `calibrated` in the quote_tier column and the tiers block."""
    import calibrated
    import cli
    from test_calibrated import timing_doc
    monkeypatch.setattr(calibrated, "TIMING_CALIBRATION", tmp_path / "no_calibration.json")
    prof = {"rig": "nov2026", "cpu_mhz": 2400, "fan_mode": "full", "phases": [
        {"kind": "idle", "duration_s": 60},
        {"kind": "infer", "model": "mbv3", "imgsz": 224, "n_images": 5},
        {"kind": "infer", "model": "resnet18", "imgsz": 224, "n_images": 5}]}
    (tmp_path / "prof.json").write_text(json.dumps(prof))
    d = tmp_path / "timings"
    d.mkdir()
    (d / "t_resnet18.json").write_text(json.dumps(timing_doc(mean=100.0)))

    def tier_rows(path_args):
        assert cli.main(["mission-predict", str(tmp_path / "prof.json")] + path_args) == 0
        out = capsys.readouterr().out
        block = out.split("per image:")[1].split("tiers (support")[0].strip().splitlines()
        h = next(i for i, ln in enumerate(block) if "quote_tier" in ln.split())        # notes may precede the table
        cols = block[h].split()
        return out, {r["model"]: r for r in (dict(zip(cols, ln.split())) for ln in block[h + 1:] if ln.strip())}

    _, blind = tier_rows([])
    assert blind["resnet18"]["quote_tier"] != "calibrated"
    out, timed = tier_rows(["--timing", str(d)])
    assert timed["resnet18"]["quote_tier"] == "calibrated" and timed["mbv3"]["quote_tier"] != "calibrated"
    assert "calibrated: valid timing record (phases 2)" in out.split("tiers (support tier")[1]


# ------------------------------------------------------------------ final fix round (Rulings 75-78)

def test_exit_checks_refuses_a_status_outside_exit_statuses(tmp_path, monkeypatch):
    _exit_env(tmp_path, monkeypatch)
    bad = FIXTURE_ROWS[4][0].copy()
    bad["status"] = "mostly met"
    pd.DataFrame([bad, FIXTURE_ROWS[4][1], FIXTURE_ROWS[4][2]], columns=r7.EXIT_COLUMNS).to_csv(tmp_path / "phase4_exit.csv", index=False)
    with pytest.raises(ValueError, match=r"statuses \['mostly met'\]"):
        r7.exit_checks()
    assert r7.main(["exit-checks"]) == 1 and not (tmp_path / "exit_checks.md").exists()


def test_exit_checks_cli_refuses_and_writes_nothing_when_a_hashed_file_is_missing(tmp_path, monkeypatch, capsys):
    """The shas the markdown header reads are read inside the refusal: a missing lm_model.json is a refusal, not a traceback."""
    _exit_env(tmp_path, monkeypatch)
    (tmp_path / "lm_model.json").unlink()
    assert r7.main(["exit-checks"]) == 1
    assert "lm_model.json" in capsys.readouterr().out and not (tmp_path / "exit_checks.csv").exists() and not (tmp_path / "exit_checks.md").exists()


def test_exit_checks_md_is_honest_about_lm_exploratory_and_points_at_the_feature_notes(tmp_path, monkeypatch):
    _exit_env(tmp_path, monkeypatch)
    assert r7.main(["exit-checks"]) == 0
    md = (tmp_path / "exit_checks.md").read_text()
    line = next(l for l in md.splitlines() if l.startswith("- `lm_exploratory.csv`"))
    assert "spent-holdout" not in line and "spent holdout" not in line                       # M5: the file holds none
    assert "hot-class" in line and "probe" in line and "bf16" in line
    assert "phase3_exit.md" in md and "Feature notes" in md and "Ruling 55" in md           # M6: where the feature rulings are disclosed


def test_p0_and_p3_count_guards():
    led = pd.read_csv(r7.OUT / "v7_ledger.csv")
    assert r7.check_p0_counts(led) == []
    assert any("cells" in m for m in r7.check_p0_counts(led.iloc[1:]))
    moved = led.copy()
    moved.loc[moved["status"] == "excluded", "status"] = "record"
    assert any("excluded" in m for m in r7.check_p0_counts(moved))
    t = pd.read_csv(r7.TABLE)
    assert r7.check_p3_counts(t) == []
    assert any("configurations" in m for m in r7.check_p3_counts(t.iloc[1:]))
    assert any("fp16" in m for m in r7.check_p3_counts(t[t["precision"] != "fp16"]))


def test_table_cli_refuses_and_writes_nothing_when_the_counts_differ(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(r7, "TABLE", tmp_path / "mode_a_configs_r7.csv")
    monkeypatch.setattr(r7, "OUT", tmp_path)
    monkeypatch.setattr(r7, "_inputs", lambda: (None, None))
    monkeypatch.setattr(r7, "build_table", lambda inputs=None: (pd.read_csv(REAL_TABLE).iloc[1:], None))
    assert r7.main(["table"]) == 1
    assert "table refuses" in capsys.readouterr().out and not (tmp_path / "mode_a_configs_r7.csv").exists()


REAL_TABLE = settings.HERE / "reports" / "r7" / "mode_a_configs_r7.csv"


def test_ingest_cli_refuses_and_writes_nothing_when_the_counts_differ(real_v7, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(r7, "OUT", tmp_path)
    monkeypatch.setattr(r7, "check_p0_counts", lambda ledger: ["cells: 253, expected 254"])
    assert r7.main(["ingest"]) == 1
    assert "ingest refuses" in capsys.readouterr().out and list(tmp_path.iterdir()) == []


def test_ingest_qc_report_states_the_extended_label_vocabulary(real_v7, tmp_path, monkeypatch):
    monkeypatch.setattr(r7, "OUT", tmp_path)
    assert r7.main(["ingest"]) == 0
    md = (tmp_path / "qc_v7.md").read_text()
    assert "Ruling 52" in md and "mission:" in md and "`done`" in md and "qc.R7_KNOWN" in md


def test_peripheral_drift_guard_reads_its_qc_input_from_out(real_v7, tmp_path):
    """M12: `check_peripheral_drift(out=...)` rebuilds from out/qc_v7.csv, not r7.OUT's."""
    for f in ("peripheral_power.csv", "qc_v7.csv"):
        (tmp_path / f).write_bytes((r7.OUT / f).read_bytes())
    r7.check_peripheral_drift(out=tmp_path)
    q = pd.read_csv(tmp_path / "qc_v7.csv")
    q.loc[q["cell_id"] == "r7p_camera_fps15_2400_r00", "primary"] = False
    q.to_csv(tmp_path / "qc_v7.csv", index=False)
    with pytest.raises(ValueError, match="drifts"):
        r7.check_peripheral_drift(out=tmp_path)
    r7.check_peripheral_drift()                                                                # r7.OUT's own QC is untouched


# every outputs the five cheap commands write, with how the committed copy is compared: bytes, except the fit-derived files, whose
# floats are compared at rtol 1e-9 when the bytes differ (another BLAS may change the last digits of a ridge or NNLS fit)
REGEN_FILES = ("qc_v7.csv", "qc_v7.md", "v7_ledger.csv", "v7_derive_check.csv", "mode_a_configs_r7.csv",
               "lm_table.csv", "lm_lomo.csv", "lm_calibrated.csv", "lm_exploratory.csv", "lm_model.json", "phase4_exit.csv", "phase4_exit.md",
               "peripheral_cells.csv", "peripheral_power.csv", "duty_check.csv", "phase5_exit.csv", "phase5_exit.md",
               "phase3_scores.csv", "phase3_rows.csv", "phase3_exit.csv", "phase3_exit.md", "exit_checks.csv", "exit_checks.md")
FLOAT_TOLERANT = ("lm_lomo.csv", "lm_calibrated.csv", "lm_exploratory.csv", "phase4_exit.csv", "lm_model.json")


def _same_floats(name, got: Path, want: Path) -> bool:
    if name == "lm_model.json":
        import lm
        a, b = json.loads(got.read_text()), json.loads(want.read_text())
        return lm._state_diff(a.pop("coefficients"), b.pop("coefficients")) is None and a == b
    a, b = pd.read_csv(got), pd.read_csv(want)
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return False
    for c in a.columns:
        if pd.api.types.is_float_dtype(a[c]) and pd.api.types.is_float_dtype(b[c]):
            if not np.allclose(a[c], b[c], rtol=1e-9, atol=1e-12, equal_nan=True):
                return False
        elif not a[c].fillna("").astype(str).equals(b[c].fillna("").astype(str)):
            return False
    return True


def test_regenerating_the_cheap_outputs_reproduces_the_committed_reports(real_v7, tmp_path, monkeypatch):
    """Ruling 78: ingest, table, lm, peripheral, phase3 (from the committed runlog and the parquets) and exit-checks run into a tmp
    folder; each output must equal the committed file byte for byte, the fit-derived ones (FLOAT_TOLERANT) at rtol 1e-9 when the
    bytes differ. The failure names the file. A fit-derived file that passed on tolerance is replaced by the committed bytes before
    exit-checks, so the shas exit_checks.md carries compare on bytes."""
    import lockbox5
    committed = r7.OUT
    monkeypatch.setattr(lockbox5, "MANIFEST", settings.HERE / "reports" / "r6" / "lockbox5_frozen.json")      # the duty check prices on the R6 bundle
    monkeypatch.setattr(r7, "OUT", tmp_path)
    monkeypatch.setattr(r7, "TABLE", tmp_path / "mode_a_configs_r7.csv")
    monkeypatch.setattr(runlog, "DEFAULT_LOG", tmp_path / "no_working_log.jsonl")          # phase3 finds its runs in the committed log
    for cmd in ("ingest", "table", "lm", "peripheral"):
        assert r7.main([cmd]) == 0, cmd
    sha = hashlib.sha256(pd.read_csv(r7.TABLE).to_csv(index=False).encode()).hexdigest()
    have_runs = all(r7.latest_run(*r7.RUNS[n], sha) is not None for n in r7.RUNS)
    phase3_ran = r7.main(["phase3"]) == 0 if have_runs else False
    if not phase3_ran:                                                                       # inputs of exit-checks, not compared
        for f in ("phase3_exit.csv", "phase3_exit.md", "phase3_scores.csv", "phase3_rows.csv"):
            (tmp_path / f).write_bytes((committed / f).read_bytes())
    tolerated = []
    for name in REGEN_FILES[:-2]:
        got, want = tmp_path / name, committed / name
        if got.read_bytes() == want.read_bytes():
            continue
        if name in FLOAT_TOLERANT and _same_floats(name, got, want):
            tolerated.append(name)
            got.write_bytes(want.read_bytes())
            continue
        pytest.fail(f"{name} differs from the committed reports/r7/{name}")
    assert r7.main(["exit-checks"]) == 0
    for name in REGEN_FILES[-2:]:
        assert (tmp_path / name).read_bytes() == (committed / name).read_bytes(), f"{name} differs from the committed reports/r7/{name}"
    print(f"float-tolerant comparisons used for: {tolerated or 'none (every file byte-identical)'}")
    if not phase3_ran:
        pytest.skip("the Phase 3 parquets (derived/mode_a_r7) are absent: every other output reproduced, phase3 was not regenerated")
