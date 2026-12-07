"""TDD tests for lockbox7 holdout-2 freeze (vision configs, M4A..M4L missions, peaks, roles, refusals)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
ANALYTICS = HERE.parent
ROOT = ANALYTICS.parent
for p in (ANALYTICS, ROOT / "host"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import lm
import lockbox as lb
import lockbox7
import matrix_r8h
import mission
import r7
import r8
import r8freeze
import runlog
import soak_r8
import tiers

TRAINED = frozenset({"conv_kxk", "conv_1x1", "matmul", "norm", "act", "pool", "elementwise", "memory"})
PLANNED_START = "2026-12-11T21:00:00+00:00"
EXACT_24H_UTC = "2026-12-10T21:00:00+00:00"
YOUNG_UTC = "2026-12-10T21:01:00+00:00"


def _norm_q(q: str) -> str:
    return {"": "fp32", "int8s": "int8-static", "int8d": "int8-dynamic"}.get(q, q or "fp32")


def _write_img_timing(d: Path, model: str, imgsz: int, quant: str, mhz: int, ms: float, utc: str) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{model}_{imgsz}_{quant}_{mhz}.json").write_text(json.dumps({
        "schema": "r7-timing-1",
        "task": "image",
        "model": f"torchvision:{model}",
        "imgsz": int(imgsz),
        "quant": quant,
        "threads": 4,
        "batch": 1,
        "cpu_mhz_requested": int(mhz),
        "arm_mhz_max": int(mhz),
        "refused": False,
        "latency_ms_per_image": {"mean": float(ms), "median": float(ms), "n": 5},
        "started_utc": utc,
    }))


def _make_exit_checks(overrides: dict[str, str] | None = None) -> pd.DataFrame:
    ov = dict(overrides or {})
    return pd.DataFrame([
        {
            "criterion_id": cid, "group": "", "value_pct": 0.0,
            "bound_pct": r8.BOUNDS[cid], "status": ov.get(cid, "met"), "n": 10, "rule": "",
        }
        for cid in r8.CRITERIA
    ])


def _peripheral_df(*, irrepro_clock: int | None = None) -> pd.DataFrame:
    rows = []
    for mhz in (1500, 2000, 2400):
        rep = False if irrepro_clock == mhz else True
        rows.append({"kind": "camera", "fps": 5, "mode": np.nan, "mbps": np.nan, "cpu_mhz": mhz, "P_W": 0.8, "lo_W": 0.75, "hi_W": 0.85, "reproducible": rep})
        rows.append({"kind": "radio", "fps": np.nan, "mode": "tx", "mbps": 5, "cpu_mhz": mhz, "P_W": 1.2, "lo_W": 1.15, "hi_W": 1.25, "reproducible": rep})
        rows.append({"kind": "radio", "fps": np.nan, "mode": "idle", "mbps": 0, "cpu_mhz": mhz, "P_W": 0.3, "lo_W": 0.28, "hi_W": 0.32, "reproducible": True})
    return pd.DataFrame(rows)


def _composers():
    idle_df = pd.DataFrame([
        {"rig": "nov2026", "fan_mode": "full", "cpu_key": "2400", "P_idle_W": 3.0, "iqr_W": 0.1},
        {"rig": "nov2026", "fan_mode": "full", "cpu_key": "2000", "P_idle_W": 2.8, "iqr_W": 0.1},
        {"rig": "nov2026", "fan_mode": "full", "cpu_key": "1500", "P_idle_W": 2.5, "iqr_W": 0.1},
    ])
    load_mdl = mission.LoadModel({"E": np.array([1.0, 0.0, 0.0, 0.0]), "t": np.array([0.0, 0.0, 0.0, 0.0])}, {"E": 0.1, "t": 0.1}, {})
    return {
        "idle": idle_df,
        "load_model": load_mdl,
        "swap_model": load_mdl,
        "idle_model": mission.IdleModel({"2400": (0.1, 10.0), "2000": (0.1, 10.0), "1500": (0.1, 10.0)}, (0.1, 10.0), 0.1, {"2400": 5, "2000": 5, "1500": 5}),
        "offsets": None,
        "share": {"nov2026": 0.05},
        "r6_idle": None,
        "idle_describe": "synth",
        "swap_cells": [],
        "soak_model": soak_r8.SoakModel(1.02, 1.01),
    }


@pytest.fixture(scope="module")
def precomputed_fits():
    t = pd.read_csv(r7.OUT / "mode_a_configs_r7.csv")
    import r8models, r8seen
    npw = r8models.nested_power(t)
    slm = r8seen.slomo_blind(t, npw)
    loc = r8seen.nested_loco(t)
    return {"nested_p": npw, "slomo_df": slm, "nest_loco": loc}


@pytest.fixture
def env(tmp_path: Path, monkeypatch, precomputed_fits):
    t = pd.read_csv(r7.OUT / "mode_a_configs_r7.csv")
    lmt = pd.read_csv(r7.OUT / "lm_table.csv")
    extra_og = tmp_path / "extra_og"
    extra_og.mkdir()
    tmpl = (ANALYTICS / "lockbox7_opgraph" / "resnet152_224.csv").read_text()
    _mis_short = {
        "yolo11n.pt": "yolo11n",
        "torchvision:convnext_tiny": "convnextt",
        "torchvision:mobilenet_v3_large": "mbv3l",
        "torchvision:swin_t": "swint",
        "yolo11s.pt": "yolo11s",
    }
    og_models = {(c["model"], c["imgsz"]) for c in lockbox7.all_candidate_configs()}
    og_models |= {(_mis_short[m], sz) for _, _, m, _, sz in matrix_r8h.MISSIONS4}
    for m, s in og_models:
        if not (ANALYTICS / "lockbox7_opgraph" / f"{m}_{s}.csv").is_file() and not (ANALYTICS / "lockbox6_opgraph" / f"{m}_{s}.csv").is_file():
            (extra_og / f"{m}_{s}.csv").write_text(tmpl)
    og_dirs = (ANALYTICS / "lockbox7_opgraph", ANALYTICS / "lockbox6_opgraph", extra_og)
    monkeypatch.setenv("ANALYTICS_DATA", str(tmp_path / "data_root"))
    (tmp_path / "data_root").mkdir()
    monkeypatch.setattr(r8freeze, "check_clean_git", lambda repo_root=None: None)
    monkeypatch.setattr(runlog, "append", lambda rec, path=None: rec)

    proto = tmp_path / "PROTOCOL.md"
    proto.write_text("# Protocol\n")
    amend = tmp_path / "protocol_amendment.md"
    amend.write_text("\n## R8 Amendment\nDetails.\n")
    ex_csv = tmp_path / "exit_checks.csv"
    _make_exit_checks().to_csv(ex_csv, index=False)

    peak_df = pd.read_csv(r7.OUT / "peak_model.csv")
    if "n_cells" not in peak_df.columns:
        peak_df["n_cells"] = 20
    peak_csv = tmp_path / "peak_model_r8.csv"
    peak_df.to_csv(peak_csv, index=False)

    peri_csv = tmp_path / "peripheral_power.csv"
    _peripheral_df().to_csv(peri_csv, index=False)

    cal_p = tmp_path / "cal.json"
    cal_p.write_text(json.dumps({"scale": 1.0, "offset_ms": 0.0, "rel": 0.04}))
    lmcal_p = tmp_path / "lmcal.json"
    lmcal_p.write_text(json.dumps({
        "schema": lm.LM_CAL_SCHEMA,
        "modes": {
            "prefill": {"scale": 1.0, "offset_ms": 0.0, "rel": 0.05, "n": 20},
            "decode": {"scale": 1.0, "offset_ms": 0.0, "rel": 0.05, "n": 20},
        },
    }))

    t_img = tmp_path / "timing_images"
    for _, _, short, sz, mhz, q, _ in matrix_r8h.LOCKBOX7:
        _write_img_timing(t_img, short, sz, _norm_q(q), mhz, 20.0, EXACT_24H_UTC)

    t_mis = tmp_path / "timing_missions"
    for _, mhz, model, _, sz in matrix_r8h.MISSIONS4:
        short = _mis_short[model]
        _write_img_timing(t_mis, short, sz, "fp32", mhz, 350.0 if short == "yolo11s" else 15.0, EXACT_24H_UTC)

    man_dir = tmp_path / "manifests_r8"
    man_dir.mkdir()
    for g in matrix_r8h.GROUPS:
        (man_dir / f"{g}.jsonl").write_text(json.dumps({"group": g}) + "\n")

    def run(overrides: dict[str, str] | None = None, irrepro_clock: int | None = None, timing_utc: str | None = None, changes: str | None = None, out=None, subs=None, defaults=False):
        if overrides is not None:
            _make_exit_checks(overrides).to_csv(ex_csv, index=False)
        if irrepro_clock is not None:
            _peripheral_df(irrepro_clock=irrepro_clock).to_csv(peri_csv, index=False)
        if timing_utc is not None:
            for _, _, short, sz, mhz, q, _ in matrix_r8h.LOCKBOX7:
                _write_img_timing(t_img, short, sz, _norm_q(q), mhz, 20.0, timing_utc)
        changes_p = tmp_path / "r8_holdout2_changes.md"
        if changes is not None:
            changes_p.write_text(changes)
        return lockbox7.freeze(
            planned_start=PLANNED_START,
            out=out or (tmp_path / "frozen"),
            dry_run=True,
            seed=0,
            table=t,
            lm_table=lmt,
            exit_checks=ex_csv,
            peripheral=peri_csv,
            calibration=cal_p,
            lm_calibration=lmcal_p,
            amendment=amend,
            protocol_md=proto,
            manifests_dir=man_dir,
            changes_md=changes_p,
            timing_images=None if defaults else t_img,
            timing_missions=None if defaults else t_mis,
            timing_images_subs=None if defaults else subs,
            peak_model_path=peak_csv,
            composers=_composers(),
            op_graph_dirs=og_dirs,
            precomputed_fits=precomputed_fits,
            trained_classes=TRAINED,
        )

    run.tmp = tmp_path
    return run


def test_every_manifest_id_is_predicted_for_both_requests(env, tmp_path):
    """24 vision ids x 2 requests in lockbox7_predictions.csv; 5 M4* missions x 2 requests; refused/wide keep unrestricted predictions."""
    res = env(overrides={"P3-a": "not met", "P3-b": "not met", "S-soak": "not met"})
    pred = pd.read_csv(tmp_path / "frozen" / "lockbox7_predictions.csv")
    mpred = pd.read_csv(tmp_path / "frozen" / "mission4_predictions.csv")

    assert len(pred) == 24 * 2
    assert set(pred["request"]) == {"spec", "timed"}
    assert len(pred["id"].unique()) == 24

    totals = mpred[mpred["label"] == "TOTAL"]
    assert len(totals) == 5 * 2
    assert set(totals["profile"]) == {"M4A", "M4B", "M4C", "M4V", "M4L"}
    assert set(totals["request"]) == {"spec", "timed"}

    # Refused I01 spec still carries positive unrestricted prediction; T01 wide carries unrestricted prediction
    i01_spec = pred[(pred["id"] == "I01") & (pred["request"] == "spec")].iloc[0]
    assert i01_spec["tier"] == tiers.REFUSE
    assert float(i01_spec["pred_unrestricted"]) > 0.0
    assert pd.isna(i01_spec["pred"])

    t01_spec = pred[(pred["id"] == "T01") & (pred["request"] == "spec")].iloc[0]
    assert t01_spec["tier"] == tiers.WIDE
    assert float(t01_spec["pred_unrestricted"]) > 0.0
    assert float(t01_spec["pred"]) > 0.0


def test_roles(env, tmp_path):
    """gated iff tier is calibrated (timed) or blind-supported (spec); mission row gated iff complete and every peripheral unit reproducible."""
    res = env(irrepro_clock=1500, overrides={"S-soak": "not met"})
    pred = pd.read_csv(tmp_path / "frozen" / "lockbox7_predictions.csv")
    mpred = pd.read_csv(tmp_path / "frozen" / "mission4_predictions.csv")

    for r in pred.itertuples():
        expected = "gated" if ((r.request == "timed" and r.tier == tiers.CALIBRATED) or (r.request == "spec" and r.tier == tiers.BLIND)) else "exploratory"
        assert r.role == expected, (r.id, r.request, r.tier, r.role)

    # M4C runs at 1500 MHz (irrepro_clock=1500) -> exploratory even though timed tier is calibrated
    m4c = mpred[(mpred["profile"] == "M4C") & (mpred["label"] == "TOTAL")]
    assert (m4c["role"] == "exploratory").all()

    # M4L with S-soak not met -> tier wide, reason D3=B, role exploratory
    m4l = mpred[(mpred["profile"] == "M4L") & (mpred["label"] == "TOTAL")]
    assert (m4l["tier"] == tiers.WIDE).all()
    assert (m4l["role"] == "exploratory").all()
    assert (m4l["reason"] == "longer than 30 min (D3 = B)").all()


def test_p7_2_status_and_wording(env, tmp_path):
    """No frozen file under frozen/ contains 'sealed' or 'Ruling 82'."""
    env()
    for p in sorted((tmp_path / "frozen").rglob("*")):
        if p.is_file() and p.suffix in (".csv", ".json", ".md", ".txt"):
            text = p.read_text()
            assert "sealed" not in text.lower(), p.name
            assert "ruling 82" not in text.lower(), p.name


def test_exact_24h_allowed_and_23h59m_refused(env, tmp_path):
    """Timing exactly 24h00m before planned_start succeeds; 23h59m raises LockboxError."""
    res = env(timing_utc=EXACT_24H_UTC, out=tmp_path / "frozen_exact")
    assert len(res["pred"]) == 48

    with pytest.raises(lb.LockboxError, match="24 h"):
        env(timing_utc=YOUNG_UTC, out=tmp_path / "frozen_young")


def test_no_timing_change_note_allows_row_in_both_requests(env, tmp_path):
    """Task 9 ruling: missing timed record declared in r8_holdout2_changes.md still emits timed row treated as untimed."""
    (tmp_path / "timing_images" / "resnet152_224_fp32_2400.json").unlink()
    with pytest.raises(lb.LockboxError):
        env(changes=None)

    res = env(changes="no timing file for C01 - synthetic test skip\n")
    pred = res["pred"]
    assert len(pred) == 48
    c01_timed = pred[(pred["id"] == "C01") & (pred["request"] == "timed")].iloc[0]
    assert c01_timed["tier"] != tiers.CALIBRATED
    assert "no timing file for C01" in str(c01_timed["change"])


def test_resolve_composers_requires_catalogue():
    t = pd.DataFrame({"base_model": ["a"]})
    with pytest.raises(lb.LockboxError):
        lockbox7._resolve_composers(None, None, t, None, {"soak_enabled": False})
    with pytest.raises(lb.LockboxError):
        lockbox7._resolve_composers(pd.DataFrame(), None, t, None, {"soak_enabled": False})


def test_resolve_composers_missing_soak_enabled_raises_keyerror(monkeypatch):
    monkeypatch.setattr(r8freeze, "composers_r8", lambda cat, der, t, ok: {"idle": 1})
    monkeypatch.setattr(lockbox7.r8data, "r8_qc_primary", lambda cat, der: set())
    with pytest.raises(KeyError):
        lockbox7._resolve_composers(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), None, {})


def test_resolve_composers_uses_r8_builders_and_soak_file(monkeypatch, tmp_path):
    monkeypatch.setattr(r8freeze, "composers_r8", lambda cat, der, t, ok: {"idle": 1, "load_model": "fitted"})
    monkeypatch.setattr(lockbox7.r8data, "r8_qc_primary", lambda cat, der: set())
    monkeypatch.setattr(r8, "OUT", tmp_path)
    c = lockbox7._resolve_composers(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), None, {"soak_enabled": False})
    assert c["load_model"] == "fitted" and c["soak_model"] is None
    with pytest.raises(lb.LockboxError, match="soak_model.json"):
        lockbox7._resolve_composers(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), None, {"soak_enabled": True})
    (tmp_path / "soak_model.json").write_text(json.dumps(soak_r8.SoakModel(1.02, 1.01).state()))
    c = lockbox7._resolve_composers(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), None, {"soak_enabled": True})
    assert isinstance(c["soak_model"], soak_r8.SoakModel)


# ---------------------------------------------------------------- fix round 1, item E: substitutes, drops, disjointness

SUB_CHANGE = "- substitute C06: the primary cannot run in the harness; fallback yolov8m 512 px 2000 MHz.\n"


def test_substitute_uses_a_record_found_only_in_images_subs(env, tmp_path):
    subs = tmp_path / "images_subs"
    _write_img_timing(subs, "yolov8m", 512, "fp32", 2000, 31.0, EXACT_24H_UTC)
    (tmp_path / "timing_images" / "yolo11n-seg_640_fp32_2400.json").unlink()
    with pytest.raises(lb.LockboxError, match="no valid timing file"):           # without the substitute folder the record is missing
        env(changes=SUB_CHANGE, out=tmp_path / "f_nosubs")
    res = env(changes=SUB_CHANGE, subs=subs, out=tmp_path / "f_subs")
    c06 = res["pred"][(res["pred"]["id"] == "C06")]
    assert set(c06["model"]) == {"yolov8m"} and set(c06["imgsz"]) == {512} and set(c06["cpu_mhz"]) == {2000}
    timed = c06[c06["request"] == "timed"].iloc[0]
    assert timed["tier"] == tiers.CALIBRATED and timed["timing_mean_ms"] == pytest.approx(31.0)
    assert "substitute C06" in timed["change"]
    assert res["manifest"]["timing"]["images"]["subs_dir"] == str(subs)


def test_substitute_timing_younger_than_24h_is_refused(env, tmp_path):
    subs = tmp_path / "images_subs"
    _write_img_timing(subs, "yolov8m", 512, "fp32", 2000, 31.0, YOUNG_UTC)
    (tmp_path / "timing_images" / "yolo11n-seg_640_fp32_2400.json").unlink()
    with pytest.raises(lb.LockboxError, match="24 h"):
        env(changes=SUB_CHANGE, subs=subs)


def test_drop_removes_the_configuration_from_the_predictions(env, tmp_path):
    res = env(changes="drop C03 - cannot be run\n")
    pred = res["pred"]
    assert "C03" not in set(pred["id"]) and len(pred) == 23 * 2
    assert "C03" not in set(res["expected"]["id"])
    assert "C03" not in {c["id"] for c in res["manifest"]["configs"]}
    assert any("drop C03" in line for line in res["manifest"]["holdout_changes"]["lines"])


def test_check_disjoint_r8_refuses_an_lm_holdout_stem_in_the_training_set():
    t = pd.read_csv(r7.OUT / "mode_a_configs_r7.csv")
    lm_ok = [("H21", "llama-250m", "fp32", 256, 2400)]
    lockbox7.check_disjoint_r8(t, lockbox7.all_candidate_configs()[:0], lm_ok)
    with pytest.raises(lb.LockboxError, match="H99"):
        lockbox7.check_disjoint_r8(t, [], lm_ok + [("H99", "smollm2-135m", "fp32", 256, 2400)])
    lmt = pd.DataFrame({"model": ["llama-250m"], "base_model": ["llama-250m"]})
    with pytest.raises(lb.LockboxError, match="H21"):
        lockbox7.check_disjoint_r8(t, [], lm_ok, lm_table=lmt)


def test_default_timing_folders_include_images_subs(env, tmp_path):
    import shutil
    root = tmp_path / "data_root" / "r8" / "timing" / "r8_d1"
    shutil.copytree(tmp_path / "timing_images", root / "images")
    shutil.copytree(tmp_path / "timing_missions", root / "missions")
    (root / "images" / "yolo11n-seg_640_fp32_2400.json").unlink()
    _write_img_timing(root / "images_subs", "yolov8m", 512, "fp32", 2000, 31.0, EXACT_24H_UTC)
    res = env(changes=SUB_CHANGE, defaults=True, out=tmp_path / "f_default")
    c06 = res["pred"][(res["pred"]["id"] == "C06") & (res["pred"]["request"] == "timed")].iloc[0]
    assert c06["model"] == "yolov8m" and c06["timing_mean_ms"] == pytest.approx(31.0)
