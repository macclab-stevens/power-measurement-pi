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
import r8data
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
    monkeypatch.setattr(lockbox6, "_r6_idle", lambda manifest=None: pd.DataFrame())      # conftest hides the R6 bundle
    monkeypatch.setattr(r8freeze, "composers_r8", lambda cat, der, t, ok: {"idle": 1})
    monkeypatch.setattr(lockbox7.r8data, "r8_qc_primary", lambda cat, der: set())
    with pytest.raises(KeyError):
        lockbox7._resolve_composers(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), None, {})


def test_resolve_composers_uses_r8_builders_and_soak_file(monkeypatch, tmp_path):
    monkeypatch.setattr(lockbox6, "_r6_idle", lambda manifest=None: pd.DataFrame())      # conftest hides the R6 bundle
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


# ================================================================== Task 12: scoring (synthetic frozen outputs and synthetic measured cells)

import datetime as dt  # noqa: E402
import hashlib  # noqa: E402

import cli  # noqa: E402
import data  # noqa: E402
import derive  # noqa: E402
import lmhold  # noqa: E402
import lockbox4  # noqa: E402
import lockbox6  # noqa: E402
import lockbox_checks as checks  # noqa: E402
import r8score  # noqa: E402
import synth_holdout as sh  # noqa: E402

UTC = dt.timezone.utc
FIRST_CELL = dt.datetime(2026, 12, 12, 0, 0, 0, tzinfo=UTC)
FIRST_NS = int(FIRST_CELL.timestamp() * 1e9)
FROZEN_NS = FIRST_NS - 3600 * 10**9
IDLE = {"kind": "idle", "duration_s": 5}
CAMERA = {"kind": "camera", "fps": 15, "duration_s": 3, "fps_ok": True}
RADIO = {"kind": "radio", "mode": "tx", "duration_s": 3, "rate_ok": True, "wlan0_state": "up", "egress_dev": "wlan0", "bound_dev": "wlan0"}
M4A_SEGS = [("sync:start", 1.0, 5.0), ("mission:0:idle", 2.0, 4.0), ("mission:1:camera", 2.0, 5.0), ("mission:2:radio", 2.0, 6.0), ("sync:end", 1.0, 5.0)]
STAMP = {"started_utc": "2026-12-11T00:00:00+00:00"}


def _pred_rows7():
    """Frozen vision rows: C01 (resnet50) blind-supported / calibrated, C06 as substituted (yolov8m 512 2000), I01 refused (int8, no cell)."""
    base = dict(imgsz=224, cpu_mhz=2400, precision="fp32", seen_family=True, flagged=False, novelty=0.0, change="", latency_ms=10.0,
                lo=float("nan"), hi=float("nan"), pred=float("nan"), family="f", reason="")

    def row(i, model, quant, request, tier, role, pred, lo, hi, un, status="", **kw):
        return {**base, "id": i, "config_key": f"{model}|{quant}", "model": model, "quant": quant, "group": "core", "request": request, "tier": tier,
                "quote_tier": tier, "role": role, "pred": pred, "lo": lo, "hi": hi, "pred_unrestricted": un, "lo_unrestricted": 0.8 * un,
                "hi_unrestricted": 1.2 * un, "p7_2_status": status, **kw}
    return pd.DataFrame([
        row("C01", "resnet50", "fp32", "spec", "blind-supported", "gated", 110.0, 90.0, 130.0, 110.0),
        row("C01", "resnet50", "fp32", "timed", "calibrated", "gated", 104.0, 95.0, 113.0, 104.0, status="pending"),
        row("C06", "yolov8m", "fp32", "spec", "blind-supported", "gated", 180.0, 150.0, 210.0, 180.0, imgsz=512, cpu_mhz=2000,
            change="substitute C06 -> yolov8m@512"),
        row("C06", "yolov8m", "fp32", "timed", "calibrated", "gated", 205.0, 190.0, 220.0, 205.0, status="pending", imgsz=512, cpu_mhz=2000),
        row("I01", "shufv2x15", "int8-static", "spec", "refuse", "exploratory", float("nan"), float("nan"), float("nan"), 50.0, reason="int8 refused"),
        row("I01", "shufv2x15", "int8-static", "timed", "refuse", "exploratory", float("nan"), float("nan"), float("nan"), 50.0, reason="int8 refused")])


def _mpred7(profile="M4A", spec=("blind-supported", "gated", 30.0, 25.0, 35.0), timed=("calibrated", "gated", 30.0, 27.0, 33.0)):
    rows = []
    for request, (tier, role, e, lo, hi) in (("spec", spec), ("timed", timed)):
        common = {"request": request, "tier": tier, "quote_tier": tier, "group": "core", "role": role, "complete": True,
                  "p7_2_status": "pending" if (request == "timed" and tier == "calibrated") else "", "reason": ""}
        for i, (kind, ee) in enumerate((("idle", 8.0), ("camera", 10.0), ("radio", 12.0))):
            rows.append({"profile": profile, "i": i, "label": f"mission:{i}:{kind}", "kind": kind, "model": None, "imgsz": None, "E_J": ee, "lo_J": 0.9 * ee,
                         "hi_J": 1.1 * ee, "duration_s": 2.0, "Wh": np.nan, "board_J": np.nan, "flags": "", **common})
        rows.append({"profile": profile, "i": np.nan, "label": "TOTAL", "kind": "TOTAL", "model": None, "imgsz": None, "E_J": e, "lo_J": lo, "hi_J": hi,
                     "duration_s": 6.0, "Wh": e / 3600, "board_J": e, "flags": "", **common})
    return pd.DataFrame(rows)


def _score_world(tmp_path, monkeypatch, *, frozen_ns=FROZEN_NS, early_cell=False, extra_cells=None, tiers_ok=True):
    """A synthetic frozen folder with the lockbox-7 file names and manifest keys, synthetic cells under a tmp data root and the seams (`_bundle`,
    `recompute_tiers_r8`, the code pin) replaced; the scorer's own logic runs on the real catalogue / derive / QC / trace code."""
    root = tmp_path / "root"
    root.mkdir(parents=True)
    monkeypatch.setenv("ANALYTICS_DATA", str(root))
    t0 = FIRST_NS
    sh.image_cell(root, "lockbox7", "l7_c01", "resnet50", e_mJ=100.0, t0=(frozen_ns - 10**9) if early_cell else t0)
    sh.image_cell(root, "lockbox7", "l7_c06a", "yolov8m", imgsz=512, mhz=2000, e_mJ=200.0, t0=t0 + 10**9)
    sh.image_cell(root, "lockbox7", "l7_c06b", "yolov8m", imgsz=512, mhz=2000, e_mJ=210.0, repeat=2, t0=t0 + 2 * 10**9)
    sh.mission_cell(root, "mission4", "m4_a1", "M4A", [IDLE, CAMERA, RADIO], M4A_SEGS, t0=t0 + 3 * 10**9)
    for k, v in (extra_cells or {}).items():
        sh.image_cell(root, "lockbox7", k, **v)
    fz = tmp_path / "frozen"
    fz.mkdir(parents=True)
    pred, mp = _pred_rows7(), pd.concat([_mpred7(), _mpred7("M4L", spec=("wide", "exploratory", 100.0, 80.0, 120.0), timed=("wide", "exploratory", 100.0, 80.0, 120.0))])
    pred.to_csv(fz / lockbox7.FILES["pred"], index=False)
    mp.to_csv(fz / lockbox7.FILES["mission"], index=False)
    pp = pd.DataFrame([{"holdout": h, "id": i, "request": r, "tier": t, "role": "gated", "pred_peak_W": w}
                       for h, i, r, t, w in (("lockbox7", "C01", "spec", "blind-supported", 13.0), ("lockbox7", "C01", "timed", "calibrated", 11.0),
                                             ("mission4", "M4A", "spec", "blind-supported", 16.0), ("mission4", "M4A", "timed", "calibrated", 14.0))])
    pp.to_csv(fz / lockbox7.FILES["peaks"], index=False)
    pd.DataFrame({"id": ["C01"]}).to_csv(fz / lockbox7.FILES["expected"], index=False)
    rules = {"margin": 0.25, "llm_calibrated_enabled": True, "int8_cal_enabled": False}
    (fz / lockbox7.FILES["rules"]).write_text(json.dumps(rules))
    sha = lockbox7._sha
    man = {"schema": lockbox7.SCHEMA, "frozen_at_ns": frozen_ns, "margin": 0.25, "rules": rules, "code": {"commit": "abc123", "files": {}, "dependency_files": {}},
           "rules_json": {"sha256": sha(fz / lockbox7.FILES["rules"])}, "missions": {}, "latest_timing_utc": "2026-12-11T00:00:01+00:00",
           "timing": {"images": {"dir": str(tmp_path / "ti"), "files": {"resnet50|224|fp32|2400": {"started_utc": "2026-12-11T00:00:00+00:00"},
                                                                         "yolov8m|512|fp32|2000": {"started_utc": "2026-12-11T00:00:01+00:00"}}},
                      "missions": {"dir": str(tmp_path / "tm"), "files": {"yolo11n|640|fp32|2400": {"started_utc": "2026-12-10T00:00:00+00:00"}}}},
           "predictions": {k: {"sha256": sha(fz / lockbox7.FILES[k])} for k in ("pred", "mission", "peaks", "expected")}}
    (fz / lockbox7.FILES["manifest"]).write_text(json.dumps(man))
    monkeypatch.setattr(lockbox7, "_bundle", lambda m: {"rules": rules})
    cfg = {(r.id, r.request): r.tier for r in pred.itertuples()}
    mis = {(n, r): t for n, r, t in (("M4A", "spec", "blind-supported"), ("M4A", "timed", "calibrated"), ("M4L", "spec", "wide"), ("M4L", "timed", "wide"))}
    if not tiers_ok:
        cfg[("C06", "spec")] = "wide"
    monkeypatch.setattr(lockbox7, "recompute_tiers_r8", lambda *a, **k: (cfg, mis))
    monkeypatch.setattr(checks, "check_code", lambda pin, allow: {"changed_files": [], "relation": "same", "config_changed": False, "commit": "x"})
    monkeypatch.setattr(runlog, "append", lambda rec, *a, **k: None)
    monkeypatch.setattr(lockbox7, "EXCLUSIONS", tmp_path / "none.json")
    return fz, tmp_path / "out"


def test_score_refuses_before_the_freeze_and_when_outputs_exist(tmp_path, monkeypatch):
    monkeypatch.setenv("ANALYTICS_DATA", str(tmp_path / "root"))
    with pytest.raises(lb.LockboxError, match="freeze lockbox 7 first"):
        lockbox7.score(7, frozen=tmp_path / "nope", out=tmp_path / "out")
    fz, out = _score_world(tmp_path / "w", monkeypatch)
    lockbox7.score(7, frozen=fz, out=out)
    with pytest.raises(lb.LockboxError, match="scored once"):
        lockbox7.score(7, frozen=fz, out=out)
    fz, out = _score_world(tmp_path / "x", monkeypatch)
    with open(fz / lockbox7.FILES["pred"], "a") as fh:
        fh.write("\n")
    with pytest.raises(lb.LockboxError, match="changed since the freeze"):
        lockbox7.score(7, frozen=fz, out=out)


def test_score_refuses_a_cell_started_before_the_freeze_manifest_time(tmp_path, monkeypatch):
    fz, out = _score_world(tmp_path, monkeypatch, early_cell=True)
    with pytest.raises(lb.LockboxError, match=r"started before the freeze.*l7_c01"):
        lockbox7.score(7, frozen=fz, out=out)
    assert not out.exists()
    # 1 s after the freeze is fine
    fz, out = _score_world(tmp_path / "ok", monkeypatch, frozen_ns=FIRST_NS - 10**9)
    assert lockbox7.score(7, frozen=fz, out=out)["label"].startswith("confirmatory")


def test_score_aborts_on_a_refusal_correctness_difference_and_writes_nothing(tmp_path, monkeypatch):
    fz, out = _score_world(tmp_path, monkeypatch, tiers_ok=False)
    with pytest.raises(lb.LockboxError, match="refusal correctness"):
        lockbox7.score(7, frozen=fz, out=out)
    assert not out.exists()


def test_frames_have_the_r7_columns_and_the_r8_holdout_names(tmp_path, monkeypatch):
    fz, out = _score_world(tmp_path, monkeypatch)
    res = lockbox7.score(7, frozen=fz, out=out)
    assert list(res["energy"].columns) == lockbox6.ENERGY_COLS
    assert list(res["missions"].columns) == lockbox6.MISSION_FRAME_COLS
    assert list(res["peaks"].columns) == lockbox6.PEAK_FRAME_COLS
    assert set(res["energy"]["holdout"]) == {"lockbox7"} and set(res["missions"]["holdout"]) == {"mission4"}
    assert set(res["peaks"]["holdout"]) == {"lockbox7", "mission4"}
    for n in ("energy", "missions", "peaks", "refusals", "exploratory"):
        assert (out / f"lockbox7_{n}.csv").is_file()
    for n in ("mission4_phase_scores.csv", "lockbox7_score_meta.json", "lockbox7.md"):
        assert (out / n).is_file()
    assert list(pd.read_csv(out / "lockbox7_energy.csv").columns) == lockbox6.ENERGY_COLS


def test_score_uses_the_substituted_configuration_cells(tmp_path, monkeypatch):
    """C06 was substituted (yolov8m 512 px 2000 MHz): its truth is the mean of the two yolov8m cells, scored against the frozen row."""
    fz, out = _score_world(tmp_path, monkeypatch)
    e = lockbox7.score(7, frozen=fz, out=out)["energy"].set_index(["id", "request"])
    assert e.loc[("C06", "spec"), "truth"] == pytest.approx(205.0) and e.loc[("C06", "spec"), "n_cells"] == 2
    assert e.loc[("C06", "spec"), "ape"] == pytest.approx(25 / 205) and bool(e.loc[("C06", "timed"), "covered"])
    assert e.loc[("C01", "spec"), "ape"] == pytest.approx(0.1) and e.loc[("C01", "spec"), "role"] == "gated"
    i = e.loc[("I01", "spec")]
    assert i["n_cells"] == 0 and np.isnan(i["ape"]) and i["tier"] == "refuse"
    # a cell of a configuration the freeze never predicted is an error, not a silent drop
    fz, out = _score_world(tmp_path / "x", monkeypatch, extra_cells={"l7_zzz": dict(model="vgg11", e_mJ=50.0, repeat=3, t0=FIRST_NS + 5 * 10**9)})
    with pytest.raises(lb.LockboxError, match="no frozen configuration"):
        lockbox7.score(7, frozen=fz, out=out)


def test_score_labels_p7_2_per_timed_row(tmp_path, monkeypatch):
    fz, out = _score_world(tmp_path, monkeypatch)
    res = lockbox7.score(7, frozen=fz, out=out)
    e = res["energy"].set_index(["id", "request"])
    assert e.loc[("C01", "timed"), "p7_2_status"] == "met"            # record exactly 24 h before the first cell
    assert e.loc[("C06", "timed"), "p7_2_status"] == "not met"        # 23 h 59 min 59 s
    assert e.loc[("C01", "spec"), "p7_2_status"] == "not applicable" and e.loc[("I01", "timed"), "p7_2_status"] == "not applicable"
    m = res["missions"].set_index(["mission", "request"])
    assert m.loc[("M4A", "timed"), "p7_2_status"] == "met" and m.loc[("M4A", "spec"), "p7_2_status"] == "not applicable"
    pk = res["peaks"].set_index(["id", "request"])
    assert pk.loc[("C01", "timed"), "p7_2_status"] == "met" and pk.loc[("M4A", "spec"), "p7_2_status"] == "not applicable"
    assert pk.loc[("C01", "timed"), "covered"] == False  # noqa: E712  (measured 12 W > 11 W)


def test_p7_2_label():
    first = dt.datetime(2026, 12, 12, 0, 0, tzinfo=UTC)
    assert r8score.p7_2_label("2026-12-11T00:01:00+00:00", first) == "not met"        # 23 h 59 min
    assert r8score.p7_2_label("2026-12-11T00:00:00+00:00", first) == "met"            # 24 h 00 min
    assert r8score.p7_2_label("2026-12-11T00:00:00+00:00", int(first.timestamp() * 1e9)) == "met"      # the first cell as ns
    assert r8score.p7_2_label("2026-12-11T00:00:01+00:00", first) == "not met"
    assert r8score.NOT_APPLICABLE == "not applicable"


def test_report_header_says_measured_after_the_freeze(tmp_path, monkeypatch):
    fz, out = _score_world(tmp_path, monkeypatch)
    lockbox7.score(7, frozen=fz, out=out)
    text = (out / "lockbox7.md").read_text()
    assert text.startswith(r8.header_line() + "\n")
    assert "measured after the freeze (tag r8-frozen" in text
    for bad in ("sealed", "Ruling 82", "measured before the freeze"):
        assert bad.lower() not in text.lower(), bad
    fz, out = _score_world(tmp_path / "x", monkeypatch)
    monkeypatch.setattr(checks, "check_code", lambda pin, allow: {"changed_files": ["analytics/x.py"], "relation": "same", "config_changed": False, "commit": "x"})
    res = lockbox7.score(7, allow_code_change=True, frozen=fz, out=out)
    assert res["label"].startswith("EXPLORATORY") and (out / "lockbox7.md").read_text().startswith(r8.header_line("exploratory") + "\n")
    assert json.loads((out / "lockbox7_score_meta.json").read_text())["exploratory"] is True


def test_score_honours_exclusions(tmp_path, monkeypatch):
    fz, out = _score_world(tmp_path, monkeypatch)
    ex = tmp_path / "ex.json"
    ex.write_text(json.dumps({"cells": {"l7_c06b": {"reason": "ssh login"}}}))
    monkeypatch.setattr(lockbox7, "EXCLUSIONS", ex)
    e = lockbox7.score(7, frozen=fz, out=out)["energy"].set_index(["id", "request"])
    assert e.loc[("C06", "spec"), "truth"] == pytest.approx(200.0) and "l7_c06b" in (out / "lockbox7.md").read_text()


def _ex_file(tmp_path, cells):
    ex = tmp_path / "ex.json"
    ex.write_text(json.dumps({"cells": cells}))
    return ex


def test_score_meta_says_absent_when_there_is_no_exclusions_file(tmp_path, monkeypatch):
    fz, out = _score_world(tmp_path, monkeypatch)
    lockbox7.score(7, frozen=fz, out=out)
    meta = json.loads((out / "lockbox7_score_meta.json").read_text())
    assert meta["exclusions"] == {"sha256": "absent", "excluded": {}}
    assert "Exclusions file sha256: absent" in (out / "lockbox7.md").read_text()


def test_score_records_the_exclusions_file_sha_and_ids_in_meta_and_report(tmp_path, monkeypatch):
    import hashlib
    fz, out = _score_world(tmp_path, monkeypatch)
    ex = _ex_file(tmp_path, {"l7_c06b": {"reason": "ssh login"}})
    monkeypatch.setattr(lockbox7, "EXCLUSIONS", ex)
    lockbox7.score(7, frozen=fz, out=out)
    sha = hashlib.sha256(ex.read_bytes()).hexdigest()
    meta = json.loads((out / "lockbox7_score_meta.json").read_text())
    assert meta["exclusions"] == {"sha256": sha, "excluded": {"l7_c06b": "ssh login"}}
    text = (out / "lockbox7.md").read_text()
    assert sha in text and "l7_c06b (ssh login)" in text


@pytest.mark.parametrize("entry", [{}, {"reason": ""}, {"reason": "   "}, None])
def test_score_refuses_an_exclusion_without_a_reason(tmp_path, monkeypatch, entry):
    fz, out = _score_world(tmp_path, monkeypatch)
    monkeypatch.setattr(lockbox7, "EXCLUSIONS", _ex_file(tmp_path, {"l7_c06b": entry}))
    with pytest.raises(lb.LockboxError, match="reason"):
        lockbox7.score(7, frozen=fz, out=out)
    assert not out.exists()


def test_score_refuses_an_exclusion_naming_an_unknown_cell(tmp_path, monkeypatch):
    fz, out = _score_world(tmp_path, monkeypatch)
    monkeypatch.setattr(lockbox7, "EXCLUSIONS", _ex_file(tmp_path, {"l7_nope": {"reason": "typo"}}))
    with pytest.raises(lb.LockboxError, match="l7_nope"):
        lockbox7.score(7, frozen=fz, out=out)
    assert not out.exists()


def test_score_cli(tmp_path, monkeypatch, capsys):
    fz, out = _score_world(tmp_path, monkeypatch)
    monkeypatch.setattr(lockbox7, "OUT", fz)
    monkeypatch.setattr(lockbox7, "SCORE_OUT", out)
    assert lockbox7.main(["score"]) == 0 and "confirmatory" in capsys.readouterr().out
    assert lockbox7.main(["score"]) == 1 and "scored once" in capsys.readouterr().err


def _handmade(**kw):
    """energy / missions / peaks frames with the columns the gates read (the R7 frame schema, R8 holdout names)."""
    en, ms, pk = [], [], []
    for i, ape in enumerate(kw.get("cal", ())):
        en.append({"holdout": "lockbox7", "id": f"K{i}", "group": "core", "request": "timed", "tier": "calibrated", "role": "gated", "ape": ape, "p7_2_status": "met"})
    for i, ape in enumerate(kw.get("blind", ())):
        en.append({"holdout": "lockbox7", "id": f"B{i}", "group": "core", "request": "spec", "tier": "blind-supported", "role": "gated", "ape": ape, "p7_2_status": "not applicable"})
    for i, (cov, hw) in enumerate(kw.get("llm_band", ())):
        ms.append({"holdout": "lmgen2", "mission": f"G{i}", "cell_id": f"g{i}", "group": "llm", "request": "spec", "tier": "blind-supported", "role": "gated",
                   "covered": cov, "half_width_rel": hw, "p7_2_status": "not applicable"})
    for i, cov in enumerate(kw.get("mission_cov", ())):
        ms.append({"holdout": "mission4", "mission": "M4A", "cell_id": f"m{i}", "group": "core", "request": "spec", "tier": "blind-supported", "role": "gated",
                   "covered": cov, "half_width_rel": 0.05, "p7_2_status": "not applicable"})
    for i, cov in enumerate(kw.get("peak_cov", ())):
        pk.append({"holdout": "lockbox7", "id": f"P{i}", "cell_id": f"p{i}", "group": "core", "request": "spec", "tier": "blind-supported", "role": "gated",
                   "covered": cov, "p7_2_status": "not applicable"})
    return {"energy": pd.DataFrame(en), "missions": pd.DataFrame(ms), "peaks": pd.DataFrame(pk), "scored": {"lockbox7", "lmhold2"}, "llm_calibrated_enabled": True,
            "frozen_m": 0.25}


def _flags(fr):
    return tiers.split_flags(fr, 0.25, 0.25, holdout_sets=("lockbox7", "lmhold2"))


def _gate_of(fl, flag, gate):
    return next(g for g in fl[flag]["gates"] if g["gate"] == gate)


def test_gates_on_a_handmade_frame_set():
    assert _gate_of(_flags(_handmade(cal=[0.10, 0.11, 0.12])), "BATTERY_READY_CALIBRATED", "G-cal")["passed"]            # worst 12 % <= 12.5 %
    assert not _gate_of(_flags(_handmade(cal=[0.10, 0.11, 0.12, 0.13])), "BATTERY_READY_CALIBRATED", "G-cal")["passed"]
    assert "not evaluable" in _gate_of(_flags(_handmade(cal=[0.10, 0.11])), "BATTERY_READY_CALIBRATED", "G-cal")["value"]
    assert _gate_of(_flags(_handmade(blind=[0.1] * 9 + [0.249])), "BATTERY_READY_CORE", "G-blind")["passed"]
    assert not _gate_of(_flags(_handmade(blind=[0.1] * 9 + [0.251])), "BATTERY_READY_CORE", "G-blind")["passed"]
    assert _gate_of(_flags(_handmade(mission_cov=[True] * 4 + [False])), "BATTERY_READY_CORE", "G-band")["passed"]                # 4/5
    assert not _gate_of(_flags(_handmade(mission_cov=[True] * 3 + [False] * 2)), "BATTERY_READY_CORE", "G-band")["passed"]       # 3/5
    assert _gate_of(_flags(_handmade(peak_cov=[True] * 9 + [False])), "BATTERY_READY_CORE", "G-peak")["passed"]                   # 0.90
    assert not _gate_of(_flags(_handmade(peak_cov=[True] * 899 + [False] * 101)), "BATTERY_READY_CORE", "G-peak")["passed"]       # 0.899
    llm = _flags(_handmade(llm_band=[(True, 0.09)] * 3))
    g = _gate_of(llm, "BATTERY_READY_LLM", "G-band")
    assert not g["passed"] and "median half-width 9.0 %" in g["value"]                                                          # limit 0.25 / 3 = 8.33 %
    assert _gate_of(_flags(_handmade(llm_band=[(True, 0.0833)] * 3)), "BATTERY_READY_LLM", "G-band")["passed"]


def _write_frames(d: Path, prefix: str, fr: dict, meta=True):
    for k in ("energy", "missions", "peaks"):
        df = fr[k]
        df.to_csv(d / f"{prefix}_{k}.csv", index=False)
    if meta:
        (d / f"{prefix}_score_meta.json").write_text(json.dumps({"exploratory": False, "label": "confirmatory"}))


def test_battery_ready_r8_cli(tmp_path, capsys):
    fr = _handmade(cal=[0.1] * 3, blind=[0.1] * 4, mission_cov=[True] * 4, peak_cov=[True] * 10)
    en = fr["energy"]
    _write_frames(tmp_path, "lockbox7", {"energy": en, "missions": fr["missions"][fr["missions"]["holdout"] == "mission4"], "peaks": fr["peaks"]})
    llm_en = pd.DataFrame([{"holdout": "lmhold2", "id": f"H{i}", "group": "llm", "request": "spec", "tier": "blind-supported", "role": "gated", "ape": 0.1,
                            "p7_2_status": "not applicable"} for i in range(3)])
    llm_ms = pd.DataFrame([{"holdout": "lmgen2", "mission": f"G{i}", "cell_id": f"g{i}", "group": "llm", "request": "spec", "tier": "blind-supported",
                            "role": "gated", "covered": True, "half_width_rel": 0.09, "p7_2_status": "not applicable"} for i in range(3)])
    llm_pk = pd.DataFrame([{"holdout": "lmhold2", "id": f"H{i}", "cell_id": f"c{i}", "group": "llm", "request": "spec", "tier": "blind-supported",
                            "role": "gated", "covered": True, "p7_2_status": "not applicable"} for i in range(3)])
    _write_frames(tmp_path, "lmhold2", {"energy": llm_en, "missions": llm_ms, "peaks": llm_pk})
    assert cli.main(["battery-ready", "--round", "r8", "--scores", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    flags = [ln for ln in out.splitlines() if ln.startswith("BATTERY_READY_")]
    assert [f.split(":")[0] for f in flags] == ["BATTERY_READY_CALIBRATED", "BATTERY_READY_CORE", "BATTERY_READY_VIT", "BATTERY_READY_LLM"]
    assert "median half-width 9.0 %" in out and "BATTERY_READY_LLM: false" in out and "BATTERY_READY_CORE: true" in out
    empty = tmp_path / "empty"
    empty.mkdir()
    assert cli.main(["battery-ready", "--round", "r8", "--scores", str(empty)]) == 0
    assert capsys.readouterr().out.strip() == tiers.NOT_SCORED


def test_battery_ready_r6_and_r7_unchanged(capsys):
    assert cli.main(["battery-ready", "--round", "r7", "--scores", str(r7.OUT / "rerun")]) == 0
    assert capsys.readouterr().out == (r7.OUT / "rerun" / "battery_ready.txt").read_text()
    assert cli.main(["battery-ready", "--round", "r6"]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == "BATTERY_READY: false (failed: G1, G2, G4)"


def test_the_frozen_tiers_recompute_to_themselves_on_a_real_dry_run_freeze(env, tmp_path):
    """The scorer's refusal-correctness recompute equals the freeze's own tiers: freeze (dry run), then `recompute_tiers_r8` on the written files."""
    res = env()
    frozen = tmp_path / "frozen"
    man = json.loads((frozen / lockbox7.FILES["manifest"]).read_text())
    pred, mpred = pd.read_csv(frozen / lockbox7.FILES["pred"]), pd.read_csv(frozen / lockbox7.FILES["mission"])
    bundle = r8freeze.load_bundle_r8(frozen / lockbox7.FILES["manifest"])
    cfg, mis = lockbox7.recompute_tiers_r8(bundle, man, pred, mpred)
    assert cfg == {(r.id, r.request): r.tier for r in pred.itertuples()}
    assert mis == {(r.profile, r.request): r.tier for r in mpred.drop_duplicates(["profile", "request"]).itertuples()}


def test_shared_exclusions_file_applies_each_entry_to_its_own_scorer_only(tmp_path):
    """One host/r8_exclusions.json serves both scorers: a holdout-2 id of the other scorer is accepted and not applied; a non-holdout id refuses."""
    import r8score
    cat = pd.DataFrame({"cell_id": ["l7_a", "m4_b", "lm2_c", "r8a_d"], "source": ["lockbox7", "mission4", "lmhold2", "r8a"]})
    ex = _ex_file(tmp_path, {"l7_a": {"reason": "ssh login"}, "lm2_c": {"reason": "under-voltage"}})
    vis_map, vis_rec = r8score.load_exclusions_checked(ex, cat, ("lockbox7", "mission4"))
    lm_map, lm_rec = r8score.load_exclusions_checked(ex, cat, ("lmhold2",))
    assert set(vis_map) == {"l7_a"} and vis_rec["excluded"] == {"l7_a": "ssh login"}
    assert set(lm_map) == {"lm2_c"} and lm_rec["excluded"] == {"lm2_c": "under-voltage"}
    assert vis_rec["sha256"] == lm_rec["sha256"] != "absent"
    with pytest.raises(lb.LockboxError, match="r8a_d"):
        r8score.load_exclusions_checked(_ex_file(tmp_path, {"r8a_d": {"reason": "x"}}), cat, ("lockbox7", "mission4"))


def test_every_holdout2_vision_request_has_a_static_op_graph():
    """The freeze refuses a holdout-2 (model, imgsz) with no op graph (lockbox6.check_op_graphs), so every lockbox-7 candidate, substitute and
    mission-4 model phase needs one in r8freeze.DEFAULT_OP_GRAPH_DIRS. swinv2t 224 was measured in lockbox 5 but never op-profiled."""
    import json, types, mission, r7freeze, r8freeze, settings
    h = lockbox7.host()
    want = {(c["model"], int(c["imgsz"])) for c in lockbox7.all_candidate_configs()}
    for name, mhz, _, _, _ in h.MISSIONS4:
        prof = mission.expand_profile(json.loads((settings.HERE.parent / "host" / "missions" / f"{name}.json").read_text()), mhz, "full",
                                      r7freeze.RIG, "swap")
        want |= {(ph["model"], int(ph["imgsz"])) for ph in mission.expand_repeats(prof["phases"]) if ph["kind"] in mission.MODEL_KINDS}
    assert ("swinv2t", 224) in want
    found = lockbox6.check_op_graphs(types.SimpleNamespace(op_graph_dirs=r8freeze.DEFAULT_OP_GRAPH_DIRS), want)
    assert set(found) == want


def test_score_refuses_an_excluded_cell_that_started_before_the_freeze(tmp_path, monkeypatch):
    """Freeze-before-measure covers every holdout-2 cell, excluded ones too (pre-freeze review B, minor 2)."""
    fz, out = _score_world(tmp_path, monkeypatch, early_cell=True)
    monkeypatch.setattr(lockbox7, "EXCLUSIONS", _ex_file(tmp_path, {"l7_c01": {"reason": "excluded, but measured early"}}))
    with pytest.raises(lb.LockboxError, match=r"started before the freeze.*l7_c01"):
        lockbox7.score(7, frozen=fz, out=out)
    assert not out.exists()


def test_the_frozen_tiers_recompute_with_a_substitute_timed_from_images_subs(env, tmp_path):
    """Pre-freeze review A, C1: the scorer's recompute loads the substitutes' timing folder the freeze recorded, so a substitute timed from
    images_subs (C06) does not abort the one-shot score with "timing files changed since the freeze"."""
    subs = tmp_path / "images_subs"
    _write_img_timing(subs, "yolov8m", 512, "fp32", 2000, 31.0, EXACT_24H_UTC)
    (tmp_path / "timing_images" / "yolo11n-seg_640_fp32_2400.json").unlink()
    frozen = tmp_path / "f_subs"
    env(changes=SUB_CHANGE, subs=subs, out=frozen)
    man = json.loads((frozen / lockbox7.FILES["manifest"]).read_text())
    pred, mpred = pd.read_csv(frozen / lockbox7.FILES["pred"]), pd.read_csv(frozen / lockbox7.FILES["mission"])
    bundle = r8freeze.load_bundle_r8(frozen / lockbox7.FILES["manifest"])
    cfg, mis = lockbox7.recompute_tiers_r8(bundle, man, pred, mpred)
    assert cfg[("C06", "timed")] == tiers.CALIBRATED
    assert cfg == {(r.id, r.request): r.tier for r in pred.itertuples()}
    assert mis == {(r.profile, r.request): r.tier for r in mpred.drop_duplicates(["profile", "request"]).itertuples()}


def test_energy_truth_is_matched_per_clock():
    """Pre-freeze review A, I1: one (model, imgsz, quant) at two clocks (lockbox-7 T01 / T02, T04 / T05) has two truths; R7's lockbox6.image_truth
    pools them, so lockbox 7 scores through clock-keyed wrappers."""
    pred = pd.DataFrame([{"id": i, "config_key": f"k{i}", "model": "swinv2b", "imgsz": 224, "quant": "", "cpu_mhz": mhz, "family": "swin", "seen_family": True,
                          "group": "vit", "request": "timed", "tier": "wide", "quote_tier": "wide", "role": "exploratory", "pred": 8000.0, "lo": 6000.0,
                          "hi": 10000.0, "reason": "", "p7_2_status": "", "pred_unrestricted": 8000.0, "lo_unrestricted": 7000.0, "hi_unrestricted": 9000.0}
                         for i, mhz in (("T01", 2400), ("T02", 1500))])
    truth = pd.DataFrame([{"base_model": "swinv2b", "imgsz": 224, "quant": "", "cpu_mhz": 2400, "config_key": "a", "n_cells": 2, "cell_ids": "a;b",
                           "energy_mJ": 7000.0, "latency_ms": 1.0, "mean_P_W": 7.0},
                          {"base_model": "swinv2b", "imgsz": 224, "quant": "", "cpu_mhz": 1500, "config_key": "b", "n_cells": 1, "cell_ids": "c",
                           "energy_mJ": 9000.0, "latency_ms": 2.0, "mean_P_W": 4.5}])
    e = lockbox7.energy_frame_r8(pred, truth)
    assert list(e["id"]) == ["T01", "T02"] and list(e.columns) == lockbox6.ENERGY_COLS
    assert list(e["truth"]) == [7000.0, 9000.0] and list(e["n_cells"]) == [2, 1]


def test_image_truth_r8_splits_cells_by_clock(monkeypatch):
    seen = []

    def fake(cells, der, qc_df):
        seen.append(sorted(cells["cell_id"]))
        return pd.DataFrame([{"base_model": "m", "imgsz": 224, "quant": "", "config_key": "k", "n_cells": len(cells), "cell_ids": ";".join(cells["cell_id"]),
                              "energy_mJ": 1.0, "latency_ms": 1.0, "mean_P_W": 1.0}])
    monkeypatch.setattr(lockbox6, "image_truth", fake)
    cells = pd.DataFrame({"cell_id": ["a", "b", "c"], "cpu_mhz": [2400, 1500, 2400]})
    t = lockbox7.image_truth_r8(cells, None, None)
    assert sorted(map(tuple, t[["cpu_mhz", "n_cells"]].itertuples(index=False))) == [(1500, 1), (2400, 2)]
    assert sorted(seen) == [["a", "c"], ["b"]]


def test_catalogue_composers_carry_the_r6_idle_for_the_wifi_association_delta(monkeypatch):
    """Pre-freeze review A, M1: R7's P7-5 adds the Wi-Fi association delta, defined against the R6 frozen idle (lockbox6._r6_idle); the R8 bundle
    built from the catalogue must carry it, or every Wi-Fi mission is priced without the delta."""
    sentinel = pd.DataFrame({"cpu_mhz": [2400], "P_W": [2.0]})
    monkeypatch.setattr(r8freeze, "composers_r8", lambda cat, der, t, ok: {"idle": None})
    monkeypatch.setattr(r8data, "r8_qc_primary", lambda cat, der: set())
    monkeypatch.setattr(lockbox6, "_r6_idle", lambda manifest=None: sentinel)
    comp = lockbox7._resolve_composers(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), None, {"soak_enabled": False})
    assert comp["r6_idle"] is sentinel
