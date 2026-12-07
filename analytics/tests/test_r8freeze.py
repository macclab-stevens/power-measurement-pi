"""TDD tests for R8 frozen bundle, predictors, mission composer, and freeze refusals."""

from __future__ import annotations

import json
import math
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

import calibrated
import lm
import lm_r8
import lockbox as lb
import matrix_r8h
import mission
import peaks_r8
import r7
import r8
import r8freeze
import runlog
import soak_r8
import tiers

TRAINED = frozenset({"conv_kxk", "conv_1x1", "matmul", "norm", "act", "pool", "elementwise", "memory"})
PLANNED_START = "2026-12-11T21:00:00+00:00"
VALID_TIMING_UTC = "2026-12-10T20:00:00+00:00"  # 25 h before planned_start

ALL_MET_RULES = {
    "schema": r8.RULES_SCHEMA,
    "statuses": {c: "met" for c in r8.CRITERIA},
    "int8_cal_enabled": True,
    "int8_blind_enabled": False,
    "vit_supported": True,
    "llm_blind_candidate": True,
    "llm_calibrated_enabled": True,
    "fp16_enabled": False,
    "seen_band": "conformal",
    "peak_q": 0.975,
    "soak_enabled": True,
    "train_precisions": ["fp32"],
    "capped_families": [],
    "margin": 0.25,
}


def _make_exit_checks(overrides: dict[str, str] | None = None) -> pd.DataFrame:
    ov = dict(overrides or {})
    return pd.DataFrame([
        {
            "criterion_id": cid,
            "group": "",
            "value_pct": 0.0,
            "bound_pct": r8.BOUNDS[cid],
            "status": ov.get(cid, "met"),
            "n": 10,
            "rule": "",
        }
        for cid in r8.CRITERIA
    ])


def _write_img_timing(d: Path, model: str, imgsz: int, quant: str, mhz: int, mean_ms: float, started_utc: str) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{model}_{imgsz}_{quant}_{mhz}.json"
    p.write_text(json.dumps({
        "schema": "r7-timing-1",
        "task": "image",
        "model": f"torchvision:{model}" if ":" not in model else model,
        "imgsz": int(imgsz),
        "quant": quant,
        "threads": 4,
        "batch": 1,
        "cpu_mhz_requested": int(mhz),
        "arm_mhz_max": int(mhz),
        "refused": False,
        "latency_ms_per_image": {"mean": float(mean_ms), "median": float(mean_ms), "n": 5},
        "started_utc": started_utc,
    }))
    return p


def _write_lm_timing(d: Path, stem: str, quant: str, seq: int, mhz: int, started_utc: str) -> None:
    d.mkdir(parents=True, exist_ok=True)
    for mode, mean_ms in (("prefill", 5.0 * seq), ("decode", 40.0)):
        (d / f"{stem}_{quant}_s{seq}_cpu{mhz}_{mode}_t4_b1.json").write_text(json.dumps({
            "schema": "r7-timing-1",
            "model": f"hf-config:{stem}",
            "task": "lm",
            "mode": mode,
            "seq": int(seq),
            "gen": 32,
            "quant": quant,
            "threads": 4,
            "batch": 1,
            "cpu_mhz_requested": int(mhz),
            "arm_mhz_max": int(mhz),
            "refused": False,
            "latency_ms_per_frame": {"mean": mean_ms, "n": 5},
            "started_utc": started_utc,
        }))


def _full_peripheral_df() -> pd.DataFrame:
    rows = []
    for mhz in (1500, 2000, 2400):
        rows.append({"kind": "camera", "fps": 5, "mode": np.nan, "mbps": np.nan, "cpu_mhz": mhz, "P_W": 0.8, "lo_W": 0.75, "hi_W": 0.85, "reproducible": True})
        rows.append({"kind": "radio", "fps": np.nan, "mode": "tx", "mbps": 5, "cpu_mhz": mhz, "P_W": 1.2, "lo_W": 1.15, "hi_W": 1.25, "reproducible": True})
        rows.append({"kind": "radio", "fps": np.nan, "mode": "idle", "mbps": 0, "cpu_mhz": mhz, "P_W": 0.3, "lo_W": 0.28, "hi_W": 0.32, "reproducible": True})
    return pd.DataFrame(rows)


def _norm_quant(q: str) -> str:
    return {"": "fp32", "int8s": "int8-static", "int8d": "int8-dynamic"}.get(q, q or "fp32")


def _minimal_bundle(ctx: r8freeze.R8Ctx, rules: dict, peripheral_df: pd.DataFrame, soak_model: soak_r8.SoakModel | None) -> dict:
    idle_df = pd.DataFrame([
        {"rig": "nov2026", "fan_mode": "full", "cpu_key": "2400", "P_idle_W": 3.0, "iqr_W": 0.1},
        {"rig": "nov2026", "fan_mode": "full", "cpu_key": "2000", "P_idle_W": 2.8, "iqr_W": 0.1},
        {"rig": "nov2026", "fan_mode": "full", "cpu_key": "1500", "P_idle_W": 2.5, "iqr_W": 0.1},
    ])
    load_mdl = mission.LoadModel({"E": np.array([1.0, 0.0, 0.0, 0.0]), "t": np.array([0.0, 0.0, 0.0, 0.0])}, {"E": 0.1, "t": 0.1}, {})
    return {
        "ctx": ctx,
        "load_model": load_mdl,
        "swap_model": load_mdl,
        "idle_model": mission.IdleModel({"2400": (0.1, 10.0), "2000": (0.1, 10.0), "1500": (0.1, 10.0)}, (0.1, 10.0), 0.1, {"2400": 5, "2000": 5, "1500": 5}),
        "idle": idle_df,
        "offsets": None,
        "share": {"nov2026": 0.05},
        "r6_idle": None,
        "peripheral": peripheral_df,
        "rules": rules,
        "calibration": {"image": ctx.calibration if ctx is not None else {}, "lm": None},
        "soak_model": soak_model,
    }


def _extra_opgraph_dirs(tmp_path: Path) -> tuple:
    extra = tmp_path / "extra_opgraph"
    extra.mkdir(parents=True, exist_ok=True)
    tmpl = (ANALYTICS / "lockbox7_opgraph" / "resnet152_224.csv").read_text()
    import lockbox7
    _mis_short = {
        "yolo11n.pt": "yolo11n",
        "torchvision:convnext_tiny": "convnextt",
        "torchvision:mobilenet_v3_large": "mbv3l",
        "torchvision:swin_t": "swint",
        "yolo11s.pt": "yolo11s",
    }
    models = {(c["model"], c["imgsz"]) for c in lockbox7.all_candidate_configs()}
    models |= {(_mis_short[m], sz) for _, _, m, _, sz in matrix_r8h.MISSIONS4}
    for m, s in models:
        if not (ANALYTICS / "lockbox7_opgraph" / f"{m}_{s}.csv").is_file() and not (ANALYTICS / "lockbox6_opgraph" / f"{m}_{s}.csv").is_file():
            (extra / f"{m}_{s}.csv").write_text(tmpl)
    return (ANALYTICS / "lockbox7_opgraph", ANALYTICS / "lockbox6_opgraph", extra)


def _build_dry_env(tmp_path: Path, monkeypatch, r7_tables, *, timing_utc: str = VALID_TIMING_UTC, precomputed_fits=None):
    t, lmt = r7_tables
    monkeypatch.setenv("ANALYTICS_DATA", str(tmp_path / "data_root"))
    (tmp_path / "data_root").mkdir(exist_ok=True)
    monkeypatch.setattr(r8freeze, "check_clean_git", lambda repo_root=None: None)

    proto = tmp_path / "PROTOCOL.md"
    proto.write_text("# Protocol\nBaseline.\n")
    amend = tmp_path / "protocol_amendment.md"
    amend.write_text("\n## R8 Amendment\nFrozen.\n")
    ex_csv = tmp_path / "exit_checks.csv"
    _make_exit_checks().to_csv(ex_csv, index=False)

    lt_path = tmp_path / "lm_table_r8.csv"
    lmt.to_csv(lt_path, index=False)
    lm_json = lm_r8.write_lm_r8_model(
        lt_path, ("SepQ_const", "wbs", True), 0.28,
        {"P4-a": "met", "P4-b": "met", "P4-c": "met"}, r8.PREREG_COMMIT,
        out=tmp_path / "lm_r8_model.json",
    )

    peak_df = pd.read_csv(r7.OUT / "peak_model.csv")
    if "kind" in peak_df.columns and "n_cells" not in peak_df.columns:
        peak_df["n_cells"] = 20
    extra_pm = pd.DataFrame([
        {"family": "*", "kind": ph, "r_p99_10ms": 1.3, "r_max_1ms": 1.6, "n_cells": 20}
        for ph in ("prefill", "decode")
    ])
    peak_df = pd.concat([peak_df, extra_pm], ignore_index=True)
    peak_csv = tmp_path / "peak_model_r8.csv"
    peak_df.to_csv(peak_csv, index=False)

    peri_csv = tmp_path / "peripheral_power.csv"
    _full_peripheral_df().to_csv(peri_csv, index=False)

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
        _write_img_timing(t_img, short, sz, _norm_quant(q), mhz, 25.0, timing_utc)

    _mis_short = {
        "yolo11n.pt": "yolo11n",
        "torchvision:convnext_tiny": "convnextt",
        "torchvision:mobilenet_v3_large": "mbv3l",
        "torchvision:swin_t": "swint",
        "yolo11s.pt": "yolo11s",
    }
    t_mis = tmp_path / "timing_missions"
    for _, mhz, model, _, sz in matrix_r8h.MISSIONS4:
        short = _mis_short[model]
        _write_img_timing(t_mis, short, sz, "fp32", mhz, 18.0, timing_utc)

    t_lm = tmp_path / "timing_lm"
    for _, stem, quant, seq, mhz in matrix_r8h.LM_HOLDOUT2:
        _write_lm_timing(t_lm, stem, quant, seq, mhz, timing_utc)
    for _, mhz, stem, quant, seq, _ in matrix_r8h.GENERATE4:
        if (stem, quant, seq, mhz) not in {(s, q, sq, m) for _, s, q, sq, m in matrix_r8h.LM_HOLDOUT2}:
            _write_lm_timing(t_lm, stem, quant, seq, mhz, timing_utc)

    man_dir = tmp_path / "manifests_r8"
    man_dir.mkdir(parents=True, exist_ok=True)
    for g in matrix_r8h.GROUPS:
        (man_dir / f"{g}.jsonl").write_text(json.dumps({"group": g}) + "\n")

    composers = {
        "idle": _minimal_bundle(None, ALL_MET_RULES, pd.read_csv(peri_csv), None)["idle"],  # type: ignore[arg-type]
        "load_model": _minimal_bundle(None, ALL_MET_RULES, pd.read_csv(peri_csv), None)["load_model"],  # type: ignore[arg-type]
        "swap_model": _minimal_bundle(None, ALL_MET_RULES, pd.read_csv(peri_csv), None)["swap_model"],  # type: ignore[arg-type]
        "idle_model": _minimal_bundle(None, ALL_MET_RULES, pd.read_csv(peri_csv), None)["idle_model"],  # type: ignore[arg-type]
        "offsets": None,
        "share": {"nov2026": 0.05},
        "r6_idle": None,
        "idle_describe": "synth",
        "swap_cells": [],
        "soak_model": soak_r8.SoakModel(1.02, 1.01),
    }

    log_calls: list = []
    monkeypatch.setattr(runlog, "append", lambda rec, path=None: log_calls.append(rec) or rec)

    return {
        "table": t,
        "lm_table": lmt,
        "lm_json": lm_json,
        "protocol_md": proto,
        "amendment": amend,
        "exit_checks": ex_csv,
        "peak_csv": peak_csv,
        "peripheral": peri_csv,
        "calibration": cal_p,
        "lm_calibration": lmcal_p,
        "timing_images": t_img,
        "timing_missions": t_mis,
        "timing_lm": t_lm,
        "manifests_dir": man_dir,
        "changes_md": tmp_path / "r8_holdout2_changes.md",
        "composers": composers,
        "log_calls": log_calls,
        "op_graph_dirs": _extra_opgraph_dirs(tmp_path),
        "precomputed_fits": precomputed_fits,
        "trained_classes": TRAINED,
    }


@pytest.fixture(scope="module")
def r7_tables():
    return pd.read_csv(r7.OUT / "mode_a_configs_r7.csv"), pd.read_csv(r7.OUT / "lm_table.csv")


@pytest.fixture(scope="module")
def r8_ctx(r7_tables):
    t, lmt = r7_tables
    cal = {"scale": 1.0, "offset_ms": 0.0, "rel": 0.04, "sha256": "0" * 64, "flags": []}
    return r8freeze.fit_ctx_r8(t, None, dict(ALL_MET_RULES), calibration=cal, lm_table=lmt, trained_classes=TRAINED)


@pytest.fixture(scope="module")
def precomputed_fits(r7_tables, r8_ctx):
    t, _ = r7_tables
    import r8models, r8seen
    npw = r8models.nested_power(t)
    slm = r8seen.slomo_blind(t, npw)
    loc = r8seen.nested_loco(t)
    return {"nested_p": npw, "slomo_df": slm, "nest_loco": loc}


def test_blind_seen_model_band_is_the_loco_band(r8_ctx):
    """Seen base model at new clock uses exp(+/- qcf_seen); unseen uses core / vit group bands."""
    assert r8_ctx.qcf_seen == pytest.approx(0.139495, abs=2e-4)
    assert r8_ctx.unseen.band("core") == pytest.approx(0.2801, abs=5e-4)
    assert r8_ctx.unseen.band("vit") == pytest.approx(0.3028, abs=5e-4)

    pi_map, _ = r8freeze.blind_per_image_r8(
        r8_ctx, [("resnet50", 224, "fp32"), ("resnet152", 224, "fp32"), ("swinv2b", 256, "fp32")], 2000
    )

    seen_pi = pi_map[("resnet50", 224, "fp32")]
    assert seen_pi.e_lo_mJ == pytest.approx(seen_pi.e_mJ * math.exp(-r8_ctx.qcf_seen), rel=1e-9)
    assert seen_pi.e_hi_mJ == pytest.approx(seen_pi.e_mJ * math.exp(r8_ctx.qcf_seen), rel=1e-9)

    core_pi = pi_map[("resnet152", 224, "fp32")]
    q_core = r8_ctx.unseen.band("core")
    assert core_pi.e_lo_mJ == pytest.approx(core_pi.e_mJ * math.exp(-q_core), rel=1e-9)
    assert core_pi.e_hi_mJ == pytest.approx(core_pi.e_mJ * math.exp(q_core), rel=1e-9)

    vit_pi = pi_map[("swinv2b", 256, "fp32")]
    q_vit = r8_ctx.unseen.band("vit")
    assert vit_pi.e_lo_mJ == pytest.approx(vit_pi.e_mJ * math.exp(-q_vit), rel=1e-9)
    assert vit_pi.e_hi_mJ == pytest.approx(vit_pi.e_mJ * math.exp(q_vit), rel=1e-9)


def test_seen_band_max_fallback_widens_conformal_band(r7_tables):
    """When S-seen falls back to 'max', C1 widens qcf_seen to max residual (>= conformal)."""
    t, lmt = r7_tables
    cal = {"scale": 1.0, "offset_ms": 0.0, "rel": 0.04, "sha256": "0" * 64, "flags": []}
    ctx_cf = r8freeze.fit_ctx_r8(t, None, dict(ALL_MET_RULES), calibration=cal, lm_table=lmt, trained_classes=TRAINED)
    ctx_mx = r8freeze.fit_ctx_r8(t, None, {**ALL_MET_RULES, "seen_band": "max"}, calibration=cal, lm_table=lmt, trained_classes=TRAINED)
    assert ctx_mx.qcf_seen >= ctx_cf.qcf_seen


def test_calibrated_energy_is_timing_times_roofline_power(r8_ctx, tmp_path):
    """With 100 ms record (cal scale 1, offset 0), E = 100 * power_r8.predict(row) and band = hypot(qcf_P, log1p(rel))."""
    assert r8_ctx.qcf_P == pytest.approx(0.0612, abs=5e-4)
    tdir = tmp_path / "img_t"
    _write_img_timing(tdir, "resnet152", 224, "fp32", 2400, 100.0, VALID_TIMING_UTC)
    timings = calibrated.load_timing(tdir, [], quants=("fp32", "int8-static", "int8-dynamic"))

    cal = {"scale": 1.0, "offset_ms": 0.0, "rel": 0.04, "sha256": "0" * 64, "flags": []}
    cal_map, _ = r8freeze.predict_per_image_calibrated_r8(r8_ctx, [("resnet152", 224, "fp32")], 2400, timings, calibration=cal)
    pi = cal_map[("resnet152", 224, "fp32")]

    row = r8freeze.r8_feature_rows([("resnet152", 224, 2400, "fp32")], r8_ctx.static_table, rig=r8_ctx.rig)
    expected_pwr = float(r8_ctx.power_r8.predict(row)[0])
    expected_e = 100.0 * 1.0 * expected_pwr
    expected_q = math.hypot(r8_ctx.qcf_P, math.log1p(0.04))

    assert pi.e_mJ == pytest.approx(expected_e, rel=1e-9)
    assert pi.e_lo_mJ == pytest.approx(expected_e * math.exp(-expected_q), rel=1e-9)
    assert pi.e_hi_mJ == pytest.approx(expected_e * math.exp(expected_q), rel=1e-9)


def test_i_rows_are_timed_only(r8_ctx, tmp_path):
    """I01 (shufv2x15 224 int8-static) is refuse on spec, calibrated on timed when int8_cal_enabled, refuse otherwise."""
    tdir = tmp_path / "i_t"
    _write_img_timing(tdir, "shufv2x15", 224, "int8-static", 2400, 12.0, VALID_TIMING_UTC)
    timings = calibrated.load_timing(tdir, [], quants=("fp32", "int8-static", "int8-dynamic"))

    key = [("shufv2x15", 224, "int8-static")]
    _, _, t_spec, _ = r8freeze.predict_per_image_r8(r8_ctx, key, 2400, ALL_MET_RULES, timings=timings, request="spec")
    assert t_spec[key[0]].tier == tiers.REFUSE

    _, _, t_timed, _ = r8freeze.predict_per_image_r8(r8_ctx, key, 2400, ALL_MET_RULES, timings=timings, request="timed")
    assert t_timed[key[0]].tier == tiers.CALIBRATED

    rules_nocal = {**ALL_MET_RULES, "int8_cal_enabled": False}
    _, _, t_nocal, _ = r8freeze.predict_per_image_r8(r8_ctx, key, 2400, rules_nocal, timings=timings, request="timed")
    assert t_nocal[key[0]].tier == tiers.REFUSE


def test_mission_over_30_min_uses_the_soak_model_or_is_wide(r8_ctx):
    """M4L (> 30 min) uses soak_model when soak_enabled=True, or becomes wide with D3=B reason & exploratory role when False."""
    raw_m4l = json.loads((ROOT / "host" / "missions" / "M4L.json").read_text())
    m4l = mission.expand_profile(raw_m4l, 2400, "full", "nov2026", "swap")
    periph = _full_peripheral_df()
    soak_mdl = soak_r8.SoakModel(f_soak=1.02, idle_ratio=1.01)

    bundle_soak = _minimal_bundle(r8_ctx, {**ALL_MET_RULES, "soak_enabled": True}, periph, soak_mdl)
    res_soak = r8freeze.predict_mission_r8(m4l, bundle_soak, request="spec")
    assert soak_r8.SOAK_FLAG in res_soak["flags"]
    assert res_soak["mission_tier"] == tiers.BLIND

    bundle_d3b = _minimal_bundle(r8_ctx, {**ALL_MET_RULES, "soak_enabled": False}, periph, None)
    res_d3b = r8freeze.predict_mission_r8(m4l, bundle_d3b, request="spec")
    assert res_d3b["mission_tier"] == tiers.WIDE
    assert res_d3b["reason"] == soak_r8.D3B_REASON
    assert soak_r8.D3B_REASON in res_d3b["flags"]


def test_lm_phases_use_the_r8_model_and_the_stem_band(r7_tables, r8_ctx, tmp_path):
    """G5 blind energy equals LMR8Model prefill + decode sum and its band is sinh(band_q)."""
    _, lmt = r7_tables
    lt_path = tmp_path / "lm_table_r8.csv"
    lmt.to_csv(lt_path, index=False)
    band_q = 0.28
    lm_json = lm_r8.write_lm_r8_model(
        lt_path, ("SepQ_const", "wbs", True), band_q,
        {"P4-a": "met", "P4-b": "met", "P4-c": "met"}, r8.PREREG_COMMIT,
        out=tmp_path / "lm_r8_model.json",
    )
    lm_mdl = lm_r8.load_lm_r8(lm_json)
    assert lm_mdl is not None

    raw_g5 = json.loads((ROOT / "host" / "missions" / "G5.json").read_text())
    g5 = mission.expand_profile(raw_g5, 2400, "full", "nov2026", "swap", quant="fp32")
    periph = _full_peripheral_df()
    bundle = _minimal_bundle(r8_ctx, dict(ALL_MET_RULES), periph, soak_r8.SoakModel(1.0, 1.0))

    res = r8freeze.predict_mission_r8(g5, bundle, request="spec", lm=lm_mdl, llm_blind_candidate=True)
    gen_phases = [p for p in res["phases"] if p["kind"] == "generate"]
    assert len(gen_phases) == 3

    expected_band = math.sinh(band_q)
    for ph_res, ph_spec in zip(gen_phases, [p for p in mission.expand_repeats(g5["phases"]) if p["kind"] == "generate"]):
        P, N = int(ph_spec["prompt_tokens"]), int(ph_spec["new_tokens"])
        pre = lm_mdl.predict(lm.bare_name(ph_spec["model"]), ph_spec["quant"], P, float(g5["cpu_mhz"]))
        dec = lm_mdl.predict(lm.bare_name(ph_spec["model"]), ph_spec["quant"], lm.decode_context(P, N), float(g5["cpu_mhz"]))
        expected_e = (P * pre["prefill_mJ_per_token"] + N * dec["decode_mJ_per_token"]) / 1000.0
        assert ph_res["E_J"] == pytest.approx(expected_e, rel=1e-9)
        assert ph_res["lo_J"] == pytest.approx(expected_e * (1.0 - expected_band), rel=1e-9)
        assert ph_res["hi_J"] == pytest.approx(expected_e * (1.0 + expected_band), rel=1e-9)


def test_freeze_dry_run_writes_only_under_out_root(r7_tables, precomputed_fits, tmp_path, monkeypatch):
    """Dry run with out_root writes nothing to PROTOCOL.md, runs.jsonl, or outside out_root."""
    env = _build_dry_env(tmp_path, monkeypatch, r7_tables, precomputed_fits=precomputed_fits)
    out_root = tmp_path / "out_dry"
    proto_before = env["protocol_md"].read_text()

    r8freeze.freeze_all(
        planned_start=PLANNED_START,
        out_root=out_root,
        dry_run=True,
        seed=0,
        table=env["table"],
        lm_table=env["lm_table"],
        lm_json=env["lm_json"],
        exit_checks=env["exit_checks"],
        peripheral=env["peripheral"],
        calibration=env["calibration"],
        lm_calibration=env["lm_calibration"],
        amendment=env["amendment"],
        protocol_md=env["protocol_md"],
        manifests_dir=env["manifests_dir"],
        changes_md=env["changes_md"],
        timing_images=env["timing_images"],
        timing_missions=env["timing_missions"],
        timing_lm=env["timing_lm"],
        peak_model_path=env["peak_csv"],
        composers=env["composers"],
        op_graph_dirs=env["op_graph_dirs"],
        precomputed_fits=env["precomputed_fits"], trained_classes=env["trained_classes"],
    )

    assert env["protocol_md"].read_text() == proto_before
    assert env["log_calls"] == []
    assert (out_root / "frozen" / "lockbox7_frozen.json").is_file()
    assert (out_root / "frozen" / "lockbox7_predictions.csv").is_file()
    assert (out_root / "frozen" / "mission4_predictions.csv").is_file()
    assert (out_root / "frozen_llm" / "lmhold2_frozen.json").is_file()
    assert (out_root / "frozen_llm" / "lmhold2_predictions.csv").is_file()
    assert (out_root / "frozen_llm" / "lmgen2_predictions.csv").is_file()


def test_manifest_pins_and_tamper_detection(r7_tables, precomputed_fits, tmp_path, monkeypatch):
    """Mutating one byte of a pickle, a prediction CSV, or pinned matrix_r8h.py makes load_bundle_r8 raise naming it."""
    env = _build_dry_env(tmp_path, monkeypatch, r7_tables, precomputed_fits=precomputed_fits)
    pinned_matrix = tmp_path / "matrix_r8h_copy.py"
    pinned_matrix.write_text((ROOT / "host" / "matrix_r8h.py").read_text())
    out_root = tmp_path / "out_tamper"

    r8freeze.freeze_all(
        planned_start=PLANNED_START,
        out_root=out_root,
        dry_run=True,
        seed=0,
        table=env["table"],
        lm_table=env["lm_table"],
        lm_json=env["lm_json"],
        exit_checks=env["exit_checks"],
        peripheral=env["peripheral"],
        calibration=env["calibration"],
        lm_calibration=env["lm_calibration"],
        amendment=env["amendment"],
        protocol_md=env["protocol_md"],
        manifests_dir=env["manifests_dir"],
        changes_md=env["changes_md"],
        timing_images=env["timing_images"],
        timing_missions=env["timing_missions"],
        timing_lm=env["timing_lm"],
        peak_model_path=env["peak_csv"],
        composers=env["composers"],
        matrix_path=pinned_matrix,
        op_graph_dirs=env["op_graph_dirs"],
        precomputed_fits=env["precomputed_fits"], trained_classes=env["trained_classes"],
    )

    man_path = out_root / "frozen" / "lockbox7_frozen.json"
    loaded = r8freeze.load_bundle_r8(man_path)
    assert loaded["ctx"].qcf_P == pytest.approx(0.0612, abs=5e-4)

    # 1) Tamper prediction CSV
    pred_csv = out_root / "frozen" / "lockbox7_predictions.csv"
    orig_pred = pred_csv.read_bytes()
    pred_csv.write_bytes(orig_pred + b" ")
    with pytest.raises(lb.LockboxError, match="lockbox7_predictions.csv"):
        r8freeze.load_bundle_r8(man_path)
    pred_csv.write_bytes(orig_pred)

    # 2) Tamper pickle
    man = json.loads(man_path.read_text())
    pkl_path = Path(man["power_r8"]["path"])
    orig_pkl = pkl_path.read_bytes()
    pkl_path.write_bytes(orig_pkl[:-1] + bytes([orig_pkl[-1] ^ 0xFF]))
    with pytest.raises(lb.LockboxError, match=pkl_path.name):
        r8freeze.load_bundle_r8(man_path)
    pkl_path.write_bytes(orig_pkl)

    # 3) Tamper pinned matrix_r8h.py copy
    orig_mat = pinned_matrix.read_text()
    pinned_matrix.write_text(orig_mat + "\n# tampered\n")
    with pytest.raises(lb.LockboxError, match=pinned_matrix.name):
        r8freeze.load_bundle_r8(man_path)


@pytest.mark.parametrize("case", [
    "holdout_cell_exists",
    "frozen_output_exists",
    "missing_exit_checks",
    "missing_peripheral",
    "missing_calibration",
    "missing_amendment",
    "missing_manifests",
    "timing_too_young_23h59m",
    "holdout_id_in_training",
    "pin_differs",
    "dirty_git",
])
def test_freeze_refusals(r7_tables, precomputed_fits, tmp_path, monkeypatch, case):
    """Every protocol refusal raises lockbox.LockboxError before anything is written."""
    env = _build_dry_env(tmp_path, monkeypatch, r7_tables, precomputed_fits=precomputed_fits)
    out_root = tmp_path / "out_refuse"
    planned_start = PLANNED_START

    if case == "holdout_cell_exists":
        (tmp_path / "data_root" / "lockbox7" / "cells" / "lockbox7_fake").mkdir(parents=True)
    elif case == "frozen_output_exists":
        (out_root / "frozen").mkdir(parents=True)
        (out_root / "frozen" / "lockbox7_predictions.csv").write_text("existing\n")
    elif case == "missing_exit_checks":
        env["exit_checks"].unlink()
    elif case == "missing_peripheral":
        env["peripheral"].unlink()
    elif case == "missing_calibration":
        env["calibration"].unlink()
    elif case == "missing_amendment":
        env["amendment"].unlink()
    elif case == "missing_manifests":
        (env["manifests_dir"] / "l7.jsonl").unlink()
    elif case == "timing_too_young_23h59m":
        _write_img_timing(env["timing_images"], "resnet152", 224, "fp32", 2400, 25.0, "2026-12-10T21:01:00+00:00")
    elif case == "holdout_id_in_training":
        bad_row = env["table"].iloc[[0]].copy()
        bad_row["source"] = "r8a"
        bad_row["base_model"] = "resnet152"
        bad_row["model"] = "resnet152"
        bad_row["imgsz"] = 224
        bad_row["cpu_mhz"] = 2400
        bad_row["quant"] = "fp32"
        env["table"] = pd.concat([env["table"], bad_row], ignore_index=True)
    elif case == "pin_differs":
        pinned_matrix = tmp_path / "pinned_matrix.py"
        pinned_matrix.write_text("# altered matrix")
        env["matrix_path"] = pinned_matrix
        man_out = out_root / "frozen"
        # Trigger lockbox7 freeze first, then mutate pin before lmhold2 freeze
        r8freeze.lockbox7_freeze_step = None
        import lockbox7, lmhold2
        lockbox7.freeze(
            planned_start=planned_start, out=man_out, dry_run=True, table=env["table"],
            lm_table=env["lm_table"], exit_checks=env["exit_checks"], peripheral=env["peripheral"],
            calibration=env["calibration"], lm_calibration=env["lm_calibration"],
            amendment=env["amendment"], protocol_md=env["protocol_md"], manifests_dir=env["manifests_dir"],
            changes_md=env["changes_md"], timing_images=env["timing_images"], timing_missions=env["timing_missions"],
            peak_model_path=env["peak_csv"], composers=env["composers"], matrix_path=pinned_matrix,
            op_graph_dirs=env["op_graph_dirs"], precomputed_fits=env["precomputed_fits"], trained_classes=env["trained_classes"],
        )
        pinned_matrix.write_text("# altered after vision freeze")
        with pytest.raises(lb.LockboxError, match=pinned_matrix.name):
            lmhold2.freeze(
                planned_start=planned_start, out=out_root / "frozen_llm", frozen_dir=man_out,
                dry_run=True, lm_json=env["lm_json"], lm_calibration=env["lm_calibration"],
                timing_lm=env["timing_lm"], manifests_dir=env["manifests_dir"], matrix_path=pinned_matrix,
            )
        return
    elif case == "dirty_git":
        def _dirty(repo_root=None):
            raise lb.LockboxError("dirty working tree in analytics/")
        monkeypatch.setattr(r8freeze, "check_clean_git", _dirty)

    with pytest.raises(lb.LockboxError):
        r8freeze.freeze_all(
            planned_start=planned_start,
            out_root=out_root,
            dry_run=True,
            seed=0,
            table=env["table"],
            lm_table=env["lm_table"],
            lm_json=env["lm_json"],
            exit_checks=env["exit_checks"],
            peripheral=env["peripheral"],
            calibration=env["calibration"],
            lm_calibration=env["lm_calibration"],
            amendment=env["amendment"],
            protocol_md=env["protocol_md"],
            manifests_dir=env["manifests_dir"],
            changes_md=env["changes_md"],
            timing_images=env["timing_images"],
            timing_missions=env["timing_missions"],
            timing_lm=env["timing_lm"],
            peak_model_path=env["peak_csv"],
            composers=env["composers"],
            check_git=True,
            op_graph_dirs=env["op_graph_dirs"],
            precomputed_fits=env["precomputed_fits"], trained_classes=env["trained_classes"],
        )

    if case not in ("frozen_output_exists", "pin_differs"):
        assert not (out_root / "frozen" / "lockbox7_frozen.json").exists()


def test_check_clean_git_real(tmp_path):
    """Real git repo clean check passes when clean and raises LockboxError when analytics/ has dirty or untracked files."""
    import subprocess
    for d in ("analytics", "host", "data"):
        (tmp_path / d).mkdir()
        (tmp_path / d / "keep.txt").write_text("ok\n")
    subprocess.run(["git", "init", "-q"], cwd=str(tmp_path), check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(tmp_path), check=True)
    subprocess.run(["git", "config", "user.name", "Tester"], cwd=str(tmp_path), check=True)
    subprocess.run(["git", "add", "."], cwd=str(tmp_path), check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=str(tmp_path), check=True)

    r8freeze.check_clean_git(tmp_path)

    (tmp_path / "analytics" / "dirty.txt").write_text("untracked\n")
    with pytest.raises(lb.LockboxError, match="dirty"):
        r8freeze.check_clean_git(tmp_path)


def test_cli_r8_freeze_wiring(tmp_path, monkeypatch):
    """cli.py exposes `r8 freeze` while keeping `r8 nested-select` and `r8 exit-checks` intact."""
    import cli
    captured = {}

    def _fake_freeze_all(**kwargs):
        captured.update(kwargs)
        return {"vision": {"pred": [1], "mission": [1, 2]}, "llm": {"pred": [1, 2, 3]}}

    monkeypatch.setattr(r8freeze, "freeze_all", _fake_freeze_all)
    p = cli.build_parser()
    ns_ns = p.parse_args(["r8", "nested-select", "--out", str(tmp_path)])
    assert ns_ns.r8_cmd == "nested-select"
    ns_ec = p.parse_args(["r8", "exit-checks", "--in", str(tmp_path)])
    assert ns_ec.r8_cmd == "exit-checks"
    assert ns_ec.in_dir == str(tmp_path)

    rc = cli.main(["r8", "freeze", "--planned-start", PLANNED_START, "--dry-run", "--out-root", str(tmp_path / "dry")])
    assert rc == 0
    assert captured["planned_start"] == PLANNED_START
    assert captured["dry_run"] is True
    assert captured["out_root"] == str(tmp_path / "dry")


# ---------------------------------------------------------------- fix round 1, item A: R8 mission-side builders

import deploy  # noqa: E402
import lockbox5  # noqa: E402
import r8data  # noqa: E402


@pytest.mark.parametrize("bad", [("lockbox7",), ("v1",), ("mission4",), ("v2",), ("lockbox",), ("lmhold2",)])
def test_check_sources_r8_refuses_prefix_and_holdout2(bad):
    with pytest.raises(lb.LockboxError):
        r8freeze.check_sources_r8(bad, "x")


def test_check_sources_r8_accepts_training_and_r7_holdouts():
    r8freeze.check_sources_r8(r8data.R8_TRAIN_SOURCES, "x")
    r8freeze.check_sources_r8(r8data.R8_MISSION_SOURCES, "x")
    r8freeze.check_sources_r8(("lockbox6", "mission3", "lmhold", "r8a", "r8lm", "r8soak"), "x")


def _syn_cat_der():
    rows, drows = [], []
    for i, (rig, mhz, base) in enumerate([("nov2026", 2400, 3.0), ("nov2026", 2400, 3.2), ("nov2026", 2000, 2.8), ("nov2026", 2000, 2.9)]):
        rows.append({"cell_id": f"c{i}", "source": "r8a", "rig": rig, "governor": "pinned", "cpu_mhz": mhz, "fan_mode": "full", "path": "p"})
        drows.append({"cell_id": f"c{i}", "baseline_W": base})
    rows.append({"cell_id": "cx", "source": "lockbox7", "rig": "nov2026", "governor": "pinned", "cpu_mhz": 1500, "fan_mode": "full", "path": "p"})
    drows.append({"cell_id": "cx", "baseline_W": 9.0})
    return pd.DataFrame(rows), pd.DataFrame(drows)


def test_train_idle_table_r8_reads_only_r8_sources_and_guards():
    cat, der = _syn_cat_der()
    ok = set(cat["cell_id"])
    tab = r8freeze.train_idle_table_r8(cat, der, ok)
    assert set(tab["cpu_key"]) == {"2400", "2000"}
    assert tab["P_idle_W"].between(2.8, 3.2).all()
    with pytest.raises(lb.LockboxError):
        r8freeze.train_idle_table_r8(cat, der, ok, sources=("lockbox7",))
    with pytest.raises(lb.LockboxError):
        r8freeze.train_idle_table_r8(cat, der, set())


def test_cold_start_model_r8_guard_and_empty(monkeypatch):
    cat, der = _syn_cat_der()
    with pytest.raises(lb.LockboxError):
        r8freeze.cold_start_model_r8(cat, der, pd.DataFrame(), set(), sources=("mission4",))
    monkeypatch.setattr(r7, "deploy_cells", lambda cat, sources=None, models=None: cat.iloc[:0])
    monkeypatch.setattr(mission, "load_rows", lambda cells, pe, params: pd.DataFrame())
    with pytest.raises(lb.LockboxError):
        r8freeze.cold_start_model_r8(cat, der, pd.DataFrame({"config_key": [], "base_model": []}), set())


def test_fit_swap_idle_r8_guard_and_empty(monkeypatch):
    cat, _ = _syn_cat_der()
    with pytest.raises(lb.LockboxError):
        r8freeze.fit_swap_idle_r8(cat, pd.DataFrame(), {}, sources=("lockbox7",))
    monkeypatch.setattr(lockbox5, "mission_cells", lambda c, s: c.iloc[:0])
    monkeypatch.setattr(mission, "swap_rows", lambda mc, p: pd.DataFrame())
    monkeypatch.setattr(mission, "idle_rows", lambda mc, i: pd.DataFrame())
    with pytest.raises(lb.LockboxError):
        r8freeze.fit_swap_idle_r8(cat, pd.DataFrame(), {})


def _load_frame(n=4, scale=1.0):
    rows = []
    for i, bm in enumerate(["resnet50", "resnet18", "mbv3l", "yolo11n"][:n]):
        for mhz in (1500, 2400):
            p = (10 + 7 * i) * 1e6
            rows.append({"cell_id": f"{bm}{mhz}", "base_model": bm, "imgsz": 224, "precision": "fp32", "cpu_mhz": mhz, "params": p,
                         "E_load_J": scale * (0.5 + 1e-7 * p) * (1 + 0.2 * (mhz == 1500)), "t_load_s": scale * (0.2 + 4e-8 * p)})
    return pd.DataFrame(rows)


def _idle_frame():
    rows = []
    for ci, ck in enumerate(["2400", "2000"] * 3):
        for t in range(6, 66, 2):
            rows.append({"cell_id": f"i{ci}", "profile": "p", "label": "mission:1:idle", "cpu_key": ck, "t_s": float(t), "w_s": 1.0,
                         "P_W": 3.0 * (0.8 + 0.2 * math.exp(-t / 20.0)), "P0_W": 3.0})
    return pd.DataFrame(rows)


def test_composers_r8_returns_fitted_models(monkeypatch):
    cat, der = _syn_cat_der()
    ok = {c for c in cat["cell_id"] if c != "cx"}
    lf = _load_frame()
    cells = pd.DataFrame({"cell_id": ["a"], "path": ["p"], "base_model": ["m"], "imgsz": [224], "precision": ["fp32"], "cpu_mhz": [2400]})
    monkeypatch.setattr(r7, "deploy_cells", lambda cat, sources=None, models=None: cells)
    monkeypatch.setattr(mission, "cell_phase_energy", lambda p: None)
    monkeypatch.setattr(mission, "load_rows", lambda cells, pe, params: lf)
    monkeypatch.setattr(lockbox5, "mission_cells", lambda c, s: pd.DataFrame({"cell_id": ["m1", "m2"]}))
    monkeypatch.setattr(mission, "swap_rows", lambda mc, p: lf)
    monkeypatch.setattr(mission, "swap_training", lambda sw: sw)
    monkeypatch.setattr(mission, "idle_rows", lambda mc, i: _idle_frame())
    monkeypatch.setattr(mission, "table_params", lambda t: {})
    seen_cells = {}
    monkeypatch.setattr(deploy, "cell_table", lambda keep, der, qc: seen_cells.update(keep=keep) or keep)
    monkeypatch.setattr(deploy, "fan_offsets", lambda ct: {"assumption": "x", "auto": {"active_W": 0.1}})
    monkeypatch.setattr(mission, "harness_share", lambda rig, t: 0.07)
    table = pd.DataFrame({"config_key": ["resnet50|fp32|224|1|4|2400|full"], "base_model": ["resnet50"], "params": [1e7], "rig": ["nov2026"]})

    comp = r8freeze.composers_r8(cat, der, table, ok)

    assert isinstance(comp["load_model"], mission.LoadModel) and comp["load_model"].coef["E"].size
    assert isinstance(comp["swap_model"], mission.LoadModel) and comp["swap_model"].coef["t"].size
    assert isinstance(comp["idle_model"], mission.IdleModel) and comp["idle_model"].params
    assert comp["load_model"].params != {} and comp["idle_model"].pooled != (0.0, 0.0)
    assert comp["idle_model"].q != 0.1
    assert comp["share"] == {rig: 0.07 for rig in mission.RIGS}
    assert comp["offsets"]["assumption"] == "x"
    assert set(seen_cells["keep"]["source"]) == {"r8a"}                      # PREFIX and holdout-2 sources never reach the offsets
    assert comp["swap_cells"] == ["m1", "m2"] and comp["swap_rows"] == len(lf)
    assert isinstance(comp["idle_describe"], dict)
    assert not comp["idle"].empty


# ---------------------------------------------------------------- fix round 1, item B: fit_ctx_r8 inputs are required

def test_fit_ctx_r8_missing_calibration_file_raises(r7_tables, tmp_path, monkeypatch):
    t, _ = r7_tables
    monkeypatch.setattr(r8freeze, "CALIBRATION", tmp_path / "absent.json")
    with pytest.raises(lb.LockboxError, match="calibration"):
        r8freeze.fit_ctx_r8(t, None, dict(ALL_MET_RULES), trained_classes=TRAINED)


def test_fit_ctx_r8_missing_or_empty_trained_classes_raise(r7_tables, tmp_path, monkeypatch):
    import lockbox6
    t, _ = r7_tables
    cal = {"scale": 1.0, "offset_ms": 0.0, "rel": 0.04, "sha256": "0" * 64, "flags": []}
    monkeypatch.setattr(lockbox6, "R6OPS_DIR", lambda: tmp_path / "no_such_folder")
    with pytest.raises(lb.LockboxError, match="op-class"):
        r8freeze.fit_ctx_r8(t, None, dict(ALL_MET_RULES), calibration=cal)
    with pytest.raises(lb.LockboxError, match="empty"):
        r8freeze.fit_ctx_r8(t, None, dict(ALL_MET_RULES), calibration=cal, trained_classes=frozenset())
    (tmp_path / "ops").mkdir()
    monkeypatch.setattr(lockbox6, "R6OPS_DIR", lambda: tmp_path / "ops")
    monkeypatch.setattr(r8freeze.r7freeze, "trained_op_classes", lambda d: frozenset())
    with pytest.raises(lb.LockboxError, match="empty"):
        r8freeze.fit_ctx_r8(t, None, dict(ALL_MET_RULES), calibration=cal)


# ---------------------------------------------------------------- fix round 1, item C: one composition for the soak check and the freeze

def test_point_energies_do_not_depend_on_the_rules(r7_tables, r8_ctx, precomputed_fits):
    """Rules change tiers and bands, never point predictions: per-image and no-soak mission energies agree under all-met and all-fallback."""
    t, _ = r7_tables
    cal = {"scale": 1.0, "offset_ms": 0.0, "rel": 0.04, "sha256": "0" * 64, "flags": []}
    fb = r8.freeze_rules(pd.DataFrame({"criterion_id": list(r8.CRITERIA), "status": ["not met"] * len(r8.CRITERIA)}))
    assert fb["seen_band"] == "max" and fb["vit_supported"] is False and fb["soak_enabled"] is False
    ctx_fb = r8freeze.fit_ctx_r8(t, None, fb, calibration=cal, trained_classes=TRAINED, **precomputed_fits)
    comp = {k: v for k, v in _minimal_bundle(r8_ctx, ALL_MET_RULES, _full_peripheral_df(), None).items()
            if k in ("idle", "load_model", "swap_model", "idle_model", "offsets", "share")}
    prof = {"name": "X", "rig": "nov2026", "cpu_mhz": 2400, "fan_mode": "full", "phases": [
        {"kind": "swap", "model": "resnet50", "imgsz": 224},
        {"kind": "infer", "model": "resnet50", "imgsz": 224, "n_images": 60, "gap_s": 0.0},
        {"kind": "idle", "duration_s": 30},
        {"kind": "infer", "model": "swint", "imgsz": 224, "n_images": 10, "gap_s": 0.0},
    ]}
    keys = [("resnet50", 224, "fp32"), ("swint", 224, "fp32")]
    e_mission, e_img = [], []
    for ctx in (r8_ctx, ctx_fb):
        e_mission.append(r8freeze.mission_energy_no_soak_r8(prof, ctx, comp))
        per_image, _ = r8freeze.blind_per_image_r8(ctx, keys, 2400)
        e_img.append({k: v.e_mJ for k, v in per_image.items()})
    assert e_mission[0] == e_mission[1] > 0.0
    assert e_img[0] == e_img[1]
    # the soak-free mission energy is the sum of the same per-image energies the freeze quotes
    assert e_mission[0] >= 60 * e_img[0][keys[0]] / 1000.0 + 10 * e_img[0][keys[1]] / 1000.0
    assert ctx_fb.qcf_seen >= r8_ctx.qcf_seen


def test_mission_energy_no_soak_refuses_an_incomplete_composition(r8_ctx):
    comp = {k: v for k, v in _minimal_bundle(r8_ctx, ALL_MET_RULES, _full_peripheral_df(), None).items()
            if k in ("idle", "load_model", "swap_model", "idle_model", "offsets", "share")}
    prof = {"name": "X", "rig": "nov2026", "cpu_mhz": 2400, "fan_mode": "full",
            "phases": [{"kind": "swap", "model": "resnet50", "imgsz": 224, "quant": "int8"},
                       {"kind": "infer", "model": "resnet50", "imgsz": 224, "quant": "int8", "n_images": 5, "gap_s": 0.0}]}
    assert r8_ctx.rules["int8_blind_enabled"] is False                       # a blind int8 phase is refused, so the composition is incomplete
    with pytest.raises(lb.LockboxError):
        r8freeze.mission_energy_no_soak_r8(prof, r8_ctx, comp)


# ---------------------------------------------------------------- fix round 1, item E: atomic freeze, dry run, prereg first

def _freeze_all_kwargs(env, **over):
    kw = dict(
        planned_start=PLANNED_START, dry_run=True, seed=0, table=env["table"], lm_table=env["lm_table"], lm_json=env["lm_json"],
        exit_checks=env["exit_checks"], peripheral=env["peripheral"], calibration=env["calibration"], lm_calibration=env["lm_calibration"],
        amendment=env["amendment"], protocol_md=env["protocol_md"], manifests_dir=env["manifests_dir"], changes_md=env["changes_md"],
        timing_images=env["timing_images"], timing_missions=env["timing_missions"], timing_lm=env["timing_lm"],
        peak_model_path=env["peak_csv"], composers=env["composers"], op_graph_dirs=env["op_graph_dirs"],
        precomputed_fits=env["precomputed_fits"], trained_classes=env["trained_classes"],
    )
    kw.update(over)
    return kw


def _no_files(root: Path) -> bool:
    return not root.exists() or not [p for p in root.rglob("*") if p.is_file()]


def test_dry_run_requires_out_root(r7_tables, precomputed_fits, tmp_path, monkeypatch):
    env = _build_dry_env(tmp_path, monkeypatch, r7_tables, precomputed_fits=precomputed_fits)
    with pytest.raises(lb.LockboxError, match="out-root"):
        r8freeze.freeze_all(**_freeze_all_kwargs(env))
    assert env["log_calls"] == []


def test_prereg_is_checked_first_and_nothing_is_built(r7_tables, precomputed_fits, tmp_path, monkeypatch):
    env = _build_dry_env(tmp_path, monkeypatch, r7_tables, precomputed_fits=precomputed_fits)
    import lockbox7

    def drifted():
        raise RuntimeError("pre-registration section drifted")

    def must_not_run(**kw):
        raise AssertionError("prepare_freeze ran before the pre-registration check")

    monkeypatch.setattr(r8, "check_prereg", drifted)
    monkeypatch.setattr(lockbox7, "prepare_freeze", must_not_run)
    out_root = tmp_path / "out_prereg"
    with pytest.raises(RuntimeError, match="drifted"):
        r8freeze.freeze_all(**_freeze_all_kwargs(env, out_root=out_root))
    assert _no_files(out_root)


@pytest.mark.parametrize("case", ["lm_timing_dir_missing", "lm_timing_young", "forbidden_wording_in_amendment", "lm_calibration_changed"])
def test_a_refusal_on_the_llm_side_or_in_the_amendment_leaves_no_file(r7_tables, precomputed_fits, tmp_path, monkeypatch, case):
    """Atomic order: every check of both freezes runs before the first write, so no file exists under out_root after a refusal."""
    env = _build_dry_env(tmp_path, monkeypatch, r7_tables, precomputed_fits=precomputed_fits)
    out_root = tmp_path / "out_atomic"
    over = {}
    if case == "lm_timing_dir_missing":
        over["timing_lm"] = tmp_path / "no_such_lm_timing"
    elif case == "lm_timing_young":
        for _, stem, quant, seq, mhz in matrix_r8h.LM_HOLDOUT2:
            _write_lm_timing(env["timing_lm"], stem, quant, seq, mhz, "2026-12-10T21:01:00+00:00")
    elif case == "forbidden_wording_in_amendment":
        env["amendment"].write_text("\n## R8 Amendment\nThe holdout is sealed.\n")
    elif case == "lm_calibration_changed":
        other = tmp_path / "other_lmcal.json"
        other.write_text(json.dumps({
            "schema": lm.LM_CAL_SCHEMA,
            "modes": {m: {"scale": 1.1, "offset_ms": 0.0, "rel": 0.05, "n": 20} for m in ("prefill", "decode")},
        }))
        over["lm_calibration"] = other        # the vision freeze reads the original; only the LM side sees a different file
        over["lm_calibration_for_lm"] = other
    kw = _freeze_all_kwargs(env, out_root=out_root, **{k: v for k, v in over.items() if k != "lm_calibration_for_lm"})
    if case == "lm_calibration_changed":
        import lmhold2
        real = lmhold2.prepare_freeze

        def with_other(**k):
            return real(**{**k, "lm_calibration": over["lm_calibration_for_lm"]})

        monkeypatch.setattr(lmhold2, "prepare_freeze", with_other)
        kw["lm_calibration"] = env["lm_calibration"]
    with pytest.raises(lb.LockboxError):
        r8freeze.freeze_all(**kw)
    assert _no_files(out_root)
    assert env["log_calls"] == []
    assert "Amendment" not in env["protocol_md"].read_text()


def test_a_successful_dry_run_writes_the_same_files_as_before(r7_tables, precomputed_fits, tmp_path, monkeypatch):
    env = _build_dry_env(tmp_path, monkeypatch, r7_tables, precomputed_fits=precomputed_fits)
    out_root = tmp_path / "out_ok"
    res = r8freeze.freeze_all(**_freeze_all_kwargs(env, out_root=out_root))
    man = json.loads((out_root / "frozen_llm" / "lmhold2_frozen.json").read_text())
    assert man["predictions_sha256"] == r8freeze._sha256_bytes((out_root / "frozen_llm" / "lmhold2_predictions.csv").read_bytes())
    assert man["peak_model"]["sha256"] == r8freeze._sha256_bytes((out_root / "frozen" / "peak_model_r8.csv").read_bytes())
    assert man["rules_file"]["sha256"] == r8freeze._sha256_bytes((out_root / "frozen" / "rules.json").read_bytes())
    assert len(res["llm"]["pred"]) == 40
    # the LM side agrees with a standalone LM freeze read back from the written vision files
    import lmhold2
    again = lmhold2.freeze(
        planned_start=PLANNED_START, out=tmp_path / "again_llm", frozen_dir=out_root / "frozen", dry_run=True,
        lm_json=env["lm_json"], lm_calibration=env["lm_calibration"], timing_lm=env["timing_lm"], manifests_dir=env["manifests_dir"],
    )
    pd.testing.assert_frame_equal(again["pred"], res["llm"]["pred"])
    pd.testing.assert_frame_equal(again["gen"], res["llm"]["gen"])
    pd.testing.assert_frame_equal(again["peaks"], res["llm"]["peaks"])
    assert again["manifest"]["pinned_to_vision_manifest"] == man["pinned_to_vision_manifest"] == r8freeze._sha256_bytes((out_root / "frozen" / "lockbox7_frozen.json").read_bytes())
    assert again["manifest"]["timing_lm"]["files"] == man["timing_lm"]["files"]


def test_protocol_md_is_the_repo_protocol_file():
    """The freeze appends to the same PROTOCOL.md as the R7 freeze (analytics/PROTOCOL.md), and the file exists."""
    import lockbox6
    assert r8freeze.PROTOCOL_MD == lockbox6.PROTOCOL_MD and r8freeze.PROTOCOL_MD.is_file()
