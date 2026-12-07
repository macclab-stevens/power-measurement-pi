"""TDD tests for lmhold2 freeze (LLM holdout 2 H21..H30, G4..G6, peaks, pins, refusals)."""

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

import lm
import lm_r8
import lmhold2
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
VALID_TIMING_UTC = "2026-12-10T21:00:00+00:00"  # exact 24h before planned_start
YOUNG_TIMING_UTC = "2026-12-10T21:01:00+00:00"


def _make_exit_checks(overrides: dict[str, str] | None = None) -> pd.DataFrame:
    ov = dict(overrides or {})
    return pd.DataFrame([
        {
            "criterion_id": cid, "group": "", "value_pct": 0.0,
            "bound_pct": r8.BOUNDS[cid], "status": ov.get(cid, "met"), "n": 10, "rule": "",
        }
        for cid in r8.CRITERIA
    ])


def _write_img_timing(d: Path, model: str, imgsz: int, quant: str, mhz: int, ms: float, utc: str) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{model}_{imgsz}_{quant}_{mhz}.json").write_text(json.dumps({
        "schema": "r7-timing-1", "task": "image", "model": f"torchvision:{model}",
        "imgsz": int(imgsz), "quant": quant, "threads": 4, "batch": 1,
        "cpu_mhz_requested": int(mhz), "arm_mhz_max": int(mhz), "refused": False,
        "latency_ms_per_image": {"mean": float(ms), "median": float(ms), "n": 5},
        "started_utc": utc,
    }))


def _write_lm_timing(d: Path, stem: str, quant: str, seq: int, mhz: int, utc: str) -> None:
    d.mkdir(parents=True, exist_ok=True)
    for mode, mean_ms in (("prefill", 5.0 * seq), ("decode", 40.0)):
        (d / f"{stem}_{quant}_s{seq}_cpu{mhz}_{mode}_t4_b1.json").write_text(json.dumps({
            "schema": "r7-timing-1", "model": f"hf-config:{stem}", "task": "lm",
            "mode": mode, "seq": int(seq), "gen": 32, "quant": quant, "threads": 4, "batch": 1,
            "cpu_mhz_requested": int(mhz), "arm_mhz_max": int(mhz), "refused": False,
            "latency_ms_per_frame": {"mean": mean_ms, "n": 5},
            "started_utc": utc,
        }))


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
        "idle": idle_df, "load_model": load_mdl, "swap_model": load_mdl,
        "idle_model": mission.IdleModel({"2400": (0.1, 10.0), "2000": (0.1, 10.0), "1500": (0.1, 10.0)}, (0.1, 10.0), 0.1, {"2400": 5, "2000": 5, "1500": 5}),
        "offsets": None, "share": {"nov2026": 0.05}, "r6_idle": None, "idle_describe": "synth",
        "swap_cells": [], "soak_model": soak_r8.SoakModel(1.02, 1.01),
    }


def _norm_q(q: str) -> str:
    return {"": "fp32", "int8s": "int8-static", "int8d": "int8-dynamic"}.get(q, q or "fp32")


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

    lt_path = tmp_path / "lm_table_r8.csv"
    lmt.to_csv(lt_path, index=False)
    band_q = 0.28
    lm_json = lm_r8.write_lm_r8_model(
        lt_path, ("SepQ_const", "wbs", True), band_q,
        {"P4-a": "met", "P4-b": "met", "P4-c": "met"}, r8.PREREG_COMMIT,
        out=tmp_path / "lm_r8_model.json",
    )

    peak_df = pd.read_csv(r7.OUT / "peak_model.csv")
    if "n_cells" not in peak_df.columns:
        peak_df["n_cells"] = 20
    extra_pm = pd.DataFrame([
        {"family": "*", "kind": ph, "r_p99_10ms": 1.3, "r_max_1ms": 1.6, "n_cells": 20}
        for ph in ("prefill", "decode")
    ])
    peak_df = pd.concat([peak_df, extra_pm], ignore_index=True)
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
        _write_img_timing(t_img, short, sz, _norm_q(q), mhz, 20.0, VALID_TIMING_UTC)
    t_mis = tmp_path / "timing_missions"
    for _, mhz, model, _, sz in matrix_r8h.MISSIONS4:
        short = _mis_short[model]
        _write_img_timing(t_mis, short, sz, "fp32", mhz, 15.0, VALID_TIMING_UTC)
    t_lm = tmp_path / "timing_lm"
    for _, stem, quant, seq, mhz in matrix_r8h.LM_HOLDOUT2:
        _write_lm_timing(t_lm, stem, quant, seq, mhz, VALID_TIMING_UTC)
    for _, mhz, stem, quant, seq, _ in matrix_r8h.GENERATE4:
        _write_lm_timing(t_lm, stem, quant, seq, mhz, VALID_TIMING_UTC)

    man_dir = tmp_path / "manifests_r8"
    man_dir.mkdir()
    for g in matrix_r8h.GROUPS:
        (man_dir / f"{g}.jsonl").write_text(json.dumps({"group": g}) + "\n")

    def run(overrides: dict[str, str] | None = None, lm_utc: str | None = None, skip_lm: tuple = ()):
        if overrides is not None:
            _make_exit_checks(overrides).to_csv(ex_csv, index=False)
            exits_map = {cid: overrides.get(cid, "met") for cid in ("P4-a", "P4-b", "P4-c")}
            lm_r8.write_lm_r8_model(
                lt_path, ("SepQ_const", "wbs", True), band_q, exits_map, r8.PREREG_COMMIT, out=lm_json
            )
        if lm_utc is not None:
            for _, stem, quant, seq, mhz in matrix_r8h.LM_HOLDOUT2:
                _write_lm_timing(t_lm, stem, quant, seq, mhz, lm_utc)
        for p in skip_lm:
            if p.exists():
                p.unlink()

        frozen_v = tmp_path / "frozen"
        lockbox7.freeze(
            planned_start=PLANNED_START, out=frozen_v, dry_run=True, seed=0,
            table=t, lm_table=lmt, exit_checks=ex_csv, peripheral=peri_csv,
            calibration=cal_p, lm_calibration=lmcal_p, amendment=amend, protocol_md=proto,
            manifests_dir=man_dir, changes_md=tmp_path / "changes.md",
            timing_images=t_img, timing_missions=t_mis, peak_model_path=peak_csv, composers=_composers(),
            lm_json=lm_json, op_graph_dirs=og_dirs, precomputed_fits=precomputed_fits,
            trained_classes=TRAINED,
        )
        return lmhold2.freeze(
            planned_start=PLANNED_START, out=tmp_path / "frozen_llm", frozen_dir=frozen_v, dry_run=True,
            lm_json=lm_json, lm_calibration=lmcal_p, timing_lm=t_lm, manifests_dir=man_dir,
        )

    run.tmp = tmp_path
    run.band_q = band_q
    run.t_lm = t_lm
    return run


def test_every_manifest_id_is_predicted_for_both_requests(env):
    """10 LM configs x 2 phases x 2 requests = 40 rows; G4-G6 x 2 requests = 6 TOTAL rows; refused rows keep unrestricted."""
    res = env(overrides={"P4-a": "not met"})
    pred = pd.read_csv(env.tmp / "frozen_llm" / "lmhold2_predictions.csv")
    gen = pd.read_csv(env.tmp / "frozen_llm" / "lmgen2_predictions.csv")

    assert len(pred) == 10 * 2 * 2
    assert set(pred["request"]) == {"spec", "timed"}
    assert set(pred["phase"]) == {"prefill", "decode"}
    assert len(pred["id"].unique()) == 10

    totals = gen[gen["label"] == "TOTAL"]
    assert len(totals) == 3 * 2
    assert set(totals["profile"]) == {"G4", "G5", "G6"}
    assert set(totals["request"]) == {"spec", "timed"}

    # Even with P4-a not met (llm_blind_candidate=False -> spec exploratory), unrestricted predictions remain populated
    spec_rows = pred[pred["request"] == "spec"]
    assert (spec_rows["role"] == "exploratory").all()
    assert (spec_rows["pred_unrestricted_mJ_per_token"] > 0.0).all()
    assert np.allclose(spec_rows["band_rel"], math.sinh(env.band_q))


def test_missing_timed_lm_record_keeps_both_requests_as_refused(env):
    """Missing timed LM record keeps 40 rows with timed refused & carrying unrestricted prediction."""
    h21_dec = env.t_lm / "llama-250m_fp32_s256_cpu2400_decode_t4_b1.json"
    res = env(skip_lm=(h21_dec,))
    pred = res["pred"]
    assert len(pred) == 40
    h21_timed = pred[(pred["id"] == "H21") & (pred["request"] == "timed")]
    assert len(h21_timed) == 2
    assert (h21_timed["tier"] == tiers.REFUSE).all()
    assert (h21_timed["role"] == "exploratory").all()
    assert (h21_timed["pred_unrestricted_mJ_per_token"] > 0.0).all()


def test_roles_and_band(env):
    """Config roles follow P4 exits and support tiers; bands use sinh(band_q)."""
    res = env()
    pred = res["pred"]
    for r in pred[pred["request"] == "spec"].itertuples():
        expected = "gated" if r.tier == tiers.BLIND else "exploratory"
        assert r.role == expected, (r.id, r.model, r.tier, r.role)
    assert set(pred[(pred["request"] == "spec") & (pred["model"] == "qwen3-430m")]["tier"]) == {tiers.WIDE}
    assert set(pred[(pred["request"] == "spec") & (pred["model"] != "qwen3-430m")]["tier"]) == {tiers.BLIND}
    assert (pred[pred["request"] == "timed"]["role"] == "gated").all()
    assert np.allclose(pred["band_rel"], math.sinh(env.band_q))

    # Flip P4-c to not met -> calibrated disabled -> timed refused/exploratory
    (env.tmp / "frozen").rename(env.tmp / "frozen_old")
    (env.tmp / "frozen_llm").rename(env.tmp / "frozen_llm_old")
    res_nocal = env(overrides={"P4-c": "not met"})
    pred2 = res_nocal["pred"]
    assert (pred2[pred2["request"] == "timed"]["role"] == "exploratory").all()
    assert (pred2[pred2["request"] == "timed"]["tier"] == tiers.REFUSE).all()


def test_p7_2_status_and_wording(env):
    """No frozen LLM file contains 'sealed' or 'Ruling 82'."""
    env()
    for p in sorted((env.tmp / "frozen_llm").rglob("*")):
        if p.is_file() and p.suffix in (".csv", ".json", ".md", ".txt"):
            text = p.read_text()
            assert "sealed" not in text.lower(), p.name
            assert "ruling 82" not in text.lower(), p.name


def test_lm_young_timing_refused(env):
    """LM timing younger than 24 h at planned_start raises LockboxError."""
    with pytest.raises(lb.LockboxError, match="24 h"):
        env(lm_utc=YOUNG_TIMING_UTC)


# ---------------------------------------------------------------- fix round 1, item E4: model attributes are read directly

class _BareLM:
    """An LM stand-in with the metadata `tiers.lm_context` needs but no `seen_` / `band_source_`."""
    r7_meta_ = {"calibrated_ok": True, "gated_quants": ["fp32", "int8-dynamic"]}
    r8_meta_ = r7_meta_
    band_ = 0.3

    def predict(self, *a, **k):
        return {"prefill_P_W": 5.0, "decode_P_W": 4.0, "prefill_ms_per_token": 10.0, "decode_ms_per_token": 20.0}


def test_missing_seen_attribute_is_an_error_not_a_default():
    with pytest.raises(AttributeError, match="seen_"):
        lmhold2._lm_tier_pair("spec", "llama-250m", "fp32", 256, 2400, 4, _BareLM(), {}, {"llm_blind_candidate": True})


def test_missing_band_source_attribute_is_an_error_not_a_default():
    cfg = ("H21", "llama-250m", "fp32", 256, 2400)
    with pytest.raises(AttributeError, match="band_source_"):
        lmhold2._config_rows(cfg, _BareLM(), {}, {"llm_blind_candidate": True, "llm_calibrated_enabled": True})
