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


# ================================================================== Task 12: scoring (synthetic frozen outputs and synthetic measured cells)

import datetime as dt  # noqa: E402

import data  # noqa: E402
import lmhold  # noqa: E402
import lockbox4  # noqa: E402
import lockbox6  # noqa: E402
import lockbox_checks as checks  # noqa: E402
import r8score  # noqa: E402
import synth_holdout as sh  # noqa: E402

UTC = dt.timezone.utc
FIRST_NS = int(dt.datetime(2026, 12, 12, 0, 0, 0, tzinfo=UTC).timestamp() * 1e9)
FROZEN_NS = FIRST_NS - 3600 * 10**9
LM_PHASES = [{"kind": "idle", "duration_s": 5}, {"kind": "generate", "model": "hf-config:qwen3-430m", "prompt_tokens": 16, "new_tokens": 8}]
LM_MISSION_SEGS = [("sync:start", 1.0, 5.0), ("baseline_A", 1.0, 4.0), ("load_weights", 1.0, 6.0), ("warmup", 1.0, 7.0), ("first:prefill", 1.0, 7.0),
                   ("mission:0:idle", 2.0, 4.0), ("mission:1:generate", 2.0, 8.0), ("done", 0.5, 4.0), ("sync:end", 1.0, 5.0)]


def _lm_pred_rows():
    """Frozen LM rows: H21 (llama-250m fp32 s256 2400) blind-supported / calibrated, H22 (int8-dynamic s128 2000) refused timed, per phase."""
    rows = []
    cfgs = (("H21", "llama-250m", "fp32", 256, 2400, {"spec": ("blind-supported", "gated"), "timed": ("calibrated", "gated")}),
            ("H22", "llama-250m", "int8-dynamic", 128, 2000, {"spec": ("wide", "exploratory"), "timed": ("refuse", "exploratory")}))
    for cid, stem, quant, seq, mhz, req in cfgs:
        for request, (tier, role) in req.items():
            for ph, truth in (("prefill", 2560.0 / seq), ("decode", 40.0)):
                pred = 1.1 * truth
                rows.append({"holdout": "lmhold2", "id": cid, "config_key": f"{stem}|{quant}|{seq}|32|{mhz}|4", "model": stem, "quant": quant, "seq": seq,
                             "gen": 32, "cpu_mhz": mhz, "threads": 4, "group": "llm", "request": request, "phase": ph, "tier": tier, "role": role,
                             "reason": "r", "quote_tier": tier, "quote_reason": "", "pred_ms_per_token": 1.0, "pred_P_W": 5.0, "pred_mJ_per_token": pred,
                             "lo_mJ_per_token": 0.8 * pred, "hi_mJ_per_token": 1.2 * pred, "pred_unrestricted_mJ_per_token": pred,
                             "lo_unrestricted_mJ_per_token": 0.8 * pred, "hi_unrestricted_mJ_per_token": 1.2 * pred, "band_rel": 0.2, "band_source": "lomo",
                             "p7_2_status": "pending" if (request == "timed" and tier == "calibrated") else lmhold.NOT_APPLICABLE, "flags": ""})
    return pd.DataFrame(rows, columns=lmhold.PRED_COLS)


def _gen_pred_rows():
    rows = []
    for request, tier, role, st in (("spec", "blind-supported", "gated", lmhold.NOT_APPLICABLE), ("timed", "calibrated", "gated", "pending")):
        common = {"holdout": "lmgen2", "request": request, "tier": tier, "role": role, "group": "llm", "complete": True, "reason": "", "quote_tier": tier,
                  "E_J_unrestricted": np.nan, "lo_J_unrestricted": np.nan, "hi_J_unrestricted": np.nan, "numbers_from": "frozen", "p7_2_status": st}
        for i, (kind, ee) in enumerate((("idle", 8.0), ("generate", 16.0))):
            rows.append({"profile": "G4", "i": i, "label": f"mission:{i}:{kind}", "kind": kind, "model": None, "imgsz": None, "E_J": ee, "lo_J": 0.9 * ee,
                         "hi_J": 1.1 * ee, "duration_s": 2.0, "Wh": np.nan, "board_J": np.nan, "flags": "", **common})
        rows.append({"profile": "G4", "i": np.nan, "label": "TOTAL", "kind": "TOTAL", "model": None, "imgsz": None, "E_J": 24.0, "lo_J": 20.0, "hi_J": 28.0,
                     "duration_s": 4.0, "Wh": 24 / 3600, "board_J": 24.0, "flags": "", **common})
    g = pd.DataFrame(rows, columns=lmhold2.GEN_COLS)
    g["i"] = g["i"].astype("Int64")
    return g


def _lm_world(tmp_path, monkeypatch, *, frozen_ns=FROZEN_NS, early=False, tiers_ok=True, latest_utc="2026-12-11T00:00:00+00:00"):
    root = tmp_path / "root"
    root.mkdir(parents=True)
    monkeypatch.setenv("ANALYTICS_DATA", str(root))
    t0 = (frozen_ns - 10**9) if early else FIRST_NS
    sh.lm_cell(root, "lmhold2", "h21_r1", "llama-250m", seq=256, gen=32, mhz=2400, repeat=1, t0=t0)
    sh.lm_cell(root, "lmhold2", "h21_r2", "llama-250m", seq=256, gen=32, mhz=2400, repeat=2, t0=FIRST_NS + 10**9)
    sh.lm_cell(root, "lmhold2", "h22_r1", "llama-250m", quant="int8-dynamic", seq=128, gen=32, mhz=2000, repeat=1, t0=FIRST_NS + 2 * 10**9)
    sh.mission_cell(root, "lmhold2", "g4_r1", "G4", LM_PHASES, LM_MISSION_SEGS, t0=FIRST_NS + 3 * 10**9)
    fz = tmp_path / "frozen_llm"
    fz.mkdir(parents=True)
    pred, gen = _lm_pred_rows(), _gen_pred_rows()
    pred.to_csv(fz / lmhold2.PRED_NAME, index=False)
    gen.to_csv(fz / lmhold2.GEN_NAME, index=False)
    pk = []
    for r in pred.itertuples():
        pk.append({"holdout": "lmhold2", "id": r.id, "request": r.request, "phase": r.phase, "tier": r.tier, "role": r.role, "family": "f", "pred_mean_W": 5.0,
                   "r_max_1ms": 2.0, "pred_peak_W": (12.0 if r.phase == "prefill" else 10.0) * (0.9 if r.request == "timed" else 1.0), "p7_2_status": r.p7_2_status})
    for r in gen.drop_duplicates(["profile", "request"]).itertuples():
        pk.append({"holdout": "lmgen2", "id": r.profile, "request": r.request, "phase": "mission", "tier": r.tier, "role": r.role, "family": "f", "pred_mean_W": 6.0,
                   "r_max_1ms": 2.0, "pred_peak_W": 16.0, "p7_2_status": r.p7_2_status})
    pd.DataFrame(pk, columns=lmhold2.PEAK_COLS).to_csv(fz / lmhold2.PEAK_PRED_NAME, index=False)
    rules = {"margin": 0.25, "llm_calibrated_enabled": True, "llm_blind_candidate": True}
    (tmp_path / "rules.json").write_text(json.dumps(rules))
    (tmp_path / "lm_r8_model.json").write_text("{}")
    sha = lmhold2._sha
    vdir = tmp_path / "vision"
    vdir.mkdir()
    (vdir / lockbox7.FILES["manifest"]).write_text('{"v": 1}')
    (tmp_path / "peak_model_r8.csv").write_text("family,kind\n")
    monkeypatch.setattr(lockbox7, "OUT", vdir)
    man = {"schema": lmhold2.SCHEMA, "frozen_at_ns": frozen_ns, "margin": 0.25, "rules": rules, "code": {"commit": "abc123", "files": {}, "dependency_files": {}},
           "rules_file": {"path": str(tmp_path / "rules.json"), "sha256": sha(tmp_path / "rules.json")},
           "lm_model": {"path": str(tmp_path / "lm_r8_model.json"), "sha256": sha(tmp_path / "lm_r8_model.json")},
           "latest_timing_utc": latest_utc,
           "pinned_to_vision_manifest": sha(vdir / lockbox7.FILES["manifest"]),
           "peak_model": {"path": str(tmp_path / "peak_model_r8.csv"), "sha256": sha(tmp_path / "peak_model_r8.csv")},
           "predictions_sha256": sha(fz / lmhold2.PRED_NAME), "gen_predictions_sha256": sha(fz / lmhold2.GEN_NAME),
           "peak_predictions_sha256": sha(fz / lmhold2.PEAK_PRED_NAME)}
    (fz / lmhold2.MANIFEST_NAME).write_text(json.dumps(man))
    cfg = {(r.id, r.request): r.tier for r in pred.itertuples()}
    mis = {("G4", "spec"): "blind-supported", ("G4", "timed"): "calibrated"}
    if not tiers_ok:
        cfg[("H22", "spec")] = "blind-supported"
    monkeypatch.setattr(lmhold2, "recompute_tiers_r8", lambda *a, **k: (cfg, mis))
    monkeypatch.setattr(checks, "check_code", lambda pin, allow: {"changed_files": [], "relation": "same", "config_changed": False, "commit": "x"})
    monkeypatch.setattr(runlog, "append", lambda rec, *a, **k: None)
    monkeypatch.setattr(lockbox7, "EXCLUSIONS", tmp_path / "none.json")
    return fz, tmp_path / "out"


def test_score_refuses_before_the_freeze_and_when_outputs_exist(tmp_path, monkeypatch):
    monkeypatch.setenv("ANALYTICS_DATA", str(tmp_path / "root"))
    with pytest.raises(lb.LockboxError, match="freeze the LLM holdout 2 first"):
        lmhold2.score(frozen=tmp_path / "nope", out=tmp_path / "out")
    fz, out = _lm_world(tmp_path / "w", monkeypatch)
    lmhold2.score(frozen=fz, out=out)
    with pytest.raises(lb.LockboxError, match="scored once"):
        lmhold2.score(frozen=fz, out=out)
    fz, out = _lm_world(tmp_path / "x", monkeypatch)
    with open(fz / lmhold2.PRED_NAME, "a") as fh:
        fh.write("\n")
    with pytest.raises(lb.LockboxError, match="changed since the freeze"):
        lmhold2.score(frozen=fz, out=out)


def test_score_refuses_a_cell_started_before_the_freeze_manifest_time(tmp_path, monkeypatch):
    fz, out = _lm_world(tmp_path, monkeypatch, early=True)
    with pytest.raises(lb.LockboxError, match=r"started before the freeze.*h21_r1"):
        lmhold2.score(frozen=fz, out=out)
    assert not out.exists()


def test_score_aborts_on_a_refusal_correctness_difference_and_writes_nothing(tmp_path, monkeypatch):
    fz, out = _lm_world(tmp_path, monkeypatch, tiers_ok=False)
    with pytest.raises(lb.LockboxError, match="refusal correctness"):
        lmhold2.score(frozen=fz, out=out)
    assert not out.exists()


def test_frames_have_the_r7_columns_and_the_r8_holdout_names(tmp_path, monkeypatch):
    fz, out = _lm_world(tmp_path, monkeypatch)
    res = lmhold2.score(frozen=fz, out=out)
    assert list(res["energy"].columns) == lmhold.ENERGY_COLS
    assert list(res["missions"].columns) == lockbox6.MISSION_FRAME_COLS and list(res["peaks"].columns) == lockbox6.PEAK_FRAME_COLS
    assert set(res["energy"]["holdout"]) == {"lmhold2"} and set(res["missions"]["holdout"]) == {"lmgen2"} and set(res["peaks"]["holdout"]) == {"lmhold2", "lmgen2"}
    for n in ("energy", "missions", "peaks", "refusals"):
        assert (out / f"lmhold2_{n}.csv").is_file()
    assert (out / "lmhold2_score_meta.json").is_file() and (out / "lmhold2.md").is_file()
    e = res["energy"].set_index(["id", "request", "phase"])
    truth = res["truth"].set_index(["model", "quant", "seq"])
    t = float(truth.loc[("llama-250m", "fp32", 256), "decode_mJ_per_token"])
    assert e.loc[("H21", "spec", "decode"), "truth"] == pytest.approx(t) and e.loc[("H21", "spec", "decode"), "ape"] == pytest.approx(abs(1.1 * 40.0 / t - 1))
    assert e.loc[("H21", "spec", "decode"), "n_cells"] == 2 and e.loc[("H22", "timed", "decode"), "role"] == "exploratory"
    m = res["missions"].set_index(["mission", "request"])
    assert m.loc[("G4", "spec"), "truth_J"] == pytest.approx(24.0, abs=0.1) and bool(m.loc[("G4", "spec"), "covered"])
    pk = res["peaks"].set_index(["id", "request"])
    assert (pk.loc[("H21", "spec"), "pred_peak_W"] == 12.0).all() and pk.loc[("H21", "spec"), "covered"].all()   # measured 11 W (prefill spike): the larger phase envelope
    assert not pk.loc[("H21", "timed"), "covered"].any()                                                      # 12 * 0.9 = 10.8 W < 11 W


def test_score_labels_p7_2_per_timed_row(tmp_path, monkeypatch):
    fz, out = _lm_world(tmp_path, monkeypatch)                                       # latest LM record exactly 24 h before the first cell
    res = lmhold2.score(frozen=fz, out=out)
    e = res["energy"].set_index(["id", "request", "phase"])
    assert e.loc[("H21", "timed", "decode"), "p7_2_status"] == "met" and e.loc[("H21", "spec", "decode"), "p7_2_status"] == "not applicable"
    assert res["missions"].set_index(["mission", "request"]).loc[("G4", "timed"), "p7_2_status"] == "met"
    assert (res["peaks"].set_index(["id", "request"]).loc[("H21", "timed"), "p7_2_status"] == "met").all()
    fz, out = _lm_world(tmp_path / "late", monkeypatch, latest_utc="2026-12-11T00:00:01+00:00")
    e = lmhold2.score(frozen=fz, out=out)["energy"].set_index(["id", "request", "phase"])
    assert e.loc[("H21", "timed", "decode"), "p7_2_status"] == "not met"


def test_report_header_says_measured_after_the_freeze(tmp_path, monkeypatch):
    fz, out = _lm_world(tmp_path, monkeypatch)
    lmhold2.score(frozen=fz, out=out)
    text = (out / "lmhold2.md").read_text()
    assert text.startswith(r8.header_line() + "\n") and "measured after the freeze (tag r8-frozen" in text
    for bad in ("sealed", "Ruling 82", "measured before the freeze"):
        assert bad.lower() not in text.lower(), bad
    assert "BATTERY_READY_LLM" in text
    fz, out = _lm_world(tmp_path / "x", monkeypatch)
    monkeypatch.setattr(checks, "check_code", lambda pin, allow: {"changed_files": ["analytics/x.py"], "relation": "same", "config_changed": False, "commit": "x"})
    assert lmhold2.score(allow_code_change=True, frozen=fz, out=out)["label"].startswith("EXPLORATORY")
    assert (out / "lmhold2.md").read_text().startswith(r8.header_line("exploratory") + "\n")


def _ex_file(tmp_path, cells):
    ex = tmp_path / "ex.json"
    ex.write_text(json.dumps({"cells": cells}))
    return ex


def test_score_meta_says_absent_when_there_is_no_exclusions_file(tmp_path, monkeypatch):
    fz, out = _lm_world(tmp_path, monkeypatch)
    lmhold2.score(frozen=fz, out=out)
    assert json.loads((out / "lmhold2_score_meta.json").read_text())["exclusions"] == {"sha256": "absent", "excluded": {}}
    assert "Exclusions file sha256: absent" in (out / "lmhold2.md").read_text()


def test_score_records_the_exclusions_file_sha_and_ids_in_meta_and_report(tmp_path, monkeypatch):
    import hashlib
    fz, out = _lm_world(tmp_path, monkeypatch)
    ex = _ex_file(tmp_path, {"h21_r2": {"reason": "ssh login"}})
    monkeypatch.setattr(lockbox7, "EXCLUSIONS", ex)
    lmhold2.score(frozen=fz, out=out)
    sha = hashlib.sha256(ex.read_bytes()).hexdigest()
    assert json.loads((out / "lmhold2_score_meta.json").read_text())["exclusions"] == {"sha256": sha, "excluded": {"h21_r2": "ssh login"}}
    text = (out / "lmhold2.md").read_text()
    assert sha in text and "h21_r2 (ssh login)" in text


@pytest.mark.parametrize("entry", [{}, {"reason": ""}, {"reason": "  "}, None])
def test_score_refuses_an_exclusion_without_a_reason(tmp_path, monkeypatch, entry):
    fz, out = _lm_world(tmp_path, monkeypatch)
    monkeypatch.setattr(lockbox7, "EXCLUSIONS", _ex_file(tmp_path, {"h21_r2": entry}))
    with pytest.raises(lb.LockboxError, match="reason"):
        lmhold2.score(frozen=fz, out=out)
    assert not out.exists()


def test_score_refuses_an_exclusion_naming_an_unknown_cell(tmp_path, monkeypatch):
    fz, out = _lm_world(tmp_path, monkeypatch)
    monkeypatch.setattr(lockbox7, "EXCLUSIONS", _ex_file(tmp_path, {"l7_c01": {"reason": "wrong set"}}))
    with pytest.raises(lb.LockboxError, match="l7_c01"):
        lmhold2.score(frozen=fz, out=out)
    assert not out.exists()


def test_score_refuses_a_changed_vision_manifest_or_peak_model(tmp_path, monkeypatch):
    fz, out = _lm_world(tmp_path / "a", monkeypatch)
    (lockbox7.OUT / lockbox7.FILES["manifest"]).write_text('{"v": 2}')
    with pytest.raises(lb.LockboxError, match="vision manifest"):
        lmhold2.score(frozen=fz, out=out)
    assert not out.exists()
    fz, out = _lm_world(tmp_path / "b", monkeypatch)
    (tmp_path / "b" / "peak_model_r8.csv").write_text("family,kind\nx,y\n")
    with pytest.raises(lb.LockboxError, match="peak model"):
        lmhold2.score(frozen=fz, out=out)
    assert not out.exists()


def test_score_cli(tmp_path, monkeypatch, capsys):
    fz, out = _lm_world(tmp_path, monkeypatch)
    monkeypatch.setattr(lmhold2, "OUT", fz)
    monkeypatch.setattr(lmhold2, "SCORE_OUT", out)
    assert lmhold2.main(["score"]) == 0 and "confirmatory" in capsys.readouterr().out
    assert lmhold2.main(["score"]) == 1 and "scored once" in capsys.readouterr().err


def test_the_frozen_llm_tiers_recompute_to_themselves_on_a_real_dry_run_freeze(env):
    """Freeze both (dry run), then `recompute_tiers_r8` on the written files equals the frozen tiers (refusal correctness cannot fire on a clean freeze)."""
    env()
    fz = env.tmp / "frozen_llm"
    man = json.loads((fz / lmhold2.MANIFEST_NAME).read_text())
    pred, gen = pd.read_csv(fz / lmhold2.PRED_NAME), pd.read_csv(fz / lmhold2.GEN_NAME)
    cfg, mis = lmhold2.recompute_tiers_r8(man, pred, gen, vision_frozen=env.tmp / "frozen", timing_lm=env.t_lm)
    assert cfg == {(r.id, r.request): r.tier for r in pred.drop_duplicates(["id", "request"]).itertuples()}
    assert mis == {(r.profile, r.request): r.tier for r in gen.drop_duplicates(["profile", "request"]).itertuples()}


def test_the_freeze_records_the_lm_timing_files_and_the_vision_manifest_sha(env):
    env()
    fz = env.tmp / "frozen_llm"
    man = json.loads((fz / lmhold2.MANIFEST_NAME).read_text())
    rec = man["timing_lm"]
    assert rec["dir"] == str(env.t_lm) and rec["files"]
    for name, f in rec["files"].items():
        assert f["sha256"] == lmhold2._sha(env.t_lm / name)
    assert man["pinned_to_vision_manifest"] == lmhold2._sha(env.tmp / "frozen" / lockbox7.FILES["manifest"])


def _recompute(env):
    fz = env.tmp / "frozen_llm"
    man = json.loads((fz / lmhold2.MANIFEST_NAME).read_text())
    pred, gen = pd.read_csv(fz / lmhold2.PRED_NAME), pd.read_csv(fz / lmhold2.GEN_NAME)
    return lmhold2.recompute_tiers_r8(man, pred, gen, vision_frozen=env.tmp / "frozen", timing_lm=env.t_lm)


def test_a_changed_or_missing_lm_timing_file_refuses_the_score(env):
    env()
    _recompute(env)                                                                   # the unchanged set passes
    f = sorted(env.t_lm.glob("*.json"))[0]
    keep = f.read_text()
    d = json.loads(keep)
    d["latency_ms_per_frame"]["mean"] = float(d["latency_ms_per_frame"]["mean"]) + 1.0
    f.write_text(json.dumps(d))
    with pytest.raises(lb.LockboxError, match="timing"):
        _recompute(env)
    f.write_text(keep)
    _recompute(env)
    f.unlink()
    with pytest.raises(lb.LockboxError, match="timing"):
        _recompute(env)


def test_score_refuses_an_excluded_cell_that_started_before_the_freeze(tmp_path, monkeypatch):
    """Freeze-before-measure covers every holdout-2 cell, excluded ones too (pre-freeze review B, minor 2)."""
    fz, out = _lm_world(tmp_path, monkeypatch, early=True)
    monkeypatch.setattr(lockbox7, "EXCLUSIONS", _ex_file(tmp_path, {"h21_r1": {"reason": "excluded, but measured early"}}))
    with pytest.raises(lb.LockboxError, match=r"started before the freeze.*h21_r1"):
        lmhold2.score(frozen=fz, out=out)
    assert not out.exists()


def test_default_timing_lm_is_under_the_data_root():
    """The fallback folder resolves (pre-freeze review B, minor 1: it called a settings function that does not exist)."""
    import settings
    assert lmhold2.DEFAULT_TIMING_LM() == settings.data_root() / "r8" / "timing" / "r8_d1" / "lm_holdout2"
