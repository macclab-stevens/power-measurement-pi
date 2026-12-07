"""Tests for R8 LM model (`lm_r8`): SepQuant decode, wbs prefill, seq power, nested LOMO, and refit-checked JSON."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import lm
import lm_r8 as lmr8
import mission
import mode_a
import tiers

REPO = Path(__file__).resolve().parents[2]
R7_LM_TABLE = REPO / "analytics" / "reports" / "r7" / "lm_table.csv"
EVIDENCE_SUMMARY = REPO / "docs" / "review" / "r8-evidence" / "nested_cv_summary.json"
EVIDENCE_CSV = REPO / "docs" / "review" / "r8-evidence" / "nested_cv_lm.csv"
RAW_LT = pd.read_csv(R7_LM_TABLE)
LT = RAW_LT[RAW_LT["quant"].isin(lm.GATED_QUANTS)].reset_index(drop=True)


def test_combo_grid():
    assert len(lmr8.COMBOS) == 12
    assert lmr8.COMBOS[0] == ("L1", "L1", False)
    assert lmr8.COMBOS[-1] == ("SepQ_L", "wbs", True)


def test_nested_lm_reproduces_the_evidence():
    ev = json.loads(EVIDENCE_SUMMARY.read_text())["lm"]
    nb = ev["nested_balanced"]
    n = lmr8.nested_lm(LT)
    s = n.stats
    for key in (
        "dec_ms_md_pct",
        "dec_mJ_md_pct",
        "pre_ms_md_pct",
        "pre_mJ_md_pct",
        "p90_e_pct",
        "r_pref_dec_log",
    ):
        assert s[key] == pytest.approx(nb[key], rel=1e-6, abs=1e-9), key
    assert [(m, str(c)) for m, c in n.picks] == [tuple(p) for p in ev["picks_balanced"]]

    ev_rows = pd.read_csv(EVIDENCE_CSV)
    pred_df = LT[["model", "quant", "seq", "cpu_mhz"]].copy()
    for col in lmr8.PRED_COLUMNS:
        pred_df[f"got_{col}"] = n.pred[col]
    merged = pred_df.merge(ev_rows, on=["model", "quant", "seq", "cpu_mhz"], how="inner")
    assert len(merged) == len(LT) == len(ev_rows)
    for col in lmr8.PRED_COLUMNS:
        assert merged[f"got_{col}"].to_numpy() == pytest.approx(merged[f"pred_nested_{col}"].to_numpy(), rel=1e-6), col

    p4 = lmr8.lm_p4_stats(n)
    assert p4["P4-a"] <= 10.0 and p4["P4-b"] <= 15.0
    assert str(lmr8.select_final_lm(LT)) == ev["optimistic_winner"]
    # Passing the raw table (with bf16 exploratory rows) filters to gated rows identically.
    n_raw = lmr8.nested_lm(RAW_LT)
    assert n_raw.stats == pytest.approx(s)
    assert lmr8.select_final_lm(RAW_LT) == lmr8.select_final_lm(LT)


def test_lm_band_k_is_the_stem_count(monkeypatch):
    ev = json.loads(EVIDENCE_SUMMARY.read_text())["lm"]
    nb = ev["nested_balanced"]
    calls = []
    real = mode_a.conformal_halfwidth
    monkeypatch.setattr(
        mode_a,
        "conformal_halfwidth",
        lambda r, w, alpha=0.1, n_folds=None: calls.append(n_folds) or real(r, w, alpha, n_folds),
    )
    n = lmr8.nested_lm(LT)
    q = lmr8.lm_band(n, LT)
    assert calls == [len(ev["picks_balanced"])]
    assert q == pytest.approx(nb["qcf_k5"], rel=1e-6, abs=1e-9)
    assert math.sinh(q) * 100.0 == pytest.approx(nb["hw_k5_pct"], rel=1e-6, abs=1e-9)


def test_lm_band_weights_one_over_cells_of_stem():
    # 11 stems with unequal cell counts: s0 has 1 row (large residual), s1..s10 have 20 rows each (small residual).
    # At K=11, level = 0.9 * (1 + 1/11) = 0.9818: unweighted rows would stay in the 0.05 bulk, while 1/cells_of_stem gives s0 1/11 weight.
    rows = []
    pred_de, pred_pe = [], []
    specs = [("s0", 1, 0.50)] + [(f"s{i}", 20, 0.05) for i in range(1, 11)]
    for stem, n_rows, log_res in specs:
        for _ in range(n_rows):
            rows.append(
                {
                    "model": stem,
                    "quant": "fp32",
                    "decode_mJ_per_token": math.exp(log_res) * 100.0,
                    "prefill_mJ_per_token": math.exp(log_res) * 50.0,
                }
            )
            pred_de.append(100.0)
            pred_pe.append(50.0)
    df = pd.DataFrame(rows)
    nested = lmr8.NestedLM(
        pred={"decode_mJ_per_token": np.array(pred_de), "prefill_mJ_per_token": np.array(pred_pe)},
        picks=[],
        stats={},
    )
    log_r = np.abs(
        np.log(
            np.concatenate([df["decode_mJ_per_token"], df["prefill_mJ_per_token"]])
            / np.concatenate([nested.pred["decode_mJ_per_token"], nested.pred["prefill_mJ_per_token"]])
        )
    )
    cells_per_stem = np.concatenate([2.0 * df.groupby("model")["model"].transform("size").to_numpy(float)] * 2)
    w_stem = 1.0 / cells_per_stem
    expected = mode_a.conformal_halfwidth(log_r, w_stem, alpha=0.1, n_folds=len(specs))
    unweighted = mode_a.conformal_halfwidth(log_r, np.ones_like(log_r), alpha=0.1, n_folds=len(specs))
    got = lmr8.lm_band(nested, df)
    assert got == pytest.approx(expected, rel=1e-12, abs=1e-12)
    assert got != pytest.approx(unweighted, rel=1e-3, abs=1e-3)


def test_outer_pick_ignores_the_held_out_stem():
    lt2 = LT.copy()
    m = "tinyllama-1.1b"
    idx = lt2["model"] == m
    for c in (
        "decode_ms_per_token",
        "decode_mJ_per_token",
        "prefill_ms_per_token",
        "prefill_mJ_per_token",
        "decode_P_W",
        "prefill_P_W",
    ):
        lt2.loc[idx, c] = lt2.loc[idx, c] * 10.0
    assert lmr8.outer_pick_lm(lt2, m) == lmr8.outer_pick_lm(LT, m)


def test_seq_power_design_and_prefill_mdape():
    X_pre_off = lmr8._power_design(LT, "prefill", False)
    X_pre_on = lmr8._power_design(LT, "prefill", True)
    assert X_pre_on.shape == (len(LT), X_pre_off.shape[1] + 2)
    np.testing.assert_array_equal(X_pre_on[:, : X_pre_off.shape[1]], X_pre_off)
    v2f = LT["v2f"].to_numpy(float)
    i8 = LT["is_int8"].to_numpy(float)
    ls = np.log(LT["seq"].to_numpy(float))
    np.testing.assert_allclose(X_pre_on[:, -2], (1.0 - i8) * v2f * ls, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(X_pre_on[:, -1], i8 * v2f * ls, rtol=1e-12, atol=1e-12)

    np.testing.assert_array_equal(
        lmr8._power_design(LT, "decode", True),
        lmr8._power_design(LT, "decode", False),
    )

    off = lmr8.LMR8Model().fit(LT, ("SepQ_const", "wbs", False)).predict_table(LT)
    on = lmr8.LMR8Model().fit(LT, ("SepQ_const", "wbs", True)).predict_table(LT)
    mdape = lambda p: float(np.median(np.abs(p["prefill_P_W"] / LT["prefill_P_W"] - 1.0)))  # noqa: E731
    assert mdape(on) < mdape(off)


def test_state_roundtrip_and_refit_check(tmp_path):
    table_copy = tmp_path / "lm_table.csv"
    table_copy.write_text(R7_LM_TABLE.read_text())
    out = lmr8.write_lm_r8_model(
        table_copy,
        ("SepQ_const", "wbs", True),
        0.3341,
        {"P4-a": "met", "P4-b": "met", "P4-c": "met"},
        "abc",
        out=tmp_path / "m.json",
    )
    meta = json.loads(out.read_text())
    assert meta["schema"] == "r8-lm-1"
    assert meta["combo"] == ["SepQ_const", "wbs", True]
    assert meta["band_q"] == pytest.approx(0.3341)
    m_direct = lmr8.LMR8Model.from_state(meta["coefficients"])
    assert math.isnan(m_direct.band_)

    m = lmr8.load_lm_r8(out)
    assert m is not None
    assert m.r7_meta_ is m.r8_meta_
    assert m.r7_meta_["calibrated_ok"] is True
    assert set(m.r7_meta_["gated_quants"]) == {"fp32", "int8-dynamic"}
    assert m.band_ == pytest.approx(math.sinh(0.3341))
    assert m.band_source_ == "lomo"
    assert not any(q == "bf16" for _, q in m.seen_)
    pd.testing.assert_frame_equal(
        m.predict_table(LT),
        lmr8.LMR8Model().fit(LT, ("SepQ_const", "wbs", True)).predict_table(LT),
        rtol=1e-9,
    )

    doc = json.loads(out.read_text())
    doc["threads"] = 8
    out.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="threads"):
        lmr8.load_lm_r8(out)

    doc = json.loads(out.read_text())
    doc["threads"] = meta["threads"]
    doc["gated_quants"] = ["fp32"]
    out.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="gated_quants"):
        lmr8.load_lm_r8(out)

    doc = json.loads(out.read_text())
    doc["gated_quants"] = meta["gated_quants"]
    doc["coefficients"]["decode_coef"][0] *= 1.01
    out.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="refit"):
        lmr8.load_lm_r8(out)

    # Restoring JSON and mutating table triggers sha256 error.
    out.write_text(json.dumps(meta))
    table_copy.write_text(table_copy.read_text() + "\n")
    with pytest.raises(ValueError, match="sha256"):
        lmr8.load_lm_r8(out)

    assert lmr8.load_lm_r8(tmp_path / "missing.json") is None

    # write_lm_r8_model records the fitted threads_, not a hard-coded 4.
    df8 = RAW_LT.copy()
    df8["threads"] = 8
    t8 = tmp_path / "lm_table_8.csv"
    df8.to_csv(t8, index=False)
    out8 = lmr8.write_lm_r8_model(
        t8,
        ("SepQ_const", "wbs", True),
        0.3341,
        {"P4-a": "met", "P4-b": "met", "P4-c": "met"},
        "abc",
        out=tmp_path / "m8.json",
    )
    assert json.loads(out8.read_text())["threads"] == 8
    m8 = lmr8.load_lm_r8(out8)
    assert m8 is not None and m8.threads_ == 8


def test_predict_is_compatible_with_mission_compose(tmp_path):
    with pytest.raises(ValueError, match="before fit"):
        lmr8.LMR8Model().predict("qwen3-0.25b", "fp32", 128, 2400)

    m = lmr8.LMR8Model().fit(LT, ("SepQ_const", "wbs", True)).set_band(0.3, "lomo")
    r = m.predict("qwen3-0.25b", "fp32", 128, 2400)
    assert set(r) >= {
        "prefill_ms_per_token",
        "prefill_P_W",
        "prefill_mJ_per_token",
        "decode_ms_per_token",
        "decode_P_W",
        "decode_mJ_per_token",
        "seq",
    }

    table_copy = tmp_path / "lm_table.csv"
    table_copy.write_text(R7_LM_TABLE.read_text())
    out = lmr8.write_lm_r8_model(
        table_copy,
        ("SepQ_const", "wbs", True),
        0.3341,
        {"P4-a": "met", "P4-b": "met", "P4-c": "met"},
        "abc",
        out=tmp_path / "m.json",
    )
    loaded = lmr8.load_lm_r8(out)
    ctx = tiers.lm_context(loaded, {}, 2400)
    assert ctx["lm_has_data"] is True and ctx["lm_calibrated_ok"] is True

    profile = {
        "rig": "nov2026",
        "cpu_mhz": 2400,
        "fan_mode": "full",
        "phases": [
            {
                "kind": "generate",
                "model": "qwen3-0.25b",
                "quant": "fp32",
                "prompt_tokens": 128,
                "new_tokens": 32,
                "gap_s": 0.0,
                "requests": 1,
            }
        ],
    }
    res = mission.compose(profile, {}, {}, mission.Idle(4.0, 4.0, 4.0), lm=loaded)
    assert res["complete"] is True and res["E_J"] > 0.0
