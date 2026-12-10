"""Language-model analytics (lm.py): config descriptors, lm_table from synthetic LM cells, the LMModel fit on
synthetic cells with known coefficients, the `generate` mission phase and its unsupported path."""
import json
import math
import warnings

import numpy as np
import pandas as pd
import pytest

import data
import derive
import lm
import mission
import tables
from conftest import make_cell
from mission import Idle

T0 = 1_000_000_000


# ------------------------------------------------------------------ descriptors

def test_param_counts_match_published_sizes():
    for name, want in (("smollm2-135m", 134.5e6), ("smollm2-360m", 361.8e6), ("qwen2.5-0.5b", 494.0e6),
                       ("tinyllama-1.1b", 1100.0e6), ("gemma-3-270m", 268.1e6)):
        assert lm.describe(name, "fp32", 64)["params"] == pytest.approx(want, rel=0.02), name


def test_kv_bytes_per_token_formula_and_dtypes():
    cfg = lm.load_config("smollm2-135m")          # 30 layers, 3 KV heads, head_dim 64
    d = lm.describe("smollm2-135m", "fp32", 100)
    assert d["kv_bytes_per_token"] == 2 * cfg["num_hidden_layers"] * cfg["num_key_value_heads"] * 64 * 4
    assert d["kv_bytes"] == 100 * d["kv_bytes_per_token"]            # full attention: linear in seq
    assert lm.describe("smollm2-135m", "bf16", 100)["kv_bytes"] == pytest.approx(d["kv_bytes"] / 2)
    assert lm.describe("smollm2-135m", "int8-dynamic", 100)["kv_bytes"] == d["kv_bytes"]   # the cache stays fp32


def test_gemma_sliding_layers_cap_the_kv_cache():
    # 18 layers, pattern 6: layers 5, 11, 17 are global (3), 15 are local with window 512; 1 KV head x 256 x fp32
    per = 2 * 1 * 256 * 4
    assert lm.describe("gemma-3-270m", "fp32", 100)["kv_bytes"] == 18 * 100 * per
    assert lm.describe("gemma-3-270m", "fp32", 2000)["kv_bytes"] == (3 * 2000 + 15 * 512) * per


def test_weight_bytes_by_quant():
    f = lm.describe("smollm2-135m", "fp32", 64)
    b = lm.describe("smollm2-135m", "bf16", 64)
    i = lm.describe("smollm2-135m", "int8-dynamic", 64)
    assert b["weight_bytes"] == pytest.approx(f["weight_bytes"] / 2, rel=0.01)
    assert i["weight_bytes"] == pytest.approx(f["weight_bytes"] / 4, rel=0.02)
    assert f["resident_bytes"] == pytest.approx(4 * f["params"])
    assert i["resident_bytes"] > i["weight_bytes"]                    # fp32 embedding table stays resident


def test_macs_per_token_grow_with_seq_and_decode_attention_at_full_context():
    a, b = lm.describe("smollm2-135m", "fp32", 64), lm.describe("smollm2-135m", "fp32", 512)
    assert b["macs_per_token"] > a["macs_per_token"] > a["dense_macs_per_token"]
    assert b["dense_macs_per_token"] == a["dense_macs_per_token"]
    cfg = lm.load_config("smollm2-135m")
    L, nh, hd = cfg["num_hidden_layers"], cfg["num_attention_heads"], 64
    assert b["attn_term"] == pytest.approx(nh * L * (512 + 1) / 2)                     # mean causal context of a prefill token
    assert b["macs_per_token"] == pytest.approx(b["dense_macs_per_token"] + 2 * nh * hd * L * (512 + 1) / 2)
    assert b["decode_macs"] == pytest.approx(b["dense_macs_per_token"] + 2 * nh * hd * L * 512)   # one token at context seq

def test_unknown_config_and_quant_raise():
    with pytest.raises(ValueError, match="no HF config"):
        lm.load_config("nope")
    with pytest.raises(ValueError, match="quant"):
        lm.describe("smollm2-135m", "fp16", 64)


# ------------------------------------------------------------------ lm_table from synthetic cells

def _lm_rows(mode, frames, E_each, dur_each):
    rows = [{"phase": mode, "iter": str(k), "step": "forward", "n_samples": 10, "n_finite": 10,
             "mean_P_W": E_each / dur_each, "ctx_read_frac": 0.0, "t_start_s": 10.0 * k,
             "t_end_s": 10.0 * k + dur_each / 1000.0, "dur_ms": dur_each, "E_mJ": E_each} for k in frames]
    return rows


def _cell(root, cid, model="hf-config:smollm2-135m", quant="fp32", seq=64, gen=16, mhz=2400, threads=4,
          pre=(4000.0, 800.0), dec=(300.0, 50.0), lat=True, repeat=0, source="v3"):
    """A synthetic LM cell: prefill frames (E mJ, dur ms) and decode frames; run_meta latency from the same durations."""
    rows = _lm_rows("prefill", [1, 2, 3], *pre) + _lm_rows("decode", [1, 2, 3], *dec)
    meta = {"task": "lm", "model": model, "modes": ["prefill", "decode"], "seq_len": seq, "gen_tokens": gen,
            "quant": quant, "threads": threads, "cpu_mhz_pinned": mhz, "variant": model, "executed_dtype": "float32",
            "imgsz": None}
    if lat:
        meta["latency_ms_per_mode"] = {"prefill": {"mean": pre[1], "median": pre[1], "p95": pre[1], "n": 3},
                                       "decode": {"mean": dec[1], "median": dec[1], "p95": dec[1], "n": 3}}
    return make_cell(root, source, cid, meta=meta, phase_rows=rows,
                     index={"model_key": model.split(":")[-1], "repeat": repeat})


def _catalogue(root):
    cat = data.catalogue(root)
    return cat, derive.derive_all(cat)


def test_lm_table_one_row_per_configuration(tmp_path):
    _cell(tmp_path, "a0", pre=(4000.0, 800.0), dec=(300.0, 50.0), repeat=0)
    _cell(tmp_path, "a1", pre=(4400.0, 880.0), dec=(320.0, 60.0), repeat=1)           # same configuration, repeat
    _cell(tmp_path, "b0", quant="bf16", mhz=1500)
    cat, der = _catalogue(tmp_path)
    t = lm.lm_table(cat, der)
    assert len(t) == 2
    r = t[(t["quant"] == "fp32")].iloc[0]
    assert (r["model"], r["seq"], r["gen"], r["cpu_mhz"], r["threads"], r["n_cells"]) == ("smollm2-135m", 64, 16, 2400, 4, 2)
    # prefill: per token = per forward / seq; decode: one token per frame
    assert r["prefill_ms_per_token"] == pytest.approx(840.0 / 64)
    assert r["prefill_mJ_per_token"] == pytest.approx(4200.0 / 64)
    assert r["decode_ms_per_token"] == pytest.approx(55.0)
    assert r["decode_mJ_per_token"] == pytest.approx(310.0)
    assert r["prefill_P_W"] == pytest.approx(4200.0 / 840.0, rel=0.02) and r["decode_P_W"] == pytest.approx(310.0 / 55.0, rel=0.02)
    d = lm.describe("smollm2-135m", "fp32", 64)
    assert r["weight_bytes"] == d["weight_bytes"] and r["kv_bytes"] == d["kv_bytes"] and r["params"] == d["params"]
    assert r["layers"] == 30 and r["hidden"] == 576 and r["kv_bytes_per_token"] == d["kv_bytes_per_token"]
    assert r["cpu_ghz"] == 2.4 and r["is_int8"] == 0 and r["v2f"] == pytest.approx(tables.vcore_v(2400.0) ** 2 * 2.4)


def test_lm_table_excludes_old_rig_cells_without_per_mode_latency_and_warns(tmp_path):
    _cell(tmp_path, "good")
    _cell(tmp_path, "old", model="minigpt", lat=False)
    cat, der = _catalogue(tmp_path)
    with pytest.warns(UserWarning, match=r"1 LM cell.*latency_ms_per_mode"):
        t = lm.lm_table(cat, der)
    assert list(t["model"]) == ["smollm2-135m"]


def test_lm_table_ignores_image_cells_and_is_empty_without_lm_cells(tmp_path):
    make_cell(tmp_path, "v3", "img", phase_rows=_lm_rows("forward", [1, 2], 100.0, 20.0))
    cat, der = _catalogue(tmp_path)
    t = lm.lm_table(cat, der)
    assert t.empty and list(t.columns) == lm.TABLE_COLUMNS


# ------------------------------------------------------------------ the model on synthetic cells

TRUE = {"a": 3.0e-9, "b": 4.0e-9, "c": 2.0, "d": 6.0e-9, "e": 2.0e-4, "f": 5.0}   # ms per (byte or MAC or element / GHz)
POWER = {"decode": (3.0, 1.2, -0.15, 0.4), "prefill": (4.0, 2.0, -0.10, 0.3)}      # w0, w1 v2f, w2 v2f log(wb/macs), w3 int8


def _synthetic_table(models=("smollm2-135m", "smollm2-360m", "qwen2.5-0.5b", "tinyllama-1.1b", "gemma-3-270m"),
                     quants=("fp32", "int8-dynamic", "bf16"), seqs=(32, 128, 512), clocks=(1500, 2000, 2400)):
    rows = []
    for m in models:
        for q in quants:
            for s in seqs:
                for mhz in clocks:
                    rows.append(lm.table_row(m, q, s, 16, mhz, 4))
    t = pd.DataFrame(rows)
    ghz = t["cpu_ghz"]
    t["decode_ms_per_token"] = TRUE["a"] * t["weight_bytes"] / ghz + TRUE["b"] * t["kv_bytes"] / ghz + TRUE["c"]
    t["prefill_ms_per_token"] = TRUE["d"] * t["macs_per_token"] / ghz + TRUE["e"] * t["attn_term"] / ghz + TRUE["f"]
    for ph, mac in (("decode", "decode_macs"), ("prefill", "macs_per_token")):
        w0, w1, w2, w3 = POWER[ph]
        t[f"{ph}_P_W"] = w0 + w1 * t["v2f"] + w2 * t["v2f"] * np.log(t["weight_bytes"] / t[mac]) + w3 * t["is_int8"]
        t[f"{ph}_mJ_per_token"] = t[f"{ph}_ms_per_token"] * t[f"{ph}_P_W"]
    return t


def test_fit_recovers_synthetic_coefficients():
    t = _synthetic_table()
    m = lm.LMModel().fit(t, params={"alpha": 1e-9})
    got = m.coefficients()
    for k, v in TRUE.items():
        assert got[k] == pytest.approx(v, rel=1e-4), k
    p = m.predict_table(t)
    for col in ("decode_ms_per_token", "prefill_ms_per_token", "decode_P_W", "prefill_P_W", "decode_mJ_per_token", "prefill_mJ_per_token"):
        np.testing.assert_allclose(p[col], t[col], rtol=1e-3, err_msg=col)


def test_predict_by_name_matches_table_row():
    t = _synthetic_table()
    m = lm.LMModel().fit(t, params={"alpha": 1e-9})
    r = t[(t["model"] == "qwen2.5-0.5b") & (t["quant"] == "bf16") & (t["seq"] == 128) & (t["cpu_mhz"] == 2000)].iloc[0]
    p = m.predict("qwen2.5-0.5b", "bf16", 128, 2000, 4)
    assert p["decode_ms_per_token"] == pytest.approx(r["decode_ms_per_token"], rel=1e-3)
    assert p["prefill_mJ_per_token"] == pytest.approx(r["prefill_mJ_per_token"], rel=1e-3)


def test_lomo_leaves_each_model_out_and_is_exact_on_noise_free_data():
    t = _synthetic_table(models=("smollm2-135m", "smollm2-360m", "qwen2.5-0.5b", "tinyllama-1.1b"))
    r = lm.LMModel.lomo(t, params={"alpha": 1e-9})
    assert set(r["model"]) == set(t["model"])
    assert (r["ape_decode_ms"].max() < 0.02) and (r["ape_prefill_ms"].max() < 0.02)
    with pytest.raises(ValueError, match="two models"):
        lm.LMModel.lomo(t[t["model"] == "smollm2-135m"])


def test_fit_refuses_empty_nonpositive_and_mixed_threads():
    t = _synthetic_table(models=("smollm2-135m",), quants=("fp32",))
    with pytest.raises(ValueError):
        lm.LMModel().fit(t.iloc[:0])
    bad = t.copy()
    bad.loc[bad.index[0], "decode_ms_per_token"] = -1.0
    with pytest.raises(ValueError, match="positive"):
        lm.LMModel().fit(bad)
    mixed = t.copy()
    mixed.loc[mixed.index[0], "threads"] = 2
    with pytest.raises(ValueError, match="threads"):
        lm.LMModel().fit(mixed)


def test_predict_before_fit_raises():
    with pytest.raises(ValueError, match="before fit"):
        lm.LMModel().predict("smollm2-135m", "fp32", 64, 2400, 4)


# ------------------------------------------------------------------ the generate phase

class FakeLM:
    """A fitted-LMModel stand-in with hand-set per-token prefill / decode time (ms) and power (W), 10 % band."""
    band_ = 0.10
    band_source_ = "lomo"

    def predict(self, model, quant, seq, cpu_mhz, threads=4):
        return {"prefill_ms_per_token": 10.0, "decode_ms_per_token": 50.0, "prefill_P_W": 6.0, "decode_P_W": 5.0,
                "prefill_mJ_per_token": 60.0, "decode_mJ_per_token": 250.0, "seq": seq}


def _prof(*phases, cpu=2400):
    return {"rig": "nov2026", "cpu_mhz": cpu, "fan_mode": "full", "phases": list(phases)}


def _gen(**kw):
    return {"kind": "generate", "model": "smollm2-135m", "quant": "fp32", "prompt_tokens": 100, "new_tokens": 20,
            "gap_s": 2.0, "requests": 3, **kw}


IDLE = Idle(4.0, 4.0, 4.0)


def test_generate_arithmetic():
    r = mission.compose(_prof(_gen()), {}, {}, IDLE, lm=FakeLM())
    # per request: prefill 100 x 60 mJ + decode 20 x 250 mJ = 11 J; 3 requests = 33 J; 3 gaps of 2 s at 4 W = 24 J
    assert r["E_J"] == pytest.approx(33.0 + 24.0)
    assert r["complete"] and r["flags"] == []
    assert r["duration_s"] == pytest.approx(3 * (100 * 0.010 + 20 * 0.050) + 3 * 2.0)
    ph = r["phases"][0]
    assert ph["kind"] == "generate" and ph["E_J"] == pytest.approx(57.0) and ph["lo_J"] < 57.0 < ph["hi_J"]
    assert ph["tier"] == "blind"


def test_generate_calibrated_by_measured_tokens_per_second():
    # decode at 40 tok/s = 25 ms per token at the predicted 5 W = 125 mJ per token; prefill at 200 tok/s = 5 ms at 6 W = 30 mJ
    r = mission.compose(_prof(_gen(tokens_per_s=40.0, prefill_tokens_per_s=200.0, gap_s=0.0, requests=2)), {}, {}, IDLE, lm=FakeLM())
    assert r["E_J"] == pytest.approx(2 * (100 * 0.030 + 20 * 0.125))
    assert r["duration_s"] == pytest.approx(2 * (100 * 0.005 + 20 * 0.025))
    assert r["phases"][0]["tier"] == "calibrated"
    r2 = mission.compose(_prof(_gen(tokens_per_s=40.0, gap_s=0.0, requests=1)), {}, {}, IDLE, lm=FakeLM())
    assert r2["E_J"] == pytest.approx(100 * 0.060 + 20 * 0.125)        # prefill stays predicted


def test_generate_decode_context_is_the_mean_over_the_new_tokens():
    seen = []

    class Spy(FakeLM):
        def predict(self, model, quant, seq, cpu_mhz, threads=4):
            seen.append(seq)
            return super().predict(model, quant, seq, cpu_mhz, threads)

    mission.compose(_prof(_gen(prompt_tokens=100, new_tokens=21, requests=1)), {}, {}, IDLE, lm=Spy())
    assert seen == [100, 110]            # prefill at the prompt length; decode at the mean context 100 + (21 - 1) / 2


def test_generate_unsupported_without_lm_data():
    r = mission.compose(_prof({"kind": "idle", "duration_s": 10}, _gen()), {}, {}, IDLE)
    assert r["complete"] is False
    assert r["E_J"] == pytest.approx(40.0)                              # only the idle phase is counted
    g = r["phases"][1]
    assert g["E_J"] is None and g["reason"] == "no LM training data"
    assert any("generate" in f and "no LM training data" in f for f in r["flags"])


def test_generate_validation():
    ok = _prof(_gen())
    mission.validate_profile(ok)
    for bad, msg in (({"quant": "int8"}, "quant"), ({"quant": "fp16"}, "quant"), ({"model": ""}, "model"),
                     ({"prompt_tokens": 0}, "prompt_tokens"), ({"new_tokens": -1}, "new_tokens"),
                     ({"requests": 0}, "requests"), ({"gap_s": -1}, "gap_s"), ({"tokens_per_s": 0}, "tokens_per_s")):
        with pytest.raises(ValueError, match=msg):
            mission.validate_profile(_prof(_gen(**bad)))
    mission.validate_profile(_prof(_gen(quant="int8-dynamic")))
    mission.validate_profile(_prof(_gen(quant="bf16")))
    mission.validate_profile(_prof({k: v for k, v in _gen().items() if k != "quant"}))      # absent means fp32


def test_image_quant_and_lm_quant_stay_distinct():
    with pytest.raises(ValueError, match="quant"):
        mission.validate_profile(_prof({"kind": "infer", "model": "m1", "imgsz": 640, "n_images": 1, "quant": "bf16"}))
    with pytest.raises(ValueError, match="quant"):
        mission.validate_profile(_prof({"kind": "infer", "model": "m1", "imgsz": 640, "n_images": 1, "quant": "int8-dynamic"}))


def test_generate_with_a_real_fitted_model():
    t = _synthetic_table(quants=("fp32",))
    m = lm.LMModel().fit(t, params={"alpha": 1e-9})
    p = m.predict("smollm2-135m", "fp32", 64, 2400, 4)
    r = mission.compose(_prof(_gen(prompt_tokens=64, new_tokens=1, requests=1, gap_s=0.0)), {}, {}, IDLE, lm=m)
    # new_tokens 1: decode context = prompt (64); E = 64 prefill tokens + 1 decode token
    assert r["E_J"] == pytest.approx((64 * p["prefill_mJ_per_token"] + p["decode_mJ_per_token"]) / 1000.0, rel=1e-6)


# ------------------------------------------------------------------ fix round 1

def test_in_sample_band_is_flagged_and_lomo_band_is_not():
    t = _synthetic_table(models=("smollm2-135m", "smollm2-360m", "qwen2.5-0.5b"), quants=("fp32",))
    m = lm.LMModel().fit(t, params={"alpha": 1e-9})
    assert m.band_source_ == "in-sample"
    g = _gen(prompt_tokens=64, requests=1)
    r = mission.compose(_prof(g), {}, {}, IDLE, lm=m)
    assert mission.LM_BAND_IN_SAMPLE in r["flags"]
    m.calibrate_band(t, params={"alpha": 1e-9})
    assert m.band_source_ == "lomo"
    r2 = mission.compose(_prof(g), {}, {}, IDLE, lm=m)
    assert mission.LM_BAND_IN_SAMPLE not in r2["flags"]
    m.set_band(0.3, "lomo")
    ph = mission.compose(_prof(g), {}, {}, IDLE, lm=m)["phases"][0]
    assert ph["hi_J"] - ph["E_J"] == pytest.approx(0.3 * (ph["E_J"] - 2.0 * 4.0))   # band on the busy energy, gap at idle excluded


def test_model_without_a_band_raises():
    class NoBand(FakeLM):
        band_ = None
    with pytest.raises(ValueError, match="band"):
        mission.compose(_prof(_gen()), {}, {}, IDLE, lm=NoBand())
    with pytest.raises(ValueError, match="source"):
        lm.LMModel().set_band(0.1, "guess")


def test_flag_for_model_or_quant_not_in_training_data():
    t = _synthetic_table(models=("smollm2-135m", "smollm2-360m"), quants=("fp32",))
    m = lm.LMModel().fit(t, params={"alpha": 1e-9}).set_band(0.2, "lomo")
    ok = mission.compose(_prof(_gen(prompt_tokens=64)), {}, {}, IDLE, lm=m)
    assert not any("not in training data" in f for f in ok["flags"])
    for kw, what in (({"model": "qwen2.5-0.5b"}, "qwen2.5-0.5b fp32"), ({"quant": "bf16"}, "smollm2-135m bf16")):
        r = mission.compose(_prof(_gen(prompt_tokens=64, **kw)), {}, {}, IDLE, lm=m)
        assert f"LM {what} not in training data: predicted from its config" in r["flags"]


def test_calibrated_generate_flags_the_blind_band():
    r = mission.compose(_prof(_gen(tokens_per_s=40.0)), {}, {}, IDLE, lm=FakeLM())
    assert mission.LM_CALIBRATED_BAND in r["flags"]
    assert mission.LM_CALIBRATED_BAND not in mission.compose(_prof(_gen()), {}, {}, IDLE, lm=FakeLM())["flags"]


def test_lm_table_duplicate_cell_mode_raises(tmp_path):
    _cell(tmp_path, "a0")
    cat, der = _catalogue(tmp_path)
    dup = pd.concat([der, der[der["mode"] == "decode"]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        lm.lm_table(cat, dup)


# ------------------------------------------------------------------ R7 Task 4: cell table, L1, lomo predictions, model file, timing

def test_lm_cell_table_aggregates_to_lm_table(tmp_path):
    _cell(tmp_path, "a0", pre=(4000.0, 800.0), dec=(300.0, 50.0), repeat=0)
    _cell(tmp_path, "a1", pre=(4400.0, 880.0), dec=(320.0, 60.0), repeat=1)
    _cell(tmp_path, "b0", quant="bf16", mhz=1500, repeat=0)
    cat, der = _catalogue(tmp_path)
    c = lm.lm_cell_table(cat, der)
    assert list(c.columns) == lm.CELL_COLUMNS and len(c) == 3
    assert sorted(c["cell_id"]) == ["a0", "a1", "b0"] and sorted(c["repeat"]) == [0, 0, 1]
    pd.testing.assert_frame_equal(lm._aggregate(c), lm.lm_table(cat, der))


def test_lomo_pred_columns_reproduce_the_ape_columns():
    t = _synthetic_table(models=("smollm2-135m", "smollm2-360m", "qwen2.5-0.5b", "tinyllama-1.1b"))
    t["decode_ms_per_token"] *= 1.0 + 0.05 * np.sin(np.arange(len(t)))           # noise, so the APEs are not ~0
    r = lm.LMModel.lomo(t, params={"alpha": 1.0})
    j = r.merge(t, on=lm.CONFIG_KEY, suffixes=("", "_y"), validate="one_to_one")
    for ph in ("prefill", "decode"):
        for short, col in (("ms", f"{ph}_ms_per_token"), ("P", f"{ph}_P_W"), ("mJ", f"{ph}_mJ_per_token")):
            np.testing.assert_allclose(j[f"ape_{ph}_{short}"], (j[f"pred_{col}"] / j[col] - 1).abs(), rtol=1e-12)
    assert r["ape_decode_ms"].max() > 0.01


def _per_quant_table():
    t = _synthetic_table(quants=("fp32", "int8-dynamic"))
    other = {"a": 1.0e-9, "b": 7.0e-9, "c": 5.0, "d": 2.0e-9, "e": 9.0e-4, "f": 1.0}
    ghz = t["cpu_ghz"]
    i8 = t["quant"] == "int8-dynamic"
    t["decode_ms_per_token"] = np.where(i8, other["a"] * t["weight_bytes"] / ghz + other["b"] * t["kv_bytes"] / ghz + other["c"],
                                        t["decode_ms_per_token"])
    t["prefill_ms_per_token"] = np.where(i8, other["d"] * t["macs_per_token"] / ghz + other["e"] * t["attn_term"] / ghz + other["f"],
                                         t["prefill_ms_per_token"])
    return t, other


def test_l1_recovers_per_quant_coefficients_and_l0_is_unchanged():
    t, other = _per_quant_table()
    m = lm.LMModel().fit(t, {"alpha": 1e-9, "per_quant": True})
    assert m.per_quant_ and m.quants_ == ["fp32", "int8-dynamic"]
    got = m.coefficients()
    for k, v in TRUE.items():
        assert got[f"{k}[fp32]"] == pytest.approx(v, rel=1e-4), k
    for k, v in other.items():
        assert got[f"{k}[int8-dynamic]"] == pytest.approx(v, rel=1e-4), k
    np.testing.assert_allclose(m.predict_table(t)["decode_ms_per_token"], t["decode_ms_per_token"], rtol=1e-3)
    l0 = lm.LMModel().fit(t, {"alpha": 1e-9})
    assert not l0.per_quant_ and set(l0.coefficients()) == set(TRUE)
    t0 = _synthetic_table(quants=("fp32", "int8-dynamic"))
    a, b = lm.LMModel().fit(t0, {"alpha": 1.0}), lm.LMModel().fit(t0)
    np.testing.assert_array_equal(a.decode_coef_, b.decode_coef_)
    # an object without per_quant_ (fitted before L1) predicts as L0
    del l0.per_quant_
    np.testing.assert_array_equal(l0.predict_table(t)["decode_ms_per_token"],
                                  lm.LMModel().fit(t, {"alpha": 1e-9}).predict_table(t)["decode_ms_per_token"])
    with pytest.raises(ValueError, match="quants"):
        m.predict_table(_synthetic_table(quants=("bf16",)))


def test_write_and_load_r7_lm_round_trip(tmp_path, monkeypatch):
    t = _synthetic_table(quants=("fp32", "int8-dynamic", "bf16"))
    t["n_cells"] = 2
    t["role"] = np.where(t["quant"] == "bf16", "p4-bf16", "p4")
    tp = tmp_path / "lm_table.csv"
    t.to_csv(tp, index=False)
    phase4 = {"P4-a": "met", "P4-b": "not met", "P4-c": "met"}
    out = lm.write_lm_model(tp, "L0", {"alpha": 1.0}, 0.21, phase4, "abc123", out=tmp_path / "lm_model.json")
    meta = json.loads(out.read_text())
    assert meta["schema"] == "r7-lm-1" and meta["protocol_commit"] == "abc123" and meta["phase4"] == phase4
    assert meta["calibrated_ok"] is True and meta["gated_quants"] == ["fp32", "int8-dynamic"] and meta["threads"] == 4
    assert meta["band_source"] == "lomo" and meta["lm_table"] == "lm_table.csv" and len(meta["lm_table_sha256"]) == 64
    m = lm.load_r7_lm(out)
    assert m.band_ == 0.21 and m.band_source_ == "lomo" and m.r7_meta_["variant"] == "L0"
    g = pd.read_csv(tp)
    g = g[g["quant"] != "bf16"]
    ref = lm.LMModel().fit(g, {"alpha": 1.0})
    np.testing.assert_allclose(m.decode_coef_, ref.decode_coef_)
    assert m.seen_ == ref.seen_ and not any(q == "bf16" for _, q in m.seen_)       # the refit used the gated rows only
    assert lm.write_lm_model(tp, "L1", {"alpha": 1.0, "per_quant": True}, 0.2, {**phase4, "P4-c": "not met"}, "x",
                             out=tmp_path / "l1.json").exists()
    assert json.loads((tmp_path / "l1.json").read_text())["calibrated_ok"] is False
    assert lm.load_r7_lm(tmp_path / "l1.json").per_quant_
    assert lm.load_r7_lm(tmp_path / "missing.json") is None
    # the default path is read at call time
    monkeypatch.setattr(lm, "R7_LM_JSON", tmp_path / "dflt" / "lm_model.json")
    assert lm.load_r7_lm() is None
    (tmp_path / "dflt").mkdir()
    (tmp_path / "dflt" / "lm_table.csv").write_text(tp.read_text())
    assert lm.write_lm_model(tmp_path / "dflt" / "lm_table.csv", "L0", {"alpha": 1.0}, 0.2, phase4, "z") == lm.R7_LM_JSON
    assert lm.load_r7_lm().r7_meta_["protocol_commit"] == "z"
    # a changed table is refused
    tp2 = tmp_path / "dflt" / "lm_table.csv"
    tp2.write_text(tp2.read_text() + "\n")
    with pytest.raises(ValueError, match="sha256"):
        lm.load_r7_lm()


def _timing(tmp_path, name, mode="decode", seq=128, quant="fp32", mean=50.0, started="2026-12-04T10:00:00+00:00", **kw):
    d = {"schema": "r7-timing-1", "model": "hf-config:smollm2-135m", "task": "lm", "mode": mode, "seq": seq, "quant": quant,
         "threads": 4, "batch": 1, "cpu_mhz_requested": 2400, "arm_mhz_max": 2400, "refused": False,
         "latency_ms_per_frame": {"mean": mean, "median": mean, "n": 5}, "started_utc": started, **kw}
    p = tmp_path / name
    p.write_text(json.dumps(d))
    return p


def test_load_lm_timing_pairs_and_per_token_arithmetic(tmp_path):
    _timing(tmp_path, "d.json", "decode", mean=50.0)
    _timing(tmp_path, "p.json", "prefill", mean=1280.0)                    # seq 128 -> 10 ms per token
    _timing(tmp_path, "d2.json", "decode", seq=512, mean=70.0)             # a key with one mode
    w = []
    t = lm.load_lm_timing(tmp_path, w)
    r = t[("smollm2-135m", 128, "fp32", 2400)]
    assert (r.prefill_ms_per_token, r.decode_ms_per_token) == (10.0, 50.0) and r.complete
    assert len(r.sources) == 2 and r.started_utc.startswith("2026-12-04")
    h = t[("smollm2-135m", 512, "fp32", 2400)]
    assert h.prefill_ms_per_token is None and h.decode_ms_per_token == 70.0 and not h.complete and w == []


def test_load_lm_timing_skips_with_a_warning_each(tmp_path):
    _timing(tmp_path, "ok.json")
    _timing(tmp_path, "refused.json", refused=True, refused_reason="throttled")
    _timing(tmp_path, "schema.json", schema="r7-timing-9")
    _timing(tmp_path, "image.json", task="image")
    _timing(tmp_path, "thr.json", threads=2)
    _timing(tmp_path, "batch.json", batch=2)
    _timing(tmp_path, "bf16.json", quant="bf16")
    _timing(tmp_path, "mode.json", mode="warm")
    (tmp_path / "bad.json").write_text("{nope")
    w = []
    t = lm.load_lm_timing(tmp_path, w)
    assert list(t) == [("smollm2-135m", 128, "fp32", 2400)]
    assert len(w) == 8
    for name, why in (("refused", "refused"), ("schema", "not a"), ("image", "task"), ("thr", "threads 2"), ("batch", "batch 2"),
                      ("bf16", "quant bf16"), ("mode", "unknown mode"), ("bad", "skipped")):
        assert any(f"{name}.json" in x and why in x for x in w), name


def test_load_lm_timing_latest_wins_and_missing_path_raises(tmp_path):
    _timing(tmp_path, "old.json", mean=50.0, started="2026-12-04T10:00:00+00:00")
    _timing(tmp_path, "new.json", mean=40.0, started="2026-12-05T10:00:00+00:00")
    _timing(tmp_path, "mhz.json", mean=30.0, cpu_mhz_requested=1500)
    t = lm.load_lm_timing(tmp_path)
    assert t[("smollm2-135m", 128, "fp32", 2400)].decode_ms_per_token == 40.0
    assert t[("smollm2-135m", 128, "fp32", 1500)].decode_ms_per_token == 30.0
    import lockbox
    with pytest.raises(lockbox.LockboxError):
        lm.load_lm_timing(tmp_path / "nope")


# ------------------------------------------------------------------ the pinned R7 fit (final fix I2, M8; Ruling 77)

def _lm_fixture(tmp_path, variant="L1", params=None):
    t = _synthetic_table(quants=("fp32", "int8-dynamic", "bf16"))
    t["n_cells"] = 2
    t["role"] = np.where(t["quant"] == "bf16", "p4-bf16", "p4")
    tp = tmp_path / "lm_table.csv"
    t.to_csv(tp, index=False)
    params = params or {"alpha": 1.0, "per_quant": True}
    out = lm.write_lm_model(tp, variant, params, 0.2, {"P4-a": "met", "P4-b": "met", "P4-c": "met"}, "t", out=tmp_path / "lm_model.json")
    return tp, out, params


@pytest.mark.parametrize("params", [{"alpha": 1.0}, {"alpha": 1.0, "per_quant": True}])
def test_state_round_trip_through_json_predicts_bit_identically(params):
    g = _synthetic_table(quants=("fp32", "int8-dynamic"))
    m = lm.LMModel().fit(g, params)
    st = json.loads(json.dumps(m.state()))
    n = lm.LMModel.from_state(st)
    assert n.seen_ == m.seen_ and n.threads_ == m.threads_ and n.per_quant_ == m.per_quant_
    pd.testing.assert_frame_equal(n.predict_table(g), m.predict_table(g), check_exact=True)
    assert n.coefficients() == m.coefficients()


def test_write_lm_model_stores_the_coefficients_and_load_builds_from_them(tmp_path):
    tp, out, params = _lm_fixture(tmp_path)
    meta = json.loads(out.read_text())
    assert "coefficients" in meta and meta["coefficients"]["per_quant"] is True
    m = lm.load_r7_lm(out)
    g = pd.read_csv(tp)
    g = g[g["quant"].isin(lm.GATED_QUANTS)].reset_index(drop=True)
    pd.testing.assert_frame_equal(m.predict_table(g), lm.LMModel().fit(g, params).predict_table(g), check_exact=True)
    # built from the stored numbers, not refitted: a model loaded from edited coefficients predicts from the edited ones
    meta["coefficients"]["decode_coef"][0] *= 1.0 + 1e-12            # inside the check tolerance
    out.write_text(json.dumps(meta))
    assert lm.load_r7_lm(out).decode_coef_[0] == meta["coefficients"]["decode_coef"][0]


@pytest.mark.parametrize("edit", ["decode_coef", "prefill_coef"])
def test_load_r7_lm_raises_when_a_refit_differs_from_the_stored_coefficients(tmp_path, edit):
    _, out, _ = _lm_fixture(tmp_path)
    meta = json.loads(out.read_text())
    meta["coefficients"][edit][0] *= 1.01
    out.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="refit"):
        lm.load_r7_lm(out)


def test_load_r7_lm_raises_when_the_stored_power_part_differs_from_a_refit(tmp_path):
    _, out, _ = _lm_fixture(tmp_path)
    meta = json.loads(out.read_text())
    meta["coefficients"]["power"]["decode"]["intercept"] += 0.5
    out.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="refit"):
        lm.load_r7_lm(out)


@pytest.mark.parametrize("drop,match", [("calibrated_ok", "calibrated_ok"), ("gated_quants", "gated_quants"), ("coefficients", "coefficients")])
def test_load_r7_lm_validates_the_schema_and_never_defaults(tmp_path, drop, match):
    _, out, _ = _lm_fixture(tmp_path)
    meta = json.loads(out.read_text())
    del meta[drop]
    out.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match=match):
        lm.load_r7_lm(out)


def test_load_r7_lm_refuses_an_unknown_schema(tmp_path):
    _, out, _ = _lm_fixture(tmp_path)
    meta = json.loads(out.read_text())
    meta["schema"] = "r7-lm-0"
    out.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="schema"):
        lm.load_r7_lm(out)


# the committed fit: predictions of the loaded R7 LM on three real configurations (written when Ruling 77 pinned the fit)
PINNED = {("smollm2-135m", "fp32", 128, 2400): dict(decode_ms_per_token=296.385397492502, prefill_ms_per_token=4.445475056808629,
                                                    decode_P_W=9.102154916031171, prefill_P_W=11.648009367033922),
          ("qwen2.5-0.5b", "int8-dynamic", 512, 1500): dict(decode_ms_per_token=277.7755004937918, prefill_ms_per_token=25.501770859498674,
                                                            decode_P_W=5.608527795075403, prefill_P_W=5.666402311927879),
          ("gemma-3-270m", "fp32", 32, 2400): dict(decode_ms_per_token=511.09857114687367, prefill_ms_per_token=7.96496557240542,
                                                   decode_P_W=9.087241746279417, prefill_P_W=11.657944501612288)}


def test_committed_r7_lm_predictions_are_pinned_and_come_from_the_stored_coefficients():
    meta = json.loads(lm.R7_LM_JSON.read_text())
    assert "coefficients" in meta                                   # Ruling 77: the JSON pins the fit, not only the table
    m = lm.load_r7_lm()
    for cfg, want in PINNED.items():
        got = m.predict(*cfg)
        for k, v in want.items():
            assert got[k] == pytest.approx(v, rel=1e-9), (cfg, k)
    assert m.decode_coef_.tolist() == meta["coefficients"]["decode_coef"]


# ------------------------------------------------------------------ Phase 7 Task 8: the LM timing calibration

def _lm_cal(tmp_path, pre=(1.5, 10.0, 0.1, 5), dec=(2.0, 3.0, 0.1, 5)):
    """A calibration file: per mode (scale, offset_ms, rel, n); None for a null mode."""
    modes = {m: None if v is None else {"scale": v[0], "offset_ms": v[1], "rel": v[2], "n": v[3]} for m, v in (("prefill", pre), ("decode", dec))}
    p = tmp_path / "lmcal.json"
    p.write_text(json.dumps({"schema": lm.LM_CAL_SCHEMA, "method": "affine-lolo", "modes": modes}))
    return p


def test_load_lm_timing_applies_the_calibration_per_mode(tmp_path):
    _timing(tmp_path, "d.json", "decode", mean=50.0)
    _timing(tmp_path, "p.json", "prefill", mean=1280.0)                    # frame 1280 ms, seq 128
    cal = lm.load_lm_timing_calibration(_lm_cal(tmp_path))
    r = lm.load_lm_timing(tmp_path, calibration=cal)[("smollm2-135m", 128, "fp32", 2400)]
    assert r.prefill_ms_per_token == pytest.approx((1.5 * 1280.0 + 10.0) / 128)      # calibrated frame time / seq
    assert r.decode_ms_per_token == pytest.approx(2.0 * 50.0 + 3.0)
    assert r.calibrated and r.calibration_sha256 == cal["sha256"] and len(cal["sha256"]) == 64
    raw = lm.load_lm_timing(tmp_path)[("smollm2-135m", 128, "fp32", 2400)]
    assert (raw.prefill_ms_per_token, raw.decode_ms_per_token, raw.calibrated, raw.calibration_sha256) == (10.0, 50.0, False, None)


def test_load_lm_timing_null_mode_stays_raw_and_the_record_is_not_calibrated(tmp_path):
    _timing(tmp_path, "d.json", "decode", mean=50.0)
    _timing(tmp_path, "p.json", "prefill", mean=1280.0)
    cal = lm.load_lm_timing_calibration(_lm_cal(tmp_path, pre=None))
    r = lm.load_lm_timing(tmp_path, calibration=cal)[("smollm2-135m", 128, "fp32", 2400)]
    assert r.prefill_ms_per_token == 10.0 and r.decode_ms_per_token == pytest.approx(103.0) and not r.calibrated
    only = tmp_path / "o"
    only.mkdir()
    _timing(only, "d.json", "decode", mean=50.0)                           # a decode-only record: calibrated when its one mode is
    assert lm.load_lm_timing(only, calibration=cal)[("smollm2-135m", 128, "fp32", 2400)].calibrated


def test_load_lm_timing_calibration_validates(tmp_path):
    import lockbox
    for bad in (dict(pre=(0.0, 1.0, 0.1, 5)), dict(pre=(float("nan"), 1.0, 0.1, 5)), dict(dec=(1.0, 1.0, 1.0, 5)), dict(dec=(1.0, float("inf"), 0.1, 5))):
        with pytest.raises(lockbox.LockboxError):
            lm.load_lm_timing_calibration(_lm_cal(tmp_path, **bad))
    p = tmp_path / "x.json"
    p.write_text(json.dumps({"schema": "nope", "modes": {}}))
    with pytest.raises(lockbox.LockboxError, match="schema"):
        lm.load_lm_timing_calibration(p)
    with pytest.raises(lockbox.LockboxError):
        lm.load_lm_timing_calibration(tmp_path / "missing.json")


def test_generate_phase_record_carries_its_busy_powers_for_the_peak():
    r = mission.compose(_prof(_gen()), {}, {}, IDLE, lm=FakeLM())
    ph = r["phases"][0]
    assert ph["prefill_P_W"] == pytest.approx(6.0) and ph["decode_P_W"] == pytest.approx(5.0)


# ------------------------------------------------------------------ Phase 7 Task 12 (B4): lm_cell_table(sources=)

def test_lm_cell_table_sources_selects_the_holdout_only_when_asked(tmp_path):
    _cell(tmp_path, "train0")                                                   # a training LM cell (v3)
    _cell(tmp_path, "hold0", model="hf-config:llama-160m", seq=128, source="lmhold", pre=(900.0, 300.0), dec=(60.0, 20.0))
    cat, der = _catalogue(tmp_path)
    dflt = lm.lm_cell_table(cat, der)
    assert list(dflt["cell_id"]) == ["train0"]                                  # today's selection: the holdout never appears
    pd.testing.assert_frame_equal(dflt, lm.lm_cell_table(cat, der, sources=None))
    hold = lm.lm_cell_table(cat, der, sources=("lmhold",))
    assert list(hold["cell_id"]) == ["hold0"] and hold.iloc[0]["model"] == "llama-160m" and hold.iloc[0]["seq"] == 128
    assert hold.iloc[0]["prefill_ms_per_token"] == pytest.approx(300.0 / 128) and hold.iloc[0]["decode_ms_per_token"] == pytest.approx(20.0)
    both = lm.lm_cell_table(cat, der, sources=("v3", "lmhold"))
    assert sorted(both["cell_id"]) == ["hold0", "train0"]
    assert lm.lm_cell_table(cat, der, sources=("v5",)).empty                    # a source with no LM cell: the empty frame
    assert list(lm.lm_cell_table(cat, der, sources=("lmhold",)).columns) == lm.CELL_COLUMNS
    for bad in ((), "lmhold"):                                                  # a bare string would be read as characters
        with pytest.raises(ValueError, match="sources"):
            lm.lm_cell_table(cat, der, sources=bad)


def test_lm_cell_table_sources_keeps_the_per_mode_rules(tmp_path):
    _cell(tmp_path, "hold_ok", model="hf-config:llama-160m", source="lmhold")
    _cell(tmp_path, "hold_old", model="hf-config:llama-160m", source="lmhold", lat=False)    # no per-mode latency: left out, with a warning
    cat, der = _catalogue(tmp_path)
    with pytest.warns(UserWarning, match="left out"):
        t = lm.lm_cell_table(cat, der, sources=("lmhold",))
    assert list(t["cell_id"]) == ["hold_ok"]
