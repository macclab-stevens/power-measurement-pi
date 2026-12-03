"""R7 Task 10: precision-aware analytics: weight bytes per precision, the opt-in M4Physics memory terms, and precision
carried through prediction rows and mission phases."""
import pickle

import numpy as np
import pandas as pd
import pytest

import lockbox4
import mission
import mode_a_models as mm
import static
import tables
import test_lockbox4 as t4
from test_mode_a_models import make_frame

FP16_FLAG = ("fp16 speed on the Pi 5 CPU is model-dependent (resnet18 ran 1.6x faster, vit_b_16 about 200x slower than fp32); "
             "fp16 is not quoted until fp16 power data exists (Phase 3)")
assert FP16_FLAG == mission.FP16_FLAG      # the literal text is pinned here


# ------------------------------------------------------------------ weight bytes

def test_quantized_mac_share_rules():
    f = {"frac_macs_conv": 0.7, "frac_macs_linear": 0.2, "frac_macs_other": 0.1}
    assert static.quantized_mac_share(f, "fp32") == 0.0 and static.quantized_mac_share(f, "fp16") == 0.0
    assert static.quantized_mac_share(f, "int8-static") == pytest.approx(0.9)    # every Conv2d and Linear
    assert static.quantized_mac_share(f, "int8") == pytest.approx(0.9)           # int8 alone means the static variant
    assert static.quantized_mac_share(f, "int8-dynamic") == pytest.approx(0.2)   # nn.Linear only


def test_weight_bytes_arithmetic():
    assert static.weight_bytes(1e6, "fp32") == 4e6
    assert static.weight_bytes(1e6, "fp16") == 2e6
    assert static.weight_bytes(1e6, "int8", 1.0) == 1e6
    assert static.weight_bytes(1e6, "int8", 0.25) == pytest.approx(1e6 * (0.25 * 1 + 0.75 * 4))
    assert static.weight_bytes(1e6, "int8", 0.0) == 4e6


def _t(precision, quant, **kw):
    return {"macs": 1e9, "params": 1e6, "weight_bytes": 4e6, "act_bytes": 1e7, "cpu_mhz": 2000, "precision": precision,
            "quant": quant, "n_module_calls": 100.0, "frac_macs_conv": 0.6, "frac_macs_linear": 0.3, **kw}


def test_derived_weight_bytes_per_precision_is_opt_in():
    t = pd.DataFrame([_t("fp32", "fp32"), _t("fp16", "fp16"), _t("int8", "int8-static"), _t("int8", "int8-dynamic")])
    old = tables.add_derived_columns(t)
    assert (old["weight_bytes"] == 4e6).all()                                   # default: unchanged, R6 tables reproduce
    new = tables.add_derived_columns(t, precision_bytes=True)
    assert new["weight_bytes"].tolist() == pytest.approx([4e6, 2e6, 1e6 * (0.9 + 0.1 * 4), 1e6 * (0.3 + 0.7 * 4)])
    assert new["log_weight_bytes"].iloc[1] == pytest.approx(np.log(2e6))


# ------------------------------------------------------------------ M4Physics memory terms

def _frame():
    df = make_frame(precisions=("fp32", "int8"))
    return df


def test_mem_terms_switch_adds_two_power_columns():
    df = _frame()
    base = mm.M4Physics.power_design(df)
    mem = mm.M4Physics.power_design(df, mem_terms=True)
    assert mem.shape[1] == base.shape[1] + 2
    np.testing.assert_array_equal(mem[:, :base.shape[1]], base)
    v2f = df["v2f"].to_numpy(float)
    np.testing.assert_allclose(mem[:, -2], v2f * (df["log_weight_bytes"] - df["log_macs"]))
    np.testing.assert_allclose(mem[:, -1], v2f * df["is_int8"])


def test_mem_terms_flag_is_stored_and_changes_the_fit():
    df = _frame()
    off = mm.M4Physics().fit(df, "mean_P_W", {})
    on = mm.M4Physics().fit(df, "mean_P_W", {"mem_terms": True})
    assert off.mem_terms_ is False and on.mem_terms_ is True
    assert not np.allclose(off.predict(df), on.predict(df))
    e = mm.M4Physics().fit(df, "energy_mJ", {"power": {"mem_terms": True}})
    assert e.mem_terms_ is True and np.isfinite(e.predict(df)).all()


def test_old_pickle_without_the_attribute_predicts_as_before():
    """Simulates an old pickle by deleting `mem_terms_` from a fitted model. The real guarantee is test_lockbox5 on the
    frozen R6 bundle (pickles written before the attribute existed) and the Q1 mission-predict reproduction."""
    df = _frame()
    m = mm.M4Physics().fit(df, "energy_mJ", {})
    want = m.predict(df)
    blob = pickle.dumps(m)
    del m.__dict__["mem_terms_"]                    # a model pickled before the attribute existed
    old = pickle.loads(pickle.dumps(m))
    assert not hasattr(old, "mem_terms_")
    np.testing.assert_array_equal(old.predict(df), want)
    np.testing.assert_array_equal(pickle.loads(blob).predict(df), want)


# ------------------------------------------------------------------ mission phases

def _p(*phases):
    return {"rig": "nov2026", "cpu_mhz": 2400, "fan_mode": "full", "phases": list(phases)}


def test_quant_field_validation():
    ok = {"kind": "infer", "model": "m", "imgsz": 224, "n_images": 1}
    for q in ("fp32", "int8", "fp16"):
        mission.validate_profile(_p({**ok, "quant": q}))
    mission.validate_profile(_p(ok))
    with pytest.raises(ValueError, match="quant"):
        mission.validate_profile(_p({**ok, "quant": "int4"}))
    with pytest.raises(ValueError, match="quant"):
        mission.validate_profile(_p({"kind": "swap", "model": "m", "imgsz": 224, "quant": "bf16"}))


def test_expand_profile_passes_quant_from_load_to_infer():
    src = {"phases": [{"kind": "load", "model": "torchvision:resnet18", "imgsz": 224, "quant": "int8"},
                      {"kind": "infer", "model": "torchvision:resnet18", "n_images": 3},
                      {"kind": "load", "model": "yolo11n.pt", "imgsz": 640},
                      {"kind": "infer", "model": "yolo11n.pt", "n_images": 3}]}
    ph = mission.expand_profile(src, 2400, "full", "nov2026", "swap")["phases"]
    assert [p.get("quant", "fp32") for p in ph] == ["int8", "int8", "fp32", "fp32"]
    assert "quant" not in ph[2]                                         # fp32 phases stay as they were
    assert mission.phase_key(ph[1]) == (ph[1]["model"], 224, "int8") and mission.phase_key(ph[3]) == ("yolo11n", 640)


def test_compose_flags_fp16_and_keys_per_precision():
    pi32, pi16 = t4_pi(50.0), t4_pi(80.0)
    ph = {"kind": "infer", "model": "m1", "imgsz": 640, "n_images": 10, "gap_s": 0.0}
    r = mission.compose(_p(ph, {**ph, "quant": "fp16"}), {("m1", 640): pi32, ("m1", 640, "fp16"): pi16}, {},
                        mission.Idle(4.0, 4.0, 4.0))
    assert r["phases"][1]["E_J"] > r["phases"][0]["E_J"]
    assert r["flags"].count(FP16_FLAG) == 1
    assert FP16_FLAG not in mission.compose(_p(ph), {("m1", 640): pi32}, {}, mission.Idle(4.0, 4.0, 4.0))["flags"]


def t4_pi(e):
    return mission.PerImage(e, e - 5, e + 5, 20.0, 15.0, 25.0)


# ------------------------------------------------------------------ prediction rows

def test_build_rows_precision_default_fp32_and_per_key():
    cfg = [("shufv2x05", 224, 2400), ("mnasnet10", 224, 2400)]
    base, _ = lockbox4.build_rows(cfg, None, ("v5_static",))
    assert set(base["precision"]) == {"fp32"} and lockbox4.FIXED["precision"] == "fp32"
    r, _ = lockbox4.build_rows(cfg, None, ("v5_static",), precision={("mnasnet10", 224): "fp16", ("shufv2x05", 224): "int8"})
    g, s = r.set_index("base_model").loc["mnasnet10"], r.set_index("base_model").loc["shufv2x05"]
    b = base.set_index("base_model")
    assert g["precision"] == "fp16" and g["is_fp16"] == 1 and g["weight_bytes"] == pytest.approx(b.loc["mnasnet10", "params"] * 2)
    share = b.loc["shufv2x05", "frac_macs_conv"] + b.loc["shufv2x05", "frac_macs_linear"]
    assert s["precision"] == "int8" and s["is_int8"] == 1
    assert s["weight_bytes"] == pytest.approx(b.loc["shufv2x05", "params"] * (share + 4 * (1 - share)))
    assert s["weight_bytes"] < b.loc["shufv2x05", "weight_bytes"]
    assert s["threads"] == 4 and s["batch"] == 1


def test_predict_mission_carries_quant_and_flags_fp16():
    prof = {"name": "T", "rig": "nov2026", "cpu_mhz": 2400, "fan_mode": "full", "phases": [
        {"kind": "load", "model": "shufv2x05", "imgsz": 224, "quant": "fp16"},
        {"kind": "infer", "model": "shufv2x05", "imgsz": 224, "n_images": 5, "quant": "fp16"},
        {"kind": "load", "model": "shufv2x05", "imgsz": 224},
        {"kind": "infer", "model": "shufv2x05", "imgsz": 224, "n_images": 5}]}
    res = lockbox4.predict_mission(prof, t4._ctx(), t4._load_model(), t4.IDLE, train_precisions=("fp32", "fp16"))
    assert FP16_FLAG in res["flags"]
    assert set(res["per_image"]) == {("shufv2x05", 224), ("shufv2x05", 224, "fp16")}
    assert res["complete"]
    l16, l32 = res["phases"][0]["E_J"], res["phases"][2]["E_J"]
    assert l16 < l32                                    # half the weight bytes: the load model's weight-bytes term


# ------------------------------------------------------------------ fix round 1

def test_build_rows_n_quantized_modules_per_precision():
    cfg = [("mnasnet10", 224, 2400)]
    key = {("mnasnet10", 224): None}
    f, _ = lockbox4.build_rows(cfg, None, ("v5_static",))
    n_conv, n_lin = int(f["n_conv"].iloc[0]), int(f["n_linear"].iloc[0])
    assert n_conv > 0 and n_lin > 0
    got = {}
    for prec in ("fp32", "fp16", "int8"):
        r, _ = lockbox4.build_rows(cfg, None, ("v5_static",), precision={("mnasnet10", 224): prec})
        got[prec] = int(r["n_quantized_modules"].iloc[0])
    assert got == {"fp32": 0, "fp16": 0, "int8": n_conv + n_lin}
    feat = {"n_conv": 7, "n_linear": 3}
    assert static.n_quantized_modules(feat, "int8-static") == 10 and static.n_quantized_modules(feat, "int8-dynamic") == 3
    assert static.n_quantized_modules(feat, "fp16") == 0
    assert key
    with pytest.raises(ValueError, match="n_conv"):
        static.n_quantized_modules({"n_linear": 3}, "int8-static")


def test_mem_terms_fit_refuses_an_unconverted_table():
    df = _frame()
    df["params"] = np.exp(df["log_params"])
    df["weight_bytes"] = 4 * df["params"]
    df["log_weight_bytes"] = np.log(df["weight_bytes"])
    with pytest.raises(ValueError, match="precision_bytes"):
        mm.M4Physics().fit(df, "mean_P_W", {"mem_terms": True})
    mm.M4Physics().fit(df, "mean_P_W", {})                                  # without the flag: unchanged
    fp32 = df[df["precision"] == "fp32"]
    assert mm.M4Physics().fit(fp32, "mean_P_W", {"mem_terms": True}).mem_terms_ is True
    conv = df.copy()
    conv.loc[conv["precision"] == "int8", "weight_bytes"] = conv["params"] * 1.5
    conv["log_weight_bytes"] = np.log(conv["weight_bytes"])
    assert mm.M4Physics().fit(conv, "mean_P_W", {"mem_terms": True}).mem_terms_ is True


def test_mode_a_table_threads_precision_bytes():
    import test_tables as tt
    cat = [tt._cat_row("a", precision="int8", quant="int8-static", n_quantized_modules=50)]
    args = (pd.DataFrame(cat), pd.DataFrame([tt._der("a", 100.0, 50.0)]), pd.DataFrame([tt._qc("a")]), tt._st())
    old = tables.mode_a_table(*args)
    new = tables.mode_a_table(*args, precision_bytes=True)
    assert old["weight_bytes"].iloc[0] == 8e6                                    # default: R6 tables reproduce
    share = 2 / 6                                                                # conv + linear of FEATS' 1/6 each
    assert new["weight_bytes"].iloc[0] == pytest.approx(2e6 * (share + 4 * (1 - share)))
    assert new["log_weight_bytes"].iloc[0] == pytest.approx(np.log(new["weight_bytes"].iloc[0]))


def test_override_for_an_unknown_key_warns():
    import lockbox5
    prof = {"name": "T", "rig": "nov2026", "cpu_mhz": 2400, "fan_mode": "full", "phases": [
        {"kind": "swap", "model": "shufv2x05", "imgsz": 224, "quant": "fp16"},
        {"kind": "infer", "model": "shufv2x05", "imgsz": 224, "n_images": 2, "quant": "fp16"}]}
    stale = {("shufv2x05", 224): t4_pi(1.0)}                         # fp32 key: the phase is fp16
    with pytest.warns(UserWarning, match=r"shufv2x05"):
        lockbox5.predict_mission(prof, t4._ctx(), t4._load_model(), t4._load_model(), None, t4.IDLE,
                                 per_image_override=stale, train_precisions=("fp32", "fp16"))
