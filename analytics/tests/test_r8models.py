"""Tests for R8 Roofline + q_share power model and nested S-LOMO selection."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import mode_a
import mode_a_models as mm
import r8models as r8m

REPO = Path(__file__).resolve().parents[2]
EVID_DIR = REPO / "docs" / "review" / "r8-evidence"
T = pd.read_csv(REPO / "analytics" / "reports" / "r7" / "mode_a_configs_r7.csv")
T["family"] = T["base_model"].map(mm.family_of)


def test_design_equals_the_evidence_function():
    sys.path.insert(0, str(EVID_DIR))
    from diag_gates_qshare import build_roofline_qshare_features as ev

    for ai0 in (10.0, 20.0):
        assert np.allclose(r8m.roofline_qshare_design(T, ai0), ev(T, ai0), rtol=1e-12, atol=0)
    assert r8m.roofline_qshare_design(T, 20.0).shape == (153, 12)


def test_std_ridge_equals_sklearn_pipeline():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 5))
    y = rng.normal(size=40) + 3
    sw = rng.uniform(0.5, 2, 40)
    sw /= sw.mean()
    pipe = Pipeline([("s", StandardScaler()), ("r", Ridge(alpha=0.3))]).fit(X, y, r__sample_weight=sw)
    assert np.allclose(r8m.pred_std_ridge(X, r8m.fit_std_ridge(X, y, sw, 0.3)), pipe.predict(X), atol=1e-9)
    pipe_unw = Pipeline([("s", StandardScaler()), ("r", Ridge(alpha=0.3))]).fit(X, y)
    assert np.allclose(r8m.pred_std_ridge(X, r8m.fit_std_ridge(X, y, None, 0.3)), pipe_unw.predict(X), atol=1e-9)


def test_variant_grid():
    v = r8m.POWER_VARIANTS
    assert len(v) == 23 and v[:3] == [("M4", False, True, 0.1), ("M4", False, True, 1.0), ("M4", False, True, 10.0)]
    assert v[3] == ("RQ10", False, True, 0.1) and v[8] == ("RQ10", True, False, 0.1) and v[-1] == ("RQ20", True, False, 10.0)


@pytest.fixture(scope="module")
def nest_r7():
    return r8m.nested_power(T)


def test_nested_reproduces_the_evidence(nest_r7):
    with (EVID_DIR / "nested_cv_summary.json").open() as f:
        ev = json.load(f)["mode_a_power"]
    g = nest_r7.groups
    for gname, ev_key in (("all", "all_153"), ("vit", "vit_28"), ("int8", "int8_36")):
        got = g[gname]
        exp = ev["groups"][ev_key]["nested"]
        assert got["n"] == exp["n"]
        assert got["k_models"] == exp["k_models"]
        for k in ("mdape_pct", "p90_pct", "maxape_pct", "qcf", "hw_pct"):
            assert got[k] == pytest.approx(exp[k], rel=1e-6, abs=1e-9)
        assert got["worst_key"] == exp["worst_key"]
    assert Counter(str(p[1]) for p in nest_r7.picks) == Counter(ev["outer_pick_counts"])
    s = r8m.power_exit_stats(nest_r7)
    assert (s["n_vit"], s["n_int8"]) == (
        ev["groups"]["vit_28"]["nested"]["n"],
        ev["groups"]["int8_36"]["nested"]["n"],
    )
    assert s["vit_max_ape_pct"] <= 8.0 and s["int8_max_ape_pct"] <= 8.0


def test_final_variant_on_the_r7_table():
    assert r8m.select_final(T) == ("RQ20", False, True, 0.3)


def test_outer_pick_ignores_the_held_out_model():
    m = "swint"
    T2 = T.copy()
    idx = T2["base_model"] == m
    for c in ("mean_P_W", "energy_mJ"):
        T2.loc[idx, c] = T2.loc[idx, c] * 10.0
    assert r8m.outer_pick(T2, m) == r8m.outer_pick(T, m)


def test_nested_predictions_ignore_held_out_target(nest_r7):
    m = "swint"
    T2 = T.copy()
    idx = (T2["base_model"] == m).to_numpy()
    for c in ("mean_P_W", "energy_mJ"):
        T2.loc[idx, c] = T2.loc[idx, c] * 10.0
    nest2 = r8m.nested_power(T2)
    assert dict(nest2.picks)[m] == dict(nest_r7.picks)[m]
    assert np.allclose(nest2.pred[idx], nest_r7.pred[idx], rtol=1e-12, atol=0)


def test_nested_qcf_uses_group_model_count(nest_r7):
    y = T["mean_P_W"].to_numpy(float)
    w_bal = 1.0 / T.groupby("base_model")["base_model"].transform("size").to_numpy(float)
    log_r = np.abs(np.log(y / nest_r7.pred))
    masks = {
        "all": np.ones(len(T), dtype=bool),
        "fp32": (T["quant"].astype(str) == "fp32").to_numpy(),
        "core": (~T["family"].isin(r8m.VIT_FAMS)).to_numpy(),
        "vit": T["family"].isin(r8m.VIT_FAMS).to_numpy(),
        "int8": T["is_int8"].to_numpy(int) == 1,
    }
    for gname, mask in masks.items():
        k_models = nest_r7.groups[gname]["k_models"]
        q_expected = mode_a.conformal_halfwidth(log_r[mask], w_bal[mask], alpha=0.1, n_folds=k_models)
        assert nest_r7.groups[gname]["qcf"] == pytest.approx(q_expected, rel=1e-12, abs=1e-12)
        if k_models > 9:
            q_k5 = mode_a.conformal_halfwidth(log_r[mask], w_bal[mask], alpha=0.1, n_folds=5)
            assert nest_r7.groups[gname]["qcf"] != pytest.approx(q_k5, rel=1e-6, abs=1e-9)


def test_power_model_fit_predict_roundtrip_and_floor():
    with pytest.raises(ValueError):
        r8m.PowerR8().predict(T)
    mdl = r8m.PowerR8().fit(T, ("RQ20", False, True, 0.3))
    p = mdl.predict(T)
    assert p.shape == (153,) and (p > 0).all() and np.median(np.abs(p / T["mean_P_W"] - 1)) < 0.03
    assert np.allclose(r8m.PowerR8().fit(T, mdl.variant_).predict(T), p)
    st = mdl.state()
    assert json.loads(json.dumps(st))["variant"] == ["RQ20", False, True, 0.3]

    # Floor check on an extreme input that drives a linear prediction negative
    extreme = T.iloc[[0]].copy()
    extreme["v2f"] = -1e6
    assert r8m.PowerR8().fit(T, ("RQ20", False, True, 0.3)).predict(extreme)[0] == pytest.approx(1e-9)
