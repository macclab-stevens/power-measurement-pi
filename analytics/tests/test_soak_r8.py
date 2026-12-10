"""R8 Task 8 tests: duty-weighted soak and long-idle model (`soak_r8`)."""
import json
import math

import pandas as pd
import pytest

import deploy
import mission
import soak_r8 as soak


def _runs(f=1.06, rho=0.99, noise=None):
    rows = []
    for i, (d, w) in enumerate([(0.221, 0.777), (0.95, 0.03), (0.97, 0.02)]):          # M3B-like, and two near-continuous soaks
        pred = 10000.0 + 1000 * i
        truth = pred * (1 + (f - 1) * d) * (1 - w + w * rho) * (1 + (0 if noise is None else noise[i]))
        rows.append({"run_id": f"r{i}", "truth_J": truth, "pred_no_soak_J": pred, "infer_duty": d, "idle_share": w})
    return pd.DataFrame(rows)


def test_fit_recovers_the_generating_parameters():
    m = soak.fit_soak(_runs(1.06, 0.99).iloc[[0, 1]])
    assert m.f_soak == pytest.approx(1.06, abs=1e-4) and m.idle_ratio == pytest.approx(0.99, abs=1e-4)


def test_duty_weighting_is_what_the_evidence_says():
    # evidence (rev1_audit.txt): M3B truth 10151.902 J, no-soak error -0.305 %, infer duty 0.221, f = 1.057 -> +0.952 % (global factor: +5.4 %)
    pred = 10151.902 * (1 - 0.00305)
    m = soak.SoakModel(1.057, 1.0)
    assert 100 * (m.predict(pred, 0.221, 0.777) / 10151.902 - 1) == pytest.approx(0.952, abs=0.03)
    assert 100 * (pred * 1.057 / 10151.902 - 1) == pytest.approx(5.4, abs=0.1)


def test_loo_on_exact_data_is_zero_and_the_exit_is_met():
    loo = soak.loo_long_runs(_runs())
    assert loo["ape"].max() < 1e-6 and soak.soak_exit_stat(loo) <= 3.0


def test_loo_flags_a_run_that_breaks_the_model():
    loo = soak.loo_long_runs(_runs(noise=[0.0, 0.0, 0.05]))
    assert soak.soak_exit_stat(loo) > 3.0 and set(loo["run_id"]) == {"r0", "r1", "r2"}


def test_scope_bound_when_d3_is_b():
    assert soak.SOAK_SCOPE_S == 1800.0 == deploy.SOAK_RAMP_S
    assert soak.scope_reason(2160, soak_enabled=False) == "longer than 30 min (D3 = B)"
    assert soak.scope_reason(1800, soak_enabled=False) is None and soak.scope_reason(2160, soak_enabled=True) is None


def test_apply_soak_scales_a_long_mission_and_leaves_a_short_one():
    ph = lambda kind, E, d: {"kind": kind, "E_J": E, "duration_s": d}
    long_ = {"E_J": 1000.0, "lo_J": 950.0, "hi_J": 1050.0, "duration_s": 2160.0, "flags": [mission.SOAK_NOT_MODELLED],
             "phases": [ph("infer", 300.0, 650.0), ph("idle", 700.0, 1510.0)]}
    out = soak.apply_soak(long_, soak.SoakModel(1.06, 1.0))
    k = 1 + 0.06 * (650.0 / 2160.0)
    assert out["E_J"] == pytest.approx(1000.0 * k) and "soak model (duty-weighted)" in out["flags"] and mission.SOAK_NOT_MODELLED not in out["flags"]
    assert out["hi_J"] - out["E_J"] > 50.0 * k and out["E_J"] - out["lo_J"] > 50.0 * k
    short = {**long_, "duration_s": 1500.0}
    assert soak.apply_soak(short, soak.SoakModel(1.06, 1.0)) == short


def test_state_roundtrip():
    m = soak.SoakModel(1.04, 0.995)
    assert soak.SoakModel.from_state(json.loads(json.dumps(m.state()))).predict(100.0, 0.5, 0.3) == m.predict(100.0, 0.5, 0.3)


def test_apply_soak_includes_generate_quadrature_and_does_not_mutate_input():
    ph = lambda kind, E, d: {"kind": kind, "E_J": E, "duration_s": d}
    long_ = {
        "E_J": 1000.0,
        "lo_J": 950.0,
        "hi_J": 1050.0,
        "Wh": 1000.0 / 3600.0,
        "duration_s": 2000.0,
        "flags": [mission.SOAK_NOT_MODELLED, "other flag"],
        "phases": [ph("generate", 400.0, 500.0), ph("idle", 600.0, 1500.0)],
    }
    orig_flags = list(long_["flags"])
    m = soak.SoakModel(1.08, 0.98)
    out = soak.apply_soak(long_, m)
    duty = 500.0 / 2000.0
    idle_share = 600.0 / 1000.0
    k = (1.0 + 0.08 * duty) * (1.0 - idle_share + idle_share * 0.98)
    expected_spread = math.hypot(50.0 * k, soak.SOAK_UNC * 400.0)
    assert out["E_J"] == pytest.approx(1000.0 * k)
    assert out["Wh"] == pytest.approx(1000.0 * k / 3600.0)
    assert out["hi_J"] - out["E_J"] == pytest.approx(expected_spread)
    assert out["E_J"] - out["lo_J"] == pytest.approx(expected_spread)
    assert out["flags"] == ["soak model (duty-weighted)", "other flag"]
    assert long_["flags"] == orig_flags
    assert long_["E_J"] == 1000.0
    at_boundary = {**long_, "duration_s": soak.SOAK_SCOPE_S}
    assert soak.apply_soak(at_boundary, m) == at_boundary


def test_validation_errors():
    df = _runs()
    with pytest.raises(ValueError, match="missing"):
        soak.fit_soak(df.drop(columns=["idle_share"]))
    bad = df.copy()
    bad.loc[1, "truth_J"] = float("nan")
    with pytest.raises(ValueError, match="NaN"):
        soak.fit_soak(bad)
    with pytest.raises(ValueError, match="3"):
        soak.loo_long_runs(df.iloc[:2])
    with pytest.raises(ValueError):
        soak.SoakModel.from_state({"f_soak": 1.05})
