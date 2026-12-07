"""Tests for R8 seen-model LOCO (K = models), unseen blind energy, and blind int8 statistic."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import mode_a
import mode_a_models as mm
import r8models as r8m
import r8seen as r8s

REPO = Path(__file__).resolve().parents[2]
T = pd.read_csv(REPO / "analytics" / "reports" / "r7" / "mode_a_configs_r7.csv")
T["family"] = T["base_model"].map(mm.family_of)


def test_nested_loco_reproduces_the_evidence():
    n = r8s.nested_loco(T)
    assert (len(n.pred), n.k_models, n.n_pool) == (93, 23, 105)
    assert Counter(n.picks) == Counter({"LOCO_M1Ridge_a0.01": 73, "LOCO_M1Ridge_a0.1": 20})
    assert n.mdape_pct == pytest.approx(4.3406, abs=0.01)
    assert n.p90_pct == pytest.approx(11.4017, abs=0.01)
    assert n.max_pct == pytest.approx(31.866, abs=0.01)
    assert n.qcf_oof_m == pytest.approx(0.139495, abs=2e-4)
    assert n.hw_oof_m_pct == pytest.approx(13.9948, abs=0.02)
    assert n.loo_coverage_pct == pytest.approx(94.6237, abs=0.01)
    assert n.vit_mdape_pct == pytest.approx(6.7043, abs=0.02)
    assert n.core_mdape_pct == pytest.approx(3.8055, abs=0.02)
    assert n.ape.shape == (93,)


def test_seen_band_uses_models_not_rows_or_folds(monkeypatch):
    calls = []
    real = mode_a.conformal_halfwidth
    monkeypatch.setattr(
        mode_a,
        "conformal_halfwidth",
        lambda r, w, alpha=0.1, n_folds=None: calls.append(n_folds) or real(r, w, alpha, n_folds),
    )
    models = np.repeat([f"m{i}" for i in range(23)], [5, 4, 4, 4] * 5 + [4, 4, 4])[:93]  # 93 rows, 23 models
    r8s.seen_conformal(np.abs(np.random.default_rng(1).normal(0, 0.1, 93)), models, n_models=23)
    assert calls == [23]
    lvl = lambda k: min(1.0, 0.9 * (1 + 1 / k))
    assert lvl(23) == pytest.approx(0.9391, abs=1e-4)
    assert lvl(93) < lvl(23)
    assert lvl(5) == 1.0  # K = 5 folds saturates the level


def test_max_fallback_widens_never_narrows():
    r = np.array([0.01] * 90 + [0.5] * 3)
    ids = np.array([f"m{i % 23}" for i in range(93)])
    assert r8s.seen_conformal(r, ids, 23, method="max") == pytest.approx(0.5)
    assert r8s.seen_conformal(r, ids, 23, method="max") >= r8s.seen_conformal(r, ids, 23, method="conformal")


def test_unseen_blind_reproduces_the_evidence():
    p = r8m.nested_power(T)
    f = r8s.slomo_blind(T, p.pred)
    u = r8s.unseen_stats(T, f)
    assert u["core_fp32"]["mdape_pct"] == pytest.approx(6.2461, abs=0.01)
    assert u["core_fp32"]["maxape_pct"] == pytest.approx(46.8178, abs=0.05)
    assert u["core_fp32"]["qcf"] == pytest.approx(0.28013, abs=5e-4)
    assert u["vit_fp32"]["qcf"] == pytest.approx(0.3028, abs=5e-4)
    assert (u["fp32_113"]["n"], u["fp32_113"]["k_models"]) == (113, 35)
    assert (u["core_fp32"]["n"], u["core_fp32"]["k_models"]) == (93, 29)
    assert (u["vit_fp32"]["n"], u["vit_fp32"]["k_models"]) == (20, 6)


def test_p3a_statistic_is_the_smaller_int8_median():
    f = r8s.slomo_blind(T, r8m.nested_power(T).pred)
    s = r8s.int8_blind_median(f, T)
    assert s["M4L_x_nested_RQP"] == pytest.approx(24.2815, abs=0.02)
    assert s["M1Ridge_a1_E2E"] == pytest.approx(15.2574, abs=0.02)
    assert s["statistic"] == min(s["M4L_x_nested_RQP"], s["M1Ridge_a1_E2E"])
    assert s["statistic"] > 10.0


def test_loco_pick_ignores_the_held_out_configuration():
    i = r8s.seen_pool(T)[1][0]
    T2 = T.copy()
    T2.loc[T2.index[i], "energy_mJ"] *= 10
    assert r8s.loco_outer_pick(T2, i) == r8s.loco_outer_pick(T, i)


def test_loco_variants_select_final_and_fit_seen():
    assert len(r8s.LOCO_VARIANTS) == 9
    assert r8s.select_final_loco(T) == "LOCO_M1Ridge_a0.01"
    with pytest.raises(ValueError):
        r8s.SeenModel("LOCO_M1Ridge_a0.01").predict(T)
    with pytest.raises(ValueError):
        r8s.fit_seen(T, "unknown_variant")
    fp_t4, _, _ = r8s.seen_pool(T)
    for v in ("LOCO_M1Ridge_a0.01", "LOCO_raw_energy_a0.1", "LOCO_lat_x_pwr_a0.1"):
        mdl = r8s.fit_seen(T, v)
        pred = mdl.predict(fp_t4)
        assert pred.shape == (len(fp_t4),) and (pred > 0).all()
    m_best = r8s.fit_seen(T, r8s.select_final_loco(T))
    assert np.median(np.abs(m_best.predict(fp_t4) / fp_t4["energy_mJ"].to_numpy(float) - 1.0)) < 0.05


def test_unseen_blind_model_fit_predict_and_band():
    ub = r8s.UnseenBlind()
    with pytest.raises(ValueError):
        ub.predict_energy(T)
    with pytest.raises(ValueError):
        ub.predict_latency(T)
    with pytest.raises(ValueError):
        ub.band("core")
    ub.fit(T)
    pe = ub.predict_energy(T)
    pl = ub.predict_latency(T)
    assert pe.shape == (153,) and (pe > 0).all()
    assert pl.shape == (153,) and (pl > 0).all()
    assert ub.band("core") == pytest.approx(0.28013, abs=5e-4)
    assert ub.band("vit") == pytest.approx(0.3028, abs=5e-4)
    with pytest.raises(ValueError):
        ub.band("unknown_group")
