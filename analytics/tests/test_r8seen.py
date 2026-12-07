"""Tests for R8 seen-model LOCO (K = models), unseen blind energy, and blind int8 statistic."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import mode_a
import mode_a_models as mm
import r8models as r8m
import r8seen as r8s

REPO = Path(__file__).resolve().parents[2]
EVID_DIR = REPO / "docs" / "review" / "r8-evidence"
EVID_JSON = json.loads((EVID_DIR / "nested_cv_summary.json").read_text())
T = pd.read_csv(REPO / "analytics" / "reports" / "r7" / "mode_a_configs_r7.csv")
T["family"] = T["base_model"].map(mm.family_of)


def test_nested_loco_reproduces_the_evidence():
    sl = EVID_JSON["seen_loco"]
    sn = sl["nested"]
    n = r8s.nested_loco(T)
    assert (len(n.pred), n.k_models, n.n_pool) == (
        sl["n_test_configs"],
        sl["k_multi_models"],
        sl["n_train_pool"],
    )
    assert Counter(n.picks) == Counter(sn["pick_counts"])
    assert n.mdape_pct == pytest.approx(sn["mdape_pct"], rel=1e-6, abs=1e-9)
    assert n.p90_pct == pytest.approx(sn["p90_pct"], rel=1e-6, abs=1e-9)
    assert n.max_pct == pytest.approx(sn["max_pct"], rel=1e-6, abs=1e-9)
    assert n.qcf_oof_m == pytest.approx(sn["qcf_oof_m"], rel=1e-6, abs=1e-9)
    assert n.hw_oof_m_pct == pytest.approx(sn["hw_oof_m_pct"], rel=1e-6, abs=1e-9)
    assert n.loo_coverage_pct == pytest.approx(sn["oof_cov_m_pct"], rel=1e-6, abs=1e-9)
    assert n.vit_mdape_pct == pytest.approx(sn["vit_mdape_pct"], rel=1e-6, abs=1e-9)
    assert n.core_mdape_pct == pytest.approx(sn["core_mdape_pct"], rel=1e-6, abs=1e-9)
    assert n.ape.shape == (sl["n_test_configs"],)


def test_seen_band_uses_models_not_rows_or_folds(monkeypatch):
    calls = []
    real = mode_a.conformal_halfwidth
    monkeypatch.setattr(
        mode_a,
        "conformal_halfwidth",
        lambda r, w, alpha=0.1, n_folds=None: calls.append(n_folds) or real(r, w, alpha, n_folds),
    )
    fp_t4, pool_list, multi_models = r8s.seen_pool(T)
    pool_df = fp_t4.iloc[pool_list]
    bm_te = pool_df["base_model"].astype(str).to_numpy()
    best_variant = min(EVID_JSON["seen_loco"]["fixed_variants"], key=lambda v: v["mdape_pct"])["variant"]
    mdl = r8s.fit_seen(T, best_variant)
    resid = np.abs(np.log(pool_df["energy_mJ"].to_numpy(float) / mdl.predict(pool_df)))

    k_true = len(multi_models)
    assert k_true == EVID_JSON["seen_loco"]["k_multi_models"]
    q_models = r8s.seen_conformal(resid, bm_te, n_models=k_true)
    assert calls == [k_true]
    q_folds5 = r8s.seen_conformal(resid, bm_te, n_models=5)
    assert calls == [k_true, 5]
    assert q_folds5 > q_models


def test_max_fallback_widens_never_narrows():
    r = np.array([0.01] * 90 + [0.5] * 3)
    ids = np.array([f"m{i % 23}" for i in range(93)])
    assert r8s.seen_conformal(r, ids, 23, method="max") == pytest.approx(0.5)
    assert r8s.seen_conformal(r, ids, 23, method="max") >= r8s.seen_conformal(r, ids, 23, method="conformal")


def test_fast_row_weights_match_mm_row_weights_on_r7():
    y_l = T["latency_ms"].to_numpy(float)
    bm_u, bm_codes = np.unique(T["base_model"].astype(str).to_numpy(), return_inverse=True)
    full_mask = np.ones(len(T), dtype=bool)
    assert np.allclose(
        r8s._fast_row_weights(bm_codes, len(bm_u), y_l, full_mask),
        mm._row_weights(T, y_l),
        rtol=1e-12,
        atol=0.0,
    )

    fp_t4, pool_list, _ = r8s.seen_pool(T)
    y_l4 = fp_t4["latency_ms"].to_numpy(float)
    bm_u4, bm_codes4 = np.unique(fp_t4["base_model"].astype(str).to_numpy(), return_inverse=True)
    tr_mask = np.ones(len(fp_t4), dtype=bool)
    tr_mask[pool_list[0]] = False
    assert np.allclose(
        r8s._fast_row_weights(bm_codes4, len(bm_u4), y_l4, tr_mask),
        mm._row_weights(fp_t4[tr_mask], y_l4[tr_mask]),
        rtol=1e-12,
        atol=0.0,
    )


def test_unseen_blind_reproduces_the_evidence():
    ev_m1 = EVID_JSON["mode_a_e2e"]["methods"]["M1Ridge_fp32only"]
    p = r8m.nested_power(T)
    f = r8s.slomo_blind(T, p.pred)
    u = r8s.unseen_stats(T, f)
    for g in ("fp32_113", "core_fp32", "vit_fp32"):
        assert (u[g]["n"], u[g]["k_models"]) == (ev_m1[g]["n"], ev_m1[g]["k_models"])
        assert u[g]["mdape_pct"] == pytest.approx(ev_m1[g]["mdape_pct"], rel=1e-6, abs=1e-9)
        assert u[g]["p90_pct"] == pytest.approx(ev_m1[g]["p90_pct"], rel=1e-6, abs=1e-9)
        assert u[g]["maxape_pct"] == pytest.approx(ev_m1[g]["maxape_pct"], rel=1e-6, abs=1e-9)
        assert u[g]["qcf"] == pytest.approx(ev_m1[g]["qcf"], rel=1e-6, abs=1e-9)
        assert u[g]["hw_pct"] == pytest.approx(ev_m1[g]["hw_pct"], rel=1e-6, abs=1e-9)


def test_slomo_blind_reproduces_evidence_fp32only_csv():
    # `pred_E_M1_fp32only` in nested_cv_mode_a_e2e.csv holds S-LOMO predictions (not in-sample fit).
    ev_df = pd.read_csv(EVID_DIR / "nested_cv_mode_a_e2e.csv")
    f = r8s.slomo_blind(T, r8m.nested_power(T).pred)
    merged = ev_df[["config_key", "quant", "pred_E_M1_fp32only"]].merge(
        f[["config_key", "pred_E_M1_fp32only"]],
        on="config_key",
        suffixes=("_ev", "_got"),
    )
    assert len(merged) == len(ev_df)
    fp32_rows = merged["quant"] == "fp32"
    assert merged.loc[fp32_rows, "pred_E_M1_fp32only_got"].to_numpy(float) == pytest.approx(
        merged.loc[fp32_rows, "pred_E_M1_fp32only_ev"].to_numpy(float),
        rel=1e-6,
        abs=1e-9,
    )
    assert merged.loc[~fp32_rows, "pred_E_M1_fp32only_got"].isna().all()
    assert merged.loc[~fp32_rows, "pred_E_M1_fp32only_ev"].isna().all()


def test_p3a_statistic_is_the_smaller_int8_median():
    em = EVID_JSON["mode_a_e2e"]["methods"]
    exp_m4 = em["M4L_x_nested_RQP"]["int8_36"]["mdape_pct"]
    exp_m1 = em["M1Ridge_a1_E2E"]["int8_36"]["mdape_pct"]
    f = r8s.slomo_blind(T, r8m.nested_power(T).pred)
    s = r8s.int8_blind_median(f, T)
    assert s["M4L_x_nested_RQP"] == pytest.approx(exp_m4, rel=1e-6, abs=1e-9)
    assert s["M1Ridge_a1_E2E"] == pytest.approx(exp_m1, rel=1e-6, abs=1e-9)
    assert s["statistic"] == pytest.approx(min(exp_m4, exp_m1), rel=1e-6, abs=1e-9)
    assert s["statistic"] == min(s["M4L_x_nested_RQP"], s["M1Ridge_a1_E2E"])
    assert s["statistic"] > 10.0


def test_loco_pick_ignores_the_held_out_configuration():
    i = r8s.seen_pool(T)[1][0]
    T2 = T.copy()
    T2.loc[T2.index[i], "energy_mJ"] *= 10
    assert r8s.loco_outer_pick(T2, i) == r8s.loco_outer_pick(T, i)


def test_loco_variants_select_final_and_fit_seen():
    assert len(r8s.LOCO_VARIANTS) == 9
    expected_best = min(EVID_JSON["seen_loco"]["fixed_variants"], key=lambda v: v["mdape_pct"])["variant"]
    assert r8s.select_final_loco(T) == expected_best
    with pytest.raises(ValueError):
        r8s.SeenModel(expected_best).predict(T)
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
    ev_m1 = EVID_JSON["mode_a_e2e"]["methods"]["M1Ridge_fp32only"]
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
    assert pe.shape == (len(T),) and (pe > 0).all()
    assert pl.shape == (len(T),) and (pl > 0).all()
    for arg, grp in (
        ("core", "core_fp32"),
        ("core_fp32", "core_fp32"),
        ("vit", "vit_fp32"),
        ("vit_fp32", "vit_fp32"),
        ("all", "fp32_113"),
        ("fp32_113", "fp32_113"),
    ):
        assert ub.band(arg) == pytest.approx(ev_m1[grp]["qcf"], rel=1e-6, abs=1e-9)
    with pytest.raises(ValueError) as exc_info:
        ub.band("unknown_group")
    for accepted in ("core", "core_fp32", "vit", "vit_fp32", "all", "fp32_113"):
        assert accepted in str(exc_info.value)
        assert accepted in (r8s.UnseenBlind.band.__doc__ or "")


def test_unseen_blind_fit_requires_aligned_slomo_frame():
    slomo_df = r8s.slomo_blind(T, r8m.nested_power(T).pred)
    with pytest.raises(ValueError):
        r8s.UnseenBlind().fit(T, slomo_frame=slomo_df.iloc[:-1])
    with pytest.raises(ValueError):
        r8s.UnseenBlind().fit(T, slomo_frame=slomo_df.iloc[::-1])
    reindexed = slomo_df.copy()
    reindexed.index = reindexed.index + 1
    with pytest.raises(ValueError):
        r8s.UnseenBlind().fit(T, slomo_frame=reindexed)
    ub = r8s.UnseenBlind().fit(T, slomo_frame=slomo_df)
    ev_m1 = EVID_JSON["mode_a_e2e"]["methods"]["M1Ridge_fp32only"]
    assert ub.band("core") == pytest.approx(ev_m1["core_fp32"]["qcf"], rel=1e-6, abs=1e-9)
