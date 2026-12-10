#!/usr/bin/env python3
"""Pre-registered nested cross-validation & empirical quadrature audit for R8.

Computes ALL nested CV metrics, conformal half-widths, group E2E bands,
LM prefill/decode residual correlation, and exact all-pairs quadrature vs
linear coverage directly from raw training tables and mission CSVs.
No hardcoded empirical result constants anywhere.

Outputs (in docs/review/r8-evidence/):
  - nested_cv.txt              Human-readable summary & exit margins
  - nested_cv_summary.json     Machine-readable metrics for downstream scripts
  - nested_cv_mode_a_power.csv Per-row 35x34 outer nested power predictions (n=153)
  - nested_cv_mode_a_e2e.csv   Per-row 35x34 S-LOMO blind E2E energy predictions (n=153)
  - nested_cv_lm.csv           Per-row 5x4 outer nested LM predictions (n=50 gated rows)
  - nested_cv_seen_loco.csv    Per-row 93x92 outer nested seen-model LOCO predictions (n=93)
"""
from __future__ import annotations

import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls

EVID_DIR = Path(__file__).resolve().parent
REPO = EVID_DIR.parents[2]
ANALYTICS = REPO / "analytics"
R7_DIR = ANALYTICS / "reports" / "r7"
R6_DIR = ANALYTICS / "reports" / "r6"
R5_DIR = ANALYTICS / "reports" / "r5"

sys.path.insert(0, str(ANALYTICS))
sys.path.insert(0, str(EVID_DIR))

import lm as lm_mod  # noqa: E402
import mode_a  # noqa: E402
import mode_a_models as mm  # noqa: E402
from diag_gates_qshare import build_roofline_qshare_features  # noqa: E402

VIT_FAMS = {"vit", "swin", "maxvit"}


def fit_std_ridge(X: np.ndarray, y: np.ndarray, sw: np.ndarray | None, alpha: float) -> tuple:
    """Weighted Standardized Ridge matching sklearn Pipeline(StandardScaler, Ridge(alpha)) to ~1e-14."""
    mu = X.mean(axis=0)
    sig = X.std(axis=0, ddof=0)
    sig[sig == 0.0] = 1.0
    Xs = (X - mu) / sig
    if sw is None:
        ym = float(y.mean())
        xm = np.zeros(X.shape[1])
        w = np.linalg.solve(Xs.T @ Xs + alpha * np.eye(X.shape[1]), Xs.T @ (y - ym))
        return mu, sig, xm, ym, w
    sw_n = sw / sw.sum()
    xm = sw_n @ Xs
    ym = float(sw_n @ y)
    Xc = Xs - xm
    w_s = sw_n * len(y)
    XtW = Xc.T * w_s
    w = np.linalg.solve(XtW @ Xc + alpha * np.eye(X.shape[1]), XtW @ (y - ym))
    return mu, sig, xm, ym, w


def pred_std_ridge(X: np.ndarray, tup: tuple) -> np.ndarray:
    """Predict from (mu, sig, xm, ym, w) returned by fit_std_ridge."""
    mu, sig, xm, ym, w = tup
    return ym + (((X - mu) / sig) - xm) @ w


def sym_hw(q: float) -> float:
    """Symmetric percentage half-width (exp(q) - exp(-q)) / 2 * 100."""
    return (math.exp(q) - math.exp(-q)) / 2.0 * 100.0


def fast_row_weights(bm_codes: np.ndarray, n_bm: int, y_arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Exact pure-numpy match to mode_a_models._row_weights."""
    counts = np.bincount(bm_codes[mask], minlength=n_bm)
    return 1.0 / (y_arr[mask] * np.sqrt(counts[bm_codes[mask]]))


def group_stats(y: np.ndarray, p: np.ndarray, w: np.ndarray, n_models: int, label_keys: list[str] | None = None) -> dict:
    """Compute MdAPE, P90, MaxAPE, worst config, conformal qcf and symmetric hw."""
    ape = np.abs(p / y - 1.0) * 100.0
    log_r = np.abs(np.log(y / p))
    q = float(mode_a.conformal_halfwidth(log_r, w, alpha=0.1, n_folds=n_models))
    wi = int(np.argmax(ape))
    return {
        "n": int(len(y)),
        "k_models": int(n_models),
        "mdape_pct": float(np.median(ape)),
        "p90_pct": float(np.quantile(ape, 0.90)),
        "maxape_pct": float(np.max(ape)),
        "worst_key": label_keys[wi] if label_keys else "",
        "qcf": q,
        "hw_pct": sym_hw(q),
    }


def compute_pair_coverage(
    y: np.ndarray,
    p: np.ndarray,
    d_qcf: np.ndarray,
    groups: np.ndarray,
    same_fn=None,
) -> dict:
    """Deterministic all-pairs empirical quadrature vs linear band coverage on linear scale."""
    dhi = p * (np.exp(d_qcf) - 1.0)
    dlo = p * (1.0 - np.exp(-d_qcf))
    same_q, same_l, diff_q, diff_l = [], [], [], []
    n = len(y)
    for i in range(n):
        yt = y[i] + y[i + 1 :]
        pt = p[i] + p[i + 1 :]
        qhi = np.hypot(dhi[i], dhi[i + 1 :])
        qlo = np.hypot(dlo[i], dlo[i + 1 :])
        lhi = dhi[i] + dhi[i + 1 :]
        llo = dlo[i] + dlo[i + 1 :]
        cq = (yt >= pt - qlo) & (yt <= pt + qhi)
        cl = (yt >= pt - llo) & (yt <= pt + lhi)
        if same_fn is None:
            is_same = groups[i] == groups[i + 1 :]
        else:
            is_same = same_fn(i)
        if np.any(is_same):
            same_q.extend(cq[is_same].tolist())
            same_l.extend(cl[is_same].tolist())
        if np.any(~is_same):
            diff_q.extend(cq[~is_same].tolist())
            diff_l.extend(cl[~is_same].tolist())
    return {
        "n_distinct": int(len(diff_q)),
        "distinct_quad_cov_pct": float(np.mean(diff_q) * 100.0) if diff_q else float("nan"),
        "distinct_lin_cov_pct": float(np.mean(diff_l) * 100.0) if diff_l else float("nan"),
        "n_same": int(len(same_q)),
        "same_quad_cov_pct": float(np.mean(same_q) * 100.0) if same_q else float("nan"),
        "same_lin_cov_pct": float(np.mean(same_l) * 100.0) if same_l else float("nan"),
    }


# ---------------------------------------------------------------------------
# 1. Mode A Power Nested 35x34 S-LOMO (23 variants)
# ---------------------------------------------------------------------------

def run_mode_a_power_nested(mac: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """35x34 outer-inner nested S-LOMO over 3 M4Physics + 20 Roofline+q_share variants."""
    y = mac["mean_P_W"].to_numpy(float)
    bm = mac["base_model"].to_numpy(str)
    models = sorted(np.unique(bm))
    n_models = len(models)
    n_per_m = mac.groupby("base_model")["base_model"].transform("size").to_numpy(float)
    sw_lin = (1.0 / (y * np.sqrt(n_per_m))) ** 2
    sw_log = 1.0 / n_per_m
    sw_one = np.ones(len(mac))

    X_map = {
        "M4": mm.M4Physics.power_design(mac, hooks=False, mem_terms=True),
        "RQ10": build_roofline_qshare_features(mac, 10.0),
        "RQ20": build_roofline_qshare_features(mac, 20.0),
    }
    # 23 variants: 3 M4Physics(a in {0.1,1,10}, lin, weighted)
    # + 20 RQ(ai0 in {10,20} x {(lin, weighted), (log, unweighted)} x a in {0.1,0.3,1,3,10})
    variants = [("M4", False, True, a) for a in (0.1, 1.0, 10.0)] + [
        (ai0, lt, not lt, a)
        for ai0 in ("RQ10", "RQ20")
        for lt in (False, True)
        for a in (0.1, 0.3, 1.0, 3.0, 10.0)
    ]

    def fit_pred(v, tr: np.ndarray, te: np.ndarray) -> np.ndarray:
        kind, log_t, weighted, alpha = v
        X = X_map[kind]
        sw = (sw_lin[tr] if not log_t else sw_log[tr]) if weighted else sw_one[tr]
        sw = sw / sw.mean()
        yt = np.log(y[tr]) if log_t else y[tr]
        tup = fit_std_ridge(X[tr], yt, sw, alpha)
        p = pred_std_ridge(X[te], tup)
        return np.exp(p) if log_t else np.maximum(p, 1e-9)

    idx_by_m = {m: np.where(bm == m)[0] for m in models}

    # Precompute unordered pairs (m1 < m2) for all 23 variants -> ~2.5s exact nested CV
    pair_cache: dict[tuple[str, str, int], tuple[np.ndarray, np.ndarray]] = {}
    for i, m1 in enumerate(models):
        te1 = idx_by_m[m1]
        for m2 in models[i + 1 :]:
            te2 = idx_by_m[m2]
            tr = (bm != m1) & (bm != m2)
            for vi, v in enumerate(variants):
                kind, log_t, weighted, alpha = v
                X = X_map[kind]
                sw = (sw_lin[tr] if not log_t else sw_log[tr]) if weighted else sw_one[tr]
                sw = sw / sw.mean()
                yt = np.log(y[tr]) if log_t else y[tr]
                tup = fit_std_ridge(X[tr], yt, sw, alpha)
                p1 = pred_std_ridge(X[te1], tup)
                p2 = pred_std_ridge(X[te2], tup)
                pair_cache[(m1, m2, vi)] = (
                    np.exp(p1) if log_t else np.maximum(p1, 1e-9),
                    np.exp(p2) if log_t else np.maximum(p2, 1e-9),
                )

    # Full 35-model S-LOMO for baseline M4(a=1.0) and best-optimistic variant tracking
    oof_all_v = np.zeros((len(variants), len(mac)))
    for vi, v in enumerate(variants):
        for m in models:
            tr, te = bm != m, idx_by_m[m]
            oof_all_v[vi, te] = fit_pred(v, tr, te)

    opt_scores = [
        mode_a._balanced([y[idx_by_m[m]] for m in models], [oof_all_v[vi, idx_by_m[m]] for m in models])
        for vi in range(len(variants))
    ]
    opt_vi = int(np.argmin(opt_scores))

    # Outer nested loop
    nested_p = np.zeros(len(mac))
    oof_qcf_fold = np.zeros(len(mac))
    picks = []
    for m_out in models:
        inner_models = [m for m in models if m != m_out]
        best_sc, best_vi = float("inf"), 0
        for vi in range(len(variants)):
            y_parts = [y[idx_by_m[mi]] for mi in inner_models]
            p_parts = []
            for mi in inner_models:
                if m_out < mi:
                    p_parts.append(pair_cache[(m_out, mi, vi)][1])
                else:
                    p_parts.append(pair_cache[(mi, m_out, vi)][0])
            sc = mode_a._balanced(y_parts, p_parts)
            if sc < best_sc:
                best_sc, best_vi = sc, vi
        picks.append((m_out, str(variants[best_vi])))
        nested_p[idx_by_m[m_out]] = fit_pred(variants[best_vi], bm != m_out, idx_by_m[m_out])

    # OOF conformal residual halfwidth per held-out model (leave-one-model-out conformal band)
    w_bal = 1.0 / n_per_m
    log_r_all = np.abs(np.log(y / nested_p))
    for m_out in models:
        keep = bm != m_out
        q_f = float(mode_a.conformal_halfwidth(log_r_all[keep], w_bal[keep], alpha=0.1, n_folds=n_models - 1))
        oof_qcf_fold[bm == m_out] = q_f

    # Load timing calibration uncertainty for Cal-ModeA combined conformal band
    tcal = json.loads((R7_DIR / "p7" / "timing_calibration_p7.json").read_text())
    rel_cal = float(tcal["rel"])  # 0.04349
    pinned_p90_rel = float(tcal["cross_day"][0]["p90"])  # 0.00751

    m4_p = oof_all_v[variants.index(("M4", False, True, 1.0))]
    opt_p = oof_all_v[opt_vi]

    vit_mask = mac["family"].isin(VIT_FAMS).to_numpy()
    fp32_mask = (mac["quant"] == "fp32").to_numpy()
    i8_mask = mac["is_int8"].to_numpy() == 1
    core_mask = ~vit_mask

    groups = {}
    keys = mac["config_key"].tolist()
    for gname, mask in [
        ("all_153", np.ones(len(mac), dtype=bool)),
        ("fp32_113", fp32_mask),
        ("core_125", core_mask),
        ("vit_28", vit_mask),
        ("int8_36", i8_mask),
    ]:
        st_m4 = group_stats(y[mask], m4_p[mask], w_bal[mask], int(mac.loc[mask, "base_model"].nunique()), [keys[i] for i in np.where(mask)[0]])
        st_opt = group_stats(y[mask], opt_p[mask], w_bal[mask], int(mac.loc[mask, "base_model"].nunique()), [keys[i] for i in np.where(mask)[0]])
        st_nest = group_stats(y[mask], nested_p[mask], w_bal[mask], int(mac.loc[mask, "base_model"].nunique()), [keys[i] for i in np.where(mask)[0]])
        q_cal_rel = math.hypot(st_nest["qcf"], math.log1p(rel_cal))
        q_cal_pin = math.hypot(st_nest["qcf"], math.log1p(pinned_p90_rel))
        st_nest["cal_hw_rel_pct"] = sym_hw(q_cal_rel)
        st_nest["cal_hw_pinned_pct"] = sym_hw(q_cal_pin)
        groups[gname] = {"m4_baseline": st_m4, "optimistic": st_opt, "nested": st_nest}

    pair_cov = compute_pair_coverage(y, nested_p, oof_qcf_fold, bm)

    out_df = mac[["config_key", "base_model", "family", "quant", "imgsz", "cpu_mhz", "threads", "mean_P_W", "energy_mJ", "latency_ms"]].copy()
    out_df["pred_P_M4_slomo"] = m4_p
    out_df["pred_P_opt_slomo"] = opt_p
    out_df["pred_P_nested"] = nested_p
    out_df["abs_ape_nested_pct"] = np.abs(nested_p / y - 1.0) * 100.0
    out_df["log_resid_nested"] = np.log(y / nested_p)
    out_df["oof_qcf_P"] = oof_qcf_fold

    res = {
        "n_variants": len(variants),
        "opt_winner": str(variants[opt_vi]),
        "outer_pick_counts": dict(Counter(p[1] for p in picks)),
        "timing_rel_p7": rel_cal,
        "timing_pinned_p90": pinned_p90_rel,
        "groups": groups,
        "pair_coverage": pair_cov,
    }
    return res, out_df


# ---------------------------------------------------------------------------
# 2. Mode A E2E Blind Energy S-LOMO (35 models)
# ---------------------------------------------------------------------------

def run_mode_a_e2e_slomo(mac: pd.DataFrame, power_df: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Compute S-LOMO blind E2E energy for M4L*nested_RQP, M4Physics, M1Ridge, M1L*nested_RQP, and nested E2E."""
    y_e = mac["energy_mJ"].to_numpy(float)
    y_l = mac["latency_ms"].to_numpy(float)
    bm = mac["base_model"].to_numpy(str)
    models = sorted(np.unique(bm))
    n_models = len(models)
    n_per_m = mac.groupby("base_model")["base_model"].transform("size").to_numpy(float)
    w_bal = 1.0 / n_per_m
    bm_u, bm_codes = np.unique(bm, return_inverse=True)

    X_l = mm.M4Physics.latency_design(mac, beta=1.0, hooks=False, attn=False)
    feats_m1 = mm.features_for(mac)
    X_m1 = mm.feature_matrix(mac, feats_m1)
    log_ye = np.log(y_e)
    log_yl = np.log(y_l)
    pred_p_rq = power_df["pred_P_nested"].to_numpy(float)

    pred_m4_lat = np.zeros(len(mac))
    pred_m1_lat = np.zeros(len(mac))
    pred_m4_e2e = np.zeros(len(mac))
    m1_e2e_cands = {0.1: np.zeros(len(mac)), 1.0: np.zeros(len(mac)), 10.0: np.zeros(len(mac))}
    for m in models:
        tr, te = bm != m, bm == m
        rw_l = fast_row_weights(bm_codes, n_models, y_l, tr)
        A_l = X_l[tr] * rw_l[:, None]
        sc_l = np.maximum(np.linalg.norm(A_l, axis=0), 1e-9)
        c_l, _ = nnls(A_l / sc_l, y_l[tr] * rw_l)
        pred_m4_lat[te] = np.maximum(X_l[te] @ (c_l / sc_l), 1e-9)
        tup_l1 = fit_std_ridge(X_m1[tr], log_yl[tr], None, 1.0)
        pred_m1_lat[te] = np.exp(pred_std_ridge(X_m1[te], tup_l1))
        pred_m4_e2e[te] = mm.M4Physics().fit(mac.iloc[tr], "energy_mJ", {"latency": {"beta": 1.0}, "power": {"alpha": 1.0, "mem_terms": True}}).predict(mac.iloc[te])
        for al in m1_e2e_cands:
            tup_e = fit_std_ridge(X_m1[tr], log_ye[tr], None, al)
            m1_e2e_cands[al][te] = np.exp(pred_std_ridge(X_m1[te], tup_e))

    pred_m4l_rqp = pred_m4_lat * pred_p_rq
    pred_m1l_rqp = pred_m1_lat * pred_p_rq

    # fp32-only M1Ridge(a=1.0) S-LOMO (matches R7/AUTO_R6 fp32 blind regime!)
    fp32_mask = (mac["quant"] == "fp32").to_numpy()
    pred_m1_fp32 = np.full(len(mac), float("nan"))
    for m in models:
        tr_fp = fp32_mask & (bm != m)
        te_fp = fp32_mask & (bm == m)
        if te_fp.sum():
            tup_fp = fit_std_ridge(X_m1[tr_fp], log_ye[tr_fp], None, 1.0)
            pred_m1_fp32[te_fp] = np.exp(pred_std_ridge(X_m1[te_fp], tup_fp))

    vit_mask = mac["family"].isin(VIT_FAMS).to_numpy()
    core_mask = ~vit_mask
    i8_mask = mac["is_int8"].to_numpy() == 1
    keys = mac["config_key"].tolist()

    methods = {
        "M4L_x_nested_RQP": (pred_m4l_rqp, [("all_153", np.ones(len(mac), bool)), ("core_125", core_mask), ("core_fp32", core_mask & fp32_mask), ("vit_28", vit_mask), ("vit_fp32", vit_mask & fp32_mask), ("int8_36", i8_mask)]),
        "M4Physics_E2E": (pred_m4_e2e, [("all_153", np.ones(len(mac), bool)), ("core_125", core_mask), ("vit_28", vit_mask)]),
        "M1Ridge_a1_E2E": (m1_e2e_cands[1.0], [("all_153", np.ones(len(mac), bool)), ("core_125", core_mask), ("core_fp32", core_mask & fp32_mask), ("vit_28", vit_mask), ("vit_fp32", vit_mask & fp32_mask), ("int8_36", i8_mask)]),
        "M1L_x_nested_RQP": (pred_m1l_rqp, [("all_153", np.ones(len(mac), bool)), ("core_125", core_mask), ("core_fp32", core_mask & fp32_mask), ("vit_28", vit_mask), ("vit_fp32", vit_mask & fp32_mask)]),
        "M1Ridge_fp32only": (pred_m1_fp32, [("fp32_113", fp32_mask), ("core_fp32", core_mask & fp32_mask), ("vit_fp32", vit_mask & fp32_mask)]),
    }
    summary = {}
    for mname, (pr, gmasks) in methods.items():
        summary[mname] = {}
        for gname, mask in gmasks:
            st = group_stats(y_e[mask], pr[mask], w_bal[mask], int(mac.loc[mask, "base_model"].nunique()), [keys[i] for i in np.where(mask)[0]])
            summary[mname][gname] = st

    # OOF conformal bands for M4L*RQP & M1Ridge_a1_E2E for pair quadrature check
    log_r_m4 = np.abs(np.log(y_e / pred_m4l_rqp))
    log_r_m1 = np.abs(np.log(y_e / m1_e2e_cands[1.0]))
    q_oof_m4 = np.zeros(len(mac))
    q_oof_m1 = np.zeros(len(mac))
    for m in models:
        keep = bm != m
        q_oof_m4[bm == m] = float(mode_a.conformal_halfwidth(log_r_m4[keep], w_bal[keep], alpha=0.1, n_folds=n_models - 1))
        q_oof_m1[bm == m] = float(mode_a.conformal_halfwidth(log_r_m1[keep], w_bal[keep], alpha=0.1, n_folds=n_models - 1))

    pair_cov = {
        "M4L_x_nested_RQP": compute_pair_coverage(y_e, pred_m4l_rqp, q_oof_m4, bm),
        "M1Ridge_a1_E2E": compute_pair_coverage(y_e, m1_e2e_cands[1.0], q_oof_m1, bm),
    }

    out_df = mac[["config_key", "base_model", "family", "quant", "imgsz", "cpu_mhz", "threads", "energy_mJ", "latency_ms", "mean_P_W"]].copy()
    out_df["pred_lat_M4"] = pred_m4_lat
    out_df["pred_lat_M1"] = pred_m1_lat
    out_df["pred_E_M4L_RQP"] = pred_m4l_rqp
    out_df["pred_E_M1L_RQP"] = pred_m1l_rqp
    out_df["pred_E_M1_all"] = m1_e2e_cands[1.0]
    out_df["pred_E_M1_fp32only"] = pred_m1_fp32
    return {"methods": summary, "pair_coverage": pair_cov}, out_df


# ---------------------------------------------------------------------------
# 3. LM 5x4 Nested LOMO (12 combinations)
# ---------------------------------------------------------------------------

def run_lm_nested() -> tuple[dict, pd.DataFrame]:
    """5x4 outer-inner nested LOMO on lm_table.csv (n=50 gated fp32/int8-dynamic rows)."""
    tbl = pd.read_csv(R7_DIR / "lm_table.csv")
    lt = tbl[tbl["quant"].isin(["fp32", "int8-dynamic"])].copy().reset_index(drop=True)
    lt["base_model"] = lt["model"]
    lt["u"] = 1.0 / lt["cpu_ghz"].astype(float)
    lt["s"] = lt["seq"].astype(float)
    lt["wb"] = lt["weight_bytes"].astype(float)
    lt["kvb"] = lt["kv_bytes"].astype(float)
    lt["L"] = lt["layers"].astype(float)
    models = sorted(lt["model"].unique())
    m_col = lt["model"].to_numpy(str)

    def dec_X(d: pd.DataFrame, q: str, mode: str) -> np.ndarray:
        u = d["u"].to_numpy(float)
        wb = d["wb"].to_numpy(float)
        kvb = d["kvb"].to_numpy(float)
        L = d["L"].to_numpy(float)
        if mode == "L1":
            return np.column_stack([wb * u, kvb * u, np.ones(len(d))])
        if mode == "SepQ_const":
            return (
                np.column_stack([wb, kvb, wb * u, np.ones(len(d))])
                if q == "fp32"
                else np.column_stack([wb * u, kvb * u, u, np.ones(len(d))])
            )
        if mode == "SepQ_L":
            return (
                np.column_stack([wb, kvb, wb * u])
                if q == "fp32"
                else np.column_stack([wb * u, kvb * u, L * u])
            )
        raise ValueError(mode)

    def pref_X(d: pd.DataFrame, q: str, mode: str) -> np.ndarray:
        u = d["u"].to_numpy(float)
        s = d["s"].to_numpy(float)
        wb = d["wb"].to_numpy(float)
        mac = d["macs_per_token"].to_numpy(float)
        att = d["attn_term"].to_numpy(float)
        if mode == "L1":
            return np.column_stack([mac * u, att * u, np.ones(len(d))])
        return (
            np.column_stack([wb / s, wb * u / s, mac * u, att * u, 1.0 / s, u])
            if q == "fp32"
            else np.column_stack([wb * u / s, mac * u, att * u, 1.0 / s, u])
        )

    def fit_pred_combo(tr_idx: np.ndarray, te_idx: np.ndarray, dm: str, pm: str, sp: bool) -> dict:
        tr = lt.iloc[tr_idx]
        te = lt.iloc[te_idx]
        out: dict[str, np.ndarray] = {}
        for col, fn, mode in [("decode_ms_per_token", dec_X, dm), ("prefill_ms_per_token", pref_X, pm)]:
            pred = np.zeros(len(te))
            for q in ("fp32", "int8-dynamic"):
                mt = tr_idx[tr["quant"].to_numpy() == q]
                mmask = te["quant"].to_numpy() == q
                Xtr = fn(lt.iloc[mt], q, mode)
                Xte = fn(te.iloc[mmask], q, mode)
                ytr = lt.iloc[mt][col].to_numpy(float)
                w = mm._row_weights(lt.iloc[mt], ytr)
                A = Xtr * w[:, None]
                sc = np.maximum(np.linalg.norm(A, axis=0), 1e-12)
                coef, _ = nnls(A / sc, ytr * w)
                pred[mmask] = np.maximum(Xte @ (coef / sc), 1e-9)
            out[col] = pred
        for ph, col, mc in [("decode", "decode_P_W", "decode_macs"), ("prefill", "prefill_P_W", "macs_per_token")]:
            def Xp(d: pd.DataFrame) -> np.ndarray:
                base = lm_mod.LMModel.power_design(d, mc)
                if not sp or ph == "decode":
                    return base
                v2f = base[:, 0]
                i8 = base[:, 2]
                ls = np.log(np.maximum(d["seq"].to_numpy(float), 1.0))
                return np.column_stack([base, (1.0 - i8) * v2f * ls, i8 * v2f * ls])
            ytr = tr[col].to_numpy(float)
            sw = mm._row_weights(tr, ytr) ** 2
            sw /= sw.mean()
            tup = fit_std_ridge(Xp(tr), ytr, sw, 1.0)
            out[col] = np.maximum(pred_std_ridge(Xp(te), tup), 1e-9)
        out["decode_mJ_per_token"] = out["decode_ms_per_token"] * out["decode_P_W"]
        out["prefill_mJ_per_token"] = out["prefill_ms_per_token"] * out["prefill_P_W"]
        return out

    combs = [(dm, pm, sp) for dm in ("L1", "SepQ_const", "SepQ_L") for pm in ("L1", "wbs") for sp in (False, True)]

    # Precompute 5x4 inner pair fits across all 12 combinations
    idx_by_m = {m: np.where(m_col == m)[0] for m in models}
    all_5x4: dict[tuple[str, str, tuple], dict] = {}
    for m_out in models:
        for m_in in models:
            if m_in == m_out:
                continue
            tr_idx = np.where((m_col != m_out) & (m_col != m_in))[0]
            te_idx = idx_by_m[m_in]
            for c in combs:
                all_5x4[(m_out, m_in, c)] = fit_pred_combo(tr_idx, te_idx, *c)

    # Evaluate L1 baseline & optimistic winner across all 5 outer folds
    oof_comb = {}
    for c in combs:
        rows_c = {k: np.zeros(len(lt)) for k in ("decode_ms_per_token", "prefill_ms_per_token", "decode_P_W", "prefill_P_W", "decode_mJ_per_token", "prefill_mJ_per_token")}
        for m in models:
            tr_idx = np.where(m_col != m)[0]
            te_idx = idx_by_m[m]
            pr = fit_pred_combo(tr_idx, te_idx, *c)
            for k in rows_c:
                rows_c[k][te_idx] = pr[k]
        oof_comb[c] = rows_c

    def lm_summary_dict(pr_dict: dict[str, np.ndarray]) -> dict:
        de_t = lt["decode_ms_per_token"].to_numpy(float)
        pe_t = lt["prefill_ms_per_token"].to_numpy(float)
        de_e = lt["decode_mJ_per_token"].to_numpy(float)
        pe_e = lt["prefill_mJ_per_token"].to_numpy(float)
        ape_dt = np.abs(pr_dict["decode_ms_per_token"] / de_t - 1.0) * 100.0
        ape_pt = np.abs(pr_dict["prefill_ms_per_token"] / pe_t - 1.0) * 100.0
        ape_de = np.abs(pr_dict["decode_mJ_per_token"] / de_e - 1.0) * 100.0
        ape_pe = np.abs(pr_dict["prefill_mJ_per_token"] / pe_e - 1.0) * 100.0
        ape_all_e = np.concatenate([ape_de, ape_pe])
        # Conformal bands over 100 (row, phase) predictions: unweighted P90 & model-weighted qcf(K=5 vs K=10 simulation)
        y_all = np.concatenate([de_e, pe_e])
        p_all = np.concatenate([pr_dict["decode_mJ_per_token"], pr_dict["prefill_mJ_per_token"]])
        log_r_all = np.abs(np.log(y_all / p_all))
        w_all = np.full(len(log_r_all), 1.0 / 20.0)
        qcf_k5 = float(mode_a.conformal_halfwidth(log_r_all, w_all, alpha=0.1, n_folds=5))
        qcf_k10 = float(mode_a.conformal_halfwidth(log_r_all, w_all, alpha=0.1, n_folds=10))
        qcf_r100 = float(np.quantile(log_r_all, min(1.0, math.ceil((len(log_r_all) + 1) * 0.90) / len(log_r_all))))
        ld = np.log(de_e / pr_dict["decode_mJ_per_token"])
        lp = np.log(pe_e / pr_dict["prefill_mJ_per_token"])
        r_corr = float(np.corrcoef(ld, lp)[0, 1])
        ap_dp = np.abs(pr_dict["decode_P_W"] / lt["decode_P_W"].to_numpy(float) - 1.0) * 100.0
        ap_pp = np.abs(pr_dict["prefill_P_W"] / lt["prefill_P_W"].to_numpy(float) - 1.0) * 100.0
        return {
            "dec_ms_md_pct": float(np.median(ape_dt)),
            "dec_ms_max_pct": float(np.max(ape_dt)),
            "dec_P_md_pct": float(np.median(ap_dp)),
            "dec_P_max_pct": float(np.max(ap_dp)),
            "dec_mJ_md_pct": float(np.median(ape_de)),
            "dec_mJ_max_pct": float(np.max(ape_de)),
            "pre_ms_md_pct": float(np.median(ape_pt)),
            "pre_ms_max_pct": float(np.max(ape_pt)),
            "pre_P_md_pct": float(np.median(ap_pp)),
            "pre_P_max_pct": float(np.max(ap_pp)),
            "pre_mJ_md_pct": float(np.median(ape_pe)),
            "pre_mJ_max_pct": float(np.max(ape_pe)),
            "p90_e_pct": float(np.quantile(ape_all_e, 0.90)),
            "qcf_k5": qcf_k5,
            "hw_k5_pct": sym_hw(qcf_k5),
            "qcf_k10": qcf_k10,
            "hw_k10_pct": sym_hw(qcf_k10),
            "qcf_row90": qcf_r100,
            "hw_row90_pct": sym_hw(qcf_r100),
            "r_pref_dec_log": r_corr,
        }

    # Optimistic selection on all 5 outer folds using balanced_mJ_mean
    def comb_balanced_score(rows_d: dict[str, np.ndarray], m_list: list[str]) -> float:
        de_list, pe_list = [], []
        for mi in m_list:
            idx = idx_by_m[mi]
            de_list.append(float(np.median(np.abs(rows_d["decode_mJ_per_token"][idx] / lt["decode_mJ_per_token"].to_numpy()[idx] - 1.0))))
            pe_list.append(float(np.median(np.abs(rows_d["prefill_mJ_per_token"][idx] / lt["prefill_mJ_per_token"].to_numpy()[idx] - 1.0))))
        return 0.5 * (float(np.mean(de_list)) + float(np.mean(pe_list)))

    opt_scores = {c: comb_balanced_score(oof_comb[c], models) for c in combs}
    opt_c = min(combs, key=lambda c: opt_scores[c])

    # Nested 5x4 selection under balanced_mJ_mean (primary) AND pooled mean_mJ_mdape (sensitivity)
    nested_preds = {k: np.zeros(len(lt)) for k in ("decode_ms_per_token", "prefill_ms_per_token", "decode_P_W", "prefill_P_W", "decode_mJ_per_token", "prefill_mJ_per_token")}
    nested_pooled = {k: np.zeros(len(lt)) for k in nested_preds}
    picks_bal, picks_pool = [], []
    for m_out in models:
        inner_m = [mi for mi in models if mi != m_out]
        best_bal_sc, best_bal_c = float("inf"), combs[0]
        best_pool_sc, best_pool_c = float("inf"), combs[0]
        for c in combs:
            de_folds, pe_folds = [], []
            de_all, pe_all = [], []
            for mi in inner_m:
                pr_i = all_5x4[(m_out, mi, c)]
                idx = idx_by_m[mi]
                d_ape = np.abs(pr_i["decode_mJ_per_token"] / lt["decode_mJ_per_token"].to_numpy()[idx] - 1.0)
                p_ape = np.abs(pr_i["prefill_mJ_per_token"] / lt["prefill_mJ_per_token"].to_numpy()[idx] - 1.0)
                de_folds.append(float(np.median(d_ape)))
                pe_folds.append(float(np.median(p_ape)))
                de_all.extend(d_ape.tolist())
                pe_all.extend(p_ape.tolist())
            sc_bal = 0.5 * (float(np.mean(de_folds)) + float(np.mean(pe_folds)))
            sc_pool = 0.5 * (float(np.median(de_all)) + float(np.median(pe_all)))
            if sc_bal < best_bal_sc:
                best_bal_sc, best_bal_c = sc_bal, c
            if sc_pool < best_pool_sc:
                best_pool_sc, best_pool_c = sc_pool, c
        picks_bal.append((m_out, str(best_bal_c)))
        picks_pool.append((m_out, str(best_pool_c)))
        te_idx = idx_by_m[m_out]
        tr_idx = np.where(m_col != m_out)[0]
        pr_b = fit_pred_combo(tr_idx, te_idx, *best_bal_c)
        pr_p = fit_pred_combo(tr_idx, te_idx, *best_pool_c)
        for k in nested_preds:
            nested_preds[k][te_idx] = pr_b[k]
            nested_pooled[k][te_idx] = pr_p[k]

    # Pair quadrature audit on LM nested LOMO (both 100 phase cells & 25 same-cell prefill+decode & 500 distinct cross-LM pre+dec)
    y_de = lt["decode_mJ_per_token"].to_numpy(float)
    y_pe = lt["prefill_mJ_per_token"].to_numpy(float)
    p_de = nested_preds["decode_mJ_per_token"]
    p_pe = nested_preds["prefill_mJ_per_token"]
    y100 = np.concatenate([y_de, y_pe])
    p100 = np.concatenate([p_de, p_pe])
    m100 = np.concatenate([m_col, m_col])
    # Use P90 / row-level band for fair pair comparison matching R8 LM band (~12.94%)
    st_nest = lm_summary_dict(nested_preds)
    q_lm_use = np.full(100, math.log1p(st_nest["p90_e_pct"] / 100.0))
    # More specifically, compute exact OOF P90 on 4 training LMs per fold
    q_oof_row90 = np.zeros(100)
    log_all = np.abs(np.log(y100 / p100))
    for i_r in range(len(lt)):
        keep = m100 != m_col[i_r]
        q_f = float(np.quantile(log_all[keep], 0.90))
        q_oof_row90[i_r] = q_f
        q_oof_row90[i_r + len(lt)] = q_f
    lm_pair_cov = compute_pair_coverage(y100, p100, q_oof_row90, m100)
    # Also exact same-cell prefill + decode (n=50 matched rows)
    same_cell_q, same_cell_l = [], []
    for i in range(len(lt)):
        yt = y_de[i] + y_pe[i]
        pt = p_de[i] + p_pe[i]
        dhi_d = p_de[i] * (math.exp(q_oof_row90[i]) - 1.0)
        dlo_d = p_de[i] * (1.0 - math.exp(-q_oof_row90[i]))
        dhi_p = p_pe[i] * (math.exp(q_oof_row90[i + len(lt)]) - 1.0)
        dlo_p = p_pe[i] * (1.0 - math.exp(-q_oof_row90[i + len(lt)]))
        same_cell_q.append((pt - math.hypot(dlo_d, dlo_p)) <= yt <= (pt + math.hypot(dhi_d, dhi_p)))
        same_cell_l.append((pt - (dlo_d + dlo_p)) <= yt <= (pt + (dhi_d + dhi_p)))

    out_df = lt[["model", "quant", "seq", "gen", "cpu_mhz", "threads", "decode_ms_per_token", "decode_P_W", "decode_mJ_per_token", "prefill_ms_per_token", "prefill_P_W", "prefill_mJ_per_token"]].copy()
    for k, arr in nested_preds.items():
        out_df[f"pred_nested_{k}"] = arr
    out_df["ape_nested_dec_ms_pct"] = np.abs(nested_preds["decode_ms_per_token"] / lt["decode_ms_per_token"] - 1.0) * 100.0
    out_df["ape_nested_dec_mJ_pct"] = np.abs(nested_preds["decode_mJ_per_token"] / lt["decode_mJ_per_token"] - 1.0) * 100.0
    out_df["ape_nested_pre_ms_pct"] = np.abs(nested_preds["prefill_ms_per_token"] / lt["prefill_ms_per_token"] - 1.0) * 100.0
    out_df["ape_nested_pre_mJ_pct"] = np.abs(nested_preds["prefill_mJ_per_token"] / lt["prefill_mJ_per_token"] - 1.0) * 100.0
    out_df["log_resid_dec_mJ"] = np.log(y_de / p_de)
    out_df["log_resid_pre_mJ"] = np.log(y_pe / p_pe)

    res = {
        "n_combinations": len(combs),
        "n_rows": len(lt),
        "n_phase_cells": 2 * len(lt),
        "l1_baseline": lm_summary_dict(oof_comb[("L1", "L1", False)]),
        "optimistic_winner": str(opt_c),
        "optimistic": lm_summary_dict(oof_comb[opt_c]),
        "nested_balanced": st_nest,
        "nested_pooled_sens": lm_summary_dict(nested_pooled),
        "picks_balanced": picks_bal,
        "picks_pooled": picks_pool,
        "pair_coverage": lm_pair_cov | {
            "same_cell_n": len(same_cell_q),
            "same_cell_quad_cov_pct": float(np.mean(same_cell_q) * 100.0),
            "same_cell_lin_cov_pct": float(np.mean(same_cell_l) * 100.0),
        },
    }
    return res, out_df


# ---------------------------------------------------------------------------
# 4. Seen-Model Nested LOCO (K=23 multi-config models, n=93 test / 105 train)
# ---------------------------------------------------------------------------

def run_seen_model_nested_loco(mac: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """93x92 outer-inner nested LOCO over 9 variants on fp32 t=4 models."""
    fp_t4 = mac[(mac["precision"] == "fp32") & (mac["threads"] == 4)].copy().reset_index(drop=True)
    counts = fp_t4["base_model"].value_counts()
    multi_models = sorted(counts[counts >= 2].index)
    is_multi = fp_t4["base_model"].isin(multi_models).to_numpy()
    pool_list = np.where(is_multi)[0].tolist()  # 93 test targets

    y_e = fp_t4["energy_mJ"].to_numpy(float)
    y_l = fp_t4["latency_ms"].to_numpy(float)
    y_p = fp_t4["mean_P_W"].to_numpy(float)
    log_ye = np.log(y_e)
    X_l = mm.M4Physics.latency_design(fp_t4, 1.0, hooks=False, attn=False)
    X_p = mm.M4Physics.power_design(fp_t4, hooks=False, mem_terms=True)
    X_e_raw = np.column_stack([X_p, fp_t4["log_macs"].to_numpy(float), np.log(fp_t4["cpu_ghz"].to_numpy(float))])
    feats_m1 = mm.features_for(fp_t4)
    X_m1 = mm.feature_matrix(fp_t4, feats_m1)
    bm_t4 = fp_t4["base_model"].to_numpy(str)
    bm_u, bm_codes = np.unique(bm_t4, return_inverse=True)
    n_bm = len(bm_u)
    ones_arr = np.ones(len(fp_t4))

    variants = [
        "LOCO_raw_energy_a0.1", "LOCO_raw_energy_a1.0", "LOCO_raw_energy_a10.0",
        "LOCO_lat_x_pwr_a0.1", "LOCO_lat_x_pwr_a1.0", "LOCO_lat_x_pwr_a10.0",
        "LOCO_M1Ridge_a0.01", "LOCO_M1Ridge_a0.1", "LOCO_M1Ridge_a1.0",
    ]

    # Precompute all unordered (i < j) pairs across the 93 test configs in train pool of 105
    train_pool = np.ones(len(fp_t4), dtype=bool)
    pair_preds: dict[tuple[int, int], np.ndarray] = {}
    for ap in range(len(pool_list)):
        i = pool_list[ap]
        for bp in range(ap + 1, len(pool_list)):
            j = pool_list[bp]
            tr = train_pool.copy()
            tr[i] = False
            tr[j] = False
            te = [i, j]
            res = np.zeros((2, 9))
            rw_l = fast_row_weights(bm_codes, n_bm, y_l, tr)
            A_l = X_l[tr] * rw_l[:, None]
            sc_l = np.maximum(np.linalg.norm(A_l, axis=0), 1e-9)
            coef_l, _ = nnls(A_l / sc_l, y_l[tr] * rw_l)
            p_lat = np.maximum(X_l[te] @ (coef_l / sc_l), 1e-9)
            rw_p = fast_row_weights(bm_codes, n_bm, y_p, tr)
            sw_p = (rw_p ** 2) / np.mean(rw_p ** 2)
            rw_e = fast_row_weights(bm_codes, n_bm, ones_arr, tr)
            sw_e = (rw_e ** 2) / np.mean(rw_e ** 2)
            for k, al in enumerate((0.1, 1.0, 10.0)):
                tp = fit_std_ridge(X_p[tr], y_p[tr], sw_p, al)
                res[:, 3 + k] = p_lat * np.maximum(pred_std_ridge(X_p[te], tp), 1e-9)
                te_t = fit_std_ridge(X_e_raw[tr], log_ye[tr], sw_e, al)
                res[:, k] = np.exp(pred_std_ridge(X_e_raw[te], te_t))
            for k, al in enumerate((0.01, 0.1, 1.0)):
                tm1 = fit_std_ridge(X_m1[tr], log_ye[tr], None, al)
                res[:, 6 + k] = np.exp(pred_std_ridge(X_m1[te], tm1))
            pair_preds[(i, j)] = res

    # Also evaluate each single variant non-nested (outer leave-one-config-out across 105 pool)
    oof_single = np.zeros((len(pool_list), 9))
    for pos_i, i in enumerate(pool_list):
        tr = train_pool.copy()
        tr[i] = False
        te = [i]
        rw_l = fast_row_weights(bm_codes, n_bm, y_l, tr)
        A_l = X_l[tr] * rw_l[:, None]
        sc_l = np.maximum(np.linalg.norm(A_l, axis=0), 1e-9)
        coef_l, _ = nnls(A_l / sc_l, y_l[tr] * rw_l)
        p_lat = max(float((X_l[te] @ (coef_l / sc_l))[0]), 1e-9)
        rw_p = fast_row_weights(bm_codes, n_bm, y_p, tr)
        sw_p = (rw_p ** 2) / np.mean(rw_p ** 2)
        rw_e = fast_row_weights(bm_codes, n_bm, ones_arr, tr)
        sw_e = (rw_e ** 2) / np.mean(rw_e ** 2)
        for k, al in enumerate((0.1, 1.0, 10.0)):
            tp = fit_std_ridge(X_p[tr], y_p[tr], sw_p, al)
            oof_single[pos_i, 3 + k] = p_lat * max(float(pred_std_ridge(X_p[te], tp)[0]), 1e-9)
            te_t = fit_std_ridge(X_e_raw[tr], log_ye[tr], sw_e, al)
            oof_single[pos_i, k] = math.exp(float(pred_std_ridge(X_e_raw[te], te_t)[0]))
        for k, al in enumerate((0.01, 0.1, 1.0)):
            tm1 = fit_std_ridge(X_m1[tr], log_ye[tr], None, al)
            oof_single[pos_i, 6 + k] = math.exp(float(pred_std_ridge(X_m1[te], tm1)[0]))

    ye_te = y_e[pool_list]
    bm_te = bm_t4[pool_list]
    te_counts = pd.Series(bm_te).value_counts()
    wts_te = np.array([1.0 / te_counts[m] for m in bm_te])
    n_multi = len(multi_models)

    fixed_variants_summary = []
    for vi, vname in enumerate(variants):
        pr = oof_single[:, vi]
        ape = np.abs(pr / ye_te - 1.0) * 100.0
        log_r = np.abs(np.log(ye_te / pr))
        qcf_m = float(mode_a.conformal_halfwidth(log_r, wts_te, alpha=0.1, n_folds=n_multi))
        qcf_r = float(mode_a.conformal_halfwidth(log_r, np.ones(len(log_r)), alpha=0.1, n_folds=len(log_r)))
        fixed_variants_summary.append({
            "variant": vname,
            "mdape_pct": float(np.median(ape)),
            "p90_pct": float(np.quantile(ape, 0.90)),
            "max_pct": float(np.max(ape)),
            "qcf_m": qcf_m,
            "hw_m_pct": sym_hw(qcf_m),
            "cov_m_pct": float(np.mean(log_r <= qcf_m) * 100.0),
            "qcf_row": qcf_r,
            "hw_row_pct": sym_hw(qcf_r),
        })

    # Outer x inner selection by inner MdAPE
    outer_preds = np.zeros(len(pool_list))
    inner_q_m = np.zeros(len(pool_list))
    inner_q_r = np.zeros(len(pool_list))
    picks = []
    for pos_i, i in enumerate(pool_list):
        inner_idx = [j for j in pool_list if j != i]
        mat = np.array([pair_preds[(i, j)][1] if i < j else pair_preds[(j, i)][0] for j in inner_idx])
        yi = y_e[inner_idx]
        bm_in = bm_t4[inner_idx]
        in_c = pd.Series(bm_in).value_counts()
        wts_in = np.array([1.0 / in_c[m] for m in bm_in])
        k_in = len(in_c)
        rel_mat = np.abs(mat / yi[:, None] - 1.0)
        log_mat = np.abs(np.log(yi[:, None] / mat))
        scores = [float(np.median(rel_mat[:, v])) for v in range(9)]
        bv = int(np.argmin(scores))
        picks.append(variants[bv])
        outer_preds[pos_i] = oof_single[pos_i, bv]
        inner_q_m[pos_i] = float(mode_a.conformal_halfwidth(log_mat[:, bv], wts_in, alpha=0.1, n_folds=k_in))
        ql_r = min(1.0, math.ceil((len(inner_idx) + 1) * 0.90) / len(inner_idx))
        inner_q_r[pos_i] = float(np.quantile(log_mat[:, bv], ql_r))

    ape_nest = np.abs(outer_preds / ye_te - 1.0) * 100.0
    log_nest = np.abs(np.log(ye_te / outer_preds))
    q_oof_m = float(mode_a.conformal_halfwidth(log_nest, wts_te, alpha=0.1, n_folds=n_multi))
    q_oof_r = float(mode_a.conformal_halfwidth(log_nest, np.ones(len(log_nest)), alpha=0.1, n_folds=len(log_nest)))

    # Leave-one-out outer conformal coverage of qcf_m
    oof_cov_m = np.mean([
        log_nest[k] <= float(mode_a.conformal_halfwidth(np.delete(log_nest, k), np.delete(wts_te, k), alpha=0.1, n_folds=n_multi))
        for k in range(len(ye_te))
    ]) * 100.0

    # Group breakdown within K=23 seen models: core vs vit
    sub_df = fp_t4.iloc[pool_list].copy().reset_index(drop=True)
    vit_mask_loco = sub_df["family"].isin(VIT_FAMS).to_numpy()
    pair_cov = compute_pair_coverage(ye_te, outer_preds, inner_q_m, bm_te)
    pair_cov_row = compute_pair_coverage(ye_te, outer_preds, inner_q_r, bm_te)

    sub_df = sub_df[["config_key", "base_model", "family", "imgsz", "cpu_mhz", "energy_mJ"]].copy()
    sub_df["selected_variant"] = picks
    sub_df["pred_E_nested"] = outer_preds
    sub_df["ape_nested_pct"] = ape_nest
    sub_df["log_resid_nested"] = np.log(ye_te / outer_preds)
    sub_df["inner_qcf_m"] = inner_q_m
    sub_df["inner_qcf_row"] = inner_q_r

    res = {
        "n_train_pool": len(fp_t4),
        "n_test_configs": len(pool_list),
        "k_multi_models": n_multi,
        "fixed_variants": fixed_variants_summary,
        "nested": {
            "pick_counts": dict(Counter(picks)),
            "mdape_pct": float(np.median(ape_nest)),
            "p90_pct": float(np.quantile(ape_nest, 0.90)),
            "max_pct": float(np.max(ape_nest)),
            "qcf_oof_m": q_oof_m,
            "hw_oof_m_pct": sym_hw(q_oof_m),
            "oof_cov_m_pct": float(oof_cov_m),
            "inner_qcf_m_med": float(np.median(inner_q_m)),
            "inner_hw_m_med_pct": sym_hw(float(np.median(inner_q_m))),
            "inner_cov_m_pct": float(np.mean(log_nest <= inner_q_m) * 100.0),
            "qcf_oof_row": q_oof_r,
            "hw_oof_row_pct": sym_hw(q_oof_r),
            "inner_hw_row_med_pct": sym_hw(float(np.median(inner_q_r))),
            "inner_cov_row_pct": float(np.mean(log_nest <= inner_q_r) * 100.0),
            "core_mdape_pct": float(np.median(ape_nest[~vit_mask_loco])),
            "vit_mdape_pct": float(np.median(ape_nest[vit_mask_loco])),
        },
        "pair_coverage": pair_cov,
        "pair_coverage_row_q90": pair_cov_row,
    }
    return res, sub_df


# ---------------------------------------------------------------------------
# 5. Historical Missions & Peripheral/Idle Audits
# ---------------------------------------------------------------------------

def audit_historical_missions_and_peripherals() -> dict:
    """Summarize Q1-Q3, P1-P3, M3A-M3C, peripheral steady bands, and idle phase band."""
    m1 = pd.read_csv(R5_DIR / "mission_scores.csv")
    m2 = pd.read_csv(R6_DIR / "mission2_scores.csv")
    m3 = pd.read_csv(R7_DIR / "rerun" / "lockbox6_missions.csv")
    m3_spec = m3[m3["request"] == "spec"]
    pp = pd.read_csv(ANALYTICS / "reports" / "r7" / "peripheral_power.csv")
    m3_ps = pd.read_csv(R7_DIR / "rerun" / "mission3_phase_scores.csv")

    p3 = m1[m1["profile"] == "P3"]
    pp["steady_hw_pct"] = (pp["hi_W"] - pp["lo_W"]) / (2.0 * pp["P_W"]) * 100.0
    cam_band = float(pp[pp["kind"] == "camera"]["steady_hw_pct"].max())
    rad_band = float(pp[pp["kind"] == "radio"]["steady_hw_pct"].max())
    # Empirical idle phase relative half-width from mission3_phase_scores
    idl = m3_ps[(m3_ps["request"] == "spec") & (m3_ps["kind"] == "idle")]
    idle_hw_pct = float(((idl["hi_J"] - idl["lo_J"]) / (2.0 * idl["pred_J"])).median() * 100.0)
    idle_err_signed_pct = float(((idl["pred_J"] - idl["truth_J"]) / idl["truth_J"]).median() * 100.0)
    cam_phases = m3_ps[(m3_ps["request"] == "spec") & (m3_ps["kind"] == "camera")]
    cam_phase_hw_pct = float(((cam_phases["hi_J"] - cam_phases["lo_J"]) / (2.0 * cam_phases["pred_J"])).median() * 100.0) if len(cam_phases) else cam_band

    return {
        "P1_P3_cov": f"{int(m1['inside'].sum())}/{len(m1)}",
        "P3_cov": f"{int(p3['inside'].sum())}/{len(p3)}",
        "P3_cov_pct": float(p3["inside"].mean() * 100.0),
        "Q1_Q3_cov": f"{int(m2['inside'].sum())}/{len(m2)}",
        "Q1_Q3_cov_pct": float(m2["inside"].mean() * 100.0),
        "M3_spec_cov": f"{int(m3_spec['covered'].sum())}/{len(m3_spec)}",
        "M3_spec_cov_pct": float(m3_spec["covered"].mean() * 100.0),
        "camera_steady_band_pct": cam_band,
        "camera_mission_phase_hw_pct": cam_phase_hw_pct,
        "radio_steady_band_pct": rad_band,
        "idle_phase_hw_pct": idle_hw_pct,
        "idle_phase_med_signed_err_pct": idle_err_signed_pct,
        "peripheral_rows": len(pp),
    }


def main() -> None:
    t0 = time.time()
    mac = pd.read_csv(R7_DIR / "mode_a_configs_r7.csv").reset_index(drop=True)
    mac["family"] = mac["base_model"].map(mm.family_of)

    ma_pwr_res, ma_pwr_df = run_mode_a_power_nested(mac)
    ma_e2e_res, ma_e2e_df = run_mode_a_e2e_slomo(mac, ma_pwr_df)
    lm_res, lm_df = run_lm_nested()
    loco_res, loco_df = run_seen_model_nested_loco(mac)
    hist_res = audit_historical_missions_and_peripherals()

    ma_pwr_df.to_csv(EVID_DIR / "nested_cv_mode_a_power.csv", index=False)
    ma_e2e_df.to_csv(EVID_DIR / "nested_cv_mode_a_e2e.csv", index=False)
    lm_df.to_csv(EVID_DIR / "nested_cv_lm.csv", index=False)
    loco_df.to_csv(EVID_DIR / "nested_cv_seen_loco.csv", index=False)

    summary = {
        "mode_a_power": ma_pwr_res,
        "mode_a_e2e": ma_e2e_res,
        "lm": lm_res,
        "seen_loco": loco_res,
        "historical_and_periph": hist_res,
        "elapsed_s": round(time.time() - t0, 2),
    }
    (EVID_DIR / "nested_cv_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    lines: list[str] = []
    w = lines.append
    w("=================================================================")
    w("R8 NESTED CROSS-VALIDATION & EMPIRICAL QUADRATURE AUDIT")
    w("=================================================================\n")

    w("[1] MODE A POWER: 35x34 NESTED S-LOMO (153 configs, 23 variants)")
    w(f"  Optimistic single-grid winner: {ma_pwr_res['opt_winner']}")
    w(f"  Outer nested pick distribution (35 folds): {ma_pwr_res['outer_pick_counts']}")
    w(f"  Timing cal rel={ma_pwr_res['timing_rel_p7']*100:.2f}%, pinned_p90={ma_pwr_res['timing_pinned_p90']*100:.2f}%")
    for gn, gd in ma_pwr_res["groups"].items():
        m4, opt, nst = gd["m4_baseline"], gd["optimistic"], gd["nested"]
        w(
            f"  {gn:9s} (n={nst['n']:3d},K={nst['k_models']:2d}): "
            f"Before M4 Md={m4['mdape_pct']:4.2f}% Max={m4['maxape_pct']:5.2f}% | "
            f"Opt Md={opt['mdape_pct']:4.2f}% Max={opt['maxape_pct']:5.2f}% | "
            f"Nested Md={nst['mdape_pct']:4.2f}% P90={nst['p90_pct']:4.2f}% Max={nst['maxape_pct']:5.2f}% ({nst['worst_key']}) | "
            f"qcf_P={nst['qcf']:.4f} hw_P={nst['hw_pct']:.2f}% Cal_hw(rel)={nst['cal_hw_rel_pct']:.2f}% Cal_hw(pin)={nst['cal_hw_pinned_pct']:.2f}%"
        )

    w("\n[2] MODE A E2E BLIND ENERGY S-LOMO (35 models, 153 rows)")
    for mname, md in ma_e2e_res["methods"].items():
        w(f"  Method {mname}:")
        for gn, st in md.items():
            w(f"    {gn:10s} (n={st['n']:3d},K={st['k_models']:2d}): Md={st['mdape_pct']:5.2f}% P90={st['p90_pct']:5.2f}% Max={st['maxape_pct']:6.2f}% qcf={st['qcf']:.4f} hw={st['hw_pct']:5.2f}%")

    w("\n[3] LM 5x4 NESTED LOMO (50 gated rows, 100 phase cells, 12 combinations)")
    l1, opt, nb, npool = lm_res["l1_baseline"], lm_res["optimistic"], lm_res["nested_balanced"], lm_res["nested_pooled_sens"]
    w(f"  Optimistic winner: {lm_res['optimistic_winner']}")
    w(f"  Outer picks (balanced_mJ_mean): {lm_res['picks_balanced']}")
    w(f"  Outer picks (pooled_mJ_mdape):  {lm_res['picks_pooled']}")
    for label, d in [("L1_baseline", l1), ("Optimistic", opt), ("Nested_bal", nb), ("Nested_pool", npool)]:
        w(
            f"  {label:11s}: dec_ms={d['dec_ms_md_pct']:5.2f}% (Max={d['dec_ms_max_pct']:5.2f}%) | "
            f"dec_mJ={d['dec_mJ_md_pct']:5.2f}% (Max={d['dec_mJ_max_pct']:5.2f}%) | "
            f"pre_ms={d['pre_ms_md_pct']:5.2f}% (Max={d['pre_ms_max_pct']:5.2f}%) | "
            f"pre_mJ={d['pre_mJ_md_pct']:5.2f}% | P90_all={d['p90_e_pct']:5.2f}% | "
            f"qcf_K5={d['qcf_k5']:.4f}({d['hw_k5_pct']:.2f}%) qcf_K10={d['qcf_k10']:.4f}({d['hw_k10_pct']:.2f}%) r_log={d['r_pref_dec_log']:+.3f}"
        )

    w("\n[4] SEEN-MODEL NESTED LOCO (K=23 multi-config models, 93 test targets / 105 train pool, 9 variants)")
    for fv in loco_res["fixed_variants"]:
        w(
            f"  Fixed {fv['variant']:22s}: Md={fv['mdape_pct']:5.2f}% P90={fv['p90_pct']:5.2f}% Max={fv['max_pct']:6.2f}% | "
            f"qcf_m={fv['qcf_m']:.4f} (hw_m={fv['hw_m_pct']:5.2f}%, cov={fv['cov_m_pct']:4.1f}%) qcf_row={fv['qcf_row']:.4f} ({fv['hw_row_pct']:5.2f}%)"
        )
    sn = loco_res["nested"]
    w(f"  Outer picks (93 folds): {sn['pick_counts']}")
    w(
        f"  NESTED LOCO (mdape inner sel): Md={sn['mdape_pct']:.2f}% P90={sn['p90_pct']:.2f}% Max={sn['max_pct']:.2f}% "
        f"(Core Md={sn['core_mdape_pct']:.2f}%, ViT Md={sn['vit_mdape_pct']:.2f}%)"
    )
    w(
        f"    OOF qcf_m={sn['qcf_oof_m']:.4f} (hw={sn['hw_oof_m_pct']:.2f}%, LOO cov={sn['oof_cov_m_pct']:.1f}%) | "
        f"Inner qcf_m med={sn['inner_qcf_m_med']:.4f} (hw={sn['inner_hw_m_med_pct']:.2f}%, cov={sn['inner_cov_m_pct']:.1f}%) | "
        f"Inner row hw={sn['inner_hw_row_med_pct']:.2f}% (cov={sn['inner_cov_row_pct']:.1f}%)"
    )

    w("\n[5] DETERMINISTIC ALL-PAIRS QUADRATURE VS LINEAR AUDIT")
    for label, pc in [
        ("ModeA_Power_Nested_SLOMO", ma_pwr_res["pair_coverage"]),
        ("ModeA_E2E_M4L_RQP_SLOMO", ma_e2e_res["pair_coverage"]["M4L_x_nested_RQP"]),
        ("ModeA_E2E_M1Ridge_SLOMO", ma_e2e_res["pair_coverage"]["M1Ridge_a1_E2E"]),
        ("Seen_Nested_LOCO_qcf_m", loco_res["pair_coverage"]),
        ("Seen_Nested_LOCO_row_q90", loco_res["pair_coverage_row_q90"]),
        ("LM_Nested_LOMO_all100", lm_res["pair_coverage"]),
    ]:
        w(
            f"  {label:26s}: distinct(n={pc['n_distinct']:5d}) quad={pc['distinct_quad_cov_pct']:5.1f}% vs lin={pc['distinct_lin_cov_pct']:5.1f}% | "
            f"same_model(n={pc['n_same']:4d}) quad={pc['same_quad_cov_pct']:5.1f}% vs lin={pc['same_lin_cov_pct']:5.1f}%"
        )
    w(
        f"  LM same-cell (prefill+decode, n={lm_res['pair_coverage']['same_cell_n']}): "
        f"quad={lm_res['pair_coverage']['same_cell_quad_cov_pct']:.1f}% vs lin={lm_res['pair_coverage']['same_cell_lin_cov_pct']:.1f}%"
    )
    w(
        f"  Historical missions: Q1-Q3={hist_res['Q1_Q3_cov']} ({hist_res['Q1_Q3_cov_pct']:.1f}%), "
        f"P1-P3={hist_res['P1_P3_cov']}, P3={hist_res['P3_cov']} ({hist_res['P3_cov_pct']:.1f}%), "
        f"M3 spec={hist_res['M3_spec_cov']} ({hist_res['M3_spec_cov_pct']:.1f}%)"
    )
    w(
        f"  Peripheral steady bands: camera={hist_res['camera_steady_band_pct']:.2f}%, "
        f"radio={hist_res['radio_steady_band_pct']:.2f}%; M3 idle phase hw={hist_res['idle_phase_hw_pct']:.2f}% "
        f"(med signed err={hist_res['idle_phase_med_signed_err_pct']:+.2f}%)"
    )
    w(f"\nCompleted in {summary['elapsed_s']:.2f}s")

    out_txt = EVID_DIR / "nested_cv.txt"
    out_txt.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
