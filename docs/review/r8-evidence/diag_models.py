#!/usr/bin/env python3
"""Read-only training-CV diagnostic script for R8 planning.

Inspects ONLY committed training CSVs/JSONs under analytics/reports/r7/
(and static_flops / lockbox6_static ONLY in read-only feature checks where labelled).
Does NOT read ~/pi-power-data* or call lockbox*.score/freeze.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "analytics"))

import lm as lm_mod  # noqa: E402
import mode_a  # noqa: E402
import mode_a_models as mm  # noqa: E402
import r7  # noqa: E402
import static as st_mod  # noqa: E402

OUT_TXT = Path(__file__).with_suffix(".txt")
R7_DIR = REPO / "analytics" / "reports" / "r7"


def mdape(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(100.0 * np.median(np.abs(yhat / y - 1.0)))


def maxape(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(100.0 * np.max(np.abs(yhat / y - 1.0)))


def check_seen_model_qcf(lines: list[str]) -> None:
    lines.append("=== 1. M3C BAND / seen_model CONFORMAL HALF-WIDTH ON TRAINING DATA ===")
    df = pd.read_csv(R7_DIR / "mode_a_configs_r7.csv")
    desc = st_mod.model_descriptor(df.drop_duplicates(["base_model", "imgsz"]).set_index(["base_model", "imgsz"]))
    # Build fast deterministic grid (keep M1Ridge, M4Physics, B*, M5Pooled full; slim M2Trees to avoid 18m HGBR loops,
    # and compare exact AUTO / M1Ridge / M3Factored(M1,M1) / M4Physics conformal qcf across subsets).
    fast_grids = {
        k: (
            [{"max_depth": 3, "learning_rate": 0.1, "min_samples_leaf": 3}]
            if k == "M2Trees"
            else (
                [{"latency": {"name": "M1Ridge", "params": {"alpha": a}}, "power": {"name": "M1Ridge", "params": {"alpha": 1.0}}} for a in (0.1, 1.0, 10.0, 100.0)]
                if k == "M3Factored"
                else v
            )
        )
        for k, v in r7.GRIDS_R7.items()
    }
    for label, sub in [
        ("r7_all_153 (fp32+int8+fp16)", df),
        ("r7_fp32_only_113", df[df["quant"] == "fp32"].reset_index(drop=True)),
    ]:
        res_seen = mode_a.fit_candidates(sub, "energy_mJ", 20261122, desc, "seen-model", grids=fast_grids, r4=True)
        res_new = mode_a.fit_candidates(sub, "energy_mJ", 20261122, desc, "new-model", grids=fast_grids, r4=True)
        sa, na = res_seen[mode_a.AUTO_R6], res_new[mode_a.AUTO_R6]
        lines.append(
            f"  {label:30s} | seen AUTO_R6({sa['chosen']}): qcf={sa['qcf']:.4f} (exp={math.exp(sa['qcf']):.2f}x, phys={sa['qcf_physics']:.4f}), inner={sa['score']:.2f}% "
            f"| new AUTO_R6({na['chosen']}): qcf={na['qcf']:.4f} (exp={math.exp(na['qcf']):.2f}x, phys={na['qcf_physics']:.4f}), inner={na['score']:.2f}%"
        )
        for cand in ("M1Ridge", "M2Trees", "M3Factored", "M4Physics"):
            cs, cn = res_seen[cand], res_new[cand]
            lines.append(f"      {cand:12s}: seen qcf={cs['qcf']:.4f} (inner={cs['score']:.2f}%) | new qcf={cn['qcf']:.4f} (inner={cn['score']:.2f}%)")
    fp = df[df["quant"] == "fp32"].reset_index(drop=True)
    for rg in ("seen-model", "new-model"):
        rl = mode_a.fit_candidates(fp, "latency_ms", 20261122, desc, rg, grids=fast_grids, r4=True)[mode_a.AUTO_R6]
        lines.append(f"  r7_fp32_only latency_ms {rg:10s}: chosen={rl['chosen']} qcf={rl['qcf']:.4f} qcf_phys={rl['qcf_physics']:.4f}")


def s_lomo_folds(df: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray, str]]:
    models = sorted(df["base_model"].unique())
    bm = df["base_model"].to_numpy()
    return [(bm != m, bm == m, m) for m in models]


def power_design_candidates(df: pd.DataFrame) -> dict[str, tuple[np.ndarray, list[str]]]:
    """Compare M4Physics current power_design vs roofline/compute-intensity hypotheses on training S-LOMO."""
    eps = 1e-12
    v2f = df["v2f"].to_numpy(float)
    thr = df["threads"].to_numpy(float)
    fconv = df["frac_macs_conv"].to_numpy(float)
    flin = df["frac_macs_linear"].to_numpy(float)
    fattn = df["frac_attn"].to_numpy(float) if "frac_attn" in df else np.zeros(len(df))
    i8 = df["is_int8"].to_numpy(float)
    i8d = (df["quant"] == "int8-dynamic").to_numpy(float)
    i8s = (df["quant"] == "int8-static").to_numpy(float)
    f16 = df["is_fp16"].to_numpy(float)
    rig_nov = (df["rig"].astype(str) == "nov2026").to_numpy(float) if "rig" in df else np.ones(len(df))
    hk = df["hooks_on"].to_numpy(float) if "hooks_on" in df else np.zeros(len(df))
    macs = np.maximum(df["macs_total"].to_numpy(float) if "macs_total" in df else df["macs"].to_numpy(float), 1.0)
    macs_layer = np.maximum(df["macs"].to_numpy(float), 1.0)
    wb = np.maximum(df["weight_bytes"].to_numpy(float), 1.0)
    ab = np.maximum(df["act_bytes"].to_numpy(float), 1.0)
    calls = np.maximum(df["n_module_calls"].to_numpy(float), 1.0)
    depth = df["depth"].to_numpy(float)
    ai = macs / (wb + ab)
    log_ai = np.log(ai)
    # Soft saturation of roofline compute fraction: AI / (AI + AI_0)
    sat10 = ai / (ai + 10.0)
    sat20 = ai / (ai + 20.0)
    log_wb_m = np.log(wb) - np.log(macs_layer)
    log_ab_m = np.log(ab) - np.log(macs_layer)
    log_wb_mt = np.log(wb) - np.log(macs)
    log_ab_mt = np.log(ab) - np.log(macs)
    log_calls_m = np.log(calls) - np.log(macs)

    base = np.column_stack([
        v2f, v2f * thr, v2f * fconv, v2f * log_ab_m,
        rig_nov, i8, f16, hk,
        v2f * log_wb_m, v2f * i8,
    ])
    roof1 = np.column_stack([
        v2f, v2f * thr, v2f * fconv, v2f * fattn,
        v2f * sat10, v2f * sat20, v2f * log_ai,
        v2f * log_ab_mt, v2f * log_wb_mt, v2f * log_calls_m,
        v2f * i8s, v2f * i8d, v2f * f16,
        i8s, i8d, f16,
    ])
    roof2 = np.column_stack([
        v2f, v2f * thr, v2f * fconv, v2f * flin, v2f * fattn,
        v2f * sat10, v2f * sat20,
        v2f * fconv * sat20, v2f * flin * sat20,
        v2f * log_ab_mt, v2f * log_wb_mt, v2f * log_calls_m,
        v2f * i8s, v2f * i8d, v2f * f16,
        i8s, i8d, f16,
    ])
    return {
        "M4_mem_base (log P)": (base, []),
        "Roofline_v1 (Ridge log P)": (roof1, []),
        "Roofline_v2_inter (Ridge log P)": (roof2, []),
    }


def eval_power_slomo(lines: list[str]) -> None:
    lines.append("\n=== 2. POWER (mean_P_W) S-LOMO DIAGNOSTICS ON mode_a_configs_r7.csv (n=153) ===")
    df = pd.read_csv(R7_DIR / "mode_a_configs_r7.csv").reset_index(drop=True)
    y = df["mean_P_W"].to_numpy(float)
    folds = s_lomo_folds(df)
    vit_models = {"vitb16", "vitb32", "vitl32", "swint", "swins", "maxvitt"}
    is_vit = df["base_model"].isin(vit_models).to_numpy()
    is_fp32 = (df["quant"] == "fp32").to_numpy()
    is_i8 = (df["quant"].isin(["int8-static", "int8-dynamic"])).to_numpy()
    is_t4 = (df["threads"] == 4).to_numpy()

    # Exact M4Physics from mode_a_models
    m4_preds = np.zeros(len(df))
    m1_preds = np.zeros(len(df))
    for tr, te, _ in folds:
        m4 = mm.M4Physics().fit(df.iloc[tr], "mean_P_W", {"alpha": 1.0, "mem_terms": True})
        m4_preds[te] = m4.predict(df.iloc[te])
        m1 = mm.M1Ridge().fit(df.iloc[tr], "mean_P_W", {"alpha": 10.0})
        m1_preds[te] = m1.predict(df.iloc[te])

    def summarize(name: str, yhat: np.ndarray):
        ape = np.abs(yhat / y - 1.0) * 100.0
        w_idx = int(np.argmax(ape))
        w_vit_idx = int(np.where(is_vit)[0][np.argmax(ape[is_vit])])
        lines.append(
            f"  {name:34s} | all Md={np.median(ape):4.2f}% Max={np.max(ape):5.2f}% ({df.loc[w_idx,'base_model']}@{int(df.loc[w_idx,'imgsz'])},{df.loc[w_idx,'quant']},t{int(df.loc[w_idx,'threads'])})"
            f" | t4 Max={np.max(ape[is_t4]):5.2f}% | i8 Md={np.median(ape[is_i8]):4.2f}% Max={np.max(ape[is_i8]):5.2f}%"
            f" | ViT Md={np.median(ape[is_vit]):4.2f}% Max={np.max(ape[is_vit]):5.2f}% ({df.loc[w_vit_idx,'base_model']}@{int(df.loc[w_vit_idx,'imgsz'])})"
        )

    summarize("M4Physics(mem_terms=True,a=1)", m4_preds)
    summarize("M1Ridge(alpha=10)", m1_preds)
    summarize("ENS(M1,M4) 50/50", np.sqrt(m1_preds * m4_preds))

    cands = power_design_candidates(df)
    for cname, (X, _) in cands.items():
        for alpha in (0.1, 1.0, 10.0):
            yhat = np.zeros(len(df))
            for tr, te, _ in folds:
                sc = StandardScaler().fit(X[tr])
                reg = Ridge(alpha=alpha).fit(sc.transform(X[tr]), np.log(y[tr]))
                yhat[te] = np.exp(reg.predict(sc.transform(X[te])))
            summarize(f"{cname} a={alpha}", yhat)

    # Also test M1Ridge + Roofline features with alpha sweep on t4+fp32+int8 (with threads feature)
    # Build extended interpretable physics + log-static feature matrix
    log_ai = np.log(np.maximum(df["macs_total"], 1.0) / np.maximum(df["weight_bytes"] + df["act_bytes"], 1.0)).to_numpy(float)
    ai = (np.maximum(df["macs_total"], 1.0) / np.maximum(df["weight_bytes"] + df["act_bytes"], 1.0)).to_numpy(float)
    sat20 = ai / (ai + 20.0)
    sat10 = ai / (ai + 10.0)
    v2f = df["v2f"].to_numpy(float)
    # Add M1Ridge extended features: R2 features + ai terms
    X_m1 = df[mm.FEATURES_R2].to_numpy(float)
    X_m1_ai = np.column_stack([X_m1, log_ai, sat10, sat20, v2f * sat20, v2f * df["frac_attn"].to_numpy(float), v2f * df["frac_macs_linear"].to_numpy(float)])
    for alpha in (1.0, 3.0, 10.0, 30.0):
        yhat = np.zeros(len(df))
        for tr, te, _ in folds:
            sc = StandardScaler().fit(X_m1_ai[tr])
            reg = Ridge(alpha=alpha).fit(sc.transform(X_m1_ai[tr]), np.log(y[tr]))
            yhat[te] = np.exp(reg.predict(sc.transform(X_m1_ai[te])))
        summarize(f"M1+Roofline a={alpha}", yhat)
        # Check blend with best Roofline_v2
        if alpha == 10.0:
            X_r2 = cands["Roofline_v2_inter (Ridge log P)"][0]
            yr = np.zeros(len(df))
            for tr, te, _ in folds:
                sc = StandardScaler().fit(X_r2[tr])
                reg = Ridge(alpha=1.0).fit(sc.transform(X_r2[tr]), np.log(y[tr]))
                yr[te] = np.exp(reg.predict(sc.transform(X_r2[te])))
            summarize("50/50 Blend(M1+Roof, Roof_v2)", np.sqrt(yhat * yr))

    # Print worst ViT residuals under M4Physics vs Roofline_v2 vs M1+Roofline
    X_r2 = cands["Roofline_v2_inter (Ridge log P)"][0]
    yr2 = np.zeros(len(df))
    for tr, te, _ in folds:
        sc = StandardScaler().fit(X_r2[tr])
        reg = Ridge(alpha=1.0).fit(sc.transform(X_r2[tr]), np.log(y[tr]))
        yr2[te] = np.exp(reg.predict(sc.transform(X_r2[te])))
    lines.append("\n  Worst 12 ViT rows under M4Physics vs Roofline_v2 (a=1):")
    sub_vit = df[is_vit].copy()
    sub_vit["m4_pred"] = m4_preds[is_vit]
    sub_vit["m4_err%"] = 100.0 * (sub_vit["m4_pred"] / sub_vit["mean_P_W"] - 1.0)
    sub_vit["r2_pred"] = yr2[is_vit]
    sub_vit["r2_err%"] = 100.0 * (sub_vit["r2_pred"] / sub_vit["mean_P_W"] - 1.0)
    for _, r in sub_vit.reindex(sub_vit["m4_err%"].abs().sort_values(ascending=False).index).head(12).iterrows():
        lines.append(f"    {r['base_model']:8s}@{int(r['imgsz'])} {r['quant']:12s} {int(r['cpu_mhz'])}: true={r['mean_P_W']:6.2f}W | M4={r['m4_pred']:6.2f}W ({r['m4_err%']:+6.2f}%) | RoofV2={r['r2_pred']:6.2f}W ({r['r2_err%']:+6.2f}%)")


def lm_lomo_experiments(lines: list[str]) -> None:
    lines.append("\n=== 3. LM LOMO & P4-C DIAGNOSTICS ON lm_table.csv (n=50 gated) ===")
    tbl = pd.read_csv(R7_DIR / "lm_table.csv")
    g = tbl[tbl["quant"].isin(["fp32", "int8-dynamic"])].reset_index(drop=True)
    # Reproduce L1
    l1 = lm_mod.LMModel.lomo(g, r7.LM_VARIANTS["L1"])
    lines.append(
        f"  Current L1 LOMO: decode_ms Md={mdape(g['decode_ms_per_token'], l1['pred_decode_ms_per_token']):5.2f}% Max={maxape(g['decode_ms_per_token'], l1['pred_decode_ms_per_token']):5.2f}% | "
        f"prefill_P Md={mdape(g['prefill_P_W'], l1['pred_prefill_P_W']):5.2f}% Max={maxape(g['prefill_P_W'], l1['pred_prefill_P_W']):5.2f}% | "
        f"decode_mJ Md={mdape(g['decode_mJ_per_token'], l1['pred_decode_mJ_per_token']):5.2f}% | prefill_mJ Md={mdape(g['prefill_mJ_per_token'], l1['pred_prefill_mJ_per_token']):5.2f}%"
    )

    models = sorted(g["model"].unique())
    m_col = g["model"].to_numpy()
    u = 1.0 / g["cpu_ghz"].to_numpy(float)
    wb = g["weight_bytes"].to_numpy(float)
    res_b = g["resident_bytes"].to_numpy(float)
    kvb = g["kv_bytes"].to_numpy(float)
    i8 = g["is_int8"].to_numpy(float)
    seq = g["seq"].to_numpy(float)
    v2f = g["v2f"].to_numpy(float)
    macs_t = g["macs_per_token"].to_numpy(float)
    dense_t = g["dense_macs_per_token"].to_numpy(float)
    attn = g["attn_term"].to_numpy(float)
    layers = g["layers"].to_numpy(float)
    kv_heads = g["kv_heads"].to_numpy(float)
    head_dim = g["head_dim"].to_numpy(float)
    kv_tok = g["kv_bytes_per_token"].to_numpy(float)

    # Hypothesis A: Prefill Power (`prefill_P_W`) missing seq dependence in fp32 vs int8-dynamic
    y_pre_P = g["prefill_P_W"].to_numpy(float)
    y_dec_P = g["decode_P_W"].to_numpy(float)
    lwm_p = np.log(np.maximum(wb, 1.0) / np.maximum(macs_t + 0.5 * seq * attn, 1.0))
    lwm_d = np.log(np.maximum(wb, 1.0) / np.maximum(g["decode_macs"].to_numpy(float), 1.0))
    log_seq = np.log(seq)
    # Pooled power features with seq scaling for prefill
    def run_lomo_power(mode_name: str, extra_pre_fn, log_target: bool = False):
        p_pre = np.zeros(len(g))
        p_dec = np.zeros(len(g))
        for m in models:
            tr, te = m_col != m, m_col == m
            # stack prefill + decode rows like LMModel
            def feat(idx, is_pre):
                if is_pre:
                    base = np.column_stack([v2f[idx], v2f[idx] * lwm_p[idx], i8[idx], extra_pre_fn(idx)])
                else:
                    zeros = np.zeros_like(extra_pre_fn(idx))
                    base = np.column_stack([v2f[idx], v2f[idx] * lwm_d[idx], i8[idx], zeros])
                return base
            X_tr = np.vstack([feat(tr, True), feat(tr, False)])
            y_tr = np.concatenate([y_pre_P[tr], y_dec_P[tr]])
            X_tr = np.column_stack([X_tr, np.ones(len(X_tr))])
            w_ols = np.linalg.lstsq(X_tr, np.log(y_tr) if log_target else y_tr, rcond=None)[0]
            Xp_te = np.column_stack([feat(te, True), np.ones(int(te.sum()))])
            Xd_te = np.column_stack([feat(te, False), np.ones(int(te.sum()))])
            p_pre[te] = np.exp(Xp_te @ w_ols) if log_target else (Xp_te @ w_ols)
            p_dec[te] = np.exp(Xd_te @ w_ols) if log_target else (Xd_te @ w_ols)
        lines.append(
            f"  Prefill_P {mode_name:34s}: prefill_P Md={mdape(y_pre_P, p_pre):5.2f}% Max={maxape(y_pre_P, p_pre):5.2f}% | "
            f"decode_P Md={mdape(y_dec_P, p_dec):5.2f}% Max={maxape(y_dec_P, p_dec):5.2f}%"
        )
        return p_pre, p_dec

    run_lomo_power("L1 baseline (no seq)", lambda idx: np.empty((int(idx.sum()), 0)))
    run_lomo_power("+ v2f*(1-i8)*log(seq) + v2f*i8*log(seq)", lambda idx: np.column_stack([v2f[idx] * (1 - i8[idx]) * log_seq[idx], v2f[idx] * i8[idx] * log_seq[idx], np.ones(int(idx.sum()))]))
    p_pre_fix, p_dec_fix = run_lomo_power(
        "+ phase + (1-i8)*v2f*log(s) + i8*v2f*log(s)",
        lambda idx: np.column_stack([np.ones(int(idx.sum())), (1 - i8[idx]) * log_seq[idx], i8[idx] * log_seq[idx], v2f[idx] * (1 - i8[idx]) * log_seq[idx], v2f[idx] * i8[idx] * log_seq[idx]]),
    )
    run_lomo_power(
        "log-P + phase + quant*log(s)",
        lambda idx: np.column_stack([np.ones(int(idx.sum())), (1 - i8[idx]) * log_seq[idx], i8[idx] * log_seq[idx], v2f[idx]]),
        log_target=True,
    )

    # Hypothesis B: Decode Latency (`decode_ms_per_token`)
    # Remember: fp32 decode is DRAM-BW bound (independent of clock u!), int8-dynamic IS clock-bound!
    y_dec_t = g["decode_ms_per_token"].to_numpy(float)
    y_pre_t = g["prefill_ms_per_token"].to_numpy(float)

    def test_dec_lat(name: str, feat_fn, log_fit: bool = False):
        pred = np.zeros(len(g))
        X = feat_fn()
        for m in models:
            tr, te = m_col != m, m_col == m
            if log_fit:
                w = np.linalg.lstsq(X[tr], np.log(y_dec_t[tr]), rcond=None)[0]
                pred[te] = np.exp(X[te] @ w)
            else:
                w = np.linalg.lstsq(X[tr], y_dec_t[tr], rcond=None)[0]
                pred[te] = X[te] @ w
        ape = np.abs(pred / y_dec_t - 1.0) * 100.0
        lines.append(
            f"  Decode_ms {name:38s}: All Md={np.median(ape):5.2f}% Max={np.max(ape):5.2f}% | "
            f"fp32 Md={np.median(ape[i8==0]):5.2f}% Max={np.max(ape[i8==0]):5.2f}% | "
            f"int8d Md={np.median(ape[i8==1]):5.2f}% Max={np.max(ape[i8==1]):5.2f}%"
        )
        return pred

    test_dec_lat("L1 shared [wb*u, kv*u, 1]", lambda: np.column_stack([wb * u, kvb * u, np.ones(len(g))]))
    # By quant separate linear: fp32=[wb, wb*u, kvb, 1], int8=[wb*u, wb, kvb*u, 1]
    pred_sep = np.zeros(len(g))
    for qv in ("fp32", "int8-dynamic"):
        qm = g["quant"].to_numpy() == qv
        for m in models:
            tr = (m_col != m) & qm
            te = (m_col == m) & qm
            if qv == "fp32":
                X = np.column_stack([wb / 1e9, kvb / 1e9, (wb / 1e9) * u, np.ones(len(g))])
            else:
                X = np.column_stack([(wb / 1e9) * u, (kvb / 1e9) * u, layers, np.ones(len(g))])
            w = np.linalg.lstsq(X[tr], y_dec_t[tr], rcond=None)[0]
            pred_sep[te] = X[te] @ w
    ape_sep = np.abs(pred_sep / y_dec_t - 1.0) * 100.0
    lines.append(
        f"  Decode_ms {'Sep quant [fp32 DRAM wb; i8d wb*u,L]':38s}: All Md={np.median(ape_sep):5.2f}% Max={np.max(ape_sep):5.2f}% | "
        f"fp32 Md={np.median(ape_sep[i8==0]):5.2f}% Max={np.max(ape_sep[i8==0]):5.2f}% | "
        f"int8d Md={np.median(ape_sep[i8==1]):5.2f}% Max={np.max(ape_sep[i8==1]):5.2f}%"
    )
    # Try no-intercept or Ridge/log on small features for int8d + fp32
    pred_sep2 = np.zeros(len(g))
    for qv in ("fp32", "int8-dynamic"):
        qm = g["quant"].to_numpy() == qv
        for m in models:
            tr = (m_col != m) & qm
            te = (m_col == m) & qm
            if qv == "fp32":
                # Pure DRAM-BW + tiny CPU u term, no large constant bias!
                X = np.column_stack([wb / 1e9, (wb / 1e9) * u, kvb / 1e9, layers])
            else:
                # Try weight_bytes*u + resident_bytes*u (embeddings/lm_head are fp32!) + kv_bytes*u + layers*u
                X = np.column_stack([(wb / 1e9) * u, (res_b / 1e9) * u, (kvb / 1e9) * u, layers * u])
            w = np.linalg.lstsq(X[tr], y_dec_t[tr], rcond=None)[0]
            pred_sep2[te] = X[te] @ w
    ape_sep2 = np.abs(pred_sep2 / y_dec_t - 1.0) * 100.0
    lines.append(
        f"  Decode_ms {'Sep physical no-intercept (wb,res,kv,L)':38s}: All Md={np.median(ape_sep2):5.2f}% Max={np.max(ape_sep2):5.2f}% | "
        f"fp32 Md={np.median(ape_sep2[i8==0]):5.2f}% Max={np.max(ape_sep2[i8==0]):5.2f}% | "
        f"int8d Md={np.median(ape_sep2[i8==1]):5.2f}% Max={np.max(ape_sep2[i8==1]):5.2f}%"
    )
    # Check resident_bytes vs weight_bytes in fp32 & int8d! Note in gemma-3-270m/1b, vocab=262k so tied embed is huge fp32 resident_bytes!
    lines.append("  LM weight_bytes vs resident_bytes & observed decode latency ratio across clocks:")
    for m in models:
        for qv in ("fp32", "int8-dynamic"):
            sub = g[(g["model"] == m) & (g["quant"] == qv) & (g["seq"] == 128)].sort_values("cpu_mhz")
            t15, t24 = sub.iloc[0]["decode_ms_per_token"], sub.iloc[-1]["decode_ms_per_token"]
            r0 = sub.iloc[0]
            lines.append(
                f"    {m:14s} {qv:12s}: wb={r0['weight_bytes']/1e6:6.1f}MB res={r0['resident_bytes']/1e6:6.1f}MB L={int(r0['layers']):2d} | "
                f"t@1500={t15:7.1f}ms t@2400={t24:7.1f}ms (ratio={t15/t24:.3f}x)"
            )

    # Check P4-c lm_calibrated.csv pairs BEFORE and AFTER replacing prefill_P_W LOMO predictions
    cal = pd.read_csv(R7_DIR / "lm_calibrated.csv")
    lines.append("\n  P4-c Calibrated Surrogate pairs (lm_calibrated.csv, n=200/phase):")
    for ph in ("decode", "prefill"):
        sub = cal[cal["phase"] == ph]
        lines.append(f"    Current L1 {ph:8s}: Md={100*sub['ape'].median():5.2f}% P90={100*sub['ape'].quantile(0.9):5.2f}% Max={100*sub['ape'].max():5.2f}%")
    # Map LOMO fixed power back onto cal pairs
    key_cols = ["model", "quant", "seq", "cpu_mhz"]
    fix_map_pre = g.set_index(key_cols)["prefill_P_W"].copy()
    g["pred_pre_P_fix"] = p_pre_fix
    g["pred_dec_P_fix"] = p_dec_fix
    # Notice lm_calibrated has y_mJ, yhat_mJ, and we can recover j's ms_per_token = yhat_mJ / l1_pred_P_W,
    # or equivalently rescale yhat_mJ by pred_P_fix / pred_P_l1!
    m_l1 = l1.set_index(key_cols)
    m_fix = g.set_index(key_cols)
    for ph in ("decode", "prefill"):
        sub = cal[cal["phase"] == ph].copy()
        old_p = [float(m_l1.loc[(r.model, r.quant, r.seq, r.cpu_mhz), f"pred_{ph}_P_W"]) for r in sub.itertuples()]
        new_p = [float(m_fix.loc[(r.model, r.quant, r.seq, r.cpu_mhz), f"pred_{'pre' if ph=='prefill' else 'dec'}_P_fix"]) for r in sub.itertuples()]
        yhat_new = sub["yhat_mJ"].to_numpy(float) * (np.array(new_p) / np.array(old_p))
        ape_new = np.abs(yhat_new / sub["y_mJ"].to_numpy(float) - 1.0)
        lines.append(f"    SeqPowerFix {ph:7s}: Md={100*np.median(ape_new):5.2f}% P90={100*np.quantile(ape_new, 0.9):5.2f}% Max={100*np.max(ape_new):5.2f}%")


def main() -> None:
    lines: list[str] = []
    check_seen_model_qcf(lines)
    eval_power_slomo(lines)
    lm_lomo_experiments(lines)
    text = "\n".join(lines) + "\n"
    OUT_TXT.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
