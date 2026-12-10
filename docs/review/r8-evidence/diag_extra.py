#!/usr/bin/env python3
"""Quick (<3s) follow-up diagnostics on:
1. LM decode_ms LOMO refinement (fix smollm2-135m int8d outlier) + post-hoc check on blind H01..H12
2. G1 (+12.03% error in calibrated mode) decomposition
3. L10/L12 int8-dynamic calibrated miss decomposition (latency vs power)
4. Minimal 10-feature Roofline power check on mode_a_configs_r7.csv (S-LOMO)
5. What candidate unseen models exist in host/matrix_* + tools/flop_count.py + data/hf_configs/ + torchvision
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "analytics"))

import lm as lm_mod  # noqa: E402
import mode_a  # noqa: E402
import mode_a_models as mm  # noqa: E402
import r7  # noqa: E402
import r7freeze  # noqa: E402

OUT_TXT = Path(__file__).with_suffix(".txt")
R7_DIR = REPO / "analytics" / "reports" / "r7"


def mdape(y, yhat):
    return float(100.0 * np.median(np.abs(np.asarray(yhat) / np.asarray(y) - 1.0)))


def maxape(y, yhat):
    return float(100.0 * np.max(np.abs(np.asarray(yhat) / np.asarray(y) - 1.0)))


def lm_decode_refinement(lines: list[str]) -> None:
    lines.append("=== 1. LM DECODE LATENCY LOMO REFINEMENT & BLIND POST-HOC (H01..H12) ===")
    tbl = pd.read_csv(R7_DIR / "lm_table.csv")
    g = tbl[tbl["quant"].isin(["fp32", "int8-dynamic"])].reset_index(drop=True)
    models = sorted(g["model"].unique())
    m_col = g["model"].to_numpy()
    u = 1.0 / g["cpu_ghz"].to_numpy(float)
    wb = g["weight_bytes"].to_numpy(float) / 1e9
    res_b = g["resident_bytes"].to_numpy(float) / 1e9
    kvb = g["kv_bytes"].to_numpy(float) / 1e9
    layers = g["layers"].to_numpy(float)
    i8 = g["is_int8"].to_numpy(float)
    y_dec = g["decode_ms_per_token"].to_numpy(float)
    y_pre_t = g["prefill_ms_per_token"].to_numpy(float)
    # Note linear_params & embed_params (= params - ...; res_fp32_extra = res - wb for int8d)
    lin_p = g["linear_params"].to_numpy(float) / 1e9
    # Test int8d feature combinations specifically
    for label, fn_i8 in [
        ("[wb*u, kvb*u, L*u]", lambda: np.column_stack([wb * u, kvb * u, layers * u])),
        ("[wb*u, res*u, kvb*u, L*u]", lambda: np.column_stack([wb * u, res_b * u, kvb * u, layers * u])),
        ("[wb*u, kvb*u, u, 1]", lambda: np.column_stack([wb * u, kvb * u, u, np.ones(len(g))])),
        ("[wb*u, (res-wb), kvb*u, u]", lambda: np.column_stack([wb * u, (res_b - wb), kvb * u, u])),
        ("[wb*u, log_wb*u, kvb*u, u] Ridge", lambda: np.column_stack([wb * u, np.log(wb) * u, kvb * u, u])),
    ]:
        X_fp = np.column_stack([wb, kvb, wb * u])
        X_i8 = fn_i8()
        pred = np.zeros(len(g))
        for qv, X in (("fp32", X_fp), ("int8-dynamic", X_i8)):
            qm = g["quant"].to_numpy() == qv
            for m in models:
                tr, te = (m_col != m) & qm, (m_col == m) & qm
                w = mm._row_weights(g.iloc[tr], y_dec[tr])
                if "Ridge" in label and qv == "int8-dynamic":
                    coef = np.linalg.lstsq(np.vstack([X[tr] * w[:, None], 0.05 * np.eye(X.shape[1])]),
                                           np.concatenate([y_dec[tr] * w, np.zeros(X.shape[1])]), rcond=None)[0]
                else:
                    coef = np.linalg.lstsq(X[tr] * w[:, None], y_dec[tr] * w, rcond=None)[0]
                pred[te] = np.maximum(X[te] @ coef, 1.0)
        ape = np.abs(pred / y_dec - 1.0) * 100.0
        lines.append(
            f"  {label:32s}: All Md={np.median(ape):4.2f}% Max={np.max(ape):5.2f}% | "
            f"fp32 Md={np.median(ape[i8==0]):4.2f}% Max={np.max(ape[i8==0]):5.2f}% | "
            f"i8d Md={np.median(ape[i8==1]):4.2f}% Max={np.max(ape[i8==1]):5.2f}%"
        )

    # Fit best clean sep-quant model ([wb, kvb, wb*u] for fp32, [wb*u, res*u, kvb*u, L*u] vs [wb*u, kvb*u, L*u])
    # and check per-model LOMO residuals + post-hoc H01..H12 blind!
    pred_p = np.zeros(len(g))
    for qv, X in (("fp32", np.column_stack([wb, kvb, wb * u])), ("int8-dynamic", np.column_stack([wb * u, kvb * u, layers * u]))):
        qm = g["quant"].to_numpy() == qv
        for m in models:
            tr, te = (m_col != m) & qm, (m_col == m) & qm
            w = mm._row_weights(g.iloc[tr], y_dec[tr])
            coef = np.linalg.lstsq(X[tr] * w[:, None], y_dec[tr] * w, rcond=None)[0]
            pred_p[te] = np.maximum(X[te] @ coef, 1.0)
    lines.append("  Per-model LOMO decode_ms errors for [fp32: wb,kvb,wb*u | i8d: wb*u,kvb*u,L*u]:")
    g["pred_dec_new"] = pred_p
    for (m, qv), grp in g.groupby(["model", "quant"]):
        lines.append(f"    {m:14s} {qv:12s}: Md={mdape(grp['decode_ms_per_token'], grp['pred_dec_new']):5.2f}% Max={maxape(grp['decode_ms_per_token'], grp['pred_dec_new']):5.2f}%")

    # Also test prefill_ms_per_token LOMO (already 6.11%, check separated no-huge-const or L1)
    # Fit full decode + prefill_ms + seq-power and score blind H01..H12 [POST-HOC EXPLORATORY]
    coef_fp = np.linalg.lstsq(
        np.column_stack([wb, kvb, wb * u])[i8 == 0] * mm._row_weights(g[i8 == 0], y_dec[i8 == 0])[:, None],
        y_dec[i8 == 0] * mm._row_weights(g[i8 == 0], y_dec[i8 == 0]), rcond=None
    )[0]
    coef_i8 = np.linalg.lstsq(
        np.column_stack([wb * u, kvb * u, layers * u])[i8 == 1] * mm._row_weights(g[i8 == 1], y_dec[i8 == 1])[:, None],
        y_dec[i8 == 1] * mm._row_weights(g[i8 == 1], y_dec[i8 == 1]), rcond=None
    )[0]
    # Also try [wb*u, kvb*u, L*u, 1]? Wait check L1 vs new on H01..H12 blind
    l1_mdl = lm_mod.LMModel().fit(g, r7.LM_VARIANTS["L1"])
    lme = pd.read_csv(R7_DIR / "rerun" / "lmhold_energy.csv")
    lines.append("\n  POST-HOC [exploratory (spent)] Blind LM Decode energy error L1 vs SepQuant ([wb,kvb,wb*u]/[wb*u,kvb*u,L*u]):")
    for _, r in lme[(lme["request"] == "spec") & (lme["phase"] == "decode")].iterrows():
        info = lm_mod.describe(r["model"], r["quant"], int(r["seq"]))
        ghz = float(r["cpu_mhz"]) / 1000.0
        uh = 1.0 / ghz
        p_l1 = l1_mdl.predict(r["model"], r["quant"], int(r["seq"]), int(r["cpu_mhz"]))
        if r["quant"] == "fp32":
            t_new = float(np.array([info["weight_bytes"]/1e9, info["kv_bytes"]/1e9, info["weight_bytes"]/1e9*uh]) @ coef_fp)
        else:
            t_new = float(np.array([info["weight_bytes"]/1e9*uh, info["kv_bytes"]/1e9*uh, info["layers"]*uh]) @ coef_i8)
        e_new = t_new * p_l1["decode_P_W"]  # decode_P_W changed <1%
        lines.append(
            f"    {r['id']} {r['model']:12s} {r['quant']:12s} s{int(r['seq']):3d} {int(r['cpu_mhz'])}: "
            f"t L1={p_l1['decode_ms_per_token']:7.1f}ms->new={t_new:7.1f}ms | E APE L1={100*r['ape']:5.2f}%->new={100*abs(e_new/r['truth']-1):5.2f}% ({r['tier']})"
        )


def check_g1_and_int8_l10_l12(lines: list[str]) -> None:
    lines.append("\n=== 2. G1 CALIBRATED MISS & L10/L12 INT8 CALIBRATED CHECKS [POST-HOC EXPLORATORY] ===")
    # Check lmhold H02 (danube3-500m int8d s256 2400) vs G1 (danube3-500m int8d p=256 n=64 requests=6)
    lme = pd.read_csv(R7_DIR / "rerun" / "lmhold_energy.csv")
    h02 = lme[(lme["id"] == "H02") & (lme["request"] == "timed")]
    lmm = pd.read_csv(R7_DIR / "rerun" / "lmhold_missions.csv")
    lines.append("  H02 timed calibrated:")
    for _, r in h02.iterrows():
        lines.append(f"    H02 {r['phase']:7s}: pred={r['pred']:.2f}mJ truth={r['truth']:.2f}mJ ape={100*r['ape']:.2f}%")
    lines.append("  lmhold_missions (G1..G3):")
    for _, r in lmm.iterrows():
        lines.append(f"    {r['mission']} {r['request']:5s}: pred={r['pred_J']:.2f}J truth={r['truth_J']:.2f}J ape={100*r['ape']:.2f}% covered={r['covered']} hw={100*r['half_width_rel']:.2f}%")

    # Estimate generate energy difference in G1: 6 requests * (256*prefill_mJ + 64*decode_mJ) / 1000
    pre_h02 = float(h02[h02["phase"] == "prefill"]["truth"].iloc[0])
    dec_h02 = float(h02[h02["phase"] == "decode"]["truth"].iloc[0])
    gen_est_from_h02 = 6.0 * (256.0 * pre_h02 + 64.0 * dec_h02) / 1000.0
    lines.append(f"  G1 6x(256 prefill + 64 decode) scaled from H02 truth = {gen_est_from_h02:.1f} J (vs G1 predicted generate sum ~ 6*145.81 = {6*145.81:.1f} J; total G1 truth - pred = {2286.07 - 2011.07:.1f} J!)")

    # Check L10/L12 in lockbox6_energy.csv (timed unrestricted vs truth)
    l6e = pd.read_csv(R7_DIR / "rerun" / "lockbox6_energy.csv")
    lines.append("  L10/L12/L07/L08/L14/L19/L20 int8 timed exploratory rows in lockbox6_energy:")
    for _, r in l6e[(l6e["request"] == "timed") & (l6e["quant"].str.startswith("int8"))].iterrows():
        lines.append(
            f"    {r['id']} {r['model']:12s} {r['quant']:12s} {int(r['cpu_mhz'])}: "
            f"pred_unr={r['pred_unrestricted']:7.2f} truth={r['truth']:7.2f} err={100*(r['pred_unrestricted']/r['truth']-1):+6.2f}%"
        )


def check_clean_roofline11(lines: list[str]) -> None:
    lines.append("\n=== 3. MINIMAL 11-FEATURE ROOFLINE POWER S-LOMO ON mode_a_configs_r7.csv (n=153) ===")
    df = pd.read_csv(R7_DIR / "mode_a_configs_r7.csv").reset_index(drop=True)
    y = df["mean_P_W"].to_numpy(float)
    models = sorted(df["base_model"].unique())
    bm = df["base_model"].to_numpy()
    folds = [(bm != m, bm == m, m) for m in models]
    vit_models = {"vitb16", "vitb32", "vitl32", "swint", "swins", "maxvitt"}
    is_vit = df["base_model"].isin(vit_models).to_numpy()
    is_i8 = df["is_int8"].to_numpy() == 1
    is_t4 = df["threads"].to_numpy() == 4

    def f11(frame):
        v2f = frame["v2f"].to_numpy(float)
        thr = frame["threads"].to_numpy(float)
        fconv = frame["frac_macs_conv"].to_numpy(float)
        flin = frame["frac_macs_linear"].to_numpy(float)
        fattn = frame["frac_attn"].to_numpy(float)
        i8s = (frame["quant"] == "int8-static").to_numpy(float)
        i8d = (frame["quant"] == "int8-dynamic").to_numpy(float)
        f16 = frame["is_fp16"].to_numpy(float)
        macs = np.maximum(frame["macs_total"].to_numpy(float), 1.0)
        wb = np.maximum(frame["weight_bytes"].to_numpy(float), 1.0)
        ab = np.maximum(frame["act_bytes"].to_numpy(float), 1.0)
        ai = macs / (wb + ab)
        sat20 = ai / (ai + 20.0)
        return np.column_stack([
            v2f, v2f * thr, v2f * fconv, v2f * fattn,
            v2f * sat20, v2f * flin * sat20,
            v2f * (np.log(ab) - np.log(macs)),
            v2f * (np.log(wb) - np.log(macs)),
            v2f * i8s, v2f * i8d, f16,
        ])

    X = f11(df)
    for alpha in (0.3, 0.5, 1.0, 2.0):
        yhat = np.zeros(len(df))
        res, wts = [], []
        for tr, te, _ in folds:
            sc = StandardScaler().fit(X[tr])
            reg = Ridge(alpha=alpha).fit(sc.transform(X[tr]), np.log(y[tr]))
            yhat[te] = np.exp(reg.predict(sc.transform(X[te])))
            lr = np.log(y[te]) - np.log(yhat[te])
            res.append(lr)
            wts.append(np.full(len(lr), 1.0 / len(lr)))
        qcf_p = mode_a.conformal_halfwidth(np.concatenate(res), np.concatenate(wts), alpha=0.1, n_folds=len(folds))
        ape = np.abs(yhat / y - 1.0) * 100.0
        w_idx = int(np.argmax(ape))
        lines.append(
            f"  Roofline11 (a={alpha:3.1f}) S-LOMO: all Md={np.median(ape):4.2f}% Max={np.max(ape):5.2f}% ({df.loc[w_idx,'base_model']}@{int(df.loc[w_idx,'imgsz'])},{df.loc[w_idx,'quant']},t{int(df.loc[w_idx,'threads'])}) "
            f"| t4 Max={np.max(ape[is_t4]):5.2f}% | i8 Md={np.median(ape[is_i8]):4.2f}% Max={np.max(ape[is_i8]):5.2f}% | ViT Md={np.median(ape[is_vit]):4.2f}% Max={np.max(ape[is_vit]):5.2f}% | qcf_P={qcf_p:.4f}"
        )


def inventory_unseen_models(lines: list[str]) -> None:
    lines.append("\n=== 4. UNSEEN OFFLINE MODEL INVENTORY CHECK ===")
    df = pd.read_csv(R7_DIR / "mode_a_configs_r7.csv")
    train_models = set(df["base_model"].unique())
    # From 2026-12-04-r7-phase7.md verified torchvision offline models + host/matrix_* + l6
    l6 = {r[2] for r in r7freeze.LOCKBOX6}
    lines.append(f"  mode_a_configs_r7 base_models (35) + lockbox5 (6) = 41 seen at R7 freeze.")
    lines.append(f"  lockbox6 base_models (spent): {sorted(l6)}")
    # Check what static_flops.csv + hf_configs exist
    sf = pd.read_csv(REPO / "analytics" / "static_flops.csv")
    sf_models = set(sf["base_model"].unique())
    lines.append(f"  static_flops.csv base_models: {len(sf_models)}; in repo hf_configs: {sorted(p.stem for p in (REPO/'data'/'hf_configs').glob('*.json'))}")


def main() -> None:
    lines: list[str] = []
    lm_decode_refinement(lines)
    check_g1_and_int8_l10_l12(lines)
    check_clean_roofline11(lines)
    inventory_unseen_models(lines)
    text = "\n".join(lines) + "\n"
    OUT_TXT.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
