#!/usr/bin/env python3
"""Focused fast diagnostics (<5s) on:
1. int8 blind latency/energy failure vs int8 calibrated power in mode_a_configs_r7.csv
2. Clean minimal Roofline power models (S-LOMO CV on training) + post-hoc check on spent lockbox6 timed
3. Clean LM decode_ms & prefill_P_W models (LOMO CV on training) + post-hoc check on spent lmhold
4. M3C band under fp32-only seen_model & S-LVO fp32 qcf
5. Peak model finite-sample coverage math (order statistics + power prediction error)
"""
from __future__ import annotations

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


def mdape(y, yhat) -> float:
    return float(100.0 * np.median(np.abs(np.asarray(yhat) / np.asarray(y) - 1.0)))


def maxape(y, yhat) -> float:
    return float(100.0 * np.max(np.abs(np.asarray(yhat) / np.asarray(y) - 1.0)))


def diag_int8(lines: list[str]) -> None:
    lines.append("=== 1. INT8 TRAINING DIAGNOSTICS (mode_a_configs_r7.csv) ===")
    df = pd.read_csv(R7_DIR / "mode_a_configs_r7.csv")
    i8 = df[df["is_int8"] == 1].copy()
    # Pair with fp32 twin at same (base_model, imgsz, cpu_mhz, threads) if present
    fp = df[df["quant"] == "fp32"].drop_duplicates(["base_model", "imgsz", "cpu_mhz", "threads"]).set_index(["base_model", "imgsz", "cpu_mhz", "threads"])
    rows = []
    for _, r in i8.iterrows():
        key = (r["base_model"], r["imgsz"], r["cpu_mhz"], r["threads"])
        sp_t = float(fp.loc[key, "latency_ms"]) / r["latency_ms"] if key in fp.index else float("nan")
        sp_p = r["mean_P_W"] / float(fp.loc[key, "mean_P_W"]) if key in fp.index else float("nan")
        rows.append((r["base_model"], r["quant"], int(r["imgsz"]), int(r["cpu_mhz"]),
                     r["latency_ms"], r["mean_P_W"], r["quant_mac_share"], int(r["n_quantized_modules"]), sp_t, sp_p))
    tdf = pd.DataFrame(rows, columns=["model", "quant", "imgsz", "mhz", "lat_ms", "P_W", "q_share", "n_qmod", "lat_speedup_vs_fp32", "P_ratio_vs_fp32"])
    lines.append("  Speedup (fp32_lat / int8_lat) by model & quant at 2400 MHz (or highest clock):")
    for (m, q), grp in tdf.groupby(["model", "quant"]):
        r = grp.sort_values("mhz").iloc[-1]
        lines.append(
            f"    {m:12s} {q:12s} @{int(r['imgsz'])} {int(r['mhz'])}: lat={r['lat_ms']:6.2f}ms P={r['P_W']:5.2f}W "
            f"q_share={r['q_share']:.3f} n_qmod={r['n_qmod']:3d} speedup={r['lat_speedup_vs_fp32']:.2f}x P_ratio={r['P_ratio_vs_fp32']:.3f}"
        )


def diag_slvo_qcf(lines: list[str]) -> None:
    lines.append("\n=== 2. SEEN-MODEL / LEAVE-ONE-CONFIG-OUT (LOCO) CONFORMAL QCF ANALYSIS (fp32 t=4) ===")
    df = pd.read_csv(R7_DIR / "mode_a_configs_r7.csv")
    fp_t4 = df[(df["quant"] == "fp32") & (df["threads"] == 4)].reset_index(drop=True)
    # Only configurations whose base_model has >= 2 fp32 t=4 configs actually rehearse seen-model interpolation!
    counts = fp_t4["base_model"].value_counts()
    multi_models = sorted(counts[counts >= 2].index)
    test_rows = fp_t4[fp_t4["base_model"].isin(multi_models)].reset_index(drop=True)
    lines.append(f"  fp32 t=4 rows: {len(fp_t4)} ({fp_t4['base_model'].nunique()} models); seen multi-config models: {len(multi_models)} ({len(test_rows)} test configs)")
    for cname, cls, params in [
        ("M1Ridge(a=1)", mm.M1Ridge, {"alpha": 1.0}),
        ("M1Ridge(a=10)", mm.M1Ridge, {"alpha": 10.0}),
        ("M3Factored(M1,M1)", mm.M3Factored, {"latency": {"name": "M1Ridge", "params": {"alpha": 1.0}}, "power": {"name": "M1Ridge", "params": {"alpha": 1.0}}}),
        ("M4Physics(b=1,mem)", mm.M4Physics, {"latency": {"beta": 1.0}, "power": {"alpha": 1.0, "mem_terms": True}}),
    ]:
        # True within-seen-model LOCO (leave 1 config out, train on rest of fp_t4)
        res_m: dict[str, list[float]] = {}
        pair_err = []
        for idx, r in test_rows.iterrows():
            ck = r["config_key"]
            tr = fp_t4[fp_t4["config_key"] != ck].reset_index(drop=True)
            te = test_rows.iloc[[idx]].reset_index(drop=True)
            yhat = float(cls().fit(tr, "energy_mJ", params).predict(te)[0])
            yt = float(r["energy_mJ"])
            lr = math.log(yt) - math.log(yhat)
            res_m.setdefault(r["base_model"], []).append(lr)
            pair_err.append((ck, 100.0 * abs(yhat / yt - 1.0), 100.0 * (yhat / yt - 1.0)))
        res_all, wts_all = [], []
        for m, rlist in res_m.items():
            res_all.extend(rlist)
            wts_all.extend([1.0 / len(rlist)] * len(rlist))
        qcf_m = mode_a.conformal_halfwidth(res_all, wts_all, alpha=0.1, n_folds=len(multi_models))
        qcf_raw = mode_a.conformal_halfwidth(res_all, [1.0] * len(res_all), alpha=0.1, n_folds=len(res_all))
        pair_err.sort(key=lambda x: -x[1])
        lines.append(
            f"  LOCO fp32-t4 seen {cname:18s}: qcf_by_model(K={len(multi_models)})={qcf_m:.4f}, qcf_by_row(K={len(res_all)})={qcf_raw:.4f} "
            f"| MdAPE={np.median([x[1] for x in pair_err]):4.2f}% Max={pair_err[0][1]:5.2f}%"
        )
        lines.append("    top-3 misses: " + ", ".join(f"{x[0].split('|')[0]}@{x[0].split('|')[3]}@{x[0].split('|')[6]}={x[2]:+.1f}%" for x in pair_err[:3]))
    # Check what M3C spec half_width_rel would be if infer qcf drops from 1.0436 to 0.4325 vs LOCO qcf
    for q_sim in (1.0436, 0.4325, 0.2820, 0.25, 0.16, 0.11):
        dhi_y = 576.2 * (math.exp(q_sim) - 1.0)
        dlo_y = 576.2 * (1.0 - math.exp(-q_sim))
        dhi_e = 62.3 * (math.exp(q_sim) - 1.0)
        dlo_e = 62.3 * (1.0 - math.exp(-q_sim))
        dhi_r = 438.9 * min(1.1, (math.exp(q_sim) - 1.0) * 0.71)
        dlo_r = 438.9 * (1.0 - math.exp(-q_sim)) * 0.76
        hw = math.sqrt(dhi_y**2 + dhi_e**2 + dhi_r**2 + 12**2) + math.sqrt(dlo_y**2 + dlo_e**2 + dlo_r**2 + 12**2)
        lines.append(f"    Approx M3C spec half_width_rel if seen qcf={q_sim:.4f}: {hw / (2 * 2282.6) * 100:.2f}% (threshold 8.33%)")


def diag_power_clean_and_posthoc(lines: list[str]) -> None:
    lines.append("\n=== 3. CLEAN POWER MODEL (S-LOMO CV + POST-HOC EXPLORATORY LOCKBOX6) ===")
    df = pd.read_csv(R7_DIR / "mode_a_configs_r7.csv").reset_index(drop=True)
    y = df["mean_P_W"].to_numpy(float)
    models = sorted(df["base_model"].unique())
    bm = df["base_model"].to_numpy()
    folds = [(bm != m, bm == m, m) for m in models]
    vit_models = {"vitb16", "vitb32", "vitl32", "swint", "swins", "maxvitt"}
    is_vit = df["base_model"].isin(vit_models).to_numpy()
    is_i8 = df["is_int8"].to_numpy() == 1

    def roof_feats(frame: pd.DataFrame) -> np.ndarray:
        v2f = frame["v2f"].to_numpy(float)
        thr = frame["threads"].to_numpy(float)
        fconv = frame["frac_macs_conv"].to_numpy(float)
        flin = frame["frac_macs_linear"].to_numpy(float)
        fattn = frame["frac_attn"].to_numpy(float) if "frac_attn" in frame else np.zeros(len(frame))
        i8s = (frame["quant"] == "int8-static").to_numpy(float)
        i8d = (frame["quant"] == "int8-dynamic").to_numpy(float)
        f16 = frame["is_fp16"].to_numpy(float)
        macs = np.maximum(frame["macs_total"].to_numpy(float), 1.0)
        wb = np.maximum(frame["weight_bytes"].to_numpy(float), 1.0)
        ab = np.maximum(frame["act_bytes"].to_numpy(float), 1.0)
        calls = np.maximum(frame["n_module_calls"].to_numpy(float), 1.0)
        ai = macs / (wb + ab)
        sat20 = ai / (ai + 20.0)
        sat10 = ai / (ai + 10.0)
        # Compact 13-feature physical roofline basis
        return np.column_stack([
            v2f, v2f * thr, v2f * fconv, v2f * fattn,
            v2f * sat10, v2f * sat20, v2f * flin * sat20,
            v2f * (np.log(ab) - np.log(macs)),
            v2f * (np.log(wb) - np.log(macs)),
            v2f * (np.log(calls) - np.log(macs)),
            v2f * i8s, v2f * i8d, i8s, i8d, f16,
        ])

    X = roof_feats(df)
    for alpha in (0.1, 0.3, 0.5, 1.0, 2.0):
        yhat = np.zeros(len(df))
        res_all, wts_all = [], []
        for tr, te, _ in folds:
            sc = StandardScaler().fit(X[tr])
            reg = Ridge(alpha=alpha).fit(sc.transform(X[tr]), np.log(y[tr]))
            yhat[te] = np.exp(reg.predict(sc.transform(X[te])))
            lr = np.log(y[te]) - np.log(yhat[te])
            res_all.append(lr)
            wts_all.append(np.full(len(lr), 1.0 / len(lr)))
        qcf_p = mode_a.conformal_halfwidth(np.concatenate(res_all), np.concatenate(wts_all), alpha=0.1, n_folds=len(folds))
        ape = np.abs(yhat / y - 1.0) * 100.0
        lines.append(
            f"  Roofline15 (alpha={alpha:3.1f}) S-LOMO: all Md={np.median(ape):4.2f}% Max={np.max(ape):5.2f}% "
            f"| i8 Md={np.median(ape[is_i8]):4.2f}% Max={np.max(ape[is_i8]):5.2f}% "
            f"| ViT Md={np.median(ape[is_vit]):4.2f}% Max={np.max(ape[is_vit]):5.2f}% | qcf_P={qcf_p:.4f}"
        )

    # POST-HOC (EXPLICITLY EXPLORATORY - SPENT HOLDOUT): check fitted Roofline15 (a=1.0) on Lockbox 6 measured configs!
    # We get truth mean_P_W from rerun/lockbox6_energy.csv divided by calibrated/timed latency_ms if calibrated, OR directly check!
    l6e = pd.read_csv(R7_DIR / "rerun" / "lockbox6_energy.csv")
    # Build features for lockbox6 timed rows using r7freeze.r7_feature_rows (reads static_flops_l6, static_params_l6, lockbox6_static)
    sc_full = StandardScaler().fit(X)
    reg_full = Ridge(alpha=1.0).fit(sc_full.transform(X), np.log(y))
    m4_full = mm.M4Physics().fit(df, "mean_P_W", {"alpha": 1.0, "mem_terms": True})

    t_rows = l6e[l6e["request"] == "timed"].drop_duplicates("id").copy()
    cfgs = [(r["model"], int(r["imgsz"]), int(r["cpu_mhz"]), r["quant"]) for _, r in t_rows.iterrows()]
    empty_tbl = pd.DataFrame(index=pd.MultiIndex.from_tuples([], names=["base_model", "imgsz"]))
    feats_l6 = r7freeze.r7_feature_rows(cfgs, empty_tbl)
    X_l6 = roof_feats(feats_l6)
    p_roof = np.exp(reg_full.predict(sc_full.transform(X_l6)))
    p_m4 = m4_full.predict(feats_l6)
    # Derive measured mean power on lockbox6 using calibrated predictions (Note: lockbox6_predictions.csv has timing cal,
    # Wait: truth_mJ / truth_t_ms isn't stored in lockbox6_energy, wait: we can recover R7 M4_frozen pred_t_ms from r7freeze timing?
    # Better: recover R7 calibrated pred_P_W = pred / t_cal only where calibrated OR note latency ratio? No!
    # In rerun/lockbox6_energy.csv `pred_unrestricted` is R7's `t_cal * M4_P`, while in lockbox6_predictions.csv `latency_unrestricted_ms` is `t_cal`!
    # Wait: do NOT read reports/r7/frozen inside this script; use rerun pred vs truth_mJ! Since calibrated t_cal has ~1% error to truth_t,
    #Wait: we shouldn't infer truth_P without exact truth_t; instead just report Predicted Power R7 M4 vs Roofline15 on lockbox6!)
    lines.append("\n  POST-HOC CHECK [exploratory (spent)] Predicted mean_P_W M4Physics vs Roofline15 on L6 configs:")
    for i, r in enumerate(t_rows.itertuples()):
        fr = feats_l6.iloc[i]
        ai = fr["macs_total"] / (fr["weight_bytes"] + fr["act_bytes"])
        # Note: r.pred_unrestricted / p_m4[i] gives t_cal_ms! So implied truth energy change if Roofline15 replaces M4 is pred * (p_roof/p_m4)!
        t_cal = r.pred_unrestricted / p_m4[i]
        e_new = t_cal * p_roof[i]
        ape_old = r.ape_unrestricted * 100.0
        ape_new = abs(e_new / r.truth - 1.0) * 100.0
        lines.append(
            f"    {r.id} {r.model:12s}@{int(r.imgsz):3d} {r.quant:12s} {int(r.cpu_mhz)}: AI={ai:5.1f} "
            f"P_M4={p_m4[i]:5.2f}W->Roof={p_roof[i]:5.2f}W | cal_E_APE old={ape_old:5.2f}% -> new={ape_new:5.2f}% ({r.tier})"
        )


def diag_lm_clean_and_posthoc(lines: list[str]) -> None:
    lines.append("\n=== 4. CLEAN LM LOMO MODELS (lm_table.csv n=50) + POST-HOC EXPLORATORY ===")
    tbl = pd.read_csv(R7_DIR / "lm_table.csv")
    g = tbl[tbl["quant"].isin(["fp32", "int8-dynamic"])].reset_index(drop=True)
    models = sorted(g["model"].unique())
    m_col = g["model"].to_numpy()
    u = 1.0 / g["cpu_ghz"].to_numpy(float)
    wb = g["weight_bytes"].to_numpy(float) / 1e9
    res_b = g["resident_bytes"].to_numpy(float) / 1e9
    kvb = g["kv_bytes"].to_numpy(float) / 1e9
    kv_tok = g["kv_bytes_per_token"].to_numpy(float) / 1e6
    layers = g["layers"].to_numpy(float)
    seq = g["seq"].to_numpy(float)
    i8 = g["is_int8"].to_numpy(float)
    macs_t = g["macs_per_token"].to_numpy(float)
    attn = g["attn_term"].to_numpy(float)
    y_dec = g["decode_ms_per_token"].to_numpy(float)
    y_pre_ms = g["prefill_ms_per_token"].to_numpy(float)

    # Test regularized / log-scale decode_ms separated by quant!
    # Look at log(decode_ms) vs log(wb), log(res_b), log(layers), log(u), kvb/wb:
    for name, fn_fp, fn_i8, use_log in [
        ("OLS linear no-int [wb, wb*u, kvb, L] / [wb*u, res*u, L*u]",
         lambda d: np.column_stack([d["wb"], d["wb"] * d["u"], d["kvb"], d["L"]]),
         lambda d: np.column_stack([d["wb"] * d["u"], d["res"] * d["u"], d["kvb"] * d["u"], d["L"] * d["u"]]),
         False),
        ("Log-linear Ridge(a=0.5) [log_wb, log_L, u, kv_ratio]",
         lambda d: np.column_stack([np.log(d["wb"]), np.log(d["L"]), d["u"], d["kvb"] / np.maximum(d["wb"], 1e-6), np.ones(len(d["wb"]))]),
         lambda d: np.column_stack([np.log(d["wb"]), np.log(d["res"]), np.log(d["L"]), np.log(d["u"]), d["kvb"] / np.maximum(d["wb"], 1e-6), np.ones(len(d["wb"]))]),
         True),
        ("Physical NNLS+no-int [wb, kvb, wb*u] / [wb*u, res_fp32_part*u, kvb*u]",
         lambda d: np.column_stack([d["wb"], d["kvb"], d["wb"] * d["u"]]),
         lambda d: np.column_stack([d["wb"] * d["u"], (d["res"] - d["wb"]) * d["u"], d["kvb"] * d["u"], d["L"] * d["u"]]),
         False),
    ]:
        d_all = {"wb": wb, "res": res_b, "kvb": kvb, "L": layers, "u": u}
        pred = np.zeros(len(g))
        for qv, fn in (("fp32", fn_fp), ("int8-dynamic", fn_i8)):
            qm = g["quant"].to_numpy() == qv
            X = fn(d_all)
            for m in models:
                tr, te = (m_col != m) & qm, (m_col == m) & qm
                if use_log:
                    sc = StandardScaler().fit(X[tr])
                    reg = Ridge(alpha=0.5).fit(sc.transform(X[tr]), np.log(y_dec[tr]))
                    pred[te] = np.exp(reg.predict(sc.transform(X[te])))
                else:
                    w = mm._row_weights(g.iloc[tr], y_dec[tr])
                    coef = np.linalg.lstsq(X[tr] * w[:, None], y_dec[tr] * w, rcond=None)[0]
                    pred[te] = np.maximum(X[te] @ coef, 1.0)
        ape = np.abs(pred / y_dec - 1.0) * 100.0
        w_idx = int(np.argmax(ape))
        lines.append(
            f"  {name:58s}: All Md={np.median(ape):4.2f}% Max={np.max(ape):5.2f}% ({g.loc[w_idx,'model']} {g.loc[w_idx,'quant']}) | "
            f"fp32 Md={np.median(ape[i8==0]):4.2f}% Max={np.max(ape[i8==0]):5.2f}% | "
            f"i8d Md={np.median(ape[i8==1]):4.2f}% Max={np.max(ape[i8==1]):5.2f}%"
        )

    # Fit full seq-power + log-decode_ms on 50 training rows and check post-hoc [exploratory (spent)] on lmhold_energy.csv (timed calibrated)
    # Wait: let's inspect exact fit coefficients for Prefill_P_W fix
    y_pre_P = g["prefill_P_W"].to_numpy(float)
    y_dec_P = g["decode_P_W"].to_numpy(float)
    lwm_p = np.log(np.maximum(g["weight_bytes"].to_numpy(float), 1.0) / np.maximum(macs_t + 0.5 * seq * attn, 1.0))
    lwm_d = np.log(np.maximum(g["weight_bytes"].to_numpy(float), 1.0) / np.maximum(g["decode_macs"].to_numpy(float), 1.0))
    log_s = np.log(seq)

    def feat_pwr(df_in: pd.DataFrame, is_pre: bool) -> np.ndarray:
        v2f_in = df_in["v2f"].to_numpy(float)
        i8_in = df_in["is_int8"].to_numpy(float)
        s_in = df_in["seq"].to_numpy(float)
        ls_in = np.log(s_in)
        mc = df_in["macs_per_token"].to_numpy(float) + 0.5 * s_in * df_in["attn_term"].to_numpy(float) if is_pre else df_in["decode_macs"].to_numpy(float)
        lwm = np.log(np.maximum(df_in["weight_bytes"].to_numpy(float), 1.0) / np.maximum(mc, 1.0))
        extra = np.column_stack([
            np.ones(len(df_in)), (1 - i8_in) * ls_in, i8_in * ls_in,
            v2f_in * (1 - i8_in) * ls_in, v2f_in * i8_in * ls_in
        ]) if is_pre else np.zeros((len(df_in), 5))
        return np.column_stack([v2f_in, v2f_in * lwm, i8_in, extra, np.ones(len(df_in))])

    X_pwr_full = np.vstack([feat_pwr(g, True), feat_pwr(g, False)])
    y_pwr_full = np.concatenate([y_pre_P, y_dec_P])
    w_pwr = np.linalg.lstsq(X_pwr_full, y_pwr_full, rcond=None)[0]

    # Post-hoc check on rerun/lmhold_energy.csv (timed calibrated rows)
    lme = pd.read_csv(R7_DIR / "rerun" / "lmhold_energy.csv")
    l1_mdl = lm_mod.LMModel().fit(g, r7.LM_VARIANTS["L1"])
    lines.append("\n  POST-HOC CHECK [exploratory (spent)] on lmhold_energy timed calibrated rows:")
    for _, r in lme[(lme["request"] == "timed") & (lme["role"] == "gated")].iterrows():
        info = lm_mod.describe(r["model"], r["quant"], int(r["seq"]))
        df1 = pd.DataFrame([{
            "model": r["model"], "quant": r["quant"], "seq": int(r["seq"]), "cpu_mhz": int(r["cpu_mhz"]),
            "v2f": float(g.loc[g["cpu_mhz"] == int(r["cpu_mhz"]), "v2f"].iloc[0]),
            "is_int8": 1.0 if r["quant"] == "int8-dynamic" else 0.0,
            **info,
        }])
        old_p = l1_mdl.predict(r["model"], r["quant"], int(r["seq"]), int(r["cpu_mhz"]))[f"{r['phase']}_P_W"]
        new_p = float((feat_pwr(df1, r["phase"] == "prefill") @ w_pwr)[0])
        t_cal = r["pred"] / old_p
        e_new = t_cal * new_p
        lines.append(
            f"    {r['id']} {r['model']:12s} {r['quant']:12s} s{int(r['seq']):3d} {int(r['cpu_mhz'])} {r['phase']:7s}: "
            f"P old={old_p:5.2f}W->new={new_p:5.2f}W | E APE old={100*r['ape']:5.2f}% -> new={100*abs(e_new/r['truth']-1):5.2f}% (peak@1.439={new_p*1.43915:5.2f}W)"
        )


def diag_peaks(lines: list[str]) -> None:
    lines.append("\n=== 5. PEAK COVERAGE ORDER-STATISTIC ARITHMETIC (peak_model.csv & lmhold_peaks) ===")
    pk = pd.read_csv(R7_DIR / "peak_model.csv")
    # Also compute binomial probability that K out of n future draws exceed sample q-quantile from m training cells,
    # plus effect of mean_P_W estimation error!
    for m, label in [(7, "regnet (n_cells=7, q=0.90)"), (11, "swin (n_cells=11)"), (17, "vit (n_cells=17)"), (36, "resnet"), (335, "pooled * (n=335)")]:
        # Sample rank k = ceil(0.9 * m) (if linear interpolation ~0.9 quantile, ~10% below)
        # Expected future miss rate p_eff from beta-binomial order statistic ~ 1 - rank / (m + 1)
        k90 = math.ceil(0.90 * m)
        p_miss_90 = 1.0 - k90 / (m + 1)
        lines.append(f"  {label:30s}: q=0.90 rank {k90}/{m} => Beta-Binom future miss E[miss]={p_miss_90:.1%}, E[cov]={1-p_miss_90:.1%}")
    lines.append("  With mean_P_W random prediction error N(0, sig_P=3%): upper-tail P(peak_true > pred_P * r_q)")
    from scipy.stats import norm
    for q_nom in (0.90, 0.95, 0.975, 0.99):
        # Approx: r_q shifts up by z_q; combined noise sqrt(sig_ratio^2 + sig_P^2) blurs threshold
        # Compute simple normal convolution check if log(peak/true_P) has std ~0.08 and log(pred_P/true_P) has std ~0.03-0.05
        z = norm.ppf(q_nom)
        for sig_r, sig_p in [(0.08, 0.03), (0.08, 0.05), (0.10, 0.06)]:
            eff_cov = norm.cdf((z * sig_r) / math.hypot(sig_r, sig_p))
            lines.append(f"    nominal q={q_nom:.3f} (z={z:.2f}) with sig_r={sig_r:.2f}, sig_P={sig_p:.2f} -> effective cov={eff_cov:.1%}")


def main() -> None:
    lines: list[str] = []
    diag_int8(lines)
    diag_slvo_qcf(lines)
    diag_power_clean_and_posthoc(lines)
    diag_lm_clean_and_posthoc(lines)
    diag_peaks(lines)
    text = "\n".join(lines) + "\n"
    OUT_TXT.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
