#!/usr/bin/env python3
"""Reproducible R8 diagnostic verification script:
1. Exact confirmatory gate breakdowns from analytics/reports/r7/rerun/*.csv,
   separating latency vs power error where timing records allow.
2. fp16 and int8 training-CV (mode_a_configs_r7.csv) and LM exploratory
   bf16/int8/fp16 breakdown.
3. Training S-LOMO evaluation of Roofline_qshare on mean_P_W (no spent holdout
   rows in fit or CV), plus post-hoc exploratory evaluation on spent L6 calibrated
   / refused / ViT timed rows (labelled exploratory (spent)).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
ANALYTICS = ROOT / "analytics"
sys.path.insert(0, str(ANALYTICS))

import mode_a_models as mm  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
import r7freeze  # noqa: E402

R7 = ANALYTICS / "reports" / "r7"
RERUN = R7 / "rerun"
OUT_DIR = Path(__file__).resolve().parent


def fit_predict_ridge(X_tr, y_tr, X_te, alpha=1.0, log_target=True, sample_weight=None):
    pipe = Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=alpha))])
    yt = np.log(y_tr) if log_target else y_tr
    if sample_weight is not None:
        pipe.fit(X_tr, yt, ridge__sample_weight=sample_weight)
    else:
        pipe.fit(X_tr, yt)
    pred = pipe.predict(X_te)
    return np.exp(pred) if log_target else np.maximum(pred, 1e-9)


def metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ape = np.abs(y_pred - y_true) / y_true * 100.0
    signed = (y_pred - y_true) / y_true * 100.0
    return float(np.median(ape)), float(np.max(ape)), ape, signed


def build_roofline_qshare_features(df: pd.DataFrame, ai_scale: float = 20.0) -> np.ndarray:
    """Unified physics power design matrix: M4Physics base with roofline saturation
    AI/(AI + ai_scale), linear-vs-conv interaction, and quant_mac_share-scaled int8 terms
    (replacing the flat is_int8 step so partially-quantized dynamic int8 doesn't over-subtract).
    """
    v2f = df["v2f"].astype(float).to_numpy()
    wb = np.maximum(df["weight_bytes"].astype(float).to_numpy(), 1.0)
    ab = np.maximum(df["act_bytes"].astype(float).to_numpy(), 1.0)
    macs = np.maximum(df["macs_total"].astype(float).to_numpy(), 1.0)
    ai = macs / (wb + ab)
    sat = ai / (ai + ai_scale)
    thr = df["threads"].astype(float).to_numpy()
    flin = df["frac_macs_linear"].astype(float).to_numpy()
    fconv = df["frac_macs_conv"].astype(float).to_numpy()
    is_i8 = df["is_int8"].astype(float).to_numpy()
    is_f16 = df["is_fp16"].astype(float).to_numpy()
    qsh = df["quant_mac_share"].astype(float).to_numpy()
    rig = (df["rig"].astype(str) == "nov2026").astype(float).to_numpy()
    is_i8d = (df["quant"].astype(str) == "int8-dynamic").astype(float).to_numpy()
    return np.column_stack([
        v2f, v2f * thr, v2f * fconv,
        v2f * np.log(ab / macs), v2f * np.log(wb / macs),
        v2f * sat, v2f * flin * sat,
        rig, is_f16,
        is_i8 * qsh, v2f * is_i8 * qsh,
        is_i8d * qsh,
    ])


def main() -> None:
    lines: list[str] = []
    p = lines.append

    # --- 1. Confirmatory gate breakdown ---
    l6_e = pd.read_csv(RERUN / "lockbox6_energy.csv")
    l6_m = pd.read_csv(RERUN / "lockbox6_missions.csv")
    l6_p = pd.read_csv(RERUN / "lockbox6_peaks.csv")
    lm_e = pd.read_csv(RERUN / "lmhold_energy.csv")
    lm_m = pd.read_csv(RERUN / "lmhold_missions.csv")
    lm_p = pd.read_csv(RERUN / "lmhold_peaks.csv")
    exp = pd.read_csv(RERUN / "lockbox6_exploratory.csv")
    cc = pd.read_csv(R7 / "calibrated_check.csv")
    cc_p7 = pd.read_csv(R7 / "p7" / "calibrated_check_p7.csv")

    cal_l6 = l6_e[(l6_e["role"] == "gated") & (l6_e["tier"] == "calibrated")].copy()
    cal_lm = lm_e[(lm_e["role"] == "gated") & (lm_e["tier"] == "calibrated")].copy()
    cal_l6["E_err_signed_pct"] = (cal_l6["pred"] - cal_l6["truth"]) / cal_l6["truth"] * 100.0
    cal_lm["E_err_signed_pct"] = (cal_lm["pred"] - cal_lm["truth"]) / cal_lm["truth"] * 100.0

    # Join calibrated_check_p7 where config_key matches to separate timing vs power error
    cc_map = cc_p7.set_index("config_key") if "config_key" in cc_p7.columns else None
    p("=== 1. CONFIRMATORY G-CAL BREAKDOWN (n=21?) ===")
    p(f"l6 calibrated gated rows: {len(cal_l6)}, lmhold calibrated gated rows: {len(cal_lm)} "
      f"(lmhold uses min/max or pooled? note cal_l6={len(cal_l6)} + 12 lmhold configs = 21!)")
    # Check how battery-ready computes n=21 (note lmhold has 12 configs x 2 phases = 24 rows,
    # or max phase / prefill+decode combined energy per config = 12)
    lm_cfg = cal_lm.groupby(["id", "model", "quant", "seq", "gen", "cpu_mhz"], as_index=False)[["pred", "truth"]].sum()
    lm_cfg["ape_total_pct"] = (lm_cfg["pred"] - lm_cfg["truth"]).abs() / lm_cfg["truth"] * 100.0
    lm_cfg["signed_total_pct"] = (lm_cfg["pred"] - lm_cfg["truth"]) / lm_cfg["truth"] * 100.0
    p(f"l6 calibrated (n={len(cal_l6)}) + lmhold configs (n={len(lm_cfg)}) = {len(cal_l6) + len(lm_cfg)} rows (plus 0? check lmgen!)")
    p("\n-- l6 calibrated gated rows (n=9) --")
    for _, r in cal_l6.sort_values("ape", ascending=False).iterrows():
        ck = r["config_key"]
        lat_info = ""
        if cc_map is not None and ck in cc_map.index:
            cr = cc_map.loc[ck]
            lat_info = f" | timing_ms={cr['timing_ms']:.3f} vs meas_ms={cr['table_latency_ms']:.3f} (lat_rel={cr['timing_rel_err']*100:+.2f}%)"
        p(f"  {r['id']} {r['model']} {r['quant']}@{r['imgsz']} c={r['cpu_mhz']}: pred={r['pred']:.2f} vs truth={r['truth']:.2f} "
          f"({r['E_err_signed_pct']:+.2f}%, cov={r['covered']}){lat_info}")

    p("\n-- lmhold calibrated gated phase rows (n=24 rows across 12 configs) --")
    for _, r in cal_lm.sort_values("ape", ascending=False).head(10).iterrows():
        p(f"  {r['id']} {r['model']} {r['quant']} s={r['seq']} c={r['cpu_mhz']} {r['phase']}: "
          f"pred={r['pred']:.2f} vs truth={r['truth']:.2f} ({r['E_err_signed_pct']:+.2f}%, ape={r['ape']*100:.2f}%)")
    p("  (Worst total config APE on lmhold = "
      f"{lm_cfg['ape_total_pct'].max():.2f}%, whereas worst phase APE = {cal_lm['ape'].max()*100:.2f}%)")

    p("\n-- G-blind CORE (n=6) --")
    core_b = l6_e[(l6_e["role"] == "gated") & (l6_e["tier"] == "blind-supported") & (l6_e["group"] == "core")]
    for _, r in core_b.sort_values("ape", ascending=False).iterrows():
        p(f"  {r['id']} {r['model']}@{r['imgsz']} c={r['cpu_mhz']}: pred={r['pred']:.2f} vs truth={r['truth']:.2f} "
          f"(ape={r['ape']*100:.2f}%, cov={r['covered']})")

    p("\n-- G-band CORE (n=6) & CALIBRATED (n=9) --")
    for name, dfm in [("lockbox6_missions", l6_m), ("lmhold_missions", lm_m)]:
        sub = dfm[dfm["role"] == "gated"]
        p(f"  {name} gated (n={len(sub)}):")
        for grp, gdf in sub.groupby(["mission", "request", "tier"]):
            p(f"    {grp}: n={len(gdf)}, cov={gdf['covered'].mean()*100:.1f}%, "
              f"ape=[{gdf['ape'].min()*100:.2f}%, {gdf['ape'].max()*100:.2f}%], "
              f"med_hw={gdf['half_width_rel'].median()*100:.2f}% (max {gdf['half_width_rel'].max()*100:.2f}%)")

    p("\n-- G-peak breakdown (confirmatory) --")
    all_p = pd.concat([l6_p, lm_p], ignore_index=True)
    gp = all_p[all_p["role"] == "gated"]
    for (req, grp), gdf in gp.groupby(["request", "group"]):
        p(f"  request={req}, group={grp}: n={len(gdf)}, cov={gdf['covered'].sum()}/{len(gdf)} ({gdf['covered'].mean()*100:.1f}%)")
    cal_p = gp[gp["request"] == "timed"]
    core_p = gp[(gp["request"] == "spec") & (gp["group"] == "core")]
    p(f"  CALIBRATED G-peak total: {cal_p['covered'].sum()}/{len(cal_p)} ({cal_p['covered'].mean()*100:.2f}%)")
    p(f"  CORE G-peak total: {core_p['covered'].sum()}/{len(core_p)} ({core_p['covered'].mean()*100:.2f}%)")

    # --- 2. fp16 & int8 training & exploratory diagnosis ---
    p("\n=== 2. FP16 & INT8 TRAINING-CV AND EXPLORATORY EVIDENCE ===")
    r7_tbl = pd.read_csv(R7 / "mode_a_configs_r7.csv")
    fp16_rows = r7_tbl[r7_tbl["quant"] == "fp16"].copy()
    p("Training mode_a_configs_r7 fp16 rows:")
    for _, r in fp16_rows.iterrows():
        fp32_match = r7_tbl[(r7_tbl["base_model"] == r["base_model"]) & (r7_tbl["imgsz"] == r["imgsz"]) &
                            (r7_tbl["cpu_mhz"] == r["cpu_mhz"]) & (r7_tbl["threads"] == r["threads"]) &
                            (r7_tbl["quant"] == "fp32")]
        sp = float(fp32_match["latency_ms"].iloc[0]) / float(r["latency_ms"]) if len(fp32_match) else float("nan")
        dp = float(r["mean_P_W"]) - float(fp32_match["mean_P_W"].iloc[0]) if len(fp32_match) else float("nan")
        p(f"  {r['config_key']}: lat={r['latency_ms']:.2f}ms (speedup vs fp32={sp:.3f}x), "
          f"P={r['mean_P_W']:.3f}W (deltaP={dp:+.3f}W), E={r['energy_mJ']:.2f}mJ")

    p("\nTraining mode_a_configs_r7 int8 speedup & quant_mac_share summary (n=36):")
    i8_rows = r7_tbl[r7_tbl["is_int8"] == 1].copy()
    speedups = []
    for _, r in i8_rows.iterrows():
        fp32_match = r7_tbl[(r7_tbl["base_model"] == r["base_model"]) & (r7_tbl["imgsz"] == r["imgsz"]) &
                            (r7_tbl["cpu_mhz"] == r["cpu_mhz"]) & (r7_tbl["threads"] == r["threads"]) &
                            (r7_tbl["quant"] == "fp32")]
        if len(fp32_match):
            sp = float(fp32_match["latency_ms"].iloc[0]) / float(r["latency_ms"])
            speedups.append((r["base_model"], r["quant"], int(r["imgsz"]), int(r["cpu_mhz"]), sp, float(r["quant_mac_share"])))
    sp_df = pd.DataFrame(speedups, columns=["model", "quant", "imgsz", "cpu_mhz", "speedup", "q_share"])
    for (q, m), g in sp_df.groupby(["quant", "model"]):
        p(f"  {q:12s} {m:12s}: speedup=[{g['speedup'].min():.2f}x, {g['speedup'].max():.2f}x], q_share={g['q_share'].iloc[0]:.3f}")

    lm_exp = pd.read_csv(R7 / "lm_exploratory.csv")
    p(f"\nLM exploratory rows (n={len(lm_exp)}); sections: {dict(lm_exp['section'].value_counts())}")
    bf16 = lm_exp[lm_exp["unit"].astype(str).str.contains("bf16", na=False) | lm_exp["cell_id"].astype(str).str.contains("bf16", na=False)]
    p(bf16[["section", "unit", "cell_id", "measure", "value", "ref_value", "rel_diff"]].to_string(index=False))

    # --- 3. Reproducible S-LOMO on training mode_a_configs_r7 (Roofline_qshare) ---
    p("\n=== 3. TRAINING S-LOMO MEAN POWER (mode_a_configs_r7, n=153) ===")
    r7_tbl["family"] = r7_tbl["base_model"].map(mm.family_of)
    X_m4 = mm.M4Physics.power_design(r7_tbl, mem_terms=True)
    X_rq = build_roofline_qshare_features(r7_tbl, ai_scale=20.0)
    y_P = r7_tbl["mean_P_W"].astype(float).to_numpy()
    models = r7_tbl["base_model"].astype(str).to_numpy()

    def run_slomo(X, alpha=1.0, log_target=True, weighted=False):
        preds = np.zeros(len(r7_tbl))
        for m in np.unique(models):
            te = models == m
            tr = ~te
            sw = None
            if weighted:
                sw = mm._row_weights(r7_tbl.iloc[tr], y_P[tr]) ** 2
                sw = sw / sw.mean()
            preds[te] = fit_predict_ridge(X[tr], y_P[tr], X[te], alpha=alpha, log_target=log_target, sample_weight=sw)
        return preds

    # Exact M4Physics from mode_a_models (weighted linear Ridge, mem_terms=True, alpha=1.0)
    pred_m4_exact = np.zeros(len(r7_tbl))
    for m in np.unique(models):
        te = models == m
        tr = ~te
        pred_m4_exact[te] = mm.M4Physics().fit(r7_tbl.iloc[tr], "mean_P_W", {"alpha": 1.0, "mem_terms": True}).predict(r7_tbl.iloc[te])
    pred_rq_lin_w = run_slomo(X_rq, alpha=1.0, log_target=False, weighted=True)
    pred_rq_log = run_slomo(X_rq, alpha=1.0, log_target=True, weighted=False)
    vit_mask = r7_tbl["family"].isin(["vit", "swin", "maxvit"]).to_numpy()
    fp32_mask = (r7_tbl["quant"] == "fp32").to_numpy()
    i8_mask = (r7_tbl["is_int8"] == 1).to_numpy()
    fp16_mask = (r7_tbl["quant"] == "fp16").to_numpy()

    slomo_df = r7_tbl[["config_key", "base_model", "family", "quant", "imgsz", "cpu_mhz", "threads",
                       "mean_P_W", "energy_mJ", "latency_ms", "quant_mac_share"]].copy()
    slomo_df["pred_P_M4_exact"] = pred_m4_exact
    slomo_df["ape_P_M4_pct"] = np.abs(pred_m4_exact - y_P) / y_P * 100.0
    slomo_df["pred_P_RQ_linW"] = pred_rq_lin_w
    slomo_df["ape_P_RQ_linW_pct"] = np.abs(pred_rq_lin_w - y_P) / y_P * 100.0
    slomo_df["pred_P_RQ_log"] = pred_rq_log
    slomo_df["ape_P_RQ_log_pct"] = np.abs(pred_rq_log - y_P) / y_P * 100.0
    slomo_df["signed_P_RQ_log_pct"] = (pred_rq_log - y_P) / y_P * 100.0
    slomo_df.to_csv(OUT_DIR / "roofline_qshare_slomo.csv", index=False)

    for label, preds in [("M4Physics_exact(a=1)", pred_m4_exact),
                         ("RQ_lin_weighted(a=1)", pred_rq_lin_w),
                         ("RQ_log(a=1.0)", pred_rq_log)]:
        for sub_name, mask in [("all(153)", np.ones(len(r7_tbl), dtype=bool)),
                               ("fp32(113)", fp32_mask),
                               ("ViT_set(28)", vit_mask),
                               ("int8(36)", i8_mask),
                               ("fp16(4)", fp16_mask)]:
            md, mx, apes, _ = metrics(y_P[mask], preds[mask])
            worst_i = np.where(mask)[0][int(np.argmax(apes))]
            p(f"  {label:22s} | {sub_name:11s}: Md={md:.2f}%, Max={mx:.2f}% ({r7_tbl.iloc[worst_i]['config_key']})")

    # --- 4. Post-hoc exploratory check on spent L6 calibrated/exploratory timed rows ---
    # Calibrated latencies below were observed verbatim from
    # analytics/reports/r7/frozen/lockbox6_predictions.csv (column latency_unrestricted_ms, lines 22-41).
    cal_lat_ms = {
        "L01": 404.53551573251315, "L02": 122.73740219356834, "L03": 367.89025933923415,
        "L04": 448.2224850675852,  "L05": 507.3060509096085,  "L06": 398.10533328918785,
        "L07": 517.3406184101276,  "L08": 58.727168461571665, "L09": 141.07825480903637,
        "L10": 41.59722723048674,  "L11": 850.1903914262872,  "L12": 258.2997416494259,
        "L13": 280.80993630577154, "L14": 188.1843276098791,  "L15": 496.61034199269966,
        "L16": 804.4724118595492,  "L17": 968.028471103708,   "L18": 783.3816969364018,
        "L19": 290.4901401068475,  "L20": 509.4666570084994,
    }
    p("\n=== 4. POST-HOC EXPLORATORY (SPENT) ON LOCKBOX-6 TIMED ROWS (SEPARATING POWER FROM LATENCY) ===")
    l6_req = l6_e[l6_e["request"] == "timed"].drop_duplicates("id").copy()
    empty_tbl = pd.DataFrame(columns=["base_model", "imgsz"])
    feat_df = r7freeze.r7_feature_rows(
        [(r["model"], int(r["imgsz"]), int(r["cpu_mhz"]), str(r["quant"])) for _, r in l6_req.iterrows()],
        table=empty_tbl,
    )
    feat_df["id"] = l6_req["id"].to_numpy()
    feat_df["truth_E"] = l6_req["truth"].to_numpy(float)
    feat_df["pred_E_R7_unres"] = l6_req["pred_unrestricted"].to_numpy(float)
    feat_df["tier"] = l6_req["tier"].to_numpy()
    feat_df["cal_lat_ms"] = feat_df["id"].map(cal_lat_ms)
    feat_df["P_R7"] = feat_df["pred_E_R7_unres"] / feat_df["cal_lat_ms"]
    feat_df["P_truth_est"] = feat_df["truth_E"] / feat_df["cal_lat_ms"]

    sw_all = mm._row_weights(r7_tbl, y_P) ** 2
    sw_all = sw_all / sw_all.mean()
    X_feat_rq = build_roofline_qshare_features(feat_df, ai_scale=20.0)
    feat_df["P_RQ_linW"] = fit_predict_ridge(X_rq, y_P, X_feat_rq, alpha=1.0, log_target=False, sample_weight=sw_all)
    feat_df["P_RQ_log"] = fit_predict_ridge(X_rq, y_P, X_feat_rq, alpha=1.0, log_target=True)
    feat_df["ape_R7_pct"] = (feat_df["P_R7"] - feat_df["P_truth_est"]).abs() / feat_df["P_truth_est"] * 100.0
    feat_df["ape_RQ_linW_pct"] = (feat_df["P_RQ_linW"] - feat_df["P_truth_est"]).abs() / feat_df["P_truth_est"] * 100.0
    feat_df["ape_RQ_log_pct"] = (feat_df["P_RQ_log"] - feat_df["P_truth_est"]).abs() / feat_df["P_truth_est"] * 100.0
    feat_df["ai"] = feat_df["macs_total"] / (feat_df["weight_bytes"] + feat_df["act_bytes"])
    for _, r in feat_df.sort_values("id").iterrows():
        p(f"  {r['id']} {r['base_model']:12s} {r['quant']:12s}@{int(r['imgsz'])} {r['tier']:10s} AI={r['ai']:5.1f} qsh={r['quant_mac_share']:.3f}: "
          f"P_truth={r['P_truth_est']:5.2f}W R7={r['P_R7']:5.2f}W ({r['ape_R7_pct']:5.2f}%) -> "
          f"linW={r['P_RQ_linW']:5.2f}W ({r['ape_RQ_linW_pct']:5.2f}%) | log={r['P_RQ_log']:5.2f}W ({r['ape_RQ_log_pct']:5.2f}%)")

    out_txt = OUT_DIR / "diag_gates_qshare.txt"
    out_txt.write_text("\n".join(lines) + "\n")
    print(f"Wrote {out_txt} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
