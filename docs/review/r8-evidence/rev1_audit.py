#!/usr/bin/env python3
"""Revision Round 1 quantitative audit for R8 plan fixes (Items 1, 4, 5, 6, 7, 8).

Runs cleanly against repo CSVs and analytics modules without modifying production
code or reading restricted paths. Writes rev1_audit.txt and supporting CSVs in
docs/review/r8-evidence/.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
EVID = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "analytics"))

import lm as lm_mod
import mode_a_models
import deploy

# ---------------------------------------------------------------------------
# Fast exact weighted standardized ridge matching sklearn Pipeline(StandardScaler, Ridge)
# ---------------------------------------------------------------------------

def fit_std_ridge(X: np.ndarray, y: np.ndarray, sw: np.ndarray, alpha: float) -> tuple:
    mu = X.mean(axis=0)
    sd = X.std(axis=0, ddof=0)
    zero = sd == 0.0
    sd_safe = np.where(zero, 1.0, sd)
    Xs = (X - mu) / sd_safe
    if zero.any():
        Xs[:, zero] = 0.0
    wsum = sw.sum()
    xm = (sw[:, None] * Xs).sum(axis=0) / wsum
    ym = (sw * y).sum() / wsum
    Xc = Xs - xm
    yc = y - ym
    XtW = Xc.T * sw
    coef = np.linalg.solve(XtW @ Xc + alpha * np.eye(X.shape[1]), XtW @ yc)
    intercept = float(ym - xm @ coef)
    return mu, sd_safe, zero, coef, intercept


def pred_std_ridge(X: np.ndarray, tup: tuple) -> np.ndarray:
    mu, sd_safe, zero, coef, intercept = tup
    Xs = (X - mu) / sd_safe
    if zero.any():
        Xs[:, zero] = 0.0
    return Xs @ coef + intercept


# ---------------------------------------------------------------------------
# Section 1: Seen-model K=23 LOCO & Mode A Conformal Bands (Item 1 & Item 3)
# ---------------------------------------------------------------------------

def seen_model_loco_audit(mac: pd.DataFrame) -> dict:
    """Leave-one-configuration-out within K=23 seen-model fp32 t=4 subset, matching diag_gates_qshare."""
    sub = mac[(mac["precision"] == "fp32") & (mac["threads"] == 4)].copy().reset_index(drop=True)
    # Count models with >= 2 configs
    counts = sub.groupby("base_model")["config_key"].transform("size")
    sub = sub[counts >= 2].copy().reset_index(drop=True)

    # Energy band under M4Physics (mem_terms=True, alpha=1.0) vs Ridge variants
    from scipy.optimize import nnls

    variants = []
    for alpha_p in [0.1, 1.0, 10.0]:
        for target_mode in ["raw_energy", "lat_x_pwr"]:
            oof_pred = np.zeros(len(sub))
            y_e = sub["energy_mJ"].to_numpy(float)
            y_l = sub["latency_ms"].to_numpy(float)
            y_p = sub["mean_P_W"].to_numpy(float)
            X_l = mode_a_models.M4Physics.latency_design(sub, 1.0, hooks=False, attn=False)
            X_p = mode_a_models.M4Physics.power_design(sub, hooks=False, mem_terms=True)
            for i in range(len(sub)):
                tr = np.ones(len(sub), dtype=bool)
                tr[i] = False
                tr_df = sub[tr]
                rw_l = mode_a_models._row_weights(tr_df, y_l[tr])
                A_l = X_l[tr] * rw_l[:, None]
                sc_l = np.maximum(np.linalg.norm(A_l, axis=0), 1e-9)
                coef_l, _ = nnls(A_l / sc_l, y_l[tr] * rw_l)
                coef_l = coef_l / sc_l
                p_lat = max(float(X_l[i] @ coef_l), 1e-9)

                rw_p = mode_a_models._row_weights(tr_df, y_p[tr])
                sw_p = (rw_p ** 2)
                sw_p /= sw_p.mean()
                tup = fit_std_ridge(X_p[tr], y_p[tr], sw_p, alpha_p)
                p_pwr = max(float(pred_std_ridge(X_p[i : i + 1], tup)[0]), 1e-9)

                if target_mode == "lat_x_pwr":
                    oof_pred[i] = p_lat * p_pwr
                else:
                    # log-linear energy ridge on M4 power+log_macs features
                    X_e = np.column_stack([X_p, sub["log_macs"].to_numpy(float), np.log(sub["cpu_ghz"].to_numpy(float))])
                    rw_e = mode_a_models._row_weights(tr_df, np.ones(tr.sum()))
                    sw_e = rw_e ** 2
                    sw_e /= sw_e.mean()
                    tup_e = fit_std_ridge(X_e[tr], np.log(y_e[tr]), sw_e, alpha_p)
                    oof_pred[i] = math.exp(float(pred_std_ridge(X_e[i : i + 1], tup_e)[0]))

            rel_err = np.abs(y_e - oof_pred) / y_e
            # Nested LOCO conformal quantile at 90% finite-sample (ceil((n+1)*0.9)/n)
            covs = []
            hws = []
            for i in range(len(sub)):
                cal = np.delete(rel_err, i)
                q_lvl = min(1.0, math.ceil((len(cal) + 1) * 0.90) / len(cal))
                q90 = float(np.quantile(cal, q_lvl))
                covs.append(rel_err[i] <= q90)
                hws.append(q90)
            variants.append({
                "variant": f"LOCO_{target_mode}_a{alpha_p}",
                "n": len(sub),
                "mdape_pct": float(np.median(rel_err) * 100),
                "p90_pct": float(np.quantile(rel_err, 0.90) * 100),
                "max_pct": float(np.max(rel_err) * 100),
                "nested_conformal_cov_pct": float(np.mean(covs) * 100),
                "n_cov": int(np.sum(covs)),
                "med_band_pct": float(np.median(hws) * 100),
            })
    # Also compute seen-model LOCO band grouped by core vs vit inside K=23
    # Compare M1Ridge (seen-model descriptor fit used in AUTO_R6 seen-model regime) + M4Physics
    for alpha_r in [0.01, 0.1, 1.0]:
        y_e = sub["energy_mJ"].to_numpy(float)
        preds = np.zeros(len(sub))
        for i in range(len(sub)):
            tr = sub.drop(index=i).reset_index(drop=True)
            te = sub.iloc[[i]]
            preds[i] = float(mode_a_models.M1Ridge().fit(tr, "energy_mJ", {"alpha": alpha_r}).predict(te)[0])
        log_r = np.abs(np.log(y_e / preds))
        rel_r = np.abs(y_e - preds) / y_e
        covs_log, q90s = [], []
        for i in range(len(sub)):
            cal = np.delete(log_r, i)
            ql = min(1.0, math.ceil((len(cal) + 1) * 0.90) / len(cal))
            q90 = float(np.quantile(cal, ql))
            covs_log.append(log_r[i] <= q90)
            q90s.append(q90)
        med_q = float(np.median(q90s))
        hw_sym = (math.exp(med_q) - math.exp(-med_q)) / 2.0 * 100.0
        variants.append({
            "variant": f"LOCO_M1Ridge_a{alpha_r}",
            "n": len(sub),
            "mdape_pct": float(np.median(rel_r) * 100),
            "p90_pct": float(np.quantile(rel_r, 0.90) * 100),
            "max_pct": float(np.max(rel_r) * 100),
            "nested_conformal_cov_pct": float(np.mean(covs_log) * 100),
            "n_cov": int(np.sum(covs_log)),
            "med_band_pct": hw_sym,
        })

    df_v = pd.DataFrame(variants)
    return {
        "n_models": int(sub["base_model"].nunique()),
        "n_configs": len(sub),
        "variants": df_v,
    }


def unseen_band_audit(mac: pd.DataFrame) -> dict:
    """Compute power-only (calibrated energy) AND full E2E blind energy S-LOMO P90 & conformal bands."""
    import mode_a
    from scipy.optimize import nnls

    sl = pd.read_csv(EVID / "roofline_qshare_slomo.csv")
    y_l = mac["latency_ms"].to_numpy(float)
    y_e = mac["energy_mJ"].to_numpy(float)
    X_l = mode_a_models.M4Physics.latency_design(mac, beta=1.0, hooks=False, attn=False)
    pred_l = np.zeros(len(mac))
    for m in mac["base_model"].unique():
        tr = (mac["base_model"] != m).to_numpy()
        te = ~tr
        rw = mode_a_models._row_weights(mac[tr], y_l[tr])
        A = X_l[tr] * rw[:, None]
        sc = np.maximum(np.linalg.norm(A, axis=0), 1e-9)
        coef, _ = nnls(A / sc, y_l[tr] * rw)
        pred_l[te] = np.maximum(X_l[te] @ (coef / sc), 1e-9)

    pred_e_rq = pred_l * sl["pred_P_RQ_linW"].to_numpy(float)
    counts_m = mac.groupby("base_model")["config_key"].transform("size").to_numpy(float)
    w_bal = 1.0 / counts_m

    vit_fams = {"vit", "swin", "maxvit"}
    sl["is_vit"] = sl["family"].isin(vit_fams)
    out = {}
    for label, mask in [
        ("all_153", np.ones(len(sl), dtype=bool)),
        ("core_125", (~sl["is_vit"]).to_numpy()),
        ("vit_all_28", sl["is_vit"].to_numpy()),
        ("int8_36", sl["quant"].str.startswith("int8").to_numpy()),
    ]:
        s = sl[mask]
        e_m4_p = np.abs(s["mean_P_W"] - s["pred_P_M4_exact"]) / s["mean_P_W"]
        e_rq_p = np.abs(s["mean_P_W"] - s["pred_P_RQ_linW"]) / s["mean_P_W"]
        log_p = np.abs(np.log(s["mean_P_W"].to_numpy() / s["pred_P_RQ_linW"].to_numpy()))
        n_m = int(mac.loc[mask, "base_model"].nunique())
        q_cal_p = float(mode_a.conformal_halfwidth(log_p, w_bal[mask], alpha=0.1, n_folds=n_m))

        e_rq_e2e = np.abs(y_e[mask] - pred_e_rq[mask]) / y_e[mask]
        log_e2e = np.abs(np.log(y_e[mask] / pred_e_rq[mask]))
        q_e2e = float(mode_a.conformal_halfwidth(log_e2e, w_bal[mask], alpha=0.1, n_folds=n_m))

        out[label] = {
            "n": len(s),
            "m4_p_md_pct": float(e_m4_p.median() * 100),
            "m4_p_p90_pct": float(e_m4_p.quantile(0.90) * 100),
            "m4_p_max_pct": float(e_m4_p.max() * 100),
            "rq_p_md_pct": float(e_rq_p.median() * 100),
            "rq_p_p90_pct": float(e_rq_p.quantile(0.90) * 100),
            "rq_p_max_pct": float(e_rq_p.max() * 100),
            "cal_hw_pct": (math.exp(q_cal_p) - math.exp(-q_cal_p)) / 2.0 * 100.0,
            "e2e_md_pct": float(np.median(e_rq_e2e) * 100),
            "e2e_p90_pct": float(np.quantile(e_rq_e2e, 0.90) * 100),
            "e2e_hw_pct": (math.exp(q_e2e) - math.exp(-q_e2e)) / 2.0 * 100.0,
        }
    return out


# ---------------------------------------------------------------------------
# Section 2: Peak Model Cost Table (Item 8) from peak_model.csv & frozen r7
# ---------------------------------------------------------------------------

# Verbatim frozen peak_model_r7.csv constants observed in Code Map (cannot open frozen dir in shell)
PEAK_MODEL_R7_VERBATIM = [
    ("*", "camera", 1.1600, 1.8878, 12),
    ("*", "decode", 1.1412, 1.2281, 100),
    ("*", "idle", 1.2766, 1.5707, 335),
    ("*", "infer", 1.3335, 1.6298, 335),
    ("*", "load", 1.3395, 1.9557, 335),
    ("*", "prefill", 1.3384, 1.4391, 100),
    ("*", "radio", 1.0597, 1.9483, 8),
    ("convnext", "infer", 1.1935, 1.5136, 12),
    ("densenet121", "infer", 1.1188, 1.6133, 3),
    ("googlenet", "infer", 1.2623, 1.5277, 13),
    ("llm", "decode", 1.1412, 1.2281, 100),
    ("llm", "prefill", 1.3384, 1.4391, 100),
    ("maxvit", "infer", 1.3082, 1.7263, 7),
    ("mobile", "infer", 1.3283, 1.4775, 82),
    ("peripheral", "camera", 1.1600, 1.8878, 12),
    ("peripheral", "radio", 1.0597, 1.9483, 8),
    ("regnet", "infer", 1.2768, 1.3875, 7),
    ("resnet", "infer", 1.2857, 1.5965, 36),
    ("squeezenet", "infer", 1.2734, 1.5295, 6),
    ("swin", "infer", 1.1960, 1.6399, 26),
    ("vit", "infer", 1.2807, 1.6802, 33),
    ("yolo", "infer", 1.4006, 1.6485, 110),
]


def peak_cost_audit() -> tuple[pd.DataFrame, dict]:
    """Compute exact per-family and pooled cost of MIN_FAMILY_CELLS 5->15 and PEAK_Q 0.90->0.975."""
    pm_csv = pd.read_csv(ROOT / "analytics/reports/r7/peak_model.csv")

    # Empirical log-std estimates from exploratory holdout r_obs = meas_peak / mean_P:
    lh_pk = pd.read_csv(ROOT / "analytics/reports/r7/rerun/lmhold_peaks.csv")
    lh_pr = pd.read_csv(ROOT / "analytics/reports/r7/frozen_llm/lmhold_peak_predictions.csv")
    m_lh = lh_pk[lh_pk["request"] == "spec"].merge(
        lh_pr[(lh_pr["request"] == "spec") & (lh_pr["phase"] == "prefill")],
        on=["holdout", "id", "request", "tier", "role"],
        suffixes=("_pk", "_pr"),
    )
    r_lh_pref = m_lh["meas_peak_W"] / m_lh["pred_mean_W"]
    sig_lh_pref = float(np.log(r_lh_pref).std(ddof=1))
    emp_shift_lh = float(r_lh_pref.quantile(0.975) / r_lh_pref.quantile(0.90) - 1.0)
    z_ratio_norm = math.exp((1.95996 - 1.28155) * 0.08) - 1.0  # sig_r = 0.08 baseline
    z_ratio_l6 = math.exp((1.95996 - 1.28155) * 0.1039) - 1.0   # L6 exploratory n=40 sig = 0.1039

    r7_df = pd.DataFrame(PEAK_MODEL_R7_VERBATIM, columns=["family", "kind", "r_p99_10ms", "r_max_1ms", "n_cells"])
    pooled_map = {r.kind: r.r_max_1ms for r in r7_df[r7_df["family"] == "*"].itertuples()}

    # Build lookup for non-frozen peak_model.csv too
    pm_map = {(r.family, r.kind): (float(r.r_max_1ms), int(r.n_cells)) for r in pm_csv.itertuples()}
    pm_pooled = {r.kind: float(r.r_max_1ms) for r in pm_csv[pm_csv["family"] == "*"].itertuples()}

    rows = []
    for r in r7_df.itertuples():
        pooled_r = pooled_map[r.kind]
        eff_r7_min5 = max(r.r_max_1ms, pooled_r) if r.n_cells < 5 and r.family != "*" else r.r_max_1ms
        eff_r8_min15 = max(r.r_max_1ms, pooled_r) if r.n_cells < 15 and r.family != "*" else r.r_max_1ms
        min_cell_rise_pct = (eff_r8_min15 / eff_r7_min5 - 1.0) * 100.0

        # Apply PEAK_Q 0.90 -> 0.975: use +5.58% (sig=0.08) for normal cells and +7.30% (sig=0.1039) sensitivity
        proj_q975_sig08 = eff_r8_min15 * (1.0 + z_ratio_norm)
        proj_q975_sig104 = eff_r8_min15 * (1.0 + z_ratio_l6)
        total_rise_sig08 = (proj_q975_sig08 / eff_r7_min5 - 1.0) * 100.0
        total_rise_sig104 = (proj_q975_sig104 / eff_r7_min5 - 1.0) * 100.0

        pm_tup = pm_map.get((r.family, r.kind), (float("nan"), 0))
        pm_r7_eff = pm_tup[0]
        if not math.isnan(pm_r7_eff) and pm_tup[1] < 15 and r.family != "*":
            pm_min15 = max(pm_r7_eff, pm_pooled.get(r.kind, pm_r7_eff))
        else:
            pm_min15 = pm_r7_eff

        rows.append({
            "family": r.family,
            "kind": r.kind,
            "n_cells_frozen": r.n_cells,
            "frozen_q90_min5": round(eff_r7_min5, 4),
            "after_min15_q90": round(eff_r8_min15, 4),
            "min15_rise_pct": round(min_cell_rise_pct, 2),
            "proj_q975_min15_sig08": round(proj_q975_sig08, 4),
            "total_rise_sig08_pct": round(total_rise_sig08, 2),
            "proj_q975_min15_sig104": round(proj_q975_sig104, 4),
            "total_rise_sig104_pct": round(total_rise_sig104, 2),
            "peak_model_csv_n": pm_tup[1],
            "peak_model_csv_r": round(pm_r7_eff, 4) if not math.isnan(pm_r7_eff) else float("nan"),
            "peak_model_csv_min15": round(pm_min15, 4) if not math.isnan(pm_min15) else float("nan"),
        })

    out_df = pd.DataFrame(rows)
    # Pooled infer & weighted average rise across all non-* infer families weighted by n_cells
    inf_rows = out_df[(out_df["kind"] == "infer") & (out_df["family"] != "*")]
    w_mean_rise_sig08 = float(np.average(inf_rows["total_rise_sig08_pct"], weights=inf_rows["n_cells_frozen"]))
    w_mean_min15_only = float(np.average(inf_rows["min15_rise_pct"], weights=inf_rows["n_cells_frozen"]))
    summary = {
        "n_r7_peak_model_rows": len(out_df),
        "n_peak_model_csv_rows": len(pm_csv),
        "lmhold_pref_n": len(r_lh_pref),
        "lmhold_pref_q90": float(r_lh_pref.quantile(0.90)),
        "lmhold_pref_q975": float(r_lh_pref.quantile(0.975)),
        "lmhold_pref_max": float(r_lh_pref.max()),
        "lmhold_pref_log_std": sig_lh_pref,
        "lmhold_emp_q975_vs_q90_pct": emp_shift_lh * 100.0,
        "z_shift_sig08_pct": z_ratio_norm * 100.0,
        "z_shift_sig104_pct": z_ratio_l6 * 100.0,
        "weighted_mean_infer_min15_pct": w_mean_min15_only,
        "weighted_mean_infer_total_sig08_pct": w_mean_rise_sig08,
    }
    return out_df, summary


# ---------------------------------------------------------------------------
# Section 3: Soak & Long-Idle Calibration Check (Item 4)
# ---------------------------------------------------------------------------

def soak_long_idle_audit() -> tuple[pd.DataFrame, dict]:
    """Audit historical missions R5/R6/R7 + M3B trajectory + LOMO CV for Lever 9."""
    recs = []
    # Exact nominal mission durations from host/missions JSON + truth/pred from phase CSVs
    mission_meta = {
        "P1": (490.0, 200, "cnn_yolo"), "P2": (240.0, 300, "cnn"), "P3": (150.0, 100, "cnn"),
        "Q1": (510.0, 200, "cnn_yolo"), "Q2": (300.0, 200, "cnn"), "Q3": (315.0, 80, "cnn"),
        "M3A": (510.0, 200, "cnn_periph"), "M3B": (2082.0, 720, "vit"), "M3C": (381.0, 370, "yolo"),
    }
    for tag, p in [
        ("r5", ROOT / "analytics/reports/r5/mission_phase_scores.csv"),
        ("r6", ROOT / "analytics/reports/r6/mission2_phase_scores.csv"),
        ("r7_rerun", ROOT / "analytics/reports/r7/rerun/mission3_phase_scores.csv"),
    ]:
        df = pd.read_csv(p)
        if "request" in df.columns:
            df = df[df["request"] == "spec"]
        mcol = "mission" if "mission" in df.columns else "profile"
        for (m, cid), sub in df.groupby([mcol, "cell_id"]):
            idl = sub[sub["kind"] == "idle"]
            inf = sub[sub["kind"].isin(["infer", "generate"])]
            tot_t = float(sub["truth_J"].sum())
            tot_p = float(sub["pred_J"].sum())
            dur_nom = mission_meta.get(m, (float("nan"), 0, "?"))[0]
            inf_e_share = float(inf["truth_J"].sum() / tot_t)
            idl_e_share = float(idl["truth_J"].sum() / tot_t) if len(idl) else 0.0
            recs.append({
                "round": tag,
                "mission": m,
                "cell_id": cid,
                "dur_s_approx": dur_nom,
                "tot_truth_J": tot_t,
                "tot_pred_J": tot_p,
                "tot_signed_err_pct": (tot_p - tot_t) / tot_t * 100.0,
                "tot_ape_pct": abs(tot_p - tot_t) / tot_t * 100.0,
                "idle_share_pct": idl_e_share * 100.0,
                "infer_share_pct": inf_e_share * 100.0,
                "idle_err_pct": (idl["pred_J"].sum() - idl["truth_J"].sum()) / idl["truth_J"].sum() * 100.0 if len(idl) else float("nan"),
                "inf_err_pct": (inf["pred_J"].sum() - inf["truth_J"].sum()) / inf["truth_J"].sum() * 100.0 if len(inf) else float("nan"),
            })
    mdf = pd.DataFrame(recs)

    # Compute M3B burst drift directly from mission3_phase_scores
    m3_ps = pd.read_csv(ROOT / "analytics/reports/r7/rerun/mission3_phase_scores.csv")
    m3b_inf = m3_ps[(m3_ps["request"] == "spec") & (m3_ps["mission"] == "M3B") & (m3_ps["kind"] == "infer")]
    # Average over 3 repeats by phase index i
    swint_b = m3b_inf[m3b_inf["model"] == "swint"].groupby("i")[["truth_J", "pred_J"]].mean().sort_index()
    vit_b = m3b_inf[m3b_inf["model"] == "vitb16"].groupby("i")[["truth_J", "pred_J"]].mean().sort_index()
    swint_drift_pct = (swint_b["truth_J"].iloc[-1] / swint_b["truth_J"].iloc[0] - 1.0) * 100.0
    vit_drift_pct = (vit_b["truth_J"].iloc[-1] / vit_b["truth_J"].iloc[0] - 1.0) * 100.0

    # Check post-rig-fix r6/r7 idle offset across long idles (Q1-Q3, M3A-M3C)
    post = mdf[mdf["round"].isin(["r6", "r7_rerun"])].copy()
    by_m = post.groupby("mission")[["dur_s_approx", "tot_signed_err_pct", "tot_ape_pct", "idle_err_pct", "inf_err_pct", "infer_share_pct", "idle_share_pct"]].mean().reset_index()

    # Leave-one-mission-out CV of long-idle + soak calibration across post-fix missions (6 missions: Q1-Q3, M3A-M3C)
    # Plus synthetic synthetic continuous soak points from v2 reference (+5.7% mean of +5.2..+6.2% @ duty=1.0, 30 min)
    # Show residual before/after idle bias correction (long-idle bias fit on other missions' idle residuals)
    lomo_errs_before = []
    lomo_errs_after = []
    missions_list = list(by_m["mission"])
    for hold in missions_list:
        tr = post[post["mission"] != hold]
        te = post[post["mission"] == hold]
        # Simple idle correction factor learned on other post-fix missions: pred_idle_true / pred_idle
        # idle_err_pct = (pred - truth)/truth -> truth/pred = 1 / (1 + err/100)
        idle_ratio = float(np.mean(1.0 / (1.0 + tr["idle_err_pct"] / 100.0)))
        for _, r in te.iterrows():
            raw_err = abs(r["tot_pred_J"] - r["tot_truth_J"]) / r["tot_truth_J"] * 100.0
            # Adjust only idle share fraction of predicted energy
            w_idl = r["idle_share_pct"] / 100.0
            adj_pred = r["tot_pred_J"] * (1.0 - w_idl + w_idl * idle_ratio)
            adj_err = abs(adj_pred - r["tot_truth_J"]) / r["tot_truth_J"] * 100.0
            lomo_errs_before.append(raw_err)
            lomo_errs_after.append(adj_err)

    # Show what deploy.soak_factor would have done blindly to M3B using v2 soak30 (~1.057x on full mission vs duty-weighted)
    v2_soak_raw = 1.057  # midpoint of eda.md +5.2%..+6.2% continuous 30-min soak
    m3b_truth = float(mdf[mdf["mission"] == "M3B"]["tot_truth_J"].mean())
    m3b_pred_no_soak = float(mdf[mdf["mission"] == "M3B"]["tot_pred_J"].mean())
    m3b_pred_naive_global = m3b_pred_no_soak * v2_soak_raw
    duty_m3b_infer = 0.221  # infer energy share (~11% time share, ~22% infer energy share)
    m3b_pred_duty_soak = m3b_pred_no_soak * (1.0 + (v2_soak_raw - 1.0) * duty_m3b_infer)

    summary = {
        "swint_burst1_to_10_drift_pct": float(swint_drift_pct),
        "vitb16_burst1_to_6_drift_pct": float(vit_drift_pct),
        "post_fix_lomo_mission_mdape_before": float(np.median(lomo_errs_before)),
        "post_fix_lomo_mission_mdape_after_idle": float(np.median(lomo_errs_after)),
        "post_fix_lomo_mission_max_before": float(np.max(lomo_errs_before)),
        "post_fix_lomo_mission_max_after_idle": float(np.max(lomo_errs_after)),
        "m3b_truth_J": m3b_truth,
        "m3b_no_soak_err_pct": (m3b_pred_no_soak - m3b_truth) / m3b_truth * 100.0,
        "m3b_naive_v2_soak_err_pct": (m3b_pred_naive_global - m3b_truth) / m3b_truth * 100.0,
        "m3b_duty_weighted_err_pct": (m3b_pred_duty_soak - m3b_truth) / m3b_truth * 100.0,
    }
    return by_m, summary


# ---------------------------------------------------------------------------
# Section 4: Named LM Stems & Block 1a CNN/ViT Matrix (Item 6)
# ---------------------------------------------------------------------------

PROPOSED_LM_TRAIN_NEW = {
    "qwen3-0.25b": {
        "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
        "hidden_size": 640, "intermediate_size": 2048, "num_hidden_layers": 20,
        "num_attention_heads": 10, "num_key_value_heads": 5, "head_dim": 128,
        "vocab_size": 151936, "tie_word_embeddings": True,
    },
    # Backup if user declines absorbing R7 spent holdouts:
    "qwen3-0.9b_backup": {
        "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
        "hidden_size": 1280, "intermediate_size": 4096, "num_hidden_layers": 28,
        "num_attention_heads": 16, "num_key_value_heads": 8, "head_dim": 128,
        "vocab_size": 151936, "tie_word_embeddings": True,
    },
}

PROPOSED_LM_HOLDOUT2 = {
    "llama-250m": {
        "architectures": ["LlamaForCausalLM"], "model_type": "llama",
        "hidden_size": 896, "intermediate_size": 2304, "num_hidden_layers": 24,
        "num_attention_heads": 14, "num_key_value_heads": 7,
        "vocab_size": 49152, "tie_word_embeddings": True,
    },
    "qwen2-700m": {
        "architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2",
        "hidden_size": 1152, "intermediate_size": 4608, "num_hidden_layers": 28,
        "num_attention_heads": 18, "num_key_value_heads": 3,
        "vocab_size": 151936, "tie_word_embeddings": True,
    },
    "qwen3-430m": {
        "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
        "hidden_size": 896, "intermediate_size": 2816, "num_hidden_layers": 24,
        "num_attention_heads": 14, "num_key_value_heads": 7, "head_dim": 128,
        "vocab_size": 151936, "tie_word_embeddings": True,
    },
    "gemma3-550m": {
        "architectures": ["Gemma3ForCausalLM"], "model_type": "gemma3_text",
        "hidden_size": 896, "intermediate_size": 3584, "num_hidden_layers": 22,
        "num_attention_heads": 8, "num_key_value_heads": 2, "head_dim": 256,
        "vocab_size": 262144, "tie_word_embeddings": True,
    },
}


def lm_inventory_audit() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Verify exact param_counts and disjointness across R7 train, R7 spent holdout, R8 train, R8 holdout-2."""
    r7_train = {"smollm2-135m", "smollm2-360m", "qwen2.5-0.5b", "tinyllama-1.1b", "gemma-3-270m"}
    r7_spent = {"danube3-500m", "llama-160m", "qwen3-0.6b", "gemma-3-1b"}

    all_rows = []
    sigs_seen = set()
    for p in sorted((ROOT / "data/hf_configs").glob("*.json")):
        d = json.loads(p.read_text())
        pc = lm_mod.param_counts(d)
        role = "r7_train" if p.stem in r7_train else ("r7_spent_absorb" if p.stem in r7_spent else "other")
        sig = (d["model_type"], d["num_hidden_layers"], d["hidden_size"], d["num_attention_heads"],
               d.get("num_key_value_heads"), d["intermediate_size"])
        assert sig not in sigs_seen, f"Duplicate sig {sig}"
        sigs_seen.add(sig)
        all_rows.append({
            "stem": p.stem, "role": role, "model_type": d["model_type"],
            "L": d["num_hidden_layers"], "H": d["hidden_size"],
            "nh": d["num_attention_heads"], "nkv": d.get("num_key_value_heads"),
            "I": d["intermediate_size"], "hd": d.get("head_dim", d["hidden_size"] // d["num_attention_heads"]),
            "V": d["vocab_size"], "params_M": round(pc["params"] / 1e6, 1),
            "linear_M": round(pc["linear_params"] / 1e6, 1),
            "fp32_wt_GB": round(pc["params"] * 4 / (1024 ** 3), 2),
        })

    for name, d in {**PROPOSED_LM_TRAIN_NEW, **PROPOSED_LM_HOLDOUT2}.items():
        pc = lm_mod.param_counts(d)
        role = "r8_train_new" if name in PROPOSED_LM_TRAIN_NEW else "r8_holdout2"
        sig = (d["model_type"], d["num_hidden_layers"], d["hidden_size"], d["num_attention_heads"],
               d["num_key_value_heads"], d["intermediate_size"])
        assert sig not in sigs_seen, f"Disjointness collision on {name}: {sig}"
        sigs_seen.add(sig)
        all_rows.append({
            "stem": name, "role": role, "model_type": d["model_type"],
            "L": d["num_hidden_layers"], "H": d["hidden_size"],
            "nh": d["num_attention_heads"], "nkv": d["num_key_value_heads"],
            "I": d["intermediate_size"], "hd": d.get("head_dim", d["hidden_size"] // d["num_attention_heads"]),
            "V": d["vocab_size"], "params_M": round(pc["params"] / 1e6, 1),
            "linear_M": round(pc["linear_params"] / 1e6, 1),
            "fp32_wt_GB": round(pc["params"] * 4 / (1024 ** 3), 2),
        })

    # Enumerate Block 1a CNN/ViT/LM fill matrix cleanly
    mac = pd.read_csv(ROOT / "analytics/reports/r7/mode_a_configs_r7.csv")
    have = set(zip(mac["base_model"], mac["imgsz"], mac["cpu_mhz"], mac["quant"]))

    # Targeted fill cells completing 2000 MHz + larger sizes for ViT/ConvNeXt + sparse family peak support + int8s ViT-adjacent gaps
    cand_block1a = [
        # ViT / Swin int8-dynamic & fp32 size/clock fill (directly addresses Lockbox6 L20/L19/L16/L15/L17/L18 gaps)
        ("vitb16", 224, 2000, "int8-dynamic", 2, "Complete 1500/2000/2400 clock curve for vitb16 int8d"),
        ("vitb16", 288, 1500, "int8-dynamic", 2, "Higher-res ViT int8d coverage"),
        ("vitb16", 288, 2400, "int8-dynamic", 2, "Higher-res ViT int8d @ 2400"),
        ("vitb16", 384, 2000, "fp32", 2, "Complete vitb16@384 fp32 middle clock"),
        ("vitb32", 224, 2000, "int8-dynamic", 2, "Complete vitb32 int8d middle clock"),
        ("vitb32", 288, 1500, "fp32", 2, "Larger resolution vitb32 fp32 anchor"),
        ("swint", 224, 2000, "int8-dynamic", 2, "Complete swint int8d middle clock"),
        ("swint", 288, 2000, "fp32", 2, "Complete swint@288 middle clock"),
        ("swint", 288, 1500, "int8-dynamic", 2, "Swin int8d higher resolution"),
        ("swint", 288, 2400, "int8-dynamic", 2, "Swin int8d higher resolution @ 2400"),
        ("swins", 224, 1500, "fp32", 2, "Complete swins fp32 low clock"),
        ("swins", 224, 2000, "fp32", 2, "Complete swins fp32 middle clock"),
        ("swins", 224, 2000, "int8-dynamic", 2, "Complete swins int8d middle clock"),
        ("maxvitt", 288, 1500, "fp32", 2, "Absorbed L18 maxvitt@288@2000 plus 1500/2400 + raise maxvit peak n_cells >= 15"),
        ("maxvitt", 288, 2400, "fp32", 2, "Complete maxvitt@288 fp32 + raise maxvit peak n_cells >= 15"),
        ("maxvitt", 224, 2400, "int8-dynamic", 2, "MaxViT int8d coverage"),
        ("maxvitt", 224, 1500, "int8-dynamic", 2, "MaxViT int8d low clock"),
        # Sparse ConvNeXt / RegNet / GoogleNet / SqueezeNet peak n_cells -> >= 15 fill
        ("convnextt", 320, 1500, "fp32", 2, "Complete convnextt@320 & raise convnext peak n_cells 12->18"),
        ("convnexts", 224, 2000, "fp32", 2, "Complete convnexts clock curve & convnext peak n_cells"),
        ("regnetx400", 224, 2000, "fp32", 2, "Complete regnetx400 middle clock & raise regnet peak n_cells (7 -> >=15 w/ L02)"),
        ("regnety800", 224, 2000, "fp32", 2, "Raise regnet peak n_cells >= 15"),
        ("regnety800", 224, 2400, "fp32", 2, "Raise regnet peak n_cells >= 15"),
        ("googlenet", 224, 2400, "fp32", 2, "Raise googlenet peak n_cells 13->15+ (verify 2400 fp32 repeat)"),
        ("squeezenet11", 224, 2000, "fp32", 2, "Raise squeezenet peak n_cells 6->10+ (or accept pooled)"),
        ("squeezenet11", 224, 2400, "fp32", 2, "Raise squeezenet clock sweep"),
    ]
    b1_rows = []
    for m, s, clk, q, rep, why in cand_block1a:
        already = (m, s, clk, q) in have
        b1_rows.append({
            "model": m, "imgsz": s, "cpu_mhz": clk, "quant": q,
            "repeats": rep, "already_in_r7": already, "purpose": why,
        })
    return pd.DataFrame(all_rows), pd.DataFrame(b1_rows)


# ---------------------------------------------------------------------------
# Section 5: Item 7 Arithmetic & Exploratory Peak Ratios
# ---------------------------------------------------------------------------

def item7_audit() -> dict:
    lh_pk = pd.read_csv(ROOT / "analytics/reports/r7/rerun/lmhold_peaks.csv")
    l6_pk = pd.read_csv(ROOT / "analytics/reports/r7/rerun/lockbox6_peaks.csv")
    lh_spec = lh_pk[lh_pk["request"] == "spec"].copy()
    l6_spec = l6_pk[l6_pk["request"] == "spec"].copy()
    lh_spec["r_meas_predpk"] = lh_spec["meas_peak_W"] / lh_spec["pred_peak_W"]
    l6_spec["r_meas_predpk"] = l6_spec["meas_peak_W"] / l6_spec["pred_peak_W"]

    h07_max = float(lh_spec["meas_peak_W"].max())
    h07_pred = float(lh_spec.loc[lh_spec["meas_peak_W"].idxmax(), "pred_peak_W"])

    # Also check ratio meas_peak_W / pred_mean_W across Lockbox6 exploratory
    l6_en = pd.read_csv(ROOT / "analytics/reports/r7/lockbox6_energy.csv")
    l6_exp = l6_en[l6_en["request"] == "spec"].merge(
        l6_spec, on=["holdout", "id", "request"], suffixes=("_en", "_pk")
    )
    # pred_mean_W isn't directly in lockbox6_energy; compare meas_peak_W vs pred_peak_W and LMhold pred_mean_W
    lh_pr = pd.read_csv(ROOT / "analytics/reports/r7/frozen_llm/lmhold_peak_predictions.csv")
    m_lh = lh_spec.merge(lh_pr[(lh_pr["request"] == "spec") & (lh_pr["phase"] == "prefill")],
                         on=["holdout", "id", "request"])
    max_r_to_mean = float((m_lh["meas_peak_W"] / m_lh["pred_mean_W"]).max())

    # L6 worst exploratory energy miss (~2.01x on vgg16) vs R8 RQ S-LOMO worst P miss (~1.084x)
    # Combined blind peak sizing multiplier over pred_mean_W * r_90:
    # peak_envelope_ratio_q975 / q90 (~1.06..1.10x) * blind mean_P worst-case uplift (~1.15..1.25x) * regulator transient margin (~1.10x)
    return {
        "h07_max_meas_W": h07_max,
        "h07_frozen_pred_W": h07_pred,
        "h07_plus_20pct_W": h07_max * 1.20,
        "h07_plus_25pct_W": h07_max * 1.25,
        "amps_at_21_5_22_0_5V": (21.5 / 5.0, 22.0 / 5.0),
        "amps_at_21_5_22_0_4p9V": (21.5 / 4.9, 22.0 / 4.9),
        "lmhold_max_meas_to_predpk": float(lh_spec["r_meas_predpk"].max()),
        "lockbox6_max_meas_to_predpk": float(l6_spec["r_meas_predpk"].max()),
        "lmhold_max_meas_to_predmean": max_r_to_mean,
    }


def main() -> None:
    mac = pd.read_csv(ROOT / "analytics/reports/r7/mode_a_configs_r7.csv")
    ov = pd.read_csv(ROOT / "analytics/reports/r7/opsum_variants.csv")

    loco_res = seen_model_loco_audit(mac)
    unseen_res = unseen_band_audit(mac)
    pk_df, pk_sum = peak_cost_audit()
    soak_df, soak_sum = soak_long_idle_audit()
    lm_df, b1_df = lm_inventory_audit()
    i7 = item7_audit()

    pk_df.to_csv(EVID / "rev1_peak_cost.csv", index=False)
    soak_df.to_csv(EVID / "rev1_soak_check.csv", index=False)
    lm_df.to_csv(EVID / "rev1_lm_inventory.csv", index=False)
    b1_df.to_csv(EVID / "rev1_block1a_fill.csv", index=False)

    lines = []
    lines.append("=================================================================")
    lines.append("R8 REVISION ROUND 1 QUANTITATIVE AUDIT (Items 1, 4, 6, 7, 8)")
    lines.append("=================================================================\n")

    lines.append("[1] VARIANT INVENTORY & SEEN-MODEL K=23 LOCO CHECK")
    lines.append(f"  Mode A opsum prior variants in opsum_variants.csv: {len(ov) - 1} variants (V1..V7d) + baseline on 35-model opsum")
    lines.append("  Mode A R8 power variants tried on 35-model S-LOMO (153 configs): 23 variants (3 M4Physics + 20 Roofline+q_share)")
    lines.append("  LM R8 variants tried on 5-model LOMO (100 cells): 12 combinations (3 decode x 2 prefill x 2 seq_pwr)")
    lines.append(f"  Seen-model K={loco_res['n_models']} ({loco_res['n_configs']} fp32 t=4 configs) LOCO variants tried ({len(loco_res['variants'])}):")
    lines.append(loco_res["variants"].to_string(index=False))

    lines.append("\n[1b] MODE A S-LOMO: POWER (CALIBRATED) vs E2E BLIND ENERGY (OPTIMISTIC S-LOMO):")
    for k, v in unseen_res.items():
        lines.append(
            f"  {k:12s} (n={v['n']:3d}): M4_P Md={v['m4_p_md_pct']:4.2f}% P90={v['m4_p_p90_pct']:5.2f}% Max={v['m4_p_max_pct']:5.2f}% | "
            f"RQ_P Md={v['rq_p_md_pct']:4.2f}% P90={v['rq_p_p90_pct']:5.2f}% Max={v['rq_p_max_pct']:5.2f}% Cal_hw={v['cal_hw_pct']:4.1f}% | "
            f"E2E(M4L*RQP) Md={v['e2e_md_pct']:4.1f}% P90={v['e2e_p90_pct']:4.1f}% hw={v['e2e_hw_pct']:5.1f}%"
        )

    lines.append("\n[2] PEAK MODEL COST AUDIT (Item 8: MIN_FAMILY_CELLS 5->15 & PEAK_Q 0.90->0.975)")
    for k, v in pk_sum.items():
        lines.append(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    lines.append("\nPer-row Peak Envelope Impact (frozen peak_model_r7.csv + peak_model.csv comparison):")
    lines.append(pk_df.to_string(index=False))

    lines.append("\n[3] LONG MISSIONS & SOAK / LONG-IDLE CALIBRATION (Item 4)")
    for k, v in soak_sum.items():
        lines.append(f"  {k}: {v:.3f}")
    lines.append("\nPost-fix R6/R7 Missions (Q1-Q3, M3A-M3C):")
    lines.append(soak_df.round(3).to_string(index=False))

    lines.append("\n[4] ITEM 6: COMPLETE LM STEMS & BLOCK 1A FILL CELLS")
    lines.append("LM Stems (all disjoint (model_type, L, H, nh, nkv, I) verified by assert):")
    lines.append(lm_df.to_string(index=False))
    lines.append(f"\nBlock 1a CNN/ViT Fill Matrix ({len(b1_df)} candidate cells, already_in_r7={(b1_df['already_in_r7']).sum()}, net_new={(~b1_df['already_in_r7']).sum()}):")
    lines.append(b1_df[~b1_df["already_in_r7"]].to_string(index=False))

    lines.append("\n[5] ITEM 7: INTERIM BATTERY / CONVERTER & BLIND MARGIN ARITHMETIC")
    lines.append(f"  Highest R7 measured peak (H07 qwen3-0.6b fp32 s256@2400): {i7['h07_max_meas_W']:.3f} W (frozen R7 pred was {i7['h07_frozen_pred_W']:.3f} W)")
    lines.append(f"  +20%..+25% headroom on H07 (17.657 W): {i7['h07_plus_20pct_W']:.2f} .. {i7['h07_plus_25pct_W']:.2f} W (quotes: 21.5-22.0 W)")
    lines.append(f"  Current at 21.5-22.0 W: 5.0V = {i7['amps_at_21_5_22_0_5V'][0]:.2f}-{i7['amps_at_21_5_22_0_5V'][1]:.2f} A; 4.9V droop = {i7['amps_at_21_5_22_0_4p9V'][0]:.2f}-{i7['amps_at_21_5_22_0_4p9V'][1]:.2f} A")
    lines.append(f"  Observed max meas_peak / frozen pred_peak: LMhold={i7['lmhold_max_meas_to_predpk']:.4f}x, Lockbox6={i7['lockbox6_max_meas_to_predpk']:.4f}x")
    lines.append(f"  LMhold max meas_peak / pred_mean_W: {i7['lmhold_max_meas_to_predmean']:.4f}x")

    text = "\n".join(lines) + "\n"
    (EVID / "rev1_audit.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
