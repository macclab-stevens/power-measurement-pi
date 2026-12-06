#!/usr/bin/env python3
"""Revision Round 1 Monte Carlo pass-probability, claim-driven holdout sizing,
and realistic deployment mission half-width audit (Items 1, 2, 3, 4, 5).

Outputs pass_probability.txt and pass_probability.csv in docs/review/r8-evidence/.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, binom

ROOT = Path(__file__).resolve().parents[3]
EVID = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "analytics"))


def clopper_pearson_lower(k: int, n: int, conf: float = 0.90) -> float:
    """Exact one-sided Clopper-Pearson lower confidence bound on binomial p."""
    if k <= 0:
        return 0.0
    return float(beta.ppf(1.0 - conf, k, n - k + 1))


def binomial_sweep_table() -> pd.DataFrame:
    """Claim-driven holdout sizing table for the 90% binomial gate (ceil(0.90 * N))."""
    ns = [4, 6, 8, 9, 10, 12, 15, 16, 18, 20, 24, 28, 30, 32, 36, 40, 48, 60, 77]
    rows = []
    for n in ns:
        k_req = math.ceil(0.90 * n)
        allow_miss = n - k_req
        req_rate = k_req / n
        cp90_at_min = clopper_pearson_lower(k_req, n, 0.90)
        cp90_at_95 = clopper_pearson_lower(min(n, round(0.95 * n)), n, 0.90)
        rows.append({
            "N": n,
            "min_pass": k_req,
            "allow_miss": allow_miss,
            "min_pass_pct": round(req_rate * 100.0, 2),
            "cp90_lo_at_boundary": round(cp90_at_min * 100.0, 1),
            "cp90_lo_if_95pct": round(cp90_at_95 * 100.0, 1),
            "p_pass_true90": round(float(binom.sf(k_req - 1, n, 0.90)) * 100.0, 1),
            "p_pass_true94": round(float(binom.sf(k_req - 1, n, 0.94)) * 100.0, 1),
            "p_pass_true96": round(float(binom.sf(k_req - 1, n, 0.96)) * 100.0, 1),
            "p_pass_true975": round(float(binom.sf(k_req - 1, n, 0.975)) * 100.0, 1),
        })
    return pd.DataFrame(rows)


def compute_empirical_r8_residuals() -> dict:
    """Gather R7 before vs R8 after empirical residual arrays for Monte Carlo simulation."""
    sl = pd.read_csv(EVID / "roofline_qshare_slomo.csv")
    is_vit = sl["family"].isin({"vit", "swin", "maxvit"}).to_numpy()

    # R7 vs R8 power errors (fraction of truth -> represents calibrated energy error for CNN/ViT)
    p_err_r7 = np.abs(sl["mean_P_W"] - sl["pred_P_M4_exact"]).to_numpy() / sl["mean_P_W"].to_numpy()
    p_err_r8 = np.abs(sl["mean_P_W"] - sl["pred_P_RQ_linW"]).to_numpy() / sl["mean_P_W"].to_numpy()

    # Nested-CV inflation factor: nested S-LOMO median/max is ~1.06x optimistic (2.17% vs 2.04%)
    nest_scale_pwr = 2.17 / 2.04
    p_err_r8_nested = p_err_r8 * nest_scale_pwr

    # LM before (frozen R7 lmhold exploratory APE) vs R8 nested LOMO errors
    lhen = pd.read_csv(ROOT / "analytics/reports/r7/lmhold_energy.csv")
    lh_spec = lhen[lhen["request"] == "spec"]
    lm_err_r7 = lh_spec["ape"].to_numpy()

    # Nested 5x4 LM LOMO observed phase residuals (median dec_mJ=4.16%, pref_mJ=2.99%, band P90=12.94%)
    # Construct conservative empirical distribution matching nested 5x4 LOMO quantiles (from rev1_audit/diag_gates_qshare)
    # Also load rev1_audit empirical seen-model LOCO residuals
    lmt = pd.read_csv(ROOT / "analytics/reports/r7/lm_table.csv")
    return {
        "p_err_r7": p_err_r7,
        "p_err_r8_opt": p_err_r8,
        "p_err_r8_nest": p_err_r8_nested,
        "p_err_r8_vit": p_err_r8_nested[is_vit],
        "p_err_r8_core": p_err_r8_nested[~is_vit],
        "lm_err_r7": lm_err_r7,
        "n_lm_train_rows": len(lmt),
    }


def simulate_packages(rng: np.random.Generator, emp: dict, n_mc: int = 20000) -> pd.DataFrame:
    """Compare 4 non-gaming holdout sizing packages (S1 Minimal, S2 Standard, S3 Recommended, S4 Expanded)."""
    # Monsoon Holdout-2 wall-clock hours = (5.0*(N_core+N_vit) + 7.0*N_lm_cfg)/60 + mission_h
    # where 6 short/med missions (3x each = 171 min) = 2.85h; adding M4L (3x36m + 12m = 120m) = 4.85h.
    packages = [
        {
            "pkg": "S1_Minimal_18cfg",
            "N_core": 8, "N_vit": 4, "N_lm_cfg": 6, "N_missions": 6,
            "monsoon_h": 4.6,
            "claim_summary": "0-miss cliff on BOTH Core (N=8->8/8) and ViT (N=4->4/4); 1 miss LM (12 phase rows); <=30m",
        },
        {
            "pkg": "S2_Standard_24cfg",
            "N_core": 10, "N_vit": 6, "N_lm_cfg": 8, "N_missions": 6,
            "monsoon_h": 5.1,
            "claim_summary": "Core N=10 (1 miss); LM N=16 rows (1 miss); ViT N=6 still 0-miss cliff!; <=30m",
        },
        {
            "pkg": "S3_Recommended_30cfg",
            "N_core": 10, "N_vit": 10, "N_lm_cfg": 10, "N_missions": 7,
            "monsoon_h": 7.7,
            "claim_summary": "All blind groups exact 90% boundary (10 Core=1m, 10 ViT=1m, 20 LM=2m); 81 peaks; +M4L (5.7h if <=30m)",
        },
        {
            "pkg": "S4_Expanded_34cfg",
            "N_core": 12, "N_vit": 10, "N_lm_cfg": 12, "N_missions": 7,
            "monsoon_h": 8.1,
            "claim_summary": "Highest CI tightness (12 Core, 10 ViT, 24 LM rows); 89 peak cells; +M4L (6.1h if <=30m)",
        },
    ]

    # Calibrated Mode A band under Nested CV (~7.5% P90 log-conformal, vs 6.05% optimistic)
    cal_band_nest = 0.075

    rows = []
    for p in packages:
        nc, nv, nl, nm = p["N_core"], p["N_vit"], p["N_lm_cfg"], p["N_missions"]
        n_lm_rows = 2 * nl  # prefill + decode per config
        n_cal_total = nc + nv + nl  # timed calibrated rows (1 per image config + 1 generate per LM config)
        # Peak cells: 2 repeats per image/LM config + 3 repeats per mission (approx G-peak pool size)
        n_peak_cells = 2 * (nc + nv + nl) + 3 * nm

        # 1. G-cal (R8 nested RQ on images + LM calibrated): bootstrap Mode A RQ nested errors vs 7.5% band
        # plus 95% calibrated LM coverage (r7 lmhold timed was 24/24=100%, conservative p=0.95)
        k_cal_req = math.ceil(0.90 * n_cal_total)
        img_errs = rng.choice(emp["p_err_r8_nest"], size=(n_mc, nc + nv), replace=True)
        img_cov = img_errs <= cal_band_nest
        lm_cal_cov = rng.random((n_mc, nl)) <= 0.95
        cal_tot_cov = (img_cov.sum(axis=1) + lm_cal_cov.sum(axis=1)) >= k_cal_req
        p_gcal = float(cal_tot_cov.mean())

        # 2. G-blind CORE (mix: 50% unseen + 50% seen-LOCO -> p=0.90 nominal vs p=0.925 conservative)
        k_core_req = math.ceil(0.90 * nc)
        p_core_nom90 = float(binom.sf(k_core_req - 1, nc, 0.90))
        p_core_cons92 = float(binom.sf(k_core_req - 1, nc, 0.925))

        # 3. G-blind VIT (50% unseen ViT + 50% seen-LOCO ViT -> p=0.90 nominal vs p=0.925 conservative)
        k_vit_req = math.ceil(0.90 * nv)
        p_vit_nom90 = float(binom.sf(k_vit_req - 1, nv, 0.90))
        p_vit_cons92 = float(binom.sf(k_vit_req - 1, nv, 0.925))

        # 4. G-blind LLM (evaluated on n_lm_rows = 2 * N_lm_cfg phase rows):
        # Nested 5x4 LOMO band 12.94% yields ~90% nominal, ~92.5% with conservative margin.
        # Note: prefill & decode on the same config have r=+0.387 correlation -> effective df is lower!
        k_lm_req = math.ceil(0.90 * n_lm_rows)
        z1 = rng.standard_normal((n_mc, nl))
        z2 = 0.387 * z1 + math.sqrt(1 - 0.387 ** 2) * rng.standard_normal((n_mc, nl))
        cov_lm_90 = (np.abs(z1) <= 1.6449).astype(int) + (np.abs(z2) <= 1.6449).astype(int)
        cov_lm_93 = (np.abs(z1) <= 1.8119).astype(int) + (np.abs(z2) <= 1.8119).astype(int)
        p_lm_nom90_corr = float((cov_lm_90.sum(axis=1) >= k_lm_req).mean())
        p_lm_cons93_corr = float((cov_lm_93.sum(axis=1) >= k_lm_req).mean())

        # 5. G-peak (n_peak_cells, binomial allow_miss)
        k_pk_req = math.ceil(0.90 * n_peak_cells)
        p_pk_94 = float(binom.sf(k_pk_req - 1, n_peak_cells, 0.94))
        p_pk_965 = float(binom.sf(k_pk_req - 1, n_peak_cells, 0.965))

        rows.append({
            "package": p["pkg"],
            "N_core": nc,
            "N_vit": nv,
            "N_lm_cfg": nl,
            "N_lm_rows": n_lm_rows,
            "N_missions": nm,
            "total_configs": nc + nv + nl + nm,
            "peak_cells": n_peak_cells,
            "peak_allow_miss": n_peak_cells - k_pk_req,
            "vit_allow_miss": nv - k_vit_req,
            "core_allow_miss": nc - k_core_req,
            "lm_allow_miss": n_lm_rows - k_lm_req,
            "monsoon_h": p["monsoon_h"],
            "P_Gcal_nest": round(p_gcal * 100.0, 1),
            "P_Gcore_p90": round(p_core_nom90 * 100.0, 1),
            "P_Gcore_p925": round(p_core_cons92 * 100.0, 1),
            "P_Gvit_p90": round(p_vit_nom90 * 100.0, 1),
            "P_Gvit_p925": round(p_vit_cons92 * 100.0, 1),
            "P_Glm_p90_corr": round(p_lm_nom90_corr * 100.0, 1),
            "P_Glm_p93_corr": round(p_lm_cons93_corr * 100.0, 1),
            "P_Gpeak_p94": round(p_pk_94 * 100.0, 1),
            "P_Gpeak_p965": round(p_pk_965 * 100.0, 1),
            "claim_summary": p["claim_summary"],
        })
    return pd.DataFrame(rows)


def realistic_missions_audit() -> pd.DataFrame:
    """Design realistic deployment missions M4 & G4-G6 (NO >=35% idle or <=65% generate rules!)
    and compute expected half_width_rel under both group-quadrature and linear sum.
    """
    # Nested-CV empirical relative half-widths (90% conformal bands):
    # - Idle (post-fix Q1-Q3/M3A-C + R7): ~1.1% (use conservative 1.5% for 60-180s spans)
    # - Camera (15/30 fps, M3A observed): ~2.9%
    # - Radio (alert/telemetry upload, M3A observed): ~3.0%
    # - Calibrated (timed) vision/CNN/ViT (RQ power nested): 7.5%
    # - Blind Seen-Model Mode A (K=23 LOCO M1Ridge + margin): 13.5% (conservatively 14.3% per qcf=0.1426)
    # - Blind Unseen Core CNN (R7 M6OpSum frozen 0.366 -> hw=37.5%; R8 E2E M4L*RQP -> hw=55.1%)
    # - Blind Unseen ViT (R8 E2E M4L*RQP -> hw=89.4%; or R7 wide -> >100%)
    # - Blind Unseen LLM generate (nested 5x4 LOMO SepQuant+wbs): 12.94% (vs optimistic 10.72%)
    # - Soak uncertainty (>30 min mission under Lever 9): ~2.0% * duty_infer (added to infer or separate term)

    missions = [
        {
            "id": "M4A",
            "desc": "Continuous Security Cam+YOLO (600s, 2400MHz, seen yolo11n@640)",
            "dur_s": 600.0,
            "tier": "blind-supported (seen)",
            "groups": [
                ("idle", 0.18, 0.015),       # 18% realistic quiescent/inter-burst idle (NO 35% floor!)
                ("camera", 0.32, 0.029),     # 32% 15fps continuous capture
                ("radio", 0.22, 0.030),      # 22% alert clip streaming
                ("infer_seen", 0.28, 0.1426),  # 28% periodic detection (single model, linear within group)
            ],
        },
        {
            "id": "M4B_seen",
            "desc": "Edge Defect Classifier (480s, 2000MHz, seen convnextt@320/resnet50@288)",
            "dur_s": 480.0,
            "tier": "blind-supported (seen)",
            "groups": [
                ("idle", 0.15, 0.015),
                ("camera", 0.25, 0.029),
                ("radio", 0.12, 0.030),
                ("infer_seen", 0.48, 0.1426),
            ],
        },
        {
            "id": "M4B_unseen",
            "desc": "Edge Defect Classifier (480s, 2000MHz, UNSEEN blind core opsum)",
            "dur_s": 480.0,
            "tier": "blind-supported (unseen core, R7 opsum band 37.5%)",
            "groups": [
                ("idle", 0.15, 0.015),
                ("camera", 0.25, 0.029),
                ("radio", 0.12, 0.030),
                ("infer_unseen_core", 0.48, 0.375),
            ],
        },
        {
            "id": "M4V_seen",
            "desc": "Blind ViT Scene Classifier (480s, 2000MHz, seen swint@288 int8d)",
            "dur_s": 480.0,
            "tier": "blind-supported (seen ViT)",
            "groups": [
                ("idle", 0.18, 0.015),
                ("camera", 0.24, 0.029),
                ("radio", 0.10, 0.030),
                ("infer_seen_vit", 0.48, 0.1426),
            ],
        },
        {
            "id": "M4V_unseen",
            "desc": "Blind ViT Scene Classifier (480s, 2000MHz, UNSEEN blind ViT)",
            "dur_s": 480.0,
            "tier": "blind-supported (unseen ViT, E2E band 89.4%)",
            "groups": [
                ("idle", 0.18, 0.015),
                ("camera", 0.24, 0.029),
                ("radio", 0.10, 0.030),
                ("infer_unseen_vit", 0.48, 0.894),
            ],
        },
        {
            "id": "M4C",
            "desc": "Periodic Wildlife Monitor (900s, 1500MHz, seen mbv3l@224 + cam + radio)",
            "dur_s": 900.0,
            "tier": "blind-supported (seen)",
            "groups": [
                ("idle", 0.65, 0.015),       # genuinely idle-dominated in wildlife monitoring
                ("camera", 0.12, 0.029),
                ("radio", 0.08, 0.030),
                ("infer_seen", 0.15, 0.1426),
            ],
        },
        {
            "id": "M4L_soak",
            "desc": "36-min Patrol Shift (>30min, 2160s, 2400MHz, seen yolo11s@640, Lever 9)",
            "dur_s": 2160.0,
            "tier": "blind-supported (>30min + soak unc)",
            "groups": [
                ("idle", 0.25, 0.015),
                ("camera", 0.30, 0.029),
                ("radio", 0.15, 0.030),
                ("infer_seen_soak", 0.30, math.hypot(0.1426, 0.020)),  # add conservative 2.0% soak unc
            ],
        },
        {
            "id": "G4",
            "desc": "Interactive Edge Assistant (360s, 2400MHz, 6x qwen3-430m int8d s256/g64 + pauses)",
            "dur_s": 360.0,
            "tier": "blind-supported (unseen LM)",
            "groups": [
                ("idle", 0.22, 0.015),       # realistic 15s human think pauses (~22% energy)
                ("radio", 0.06, 0.030),
                ("generate_lm", 0.72, 0.1294),  # 72% generate (>65% old rule removed!)
            ],
        },
        {
            "id": "G5",
            "desc": "Batch Document RAG Summarizer (420s, 2400MHz, 3x gemma3-550m fp32 s256/g96)",
            "dur_s": 420.0,
            "tier": "blind-supported (unseen LM)",
            "groups": [
                ("idle", 0.11, 0.015),       # short 15s between-doc queue idle (~11% energy)
                ("radio", 0.03, 0.030),
                ("generate_lm", 0.86, 0.1294),  # 86% continuous generate energy!
            ],
        },
        {
            "id": "G6",
            "desc": "Vision-Triggered LM Field Report (300s, 2000MHz, cam + yolo11n + qwen2-700m int8d + radio)",
            "dur_s": 300.0,
            "tier": "blind-supported (mixed)",
            "groups": [
                ("idle", 0.15, 0.015),
                ("camera", 0.13, 0.029),
                ("radio", 0.10, 0.030),
                ("infer_seen", 0.10, 0.1426),
                ("generate_lm", 0.52, 0.1294),  # distinct model group vs yolo11n
            ],
        },
        # Also calibrated versions of G4 and G5 and M4B_unseen for Rule 3 comparison:
        {
            "id": "G5_cal",
            "desc": "G5 Batch RAG under CALIBRATED (timed) tier -> LM timing known, power nested",
            "dur_s": 420.0,
            "tier": "calibrated (timed)",
            "groups": [
                ("idle", 0.11, 0.015),
                ("radio", 0.03, 0.030),
                # Calibrated LM band in R7 still carried blind LOMO band (Ruling 97 = 12.94%);
                # if R8 calibrates power-only (~7-8%) vs Ruling 97 (12.94%): report both!
                ("generate_lm_ruling97", 0.86, 0.1294),
            ],
        },
        {
            "id": "G5_cal_pwr",
            "desc": "G5 Batch RAG under CALIBRATED power band (~7.5% if Ruling 97 updated to timed-cal band)",
            "dur_s": 420.0,
            "tier": "calibrated (if power-only band)",
            "groups": [
                ("idle", 0.11, 0.015),
                ("radio", 0.03, 0.030),
                ("generate_lm_calpwr", 0.86, 0.075),
            ],
        },
        {
            "id": "M4V_cal",
            "desc": "M4V ViT under CALIBRATED (timed) tier -> RQ power nested band 7.5%",
            "dur_s": 480.0,
            "tier": "calibrated (timed)",
            "groups": [
                ("idle", 0.18, 0.015),
                ("camera", 0.24, 0.029),
                ("radio", 0.10, 0.030),
                ("infer_cal", 0.48, 0.075),
            ],
        },
    ]

    rows = []
    for m in missions:
        w_sum = sum(w for _, w, _ in m["groups"])
        assert abs(w_sum - 1.0) < 1e-6, f"{m['id']} weights={w_sum}"
        hw_quad = math.sqrt(sum((w * b) ** 2 for _, w, b in m["groups"])) * 100.0
        hw_lin = sum(w * b for _, w, b in m["groups"]) * 100.0
        inf_or_gen = sum(w for g, w, _ in m["groups"] if g.startswith("infer") or g.startswith("generate")) * 100.0
        idle_pct = sum(w for g, w, _ in m["groups"] if g == "idle") * 100.0
        rows.append({
            "mission": m["id"],
            "dur_s": int(m["dur_s"]),
            "idle_pct": round(idle_pct, 1),
            "inf_gen_pct": round(inf_or_gen, 1),
            "hw_quad_pct": round(hw_quad, 2),
            "hw_lin_pct": round(hw_lin, 2),
            "pass_M3_8p33": hw_quad <= 8.333,
            "pass_M2_12p50": hw_quad <= 12.50,
            "tier_model": m["tier"],
            "description": m["desc"],
        })
    return pd.DataFrame(rows)


def main() -> None:
    rng = np.random.default_rng(20261206)
    emp = compute_empirical_r8_residuals()
    sweep_df = binomial_sweep_table()
    pkg_df = simulate_packages(rng, emp)
    mis_df = realistic_missions_audit()

    pkg_df.to_csv(EVID / "pass_probability.csv", index=False)
    sweep_df.to_csv(EVID / "holdout_size_sweep.csv", index=False)
    mis_df.to_csv(EVID / "realistic_missions.csv", index=False)

    lines = []
    lines.append("=================================================================")
    lines.append("R8 REVISION ROUND 1: SIZING TRADE-OFFS & REALISTIC MISSION BANDS")
    lines.append("=================================================================\n")

    lines.append("[1] CLAIM-DRIVEN BINOMIAL SIZING & CI PRECISION SWEEP (ceil(0.90*N) gate, NO cliff-hunting)")
    lines.append(sweep_df.to_string(index=False))

    lines.append("\n[2] USER DECISION PACKAGES (N_core, N_vit, N_lm, N_missions -> Gate Power & Runtime)")
    lines.append("    G-cal uses Nested RQ errors vs 7.5% band + 95% LM cal; G-blind LM models r=+0.387 phase correlation")
    lines.append(pkg_df.drop(columns=["claim_summary"]).to_string(index=False))
    lines.append("\nPackage Claims:")
    for r in pkg_df.itertuples():
        lines.append(f"  {r.package:22s}: {r.claim_summary}")

    lines.append("\n[3] REALISTIC DEPLOYMENT MISSIONS M4 & G4-G6 (NO >=35% idle / <=65% generate design rules)")
    lines.append("    Nested-CV group bands: LM=12.94%, Seen-ModeA=14.26%, Cal-ModeA=7.50%, Unseen-Core=37.5%, Unseen-ViT=89.4%")
    lines.append("    Distinct groups composed by mission.compose quadrature (hw_quad_pct); fully linear shown as hw_lin_pct:")
    lines.append(mis_df.drop(columns=["description"]).to_string(index=False))
    lines.append("\nMission Notes:")
    for r in mis_df.itertuples():
        lines.append(f"  {r.mission:12s}: {r.description}")

    text = "\n".join(lines) + "\n"
    (EVID / "pass_probability.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
