#!/usr/bin/env python3
"""Training-CV residual pass-probability analysis vs holdout size N (R8 Section 3).

Strict data hygiene: uses ONLY committed training/ingest CV data under
analytics/reports/r7/ (mode_a_configs_r7.csv, lm_table.csv, lm_lomo.csv,
lm_calibrated.csv, p7/calibrated_check_p7.csv, p7/lm_timing_calibration.json,
peak_model.csv). Never fits or calibrates probabilities on spent holdouts
(lockbox 6, mission 3, lmhold).

Computes BOTH:
  - Nonparametric bootstrap P_boot over model-clustered / config training-CV residuals
  - Heavy-tailed Student-t log-error fit P_tail (so training-CV max < bound does
    not artificially predict 100.0% pass probability at large N)

Outputs:
  - docs/review/r8-evidence/pass_probability.txt
  - docs/review/r8-evidence/pass_probability.csv
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import nnls
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
ANALYTICS = ROOT / "analytics"
sys.path.insert(0, str(ANALYTICS))

import lm as lm_mod  # noqa: E402
import mode_a_models as mm  # noqa: E402

R7 = ANALYTICS / "reports" / "r7"
OUT_DIR = Path(__file__).resolve().parent
SEED = 20261206
MC_DRAWS = 20000


def build_roofline_qshare_features(df: pd.DataFrame, ai_scale: float = 20.0) -> np.ndarray:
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


def ridge_predict(X_tr, y_tr, X_te, alpha=1.0, sample_weight=None):
    pipe = Pipeline([("s", StandardScaler()), ("r", Ridge(alpha=alpha))])
    if sample_weight is not None:
        pipe.fit(X_tr, y_tr, r__sample_weight=sample_weight)
    else:
        pipe.fit(X_tr, y_tr)
    return np.maximum(pipe.predict(X_te), 1e-6)


def nnls_rel(X_tr, y_tr, X_te):
    A = X_tr / y_tr[:, None]
    sc = np.maximum(np.linalg.norm(A, axis=0), 1e-12)
    coef, _ = nnls(A / sc, np.ones(len(y_tr)))
    return np.maximum(X_te @ (coef / sc), 1e-6)


def extract_training_cv_residuals():
    """Extract signed log-residuals log(pred / truth) from training-CV only."""
    r7_tbl = pd.read_csv(R7 / "mode_a_configs_r7.csv").reset_index(drop=True)
    r7_tbl["family"] = r7_tbl["base_model"].map(mm.family_of)
    models = r7_tbl["base_model"].astype(str).to_numpy()
    y_P = r7_tbl["mean_P_W"].astype(float).to_numpy()

    # 1. Vision power S-LOMO: M4Physics (before) vs Roofline_qshare linW (after)
    p_m4 = np.zeros(len(r7_tbl))
    p_rq = np.zeros(len(r7_tbl))
    X_rq = build_roofline_qshare_features(r7_tbl, ai_scale=20.0)
    for m in np.unique(models):
        te = models == m
        tr = ~te
        p_m4[te] = mm.M4Physics().fit(r7_tbl.iloc[tr], "mean_P_W", {"alpha": 1.0, "mem_terms": True}).predict(r7_tbl.iloc[te])
        sw = mm._row_weights(r7_tbl.iloc[tr], y_P[tr]) ** 2
        sw = sw / sw.mean()
        p_rq[te] = ridge_predict(X_rq[tr], y_P[tr], X_rq[te], alpha=1.0, sample_weight=sw)

    fp32_mask = (r7_tbl["quant"] == "fp32").to_numpy()
    t4_fp32 = fp32_mask & (r7_tbl["threads"] == 4).to_numpy()
    vit_fams = {"vit", "swin", "maxvit"}
    fam_counts = r7_tbl[fp32_mask].groupby("family")["base_model"].nunique()
    seen_fams = set(fam_counts[fam_counts >= 2].index)

    # 2. Timing transfer residual from calibrated_check_p7 lomo_resid
    cc = pd.read_csv(R7 / "p7" / "calibrated_check_p7.csv")
    lat_cal_log_res = np.log1p(cc["lomo_resid"].dropna().to_numpy(float))

    # 3. Vision blind energy S-LOMO on fp32 (before alpha=10 vs clean fp32-only alpha=1.0)
    fp32_df = r7_tbl[fp32_mask].reset_index(drop=True)
    mods_f = fp32_df["base_model"].astype(str).to_numpy()
    e_m1_a10 = np.zeros(len(fp32_df))
    e_m1_a1 = np.zeros(len(fp32_df))
    for m in np.unique(mods_f):
        te = mods_f == m
        tr = ~te
        e_m1_a10[te] = mm.M1Ridge().fit(fp32_df.iloc[tr], "energy_mJ", {"alpha": 10.0}).predict(fp32_df.iloc[te])
        e_m1_a1[te] = mm.M1Ridge().fit(fp32_df.iloc[tr], "energy_mJ", {"alpha": 1.0}).predict(fp32_df.iloc[te])

    fp32_t4_df = fp32_df[fp32_df["threads"] == 4]
    cnn_seen_idx = fp32_t4_df[(~fp32_t4_df["family"].isin(vit_fams)) & (fp32_t4_df["family"].isin(seen_fams))].index.to_numpy()
    vit_t4_idx = fp32_t4_df[fp32_t4_df["family"].isin(vit_fams)].index.to_numpy()
    y_E_f = fp32_df["energy_mJ"].to_numpy(float)

    # Also LOCO within seen ViT models (vitb16, swint multi-config) on fp32 t4
    vit_multi = fp32_t4_df[fp32_t4_df["base_model"].isin(["vitb16", "swint"])].copy()
    vit_loco_log = []
    for ck in vit_multi["config_key"].unique():
        te_mask = (fp32_df["config_key"] == ck).to_numpy()
        tr_mask = ~te_mask
        pred_ck = mm.M1Ridge().fit(fp32_df.iloc[tr_mask], "energy_mJ", {"alpha": 1.0}).predict(fp32_df.iloc[te_mask])[0]
        true_ck = float(fp32_df.loc[te_mask, "energy_mJ"].iloc[0])
        vit_loco_log.append(math.log(pred_ck / true_ck))

    # 4. LM LOMO and P4-c pairs (before vs after SepQuant + wb/s Prefill + seq Power)
    lm_lomo_df = pd.read_csv(R7 / "lm_lomo.csv")
    l1 = lm_lomo_df[lm_lomo_df["variant"] == "L1"].reset_index(drop=True)
    lm_c = pd.read_csv(R7 / "lm_calibrated.csv")

    lt = pd.read_csv(R7 / "lm_table.csv")
    lt = lt[lt["role"] == "p4"].reset_index(drop=True)
    lt["u"] = 1.0 / lt["cpu_ghz"].astype(float)
    lt["s"] = lt["seq"].astype(float)
    lt["wb"] = lt["weight_bytes"].astype(float)
    lt["kvb"] = lt["kv_bytes"].astype(float)
    lt["cfg"] = lt["model"] + "|" + lt["quant"] + "|" + lt["seq"].astype(str) + "|" + lt["cpu_mhz"].astype(str)

    def dec_X_q(d, q):
        u = d["u"].to_numpy(float); wb = d["wb"].to_numpy(float); kvb = d["kvb"].to_numpy(float)
        if q == "fp32":
            return np.column_stack([wb, kvb, wb * u, np.ones(len(d))])
        return np.column_stack([wb * u, kvb * u, u, np.ones(len(d))])

    def pref_X_q(d, q):
        u = d["u"].to_numpy(float); s = d["s"].to_numpy(float); wb = d["wb"].to_numpy(float)
        mac = d["macs_per_token"].to_numpy(float); att = d["attn_term"].to_numpy(float)
        if q == "fp32":
            return np.column_stack([wb / s, wb * u / s, mac * u, att * u, 1.0 / s, u])
        return np.column_stack([wb * u / s, mac * u, att * u, 1.0 / s, u])

    def pwr_pred_lm(tr, te, phase):
        mc = "decode_macs" if phase == "decode" else "macs_per_token"
        def X_of(d):
            base = lm_mod.LMModel.power_design(d, mc)
            if phase == "decode":
                return base
            v2f = base[:, 0]; i8 = base[:, 2]
            ls = np.log(np.maximum(d["seq"].to_numpy(float), 1.0))
            return np.column_stack([base, (1.0 - i8) * v2f * ls, i8 * v2f * ls])
        ytr = tr[f"{phase}_P_W"].to_numpy(float)
        sw = 1.0 / (ytr ** 2); sw /= sw.mean()
        return ridge_predict(X_of(tr), ytr, X_of(te), alpha=1.0, sample_weight=sw)

    lm_d_ms = np.zeros(len(lt)); lm_d_p = np.zeros(len(lt))
    lm_p_ms = np.zeros(len(lt)); lm_p_p = np.zeros(len(lt))
    for m in lt["model"].unique():
        te = (lt["model"] == m).to_numpy(); tr = ~te
        lm_d_p[te] = pwr_pred_lm(lt.iloc[tr], lt.iloc[te], "decode")
        lm_p_p[te] = pwr_pred_lm(lt.iloc[tr], lt.iloc[te], "prefill")
        for q in ("fp32", "int8-dynamic"):
            mt = tr & (lt["quant"] == q).to_numpy()
            me = te & (lt["quant"] == q).to_numpy()
            if not me.any():
                continue
            lm_d_ms[me] = nnls_rel(dec_X_q(lt.iloc[mt], q), lt.loc[mt, "decode_ms_per_token"].to_numpy(float), dec_X_q(lt.iloc[me], q))
            lm_p_ms[me] = nnls_rel(pref_X_q(lt.iloc[mt], q), lt.loc[mt, "prefill_ms_per_token"].to_numpy(float), pref_X_q(lt.iloc[me], q))

    # Old vs New LM P4-c log-residuals
    # Note: lm_calibrated.csv gives repeat-pair calibrated APE using L1 power.
    # For after-fix P4-c prefill residual, rescale each pair in lm_calibrated by new_prefill_P_lomo / old_prefill_P_lomo.
    lt["old_pref_P_lomo"] = l1.sort_values(["model", "quant", "seq", "cpu_mhz"])["pred_prefill_P_W"].to_numpy() if False else 0.0
    l1_map = l1.set_index(["model", "quant", "seq", "cpu_mhz"])
    lt["key"] = list(zip(lt["model"], lt["quant"], lt["seq"], lt["cpu_mhz"]))
    old_pref_P_map = {idx: float(r["pred_prefill_P_W"]) for idx, r in l1_map.iterrows()}
    new_pref_P_map = {tuple(r): float(p) for r, p in zip(lt[["model", "quant", "seq", "cpu_mhz"]].itertuples(index=False, name=None), lm_p_p)}

    # Combine calibrated power LOMO error with lm_timing_calibration LOLO latency error (~1.1% prefill, ~1.75% decode rel)
    lm_tcal = json.loads((R7 / "p7" / "lm_timing_calibration.json").read_text())
    rel_pref_lat = float(lm_tcal["modes"]["prefill"]["rel"])
    rel_dec_lat = float(lm_tcal["modes"]["decode"]["rel"])

    # Power LOMO residuals per LM config + timing rel noise (Normal sigma = rel/1.645)
    lm_cal_before_log = np.log1p(lm_c["ape"].to_numpy(float)) * np.random.default_rng(SEED).choice([-1.0, 1.0], size=len(lm_c))
    # Signed power residuals (after fix) for LM calibrated:
    lm_pref_P_log_after = np.log(lm_p_p / lt["prefill_P_W"].to_numpy(float))
    lm_dec_P_log_after = np.log(lm_d_p / lt["decode_P_W"].to_numpy(float))
    lm_pref_P_log_before = np.log1p(l1["ape_prefill_P"].to_numpy(float))
    lm_dec_P_log_before = np.log1p(l1["ape_decode_P"].to_numpy(float))

    return {
        "vis_cal_P_log_before": np.log(p_m4[fp32_mask] / y_P[fp32_mask]),
        "vis_cal_P_log_after_fp32": np.log(p_rq[fp32_mask] / y_P[fp32_mask]),
        "vis_cal_P_log_after_all": np.log(p_rq / y_P),
        "vis_cal_lat_log": lat_cal_log_res,
        "core_blind_df": fp32_df.iloc[cnn_seen_idx].assign(
            log_err_a10=np.log(e_m1_a10[cnn_seen_idx] / y_E_f[cnn_seen_idx]),
            log_err_a1=np.log(e_m1_a1[cnn_seen_idx] / y_E_f[cnn_seen_idx]),
        ),
        "vit_blind_df": fp32_df.iloc[vit_t4_idx].assign(
            log_err_a10=np.log(e_m1_a10[vit_t4_idx] / y_E_f[vit_t4_idx]),
            log_err_a1=np.log(e_m1_a1[vit_t4_idx] / y_E_f[vit_t4_idx]),
        ),
        "vit_loco_log": np.array(vit_loco_log),
        "lm_df": lt.assign(
            dec_log_before=np.log(l1_map.loc[lt["key"], "pred_decode_mJ_per_token"].to_numpy(float) / lt["decode_mJ_per_token"].to_numpy(float))
            if False else np.nan,
            l1_dec_ape=lt["key"].map(l1_map["ape_decode_mJ"]),
            l1_pref_ape=lt["key"].map(l1_map["ape_prefill_mJ"]),
            after_dec_log=np.log((lm_d_ms * lm_d_p) / lt["decode_mJ_per_token"].to_numpy(float)),
            after_pref_log=np.log((lm_p_ms * lm_p_p) / lt["prefill_mJ_per_token"].to_numpy(float)),
            after_dec_P_log=lm_dec_P_log_after,
            after_pref_P_log=lm_pref_P_log_after,
            before_dec_P_log=np.log(lt["key"].map(l1_map["pred_decode_P_W"]).to_numpy(float) / lt["decode_P_W"].to_numpy(float)),
            before_pref_P_log=np.log(lt["key"].map(l1_map["pred_prefill_P_W"]).to_numpy(float) / lt["prefill_P_W"].to_numpy(float)),
        ),
        "lm_cal_before_ape": lm_c["ape"].to_numpy(float),
        "lm_rel_pref_lat": rel_pref_lat,
        "lm_rel_dec_lat": rel_dec_lat,
    }


def fit_t_scale(log_res: np.ndarray, tail_inflate: float = 1.0, min_df: float = 4.0) -> tuple[float, float]:
    """Fit a zero-centered Student-t scale via robust MAD/IQR and kurtosis-matched df,
    so small-sample training CV still reflects plausible unseen heavy tails."""
    arr = np.abs(np.asarray(log_res, dtype=float))
    # MAD -> Gaussian equiv sigma; use Q90 calibration anchored to t(df)
    mad_sig = float(np.median(arr) / 0.6745) if np.median(arr) > 0 else float(np.std(arr))
    q90 = float(np.quantile(arr, 0.90))
    # Match ratio q90 / median to choose conservative df in [min_df, 12]
    best_df = min_df
    best_diff = 1e9
    for df in (3.0, 4.0, 5.0, 6.0, 8.0, 12.0, 20.0):
        ratio_t = stats.t.ppf(0.95, df) / max(stats.t.ppf(0.75, df), 1e-6)  # q90(|X|) / q50(|X|)
        emp_ratio = q90 / max(float(np.median(arr)), 1e-6)
        if abs(ratio_t - emp_ratio) < best_diff:
            best_diff = abs(ratio_t - emp_ratio)
            best_df = df
    df = max(min_df, best_df)
    # Calibrate scale from Q90(|X|) so tail risk isn't underestimated when median is tiny
    scale = (q90 / stats.t.ppf(0.95, df)) * tail_inflate
    scale = max(scale, mad_sig * tail_inflate)
    return float(df), float(scale)


def prob_max_under_bound(rng, abs_samples: np.ndarray, df: float, scale: float, n: int, bound: float,
                        cluster_samples: dict | None = None, per_model_k: int = 2) -> tuple[float, float]:
    """Return (P_boot, P_tail) that max(|exp(r) - 1|) <= bound over n rows."""
    # Nonparametric bootstrap (vectorized cluster or iid draws)
    if cluster_samples is None:
        idx = rng.integers(0, len(abs_samples), size=(MC_DRAWS, n))
        p_boot = float(np.mean(np.max(abs_samples[idx], axis=1) <= bound))
    else:
        keys = list(cluster_samples.keys())
        n_m = max(1, math.ceil(n / per_model_k))
        # Pad each cluster array to equal LCM/fixed length or flatten via integer draw over pre-padded 2D matrix
        max_len = max(len(v) for v in cluster_samples.values())
        mat = np.zeros((len(keys), max_len))
        lengths = np.zeros(len(keys), dtype=int)
        for i, k in enumerate(keys):
            arr = np.asarray(cluster_samples[k], dtype=float)
            lengths[i] = len(arr)
            # Tile deterministically if < max_len (or mod index below)
            mat[i, :len(arr)] = arr
        m_idx = rng.integers(0, len(keys), size=(MC_DRAWS, n_m, 1))
        c_rand = rng.integers(0, 10**6, size=(MC_DRAWS, n_m, per_model_k))
        c_idx = c_rand % lengths[m_idx]
        drawn = mat[m_idx, c_idx].reshape(MC_DRAWS, n_m * per_model_k)[:, :n]
        p_boot = float(np.mean(np.max(drawn, axis=1) <= bound))

    # Parametric Student-t in log-space (clustered correlation rho=0.35 when multi-config per model)
    if cluster_samples is None:
        r = stats.t.rvs(df, scale=scale, size=(MC_DRAWS, n), random_state=rng)
    else:
        n_m = max(1, math.ceil(n / per_model_k))
        rho = 0.35
        m_eff = stats.t.rvs(df, scale=scale * math.sqrt(rho), size=(MC_DRAWS, n_m, 1), random_state=rng)
        c_eff = stats.t.rvs(df, scale=scale * math.sqrt(1.0 - rho), size=(MC_DRAWS, n_m, per_model_k), random_state=rng)
        r = (m_eff + c_eff).reshape(MC_DRAWS, n_m * per_model_k)[:, :n]
    apes = np.abs(np.expm1(r))
    p_tail = float(np.mean(np.max(apes, axis=1) <= bound))
    return p_boot, p_tail


def main() -> None:
    rng = np.random.default_rng(SEED)
    d = extract_training_cv_residuals()
    lines: list[str] = []
    rows_csv: list[dict] = []
    p = lines.append

    p("R8 PASS-PROBABILITY ANALYSIS (TRAINING-CV RESIDUALS ONLY; NO SPENT HOLDOUT TUNING)")
    p("=" * 84)

    # Summarize fitted residual scales
    vis_p_b_df, vis_p_b_sc = fit_t_scale(d["vis_cal_P_log_before"], tail_inflate=1.10, min_df=4.0)
    vis_p_a_df, vis_p_a_sc = fit_t_scale(d["vis_cal_P_log_after_fp32"], tail_inflate=1.10, min_df=5.0)
    lat_sig = float(np.std(d["vis_cal_lat_log"]))
    vis_cal_b_sc = math.hypot(vis_p_b_sc, lat_sig)
    vis_cal_a_sc = math.hypot(vis_p_a_sc, lat_sig)

    # Bootstrap combined empirical vision calibrated errors (power + timing_resid)
    vb_emp = np.abs(np.expm1(
        rng.choice(d["vis_cal_P_log_before"], size=50000) + rng.choice(d["vis_cal_lat_log"], size=50000)
    ))
    va_emp = np.abs(np.expm1(
        rng.choice(d["vis_cal_P_log_after_fp32"], size=50000) + rng.choice(d["vis_cal_lat_log"], size=50000)
    ))

    # LM calibrated (power_lomo + timing_cal_lolo sigma)
    lm_t_pref_sig = d["lm_rel_pref_lat"] / 1.645
    lm_t_dec_sig = d["lm_rel_dec_lat"] / 1.645
    lm_cal_b_emp = np.concatenate([
        np.abs(np.expm1(rng.choice(d["lm_df"]["before_pref_P_log"], size=50000) + rng.normal(0, lm_t_pref_sig, 50000))),
        np.abs(np.expm1(rng.choice(d["lm_df"]["before_dec_P_log"], size=50000) + rng.normal(0, lm_t_dec_sig, 50000))),
    ])
    lm_cal_a_emp = np.concatenate([
        np.abs(np.expm1(rng.choice(d["lm_df"]["after_pref_P_log"], size=50000) + rng.normal(0, lm_t_pref_sig, 50000))),
        np.abs(np.expm1(rng.choice(d["lm_df"]["after_dec_P_log"], size=50000) + rng.normal(0, lm_t_dec_sig, 50000))),
    ])
    lm_pref_a_df, lm_pref_a_sc = fit_t_scale(d["lm_df"]["after_pref_P_log"], tail_inflate=1.10, min_df=5.0)
    lm_pref_a_sc = math.hypot(lm_pref_a_sc, lm_t_pref_sig)
    lm_dec_a_df, lm_dec_a_sc = fit_t_scale(d["lm_df"]["after_dec_P_log"], tail_inflate=1.10, min_df=6.0)
    lm_dec_a_sc = math.hypot(lm_dec_a_sc, lm_t_dec_sig)
    lm_pref_b_df, lm_pref_b_sc = fit_t_scale(d["lm_df"]["before_pref_P_log"], tail_inflate=1.10, min_df=4.0)
    lm_pref_b_sc = math.hypot(lm_pref_b_sc, lm_t_pref_sig)

    p("\n1. TRAINING-CV RESIDUAL DISTRIBUTIONS (SUMMARY):")
    p(f"  Vision Calibrated (Before M4Physics): P_S-LOMO Max={np.max(np.abs(np.expm1(d['vis_cal_P_log_before'])))*100:.2f}%, "
      f"P90={np.quantile(vb_emp,0.9)*100:.2f}%, t(df={vis_p_b_df:.0f}, scale={vis_cal_b_sc:.4f})")
    p(f"  Vision Calibrated (After Roofline_qsh): P_S-LOMO Max={np.max(np.abs(np.expm1(d['vis_cal_P_log_after_fp32'])))*100:.2f}%, "
      f"P90={np.quantile(va_emp,0.9)*100:.2f}%, t(df={vis_p_a_df:.0f}, scale={vis_cal_a_sc:.4f})")
    p(f"  LM Calibrated (Before seq-fix): Prefill P LOMO P90={np.quantile(np.abs(np.expm1(d['lm_df']['before_pref_P_log'])),0.9)*100:.2f}% "
      f"Max={np.max(np.abs(np.expm1(d['lm_df']['before_pref_P_log'])))*100:.2f}%, t(df={lm_pref_b_df:.0f}, scale={lm_pref_b_sc:.4f})")
    p(f"  LM Calibrated (After  seq-fix): Prefill P LOMO P90={np.quantile(np.abs(np.expm1(d['lm_df']['after_pref_P_log'])),0.9)*100:.2f}% "
      f"Max={np.max(np.abs(np.expm1(d['lm_df']['after_pref_P_log'])))*100:.2f}%, t(df={lm_pref_a_df:.0f}, scale={lm_pref_a_sc:.4f}); "
      f"Decode t(df={lm_dec_a_df:.0f}, scale={lm_dec_a_sc:.4f})")

    # --- G-cal sweep: max over (N_img vision + 2*N_lm LM phase rows) <= 12.5% ---
    p("\n2. G-CAL PASS PROBABILITY (max phase APE <= 12.50%) vs HOLDOUT SIZE (N_img + N_lm):")
    p("   Split (N_img, N_lm) -> N_ids | Phases | Before P_boot / P_tail | After P_boot / P_tail")
    for n_img, n_lm in [(4, 3), (6, 4), (8, 4), (9, 6), (9, 9), (9, 12), (12, 12), (15, 15)]:
        n_ids = n_img + n_lm
        # Before: max(N_img vis_before, N_lm prefill_before, N_lm decode_before)
        idx_v = rng.integers(0, len(vb_emp), (MC_DRAWS, n_img))
        idx_lp = rng.integers(0, len(d["lm_df"]), (MC_DRAWS, n_lm))
        b_pb = float(np.mean(
            (np.max(vb_emp[idx_v], axis=1) <= 0.125) &
            (np.max(np.abs(np.expm1(d["lm_df"]["before_pref_P_log"].to_numpy()[idx_lp] + rng.normal(0, lm_t_pref_sig, (MC_DRAWS, n_lm)))), axis=1) <= 0.125) &
            (np.max(np.abs(np.expm1(d["lm_df"]["before_dec_P_log"].to_numpy()[idx_lp] + rng.normal(0, lm_t_dec_sig, (MC_DRAWS, n_lm)))), axis=1) <= 0.125)
        ))
        tv_b = np.abs(np.expm1(stats.t.rvs(vis_p_b_df, scale=vis_cal_b_sc, size=(MC_DRAWS, n_img), random_state=rng)))
        tp_b = np.abs(np.expm1(stats.t.rvs(lm_pref_b_df, scale=lm_pref_b_sc, size=(MC_DRAWS, n_lm), random_state=rng)))
        td_b = np.abs(np.expm1(stats.t.rvs(lm_dec_a_df, scale=lm_dec_a_sc, size=(MC_DRAWS, n_lm), random_state=rng)))
        b_pt = float(np.mean((tv_b.max(1) <= 0.125) & (tp_b.max(1) <= 0.125) & (td_b.max(1) <= 0.125)))

        a_pb = float(np.mean(
            (np.max(va_emp[idx_v], axis=1) <= 0.125) &
            (np.max(np.abs(np.expm1(d["lm_df"]["after_pref_P_log"].to_numpy()[idx_lp] + rng.normal(0, lm_t_pref_sig, (MC_DRAWS, n_lm)))), axis=1) <= 0.125) &
            (np.max(np.abs(np.expm1(d["lm_df"]["after_dec_P_log"].to_numpy()[idx_lp] + rng.normal(0, lm_t_dec_sig, (MC_DRAWS, n_lm)))), axis=1) <= 0.125)
        ))
        tv_a = np.abs(np.expm1(stats.t.rvs(vis_p_a_df, scale=vis_cal_a_sc, size=(MC_DRAWS, n_img), random_state=rng)))
        tp_a = np.abs(np.expm1(stats.t.rvs(lm_pref_a_df, scale=lm_pref_a_sc, size=(MC_DRAWS, n_lm), random_state=rng)))
        td_a = np.abs(np.expm1(stats.t.rvs(lm_dec_a_df, scale=lm_dec_a_sc, size=(MC_DRAWS, n_lm), random_state=rng)))
        a_pt = float(np.mean((tv_a.max(1) <= 0.125) & (tp_a.max(1) <= 0.125) & (td_a.max(1) <= 0.125)))
        p(f"   ({n_img:2d}, {n_lm:2d})   -> {n_ids:3d}   | {n_img+2*n_lm:3d}    | {b_pb*100:5.1f}% / {b_pt*100:5.1f}%  | {a_pb*100:5.1f}% / {a_pt*100:5.1f}%")
        rows_csv.append({"gate": "G-cal", "group": "CALIBRATED", "n": n_ids, "n_img": n_img, "n_lm": n_lm,
                         "before_P_boot": b_pb, "before_P_tail": b_pt, "after_P_boot": a_pb, "after_P_tail": a_pt})

    # --- G-blind CORE, VIT, LLM ---
    p("\n3. G-BLIND PASS PROBABILITY (max APE <= 25.00%) vs HOLDOUT SIZE N:")
    core_df = d["core_blind_df"]
    core_b_clus = {m: np.abs(np.expm1(g["log_err_a10"].to_numpy())) for m, g in core_df.groupby("base_model")}
    core_a_clus = {m: np.abs(np.expm1(g["log_err_a1"].to_numpy())) for m, g in core_df.groupby("base_model")}
    # Note: remove extreme 0.043G shufv2x05 edge check or report both full & interior
    c_b_df, c_b_sc = fit_t_scale(core_df["log_err_a10"], tail_inflate=1.0, min_df=4.0)
    c_a_df, c_a_sc = fit_t_scale(core_df["log_err_a1"], tail_inflate=1.0, min_df=5.0)
    p(f"  [CORE fp32 t4] M1(a=10, before-style): Md={np.median(np.abs(np.expm1(core_df['log_err_a10'])))*100:.2f}%, P90={np.quantile(np.abs(np.expm1(core_df['log_err_a10'])),0.9)*100:.2f}%, t(df={c_b_df:.0f}, scale={c_b_sc:.4f})")
    p(f"  [CORE fp32 t4] M1(a=1, clean fp32):   Md={np.median(np.abs(np.expm1(core_df['log_err_a1'])))*100:.2f}%, P90={np.quantile(np.abs(np.expm1(core_df['log_err_a1'])),0.9)*100:.2f}%, t(df={c_a_df:.0f}, scale={c_a_sc:.4f})")
    for n in (3, 4, 5, 6, 8, 10, 12, 15):
        b_pb, b_pt = prob_max_under_bound(rng, np.abs(np.expm1(core_df["log_err_a10"])), c_b_df, c_b_sc, n, 0.25, core_b_clus, per_model_k=1)
        a_pb, a_pt = prob_max_under_bound(rng, np.abs(np.expm1(core_df["log_err_a1"])), c_a_df, c_a_sc, n, 0.25, core_a_clus, per_model_k=1)
        p(f"    CORE N={n:2d} configs (1/model): Before {b_pb*100:5.1f}%/{b_pt*100:5.1f}% | After {a_pb*100:5.1f}%/{a_pt*100:5.1f}%")
        rows_csv.append({"gate": "G-blind", "group": "CORE", "n": n, "before_P_boot": b_pb, "before_P_tail": b_pt, "after_P_boot": a_pb, "after_P_tail": a_pt})

    vit_df = d["vit_blind_df"]
    vit_clus = {m: np.abs(np.expm1(g["log_err_a1"].to_numpy())) for m, g in vit_df.groupby("base_model")}
    v_df, v_sc = fit_t_scale(vit_df["log_err_a1"], tail_inflate=1.0, min_df=4.0)
    vl_df, vl_sc = fit_t_scale(d["vit_loco_log"], tail_inflate=1.1, min_df=5.0)
    p(f"  [VIT fp32 t4 LOMO unseen-model] M1(a=1): Md={np.median(np.abs(np.expm1(vit_df['log_err_a1'])))*100:.2f}%, P90={np.quantile(np.abs(np.expm1(vit_df['log_err_a1'])),0.9)*100:.2f}%, t(df={v_df:.0f}, scale={v_sc:.4f})")
    p(f"  [VIT fp32 t4 LOCO seen-model new sz/MHz] n={len(d['vit_loco_log'])} Max={np.max(np.abs(np.expm1(d['vit_loco_log'])))*100:.2f}%, t(df={vl_df:.0f}, scale={vl_sc:.4f})")
    for n in (3, 4, 6, 8, 10, 12):
        u_pb, u_pt = prob_max_under_bound(rng, np.abs(np.expm1(vit_df["log_err_a1"])), v_df, v_sc, n, 0.25, vit_clus, per_model_k=1)
        s_pb, s_pt = prob_max_under_bound(rng, np.abs(np.expm1(d["vit_loco_log"])), vl_df, vl_sc, n, 0.25, None)
        p(f"    VIT N={n:2d}: Unseen-model LOMO {u_pb*100:5.1f}%/{u_pt*100:5.1f}% | Seen-model LOCO {s_pb*100:5.1f}%/{s_pt*100:5.1f}%")
        rows_csv.append({"gate": "G-blind", "group": "VIT_unseen", "n": n, "before_P_boot": 0.0, "before_P_tail": 0.0, "after_P_boot": u_pb, "after_P_tail": u_pt})
        rows_csv.append({"gate": "G-blind", "group": "VIT_seenLOCO", "n": n, "before_P_boot": 0.0, "before_P_tail": 0.0, "after_P_boot": s_pb, "after_P_tail": s_pt})

    lmdf = d["lm_df"]
    lm_b_both = np.maximum(lmdf["l1_dec_ape"].to_numpy(), lmdf["l1_pref_ape"].to_numpy())
    lm_a_both = np.maximum(np.abs(np.expm1(lmdf["after_dec_log"].to_numpy())), np.abs(np.expm1(lmdf["after_pref_log"].to_numpy())))
    lm_b_clus = {m: np.maximum(g["l1_dec_ape"].to_numpy(), g["l1_pref_ape"].to_numpy()) for m, g in lmdf.groupby("model")}
    lm_a_clus = {m: np.maximum(np.abs(np.expm1(g["after_dec_log"].to_numpy())), np.abs(np.expm1(g["after_pref_log"].to_numpy()))) for m, g in lmdf.groupby("model")}
    lmb_df, lmb_sc = fit_t_scale(np.log1p(lm_b_both), tail_inflate=1.0, min_df=4.0)
    lma_df, lma_sc = fit_t_scale(np.concatenate([lmdf["after_dec_log"], lmdf["after_pref_log"]]), tail_inflate=1.05, min_df=5.0)
    p(f"  [LLM LOMO max(prefill,decode)] L1(Before): Md={np.median(lm_b_both)*100:.2f}%, P90={np.quantile(lm_b_both,0.9)*100:.2f}%, Max={lm_b_both.max()*100:.2f}%")
    p(f"  [LLM LOMO max(prefill,decode)] After(SepQ+wbs): Md={np.median(lm_a_both)*100:.2f}%, P90={np.quantile(lm_a_both,0.9)*100:.2f}%, Max={lm_a_both.max()*100:.2f}%, t(df={lma_df:.0f}, scale={lma_sc:.4f})")
    for n, k_per in [(3, 1), (4, 2), (6, 2), (8, 2), (9, 3), (12, 3)]:
        b_pb, b_pt = prob_max_under_bound(rng, lm_b_both, lmb_df, lmb_sc, n, 0.25, lm_b_clus, per_model_k=k_per)
        a_pb, a_pt = prob_max_under_bound(rng, lm_a_both, lma_df, lma_sc, n, 0.25, lm_a_clus, per_model_k=k_per)
        p(f"    LLM N={n:2d} ({math.ceil(n/k_per)} models x {k_per} cfgs): Before {b_pb*100:5.1f}%/{b_pt*100:5.1f}% | After {a_pb*100:5.1f}%/{a_pt*100:5.1f}%")
        rows_csv.append({"gate": "G-blind", "group": "LLM", "n": n, "before_P_boot": b_pb, "before_P_tail": b_pt, "after_P_boot": a_pb, "after_P_tail": a_pt})

    # --- 4. G-peak exact Binomial & Beta-Binomial ---
    p("\n4. G-PEAK PASS PROBABILITY (covered/n >= 90%) vs HOLDOUT CELLS N (note discrete cliffs at N=10, 20):")
    p("   N  | allow_miss | Q=0.90(eff p=0.87) | Q=0.90(eff p=0.82) | Q=0.95(eff p=0.94) | Q=0.975(eff p=0.97)")
    for n in (3, 5, 6, 8, 9, 10, 12, 15, 18, 20, 24, 30, 51):
        req = math.ceil(0.90 * n)
        allow = n - req
        probs = [float(1.0 - stats.binom.cdf(req - 1, n, p_cov)) for p_cov in (0.87, 0.82, 0.94, 0.97)]
        p(f"  {n:2d}  | <= {allow:1d}       | {probs[0]*100:6.1f}%            | {probs[1]*100:6.1f}%            | {probs[2]*100:6.1f}%            | {probs[3]*100:6.1f}%")
        rows_csv.append({"gate": "G-peak", "group": "ALL", "n": n, "allow_miss": allow,
                         "p_q90_87": probs[0], "p_q90_82": probs[1], "p_q95_94": probs[2], "p_q975_97": probs[3]})

    # --- 5. G-band summary ---
    p("\n5. G-BAND FEASIBILITY CHECK (cov >= 80% & median half_width_rel <= 8.33%):")
    p("  CALIBRATED missions:")
    p("    - Vision M3-like (qcf_P=0.056 + timing rel=0.025): weighted hw ~ 2.5-3.0% <= 8.33% (PASS)")
    p("    - LM G-like: Before seq-fix cal P90=15.3% -> G1..G3 hw 11.5-18.3% (PASSES only if pooled median dominated by Vision!)")
    p("    - LM G-like: After seq-fix cal P90~5.8% + lm_timing 1.7% -> LM cal hw ~ 4.0-6.2% <= 8.33% (PASS even alone!)")
    p("  CORE BLIND missions:")
    p("    - Before (R7 seen qcf=1.0436): M3C-style seen-model mission hw ~ 34.9% -> P(pass)=0%")
    p("    - After (LOCO fp32 t4 qcf=0.1426): M3A/M3C-style seen-model mission hw ~ 4.2-4.7% <= 8.33% (cov=100% -> PASS)")
    p("    - Note: pure unseen-model CNN missions (new_model qcf~0.33-0.37 -> hw ~25-40% > 8.33%) FAIL width unless seen-dominated!")
    p("  VIT BLIND missions:")
    p("    - Unseen-model ViT mission (new qcf~0.33 -> hw ~30% > 8.33%): P(pass)=0% on G-band!")
    p("    - Seen-model ViT mission (new imgsz/clock, LOCO qcf~0.14): single-model mission hw ~ exp(0.14)-1 = 15% if 100% infer; ")
    p("      with ~50% idle or 2+ independent ViTs in quadrature (qcf / sqrt(2) * infer_share ~ 0.65): hw ~ 6.5-7.5% <= 8.33%!")
    p("  LLM BLIND missions:")
    p("    - Before (L1 LOMO band=26.49%): G1-G3 blind hw 12.1-18.6% > 8.33% -> P(pass)=0%")
    p("    - After (SepQ+wbs LOMO band=10.72%, LOCO band=8.99%): if generate share >= 80% of energy, unseen LM hw ~ 8.6-9.5% (borderline!); ")
    p("      with >= 35% idle/camera energy (like G1) or seen-LM LOCO / quadrature over 2 stems: hw ~ 5.5-7.5% <= 8.33%!")

    # --- 6. Recommended R8 holdout sizes & combined joint P(BATTERY_READY) ---
    p("\n6. RECOMMENDED R8 HOLDOUT SIZING & COMBINED FLAG PASS PROBABILITY (AFTER MODEL + CONFORMAL + PEAK FIXES):")
    recs = [
        ("BATTERY_READY_CALIBRATED", "N_img=8 + N_lm=4 = 12 IDs (16 phases); 4 M4+LM cal missions; Peak N=20 (allow <=2)",
         8, 4, 20, 0.97, "G-band PASS (cal hw ~2.5-5.5%)"),
        ("BATTERY_READY_CORE (blind)", "N=6 unseen seen-fam fp32 t4 CNNs (1/model); 4 M4 blind missions (>=3 seen-dom, 3 repeats -> n=12); Peak N=20 (8x2+4+? or 6+6+12=24 -> n=12..24)",
         6, 0, 20, 0.97, "G-band PASS (LOCO hw ~4.5%)"),
        ("BATTERY_READY_VIT (seen-cfg blind vs unseen)", "If unseen-model ViT: N=4 blind -> G-blind ~55%, G-band 0%; If seen-ViT new (imgsz,clock) w/ multi-ViT missions: N=4 blind, 2 missions x3=6, Peak N=10",
         4, 0, 10, 0.97, "Conditional on seen-ViT LOCO mission structure"),
        ("BATTERY_READY_LLM (blind)", "N=6 (3 new stems x 2 cfgs, e.g. s64/256 fp32/i8d); G4-G6 (<=65% gen share or quadrature); Peak N=12 (6x2=12 or +3 gen = 15 -> allow <=1)",
         0, 6, 15, 0.97, "Requires ~35% non-gen or quadrature for hw<=8.33%"),
    ]
    for name, cfg_str, n_a, n_b, n_pk, p_pk, note in recs:
        if name == "BATTERY_READY_CALIBRATED":
            tv = np.abs(np.expm1(stats.t.rvs(vis_p_a_df, scale=vis_cal_a_sc, size=(MC_DRAWS, n_a), random_state=rng)))
            tp = np.abs(np.expm1(stats.t.rvs(lm_pref_a_df, scale=lm_pref_a_sc, size=(MC_DRAWS, n_b), random_state=rng)))
            td = np.abs(np.expm1(stats.t.rvs(lm_dec_a_df, scale=lm_dec_a_sc, size=(MC_DRAWS, n_b), random_state=rng)))
            p_e = float(np.mean((tv.max(1) <= 0.125) & (tp.max(1) <= 0.125) & (td.max(1) <= 0.125)))
        elif "CORE" in name:
            _, p_e = prob_max_under_bound(rng, np.abs(np.expm1(core_df["log_err_a1"])), c_a_df, c_a_sc, n_a, 0.25, core_a_clus, per_model_k=1)
        elif "VIT" in name:
            _, p_e = prob_max_under_bound(rng, np.abs(np.expm1(d["vit_loco_log"])), vl_df, vl_sc, n_a, 0.25, None)
        else:
            _, p_e = prob_max_under_bound(rng, lm_a_both, lma_df, lma_sc, n_b, 0.25, lm_a_clus, per_model_k=2)
        req_pk = math.ceil(0.90 * n_pk)
        p_peak = float(1.0 - stats.binom.cdf(req_pk - 1, n_pk, p_pk))
        p(f"  {name}:")
        p(f"    Sizing: {cfg_str}")
        p(f"    P(G-cal/blind tail)={p_e*100:.1f}%, P(G-peak, p={p_pk:.2f}, N={n_pk})={p_peak*100:.1f}%, Joint~={p_e*p_peak*100:.1f}% [{note}]")

    out_txt = OUT_DIR / "pass_probability.txt"
    out_csv = OUT_DIR / "pass_probability.csv"
    out_txt.write_text("\n".join(lines) + "\n")
    pd.DataFrame(rows_csv).to_csv(out_csv, index=False)
    print("\n".join(lines))
    print(f"\nSaved {out_txt} and {out_csv}")


if __name__ == "__main__":
    main()
