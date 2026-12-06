#!/usr/bin/env python3
"""Quantitative provenance audit for R8 Revision Round 2 (reads nested_cv outputs directly).

Audits:
  1. Variant inventory + nested CV summary imported from nested_cv_summary.json
  2. Projected peak envelope cost (PEAK_Q 0.90 -> 0.975, MIN_FAMILY_CELLS 5 -> 15)
     with exact exploratory log-dispersion computed directly from lockbox6_peaks.csv
     and lmhold_peaks.csv (zero hardcoded constants for dispersion results)
  3. Long missions & soak / long-idle audit (reads inferred duty directly from CSVs)
  4. Disjoint LM inventory & complete 10 Core + 10 ViT Holdout-2 manifest + fallbacks
  5. Hardware peak headroom arithmetic from R7 holdout peak CSVs

Outputs (in docs/review/r8-evidence/):
  - rev1_audit.txt
  - rev1_peak_cost.csv
  - rev1_soak_check.csv
  - rev1_lm_inventory.csv
  - rev1_block1a_fill.csv
  - rev1_holdout2_vision.csv
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EVID = Path(__file__).resolve().parent
ROOT = EVID.parents[2]
sys.path.insert(0, str(ROOT / "analytics"))
sys.path.insert(0, str(EVID))

import lm as lm_mod  # noqa: E402
import mode_a_models  # noqa: E402
import nested_cv  # noqa: E402

# Verbatim frozen peak_model_r7.csv table verified against reports/r7/frozen/peak_model_r7.csv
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
    """Compute MIN_FAMILY_CELLS 5->15 cost and projected PEAK_Q 0.90->0.975 uplift (recomputed at T0.1)."""
    pm_csv = pd.read_csv(ROOT / "analytics/reports/r7/peak_model.csv")

    # Compute LMhold empirical log-std directly from lmhold_peaks.csv + lmhold_peak_predictions.csv
    lh_pk = pd.read_csv(ROOT / "analytics/reports/r7/rerun/lmhold_peaks.csv")
    lh_pr = pd.read_csv(ROOT / "analytics/reports/r7/frozen_llm/lmhold_peak_predictions.csv")
    m_lh = lh_pk[lh_pk["request"] == "spec"].merge(
        lh_pr[(lh_pr["request"] == "spec") & (lh_pr["phase"] == "prefill")],
        on=["holdout", "id", "request", "tier", "role"],
        suffixes=("_pk", "_pr"),
    )
    r_lh_pref = m_lh["meas_peak_W"] / m_lh["pred_mean_W"]
    sig_lh_pref = float(np.log(r_lh_pref).std(ddof=1))

    # Compute L6 empirical r_obs log-std directly from lockbox6_peaks.csv + lockbox6_energy.csv family map
    l6_pk = pd.read_csv(ROOT / "analytics/reports/r7/rerun/lockbox6_peaks.csv")
    l6_en = pd.read_csv(ROOT / "analytics/reports/r7/rerun/lockbox6_energy.csv")
    fam_map = dict(zip(l6_en["id"], l6_en["family"]))
    r7_df = pd.DataFrame(PEAK_MODEL_R7_VERBATIM, columns=["family", "kind", "r_p99_10ms", "r_max_1ms", "n_cells"])
    pooled_map = {r.kind: r.r_max_1ms for r in r7_df[r7_df["family"] == "*"].itertuples()}
    fam_inf_map = {r.family: r.r_max_1ms for r in r7_df[(r7_df["kind"] == "infer") & (r7_df["family"] != "*")].itertuples()}

    sub_l6 = l6_pk[(l6_pk["request"] == "spec") & (~l6_pk["cell_id"].str.contains("int8"))].copy()
    sub_l6["r_model"] = sub_l6["id"].map(fam_map).map(lambda f: fam_inf_map.get(f, pooled_map["infer"]))
    sub_l6["r_obs"] = sub_l6["meas_peak_W"] / (sub_l6["pred_peak_W"] / sub_l6["r_model"])
    sig_l6_spec = float(np.log(sub_l6["r_obs"]).std(ddof=1))

    # Lognormal projection: PEAK_Q 0.90 (z=1.28155) -> 0.975 (z=1.95996)
    # Assumed baseline dispersion sigma_r = 0.08 vs L6 non-int8 spec empirical log-std
    sig_assumed = 0.08
    dz = 1.959963984540054 - 1.2815515655446004
    z_ratio_norm = math.exp(dz * sig_assumed) - 1.0
    z_ratio_l6 = math.exp(dz * sig_l6_spec) - 1.0

    pm_map = {(r.family, r.kind): (float(r.r_max_1ms), int(r.n_cells)) for r in pm_csv.itertuples()}
    pm_pooled = {r.kind: float(r.r_max_1ms) for r in pm_csv[pm_csv["family"] == "*"].itertuples()}

    rows = []
    for r in r7_df.itertuples():
        pooled_r = pooled_map[r.kind]
        eff_r7_min5 = max(r.r_max_1ms, pooled_r) if r.n_cells < 5 and r.family != "*" else r.r_max_1ms
        eff_r8_min15 = max(r.r_max_1ms, pooled_r) if r.n_cells < 15 and r.family != "*" else r.r_max_1ms
        min_cell_rise_pct = (eff_r8_min15 / eff_r7_min5 - 1.0) * 100.0

        proj_q975_sig08 = eff_r8_min15 * (1.0 + z_ratio_norm)
        proj_q975_sigl6 = eff_r8_min15 * (1.0 + z_ratio_l6)
        total_rise_sig08 = (proj_q975_sig08 / eff_r7_min5 - 1.0) * 100.0
        total_rise_sigl6 = (proj_q975_sigl6 / eff_r7_min5 - 1.0) * 100.0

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
            "proj_q975_min15_sigl6": round(proj_q975_sigl6, 4),
            "total_rise_sigl6_pct": round(total_rise_sigl6, 2),
            "peak_model_csv_n": pm_tup[1],
            "peak_model_csv_r": round(pm_r7_eff, 4) if not math.isnan(pm_r7_eff) else float("nan"),
            "peak_model_csv_min15": round(pm_min15, 4) if not math.isnan(pm_min15) else float("nan"),
        })

    out_df = pd.DataFrame(rows)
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
        "l6_spec_fp32_n": len(sub_l6),
        "l6_spec_fp32_r_obs_log_std": sig_l6_spec,
        "sig_r_assumed": sig_assumed,
        "z_shift_sig08_pct": z_ratio_norm * 100.0,
        "z_shift_sig_l6_pct": z_ratio_l6 * 100.0,
        "weighted_mean_infer_min15_pct": w_mean_min15_only,
        "weighted_mean_infer_total_sig08_pct": w_mean_rise_sig08,
    }
    return out_df, summary


def soak_long_idle_audit() -> tuple[pd.DataFrame, dict]:
    """Audit post-fix missions R5/R6/R7 + M3B burst drift + LOMO long-idle CV."""
    recs = []
    mission_meta = {
        "P1": (490.0, 200), "P2": (240.0, 300), "P3": (150.0, 100),
        "Q1": (510.0, 200), "Q2": (300.0, 200), "Q3": (315.0, 80),
        "M3A": (510.0, 200), "M3B": (2082.0, 720), "M3C": (381.0, 370),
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
            recs.append({
                "round": tag,
                "mission": m,
                "cell_id": cid,
                "dur_s_approx": mission_meta.get(m, (float("nan"), 0))[0],
                "tot_truth_J": tot_t,
                "tot_pred_J": tot_p,
                "tot_signed_err_pct": (tot_p - tot_t) / tot_t * 100.0,
                "tot_ape_pct": abs(tot_p - tot_t) / tot_t * 100.0,
                "idle_share_pct": float(idl["truth_J"].sum() / tot_t) * 100.0 if len(idl) else 0.0,
                "infer_share_pct": float(inf["truth_J"].sum() / tot_t) * 100.0,
                "idle_err_pct": (idl["pred_J"].sum() - idl["truth_J"].sum()) / idl["truth_J"].sum() * 100.0 if len(idl) else float("nan"),
                "inf_err_pct": (inf["pred_J"].sum() - inf["truth_J"].sum()) / inf["truth_J"].sum() * 100.0 if len(inf) else float("nan"),
            })
    mdf = pd.DataFrame(recs)

    m3_ps = pd.read_csv(ROOT / "analytics/reports/r7/rerun/mission3_phase_scores.csv")
    m3b_inf = m3_ps[(m3_ps["request"] == "spec") & (m3_ps["mission"] == "M3B") & (m3_ps["kind"] == "infer")]
    swint_b = m3b_inf[m3b_inf["model"] == "swint"].groupby("i")[["truth_J", "pred_J"]].mean().sort_index()
    vit_b = m3b_inf[m3b_inf["model"] == "vitb16"].groupby("i")[["truth_J", "pred_J"]].mean().sort_index()
    swint_drift_pct = (swint_b["truth_J"].iloc[-1] / swint_b["truth_J"].iloc[0] - 1.0) * 100.0
    vit_drift_pct = (vit_b["truth_J"].iloc[-1] / vit_b["truth_J"].iloc[0] - 1.0) * 100.0

    post = mdf[mdf["round"].isin(["r6", "r7_rerun"])].copy()
    by_m = post.groupby("mission")[["dur_s_approx", "tot_signed_err_pct", "tot_ape_pct", "idle_err_pct", "inf_err_pct", "infer_share_pct", "idle_share_pct"]].mean().reset_index()

    lomo_errs_before, lomo_errs_after = [], []
    for hold in list(by_m["mission"]):
        tr = post[post["mission"] != hold]
        te = post[post["mission"] == hold]
        idle_ratio = float(np.mean(1.0 / (1.0 + tr["idle_err_pct"] / 100.0)))
        for _, r in te.iterrows():
            raw_err = abs(r["tot_pred_J"] - r["tot_truth_J"]) / r["tot_truth_J"] * 100.0
            w_idl = r["idle_share_pct"] / 100.0
            adj_pred = r["tot_pred_J"] * (1.0 - w_idl + w_idl * idle_ratio)
            adj_err = abs(adj_pred - r["tot_truth_J"]) / r["tot_truth_J"] * 100.0
            lomo_errs_before.append(raw_err)
            lomo_errs_after.append(adj_err)

    # Exact v2 continuous 30-min soak uplift midpoint from analytics/reports/eda.md:316-317 (+6.22%, +5.22%)
    v2_soak_raw = 0.5 * (1.0622 + 1.0522)
    m3b_truth = float(mdf[mdf["mission"] == "M3B"]["tot_truth_J"].mean())
    m3b_pred_no_soak = float(mdf[mdf["mission"] == "M3B"]["tot_pred_J"].mean())
    duty_m3b_infer = float(mdf[mdf["mission"] == "M3B"]["infer_share_pct"].mean() / 100.0)
    m3b_pred_naive_global = m3b_pred_no_soak * v2_soak_raw
    m3b_pred_duty_soak = m3b_pred_no_soak * (1.0 + (v2_soak_raw - 1.0) * duty_m3b_infer)

    summary = {
        "swint_burst1_to_10_drift_pct": float(swint_drift_pct),
        "vitb16_burst1_to_6_drift_pct": float(vit_drift_pct),
        "post_fix_lomo_mission_mdape_before": float(np.median(lomo_errs_before)),
        "post_fix_lomo_mission_mdape_after_idle": float(np.median(lomo_errs_after)),
        "post_fix_lomo_mission_max_before": float(np.max(lomo_errs_before)),
        "post_fix_lomo_mission_max_after_idle": float(np.max(lomo_errs_after)),
        "m3b_truth_J": m3b_truth,
        "m3b_infer_duty": duty_m3b_infer,
        "v2_soak_raw_factor": v2_soak_raw,
        "m3b_no_soak_err_pct": (m3b_pred_no_soak - m3b_truth) / m3b_truth * 100.0,
        "m3b_naive_v2_soak_err_pct": (m3b_pred_naive_global - m3b_truth) / m3b_truth * 100.0,
        "m3b_duty_weighted_err_pct": (m3b_pred_duty_soak - m3b_truth) / m3b_truth * 100.0,
    }
    return by_m, summary


PROPOSED_LM_TRAIN_NEW = {
    "qwen3-0.25b": {
        "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
        "hidden_size": 640, "intermediate_size": 2048, "num_hidden_layers": 20,
        "num_attention_heads": 10, "num_key_value_heads": 5, "head_dim": 128,
        "vocab_size": 151936, "tie_word_embeddings": True,
    },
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

# Exact named S3 Holdout-2 Vision configurations (10 Core + 10 ViT) + concrete Pi-verified fallbacks
HOLDOUT2_VISION = [
    # 10 Core (all fp32, mix of 6 unseen architectures/variants + 4 seen-model new (imgsz, cpu_mhz))
    ("C01", "core", "resnet152",     224, 2400, "fp32", "unseen_model", "resnet101",  224, 1500, "fp32", "torchvision:resnet152"),
    ("C02", "core", "wresnet101",    224, 2000, "fp32", "unseen_model", "wresnet50",  224, 1500, "fp32", "torchvision:wide_resnet101_2"),
    ("C03", "core", "resnext101x64", 224, 2000, "fp32", "unseen_model", "resnext101", 224, 1500, "fp32", "torchvision:resnext101_64x4d"),
    ("C04", "core", "mnasnet13",     224, 2400, "fp32", "unseen_model", "mnasnet10",  224, 1500, "fp32", "torchvision:mnasnet1_3"),
    ("C05", "core", "vgg19",         224, 2000, "fp32", "unseen_model", "vgg13",      224, 2000, "fp32", "torchvision:vgg19"),
    ("C06", "core", "yolo11n-seg",   640, 2400, "fp32", "unseen_model", "yolov8m",    512, 2000, "fp32", "yolo11n-seg.pt"),
    ("C07", "core", "effb3",         300, 2400, "fp32", "seen_config",  "effb2",      320, 2400, "fp32", "torchvision:efficientnet_b3"),
    ("C08", "core", "regnety16",     224, 1500, "fp32", "seen_config",  "regnetx400", 288, 2400, "fp32", "torchvision:regnet_y_1_6gf"),
    ("C09", "core", "convnexts",     224, 1500, "fp32", "seen_config",  "convnextt",  288, 2000, "fp32", "torchvision:convnext_small"),
    ("C10", "core", "yolo12s",       512, 1500, "fp32", "seen_config",  "yolo11s",    512, 2400, "fp32", "yolo12s.pt"),
    # 10 ViT (all fp32: 5 unseen-model configs on swinv2b & vitl16 + 5 seen-model new (imgsz, cpu_mhz))
    ("T01", "vit",  "swinv2b",       224, 2400, "fp32", "unseen_model", "swinb",      224, 2400, "fp32", "torchvision:swin_v2_b"),
    ("T02", "vit",  "swinv2b",       224, 1500, "fp32", "unseen_model", "swinb",      224, 2000, "fp32", "torchvision:swin_v2_b"),
    ("T03", "vit",  "swinv2b",       256, 2000, "fp32", "unseen_model", "swinb",      256, 2000, "fp32", "torchvision:swin_v2_b"),
    ("T04", "vit",  "vitl16",        224, 2400, "fp32", "unseen_model", "vitl32",     224, 1500, "fp32", "torchvision:vit_l_16"),
    ("T05", "vit",  "vitl16",        224, 1500, "fp32", "unseen_model", "vitl32",     224, 2000, "fp32", "torchvision:vit_l_16"),
    ("T06", "vit",  "swinv2s",       224, 2400, "fp32", "seen_config",  "swins",      256, 2400, "fp32", "torchvision:swin_v2_s"),
    ("T07", "vit",  "swinv2s",       256, 2000, "fp32", "seen_config",  "swins",      256, 1500, "fp32", "torchvision:swin_v2_s"),
    ("T08", "vit",  "swinv2t",       224, 2400, "fp32", "seen_config",  "swint",      256, 2400, "fp32", "torchvision:swin_v2_t"),
    ("T09", "vit",  "maxvitt",       256, 2000, "fp32", "seen_config",  "maxvitt",    320, 2400, "fp32", "torchvision:maxvit_t"),
    ("T10", "vit",  "vitb16",        320, 1500, "fp32", "seen_config",  "vitb32",     320, 2400, "fp32", "torchvision:vit_b_16"),
]


def lm_block1a_and_holdout2_audit() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Verify exact LM disjointness, Block 1a fill matrix, and Holdout-2 Vision 10+10 disjointness."""
    r7_train = {"smollm2-135m", "smollm2-360m", "qwen2.5-0.5b", "tinyllama-1.1b", "gemma-3-270m"}
    r7_spent = {"danube3-500m", "llama-160m", "qwen3-0.6b", "gemma-3-1b"}

    all_rows, sigs_seen = [], set()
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

    mac = pd.read_csv(ROOT / "analytics/reports/r7/mode_a_configs_r7.csv")
    l5 = pd.read_csv(ROOT / "analytics/reports/r6/lockbox5_mode_a.csv")
    l6 = pd.read_csv(ROOT / "analytics/reports/r7/rerun/lockbox6_energy.csv")
    have_train = set(zip(mac["base_model"], mac["imgsz"], mac["cpu_mhz"], mac["quant"]))

    cand_block1a = [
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
        ("maxvitt", 288, 1500, "fp32", 2, "Absorbed L18 maxvitt@288@2000 + 1500/2400 -> MaxViT peak n_cells >= 15"),
        ("maxvitt", 288, 2400, "fp32", 2, "Complete maxvitt@288 fp32 + raise MaxViT peak n_cells >= 15"),
        ("maxvitt", 224, 2400, "int8-dynamic", 2, "MaxViT int8d coverage"),
        ("maxvitt", 224, 1500, "int8-dynamic", 2, "MaxViT int8d low clock"),
        ("convnextt", 320, 1500, "fp32", 2, "Complete convnextt@320 & raise convnext peak n_cells 12->18"),
        ("convnexts", 224, 2000, "fp32", 2, "Complete convnexts clock curve & convnext peak n_cells"),
        ("regnetx400", 224, 2000, "fp32", 2, "Complete regnetx400 middle clock & raise regnet peak n_cells >= 15"),
        ("regnety800", 224, 2000, "fp32", 2, "Raise regnet peak n_cells >= 15"),
        ("regnety800", 224, 2400, "fp32", 2, "Raise regnet peak n_cells >= 15"),
        ("googlenet", 224, 2400, "fp32", 2, "Raise googlenet peak n_cells 13->15+ (if needed)"),
        ("squeezenet11", 224, 2000, "fp32", 2, "Raise squeezenet peak n_cells 6->10+"),
        ("squeezenet11", 224, 2400, "fp32", 2, "Raise squeezenet clock sweep"),
    ]
    b1_rows = [
        {"model": m, "imgsz": s, "cpu_mhz": clk, "quant": q, "repeats": rep,
         "already_in_r7": (m, s, clk, q) in have_train, "purpose": why}
        for m, s, clk, q, rep, why in cand_block1a
    ]

    # Build full union of training + absorbed R7 holdouts (L5, L6) + Block 1a fill for disjointness assert
    used = set(have_train)
    for _, r in l5.drop_duplicates(["model", "imgsz"]).iterrows():
        clk = int(str(r["config_key"]).split("|")[6])
        used.add((str(r["model"]), int(r["imgsz"]), clk, "fp32"))
    for _, r in l6.iterrows():
        used.add((str(r["model"]), int(r["imgsz"]), int(r["cpu_mhz"]), str(r["quant"])))
    for m, s, clk, q, _, _ in cand_block1a:
        used.add((m, s, clk, q))

    h2_rows = []
    seen_primary = set()
    for cid, grp, m, s, clk, q, reg, fm, fs, fclk, fq, pi_id in HOLDOUT2_VISION:
        assert (m, s, clk, q) not in used, f"Holdout-2 collision with train/absorbed/Block1a: {cid} {(m, s, clk, q)}"
        assert (fm, fs, fclk, fq) not in used, f"Holdout-2 fallback collision: {cid} {(fm, fs, fclk, fq)}"
        assert (m, s, clk, q) not in seen_primary, f"Duplicate primary Holdout-2 config: {cid}"
        seen_primary.add((m, s, clk, q))
        h2_rows.append({
            "id": cid, "group": grp, "model": m, "imgsz": s, "cpu_mhz": clk, "quant": q,
            "repeats": 2, "regime": reg, "pi_artifact": pi_id,
            "fallback_model": fm, "fallback_imgsz": fs, "fallback_mhz": fclk, "fallback_quant": fq,
            "disjoint_verified": True,
        })

    return pd.DataFrame(all_rows), pd.DataFrame(b1_rows), pd.DataFrame(h2_rows)


def item7_audit() -> dict:
    """Compute exact peak envelope multipliers and electrical current bounds from R7 holdout CSVs."""
    lh_pk = pd.read_csv(ROOT / "analytics/reports/r7/rerun/lmhold_peaks.csv")
    l6_pk = pd.read_csv(ROOT / "analytics/reports/r7/rerun/lockbox6_peaks.csv")
    lh_spec = lh_pk[lh_pk["request"] == "spec"].copy()
    l6_spec = l6_pk[l6_pk["request"] == "spec"].copy()
    lh_spec["r_meas_predpk"] = lh_spec["meas_peak_W"] / lh_spec["pred_peak_W"]
    l6_spec["r_meas_predpk"] = l6_spec["meas_peak_W"] / l6_spec["pred_peak_W"]

    h07_max = float(lh_spec["meas_peak_W"].max())
    h07_pred = float(lh_spec.loc[lh_spec["meas_peak_W"].idxmax(), "pred_peak_W"])

    lh_pr = pd.read_csv(ROOT / "analytics/reports/r7/frozen_llm/lmhold_peak_predictions.csv")
    m_lh = lh_spec.merge(lh_pr[(lh_pr["request"] == "spec") & (lh_pr["phase"] == "prefill")],
                         on=["holdout", "id", "request"])
    max_r_to_mean = float((m_lh["meas_peak_W"] / m_lh["pred_mean_W"]).max())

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
    nsum = json.loads((EVID / "nested_cv_summary.json").read_text())
    ov = pd.read_csv(ROOT / "analytics/reports/r7/opsum_variants.csv")

    pk_df, pk_sum = peak_cost_audit()
    soak_df, soak_sum = soak_long_idle_audit()
    lm_df, b1_df, h2_df = lm_block1a_and_holdout2_audit()
    i7 = item7_audit()

    pk_df.to_csv(EVID / "rev1_peak_cost.csv", index=False)
    soak_df.to_csv(EVID / "rev1_soak_check.csv", index=False)
    lm_df.to_csv(EVID / "rev1_lm_inventory.csv", index=False)
    b1_df.to_csv(EVID / "rev1_block1a_fill.csv", index=False)
    h2_df.to_csv(EVID / "rev1_holdout2_vision.csv", index=False)

    lines = []
    lines.append("=================================================================")
    lines.append("R8 REVISION ROUND 2 QUANTITATIVE AUDIT (Reads nested_cv outputs)")
    lines.append("=================================================================\n")

    lines.append("[1] VARIANT INVENTORY & NESTED CV PROVENANCE SUMMARY (from nested_cv_summary.json)")
    lines.append(f"  Mode A opsum prior variants in opsum_variants.csv: {len(ov) - 1} variants (V1..V7d) + baseline")
    lines.append(f"  Mode A Power nested 35x34 S-LOMO variants: {nsum['mode_a_power']['n_variants']} variants (opt={nsum['mode_a_power']['opt_winner']})")
    lines.append(f"  LM nested 5x4 LOMO variants: {nsum['lm']['n_combinations']} combinations (opt={nsum['lm']['optimistic_winner']})")
    lines.append(f"  Seen-model LOCO K={nsum['seen_loco']['k_multi_models']} ({nsum['seen_loco']['n_test_configs']} test / {nsum['seen_loco']['n_train_pool']} train) variants: {len(nsum['seen_loco']['fixed_variants'])}")
    ma_p = nsum["mode_a_power"]["groups"]
    for gn in ("all_153", "core_125", "vit_28", "int8_36"):
        n_g = ma_p[gn]["nested"]
        lines.append(f"  ModeA_Power nested {gn:8s}: Md={n_g['mdape_pct']:.2f}% Max={n_g['maxape_pct']:.2f}% qcf_P={n_g['qcf']:.4f} hw_P={n_g['hw_pct']:.2f}% Cal_hw(rel)={n_g['cal_hw_rel_pct']:.2f}%")
    sn = nsum["seen_loco"]["nested"]
    lines.append(f"  Seen_LOCO nested (93/105): Md={sn['mdape_pct']:.2f}% P90={sn['p90_pct']:.2f}% qcf_oof={sn['qcf_oof_m']:.4f} hw_oof={sn['hw_oof_m_pct']:.2f}% (cov={sn['oof_cov_m_pct']:.1f}%)")
    lm_nb = nsum["lm"]["nested_balanced"]
    lines.append(f"  LM nested_bal (5x4): dec_ms={lm_nb['dec_ms_md_pct']:.2f}% dec_mJ={lm_nb['dec_mJ_md_pct']:.2f}% pre_ms={lm_nb['pre_ms_md_pct']:.2f}% pre_mJ={lm_nb['pre_mJ_md_pct']:.2f}% P90={lm_nb['p90_e_pct']:.2f}% r={lm_nb['r_pref_dec_log']:+.3f}")

    lines.append("\n[2] PROJECTED PEAK MODEL COST AUDIT (MIN_FAMILY_CELLS 5->15, projected PEAK_Q 0.90->0.975, recomputed at T0.1)")
    for k, v in pk_sum.items():
        lines.append(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    lines.append("\nPer-row Projected Peak Envelope Impact (frozen peak_model_r7.csv + peak_model.csv comparison):")
    lines.append(pk_df.to_string(index=False))

    lines.append("\n[3] LONG MISSIONS & SOAK / LONG-IDLE CALIBRATION")
    for k, v in soak_sum.items():
        lines.append(f"  {k}: {v:.3f}")
    lines.append("\nPost-fix R6/R7 Missions (Q1-Q3, M3A-M3C):")
    lines.append(soak_df.round(3).to_string(index=False))

    lines.append("\n[4] COMPLETE LM STEMS, BLOCK 1A FILL & S3 HOLDOUT-2 VISION MANIFEST (10 CORE + 10 VIT)")
    lines.append("LM Stems (all disjoint (model_type, L, H, nh, nkv, I) verified):")
    lines.append(lm_df.to_string(index=False))
    lines.append(f"\nBlock 1a CNN/ViT Fill Matrix ({len(b1_df)} candidates, net_new={(~b1_df['already_in_r7']).sum()}):")
    lines.append(b1_df[~b1_df["already_in_r7"]].to_string(index=False))
    lines.append(f"\nS3 Holdout-2 Vision Manifest (20 primary + 20 fallbacks; disjoint_verified={h2_df['disjoint_verified'].all()}):")
    lines.append(h2_df.to_string(index=False))

    lines.append("\n[5] INTERIM HARDWARE HEADROOM ARITHMETIC (from R7 peak CSVs)")
    lines.append(f"  Highest R7 measured peak (H07 qwen3-0.6b fp32 s256@2400): {i7['h07_max_meas_W']:.3f} W (frozen R7 pred={i7['h07_frozen_pred_W']:.3f} W)")
    lines.append(f"  +20%..+25% headroom on H07: {i7['h07_plus_20pct_W']:.2f} .. {i7['h07_plus_25pct_W']:.2f} W")
    lines.append(f"  Current at 21.5-22.0 W: 5.0V = {i7['amps_at_21_5_22_0_5V'][0]:.2f}-{i7['amps_at_21_5_22_0_5V'][1]:.2f} A; 4.9V droop = {i7['amps_at_21_5_22_0_4p9V'][0]:.2f}-{i7['amps_at_21_5_22_0_4p9V'][1]:.2f} A")
    lines.append(f"  Observed max meas_peak / frozen pred_peak: LMhold={i7['lmhold_max_meas_to_predpk']:.4f}x, Lockbox6={i7['lockbox6_max_meas_to_predpk']:.4f}x")
    lines.append(f"  LMhold max meas_peak / pred_mean_W: {i7['lmhold_max_meas_to_predmean']:.4f}x")

    text = "\n".join(lines) + "\n"
    (EVID / "rev1_audit.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
