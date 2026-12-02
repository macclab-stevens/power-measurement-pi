"""Leave-one-model-out check of the M6OpSum per-op latency model against M4Physics (R7 Task 8b; exploratory=false).

For each model that has Pi op profiles and R6 configuration rows: fit M6OpSum on the OTHER models' profiles only (the held-out
model's profiles never enter the fit; its op graph comes from the NUC graphs, as an unseen model's would), predict the held-out
model's R6 configurations (fp32, batch 1, layer hooks off: what an op graph of one frame describes), and compare with the measured
R6 table `latency_ms`. The comparison candidate is M4Physics fitted on the R6 table rows of the other models with the parameters
recorded in the frozen R6 manifest. Both are scored on the SAME rows (those M6OpSum could predict). These are training
configurations, not holdouts, hence exploratory=false in the output. beta of M6OpSum is chosen per fold from its grid by the MdAPE
over the TRAINING models' own R6 rows (never the held-out model's), so no held-out number picks it.
Exit criterion of the spec: median APE <= 7.9 %, worst APE <= 20 %.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import mode_a_models as mm
import opdata

MEDIAN_LIMIT, WORST_LIMIT = 0.079, 0.20


def eval_rows(table: pd.DataFrame) -> pd.Series:
    """Rows an op graph of one fp32 frame describes: fp32, batch 1, layer hooks off."""
    return (table["quant"] == "fp32") & (table["batch"] == 1) & (table["layer_hooks"] == "off")


def _ape(pred, y) -> np.ndarray:
    return np.abs(np.asarray(pred, float) - np.asarray(y, float)) / np.asarray(y, float)


def pick_beta(train_profiles: pd.DataFrame, train_rows: pd.DataFrame, store) -> float:
    """beta from the M6OpSum grid with the lowest median APE on the training models' own R6 rows (in-sample, one parameter)."""
    best, best_score = None, np.inf
    for g in mm.grid_for(mm.GRIDS, "M6OpSum", "latency_ms"):
        p = mm.M6OpSum(store).fit(train_profiles, "latency_ms", g).predict(train_rows)
        ok = np.isfinite(p)
        score = float(np.median(_ape(p[ok], train_rows["latency_ms"].to_numpy(float)[ok]))) if ok.any() else np.inf
        if score < best_score:
            best, best_score = g["beta"], score
    return float(best if best is not None else 1.0)


def run(profiles: pd.DataFrame, table: pd.DataFrame, graph_dir, m4_params: dict) -> tuple[pd.DataFrame, dict]:
    """(per-row frame, summary). `profiles` is an opdata.load_profiles frame, `table` the R6 configuration table."""
    store = opdata.OpGraphStore(graph_dir=graph_dir)
    scope = table[eval_rows(table)]
    models = sorted(set(profiles["base_model"]) & set(scope["base_model"]))
    out, skipped, folds = [], 0, {}
    for m in models:
        train_p = profiles[profiles["base_model"] != m]
        if train_p.empty:
            continue
        held = scope[scope["base_model"] == m]
        beta = pick_beta(train_p, scope[scope["base_model"].isin(set(train_p["base_model"]))], store)
        p6 = mm.M6OpSum(store).fit(train_p, "latency_ms", {"beta": beta}).predict(held)
        ok = np.isfinite(p6)
        skipped += int((~ok).sum())
        if not ok.any():
            continue
        held = held[ok]
        p4 = mm.M4Physics().fit(table[table["base_model"] != m], "latency_ms", m4_params).predict(held)
        folds[m] = beta
        y = held["latency_ms"].to_numpy(float)
        out.append(pd.DataFrame({"base_model": m, "imgsz": held["imgsz"].to_numpy(), "threads": held["threads"].to_numpy(),
                                 "cpu_mhz": held["cpu_mhz"].to_numpy(), "latency_ms": y, "m6_pred_ms": p6[ok], "m4_pred_ms": p4,
                                 "m6_ape": _ape(p6[ok], y), "m4_ape": _ape(p4, y), "m6_beta": beta, "exploratory": False}))
    rows = pd.concat(out, ignore_index=True) if out else pd.DataFrame(
        columns=["base_model", "imgsz", "threads", "cpu_mhz", "latency_ms", "m6_pred_ms", "m4_pred_ms", "m6_ape", "m4_ape",
                 "m6_beta", "exploratory"])
    s = {"n_models": len(folds), "n_rows": len(rows), "n_skipped": skipped, "betas": folds, "exploratory": False}
    for k in ("m6", "m4"):
        s[f"{k}_mdape"] = float(rows[f"{k}_ape"].median()) if len(rows) else float("nan")
        s[f"{k}_maxape"] = float(rows[f"{k}_ape"].max()) if len(rows) else float("nan")
    s["criterion_met"] = bool(len(rows) and s["m6_mdape"] <= MEDIAN_LIMIT and s["m6_maxape"] <= WORST_LIMIT)
    return rows, s
