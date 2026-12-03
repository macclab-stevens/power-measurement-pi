"""Leave-one-model-out check of the M6OpSum per-op latency model against M4Physics (R7 Task 8b; exploratory=false).

For each model that has Pi op profiles and R6 configuration rows: fit M6OpSum on the OTHER models' profiles only (the held-out
model's profiles never enter the fit; its op graph comes from the NUC graphs, as an unseen model's would), predict the held-out
model's R6 configurations (fp32, batch 1, layer hooks off: what an op graph of one frame describes), and compare with the measured
R6 table `latency_ms`. The comparison candidate is M4Physics fitted on the R6 table rows of the other models with the parameters
recorded in the frozen R6 manifest. Both are scored on the SAME rows (those M6OpSum could predict). These are training
configurations, not holdouts, hence exploratory=false in the output. beta of M6OpSum is chosen per fold from its grid by the MdAPE
over the TRAINING models' own R6 rows (never the held-out model's), so no held-out number picks it.
Exit criterion of the spec: median APE <= 7.9 %, worst APE <= 20 %.

Task 8c: M6OpSum's options are run as the variants declared in reports/r7/opsum_diagnosis.md before any of them was run
(`VARIANTS`, a ladder V1 -> V2 -> V3, then V4 / V5 / V6 each adding one efficiency feature to V3); `run_variants` scores every
one on the same rows (-> reports/r7/opsum_variants.csv) and `pick_variant` applies the declared rule. `PICK` is the result and
the default of `run`.

Task 8d: a second declared round, V7a-V7d, calibrates V6's level (section 6 of the diagnosis). Their `table_map` / `fold_scale` keys
are applied by `run` to each fold's predictions: the map of reports/r7/timing_calibration.json (fixed constants) and/or s_fold, a
median of (profile latency / in-sample prediction) over that fold's TRAINING profiles only, pooled or per task (`fold_scale`).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import mode_a_models as mm
import opdata

MEDIAN_LIMIT, WORST_LIMIT = 0.079, 0.20

# the variants as declared (opsum_diagnosis.md section 3); beta is never fixed here, pick_beta chooses it per fold
_V1 = {"weight": "model"}
_V2 = {**_V1, "clock_free": True}
_V3 = {**_V2, "refine": True}
VARIANTS: dict[str, dict] = {"baseline": {}, "V1": _V1, "V2": _V2, "V3": _V3, "V4": {**_V3, "ai_split": 32.0},
                             "V5": {**_V3, "roofline": True}, "V6": {**_V3, "out_term": True}}
# Task 8d: the second declared round, calibration of the level (reports/r7/opsum_diagnosis.md section 6). These keys of a variant are
# not M6OpSum options: `run` applies them to the fold's predictions. table_map: t_table = scale x t + offset_ms with the fixed
# constants of reports/r7/timing_calibration.json; fold_scale "all" / "task": x s_fold, the median over the fold's TRAINING profiles of
# (their unprofiled latency / V6's in-sample prediction of them), pooled or separately for YOLO and classification profiles.
CAL_KEYS = ("table_map", "fold_scale")
_V7 = {**_V3, "out_term": True}
VARIANTS.update({"V7a": {**_V7, "table_map": True}, "V7b": {**_V7, "fold_scale": "all"},
                 "V7c": {**_V7, "table_map": True, "fold_scale": "all"}, "V7d": {**_V7, "fold_scale": "task"}})
TIMING_CAL = Path(__file__).parent / "reports" / "r7" / "timing_calibration.json"
PICK = "V7d"          # the declared rule on the 96 R6 rows (reports/r7/opsum_variants.csv): lowest LOMO MdAPE


def eval_rows(table: pd.DataFrame) -> pd.Series:
    """Rows an op graph of one fp32 frame describes: fp32, batch 1, layer hooks off."""
    return (table["quant"] == "fp32") & (table["batch"] == 1) & (table["layer_hooks"] == "off")


def _ape(pred, y) -> np.ndarray:
    return np.abs(np.asarray(pred, float) - np.asarray(y, float)) / np.asarray(y, float)


def pick_beta(train_profiles: pd.DataFrame, train_rows: pd.DataFrame, store, params: dict | None = None) -> tuple[float, bool]:
    """(beta, scored). beta of the M6OpSum grid with the lowest median APE on the training models' own R6 rows whose thread count
    no training profile has (beta only matters there; at the profiled thread count it cancels into the fitted coefficient). With no
    such row nothing can choose beta: (1.0, False). Ties keep the first grid point, so the choice is deterministic. Every candidate
    is fitted with the variant's `params` (the M6OpSum options) plus its beta."""
    rows = train_rows[~train_rows["threads"].isin(set(train_profiles["threads"]))]
    best, best_score = None, np.inf
    for g in mm.grid_for(mm.GRIDS, "M6OpSum", "latency_ms"):
        if rows.empty:
            break
        p = mm.M6OpSum(store).fit(train_profiles, "latency_ms", {**(params or {}), **g}).predict(rows)
        ok = np.isfinite(p)
        score = float(np.median(_ape(p[ok], rows["latency_ms"].to_numpy(float)[ok]))) if ok.any() else np.inf
        if score < best_score:
            best, best_score = g["beta"], score
    return (float(best), True) if best is not None else (1.0, False)


def timing_map() -> tuple[float, float]:
    """(scale, offset_ms) of the Phase 1 map from timing runs to the R6 table, read from TIMING_CAL; never refitted here."""
    c = json.loads(Path(TIMING_CAL).read_text())
    return float(c["scale"]), float(c["offset_ms"])


def is_detection(base_model) -> bool:
    """Detection (YOLO) models: the task is known from the request, and profiles / the R6 table carry no task column."""
    return str(base_model).startswith("yolo")


def profile_ratios(m6, train_p: pd.DataFrame, mapper) -> pd.DataFrame:
    """Per TRAINING profile: base_model and ratio = mapper(unprofiled latency) / mapper(in-sample prediction of its configuration
    from the NUC graph, the path a held-out prediction takes); profiles without a graph or a finite prediction are dropped. `m6` is
    fitted on `train_p`; `mapper` is the identity (V7b, V7d) or the timing -> table map (V7c)."""
    heads = train_p.groupby("profile_id", sort=True).first().reset_index()
    cfg = pd.DataFrame({"base_model": heads["base_model"], "imgsz": heads["imgsz"].astype(int), "threads": heads["threads"],
                        "cpu_ghz": heads["clock_mhz"] / 1000.0, "quant": heads["quant"]})
    pred = np.asarray(m6.predict(cfg), float)
    ratio = mapper(heads["latency_ms"].to_numpy(float)) / mapper(pred)
    ok = np.isfinite(ratio)
    return pd.DataFrame({"base_model": heads["base_model"][ok].to_numpy(), "ratio": ratio[ok]})


def fold_scale(m6, train_p: pd.DataFrame, mapper, mode: str, held: str) -> float:
    """s_fold for the held-out model `held`: the median of `profile_ratios` over the fold's training profiles ("all"), or over
    those of the held-out model's own task only ("task"; every profile if its task has none, never a held-out one)."""
    if mode not in ("all", "task"):
        raise ValueError(f"fold_scale must be 'all' or 'task', not {mode!r}")
    r = profile_ratios(m6, train_p, mapper)
    if mode == "task":
        same = r[r["base_model"].map(is_detection) == is_detection(held)]
        r = same if len(same) else r
    return float(r["ratio"].median()) if len(r) else 1.0


def run(profiles: pd.DataFrame, table: pd.DataFrame, graph_dir, m4_params: dict,
        m6_params: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """(per-row frame, summary). `profiles` is an opdata.load_profiles frame, `table` the R6 configuration table, `m6_params` the
    M6OpSum options of the variant (default: the picked one, VARIANTS[PICK]); beta is added per fold."""
    m6_params = dict(VARIANTS[PICK] if m6_params is None else m6_params)
    cal = {k: m6_params.pop(k) for k in CAL_KEYS if k in m6_params}      # applied to the predictions below, not M6OpSum options
    if cal.get("fold_scale") not in (None, "all", "task"):
        raise ValueError(f"fold_scale must be 'all' or 'task', not {cal['fold_scale']!r}")
    mapper = (lambda t, _m=timing_map(): _m[0] * np.asarray(t, float) + _m[1]) if cal.get("table_map") else (lambda t: np.asarray(t, float))
    store = opdata.OpGraphStore(graph_dir=graph_dir)
    scope = table[eval_rows(table)]
    models = sorted(set(profiles["base_model"]) & set(scope["base_model"]))
    out, skipped, folds, defaulted, n6, n4, unseen_models = [], 0, {}, [], [], [], set()
    for m in models:
        train_p = profiles[profiles["base_model"] != m]
        if train_p.empty:
            continue
        held = scope[scope["base_model"] == m]
        beta, scored = pick_beta(train_p, scope[scope["base_model"].isin(set(train_p["base_model"]))], store, m6_params)
        m6 = mm.M6OpSum(store).fit(train_p, "latency_ms", {**m6_params, "beta": beta})
        p6 = m6.predict(held)
        held_unseen = m6.unseen_classes_             # the scale's own predict calls below overwrite the attribute
        if cal:            # table_map, then (with fold_scale) x s_fold computed in the table domain from the training profiles only
            s_fold = fold_scale(m6, train_p, mapper, cal["fold_scale"], m) if cal.get("fold_scale") else 1.0
            p6 = mapper(p6) * s_fold
        ok = np.isfinite(p6)
        skipped += int((~ok).sum())
        if not ok.any():
            continue
        held = held[ok]
        unseen = [",".join(u) for u, k in zip(held_unseen, ok) if k]
        if any(unseen):
            unseen_models.add(m)
        train4 = table[table["base_model"] != m]
        p4 = mm.M4Physics().fit(train4, "latency_ms", m4_params).predict(held)
        folds[m] = beta
        if not scored:
            defaulted.append(m)
        n6.append(train_p["base_model"].nunique())
        n4.append(train4["base_model"].nunique())
        y = held["latency_ms"].to_numpy(float)
        out.append(pd.DataFrame({"base_model": m, "imgsz": held["imgsz"].to_numpy(), "threads": held["threads"].to_numpy(),
                                 "cpu_mhz": held["cpu_mhz"].to_numpy(), "latency_ms": y, "m6_pred_ms": p6[ok], "m4_pred_ms": p4,
                                 "m6_ape": _ape(p6[ok], y), "m4_ape": _ape(p4, y), "m6_beta": beta, "unseen_classes": unseen, "exploratory": False}))
    rows = pd.concat(out, ignore_index=True) if out else pd.DataFrame(
        columns=["base_model", "imgsz", "threads", "cpu_mhz", "latency_ms", "m6_pred_ms", "m4_pred_ms", "m6_ape", "m4_ape",
                 "m6_beta", "unseen_classes", "exploratory"])
    s = {"n_models": len(folds), "n_rows": len(rows), "n_skipped": skipped, "betas": folds, "exploratory": False, "m6_params": {**m6_params, **cal},
         "beta_default_folds": defaulted, "unseen_models": sorted(unseen_models),
         "train_models_m6_median": float(np.median(n6)) if n6 else float("nan"),
         "train_models_m4_median": float(np.median(n4)) if n4 else float("nan")}
    clean = rows[rows["unseen_classes"] == ""]
    s["n_unseen_rows"], s["n_rows_clean"] = len(rows) - len(clean), len(clean)
    for k in ("m6", "m4"):
        s[f"{k}_mdape"] = float(rows[f"{k}_ape"].median()) if len(rows) else float("nan")
        s[f"{k}_maxape"] = float(rows[f"{k}_ape"].max()) if len(rows) else float("nan")
    for k in ("m6", "m4"):
        s[f"{k}_mdape_clean"] = float(clean[f"{k}_ape"].median()) if len(clean) else float("nan")
        s[f"{k}_maxape_clean"] = float(clean[f"{k}_ape"].max()) if len(clean) else float("nan")
    s["criterion_met"] = bool(len(rows) and s["m6_mdape"] <= MEDIAN_LIMIT and s["m6_maxape"] <= WORST_LIMIT)
    return rows, s


def subset_summary(rows: pd.DataFrame, threads: int = 4) -> dict:
    """MdAPE / MaxAPE of M6OpSum and M4Physics over the rows of `run` at one thread count (M7: threads 4 is the only count the Pi
    profiles and every quote use; the other rows score M6OpSum with beta = 1, a thread extrapolation). NaN for an empty subset."""
    r = rows[rows["threads"] == threads]
    nan = float("nan")
    return {"threads": threads, "n_rows": len(r),
            **{f"{k}_{f}": (float(getattr(r[f"{k}_ape"], g)()) if len(r) else nan) for k in ("m6", "m4")
               for f, g in (("mdape", "median"), ("maxape", "max"))}}


def pick_variant(summary: pd.DataFrame) -> str:
    """The declared rule: lowest LOMO MdAPE; every variant within 0.1 percentage point of that minimum ties, and the tie goes
    to the lowest MaxAPE (then the first listed)."""
    tied = summary[summary["m6_mdape"] <= summary["m6_mdape"].min() + 0.001]
    return str(tied.sort_values("m6_maxape", kind="stable").iloc[0]["variant"])


def run_variants(profiles: pd.DataFrame, table: pd.DataFrame, graph_dir, m4_params: dict,
                 variants: dict[str, dict] | None = None) -> pd.DataFrame:
    """One summary row per variant (default `VARIANTS`), every one scored by `run` on the same rows (asserted), M4Physics with
    it: variant, params (JSON), rows / models, M6OpSum MdAPE / P90 / MaxAPE and its worst row, M4Physics MdAPE / MaxAPE, the
    criterion verdict, and `picked` (the `pick_variant` choice)."""
    out, keys = [], None
    for name, params in (VARIANTS if variants is None else variants).items():
        rows, s = run(profiles, table, graph_dir, m4_params, params)
        k = list(zip(rows["base_model"], rows["imgsz"], rows["threads"], rows["cpu_mhz"]))
        if keys is not None and k != keys:
            raise RuntimeError(f"variant {name} scored other rows than the first variant")
        keys = k
        w = rows.loc[rows["m6_ape"].idxmax()] if len(rows) else None
        out.append({"variant": name, "params": json.dumps(params, sort_keys=True), "n_rows": s["n_rows"], "n_models": s["n_models"],
                    "n_skipped": s["n_skipped"], "m6_mdape": s["m6_mdape"],
                    "m6_p90": float(rows["m6_ape"].quantile(0.9)) if len(rows) else float("nan"), "m6_maxape": s["m6_maxape"],
                    "worst_model": "" if w is None else f"{w['base_model']}_{int(w['imgsz'])}@{int(w['cpu_mhz'])}/t{int(w['threads'])}",
                    "worst_ape": float("nan") if w is None else float(w["m6_ape"]), "m4_mdape": s["m4_mdape"],
                    "m4_maxape": s["m4_maxape"], "criterion_met": s["criterion_met"], "exploratory": False})
    t = pd.DataFrame(out)
    t["picked"] = t["variant"] == pick_variant(t) if len(t) else []
    return t


def bias_decomposition(profiles: pd.DataFrame, table: pd.DataFrame, graph_dir, m6_params: dict | None = None) -> pd.DataFrame:
    """Sources of M6OpSum's level bias, in-sample (fit on ALL profiles with `m6_params`, beta by `pick_beta` on all models; so
    no fold effect): one row per profile with its unprofiled latency `prof_ms` (the training target), the matching R6 table
    `r6_ms` (same base_model, imgsz, threads, clock; what LOMO is scored against; NaN without a row) and `ratio` = prof / r6,
    and the prediction of its configuration from the NUC graph (`pred_nuc`, NaN without one) and from its own Pi graph
    (`pred_pi`, pre/post-processing ops included). pred_pi vs prof_ms is the fit alone; pred_nuc vs prof_ms adds the graph
    difference; pred_nuc vs r6_ms adds the target offset."""
    m6_params = {k: v for k, v in (VARIANTS[PICK] if m6_params is None else m6_params).items() if k not in CAL_KEYS}
    nuc = opdata.OpGraphStore(graph_dir=graph_dir)
    scope = table[eval_rows(table)]
    beta, _ = pick_beta(profiles, scope, nuc, m6_params)
    heads = profiles.groupby("profile_id", sort=True).first().reset_index()
    cfg = pd.DataFrame({"base_model": heads["base_model"], "imgsz": heads["imgsz"].astype(int), "threads": heads["threads"],
                        "cpu_ghz": heads["clock_mhz"] / 1000.0, "quant": heads["quant"]})
    m = mm.M6OpSum(nuc).fit(profiles, "latency_ms", {**m6_params, "beta": beta})
    pred_nuc = m.predict(cfg)
    m.store = opdata.OpGraphStore(profiles=profiles)
    pred_pi = m.predict(cfg)
    r6 = scope.groupby(["base_model", "imgsz", "threads", "cpu_mhz"])["latency_ms"].mean()
    key = list(zip(heads["base_model"], heads["imgsz"].astype(int), heads["threads"], heads["clock_mhz"]))
    r6_ms = np.array([r6.get(k, np.nan) for k in key], float)
    return pd.DataFrame({"profile_id": heads["profile_id"], "base_model": heads["base_model"], "imgsz": cfg["imgsz"],
                         "threads": heads["threads"], "clock_mhz": heads["clock_mhz"], "prof_ms": heads["latency_ms"].astype(float),
                         "r6_ms": r6_ms, "ratio": heads["latency_ms"].to_numpy(float) / r6_ms, "pred_nuc": pred_nuc,
                         "pred_pi": pred_pi, "beta": beta, "exploratory": False})
