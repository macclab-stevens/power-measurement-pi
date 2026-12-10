"""Is the spread of the leave-one-model-out (LOMO) errors caused by limited training data? (R7, exploratory, training data only.)

The question (reports/r7/opsum_diagnosis.md section 6): V7d's LOMO error is 5.31 % median / 26.30 % worst and M4Physics's 11.11 % /
77.97 % on the same 96 R6 rows. The declared analysis (.superpowers/sdd/2026-12-02-r7-implementation/data-sufficiency-brief.md,
fixed before any result was seen) tests five explanations: H-data (too few training models), H-cov (rows outside the training
support), H-form (the form cannot represent some configurations), H-noise (target noise), H-metric (a worst case over 35 models is
unstable). No holdout is touched: lockboxes 1-5 and missions P / Q are spent and unused here; PICK stays V7d; nothing frozen changes.

T1 learning curves: for each held-out model m and each k, k training models are drawn from the other models, stratified by task
(detection = base_model starting "yolo", else classification) in proportion, and V7d (profiles, beta pick and the per-task scales all
restricted to the k models; `opsum_lomo.pick_beta` / `fold_scale` are the very functions `opsum_lomo.run` uses) and M4Physics
(latency, mean_P_W and energy_mJ, refitted on the k models' R6 rows with the frozen manifest hyperparameters) predict m's rows.
With k = every other model there is nothing to draw and the fold is `opsum_lomo.run`'s (V7d: asserted by a test; both: by `check_reproduces`
against the committed numbers). One latent difference: M4Physics here trains on the PROFILED models of the subset, `opsum_lomo.run` on every
other table model; the two sets are identical on the current data (35 = 35). The held-out model never enters its own subset. Draws are seeded by (seed, k, held-out model), so a unit
(k, seed) is reproducible however the units are scheduled across processes.
T2-T5 (in-sample vs LOMO, support attribution, noise floor, bootstrap of the metric) are functions below, one per section of the brief.
"""
from __future__ import annotations

import multiprocessing as mp
import zlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import spearmanr

import mode_a_models as mm
import opdata
import opsum_lomo

SEEDS = tuple(range(10))
KS = (9, 17, 26, 34)
MODELS_NAMES = ("V7d", "M4Physics latency", "M4Physics power", "M4Physics energy")
_PRED = {"V7d": "v7d", "M4Physics latency": "m4lat", "M4Physics power": "m4pow", "M4Physics energy": "m4en"}
TARGET_COL = {"m4lat": ("latency_ms", "latency_ms"), "m4pow": ("mean_P_W", "mean_P_W"), "m4en": ("energy_mJ", "energy_mJ")}
NN_FEATURES = ("macs", "params", "imgsz", "threads", "cpu_mhz")        # macs and params enter as logs
RARE_CLASS_MODELS = 3                                                  # an op class seen in fewer training models is "rare"


@dataclass
class Data:
    """Everything a fold needs: the profile frame, the R6 table and its fp32 / batch 1 / hooks-off scope, the op-graph store, the
    M6OpSum options and fold-scale mode of the picked variant, and the manifest parameters of every M4Physics target."""
    profiles: pd.DataFrame
    table: pd.DataFrame
    scope: pd.DataFrame
    store: object
    m6_params: dict
    fold_scale: str | None
    m4_params: dict
    models: list = field(default_factory=list)


def make_data(profiles: pd.DataFrame, table: pd.DataFrame, graph_dir, m4_params: dict, variant: str | None = None) -> Data:
    """`m4_params` maps target -> frozen parameters ("latency_ms", "mean_P_W", "energy_mJ"). `variant` defaults to opsum_lomo.PICK;
    only the identity-map variants (no table_map) are supported: the picked V7d is one."""
    p = dict(opsum_lomo.VARIANTS[variant or opsum_lomo.PICK])
    cal = {k: p.pop(k) for k in opsum_lomo.CAL_KEYS if k in p}
    if cal.get("table_map"):
        raise ValueError("data_sufficiency supports the identity-map variants (V7b, V7d and the plain ones) only")
    scope = table[opsum_lomo.eval_rows(table)]
    models = sorted(set(profiles["base_model"]) & set(scope["base_model"]))
    return Data(profiles, table, scope, opdata.OpGraphStore(graph_dir=graph_dir), p, cal.get("fold_scale"), m4_params, models)


def stratified_subset(held: str, models: list[str], k: int, seed: int) -> list[str]:
    """k of the models other than `held`, drawn by task stratum (detection / classification) in proportion to the strata's sizes
    among those other models (largest remainder; each stratum keeps at least one model when k >= 2). k = all others returns them all.
    Seeded by (seed, k, held), so the draw does not depend on the order folds are run in."""
    others = sorted(m for m in set(models) if m != held)
    if not 1 <= k <= len(others):
        raise ValueError(f"k = {k} outside 1..{len(others)} (the models other than {held!r})")
    if k == len(others):
        return others
    det = [m for m in others if opsum_lomo.is_detection(m)]
    cls = [m for m in others if not opsum_lomo.is_detection(m)]
    want = k * len(det) / len(others)
    n_det = int(np.floor(want)) + (1 if want - np.floor(want) >= 0.5 else 0)       # round half up: deterministic
    lo = 1 if (k >= 2 and det and cls) else 0
    n_det = min(max(n_det, lo, k - len(cls)), len(det), k - lo if cls else k)
    n_cls = k - n_det
    rng = np.random.default_rng([seed, k, zlib.crc32(held.encode())])
    pick = lambda pool, n: [pool[i] for i in sorted(rng.choice(len(pool), size=n, replace=False))] if n else []   # noqa: E731
    return sorted(pick(det, n_det) + pick(cls, n_cls))


def beta_confounded_seeds(models: list[str], k: int, seeds, varied: tuple[str, ...]) -> list[bool]:
    """Per seed: does some fold of the unit (k, seed) hold out a thread-varied model (`varied`: the only models with rows at threads != 4,
    here yolo11n and yolo11s) whose subset contains no other thread-varied model? Then `pick_beta` has no row to score and beta falls back
    to 1.0, so that fold's threads-1 / 2 rows are predicted without an estimated thread exponent. Uses `stratified_subset`, i.e. exactly the
    draws of `learning_curve_unit`."""
    return [any(not (set(stratified_subset(h, models, k, s)) & (set(varied) - {h})) for h in varied if h in models) for s in seeds]


def fold_predict(data: Data, held: str, sub: list[str]) -> pd.DataFrame:
    """The held-out model's scored rows with V7d (fitted on the profiles of `sub` only) and M4Physics (latency, power, energy; fitted on
    the table rows of `sub` only), the same steps as `opsum_lomo.run` for one fold."""
    train_p = data.profiles[data.profiles["base_model"].isin(sub)]
    held_rows = data.scope[data.scope["base_model"] == held]
    beta, _ = opsum_lomo.pick_beta(train_p, data.scope[data.scope["base_model"].isin(set(train_p["base_model"]))], data.store, data.m6_params)
    m6 = mm.M6OpSum(data.store).fit(train_p, "latency_ms", {**data.m6_params, "beta": beta})
    p6 = np.asarray(m6.predict(held_rows), float)
    if data.fold_scale:
        p6 = p6 * opsum_lomo.fold_scale(m6, train_p, lambda t: np.asarray(t, float), data.fold_scale, held)
    ok = np.isfinite(p6)
    held_rows = held_rows[ok]
    out = pd.DataFrame({"base_model": held, "imgsz": held_rows["imgsz"].to_numpy(), "threads": held_rows["threads"].to_numpy(),
                        "cpu_mhz": held_rows["cpu_mhz"].to_numpy(), "latency_ms": held_rows["latency_ms"].to_numpy(float),
                        "v7d_pred": p6[ok], "beta": beta})
    train4 = data.table[data.table["base_model"].isin(sub)]
    for tag, (target, col) in TARGET_COL.items():
        pred = mm.M4Physics().fit(train4, target, data.m4_params[target]).predict(held_rows)
        out[f"{col}_y" if col != "latency_ms" else "latency_y"] = held_rows[col].to_numpy(float)
        out[f"{tag}_pred"] = np.asarray(pred, float)
    return out


def _ape(p, y):
    return np.abs(np.asarray(p, float) - np.asarray(y, float)) / np.asarray(y, float)


def learning_curve_unit(data: Data, k: int, seed: int) -> pd.DataFrame:
    """All folds of one (k, seed): the rows of every held-out model with k training models each, and the APEs (`<model>_ape`)."""
    frames = []
    for m in data.models:
        sub = stratified_subset(m, data.models, k, seed)
        assert m not in sub and len(sub) == k
        frames.append(fold_predict(data, m, sub))
    r = pd.concat(frames, ignore_index=True)
    r["v7d_ape"] = _ape(r["v7d_pred"], r["latency_y"])
    r["m4lat_ape"] = _ape(r["m4lat_pred"], r["latency_y"])
    r["m4pow_ape"] = _ape(r["m4pow_pred"], r["mean_P_W_y"])
    r["m4en_ape"] = _ape(r["m4en_pred"], r["energy_mJ_y"])
    r.insert(0, "k", k)
    r.insert(1, "seed", seed)
    return r


def curve_stats(ape) -> dict:
    """median, p90, max and the mean of the 5 largest APEs."""
    a = np.sort(np.asarray(ape, float))
    return {"median": float(np.median(a)), "p90": float(np.quantile(a, 0.9)), "max": float(a[-1]), "top5": float(a[-5:].mean())}


_DATA: Data | None = None


def _work(job):
    return learning_curve_unit(_DATA, *job)


def learning_curve(data: Data, ks=KS, seeds=SEEDS, jobs: int = 1, log=print) -> pd.DataFrame:
    """Per-row predictions of every (k, seed) unit; k = every other model runs once (seed 0, deterministic). Units run in `jobs`
    forked processes (the data is inherited, not pickled)."""
    global _DATA
    full = len(data.models) - 1
    work = [(k, s) for k in ks for s in ((0,) if k >= full else seeds)]
    work.sort(key=lambda j: -j[0])                                  # longest first
    _DATA = data
    out = []
    if jobs > 1:
        with mp.get_context("fork").Pool(jobs) as pool:
            for i, r in enumerate(pool.imap_unordered(_work, work)):
                out.append(r)
                log(f"  unit {i + 1}/{len(work)} done (k={r['k'].iloc[0]}, seed={r['seed'].iloc[0]})")
    else:
        for i, j in enumerate(work):
            out.append(_work(j))
            log(f"  unit {i + 1}/{len(work)} done (k={j[0]}, seed={j[1]})")
    return pd.concat(out, ignore_index=True).sort_values(["k", "seed"], kind="stable").reset_index(drop=True)


def curve_table(rows: pd.DataFrame) -> pd.DataFrame:
    """learning_curve.csv: one line per (model, k, seed) with n_rows, median, p90, max, top5, then `mean` / `sd` lines over seeds
    (sd NaN for k with one seed). Every line is labelled exploratory."""
    recs = []
    for name, tag in _PRED.items():
        for (k, seed), g in rows.groupby(["k", "seed"]):
            recs.append({"model": name, "k": int(k), "seed": str(int(seed)), "n_rows": len(g), **curve_stats(g[f"{tag}_ape"])})
    t = pd.DataFrame(recs)
    agg = []
    stats = ["median", "p90", "max", "top5"]
    for (name, k), g in t.groupby(["model", "k"], sort=False):
        agg.append({"model": name, "k": k, "seed": "mean", "n_rows": int(g["n_rows"].iloc[0]), **g[stats].mean().to_dict()})
        agg.append({"model": name, "k": k, "seed": "sd", "n_rows": int(g["n_rows"].iloc[0]),
                    **(g[stats].std(ddof=1).to_dict() if len(g) > 1 else {s: float("nan") for s in stats})})
    out = pd.concat([t, pd.DataFrame(agg)], ignore_index=True)
    out["exploratory"] = True
    return out


def fit_power_law(ks, y, lo_c: float = 0.05, hi_c: float = 3.0) -> dict:
    """y(k) = a + b k^-c (a >= 0, b >= 0) by least squares from several starting c. ok is False (no plateau, no extrapolation) with
    fewer than 4 points, a failed fit, c at a bound, or no decay (b ~ 0: the curve is flat or rising); `why` says which."""
    ks, y = np.asarray(ks, float), np.asarray(y, float)
    bad = lambda why: {"ok": False, "why": why, "a": np.nan, "b": np.nan, "c": np.nan, "predict": None}   # noqa: E731
    if len(ks) < 4 or len(ks) != len(y) or not np.isfinite(y).all():
        return bad("fewer than 4 points")
    f = lambda k, a, b, c: a + b * k ** (-c)                                           # noqa: E731
    best = None
    span = max(float(np.ptp(y)), 1e-12)
    for c0 in (0.1, 0.3, 0.7, 1.5, 2.5):
        try:
            p, _ = curve_fit(f, ks, y, p0=[float(y.min()) * 0.5, span * ks.min() ** c0, c0], bounds=([0, 0, lo_c], [1.0, np.inf, hi_c]), maxfev=20000)
        except (RuntimeError, ValueError):
            continue
        sse = float(((f(ks, *p) - y) ** 2).sum())
        if best is None or sse < best[1]:
            best = (p, sse)
    if best is None:
        return bad("fit failed")
    a, b, c = (float(v) for v in best[0])
    if b < 1e-9 or span < 1e-9:
        return {**bad("no decay"), "a": float(y.mean())}
    if c <= lo_c * 1.001 or c >= hi_c * 0.999:
        return {**bad("c at its bound"), "a": a, "b": b, "c": c}
    if a <= 1e-3:                                    # the plateau is indistinguishable from its lower bound 0 (< 0.1 point): not identified, same as c at a bound
        return {**bad("a at its lower bound 0"), "a": a, "b": b, "c": c}
    return {"ok": True, "why": "", "a": a, "b": b, "c": c, "sse": best[1], "predict": lambda k, a=a, b=b, c=c: a + b * np.asarray(k, float) ** (-c)}


def extrapolate(curve: pd.DataFrame, model: str, stat: str, targets=(70, 140), B: int = 500, seed: int = 0) -> dict:
    """Power-law fit of `stat` of `model` on the seed-mean curve, plus the uncertainty from the seeds: B bootstraps resample the seeds of each
    k < max k (the deterministic top k is fixed) and refit. Returns the point fit and, per target, (point, 5 %, 95 %) over the
    refits that were ok. This captures the seed noise only, not the uncertainty of the functional form (4 points, 3 parameters)."""
    c = curve[(curve["model"] == model) & (~curve["seed"].isin(["mean", "sd"]))]
    ks = sorted(c["k"].unique())
    per = {k: c[c["k"] == k][stat].to_numpy(float) for k in ks}
    fit = fit_power_law(ks, [per[k].mean() for k in ks])
    res = {"fit": fit, "ks": ks, "targets": {}, "plateau_ci": None, "n_ok": 0}
    if not fit["ok"]:
        return res
    rng = np.random.default_rng(seed)
    plateaus, preds = [], {t: [] for t in targets}
    for _ in range(B):
        y = [rng.choice(per[k], size=len(per[k]), replace=True).mean() if len(per[k]) > 1 else per[k][0] for k in ks]
        f = fit_power_law(ks, y)
        if f["ok"]:
            plateaus.append(f["a"])
            for t in targets:
                preds[t].append(float(f["predict"](t)))
    res["n_ok"] = len(plateaus)
    for t in targets:
        v = np.array(preds[t])
        res["targets"][t] = (float(fit["predict"](t)),) + ((float(np.quantile(v, 0.05)), float(np.quantile(v, 0.95))) if len(v) >= 20 else (np.nan, np.nan))
    if len(plateaus) >= 20:
        res["plateau_ci"] = (float(np.quantile(plateaus, 0.05)), float(np.quantile(plateaus, 0.95)))
    return res


def bootstrap_models(rows: pd.DataFrame, col: str, B: int = 200, seed: int = 0) -> dict:
    """T5: 90 % interval (5th and 95th percentile) of the median, p90 and max of `col` when the models are resampled with replacement
    (all the rows of a drawn model come along, a model drawn twice counts twice), B draws, seeded."""
    groups = {m: g[col].to_numpy(float) for m, g in rows.groupby("base_model")}
    names = sorted(groups)
    rng = np.random.default_rng(seed)
    st = {"median": [], "p90": [], "max": []}
    for _ in range(B):
        a = np.concatenate([groups[names[i]] for i in rng.integers(0, len(names), len(names))])
        for k, v in (("median", np.median(a)), ("p90", np.quantile(a, 0.9)), ("max", a.max())):
            st[k].append(v)
    return {k: (float(np.quantile(v, 0.05)), float(np.quantile(v, 0.95))) for k, v in st.items()}


def in_sample(data: Data) -> pd.DataFrame:
    """T2: the same scored rows predicted by models fitted on ALL models (V7d: all profiles, beta picked on all rows, per-task scale
    over every profile; M4Physics: every table row), with the in-sample APE."""
    train_p = data.profiles
    beta, _ = opsum_lomo.pick_beta(train_p, data.scope[data.scope["base_model"].isin(set(train_p["base_model"]))], data.store, data.m6_params)
    m6 = mm.M6OpSum(data.store).fit(train_p, "latency_ms", {**data.m6_params, "beta": beta})
    ident = lambda t: np.asarray(t, float)                                          # noqa: E731
    scale = {}
    rows = data.scope[data.scope["base_model"].isin(data.models)]
    p6 = np.asarray(m6.predict(rows), float)
    if data.fold_scale:
        for m in sorted(set(rows["base_model"])):
            t = opsum_lomo.is_detection(m)
            if t not in scale:
                scale[t] = opsum_lomo.fold_scale(m6, train_p, ident, data.fold_scale, m)
        p6 = p6 * np.array([scale[opsum_lomo.is_detection(m)] for m in rows["base_model"]])
    out = pd.DataFrame({"base_model": rows["base_model"].to_numpy(), "imgsz": rows["imgsz"].to_numpy(), "threads": rows["threads"].to_numpy(),
                        "cpu_mhz": rows["cpu_mhz"].to_numpy(), "v7d_is_pred": p6})
    out["v7d_is_ape"] = _ape(p6, rows["latency_ms"])
    for tag, (target, col) in TARGET_COL.items():
        pred = mm.M4Physics().fit(data.table, target, data.m4_params[target]).predict(rows)
        out[f"{tag}_is_ape"] = _ape(pred, rows[col])
    return out


def support_table(table: pd.DataFrame, scope: pd.DataFrame, op: tuple | None) -> pd.DataFrame:
    """T3: per scored row the coverage of its configuration by the OTHER models' training data.
    n_family_train: other models with the same family_set; nn_dist: Euclidean distance to the nearest table row of another model in
    standardized (log macs, log params, imgsz, threads, cpu_mhz) (standardization over the whole table); threads_not4; imgsz_outside_family:
    imgsz outside the range of the other models of its family_set (True with none); rare_flops_share: share of the held-out graph's flops in
    refined op classes seen in fewer than RARE_CLASS_MODELS other profiled models, and rare_calls_share the same share of op calls (an
    op class with no flops, such as maxvit's opaque einsum, is invisible to the flops share) (`op` = (profiles, store); NaN if None)."""
    fam = table.groupby("base_model")["family_set"].first()
    feat = lambda d: np.column_stack([np.log(d["macs"].to_numpy(float)), np.log(d["params"].to_numpy(float)),            # noqa: E731
                                      *[d[c].to_numpy(float) for c in NN_FEATURES[2:]]])
    X = feat(table)
    mu, sd = X.mean(0), np.where(X.std(0) > 0, X.std(0), 1.0)
    Z = (X - mu) / sd
    cls_models: dict[str, set] = {}
    if op is not None:
        profiles, store = op
        for pid, g in profiles[profiles["op_class"] != "dispatch"].groupby("profile_id", sort=False):
            for c in opdata.refine_ops(g[opdata.OP_COLUMNS])["op_class"].unique():
                cls_models.setdefault(c, set()).add(g["base_model"].iloc[0])
    recs, cache = [], {}
    tz = pd.DataFrame(Z, index=table.index)
    for idx, r in scope.iterrows():
        m = r["base_model"]
        other = table["base_model"] != m
        same = [x for x in fam.index if x != m and fam[x] == fam[m]]
        fr = table[table["base_model"].isin(same)]
        zi = Z[table.index.get_loc(idx)] if idx in table.index else (feat(scope.loc[[idx]])[0] - mu) / sd
        nn = float(np.sqrt(((tz[other.to_numpy()].to_numpy() - zi) ** 2).sum(1)).min())
        rare = rare_c = float("nan")
        if op is not None:
            key = (m, int(r["imgsz"]))
            if key not in cache:
                g = opdata.refine_ops(store.get(m, int(r["imgsz"])))
                israre = g["op_class"].map(lambda c: len(cls_models.get(c, set()) - {m}) < RARE_CLASS_MODELS).to_numpy(bool)
                share = lambda col: float(g[col].to_numpy(float)[israre].sum() / g[col].sum()) if g[col].sum() > 0 else 0.0   # noqa: E731
                cache[key] = (share("flops"), share("calls"))
            rare, rare_c = cache[key]
        recs.append({"base_model": m, "imgsz": int(r["imgsz"]), "threads": int(r["threads"]), "cpu_mhz": int(r["cpu_mhz"]),
                     "family_set": fam[m], "n_family_train": len(same), "nn_dist": nn, "rare_flops_share": rare, "rare_calls_share": rare_c,
                     "threads_not4": bool(r["threads"] != 4),
                     "imgsz_outside_family": bool(fr.empty or not (fr["imgsz"].min() <= r["imgsz"] <= fr["imgsz"].max()))})
    return pd.DataFrame(recs)


SUPPORT_MEASURES = ("n_family_train", "nn_dist", "rare_flops_share", "rare_calls_share", "threads_not4", "imgsz_outside_family")


def support_spearman(sup: pd.DataFrame, ape: pd.Series) -> dict:
    """Spearman rho (and p) of LOMO APE against each support measure (booleans as 0 / 1); NaN where a measure is constant."""
    out = {}
    for c in SUPPORT_MEASURES:
        x = sup[c].astype(float).to_numpy()
        ok = np.isfinite(x)
        if ok.sum() < 3 or np.ptp(x[ok]) == 0:
            out[c] = (float("nan"), float("nan"))
        else:
            r = spearmanr(x[ok], np.asarray(ape, float)[ok])
            out[c] = (float(r.statistic), float(r.pvalue))
    return out


def explain_row(lomo_ape: float, is_ape: float, flags: dict, cv: float) -> str:
    """Which explanation a row's numbers support (declared rule, thresholds fixed here, not tuned):
    H-form if the in-sample APE is at least half the LOMO APE and above 10 % (the form misses it even when it was trained on it);
    H-noise if the measurement CV is at least a quarter of the LOMO APE;
    H-cov if the row has a support flag (thread count other than 4, imgsz outside its family, >= 5 % of flops or calls in rare classes,
    nearest-neighbour distance above the table's 75th percentile) -- first match wins in that order, since each rules out the next;
    "no-gap" if the LOMO APE is within 1 point of the in-sample APE (nothing for a data explanation to explain; added in fix round 1 because
    the residual bucket H-data had absorbed such rows: 30 of the 55 V7d "H-data" rows had no gap);
    otherwise H-data (a gap of 1 point or more between held-out and in-sample, and nothing in the support measures explains it).
    The rare flag reads max(rare_flops_share, rare_calls_share) >= 0.05: the calls share was added after the first run (post hoc; it
    changed no label, the largest calls share is 4.3 %)."""
    if is_ape >= 0.5 * lomo_ape and is_ape > 0.10:
        return "H-form"
    if cv >= 0.25 * lomo_ape:
        return "H-noise"
    if flags.get("threads_not4") or flags.get("imgsz_outside_family") or flags.get("rare") or flags.get("far"):
        return "H-cov"
    if lomo_ape - is_ape < 0.01:
        return "no-gap"
    return "H-data"


# ---- the whole analysis ------------------------------------------------------------------------------------------------------
COMMITTED = {"v7d": (0.0531, 0.2630), "m4lat": (0.1111, 0.7797)}      # reports/r7/opsum_variants.csv: k = every other model must give these


def check_reproduces(rows: pd.DataFrame) -> None:
    """k = every other model must reproduce the committed full-LOMO median / max (to the 0.01 point they are quoted at)."""
    full = rows[rows["k"] == rows["k"].max()]
    for tag, (med, mx) in COMMITTED.items():
        s = curve_stats(full[f"{tag}_ape"])
        if abs(s["median"] - med) > 5e-5 or abs(s["max"] - mx) > 5e-5:
            raise RuntimeError(f"k = {rows['k'].max()} does not reproduce the committed {tag}: median {s['median']:.4f} max {s['max']:.4f}, "
                               f"committed {med:.4f} / {mx:.4f}")


def row_table(data: Data, full: pd.DataFrame, graph_dir, profiles) -> pd.DataFrame:
    """row_support.csv: per scored row the k = every-other LOMO APEs, the in-sample APEs (T2), the support measures (T3), the CVs (T4)
    and the explanation the declared rule assigns to it; exploratory = True."""
    key = ["base_model", "imgsz", "threads", "cpu_mhz"]
    sc = data.scope[data.scope["base_model"].isin(data.models)]
    ins = in_sample(data)
    sup = support_table(data.table, sc, (profiles, data.store))
    cv = sc[key + ["latency_cv", "energy_cv", "family_set"]].reset_index(drop=True)
    t = full[key + ["latency_y", "v7d_pred", "m4lat_pred", "v7d_ape", "m4lat_ape", "m4pow_ape", "m4en_ape"]].merge(
        ins.drop(columns=["v7d_is_pred"]), on=key, validate="one_to_one").merge(
        sup.drop(columns=["family_set"]), on=key, validate="one_to_one").merge(cv.drop(columns=["family_set"]), on=key, validate="one_to_one")
    far = t["nn_dist"] > t["nn_dist"].quantile(0.75)
    t["explains_v7d"] = [explain_row(r.v7d_ape, r.v7d_is_ape, {"threads_not4": r.threads_not4, "imgsz_outside_family": r.imgsz_outside_family,
                                                              "rare": max(r.rare_flops_share, r.rare_calls_share) >= 0.05, "far": f}, r.latency_cv)
                         for r, f in zip(t.itertuples(), far)]
    t["explains_m4lat"] = [explain_row(r.m4lat_ape, r.m4lat_is_ape, {"threads_not4": r.threads_not4, "imgsz_outside_family": r.imgsz_outside_family,
                                                                    "rare": max(r.rare_flops_share, r.rare_calls_share) >= 0.05, "far": f}, r.latency_cv)
                           for r, f in zip(t.itertuples(), far)]
    t["exploratory"] = True
    return t


def noise_floor(data: Data, profiles, graph_dir, rows: pd.DataFrame) -> dict:
    """T4: the CVs of the scored rows and the spread of profile / R6 latency ratio (`opsum_lomo.bias_decomposition`)."""
    bd = opsum_lomo.bias_decomposition(profiles, data.table, graph_dir).dropna(subset=["ratio"])
    lr = np.log(bd["ratio"].to_numpy(float))
    task = bd["base_model"].map(opsum_lomo.is_detection)
    return {"latency_cv": rows["latency_cv"].describe().to_dict(), "energy_cv": rows["energy_cv"].describe().to_dict(),
            "n_ratio": len(bd), "ratio_median": float(np.median(bd["ratio"])), "ratio_sd_log": float(lr.std(ddof=1)),
            "ratio_iqr": float(np.quantile(bd["ratio"], 0.75) - np.quantile(bd["ratio"], 0.25)),
            "ratio_min": float(bd["ratio"].min()), "ratio_max": float(bd["ratio"].max()),
            "ratio_sd_log_det": float(lr[task.to_numpy()].std(ddof=1)), "ratio_sd_log_cls": float(lr[~task.to_numpy()].std(ddof=1)),
            "ratio_median_det": float(np.median(bd["ratio"][task])), "ratio_median_cls": float(np.median(bd["ratio"][~task]))}


def plot_curves(curve: pd.DataFrame, path) -> None:
    """learning_curve.png: p90 and max APE against k, the seed mean with min-max bars over seeds, with the fitted a + b k^-c where the fit is ok."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"V7d": "#1b6ca8", "M4Physics latency": "#c0392b", "M4Physics power": "#2e8b57", "M4Physics energy": "#8e5ea2"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, stat in zip(axes, ("p90", "max")):
        for name in MODELS_NAMES:
            c = curve[curve["model"] == name]
            mean = c[c["seed"] == "mean"].set_index("k")[stat]
            seeds_ = c[~c["seed"].isin(["mean", "sd"])].groupby("k")[stat]
            lo, hi = seeds_.min().reindex(mean.index), seeds_.max().reindex(mean.index)       # the range over seeds, not mean +- sd
            ax.errorbar(mean.index, 100 * mean, yerr=[100 * (mean - lo), 100 * (hi - mean)], marker="o", color=col[name], label=name, capsize=3)
            f = fit_power_law(list(mean.index), list(mean.values))
            if f["ok"]:
                kk = np.linspace(9, 140, 100)
                ax.plot(kk, 100 * f["predict"](kk), "--", color=col[name], alpha=0.5, lw=1)
        ax.set_xlabel("training models k")
        ax.set_ylabel(f"{stat} APE (%)")
        ax.set_title(f"{stat} of the LOMO error vs k (mean, bars = min-max over seeds; exploratory)", fontsize=9)
        ax.set_xscale("log")
        if stat == "max":
            ax.set_yscale("log")          # two V7d seeds at k = 9 reach 321 % and 3360 % (a missing architecture): a linear axis flattens the rest
        ax.set_xticks([9, 17, 26, 34, 70, 140], [9, 17, 26, 34, 70, 140])
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run_all(profiles, table, graph_dir, m4_params, out_dir, seeds=SEEDS, jobs: int = 1, B_boot: int = 200, log=print,
            reuse_curve: bool = False) -> dict:
    """Run T1-T5 and write learning_curve.csv, row_support.csv and learning_curve.png into `out_dir`. `reuse_curve` keeps the learning_curve.csv
    already in `out_dir` (a previous run of the same code on the same inputs) and recomputes only the k = every-other-model rows (T2-T5)."""
    from pathlib import Path
    out_dir = Path(out_dir)
    data = make_data(profiles, table, graph_dir, m4_params)
    log(f"T1: {len(data.models)} models, ks {KS}, seeds {list(seeds)}, jobs {jobs}")
    if reuse_curve:
        curve = pd.read_csv(out_dir / "learning_curve.csv", dtype={"seed": str}).drop(columns="exploratory")
        rows = learning_curve(data, (max(KS),), seeds, jobs, log)
    else:
        rows = learning_curve(data, KS, seeds, jobs, log)
        curve = curve_table(rows).drop(columns="exploratory")
    check_reproduces(rows)
    curve.assign(exploratory=True).to_csv(out_dir / "learning_curve.csv", index=False)
    full = rows[rows["k"] == max(KS)]
    rt = row_table(data, full, graph_dir, profiles)
    rt.to_csv(out_dir / "row_support.csv", index=False)
    plot_curves(curve, out_dir / "learning_curve.png")
    ext = {(m, s): extrapolate(curve, m, s) for m in MODELS_NAMES for s in ("p90", "max")}
    boot = {t: bootstrap_models(full.assign(ape=full[f"{t}_ape"]), "ape", B_boot) for t in _PRED.values()}
    return {"rows": rows, "curve": curve, "row_table": rt, "ext": ext, "boot": boot, "noise": noise_floor(data, profiles, graph_dir, rt),
            "spearman": {t: support_spearman(rt, rt[f"{t}_ape"]) for t in ("v7d", "m4lat")}, "seeds": sorted({int(x) for x in curve["seed"] if x not in ("mean", "sd")})}


def _pct(v, d=2):
    return "n/a" if v is None or not np.isfinite(v) else f"{100 * v:.{d}f} %"


def render(res: dict) -> str:
    """Markdown of every table the report quotes (the report text itself is written by hand from these)."""
    c, L = res["curve"], []
    L.append("## T1 learning curves (mean over seeds +- sd; k = 34 is the deterministic full LOMO), exploratory\n")
    L.append(f"seeds: {res['seeds']}\n")
    L.append("| model | k | median | p90 | max | top-5 mean |\n|---|---|---|---|---|---|")
    for name in MODELS_NAMES:
        for k in sorted(c["k"].unique()):
            m = c[(c["model"] == name) & (c["k"] == k) & (c["seed"] == "mean")].iloc[0]
            s = c[(c["model"] == name) & (c["k"] == k) & (c["seed"] == "sd")].iloc[0]
            cell = lambda st: f"{_pct(m[st])}" + (f" +- {_pct(s[st])}" if np.isfinite(s[st]) else "")   # noqa: E731
            L.append(f"| {name} | {k} | {cell('median')} | {cell('p90')} | {cell('max')} | {cell('top5')} |")
    L.append("\n## T1 fits a + b k^-c on the seed means; plateau a, extrapolation (point, 5-95 % over seed bootstraps)\n")
    L.append("| model | stat | ok | a (plateau) | b | c | k=34 value | k=70 | k=140 | plateau 5-95 % | refits ok |\n|---|---|---|---|---|---|---|---|---|---|---|")
    for (name, stat), e in res["ext"].items():
        f = e["fit"]
        v34 = c[(c["model"] == name) & (c["k"] == 34) & (c["seed"] == "mean")][stat].iloc[0]
        if f["ok"]:
            t = e["targets"]
            ci = e["plateau_ci"]
            L.append(f"| {name} | {stat} | yes | {_pct(f['a'])} | {f['b']:.3g} | {f['c']:.2f} | {_pct(v34)} | "
                     f"{_pct(t[70][0])} ({_pct(t[70][1])} to {_pct(t[70][2])}) | {_pct(t[140][0])} ({_pct(t[140][1])} to {_pct(t[140][2])}) | "
                     f"{'n/a' if ci is None else f'{_pct(ci[0])} to {_pct(ci[1])}'} | {e['n_ok']} |")
        else:
            L.append(f"| {name} | {stat} | NO: {f['why']} | {_pct(f['a'])} | | | {_pct(v34)} | | | | |")
    rt = res["row_table"]
    L.append("\n## T2 in-sample vs LOMO APE (96 rows)\n")
    L.append("| model | in-sample median | in-sample p90 | in-sample max | LOMO median | LOMO p90 | LOMO max | rows in-sample > 20 % |\n|---|---|---|---|---|---|---|---|")
    for name, tag in _PRED.items():
        a, b = curve_stats(rt[f"{tag}_is_ape"]), curve_stats(rt[f"{tag}_ape"])
        L.append(f"| {name} | {_pct(a['median'])} | {_pct(a['p90'])} | {_pct(a['max'])} | {_pct(b['median'])} | {_pct(b['p90'])} | {_pct(b['max'])} | "
                 f"{int((rt[f'{tag}_is_ape'] > 0.2).sum())} |")
    L.append("\n## T3 Spearman rho of LOMO APE vs support measures (rho, p)\n")
    L.append("| measure | V7d | M4Physics latency |\n|---|---|---|")
    for m in SUPPORT_MEASURES:
        L.append(f"| {m} | " + " | ".join(f"{res['spearman'][t][m][0]:+.2f} (p={res['spearman'][t][m][1]:.2f})" for t in ("v7d", "m4lat")) + " |")
    L.append("\n10 worst V7d rows\n")
    L.append("| row | V7d LOMO | V7d in-sample | M4 LOMO | M4 in-sample | n same family | nn dist | rare flops / calls | thr!=4 | imgsz out | lat cv | supports |\n"
             "|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rt.nlargest(10, "v7d_ape").itertuples():
        L.append(f"| {r.base_model}_{r.imgsz}@{r.cpu_mhz}/t{r.threads} | {_pct(r.v7d_ape)} | {_pct(r.v7d_is_ape)} | {_pct(r.m4lat_ape)} | {_pct(r.m4lat_is_ape)} | "
                 f"{r.n_family_train} | {r.nn_dist:.2f} | {_pct(r.rare_flops_share, 1)} / {_pct(r.rare_calls_share, 1)} | {r.threads_not4} | {r.imgsz_outside_family} | {_pct(r.latency_cv)} | {r.explains_v7d} |")
    L.append("\n10 worst M4Physics latency rows\n")
    L.append("| row | M4 LOMO | M4 in-sample | V7d LOMO | n same family | nn dist | rare flops / calls | thr!=4 | imgsz out | supports |\n|---|---|---|---|---|---|---|---|---|---|")
    for r in rt.nlargest(10, "m4lat_ape").itertuples():
        L.append(f"| {r.base_model}_{r.imgsz}@{r.cpu_mhz}/t{r.threads} | {_pct(r.m4lat_ape)} | {_pct(r.m4lat_is_ape)} | {_pct(r.v7d_ape)} | {r.n_family_train} | "
                 f"{r.nn_dist:.2f} | {_pct(r.rare_flops_share, 1)} / {_pct(r.rare_calls_share, 1)} | {r.threads_not4} | {r.imgsz_outside_family} | {r.explains_m4lat} |")
    L.append("\nrule-assigned explanation counts over all 96 rows, V7d: " + str(rt["explains_v7d"].value_counts().to_dict())
             + "; over rows above 15 % LOMO: " + str(rt[rt["v7d_ape"] > 0.15]["explains_v7d"].value_counts().to_dict()))
    L.append("M4Physics latency: " + str(rt["explains_m4lat"].value_counts().to_dict())
             + "; over rows above 30 % LOMO: " + str(rt[rt["m4lat_ape"] > 0.30]["explains_m4lat"].value_counts().to_dict()))
    n = res["noise"]
    L.append("\n## T4 noise floor\n")
    L.append(f"latency_cv over the 96 rows: median {_pct(n['latency_cv']['50%'], 3)}, mean {_pct(n['latency_cv']['mean'], 3)}, max {_pct(n['latency_cv']['max'], 3)}; "
             f"energy_cv: median {_pct(n['energy_cv']['50%'], 3)}, mean {_pct(n['energy_cv']['mean'], 3)}, max {_pct(n['energy_cv']['max'], 3)}.")
    L.append(f"profile / R6 latency ratio over {n['n_ratio']} profiles with an R6 row: median {n['ratio_median']:.3f}, IQR {n['ratio_iqr']:.3f}, "
             f"range {n['ratio_min']:.3f} to {n['ratio_max']:.3f}, sd of the log ratio {n['ratio_sd_log']:.3f} (detection {n['ratio_sd_log_det']:.3f}, "
             f"classification {n['ratio_sd_log_cls']:.3f}); medians detection {n['ratio_median_det']:.3f}, classification {n['ratio_median_cls']:.3f}.")
    L.append("\n## T5 bootstrap over models (B = 200, 90 % interval; point value = k = 34 LOMO)\n")
    L.append("| model | median | p90 | max |\n|---|---|---|---|")
    for name, tag in _PRED.items():
        s = curve_stats(rt[f"{tag}_ape"])
        b = res["boot"][tag]
        L.append(f"| {name} | {_pct(s['median'])} ({_pct(b['median'][0])} to {_pct(b['median'][1])}) | {_pct(s['p90'])} ({_pct(b['p90'][0])} to {_pct(b['p90'][1])}) | "
                 f"{_pct(s['max'])} ({_pct(b['max'][0])} to {_pct(b['max'][1])}) |")
    return "\n".join(L)
