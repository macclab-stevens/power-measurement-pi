"""R8 Mode A power model (Roofline + q_share) and nested S-LOMO selection (N1).

`M4Physics` used an unbounded `v2f * log(act_bytes / macs)` term and a flat `is_int8`
indicator, which caused alexnet to overshoot mean power (+15.45 % on lockbox 6) and
over-subtracted power on partially quantized `int8-dynamic` models. Replacing those with a
bounded roofline saturation factor `AI / (AI + ai0)` (`AI = macs_total / (weight_bytes +
act_bytes)`), a linear-layer saturation interaction, and `quant_mac_share`-scaled int8
terms fixes both failure modes. Nested S-LOMO selects the design/target/regularisation
variant on training models without leaking the held-out model.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd

import mode_a
import mode_a_models as mm

VIT_FAMS = frozenset({"vit", "swin", "maxvit"})

POWER_VARIANTS: list[tuple[str, bool, bool, float]] = [
    ("M4", False, True, a) for a in (0.1, 1.0, 10.0)
] + [
    (ai0, lt, not lt, a)
    for ai0 in ("RQ10", "RQ20")
    for lt in (False, True)
    for a in (0.1, 0.3, 1.0, 3.0, 10.0)
]


@dataclass
class NestedPower:
    """Result of outer-inner nested S-LOMO variant selection for Mode A power."""

    pred: np.ndarray
    picks: list[tuple[str, tuple[str, bool, bool, float]]]
    groups: dict[str, dict]


def fit_std_ridge(X: np.ndarray, y: np.ndarray, sw: np.ndarray | None, alpha: float) -> tuple:
    """Weighted standardised ridge matching `Pipeline(StandardScaler, Ridge(alpha))`."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    mu = X.mean(axis=0)
    sig = X.std(axis=0, ddof=0)
    sig[sig == 0.0] = 1.0
    Xs = (X - mu) / sig
    if sw is None:
        ym = float(y.mean())
        xm = np.zeros(X.shape[1])
        w = np.linalg.solve(Xs.T @ Xs + alpha * np.eye(X.shape[1]), Xs.T @ (y - ym))
        return mu, sig, xm, ym, w
    sw = np.asarray(sw, dtype=float)
    sw_n = sw / sw.sum()
    xm = sw_n @ Xs
    ym = float(sw_n @ y)
    Xc = Xs - xm
    w_s = sw_n * len(y)
    XtW = Xc.T * w_s
    w = np.linalg.solve(XtW @ Xc + alpha * np.eye(X.shape[1]), XtW @ (y - ym))
    return mu, sig, xm, ym, w


def pred_std_ridge(X: np.ndarray, tup: tuple) -> np.ndarray:
    """Predict from `(mu, sig, xm, ym, w)` returned by `fit_std_ridge`."""
    mu, sig, xm, ym, w = tup
    return ym + (((np.asarray(X, dtype=float) - mu) / sig) - xm) @ w


def roofline_qshare_design(df: pd.DataFrame, ai0: float) -> np.ndarray:
    """12-column Roofline + q_share power design matrix at roofline scale `ai0`."""
    v2f = df["v2f"].astype(float).to_numpy()
    wb = np.maximum(df["weight_bytes"].astype(float).to_numpy(), 1.0)
    ab = np.maximum(df["act_bytes"].astype(float).to_numpy(), 1.0)
    macs = np.maximum(df["macs_total"].astype(float).to_numpy(), 1.0)
    ai = macs / (wb + ab)
    sat = ai / (ai + ai0)
    thr = df["threads"].astype(float).to_numpy()
    flin = df["frac_macs_linear"].astype(float).to_numpy()
    fconv = df["frac_macs_conv"].astype(float).to_numpy()
    is_i8 = df["is_int8"].astype(float).to_numpy()
    is_f16 = df["is_fp16"].astype(float).to_numpy()
    qsh = df["quant_mac_share"].astype(float).to_numpy()
    rig = (df["rig"].astype(str) == "nov2026").astype(float).to_numpy()
    is_i8d = (df["quant"].astype(str) == "int8-dynamic").astype(float).to_numpy()
    return np.column_stack([
        v2f,
        v2f * thr,
        v2f * fconv,
        v2f * np.log(ab / macs),
        v2f * np.log(wb / macs),
        v2f * sat,
        v2f * flin * sat,
        rig,
        is_f16,
        is_i8 * qsh,
        v2f * is_i8 * qsh,
        is_i8d * qsh,
    ])


def _design(df: pd.DataFrame, kind: str) -> np.ndarray:
    if kind == "M4":
        return mm.M4Physics.power_design(df, hooks=False, mem_terms=True)
    if kind == "RQ10":
        return roofline_qshare_design(df, 10.0)
    if kind == "RQ20":
        return roofline_qshare_design(df, 20.0)
    raise ValueError(f"unknown PowerR8 design kind {kind!r}")


def _validate_power_y(y: np.ndarray) -> np.ndarray:
    if y.size == 0 or not np.all(np.isfinite(y)) or np.any(y <= 0):
        raise ValueError("mean_P_W must be finite and positive on a non-empty training set")
    return y


def _sample_weights(train: pd.DataFrame, y: np.ndarray, log_t: bool, weighted: bool) -> np.ndarray | None:
    if not weighted:
        return None
    scale_y = np.ones_like(y) if log_t else y
    sw = mm._row_weights(train, scale_y) ** 2
    return sw / sw.mean()


class PowerR8:
    """Mode A `mean_P_W` ridge model over `M4` or `RQ10`/`RQ20` variants."""

    FLOOR = 1e-9

    def fit(self, train: pd.DataFrame, variant: tuple[str, bool, bool, float]) -> PowerR8:
        """Fit standardised ridge on `train` using `(kind, log_target, weighted, alpha)`."""
        kind, log_t, weighted, alpha = variant
        y = _validate_power_y(train["mean_P_W"].to_numpy(float))
        X = _design(train, kind)
        sw = _sample_weights(train, y, bool(log_t), bool(weighted))
        yt = np.log(y) if log_t else y
        self.ridge_ = fit_std_ridge(X, yt, sw, float(alpha))
        self.variant_ = (str(kind), bool(log_t), bool(weighted), float(alpha))
        self._fitted = True
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predict positive `mean_P_W` for `df` (exp for log variants, floored at 1e-9 for linear)."""
        mm._need_fit(self)
        kind, log_t, _, _ = self.variant_
        p = pred_std_ridge(_design(df, kind), self.ridge_)
        return np.exp(p) if log_t else np.maximum(p, self.FLOOR)

    def state(self) -> dict:
        """Plain-JSON snapshot of the variant and fitted ridge parameters."""
        mm._need_fit(self)
        mu, sig, xm, ym, w = self.ridge_
        kind, log_t, weighted, alpha = self.variant_
        return {
            "variant": [kind, log_t, weighted, alpha],
            "mu": [float(v) for v in mu],
            "sig": [float(v) for v in sig],
            "xm": [float(v) for v in xm],
            "ym": float(ym),
            "w": [float(v) for v in w],
        }


def _prepare_cv(table: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray, np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
    y = _validate_power_y(table["mean_P_W"].to_numpy(float))
    bm = table["base_model"].astype(str).to_numpy()
    models = sorted(np.unique(bm).tolist())
    n_per_m = table.groupby("base_model")["base_model"].transform("size").to_numpy(float)
    sw_lin = (1.0 / (y * np.sqrt(n_per_m))) ** 2
    sw_log = 1.0 / n_per_m
    X_map = {kind: _design(table, kind) for kind in ("M4", "RQ10", "RQ20")}
    idx_by_m = {m: np.where(bm == m)[0] for m in models}
    return y, bm, models, sw_lin, sw_log, X_map, idx_by_m


def _fit_pred_tr(
    X_map: dict[str, np.ndarray],
    y: np.ndarray,
    sw_lin: np.ndarray,
    sw_log: np.ndarray,
    tr: np.ndarray,
    variant: tuple[str, bool, bool, float],
) -> tuple[tuple, bool]:
    kind, log_t, weighted, alpha = variant
    X = X_map[kind]
    if weighted:
        sw = sw_log[tr] if log_t else sw_lin[tr]
        sw = sw / sw.mean()
    else:
        sw = None
    yt = np.log(y[tr]) if log_t else y[tr]
    return fit_std_ridge(X[tr], yt, sw, alpha), log_t


def _eval_pred(X: np.ndarray, tup: tuple, log_t: bool) -> np.ndarray:
    p = pred_std_ridge(X, tup)
    return np.exp(p) if log_t else np.maximum(p, PowerR8.FLOOR)


def _best_slomo_variant(table: pd.DataFrame) -> tuple[str, bool, bool, float]:
    """Return the `POWER_VARIANTS` entry with the lowest balanced S-LOMO error on `table`."""
    y, bm, models, sw_lin, sw_log, X_map, idx_by_m = _prepare_cv(table)
    y_parts = [y[idx_by_m[m]] for m in models]
    best_sc, best_v = float("inf"), POWER_VARIANTS[0]
    for v in POWER_VARIANTS:
        X = X_map[v[0]]
        p_parts = []
        for m in models:
            tup, log_t = _fit_pred_tr(X_map, y, sw_lin, sw_log, bm != m, v)
            p_parts.append(_eval_pred(X[idx_by_m[m]], tup, log_t))
        sc = mode_a._balanced(y_parts, p_parts)
        if sc < best_sc:
            best_sc, best_v = sc, v
    return best_v


def outer_pick(table: pd.DataFrame, m_out: str) -> tuple[str, bool, bool, float]:
    """Select the inner S-LOMO winning variant over all models in `table` except `m_out`."""
    sub = table[table["base_model"].astype(str) != str(m_out)]
    if sub.empty:
        raise ValueError(f"no training rows left after holding out {m_out!r}")
    return _best_slomo_variant(sub)


def select_final(table: pd.DataFrame) -> tuple[str, bool, bool, float]:
    """Select the variant with the lowest balanced full-S-LOMO score on `table`."""
    return _best_slomo_variant(table)


def _group_stats(
    y: np.ndarray,
    p: np.ndarray,
    w: np.ndarray,
    n_models: int,
    label_keys: list[str],
) -> dict:
    if len(y) == 0:
        return {
            "n": 0,
            "k_models": 0,
            "mdape_pct": float("nan"),
            "p90_pct": float("nan"),
            "maxape_pct": float("nan"),
            "qcf": float("nan"),
            "hw_pct": float("nan"),
            "worst_key": "",
        }
    ape = np.abs(p / y - 1.0) * 100.0
    log_r = np.abs(np.log(y / p))
    q = float(mode_a.conformal_halfwidth(log_r, w, alpha=0.1, n_folds=n_models))
    wi = int(np.argmax(ape))
    hw = (math.exp(q) - math.exp(-q)) / 2.0 * 100.0 if math.isfinite(q) else float("nan")
    return {
        "n": int(len(y)),
        "k_models": int(n_models),
        "mdape_pct": float(np.median(ape)),
        "p90_pct": float(np.quantile(ape, 0.90)),
        "maxape_pct": float(np.max(ape)),
        "qcf": q,
        "hw_pct": float(hw),
        "worst_key": label_keys[wi] if label_keys else "",
    }


def nested_power(table: pd.DataFrame) -> NestedPower:
    """Run outer-inner nested S-LOMO over `POWER_VARIANTS` and summarise group stats."""
    y, bm, models, sw_lin, sw_log, X_map, idx_by_m = _prepare_cv(table)

    # Cache unordered held-out model pairs (m1 < m2) so inner S-LOMO across all 35 outer folds is exact and fast.
    pair_cache: dict[tuple[str, str, int], tuple[np.ndarray, np.ndarray]] = {}
    for i, m1 in enumerate(models):
        te1 = idx_by_m[m1]
        for m2 in models[i + 1 :]:
            te2 = idx_by_m[m2]
            tr = (bm != m1) & (bm != m2)
            for vi, v in enumerate(POWER_VARIANTS):
                X = X_map[v[0]]
                tup, log_t = _fit_pred_tr(X_map, y, sw_lin, sw_log, tr, v)
                pair_cache[(m1, m2, vi)] = (
                    _eval_pred(X[te1], tup, log_t),
                    _eval_pred(X[te2], tup, log_t),
                )

    nested_p = np.zeros(len(table), dtype=float)
    picks: list[tuple[str, tuple[str, bool, bool, float]]] = []
    for m_out in models:
        inner_models = [m for m in models if m != m_out]
        y_parts = [y[idx_by_m[mi]] for mi in inner_models]
        best_sc, best_vi = float("inf"), 0
        for vi in range(len(POWER_VARIANTS)):
            p_parts = [
                pair_cache[(m_out, mi, vi)][1] if m_out < mi else pair_cache[(mi, m_out, vi)][0]
                for mi in inner_models
            ]
            sc = mode_a._balanced(y_parts, p_parts)
            if sc < best_sc:
                best_sc, best_vi = sc, vi
        picked = POWER_VARIANTS[best_vi]
        picks.append((m_out, picked))
        tup, log_t = _fit_pred_tr(X_map, y, sw_lin, sw_log, bm != m_out, picked)
        nested_p[idx_by_m[m_out]] = _eval_pred(X_map[picked[0]][idx_by_m[m_out]], tup, log_t)

    n_per_m = table.groupby("base_model")["base_model"].transform("size").to_numpy(float)
    w_bal = 1.0 / n_per_m
    fam = table["family"] if "family" in table.columns else table["base_model"].map(mm.family_of)
    vit_mask = fam.isin(VIT_FAMS).to_numpy()
    fp32_mask = (table["quant"].astype(str) == "fp32").to_numpy()
    i8_mask = table["is_int8"].to_numpy(int) == 1
    core_mask = ~vit_mask
    keys = (
        table["config_key"].astype(str).tolist()
        if "config_key" in table.columns
        else [str(i) for i in range(len(table))]
    )

    groups: dict[str, dict] = {}
    for gname, mask in (
        ("all", np.ones(len(table), dtype=bool)),
        ("fp32", fp32_mask),
        ("core", core_mask),
        ("vit", vit_mask),
        ("int8", i8_mask),
    ):
        idx = np.where(mask)[0]
        n_m = int(table.loc[mask, "base_model"].nunique()) if len(idx) else 0
        groups[gname] = _group_stats(
            y[mask], nested_p[mask], w_bal[mask], n_m, [keys[i] for i in idx]
        )

    return NestedPower(pred=nested_p, picks=picks, groups=groups)


def power_exit_stats(nested: NestedPower) -> dict:
    """Return P3-b and P3-a_cal exit statistics from a `NestedPower` result."""
    vit = nested.groups["vit"]
    i8 = nested.groups["int8"]
    return {
        "vit_max_ape_pct": float(vit["maxape_pct"]),
        "int8_max_ape_pct": float(i8["maxape_pct"]),
        "n_vit": int(vit["n"]),
        "n_int8": int(i8["n"]),
    }
