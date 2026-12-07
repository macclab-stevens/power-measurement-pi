"""R8 seen-model LOCO (K = models), unseen blind energy, and blind int8 statistic.

R7 computed the seen-model conformal band using K = 5 random folds, which saturated the
conformal quantile level at 1.0 (`qcf = 1.0436`) and inflated seen-model mission bands.
Using K = held-out models (23 on the R7 table) with nested 93x92 LOCO selection fixes
that band, while `UnseenBlind` pairs `M1Ridge_fp32only` (alpha = 1.0) with M4 NNLS latency
and group-level (`core` / `vit`) S-LOMO conformal bands, and `int8_blind_median` computes
the P3-a blind int8 statistic.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd
from scipy.optimize import nnls

import mode_a
import mode_a_models as mm
import r8models as r8m

FLOOR = 1e-9
VIT_FAMS = r8m.VIT_FAMS

LOCO_VARIANTS: list[str] = [
    "LOCO_raw_energy_a0.1",
    "LOCO_raw_energy_a1.0",
    "LOCO_raw_energy_a10.0",
    "LOCO_lat_x_pwr_a0.1",
    "LOCO_lat_x_pwr_a1.0",
    "LOCO_lat_x_pwr_a10.0",
    "LOCO_M1Ridge_a0.01",
    "LOCO_M1Ridge_a0.1",
    "LOCO_M1Ridge_a1.0",
]


@dataclass
class NestedLoco:
    """Result of outer-inner nested LOCO selection across multi-config fp32 t=4 models."""

    picks: list[str]
    pred: np.ndarray
    ape: np.ndarray
    k_models: int
    n_pool: int
    qcf_oof_m: float
    hw_oof_m_pct: float
    loo_coverage_pct: float
    mdape_pct: float
    p90_pct: float
    max_pct: float
    core_mdape_pct: float
    vit_mdape_pct: float


def _need_fit(obj: object) -> None:
    if not getattr(obj, "_fitted", False):
        raise ValueError(f"{type(obj).__name__} predict/band called before fit")


def _sym_hw(q: float) -> float:
    return (math.exp(q) - math.exp(-q)) / 2.0 * 100.0 if math.isfinite(q) else float("nan")


def _quant_col(df: pd.DataFrame) -> np.ndarray:
    col = "quant" if "quant" in df.columns else "precision"
    return df[col].astype(str).to_numpy()


def _family_series(df: pd.DataFrame) -> pd.Series:
    return df["family"] if "family" in df.columns else df["base_model"].map(mm.family_of)


def _fast_row_weights(bm_codes: np.ndarray, n_bm: int, y_arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    counts = np.bincount(bm_codes[mask], minlength=n_bm)
    return 1.0 / (y_arr[mask] * np.sqrt(counts[bm_codes[mask]]))


def _fit_nnls_latency(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    A = X * w[:, None]
    sc = np.maximum(np.linalg.norm(A, axis=0), FLOOR)
    coef, _ = nnls(A / sc, y * w)
    return coef / sc


def _raw_energy_design(df: pd.DataFrame) -> np.ndarray:
    X_p = mm.M4Physics.power_design(df, hooks=False, mem_terms=True)
    return np.column_stack([X_p, df["log_macs"].to_numpy(float), np.log(df["cpu_ghz"].to_numpy(float))])


def seen_pool(table: pd.DataFrame) -> tuple[pd.DataFrame, list[int], list[str]]:
    """Return `(fp_t4, pool_list, multi_models)` for fp32 threads=4 rows and models with >= 2 configs."""
    prec = table["precision"].astype(str) if "precision" in table.columns else table["quant"].astype(str)
    fp_t4 = table[(prec == "fp32") & (table["threads"] == 4)].copy().reset_index(drop=True)
    counts = fp_t4["base_model"].value_counts()
    multi_models = sorted(counts[counts >= 2].index.astype(str).tolist())
    is_multi = fp_t4["base_model"].astype(str).isin(multi_models).to_numpy()
    pool_list = np.where(is_multi)[0].tolist()
    return fp_t4, pool_list, multi_models


def seen_conformal(log_resid, model_ids, n_models: int, method: str = "conformal") -> float:
    """Model-weighted conformal half-width at K = `n_models`; `"max"` widens to level 1.0 (C1)."""
    if method not in ("conformal", "max"):
        raise ValueError(f"unknown seen_conformal method {method!r}")
    r = np.abs(np.asarray(log_resid, dtype=float))
    if r.size == 0:
        return float("nan")
    mids = np.asarray(model_ids, dtype=str)
    counts = pd.Series(mids).value_counts()
    w = np.array([1.0 / counts[m] for m in mids], dtype=float)
    q_conf = float(mode_a.conformal_halfwidth(r, w, alpha=0.1, n_folds=int(n_models)))
    if method == "conformal":
        return q_conf
    q_max = float(np.max(r))
    return max(q_max, q_conf) if math.isfinite(q_conf) else q_max


@dataclass
class _LocoData:
    fp_t4: pd.DataFrame
    pool_list: list[int]
    multi_models: list[str]
    y_e: np.ndarray
    y_l: np.ndarray
    y_p: np.ndarray
    log_ye: np.ndarray
    X_l: np.ndarray
    X_p: np.ndarray
    X_e_raw: np.ndarray
    X_m1: np.ndarray
    bm_t4: np.ndarray
    bm_codes: np.ndarray
    n_bm: int
    ones_arr: np.ndarray


def _prepare_loco(table: pd.DataFrame) -> _LocoData:
    fp_t4, pool_list, multi_models = seen_pool(table)
    if fp_t4.empty or not pool_list:
        raise ValueError("seen_pool is empty: no multi-config fp32 t=4 models")
    y_e = fp_t4["energy_mJ"].to_numpy(float)
    y_l = fp_t4["latency_ms"].to_numpy(float)
    y_p = fp_t4["mean_P_W"].to_numpy(float)
    bm_t4 = fp_t4["base_model"].astype(str).to_numpy()
    bm_u, bm_codes = np.unique(bm_t4, return_inverse=True)
    return _LocoData(
        fp_t4=fp_t4,
        pool_list=pool_list,
        multi_models=multi_models,
        y_e=y_e,
        y_l=y_l,
        y_p=y_p,
        log_ye=np.log(y_e),
        X_l=mm.M4Physics.latency_design(fp_t4, 1.0, hooks=False, attn=False),
        X_p=mm.M4Physics.power_design(fp_t4, hooks=False, mem_terms=True),
        X_e_raw=_raw_energy_design(fp_t4),
        X_m1=mm.feature_matrix(fp_t4, mm.features_for(fp_t4)),
        bm_t4=bm_t4,
        bm_codes=bm_codes,
        n_bm=len(bm_u),
        ones_arr=np.ones(len(fp_t4), dtype=float),
    )


def _fit_pred_9(d: _LocoData, tr: np.ndarray, te: list[int]) -> np.ndarray:
    res = np.zeros((len(te), len(LOCO_VARIANTS)), dtype=float)
    rw_l = _fast_row_weights(d.bm_codes, d.n_bm, d.y_l, tr)
    coef_l = _fit_nnls_latency(d.X_l[tr], d.y_l[tr], rw_l)
    p_lat = np.maximum(d.X_l[te] @ coef_l, FLOOR)

    rw_p = _fast_row_weights(d.bm_codes, d.n_bm, d.y_p, tr)
    sw_p = (rw_p ** 2) / np.mean(rw_p ** 2)
    rw_e = _fast_row_weights(d.bm_codes, d.n_bm, d.ones_arr, tr)
    sw_e = (rw_e ** 2) / np.mean(rw_e ** 2)

    for k, al in enumerate((0.1, 1.0, 10.0)):
        te_t = r8m.fit_std_ridge(d.X_e_raw[tr], d.log_ye[tr], sw_e, al)
        res[:, k] = np.exp(r8m.pred_std_ridge(d.X_e_raw[te], te_t))
        tp = r8m.fit_std_ridge(d.X_p[tr], d.y_p[tr], sw_p, al)
        res[:, 3 + k] = p_lat * np.maximum(r8m.pred_std_ridge(d.X_p[te], tp), FLOOR)
    for k, al in enumerate((0.01, 0.1, 1.0)):
        tm1 = r8m.fit_std_ridge(d.X_m1[tr], d.log_ye[tr], None, al)
        res[:, 6 + k] = np.exp(r8m.pred_std_ridge(d.X_m1[te], tm1))
    return res


def _oof_single_matrix(d: _LocoData) -> np.ndarray:
    train_pool = np.ones(len(d.fp_t4), dtype=bool)
    oof_single = np.zeros((len(d.pool_list), len(LOCO_VARIANTS)), dtype=float)
    for pos_i, i in enumerate(d.pool_list):
        tr = train_pool.copy()
        tr[i] = False
        oof_single[pos_i] = _fit_pred_9(d, tr, [i])[0]
    return oof_single


def loco_outer_pick(table: pd.DataFrame, i: int) -> str:
    """Inner leave-one-config-out variant selection for pool row `i` by MdAPE (ties: first)."""
    d = _prepare_loco(table)
    if not (0 <= i < len(d.fp_t4)):
        raise ValueError(f"pool row index {i} out of range [0, {len(d.fp_t4)})")
    inner_idx = [j for j in d.pool_list if j != i]
    if not inner_idx:
        raise ValueError("no inner pool rows left for LOCO selection")
    train_pool = np.ones(len(d.fp_t4), dtype=bool)
    mat = np.empty((len(inner_idx), len(LOCO_VARIANTS)), dtype=float)
    for pos_j, j in enumerate(inner_idx):
        tr = train_pool.copy()
        tr[i] = False
        tr[j] = False
        mat[pos_j] = _fit_pred_9(d, tr, [j])[0]
    rel_mat = np.abs(mat / d.y_e[inner_idx, None] - 1.0)
    bv = int(np.argmin(np.median(rel_mat, axis=0)))
    return LOCO_VARIANTS[bv]


def select_final_loco(table: pd.DataFrame) -> str:
    """Return the `LOCO_VARIANTS` entry with the lowest full leave-one-config-out MdAPE."""
    d = _prepare_loco(table)
    oof_single = _oof_single_matrix(d)
    ye_te = d.y_e[d.pool_list]
    rel_mat = np.abs(oof_single / ye_te[:, None] - 1.0)
    bv = int(np.argmin(np.median(rel_mat, axis=0)))
    return LOCO_VARIANTS[bv]


def nested_loco(table: pd.DataFrame) -> NestedLoco:
    """Run outer-inner nested LOCO across the 9 N3 variants and summarise OOF stats."""
    d = _prepare_loco(table)
    train_pool = np.ones(len(d.fp_t4), dtype=bool)

    # Precompute unordered pairs (i < j) across pool targets so 93x92 nested LOCO is exact and fast.
    pair_preds: dict[tuple[int, int], np.ndarray] = {}
    for ap, i in enumerate(d.pool_list):
        for j in d.pool_list[ap + 1 :]:
            tr = train_pool.copy()
            tr[i] = False
            tr[j] = False
            pair_preds[(i, j)] = _fit_pred_9(d, tr, [i, j])

    oof_single = _oof_single_matrix(d)

    outer_preds = np.zeros(len(d.pool_list), dtype=float)
    picks: list[str] = []
    for pos_i, i in enumerate(d.pool_list):
        inner_idx = [j for j in d.pool_list if j != i]
        mat = np.array([pair_preds[(i, j)][1] if i < j else pair_preds[(j, i)][0] for j in inner_idx])
        rel_mat = np.abs(mat / d.y_e[inner_idx, None] - 1.0)
        bv = int(np.argmin(np.median(rel_mat, axis=0)))
        picks.append(LOCO_VARIANTS[bv])
        outer_preds[pos_i] = oof_single[pos_i, bv]

    ye_te = d.y_e[d.pool_list]
    bm_te = d.bm_t4[d.pool_list]
    te_counts = pd.Series(bm_te).value_counts()
    wts_te = np.array([1.0 / te_counts[m] for m in bm_te], dtype=float)
    n_multi = len(d.multi_models)

    ape_nest = np.abs(outer_preds / ye_te - 1.0) * 100.0
    log_nest = np.abs(np.log(ye_te / outer_preds))
    q_oof_m = seen_conformal(log_nest, bm_te, n_multi, method="conformal")
    oof_cov_m = float(
        np.mean([
            log_nest[k]
            <= float(mode_a.conformal_halfwidth(np.delete(log_nest, k), np.delete(wts_te, k), alpha=0.1, n_folds=n_multi))
            for k in range(len(ye_te))
        ])
        * 100.0
    )

    vit_mask = _family_series(d.fp_t4.iloc[d.pool_list]).isin(VIT_FAMS).to_numpy()
    return NestedLoco(
        picks=picks,
        pred=outer_preds,
        ape=ape_nest,
        k_models=n_multi,
        n_pool=len(d.fp_t4),
        qcf_oof_m=q_oof_m,
        hw_oof_m_pct=_sym_hw(q_oof_m),
        loo_coverage_pct=oof_cov_m,
        mdape_pct=float(np.median(ape_nest)),
        p90_pct=float(np.quantile(ape_nest, 0.90)),
        max_pct=float(np.max(ape_nest)),
        core_mdape_pct=float(np.median(ape_nest[~vit_mask])) if (~vit_mask).any() else float("nan"),
        vit_mdape_pct=float(np.median(ape_nest[vit_mask])) if vit_mask.any() else float("nan"),
    )


class SeenModel:
    """Frozen seen-model energy predictor fitted on all fp32 threads=4 training rows."""

    def __init__(self, variant: str):
        if variant not in LOCO_VARIANTS:
            raise ValueError(f"unknown LOCO variant {variant!r}; expected one of {LOCO_VARIANTS}")
        self.variant = variant
        self._fitted = False

    def fit(self, table: pd.DataFrame) -> SeenModel:
        """Fit `self.variant` on all fp32 threads=4 rows of `table`."""
        fp_t4, _, _ = seen_pool(table)
        if fp_t4.empty:
            raise ValueError("SeenModel.fit requires at least one fp32 threads=4 row")
        y_e = fp_t4["energy_mJ"].to_numpy(float)
        alpha = float(self.variant.rsplit("_a", 1)[1])

        if self.variant.startswith("LOCO_M1Ridge_"):
            self.kind_ = "m1"
            self.features_ = mm.features_for(fp_t4)
            self.ridge_ = r8m.fit_std_ridge(mm.feature_matrix(fp_t4, self.features_), np.log(y_e), None, alpha)
        elif self.variant.startswith("LOCO_raw_energy_"):
            self.kind_ = "raw_energy"
            rw_e = 1.0 / np.sqrt(fp_t4.groupby("base_model")["base_model"].transform("size").to_numpy(float))
            sw_e = (rw_e ** 2) / np.mean(rw_e ** 2)
            self.ridge_ = r8m.fit_std_ridge(_raw_energy_design(fp_t4), np.log(y_e), sw_e, alpha)
        else:
            self.kind_ = "lat_x_pwr"
            y_l = fp_t4["latency_ms"].to_numpy(float)
            y_p = fp_t4["mean_P_W"].to_numpy(float)
            self.lat_coef_ = _fit_nnls_latency(
                mm.M4Physics.latency_design(fp_t4, 1.0, hooks=False, attn=False),
                y_l,
                mm._row_weights(fp_t4, y_l),
            )
            rw_p = mm._row_weights(fp_t4, y_p)
            sw_p = (rw_p ** 2) / np.mean(rw_p ** 2)
            self.pwr_ridge_ = r8m.fit_std_ridge(
                mm.M4Physics.power_design(fp_t4, hooks=False, mem_terms=True),
                y_p,
                sw_p,
                alpha,
            )

        self._fitted = True
        return self

    def predict(self, feats: pd.DataFrame) -> np.ndarray:
        """Predict positive `energy_mJ` for `feats`."""
        _need_fit(self)
        if len(feats) == 0:
            return np.empty(0, dtype=float)
        if self.kind_ == "m1":
            return np.exp(r8m.pred_std_ridge(mm.feature_matrix(feats, self.features_), self.ridge_))
        if self.kind_ == "raw_energy":
            return np.exp(r8m.pred_std_ridge(_raw_energy_design(feats), self.ridge_))
        p_lat = np.maximum(mm.M4Physics.latency_design(feats, 1.0, hooks=False, attn=False) @ self.lat_coef_, FLOOR)
        p_pwr = np.maximum(
            r8m.pred_std_ridge(mm.M4Physics.power_design(feats, hooks=False, mem_terms=True), self.pwr_ridge_),
            FLOOR,
        )
        return p_lat * p_pwr


def fit_seen(table: pd.DataFrame, variant: str) -> SeenModel:
    """Fit and return a `SeenModel` for `variant` on all fp32 threads=4 rows of `table`."""
    return SeenModel(variant).fit(table)


def _slomo_m1_fp32only(table: pd.DataFrame) -> np.ndarray:
    y_e = table["energy_mJ"].to_numpy(float)
    bm = table["base_model"].astype(str).to_numpy()
    models = sorted(np.unique(bm))
    X_m1 = mm.feature_matrix(table, mm.features_for(table))
    log_ye = np.log(y_e)
    fp32_mask = _quant_col(table) == "fp32"
    pred = np.full(len(table), float("nan"), dtype=float)
    for m in models:
        tr_fp = fp32_mask & (bm != m)
        te_fp = fp32_mask & (bm == m)
        if te_fp.any():
            tup = r8m.fit_std_ridge(X_m1[tr_fp], log_ye[tr_fp], None, 1.0)
            pred[te_fp] = np.exp(r8m.pred_std_ridge(X_m1[te_fp], tup))
    return pred


def slomo_blind(table: pd.DataFrame, power_pred) -> pd.DataFrame:
    """Run S-LOMO blind E2E energy & latency predictions across `table`, matching `nested_cv_mode_a_e2e.csv`."""
    p_rq = np.asarray(power_pred.pred if hasattr(power_pred, "pred") else power_pred, dtype=float)
    if len(p_rq) != len(table):
        raise ValueError(f"power_pred length {len(p_rq)} != table length {len(table)}")

    y_e = table["energy_mJ"].to_numpy(float)
    y_l = table["latency_ms"].to_numpy(float)
    bm = table["base_model"].astype(str).to_numpy()
    models = sorted(np.unique(bm))
    bm_u, bm_codes = np.unique(bm, return_inverse=True)
    n_bm = len(bm_u)

    X_l = mm.M4Physics.latency_design(table, beta=1.0, hooks=False, attn=False)
    X_m1 = mm.feature_matrix(table, mm.features_for(table))
    log_ye = np.log(y_e)
    log_yl = np.log(y_l)

    pred_m4_lat = np.zeros(len(table), dtype=float)
    pred_m1_lat = np.zeros(len(table), dtype=float)
    pred_m1_all = np.zeros(len(table), dtype=float)
    for m in models:
        tr, te = bm != m, bm == m
        rw_l = _fast_row_weights(bm_codes, n_bm, y_l, tr)
        coef_l = _fit_nnls_latency(X_l[tr], y_l[tr], rw_l)
        pred_m4_lat[te] = np.maximum(X_l[te] @ coef_l, FLOOR)

        tup_l1 = r8m.fit_std_ridge(X_m1[tr], log_yl[tr], None, 1.0)
        pred_m1_lat[te] = np.exp(r8m.pred_std_ridge(X_m1[te], tup_l1))

        tup_e = r8m.fit_std_ridge(X_m1[tr], log_ye[tr], None, 1.0)
        pred_m1_all[te] = np.exp(r8m.pred_std_ridge(X_m1[te], tup_e))

    pred_m1_fp32 = _slomo_m1_fp32only(table)

    id_cols = [c for c in ("config_key", "base_model", "family", "quant", "imgsz", "cpu_mhz", "threads", "energy_mJ", "latency_ms", "mean_P_W") if c in table.columns]
    out = table[id_cols].copy()
    if "family" not in out.columns:
        out["family"] = _family_series(table)
    out["pred_lat_M4"] = pred_m4_lat
    out["pred_lat_M1"] = pred_m1_lat
    out["pred_E_M4L_RQP"] = pred_m4_lat * p_rq
    out["pred_E_M1L_RQP"] = pred_m1_lat * p_rq
    out["pred_E_M1_all"] = pred_m1_all
    out["pred_E_M1_fp32only"] = pred_m1_fp32
    return out


def _group_e2e_stats(y: np.ndarray, p: np.ndarray, w: np.ndarray, n_models: int) -> dict:
    if len(y) == 0:
        return {
            "n": 0,
            "k_models": 0,
            "mdape_pct": float("nan"),
            "p90_pct": float("nan"),
            "maxape_pct": float("nan"),
            "qcf": float("nan"),
            "hw_pct": float("nan"),
        }
    ape = np.abs(p / y - 1.0) * 100.0
    log_r = np.abs(np.log(y / p))
    q = float(mode_a.conformal_halfwidth(log_r, w, alpha=0.1, n_folds=n_models))
    return {
        "n": int(len(y)),
        "k_models": int(n_models),
        "mdape_pct": float(np.median(ape)),
        "p90_pct": float(np.quantile(ape, 0.90)),
        "maxape_pct": float(np.max(ape)),
        "qcf": q,
        "hw_pct": _sym_hw(q),
    }


def unseen_stats(table: pd.DataFrame, frame: pd.DataFrame) -> dict[str, dict]:
    """Summarise `M1Ridge_fp32only` S-LOMO stats (`fp32_113`, `core_fp32`, `vit_fp32`) at K = models of the group."""
    y_e = table["energy_mJ"].to_numpy(float)
    p_fp32 = frame["pred_E_M1_fp32only"].to_numpy(float)
    w_bal = 1.0 / table.groupby("base_model")["base_model"].transform("size").to_numpy(float)
    fp32_mask = _quant_col(table) == "fp32"
    vit_mask = _family_series(table).isin(VIT_FAMS).to_numpy()
    core_mask = ~vit_mask

    out: dict[str, dict] = {}
    for gname, mask in (
        ("fp32_113", fp32_mask),
        ("core_fp32", core_mask & fp32_mask),
        ("vit_fp32", vit_mask & fp32_mask),
    ):
        n_m = int(table.loc[mask, "base_model"].nunique()) if mask.any() else 0
        out[gname] = _group_e2e_stats(y_e[mask], p_fp32[mask], w_bal[mask], n_m)
    return out


def int8_blind_median(frame: pd.DataFrame, table: pd.DataFrame) -> dict[str, float]:
    """Compute P3-a blind int8 energy MdAPE (%) for `M1Ridge_a1_E2E`, `M4L_x_nested_RQP`, and their min."""
    i8_mask = table["is_int8"].to_numpy(int) == 1
    if not i8_mask.any():
        return {"M1Ridge_a1_E2E": float("nan"), "M4L_x_nested_RQP": float("nan"), "statistic": float("nan")}
    y_i8 = table["energy_mJ"].to_numpy(float)[i8_mask]
    p_m1 = frame["pred_E_M1_all"].to_numpy(float)[i8_mask]
    p_m4 = frame["pred_E_M4L_RQP"].to_numpy(float)[i8_mask]
    md_m1 = float(np.median(np.abs(p_m1 / y_i8 - 1.0) * 100.0))
    md_m4 = float(np.median(np.abs(p_m4 / y_i8 - 1.0) * 100.0))
    return {"M1Ridge_a1_E2E": md_m1, "M4L_x_nested_RQP": md_m4, "statistic": min(md_m1, md_m4)}


class UnseenBlind:
    """Unseen-model blind predictor (`M1Ridge_fp32only` energy + M4 NNLS latency) and group conformal bands."""

    _GROUP_MAP = {"core": "core_fp32", "core_fp32": "core_fp32", "vit": "vit_fp32", "vit_fp32": "vit_fp32", "all": "fp32_113", "fp32_113": "fp32_113"}

    def __init__(self):
        self._fitted = False

    def fit(self, table: pd.DataFrame, slomo_frame: pd.DataFrame | None = None) -> UnseenBlind:
        """Fit `M1Ridge_fp32only` (alpha = 1.0) on fp32 rows, M4 latency NNLS on `table`, and group S-LOMO bands."""
        fp32_mask = _quant_col(table) == "fp32"
        fp32 = table[fp32_mask]
        if fp32.empty:
            raise ValueError("UnseenBlind.fit requires at least one fp32 training row")
        y_e = fp32["energy_mJ"].to_numpy(float)
        self.features_ = mm.features_for(fp32)
        self.energy_ridge_ = r8m.fit_std_ridge(mm.feature_matrix(fp32, self.features_), np.log(y_e), None, 1.0)

        y_l = table["latency_ms"].to_numpy(float)
        self.lat_coef_ = _fit_nnls_latency(
            mm.M4Physics.latency_design(table, beta=1.0, hooks=False, attn=False),
            y_l,
            mm._row_weights(table, y_l),
        )

        if slomo_frame is None:
            slomo_frame = pd.DataFrame({"pred_E_M1_fp32only": _slomo_m1_fp32only(table)}, index=table.index)
        elif len(slomo_frame) != len(table) or not slomo_frame.index.equals(table.index):
            raise ValueError(
                f"slomo_frame must be row-aligned with table (got len={len(slomo_frame)}, expected {len(table)} with matching index)"
            )
        stats = unseen_stats(table, slomo_frame)
        self.bands_ = {
            "core_fp32": float(stats["core_fp32"]["qcf"]),
            "vit_fp32": float(stats["vit_fp32"]["qcf"]),
            "fp32_113": float(stats["fp32_113"]["qcf"]),
        }
        self._fitted = True
        return self

    def predict_energy(self, df: pd.DataFrame) -> np.ndarray:
        """Predict blind unseen-model `energy_mJ` via `M1Ridge_fp32only`."""
        _need_fit(self)
        if len(df) == 0:
            return np.empty(0, dtype=float)
        return np.exp(r8m.pred_std_ridge(mm.feature_matrix(df, self.features_), self.energy_ridge_))

    def predict_latency(self, df: pd.DataFrame) -> np.ndarray:
        """Predict blind `latency_ms` via M4 NNLS."""
        _need_fit(self)
        if len(df) == 0:
            return np.empty(0, dtype=float)
        return np.maximum(mm.M4Physics.latency_design(df, beta=1.0, hooks=False, attn=False) @ self.lat_coef_, FLOOR)

    def band(self, group: str) -> float:
        """Return the S-LOMO log-scale conformal half-width (`qcf`) for `group`.

        Accepted groups: `'core'`, `'core_fp32'`, `'vit'`, `'vit_fp32'`, `'all'`, `'fp32_113'`.
        """
        _need_fit(self)
        key = self._GROUP_MAP.get(group)
        if key is None:
            accepted = ", ".join(repr(g) for g in self._GROUP_MAP)
            raise ValueError(f"unknown UnseenBlind band group {group!r}; expected one of {accepted}")
        return float(self.bands_[key])
