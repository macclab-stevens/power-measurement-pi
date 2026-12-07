"""R8 LM model (`lm_r8`): SepQuant decode, wbs prefill, seq-aware prefill power, nested LOMO selection, and refit-checked persistence.

`LMModel` (L1) shared one linear design across fp32 (DRAM-bandwidth-bound) and int8-dynamic (compute/dispatch-bound)
and omitted amortized weight streaming (`weight_bytes / seq`) and sequence-dependent prefill power (`v2f * log(seq)`).
Here:
  - Decode modes: `L1` (per-quant `[wb*u, kvb*u, 1]`), `SepQ_const` (fp32 `[wb, kvb, wb*u, 1]`, int8 `[wb*u, kvb*u, u, 1]`),
    `SepQ_L` (fp32 `[wb, kvb, wb*u]`, int8 `[wb*u, kvb*u, L*u]`).
  - Prefill modes: `L1` (per-quant `[mac*u, att*u, 1]`), `wbs` (fp32 `[wb/s, wb*u/s, mac*u, att*u, 1/s, u]`,
    int8 `[wb*u/s, mac*u, att*u, 1/s, u]`).
  - Power: `LMModel.power_design`, optionally (`seq_pwr=True`) appending `(1 - is_int8) * v2f * log(seq)` and
    `is_int8 * v2f * log(seq)` to the prefill power design only.
Nested leave-one-LM-out selects the combination on training stems without touching the held-out stem; the conformal
band uses `K = number of stems` via `mode_a.conformal_halfwidth`.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls

import lm
import mode_a
import mode_a_models as mam
import r8models
import settings

DECODE_MODES = ("L1", "SepQ_const", "SepQ_L")
PREFILL_MODES = ("L1", "wbs")
COMBOS: list[tuple[str, str, bool]] = [
    (dm, pm, sp)
    for dm in DECODE_MODES
    for pm in PREFILL_MODES
    for sp in (False, True)
]

POWER_ALPHA = 1.0
R8_LM_SCHEMA = "r8-lm-1"
R8_LM_JSON = settings.HERE / "reports" / "r8" / "lm_r8_model.json"
R8_LM_KEYS = lm.R7_LM_KEYS + ("combo", "band_q", "threads")
PRED_COLUMNS = (
    "decode_ms_per_token",
    "prefill_ms_per_token",
    "decode_P_W",
    "prefill_P_W",
    "decode_mJ_per_token",
    "prefill_mJ_per_token",
)


@dataclass
class NestedLM:
    """Result of outer-inner nested leave-one-LM-out combination selection."""

    pred: dict[str, np.ndarray]
    picks: list[tuple[str, tuple[str, str, bool]]]
    stats: dict[str, float]


def _validate_combo(combo: tuple | list) -> tuple[str, str, bool]:
    if len(combo) != 3:
        raise ValueError(f"combo must be (decode_mode, prefill_mode, seq_pwr), got {combo!r}")
    dm, pm, sp = str(combo[0]), str(combo[1]), bool(combo[2])
    if dm not in DECODE_MODES:
        raise ValueError(f"unknown decode mode {dm!r}; expected one of {DECODE_MODES}")
    if pm not in PREFILL_MODES:
        raise ValueError(f"unknown prefill mode {pm!r}; expected one of {PREFILL_MODES}")
    return (dm, pm, sp)


def _gated_df(table: pd.DataFrame) -> pd.DataFrame:
    """Filter `table` to gated LM quants (`fp32`, `int8-dynamic`) without mutating the caller's frame."""
    lt = table[table["quant"].isin(lm.GATED_QUANTS)].copy().reset_index(drop=True)
    if "base_model" not in lt.columns:
        lt["base_model"] = lt["model"]
    return lt


def _decode_design(df: pd.DataFrame, quant: str, mode: str) -> np.ndarray:
    u = 1.0 / df["cpu_ghz"].to_numpy(float)
    wb = df["weight_bytes"].to_numpy(float)
    kvb = df["kv_bytes"].to_numpy(float)
    layers = df["layers"].to_numpy(float)
    if mode == "L1":
        return np.column_stack([wb * u, kvb * u, np.ones(len(df))])
    if mode == "SepQ_const":
        if quant == "fp32":
            return np.column_stack([wb, kvb, wb * u, np.ones(len(df))])
        return np.column_stack([wb * u, kvb * u, u, np.ones(len(df))])
    if mode == "SepQ_L":
        if quant == "fp32":
            return np.column_stack([wb, kvb, wb * u])
        return np.column_stack([wb * u, kvb * u, layers * u])
    raise ValueError(f"unknown decode mode {mode!r}")


def _prefill_design(df: pd.DataFrame, quant: str, mode: str) -> np.ndarray:
    u = 1.0 / df["cpu_ghz"].to_numpy(float)
    s = df["seq"].to_numpy(float)
    wb = df["weight_bytes"].to_numpy(float)
    mac = df["macs_per_token"].to_numpy(float)
    att = df["attn_term"].to_numpy(float)
    if mode == "L1":
        return np.column_stack([mac * u, att * u, np.ones(len(df))])
    if mode == "wbs":
        if quant == "fp32":
            return np.column_stack([wb / s, wb * u / s, mac * u, att * u, 1.0 / s, u])
        return np.column_stack([wb * u / s, mac * u, att * u, 1.0 / s, u])
    raise ValueError(f"unknown prefill mode {mode!r}")


def _decode_ncols(quant: str, mode: str) -> int:
    if mode == "L1":
        return 3
    if mode == "SepQ_const":
        return 4
    if mode == "SepQ_L":
        return 3
    raise ValueError(f"unknown decode mode {mode!r}")


def _prefill_ncols(quant: str, mode: str) -> int:
    if mode == "L1":
        return 3
    if mode == "wbs":
        return 6 if quant == "fp32" else 5
    raise ValueError(f"unknown prefill mode {mode!r}")


def _power_design(df: pd.DataFrame, phase: str, seq_pwr: bool) -> np.ndarray:
    mc = "decode_macs" if phase == "decode" else "macs_per_token"
    base = lm.LMModel.power_design(df, mc)
    if not seq_pwr or phase == "decode":
        return base
    v2f = base[:, 0]
    i8 = base[:, 2]
    ls = np.log(np.maximum(df["seq"].to_numpy(float), 1.0))
    return np.column_stack([base, (1.0 - i8) * v2f * ls, i8 * v2f * ls])


def _nnls_fit(df: pd.DataFrame, col: str, X: np.ndarray) -> np.ndarray:
    y = lm.LMModel._positive(df, col)
    w = mam._row_weights(df, y)
    A = X * w[:, None]
    sc = np.maximum(np.linalg.norm(A, axis=0), lm.FLOOR)
    coef, _ = nnls(A / sc, y * w)
    return coef / sc


def _fit_state(train: pd.DataFrame, combo: tuple[str, str, bool], alpha: float = POWER_ALPHA) -> tuple:
    """Fit per-quant NNLS latency coefficients and standardised ridge power tuples on gated `train`."""
    dm, pm, sp = _validate_combo(combo)
    quants = sorted(set(train["quant"].astype(str)))
    q_col = train["quant"].astype(str).to_numpy()
    dec_coefs: dict[str, np.ndarray] = {}
    pre_coefs: dict[str, np.ndarray] = {}
    for q in quants:
        sub = train.iloc[np.where(q_col == q)[0]]
        dec_coefs[q] = _nnls_fit(sub, "decode_ms_per_token", _decode_design(sub, q, dm))
        pre_coefs[q] = _nnls_fit(sub, "prefill_ms_per_token", _prefill_design(sub, q, pm))
    power: dict[str, tuple] = {}
    for ph, col in (("decode", "decode_P_W"), ("prefill", "prefill_P_W")):
        y = lm.LMModel._positive(train, col)
        sw = mam._row_weights(train, y) ** 2
        sw /= sw.mean()
        power[ph] = r8models.fit_std_ridge(_power_design(train, ph, sp), y, sw, alpha)
    return quants, dec_coefs, pre_coefs, power


def _predict_arrays(
    df: pd.DataFrame,
    combo: tuple[str, str, bool],
    quants: list[str],
    dec_coefs: dict[str, np.ndarray],
    pre_coefs: dict[str, np.ndarray],
    power: dict[str, tuple],
) -> dict[str, np.ndarray]:
    dm, pm, sp = combo
    n = len(df)
    if n == 0:
        return {k: np.empty(0, dtype=float) for k in PRED_COLUMNS}
    q_arr = df["quant"].astype(str).to_numpy()
    unknown = sorted(set(q_arr) - set(quants))
    if unknown:
        raise ValueError(f"LMR8Model was fitted on quants {quants}, asked for {unknown}")
    out: dict[str, np.ndarray] = {}
    for col, design_fn, mode, coefs in (
        ("decode_ms_per_token", _decode_design, dm, dec_coefs),
        ("prefill_ms_per_token", _prefill_design, pm, pre_coefs),
    ):
        pred = np.zeros(n, dtype=float)
        for q in quants:
            mask = q_arr == q
            if mask.any():
                pred[mask] = np.maximum(design_fn(df.iloc[np.where(mask)[0]], q, mode) @ coefs[q], lm.FLOOR)
        out[col] = pred
    for ph, col in (("decode", "decode_P_W"), ("prefill", "prefill_P_W")):
        out[col] = np.maximum(r8models.pred_std_ridge(_power_design(df, ph, sp), power[ph]), lm.FLOOR)
    out["decode_mJ_per_token"] = out["decode_ms_per_token"] * out["decode_P_W"]
    out["prefill_mJ_per_token"] = out["prefill_ms_per_token"] * out["prefill_P_W"]
    return out


def _floats(a) -> list[float]:
    return [float(x) for x in np.asarray(a, dtype=float).ravel()]


class LMR8Model:
    """R8 LM predictor (SepQuant decode, wbs prefill, optional seq_pwr) API-compatible with `lm.LMModel`."""

    def __init__(self) -> None:
        self.r8_meta_: dict | None = None

    @property
    def r7_meta_(self) -> dict | None:
        """Alias of `r8_meta_` so `tiers.lm_context` reads schema metadata uniformly."""
        return self.r8_meta_

    @r7_meta_.setter
    def r7_meta_(self, value: dict | None) -> None:
        self.r8_meta_ = value

    def fit(self, table: pd.DataFrame, combo: tuple[str, str, bool]) -> LMR8Model:
        """Fit per-quant NNLS latency and standardised ridge power on gated rows of `table`."""
        combo = _validate_combo(combo)
        train = _gated_df(table)
        if len(train) == 0:
            raise ValueError("LMR8Model.fit needs a non-empty gated training table")
        threads = sorted({int(t) for t in train["threads"]})
        if len(threads) != 1:
            raise ValueError(f"LMR8Model.fit: the training cells must share one threads value, got {threads}")
        self.threads_ = threads[0]
        self.alpha_ = float(POWER_ALPHA)
        self.combo_ = combo
        self.quants_, self.decode_coefs_, self.prefill_coefs_, self.power_ = _fit_state(train, combo, self.alpha_)
        self.decode_coef_ = np.concatenate([self.decode_coefs_[q] for q in self.quants_])
        self.prefill_coef_ = np.concatenate([self.prefill_coefs_[q] for q in self.quants_])
        self.seen_ = {(str(m), str(q)) for m, q in zip(train["model"], train["quant"])}
        self._fitted = True
        pred = self.predict_table(train)
        err = np.abs(
            np.log(
                np.concatenate([pred["decode_mJ_per_token"], pred["prefill_mJ_per_token"]])
                / np.concatenate([train["decode_mJ_per_token"], train["prefill_mJ_per_token"]])
            )
        )
        self.set_band(float(np.expm1(np.quantile(err, 0.9))), "in-sample")
        return self

    def set_band(self, value: float, source: str) -> LMR8Model:
        """Set the +/- energy band fraction and its provenance (`in-sample` or `lomo`)."""
        if source not in lm.LMModel.BAND_SOURCES:
            raise ValueError(f"band source must be one of {lm.LMModel.BAND_SOURCES}, got {source!r}")
        self.band_ = float(value)
        self.band_source_ = source
        return self

    def predict_table(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predict per-token latency, power and energy for both phases on `df`."""
        mam._need_fit(self)
        arrs = _predict_arrays(df, self.combo_, self.quants_, self.decode_coefs_, self.prefill_coefs_, self.power_)
        return pd.DataFrame(arrs, index=df.index)

    def predict(self, model: str, quant: str, seq: int, cpu_mhz, threads: int | None = None) -> dict:
        """Return the six per-token predictions plus `seq` for one configuration."""
        mam._need_fit(self)
        threads = self.threads_ if threads is None else int(threads)
        if threads != self.threads_:
            raise ValueError(f"LMR8Model was fitted at {self.threads_} threads, asked for {threads}")
        row = pd.DataFrame([lm.table_row(model, quant, seq, 0, cpu_mhz, threads)])
        return {k: float(v.iloc[0]) for k, v in self.predict_table(row).items()} | {"seq": int(seq)}

    def state(self) -> dict:
        """Plain-JSON snapshot of all fitted parameters so `from_state` predicts bit-identically without refitting."""
        mam._need_fit(self)
        power = {}
        for ph in ("decode", "prefill"):
            mu, sig, xm, ym, w = self.power_[ph]
            power[ph] = {
                "mu": _floats(mu),
                "sig": _floats(sig),
                "xm": _floats(xm),
                "ym": float(ym),
                "w": _floats(w),
            }
        return {
            "combo": [self.combo_[0], self.combo_[1], bool(self.combo_[2])],
            "threads": int(self.threads_),
            "alpha": float(self.alpha_),
            "quants": list(self.quants_),
            "decode_coef": _floats(self.decode_coef_),
            "prefill_coef": _floats(self.prefill_coef_),
            "seen": sorted([m, q] for m, q in self.seen_),
            "power": power,
        }

    @classmethod
    def from_state(cls, st: dict) -> LMR8Model:
        """Rebuild a fitted `LMR8Model` from `state()` without refitting."""
        need = ("combo", "threads", "alpha", "quants", "decode_coef", "prefill_coef", "seen", "power")
        miss = [k for k in need if k not in st]
        if miss or sorted(st.get("power", {})) != ["decode", "prefill"]:
            raise ValueError(f"LMR8Model.from_state: coefficients lack {miss or 'a power phase'}")
        combo = _validate_combo(st["combo"])
        dm, pm, _ = combo
        quants = [str(q) for q in st["quants"]]
        dec_all = np.array(st["decode_coef"], dtype=float)
        pre_all = np.array(st["prefill_coef"], dtype=float)

        dec_coefs: dict[str, np.ndarray] = {}
        pre_coefs: dict[str, np.ndarray] = {}
        d_off, p_off = 0, 0
        for q in quants:
            dn, pn = _decode_ncols(q, dm), _prefill_ncols(q, pm)
            dec_coefs[q] = dec_all[d_off : d_off + dn]
            pre_coefs[q] = pre_all[p_off : p_off + pn]
            d_off += dn
            p_off += pn
        if d_off != len(dec_all) or p_off != len(pre_all):
            raise ValueError("LMR8Model.from_state: latency coefficient lengths do not match combo and quants")

        m = cls()
        m.combo_ = combo
        m.threads_ = int(st["threads"])
        m.alpha_ = float(st["alpha"])
        m.quants_ = quants
        m.decode_coefs_ = dec_coefs
        m.prefill_coefs_ = pre_coefs
        m.decode_coef_ = dec_all
        m.prefill_coef_ = pre_all
        m.power_ = {
            ph: (
                np.array(p["mu"], dtype=float),
                np.array(p["sig"], dtype=float),
                np.array(p["xm"], dtype=float),
                float(p["ym"]),
                np.array(p["w"], dtype=float),
            )
            for ph, p in st["power"].items()
        }
        m.seen_ = {(str(a), str(b)) for a, b in st["seen"]}
        m._fitted = True
        m.set_band(float("nan"), "in-sample")
        return m


def _fit_pred_split(tr: pd.DataFrame, te: pd.DataFrame, combo: tuple[str, str, bool]) -> dict[str, np.ndarray]:
    quants, dec_coefs, pre_coefs, power = _fit_state(tr, combo)
    return _predict_arrays(te, combo, quants, dec_coefs, pre_coefs, power)


def _balanced_mj_score(
    y_de: np.ndarray,
    y_pe: np.ndarray,
    preds_by_model: dict[str, dict[str, np.ndarray]],
    models: list[str],
    idx_by_m: dict[str, np.ndarray],
) -> float:
    de_folds, pe_folds = [], []
    for m in models:
        idx = idx_by_m[m]
        pr = preds_by_model[m]
        de_folds.append(float(np.median(np.abs(pr["decode_mJ_per_token"] / y_de[idx] - 1.0))))
        pe_folds.append(float(np.median(np.abs(pr["prefill_mJ_per_token"] / y_pe[idx] - 1.0))))
    return 0.5 * (float(np.mean(de_folds)) + float(np.mean(pe_folds)))


def _best_lomo_combo(lt: pd.DataFrame) -> tuple[str, str, bool]:
    m_col = lt["model"].astype(str).to_numpy()
    models = sorted(np.unique(m_col).tolist())
    if len(models) < 2:
        raise ValueError("LM LOMO selection needs at least 2 stems")
    idx_by_m = {m: np.where(m_col == m)[0] for m in models}
    y_de = lt["decode_mJ_per_token"].to_numpy(float)
    y_pe = lt["prefill_mJ_per_token"].to_numpy(float)
    best_sc, best_c = float("inf"), COMBOS[0]
    for c in COMBOS:
        preds = {}
        for m in models:
            tr = lt.iloc[np.where(m_col != m)[0]]
            te = lt.iloc[idx_by_m[m]]
            preds[m] = _fit_pred_split(tr, te, c)
        sc = _balanced_mj_score(y_de, y_pe, preds, models, idx_by_m)
        if sc < best_sc:
            best_sc, best_c = sc, c
    return best_c


def _lm_summary_stats(lt: pd.DataFrame, pred: dict[str, np.ndarray]) -> dict[str, float]:
    de_t = lt["decode_ms_per_token"].to_numpy(float)
    pe_t = lt["prefill_ms_per_token"].to_numpy(float)
    de_e = lt["decode_mJ_per_token"].to_numpy(float)
    pe_e = lt["prefill_mJ_per_token"].to_numpy(float)
    de_p = lt["decode_P_W"].to_numpy(float)
    pe_p = lt["prefill_P_W"].to_numpy(float)

    ape_dt = np.abs(pred["decode_ms_per_token"] / de_t - 1.0) * 100.0
    ape_pt = np.abs(pred["prefill_ms_per_token"] / pe_t - 1.0) * 100.0
    ape_de = np.abs(pred["decode_mJ_per_token"] / de_e - 1.0) * 100.0
    ape_pe = np.abs(pred["prefill_mJ_per_token"] / pe_e - 1.0) * 100.0
    ape_dp = np.abs(pred["decode_P_W"] / de_p - 1.0) * 100.0
    ape_pp = np.abs(pred["prefill_P_W"] / pe_p - 1.0) * 100.0
    ape_all_e = np.concatenate([ape_de, ape_pe])

    ld = np.log(de_e / pred["decode_mJ_per_token"])
    lp = np.log(pe_e / pred["prefill_mJ_per_token"])
    r_corr = float(np.corrcoef(ld, lp)[0, 1]) if len(ld) > 1 else float("nan")

    return {
        "dec_ms_md_pct": float(np.median(ape_dt)),
        "dec_ms_max_pct": float(np.max(ape_dt)),
        "dec_P_md_pct": float(np.median(ape_dp)),
        "dec_P_max_pct": float(np.max(ape_dp)),
        "dec_mJ_md_pct": float(np.median(ape_de)),
        "dec_mJ_max_pct": float(np.max(ape_de)),
        "pre_ms_md_pct": float(np.median(ape_pt)),
        "pre_ms_max_pct": float(np.max(ape_pt)),
        "pre_P_md_pct": float(np.median(ape_pp)),
        "pre_P_max_pct": float(np.max(ape_pp)),
        "pre_mJ_md_pct": float(np.median(ape_pe)),
        "pre_mJ_max_pct": float(np.max(ape_pe)),
        "p90_e_pct": float(np.quantile(ape_all_e, 0.90)),
        "r_pref_dec_log": r_corr,
    }


def nested_lm(table: pd.DataFrame) -> NestedLM:
    """Run outer-inner nested leave-one-LM-out selection over `COMBOS` on the gated rows of `table`."""
    lt = _gated_df(table)
    if len(lt) == 0:
        raise ValueError("nested_lm needs a non-empty gated table")
    m_col = lt["model"].astype(str).to_numpy()
    models = sorted(np.unique(m_col).tolist())
    if len(models) < 3:
        raise ValueError("nested_lm needs at least 3 stems for outer-inner LOMO")
    idx_by_m = {m: np.where(m_col == m)[0] for m in models}
    y_de = lt["decode_mJ_per_token"].to_numpy(float)
    y_pe = lt["prefill_mJ_per_token"].to_numpy(float)

    # Cache unordered held-out stem pairs (m1 < m2) so inner LOMO across all outer folds is exact and fast.
    pair_cache: dict[tuple[str, str, tuple[str, str, bool]], tuple[dict[str, np.ndarray], dict[str, np.ndarray]]] = {}
    for i, m1 in enumerate(models):
        te1 = lt.iloc[idx_by_m[m1]]
        for m2 in models[i + 1 :]:
            te2 = lt.iloc[idx_by_m[m2]]
            tr = lt.iloc[np.where((m_col != m1) & (m_col != m2))[0]]
            for c in COMBOS:
                quants, dec_coefs, pre_coefs, power = _fit_state(tr, c)
                pair_cache[(m1, m2, c)] = (
                    _predict_arrays(te1, c, quants, dec_coefs, pre_coefs, power),
                    _predict_arrays(te2, c, quants, dec_coefs, pre_coefs, power),
                )

    pred = {k: np.zeros(len(lt), dtype=float) for k in PRED_COLUMNS}
    picks: list[tuple[str, tuple[str, str, bool]]] = []
    for m_out in models:
        inner_m = [mi for mi in models if mi != m_out]
        best_sc, best_c = float("inf"), COMBOS[0]
        for c in COMBOS:
            inner_preds = {
                mi: pair_cache[(m_out, mi, c)][1] if m_out < mi else pair_cache[(mi, m_out, c)][0]
                for mi in inner_m
            }
            sc = _balanced_mj_score(y_de, y_pe, inner_preds, inner_m, idx_by_m)
            if sc < best_sc:
                best_sc, best_c = sc, c
        picks.append((m_out, best_c))
        te_idx = idx_by_m[m_out]
        pr_out = _fit_pred_split(lt.iloc[np.where(m_col != m_out)[0]], lt.iloc[te_idx], best_c)
        for k in PRED_COLUMNS:
            pred[k][te_idx] = pr_out[k]

    return NestedLM(pred=pred, picks=picks, stats=_lm_summary_stats(lt, pred))


def outer_pick_lm(table: pd.DataFrame, m_out: str) -> tuple[str, str, bool]:
    """Select the inner leave-one-LM-out winning combo over all gated stems in `table` except `m_out`."""
    lt = _gated_df(table)
    sub = lt[lt["model"].astype(str) != str(m_out)].reset_index(drop=True)
    if len(sub) == 0:
        raise ValueError(f"no gated training rows left after holding out {m_out!r}")
    return _best_lomo_combo(sub)


def select_final_lm(table: pd.DataFrame) -> tuple[str, str, bool]:
    """Select the combo with the lowest balanced full-LOMO mJ score on gated rows of `table`."""
    return _best_lomo_combo(_gated_df(table))


def lm_band(nested: NestedLM, table: pd.DataFrame) -> float:
    """Stem-level conformal half-width (log scale) over pooled decode + prefill mJ residuals (`n_folds = stems`)."""
    lt = _gated_df(table)
    p_de = np.asarray(nested.pred["decode_mJ_per_token"], dtype=float)
    p_pe = np.asarray(nested.pred["prefill_mJ_per_token"], dtype=float)
    if len(lt) != len(p_de) or len(lt) != len(p_pe):
        raise ValueError("lm_band: nested predictions length does not match gated rows of table")
    y_de = lt["decode_mJ_per_token"].to_numpy(float)
    y_pe = lt["prefill_mJ_per_token"].to_numpy(float)
    log_r = np.abs(np.log(np.concatenate([y_de, y_pe]) / np.concatenate([p_de, p_pe])))
    n_per_stem = lt.groupby("model")["model"].transform("size").to_numpy(float)
    w_row = 1.0 / (2.0 * n_per_stem)
    w_all = np.concatenate([w_row, w_row])
    k_stems = int(lt["model"].nunique())
    return float(mode_a.conformal_halfwidth(log_r, w_all, alpha=0.1, n_folds=k_stems))


def lm_p4_stats(nested: NestedLM) -> dict[str, float]:
    """Return P4-a and P4-b exit statistics (percent) from a `NestedLM` result."""
    s = nested.stats
    return {
        "P4-a": float(max(s["dec_ms_md_pct"], s["dec_mJ_md_pct"])),
        "P4-b": float(max(s["pre_ms_md_pct"], s["pre_mJ_md_pct"])),
        "dec_ms_md_pct": float(s["dec_ms_md_pct"]),
        "dec_mJ_md_pct": float(s["dec_mJ_md_pct"]),
        "pre_ms_md_pct": float(s["pre_ms_md_pct"]),
        "pre_mJ_md_pct": float(s["pre_mJ_md_pct"]),
    }


def write_lm_r8_model(
    table_path: str | Path,
    combo: tuple[str, str, bool],
    band_q: float,
    exits: dict[str, str],
    protocol_commit: str,
    out: str | Path | None = None,
) -> Path:
    """Write `lm_r8_model.json` (schema `r8-lm-1`) with stored coefficients and table sha256."""
    dm, pm, sp = _validate_combo(combo)
    out_path = Path(R8_LM_JSON if out is None else out)
    tbl_path = Path(table_path)
    band_q_f = float(band_q)
    fitted = LMR8Model().fit(lm._gated_rows(tbl_path), (dm, pm, sp))
    doc = {
        "schema": R8_LM_SCHEMA,
        "variant": f"{dm}+{pm}+{'seq_pwr' if sp else 'no_seq_pwr'}",
        "params": {"combo": [dm, pm, sp], "alpha": POWER_ALPHA},
        "combo": [dm, pm, sp],
        "band_q": band_q_f,
        "band": float(math.sinh(band_q_f)),
        "band_source": "lomo",
        "threads": int(fitted.threads_),
        "gated_quants": list(fitted.quants_),
        "lm_table": tbl_path.name,
        "lm_table_sha256": lm._file_sha256(tbl_path),
        "exits": dict(exits),
        "calibrated_ok": exits.get("P4-c") == "met",
        "protocol_commit": protocol_commit,
        "coefficients": fitted.state(),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2) + "\n")
    return out_path


def load_lm_r8(path: str | Path | None = None) -> LMR8Model | None:
    """Load `lm_r8_model.json`, verify table sha256 and refit against stored coefficients within `lm.REFIT_RTOL`."""
    p = Path(R8_LM_JSON if path is None else path)
    if not p.is_file():
        return None
    meta = json.loads(p.read_text())
    if meta.get("schema") != R8_LM_SCHEMA:
        raise ValueError(f"{p}: schema {meta.get('schema')!r} is not {R8_LM_SCHEMA!r}")
    miss = [k for k in R8_LM_KEYS if k not in meta]
    if miss:
        raise ValueError(f"{p}: missing {', '.join(miss)} (schema {R8_LM_SCHEMA} requires {', '.join(R8_LM_KEYS)})")
    table = p.parent / meta["lm_table"]
    if not table.is_file():
        raise ValueError(f"{p}: lm_table {table} is missing")
    got = lm._file_sha256(table)
    if got != meta["lm_table_sha256"]:
        raise ValueError(
            f"{table}: sha256 {got} differs from the {meta['lm_table_sha256']} that {p.name} was written for"
        )
    model = LMR8Model.from_state(meta["coefficients"])
    combo = _validate_combo(meta["combo"])
    refit = LMR8Model().fit(lm._gated_rows(table), combo)
    if isinstance(meta["threads"], bool) or meta["threads"] != refit.threads_:
        raise ValueError(f"{p}: threads {meta['threads']!r} differs from refit threads {refit.threads_}")
    if not isinstance(meta["gated_quants"], list) or sorted(str(q) for q in meta["gated_quants"]) != refit.quants_:
        raise ValueError(f"{p}: gated_quants {meta['gated_quants']!r} differs from refit quants {refit.quants_}")
    bad = lm._state_diff(meta["coefficients"], refit.state())
    if bad:
        raise ValueError(
            f"{p}: a refit from {table.name} differs from the stored coefficients at {bad} "
            f"(rtol {lm.REFIT_RTOL}): the fitting code or the table changed"
        )
    model.set_band(meta["band"], meta["band_source"])
    model.r8_meta_ = meta
    return model
