"""R8 peak power model (P8-2 N5 / P8-3 S-peak, docs/review/2026-12-06-r8-plan.md).

In R7 (`peaks.py`), PEAK_Q = 0.90 and MIN_FAMILY_CELLS = 5 let small families (e.g., regnet at n = 7) keep under-sized
ratios and miss lockbox-6 peaks. R8 raises the per-cell quantile to PEAK_Q = 0.975 (with mechanical fallback
FALLBACK_Q = 0.985 when empirical coverage S-peak < 94%) and requires MIN_FAMILY_CELLS = 15 cells before a family uses
its own ratio without the pooled `*` floor, recomputed directly from per-cell ratios without modifying `peaks.py`.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import peaks

PEAK_Q = 0.975
FALLBACK_Q = 0.985
MIN_FAMILY_CELLS = 15

_CELL_RATIO_COLS = ["cell_id", "base_model", "kind", "r_p99_10ms", "r_max_1ms", "family"]


def cell_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """One row per `(cell_id, base_model, kind)`: max over the cell's phases of `P_W_p99_10ms / mean_P_W` and
    `P_W_max_1ms / mean_P_W`, plus `family` (`peaks.peak_family`)."""
    if df.empty:
        return pd.DataFrame(columns=_CELL_RATIO_COLS)
    d = df.assign(kind=df["phase"].map(peaks.kind_of)).dropna(subset=["kind"])
    d = d[d["mean_P_W"] > 0].dropna(subset=["mean_P_W", "P_W_p99_10ms", "P_W_max_1ms"])
    if d.empty:
        return pd.DataFrame(columns=_CELL_RATIO_COLS)
    d = d.assign(
        r_p99_10ms=d["P_W_p99_10ms"] / d["mean_P_W"],
        r_max_1ms=d["P_W_max_1ms"] / d["mean_P_W"],
    )
    # a phase's ratio is its own peak over its own mean; a cell's value for a kind is the largest of its phases' ratios
    c = d.groupby(["cell_id", "base_model", "kind"], sort=True)[["r_p99_10ms", "r_max_1ms"]].max().reset_index()
    c["family"] = [peaks.peak_family(m, k) for m, k in zip(c["base_model"], c["kind"])]
    return c[_CELL_RATIO_COLS]


def _model_from_cells(cells: pd.DataFrame, q: float) -> pd.DataFrame:
    """Aggregate per-cell ratios into `(family, kind)` and pooled `*` rows at quantile `q`."""
    rows = []
    for fam, sub in [*cells.groupby("family"), (peaks.POOLED, cells)]:
        for kind, k in sub.groupby("kind"):
            rows.append({
                "family": fam,
                "kind": kind,
                "r_p99_10ms": float(np.quantile(k["r_p99_10ms"], q)),
                "r_max_1ms": float(np.quantile(k["r_max_1ms"], q)),
                "n_cells": int(k["cell_id"].nunique()),
            })
    out = pd.DataFrame(rows, columns=peaks.PEAK_MODEL_COLS)
    return out.sort_values(
        ["family", "kind"],
        key=lambda s: s.map(lambda v: "" if v == peaks.POOLED else v),
    ).reset_index(drop=True)


def peak_model_r8(df: pd.DataFrame, q: float = PEAK_Q) -> pd.DataFrame:
    """Peak / mean power ratios per `(family, kind)` and pooled `*` at quantile `q` (linear interpolation)."""
    return _model_from_cells(cell_ratios(df), q)


def peak_ratios_r8(
    model: pd.DataFrame,
    base_model,
    kind: str,
    min_cells: int = MIN_FAMILY_CELLS,
) -> dict | None:
    """The `(family of base_model, kind)` row of an R8 peak model as a dict; the pooled `*` row when the family has
    none, and for a family with fewer than `min_cells` cells the larger of its and the pooled ratio. None when no row exists."""
    fam = peaks.peak_family(base_model, kind)
    pooled = model[(model["family"] == peaks.POOLED) & (model["kind"] == kind)]
    own = model[(model["family"] == fam) & (model["kind"] == kind)] if fam != peaks.POOLED else pooled
    if own.empty:
        return pooled.iloc[0].to_dict() if len(pooled) else None
    r = own.iloc[0].to_dict()
    if r["n_cells"] < min_cells and len(pooled):
        for k in ("r_p99_10ms", "r_max_1ms"):
            r[k] = max(r[k], float(pooled.iloc[0][k]))
    return r


def peak_coverage(cells: pd.DataFrame, model: pd.DataFrame, min_cells: int = MIN_FAMILY_CELLS) -> float:
    """S-peak empirical coverage: fraction of `(cell, kind)` rows whose `r_max_1ms <= peak_ratios_r8(...)['r_max_1ms']`."""
    if cells.empty:
        return float("nan")
    cache: dict[tuple, float | None] = {}
    hits = 0
    for base, kind, r_max in zip(cells["base_model"], cells["kind"], cells["r_max_1ms"]):
        key = (base, kind)
        if key not in cache:
            rec = peak_ratios_r8(model, base, kind, min_cells=min_cells)
            cache[key] = None if rec is None else float(rec["r_max_1ms"])
        thr = cache[key]
        if thr is not None and float(r_max) <= thr:
            hits += 1
    return hits / len(cells)


def build_r8_peak_model(
    cat: pd.DataFrame,
    ids,
    q: float = PEAK_Q,
    out=None,
) -> tuple[pd.DataFrame, float]:
    """Build the R8 peak model from `cat` restricted to `ids` at quantile `q`, returning `(model, coverage)`.

    LM and R7 peripheral cells (`lm_`, `r7p_`, `hf-config:`) contribute only their `peaks.R7_KINDS` phases (as in
    `peaks.build_r7_peak_model`). Writes `model` as CSV to `out` when given; caller decides the `FALLBACK_Q` refit.
    """
    sub = cat[cat["cell_id"].isin(set(ids))]
    tab = peaks.peaks_table(sub)
    if len(tab):
        new = tab["base_model"].astype(str).str.startswith(("lm_", "r7p_", "hf-config:"))
        tab = tab[~new | tab["phase"].map(peaks.kind_of).isin(peaks.R7_KINDS)]
    cells = cell_ratios(tab)
    model = _model_from_cells(cells, q)
    cov = peak_coverage(cells, model)
    if out is not None:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        model.to_csv(out, index=False)
    return model, cov
