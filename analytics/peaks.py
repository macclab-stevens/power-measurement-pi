"""Peak power and current per phase (R7 Phase 0, docs/review/2026-12-02-r7-plan.md).

A battery and its 5 V converter are sized by more than the mission's energy: the converter must carry the peak current and
the battery its C-rate. This module reads a cell's 5 kHz Monsoon trace (power_trace.parquet) and, per phase label, reports
the mean and the p99 / p99.9 / max of P_W and I_A over sliding windows of one sample, 1, 10 and 100 ms.

- Windows slide one sample at a time inside one contiguous run of a phase (a segment) and never cross a phase boundary. A
  phase that recurs pools the windows of all its segments. A window counts only when it lies fully inside its segment.
- Context-read samples (`ctx_read`: the sampler's vcgencmd / sysfs reads, about 40 ms every 5 s, which add spikes the
  workload does not make) are left out unless `drop_ctx_read=False`. A window counts when at least half of its samples are
  kept.
- p99 and p99.9 are linear-interpolation percentiles over the window positions (fraction of time). `max` is the largest.
These are Monsoon-side values: they include the harness (`harness.py`) and are taken at the rig's 5.40 V supply.

  cd analytics && .venv/bin/python peaks.py --source lockbox5 --out /tmp/peaks.csv

The peak model (R7 Phase 6) turns the per-phase peaks of many cells into ratios peak / mean power per (family, kind), so a
composed mission (mission.mission_peaks) can put a peak on every phase it predicts the mean power of:
  cd analytics && .venv/bin/python cli.py peak-model --out reports/r7/peak_model.csv
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import data
import mode_a_models

WINDOWS_MS = (None, 1.0, 10.0, 100.0)        # None = a single sample
SIGNALS = ("P_W", "I_A")
STATS = (("p99", 99.0), ("p999", 99.9), ("max", None))
TRACE_COLUMNS = ["t_s", "P_W", "I_A", "phase", "ctx_read"]


def _wname(w_ms) -> str:
    return "sample" if w_ms is None else f"{w_ms:g}ms"


def _window_means(v: np.ndarray, w: int) -> np.ndarray:
    """Means of every full w-sample window of `v` (NaN = left-out sample); NaN where fewer than half are kept."""
    n = len(v)
    if n < w:
        return np.empty(0)
    keep = ~np.isnan(v)
    cs = np.concatenate([[0.0], np.cumsum(np.where(keep, v, 0.0))])
    cn = np.concatenate([[0], np.cumsum(keep)])
    s, c = cs[w:] - cs[:-w], cn[w:] - cn[:-w]
    out = np.full(len(s), np.nan)
    ok = c >= math.ceil(w / 2)
    out[ok] = s[ok] / c[ok]
    return out


def phase_peaks(trace: pd.DataFrame, drop_ctx_read: bool = True, windows_ms=WINDOWS_MS) -> pd.DataFrame:
    """One row per phase label of `trace` (columns t_s, P_W, I_A, phase and, optionally, ctx_read): phase, n_samples,
    n_ctx_read, dur_s (samples x the median sample period), mean_P_W, mean_I_A (kept samples) and
    <signal>_<p99|p999|max>_<sample|1ms|10ms|100ms>."""
    t = trace.reset_index(drop=True)
    dt = float(np.median(np.diff(t["t_s"].to_numpy(float)))) if len(t) > 1 else float("nan")
    ctx = t["ctx_read"].to_numpy(bool) if "ctx_read" in t else np.zeros(len(t), bool)
    drop = ctx if drop_ctx_read else np.zeros(len(t), bool)
    seg = (t["phase"] != t["phase"].shift()).cumsum().to_numpy()
    wins = {w_ms: (1 if w_ms is None else max(1, round(w_ms / 1000.0 / dt))) for w_ms in windows_ms}
    rows = []
    for ph, idx in t.groupby("phase", sort=False).indices.items():
        row = {"phase": ph, "n_samples": len(idx), "n_ctx_read": int(ctx[idx].sum()), "dur_s": len(idx) * dt}
        kept = idx[~drop[idx]]
        for sig in SIGNALS:
            row[f"mean_{sig}"] = float(t[sig].to_numpy(float)[kept].mean()) if len(kept) else float("nan")
        segs = [idx[seg[idx] == s] for s in np.unique(seg[idx])]
        for sig in SIGNALS:
            v = np.where(drop, np.nan, t[sig].to_numpy(float))
            for w_ms, w in wins.items():
                m = np.concatenate([_window_means(v[s], w) for s in segs])
                m = m[~np.isnan(m)]
                for name, q in STATS:
                    row[f"{sig}_{name}_{_wname(w_ms)}"] = (float("nan") if not len(m) else
                                                           float(m.max()) if q is None else float(np.percentile(m, q)))
        rows.append(row)
    return pd.DataFrame(rows)


def cell_peaks(cell, drop_ctx_read: bool = True) -> pd.DataFrame:
    """`phase_peaks` of a cell directory's power_trace.parquet."""
    return phase_peaks(data.read_trace(cell, TRACE_COLUMNS), drop_ctx_read)


def peaks_table(cat: pd.DataFrame, drop_ctx_read: bool = True) -> pd.DataFrame:
    """`cell_peaks` of every catalogue row of `cat`, with cell_id, source, base_model, imgsz, cpu_mhz and fan_mode in front."""
    keys = ["cell_id", "source", "base_model", "imgsz", "cpu_mhz", "fan_mode"]
    out = [cell_peaks(r["path"], drop_ctx_read).assign(**{k: r[k] for k in keys}) for _, r in cat.iterrows()]
    if not out:
        return pd.DataFrame()
    df = pd.concat(out, ignore_index=True)
    return df[keys + [c for c in df.columns if c not in keys]]


# ------------------------------------------------------------------ peak model (R7 Phase 6)

# `generate` is a kind of the label map only: no model row exists for it, a generate phase is priced from its prefill and decode rows
PEAK_KINDS = ("infer", "load", "idle", "prefill", "decode", "camera", "radio", "generate")
R7_KINDS = ("prefill", "decode", "camera", "radio")   # the kinds the R7 rows add (a `generate` phase is priced from prefill / decode)
PERIPHERAL_FAMILY, LLM_FAMILY = "peripheral", "llm"
_KIND = {"forward": "infer", "warmup": "infer", "first:forward": "infer", "load_weights": "load",
         "idle": "idle", "baseline_A": "idle", "baseline_B": "idle"}
_KIND.update({"prefill": "prefill", "decode": "decode"})     # the LM cells' own phase labels (`first:*` fills the cache: not a kind)
_MISSION_LABEL = re.compile(r"^mission:\d+:(infer|load|idle|camera|radio|generate)$")
# `serve` is left out: its 200 ms gaps dilute the mean, so its max / mean is inflated (resnet18@224 t4: forward 1.42, serve 2.31).
MIN_FAMILY_CELLS = 5                # a family with fewer cells for a kind uses max(its ratio, the pooled one)
PEAK_Q = 0.90                       # quantile over cells of the peak / mean ratios
POOLED = "*"                        # family of the pooled fallback row
R7_OUT = Path(__file__).resolve().parent / "reports" / "r7"
PEAK_MODEL_CSV = R7_OUT / "peak_model.csv"
PEAK_MODEL_COLS = ["family", "kind", "r_p99_10ms", "r_max_1ms", "n_cells"]


def kind_of(label) -> str | None:
    """Peak kind (`infer`, `load`, `idle`, R7: `prefill`, `decode`, `camera`, `radio`, `generate`) of a trace phase label, None for every other label (sync markers, swaps, ...)."""
    m = _MISSION_LABEL.match(str(label))
    return m.group(1) if m else _KIND.get(str(label))


def peak_family(base_model, kind: str | None = None) -> str:
    """Ratio family of a (base model, kind): `peripheral` for camera / radio rows (no model), `llm` for LM base models
    (`lm_<stem>`, `hf-config:<stem>`) and for prefill / decode / generate, else `mode_a_models.family_of`; the pooled `*`
    for a model-less phase of another kind (idle)."""
    if kind in ("camera", "radio"):
        return PERIPHERAL_FAMILY
    m = "" if base_model is None else str(base_model)
    if kind in ("prefill", "decode", "generate") or m.startswith(("lm_", "hf-config:")):
        return LLM_FAMILY
    return mode_a_models.family_of(m) if base_model is not None else POOLED


def peak_model(df: pd.DataFrame) -> pd.DataFrame:
    """Peak / mean power ratios from a `peaks_table` (columns cell_id, base_model, phase, mean_P_W, P_W_p99_10ms,
    P_W_max_1ms). One value per (cell, kind): the largest of its phases' own peak / own mean ratios. Per (family via mode_a_models.family_of, kind) and for the
    pooled family `*`: r_p99_10ms and r_max_1ms are the 0.90 quantile over cells of P_W_p99_10ms / mean_P_W and
    P_W_max_1ms / mean_P_W, and n_cells the cells behind them. Columns family, kind, r_p99_10ms, r_max_1ms, n_cells."""
    d = df.assign(kind=df["phase"].map(kind_of)).dropna(subset=["kind"])
    d = d[d["mean_P_W"] > 0].dropna(subset=["mean_P_W", "P_W_p99_10ms", "P_W_max_1ms"])
    d = d.assign(r_p99_10ms=d["P_W_p99_10ms"] / d["mean_P_W"], r_max_1ms=d["P_W_max_1ms"] / d["mean_P_W"])
    # a phase's ratio is its own peak over its own mean; a cell's value for a kind is the largest of its phases' ratios
    c = d.groupby(["cell_id", "base_model", "kind"], sort=True)[["r_p99_10ms", "r_max_1ms"]].max().reset_index()
    c["family"] = [peak_family(m, k) for m, k in zip(c["base_model"], c["kind"])]
    rows = []
    for fam, sub in [*c.groupby("family"), (POOLED, c)]:
        for kind, k in sub.groupby("kind"):
            rows.append({"family": fam, "kind": kind, "r_p99_10ms": float(np.quantile(k["r_p99_10ms"], PEAK_Q)),
                         "r_max_1ms": float(np.quantile(k["r_max_1ms"], PEAK_Q)), "n_cells": int(k["cell_id"].nunique())})
    out = pd.DataFrame(rows, columns=PEAK_MODEL_COLS)
    return out.sort_values(["family", "kind"], key=lambda s: s.map(lambda v: "" if v == POOLED else v)).reset_index(drop=True)


def peak_ratios(model: pd.DataFrame, base_model, kind: str) -> dict | None:
    """The (family of `base_model`, `kind`) row of a peak model as a dict; the pooled `*` row when the family has none, and
    for a family with fewer than MIN_FAMILY_CELLS cells the larger of its and the pooled ratio (conservative for sizing).
    None when there is no row at all."""
    fam = peak_family(base_model, kind)
    pooled = model[(model["family"] == POOLED) & (model["kind"] == kind)]
    own = model[(model["family"] == fam) & (model["kind"] == kind)] if fam != POOLED else pooled
    if own.empty:
        return pooled.iloc[0].to_dict() if len(pooled) else None
    r = own.iloc[0].to_dict()
    if r["n_cells"] < MIN_FAMILY_CELLS and len(pooled):
        for k in ("r_p99_10ms", "r_max_1ms"):
            r[k] = max(r[k], float(pooled.iloc[0][k]))
    return r


def load_peak_model(path=None, explicit: bool = False) -> pd.DataFrame | None:
    """The peak model CSV at `path` (default reports/r7/peak_model.csv). The implicit default may be absent (None); an
    `explicit` path that is missing, or a file without the PEAK_MODEL_COLS, is a ValueError naming the path."""
    p = Path(path) if path else PEAK_MODEL_CSV
    if not p.is_file():
        if explicit:
            raise ValueError(f"peak model {p} does not exist")
        return None
    df = pd.read_csv(p)
    miss = [c for c in PEAK_MODEL_COLS if c not in df.columns]
    if miss:
        raise ValueError(f"peak model {p} lacks columns {miss}")
    return df


def train_cell_ids(configs_csv, threads: int | None = None, batch: int | None = None) -> list:
    """Cell ids of an R6-style mode_a_configs table (`cell_ids` column, ';'-separated), sorted and unique; with `threads`
    and `batch` only the table rows of that configuration (a quote covers threads 4, batch 1: lockbox4.FIXED)."""
    t = pd.read_csv(configs_csv)
    if threads is not None:
        t = t[t["threads"] == threads]
    if batch is not None:
        t = t[t["batch"] == batch]
    return sorted({c for s in t["cell_ids"].dropna().astype(str) for c in s.split(";") if c})


# ------------------------------------------------------------------ the R7 peak model (Phase 7, Task 7)

PREFIX_SOURCES = ("v1", "v2", "lockbox")      # pre-fix / pre-R4 data: never in a peak fit (Ruling 80: v3 onward only)


def r7_train_cells(cat: pd.DataFrame, frozen_configs_csv) -> list:
    """Cell ids behind the R7 peak model: the frozen table's cells (threads 4, batch 1: `train_cell_ids`), the record v7 LM cells
    and the record r7p camera / radio cells, sorted and unique. The v7 selection is protocol P0 through r7's own helpers
    (`record_status` over `v7_cells`, role p4 for LM (Ruling 89: bf16 is exploratory and enters no fit), p5 for r7p) and the committed qc_v7.csv primary flags: exploratory and
    excluded cells and the r7p duty cells never enter. A cell from a PREFIX_SOURCES source is a ValueError (Ruling 80)."""
    import lockbox4
    import r7
    ids = set(train_cell_ids(frozen_configs_csv, threads=lockbox4.FIXED["threads"], batch=lockbox4.FIXED["batch"]))
    v = r7.v7_cells(cat)
    v = v[v["group"].isin(["r7lm", "r7lmh", "r7lmhn", "r7p"])].reset_index(drop=True)
    led = r7.record_status(v, r7.load_exclusions())
    ok = (led["status"] == "record") & led["role"].isin(["p4", "p5"])
    ok &= ~((led["role"] == "p5") & ~led["kind"].isin(["camera", "radio"]))
    prim = r7.qc_primary_v7()
    ids |= {c for c in led.loc[ok, "cell_id"] if c in prim}
    src = cat.drop_duplicates("cell_id").set_index("cell_id")["source"]
    bad = sorted(c for c in ids if src.get(c) in PREFIX_SOURCES)
    if bad:
        raise ValueError(f"the peak model is fitted on post-fix data only (v3 onward, Ruling 80); pre-fix cells: {bad[:3]}")
    return sorted(ids)


def build_r7_peak_model(cat: pd.DataFrame, frozen_configs_csv, out=None) -> pd.DataFrame:
    """The R7 peak model: `peak_model(peaks_table(cells))` over `r7_train_cells`, written to `out` when given. The one builder
    (`cli.py peak-model --round r7` and the freeze call it). The v7 LM and r7p cells contribute only their R7_KINDS phases (their
    load_weights / warmup / baseline phases are not image rows and would move the image and pooled rows)."""
    ids = r7_train_cells(cat, frozen_configs_csv)
    sub = cat[cat["cell_id"].isin(ids)]
    tab = peaks_table(sub)
    if len(tab):
        new = tab["base_model"].astype(str).str.startswith(("lm_", "r7p_"))
        tab = tab[~new | tab["phase"].map(kind_of).isin(R7_KINDS)]
    df = peak_model(tab)
    if out is not None:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
    return df


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", action="append", help="catalogue source (repeatable), e.g. lockbox5, mission2")
    ap.add_argument("--cell", action="append", help="cell_id (repeatable)")
    ap.add_argument("--keep-ctx-read", action="store_true", help="keep the context-read samples (default: left out)")
    ap.add_argument("--out", required=True, help="CSV to write")
    a = ap.parse_args(argv)
    cat = data.catalogue()
    if a.source:
        cat = cat[cat["source"].isin(a.source)]
    if a.cell:
        cat = cat[cat["cell_id"].isin(a.cell)]
    if cat.empty:
        print("error: no cell matches --source / --cell", file=sys.stderr)
        return 1
    df = peaks_table(cat, drop_ctx_read=not a.keep_ctx_read)
    df.to_csv(a.out, index=False)
    print(f"{df['cell_id'].nunique()} cells, {len(df)} phase rows -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
