"""R8 bundle, blind and calibrated predictors, mission composer, and pre-measurement freeze.

Extends (never mutates) `r7freeze.R7Ctx` with R8 nested-selected Roofline power
(`PowerR8`), seen-model LOCO energy (`SeenModel`, conformal K=models or `max` fallback),
unseen-model blind predictor (`UnseenBlind`), R8 rules (`rules.json`), and strict
freeze-before-measure guards (P7-2 24h timing separation, holdout-2 pins, clean git).
"""

from __future__ import annotations

import copy
import dataclasses
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import pickle
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

import calibrated
import deploy
import lm
import lm_r8
import lockbox as lb
import lockbox4
import lockbox5
import lockbox6
import mission
import mode_a
import mode_a_models as mm
import peaks
import peaks_r8
import r7
import r7freeze
import r8
import r8data
import r8models
import r8seen
import runlog
import settings
import soak_r8
import static
import tables
import tiers
import tiers_r8

ROOT = settings.HERE.parent
HOST_DIR = ROOT / "host"

OUT_FROZEN = r8.OUT / "frozen"
OUT_FROZEN_LLM = r8.OUT / "frozen_llm"
AMENDMENT_MD = r8.OUT / "protocol_amendment.md"
PROTOCOL_MD = settings.HERE / "PROTOCOL.md"                           # analytics/PROTOCOL.md, as lockbox6.PROTOCOL_MD
MANIFEST = OUT_FROZEN / "lockbox7_frozen.json"
BUNDLE_DIR = "lockbox7_r8"
HOLDOUT_CHANGES = HOST_DIR / "r8_holdout2_changes.md"
MANIFESTS_DIR = HOST_DIR / "manifests_r8"

PERIPHERAL_CSV = r8.OUT / "peripheral_power_r8.csv"   # R7 rows + the Block 1d units (peripheral_r8.py); the R7 table stays frozen
CALIBRATION = r7.OUT / "p7" / "timing_calibration_p7.json"
LM_CALIBRATION = r8.OUT / "lm_timing_calibration.json"
LOCKBOX7_STATIC = settings.HERE / "lockbox7_static"
LOCKBOX7_OPGRAPH = settings.HERE / "lockbox7_opgraph"
FLOPS_L7_CSV = settings.HERE / "static_flops_l7.csv"
PARAMS_L7_CSV = settings.HERE / "static_params_l7.csv"

STATIC_DIRS = (
    LOCKBOX7_STATIC,
    r7freeze.LOCKBOX6_STATIC,
    *(r7freeze.HERE / d for d in r7freeze.FROZEN_STATIC_DIRS),
    settings.HERE / "static_v3",
)
DEFAULT_OP_GRAPH_DIRS = (LOCKBOX7_OPGRAPH, *r7freeze.op_graph_dirs())
FLOPS_CSVS = [static.FLOPS_CSV, static.FLOPS_R7_CSV, r7freeze.FLOPS_L6_CSV, FLOPS_L7_CSV]
PARAMS_CSVS = [static.PARAMS_R7_CSV, *r7freeze.FROZEN_PARAMS_EXTRA, r7freeze.PARAMS_L6_CSV, PARAMS_L7_CSV]

LM_TRAIN_STEMS_R8 = (
    "smollm2-135m",
    "smollm2-360m",
    "gemma-3-270m",
    "qwen2.5-0.5b",
    "tinyllama-1.1b",
    "danube3-500m",
    "llama-160m",
    "qwen3-0.6b",
    "gemma-3-1b",
    "qwen3-0.25b",
)
FORBIDDEN_TRAIN_PREFIXES = ("v1", "v2", "lockbox", "lockbox7", "mission4", "lmhold2")
FORBIDDEN_WORDING = ("sealed", "ruling 82")

_STATIC_DROP = {
    "config_key", "cell_id", "source", "cpu_mhz", "quant", "precision",
    "is_int8", "is_fp16", "threads", "batch", "fan_mode", "hooks",
    "energy_mJ", "latency_ms", "mean_P_W", "n_quantized_modules",
    "precision_bytes", "bytes_per_param", "q_macs", "q_share", "family",
}


@dataclasses.dataclass
class R8Ctx(r7freeze.R7Ctx):
    """R8 frozen context extending R7Ctx without removing or repurposing R7 fields."""

    power_r8: r8models.PowerR8 | None = None
    qcf_P: float = 0.0
    seen_r8: r8seen.SeenModel | None = None
    qcf_seen: float = 0.0
    unseen: r8seen.UnseenBlind | None = None
    rules: dict = dataclasses.field(default_factory=dict)
    int8_families: frozenset = dataclasses.field(default_factory=frozenset)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_rec(path: str | Path) -> dict:
    p = Path(path)
    return {"path": str(p), "sha256": runlog.file_hash(p)}


def _check_sha_rec(rec: dict, label: str = "") -> None:
    p = Path(rec["path"])
    if not p.is_file():
        raise lb.LockboxError(f"frozen artifact missing ({label or p.name}): {p}")
    got = runlog.file_hash(p)
    if got != rec["sha256"]:
        raise lb.LockboxError(f"{p.name} ({p}) changed since the freeze (sha256 mismatch)")


def norm_quant_r8(quant: str) -> str:
    """Normalise short host quant labels ('', 'int8s', 'int8d') to canonical quant strings."""
    q = str(quant or "fp32").strip().lower()
    return {"": "fp32", "int8s": "int8-static", "int8d": "int8-dynamic", "int8": "int8-static"}.get(q, q)


def _check_r8_sources(table: pd.DataFrame, where: str) -> None:
    if "source" not in table.columns:
        return
    srcs = set(table["source"].dropna().astype(str))
    bad = sorted(srcs & {"v1", "v2", "lockbox", "lockbox7", "mission4", "lmhold2"})      # pre-fix and holdout-2 sources
    if bad:
        raise lb.LockboxError(f"{where}: forbidden source(s) {bad} in R8 training table")


def data_valid_prefixes() -> tuple[str, ...]:
    return ()


def _extract_static_index(table: pd.DataFrame | None) -> pd.DataFrame:
    """Deduplicated (base_model, imgsz) static feature table preferring fp32 rows."""
    if table is None or len(table) == 0:
        return pd.DataFrame()
    if isinstance(table.index, pd.MultiIndex) and list(table.index.names) == ["base_model", "imgsz"]:
        return table.copy()
    t = table.copy()
    if "quant" in t.columns:
        t["_fp32_rank"] = (t["quant"].astype(str) != "fp32").astype(int)
        t = t.sort_values("_fp32_rank")
    t = t.drop_duplicates(["base_model", "imgsz"], keep="first")
    keep = [c for c in t.columns if c not in _STATIC_DROP and c not in ("_fp32_rank", "base_model", "imgsz", "variant")]
    idx = t.set_index(["base_model", "imgsz"])[keep]
    return idx


def _load_missing_static(missing: list[tuple[str, int]], dirs=STATIC_DIRS, flops_csvs=FLOPS_CSVS, params_csvs=PARAMS_CSVS) -> pd.DataFrame:
    """Load static features from layer tables + merged whole-model FLOPs/params CSVs."""
    feats = {}
    for m, sz in missing:
        for d in dirs:
            f = Path(d) / f"{m}_{sz}.csv"
            if f.is_file():
                feats[(m, sz)] = static.features_from_layer_table(pd.read_csv(f), batch=1)
                break
        else:
            raise lb.LockboxError(
                f"no static features for {m}@{sz}: not in table and missing {m}_{sz}.csv in {[str(d) for d in dirs]}"
            )
    st = pd.DataFrame.from_dict(feats, orient="index")
    st.index = pd.MultiIndex.from_tuples(st.index, names=["base_model", "imgsz"])
    st = st.sort_index()

    flops = r8data._merge_csv_col([Path(p) for p in flops_csvs if Path(p).is_file()], "macs_total")
    miss_fl = [k for k in st.index if k not in flops.index]
    if miss_fl:
        raise lb.LockboxError(f"no whole-model MAC count for {miss_fl[:3]}")
    st["macs_total"] = [float(flops.loc[k]) for k in st.index]
    st["macs_attn"] = np.maximum(0.0, st["macs_total"] - st["macs"])
    st["frac_attn"] = st["macs_attn"] / st["macs_total"]

    params = r8data._merge_csv_col([Path(p) for p in params_csvs if Path(p).is_file()], "params_total")
    miss_pt = [k for k in st.index if k not in params.index]
    if miss_pt:
        raise lb.LockboxError(f"no whole-model parameter count for {miss_pt[:3]}")
    st["params_layer"] = st["params"]
    st["params_total"] = [float(params.loc[k]) for k in st.index]
    st["params"] = st["params_total"]
    st["weight_bytes"] = 4.0 * st["params_total"]
    return st


def r8_feature_rows(configs, static_table: pd.DataFrame | None = None, *, dirs=STATIC_DIRS, rig: str = r7freeze.RIG) -> pd.DataFrame:
    """Build Mode A R8 feature rows for [(base_model, imgsz, cpu_mhz, quant)]."""
    cfgs = [(str(m), int(s), int(float(f)), norm_quant_r8(q)) for m, s, f, q in configs]
    bad = sorted({q for *_, q in cfgs} - {"fp32", "fp16", *r7freeze.TIMING_QUANTS})
    if bad:
        raise ValueError(f"r8_feature_rows: unknown quant {bad}")
    if not cfgs:
        raise ValueError("r8_feature_rows: no configurations")
    tbl = _extract_static_index(static_table)
    keys = sorted({(m, s) for m, s, *_ in cfgs})
    absent = [k for k in keys if k not in tbl.index]
    extra = _load_missing_static(absent, dirs=dirs) if absent else pd.DataFrame()
    rows = []
    for m, s, mhz, q in cfgs:
        src = tbl if (m, s) in tbl.index else extra
        feat = src.loc[(m, s)].drop(labels=["cell_id"], errors="ignore").to_dict()
        prec = tiers.precision_of_quant(q)
        rows.append({
            "base_model": m,
            "variant": m,
            "imgsz": s,
            "cpu_mhz": mhz,
            "quant": q,
            "n_quantized_modules": static.n_quantized_modules(feat, q),
            "rig": rig,
            **lockbox4.FIXED,
            **feat,
            "precision": prec,
            "family": mm.family_of(m),
        })
    t = tables.add_derived_columns(pd.DataFrame(rows), precision_bytes=True, share_basis="total")
    t.insert(0, "config_key", [tables.config_key(r) for _, r in t.iterrows()])
    return t


def threshold_from_slomo_r8(table: pd.DataFrame, slomo_df: pd.DataFrame, desc_train: pd.DataFrame) -> float:
    """Novelty distance threshold from S-LOMO `pred_E_M1_fp32only` passing models (MdAPE <= APPLICABLE_MDAPE)."""
    if len(desc_train) < 2:
        return float("inf")
    fp32_mask = table["quant"].astype(str) == "fp32"
    sub = table.loc[fp32_mask, ["base_model", "energy_mJ"]].copy()
    sub["pred"] = np.asarray(slomo_df.loc[fp32_mask, "pred_E_M1_fp32only"], float)
    sub = sub[np.isfinite(sub["pred"]) & (sub["energy_mJ"] > 0)]
    if sub.empty:
        return float("inf")
    sub["ape"] = np.abs(sub["pred"] / sub["energy_mJ"] - 1.0)
    md = sub.groupby("base_model")["ape"].median()
    passing = [m for m, val in md.items() if float(val) < mode_a.APPLICABLE_MDAPE and m in desc_train.index]
    models = sorted(desc_train.index)
    if not passing:
        passing = models
    dists = [
        mm.novelty_distance(desc_train, m, [o for o in models if o != m])
        for m in passing
    ]
    return float(max(dists)) if dists else float("inf")


def _r7_compat_wrappers(power_r8: r8models.PowerR8, qcf_P: float, seen_r8: r8seen.SeenModel, qcf_seen: float, unseen: r8seen.UnseenBlind):
    """Thin read-only adapters preserving `R7Ctx.seen`, `R7Ctx.new`, `R7Ctx.power` without running R7 fits."""

    class _SeenEnergyAdapter:
        def predict(self, df):
            return seen_r8.predict(df)

    class _SeenLatAdapter:
        def predict(self, df):
            return unseen.predict_latency(df)

    class _UnseenEnergyAdapter:
        def predict(self, df):
            return unseen.predict_energy(df)

    class _PowerAdapter:
        def predict(self, df):
            return power_r8.predict(df)

    seen_dict = {
        "energy_mJ": {"model": _SeenEnergyAdapter(), "qcf": float(qcf_seen), "qcf_physics": float(qcf_seen)},
        "latency_ms": {"model": _SeenLatAdapter(), "qcf": float(qcf_seen), "qcf_physics": float(qcf_seen)},
    }
    new_band = unseen.band("all")
    new_dict = {
        "energy_mJ": {"model": _UnseenEnergyAdapter(), "qcf": float(new_band), "qcf_physics": float(new_band)},
        "latency_ms": {"model": _SeenLatAdapter(), "qcf": float(new_band), "qcf_physics": float(new_band)},
    }
    return seen_dict, new_dict, (_PowerAdapter(), float(qcf_P))


# ------------------------------------------------------------------ fix round 1, item A: R8 mission-side builders

def check_sources_r8(sources, what: str) -> None:
    """LockboxError when `sources` holds a pre-fix source (`r7freeze.PREFIX_SOURCES`) or a holdout-2 source (`r8data.HOLDOUT2_SOURCES`).
    lockbox6, mission3 and lmhold are R7 holdouts that R8 trains on, so `r7freeze._check_sources` cannot be used here."""
    bad = sorted(set(sources) & (set(r7freeze.PREFIX_SOURCES) | set(r8data.HOLDOUT2_SOURCES)))
    if bad:
        raise lb.LockboxError(f"{what}: sources {bad} are pre-fix or holdout-2 data and never train the R8 bundle")


def train_idle_table_r8(cat: pd.DataFrame, der: pd.DataFrame, ok: set, sources=r8data.R8_TRAIN_SOURCES) -> pd.DataFrame:
    """`r7freeze.train_idle_table_r7`'s rule over the R8 training `sources`: QC-primary cells (`ok`) with a finite `baseline_W`, one
    baseline per cell, a v7 cell only when it is a P0 record cell, `deploy._idle_aggregate` by (rig, cpu_key, fan_mode)."""
    check_sources_r8(sources, "train_idle_table_r8")
    base = der.drop_duplicates("cell_id")[["cell_id", "baseline_W"]]
    c = cat[cat["source"].isin(sources) & cat["cell_id"].isin(ok)]
    v7 = c[c["source"] == r7.SOURCE]
    if len(v7):
        st = r7.record_status(r7.v7_cells(v7), r7.load_exclusions())
        c = c[~c["cell_id"].isin(set(v7["cell_id"]) - set(st.loc[st["status"] == "record", "cell_id"]))]
    c = c.merge(base, on="cell_id")
    c = c[np.isfinite(c["baseline_W"].astype(float))].copy()
    if c.empty:
        raise lb.LockboxError(f"no QC-primary cell of {tuple(sources)} has a baseline: the idle table is empty")
    c["cpu_key"] = [deploy.cpu_key(r) for _, r in c.iterrows()]
    return deploy._idle_aggregate(c)


def cold_start_model_r8(cat: pd.DataFrame, der: pd.DataFrame, table: pd.DataFrame, ok: set, sources=r8data.R8_TRAIN_SOURCES) -> mission.LoadModel:
    """`r7freeze.cold_start_model_r7`'s rule on the R8 table's cells: the `load_weights` / `first:forward` phases of every `ok` cell of
    `r7.deploy_cells(cat, sources, models = base models of table)`, the parameter count of its configuration from `table`, then
    `mission.LoadModel.fit`. `der` is not read (`ok` is already derived from it)."""
    check_sources_r8(sources, "cold_start_model_r8")
    models = tuple(sorted(set(table["base_model"].astype(str))))
    cells = r7.deploy_cells(cat, sources=sources, models=models)
    cells = cells[cells["cell_id"].isin(ok)].reset_index(drop=True)
    tab = table.drop_duplicates("config_key").set_index("config_key")
    keys = [tables.config_key(r) for _, r in cells.iterrows()]
    pe = {c: mission.cell_phase_energy(p) for c, p in zip(cells["cell_id"], cells["path"])}
    params = {c: float(tab.loc[k, "params"]) if k in tab.index else float("nan") for c, k in zip(cells["cell_id"], keys)}
    lr = mission.load_rows(cells, pe, params)
    if lr.empty:
        raise lb.LockboxError("cold_start_model_r8: no cell of the R8 sources has load_weights phases")
    lr = lr[np.isfinite(lr["params"])].reset_index(drop=True)
    if lr.empty:
        raise lb.LockboxError("cold_start_model_r8: no load row has a parameter count in the R8 table")
    return mission.LoadModel.fit(lr)


def fit_swap_idle_r8(cat: pd.DataFrame, idle: pd.DataFrame, params: dict, sources=r8data.R8_MISSION_SOURCES) -> tuple:
    """`r7freeze.fit_swap_idle_r7`'s body over the aligned mission cells of `sources`: (swap model, idle-decay model, mission cells,
    swap rows, idle rows). LockboxError for a pre-fix / holdout-2 source or when there are no swap or no idle phases."""
    check_sources_r8(sources, "fit_swap_idle_r8")
    mc = lockbox5.mission_cells(cat, sources)
    sw, ir = mission.swap_rows(mc, params), mission.idle_rows(mc, idle)
    if sw.empty or ir.empty:
        raise lb.LockboxError("the mission cells of the R8 mission sources have no swap or no idle phases to fit the swap and idle models on")
    return mission.LoadModel.fit(mission.swap_training(sw)), mission.IdleModel.fit(ir), mc, sw, ir


def composers_r8(cat: pd.DataFrame, der: pd.DataFrame, table: pd.DataFrame, ok: set) -> dict:
    """The mission-side models of the R8 bundle (mirror of `lockbox6._composers`): idle table, cold-start, swap and idle-decay models, fan
    offsets (no pre-fix and no holdout-2 cell), harness share per rig, and the swap-fit bookkeeping."""
    idle = train_idle_table_r8(cat, der, ok)
    ld = cold_start_model_r8(cat, der, table, ok)
    sw, im, mc, swr, _ = fit_swap_idle_r8(cat, idle, mission.table_params(table))
    keep = cat[~cat["source"].isin(set(r7freeze.PREFIX_SOURCES) | set(r8data.HOLDOUT2_SOURCES))]
    offsets = deploy.fan_offsets(deploy.cell_table(keep, der, pd.DataFrame({"cell_id": sorted(ok), "primary": True})))
    share = {}
    for rig in mission.RIGS:
        try:
            share[rig] = mission.harness_share(rig, table)
        except ValueError:
            pass
    return {"idle": idle, "load_model": ld, "swap_model": sw, "idle_model": im, "offsets": offsets, "share": share,
            "swap_cells": sorted(mc["cell_id"]), "swap_rows": len(swr), "idle_describe": im.describe()}


def _ensure_family(df: pd.DataFrame) -> pd.DataFrame:
    if "family" in df.columns:
        return df
    out = df.copy()
    out["family"] = [mm.family_of(m) for m in out["base_model"]]
    return out


def fit_ctx_r8(
    table: pd.DataFrame,
    desc_train: pd.DataFrame | None,
    rules: dict,
    calibration: dict | None = None,
    *,
    lm_table: pd.DataFrame | None = None,
    static_table: pd.DataFrame | None = None,
    trained_classes: frozenset | None = None,
    op_graph_dirs=None,
    nested_p: r8models.NestedPower | None = None,
    slomo_df: pd.DataFrame | None = None,
    nest_loco: r8seen.NestedLoco | None = None,
    rig: str = r7freeze.RIG,
) -> R8Ctx:
    """Fit the R8 power, seen-model LOCO, and unseen blind predictors into an `R8Ctx`.

    `calibration` (default: the image timing calibration file `CALIBRATION`) and `trained_classes` (default: the op classes of the Pi profiles
    under `lockbox6.R6OPS_DIR()`) are required inputs: a missing file or folder, or an empty set, raises `lb.LockboxError`."""
    del lm_table  # LM is loaded/refitted cleanly through `lm_r8.load_lm_r8`
    if calibration is None:
        if not Path(CALIBRATION).is_file():
            raise lb.LockboxError(f"image timing calibration is missing: {CALIBRATION}")
        calibration = calibrated.load_timing_calibration(CALIBRATION)
    if trained_classes is None:
        ops_dir = Path(lockbox6.R6OPS_DIR())
        if not ops_dir.is_dir():
            raise lb.LockboxError(f"op-class profile folder is missing: {ops_dir}")
        trained_classes = r7freeze.trained_op_classes(ops_dir)
    if not len(trained_classes):
        raise lb.LockboxError("the set of trained op classes is empty")
    _check_r8_sources(table, "fit_ctx_r8")
    t = _ensure_family(table)
    st_idx = _extract_static_index(static_table if static_table is not None else t)
    if desc_train is None:
        desc_train = static.model_descriptor(st_idx)

    nest_p = nested_p if nested_p is not None else r8models.nested_power(t)
    final_p_var = r8models.select_final(t)
    power_r8 = r8models.PowerR8().fit(t, final_p_var)
    qcf_P = float(nest_p.groups["all"]["qcf"])

    slomo = slomo_df if slomo_df is not None else r8seen.slomo_blind(t, nest_p)
    loco = nest_loco if nest_loco is not None else r8seen.nested_loco(t)
    seen_var = r8seen.select_final_loco(t)
    seen_r8 = r8seen.fit_seen(t, seen_var)

    if str(rules["seen_band"]) == "max":
        d_loco = r8seen._prepare_loco(t)
        ye_te = d_loco.y_e[d_loco.pool_list]
        bm_te = d_loco.bm_t4[d_loco.pool_list]
        log_nest = np.abs(np.log(ye_te / np.asarray(loco.pred, float)))
        qcf_seen = float(r8seen.seen_conformal(log_nest, bm_te, loco.k_models, method="max"))
    else:
        qcf_seen = float(loco.qcf_oof_m)

    unseen = r8seen.UnseenBlind().fit(t, slomo_frame=slomo)
    threshold = threshold_from_slomo_r8(t, slomo, desc_train)

    fp32 = t[t["quant"].astype(str) == "fp32"]
    macs_src = fp32 if len(fp32) else t
    macs_range = (float(macs_src["macs"].min()), float(macs_src["macs"].max()))

    cal = dict(calibration)
    dirs = tuple(str(d) for d in (op_graph_dirs if op_graph_dirs is not None else DEFAULT_OP_GRAPH_DIRS))
    int8_rows = t[t["quant"].astype(str) != "fp32"] if "is_int8" not in t.columns else t[t["is_int8"].to_numpy(int) == 1]
    int8_families = frozenset(
        (tiers.family_of(str(r.base_model)), norm_quant_r8(str(r.quant)))
        for r in int8_rows.itertuples()
        if tiers.precision_of_quant(norm_quant_r8(str(r.quant))) == "int8"
    )
    seen_w, new_w, pwr_w = _r7_compat_wrappers(power_r8, qcf_P, seen_r8, qcf_seen, unseen)

    return R8Ctx(
        seen=seen_w,
        new=new_w,
        train_models=sorted(set(t["base_model"].astype(str))),
        desc_train=desc_train,
        threshold=float(threshold),
        macs_range=macs_range,
        calibration=cal,
        power=pwr_w,
        static_table=st_idx,
        trained_classes=frozenset(trained_classes),
        op_graph_dirs=dirs,
        rig=rig,
        power_r8=power_r8,
        qcf_P=qcf_P,
        seen_r8=seen_r8,
        qcf_seen=qcf_seen,
        unseen=unseen,
        rules=dict(rules),
        int8_families=int8_families,
    )


def blind_per_image_r8(ctx: R8Ctx, keys, cpu_mhz) -> tuple[dict, pd.DataFrame]:
    """Blind predictions using `SeenModel` (+/- qcf_seen) for training models and `UnseenBlind` (+/- group qcf) otherwise."""
    mhz = r7freeze._mhz(cpu_mhz)
    keys = sorted({r7freeze._key(k) for k in keys})
    feats = r8_feature_rows([(m, s, mhz, q) for m, s, q in keys], ctx.static_table, rig=ctx.rig)
    nov = lb.novelty_by_model(r7freeze._descriptor(ctx.desc_train, feats), feats["base_model"], ctx.train_models)

    pred_seen_e = np.asarray(ctx.seen_r8.predict(feats), float)
    pred_unseen_e = np.asarray(ctx.unseen.predict_energy(feats), float)
    pred_lat = np.asarray(ctx.unseen.predict_latency(feats), float)

    lo_m, hi_m = ctx.macs_range
    out = {}
    for i, r in enumerate(feats.itertuples()):
        is_seen = r.base_model in ctx.train_models
        if is_seen:
            e = float(pred_seen_e[i])
            q = float(ctx.qcf_seen)
        else:
            e = float(pred_unseen_e[i])
            grp = "vit" if tiers.family_of(r.base_model) in r7freeze.VIT_FAMILIES else "core"
            q = float(ctx.unseen.band(grp))
        l = float(pred_lat[i])
        ext = not (lo_m <= float(r.macs) <= hi_m)
        flagged = bool((not is_seen and nov[r.base_model] > ctx.threshold) or ext)
        out[r7freeze._row_key(r)] = mission.PerImage(
            e, e * math.exp(-q), e * math.exp(q),
            l, l * math.exp(-q), l * math.exp(q),
            flagged, float(nov[r.base_model]), "blind",
        )
    return out, feats


def predict_per_image_calibrated_r8(ctx: R8Ctx, keys, cpu_mhz, timings: dict, calibration: dict | None = None) -> tuple[dict, dict]:
    """Calibrated predictions: E = (cal timing) * power_r8.predict(row), band = hypot(qcf_P, log1p(rel))."""
    cal = calibration if calibration is not None else ctx.calibration
    mhz = r7freeze._mhz(cpu_mhz)
    have = sorted({r7freeze._key(k) for k in keys if r7freeze._key(k) in timings})
    notes = {"flags": list(cal.get("flags", [])), "calibration_sha256": cal.get("sha256"), "sources": {}}
    if not have:
        return {}, notes
    blind, feats = blind_per_image_r8(ctx, have, mhz)
    P = {r7freeze._row_key(r): float(x) for r, x in zip(feats.itertuples(), ctx.power_r8.predict(feats))}
    off = float(cal.get("offset_ms", 0.0))
    out = {}
    for k in have:
        r = timings[k]
        t = float(r.t_mean_ms) * float(cal["scale"]) + off
        rel = float(cal["rel"])
        name = f"{k[0]}@{k[1]}" + ("" if k[2] == "fp32" else f" {k[2]}")
        if r.clock_mhz != mhz:
            f_src = r8_feature_rows([(k[0], k[1], r.clock_mhz, k[2])], ctx.static_table, rig=ctx.rig)
            f_dst = r8_feature_rows([(k[0], k[1], mhz, k[2])], ctx.static_table, rig=ctx.rig)
            t *= float(ctx.unseen.predict_latency(f_dst)[0]) / max(float(ctx.unseen.predict_latency(f_src)[0]), 1e-9)
            flag = f"{name}: clock-transferred latency (timed at {r.clock_mhz} MHz)"
            if cal.get("transfer_rel") is not None:
                rel, flag = float(cal["transfer_rel"]), flag + " (band from the measured transfer spread)"
            notes["flags"].append(flag)
        qt = math.log1p(rel)
        q = math.hypot(float(ctx.qcf_P), qt)
        e = t * P[k]
        b = blind[k]
        out[k] = mission.PerImage(
            e, e * math.exp(-q), e * math.exp(q),
            t, t * math.exp(-qt), t * math.exp(qt),
            b.flagged, b.novelty, "calibrated",
        )
        if b.flagged:
            notes["flags"].append(f"{name}: calibrated latency, but power is extrapolated (novel model or MACs outside training)")
        notes["sources"][k] = {"source": r.source, "sha256": r.sha256}
    return out, notes


def predict_per_image_r8(ctx: R8Ctx, keys, cpu_mhz, rules: dict, timings: dict | None = None, request: str = "spec") -> tuple:
    """Tiered per-image quotes matching R7 4-tuple return `(out, feats, tier_of, unrestricted)` via `tiers_r8.tier_of_r8`."""
    if request not in ("spec", "timed"):
        raise ValueError(f"request must be 'spec' or 'timed', got {request!r}")
    keys = sorted({r7freeze._key(k) for k in keys})
    timed = request == "timed"
    recs = dict(timings or {}) if timed else {}
    unrestricted, feats = blind_per_image_r8(ctx, keys, cpu_mhz)
    if recs:
        cal, _ = predict_per_image_calibrated_r8(ctx, keys, cpu_mhz, recs)
        unrestricted = {**unrestricted, **cal}
    base_tctx = r7freeze.tier_context(ctx, rules, recs)
    tctx = tiers_r8.tier_context_r8(base_tctx, rules, ctx.int8_families, recs)
    macs = {r7freeze._row_key(r): float(r.macs) for r in feats.itertuples()}
    lo, hi = ctx.macs_range
    tier_of, out = {}, {}
    for k in keys:
        pi, m = unrestricted[k], macs[k]
        ext = (m == m) and not (lo <= m <= hi) and pi.novelty <= ctx.threshold
        req = tiers.Request(
            model=k[0], imgsz=k[1], quant=k[2], macs=m,
            novel=bool(pi.flagged) and not ext, op_graph=r7freeze._op_graph(ctx, k[0], k[1]),
        )
        t = tiers_r8.tier_of_r8(req, tctx, timed=timed)
        tier_of[k] = t
        if t.tier != tiers.REFUSE:
            out[k] = r7freeze.widen(pi, rules["margin"]) if t.tier == tiers.WIDE else pi
    return out, feats, tier_of, unrestricted


def _lm_with_r7_meta(lm_model):
    """The LM model as `tiers.lm_context` reads it: `LMR8Model.r7_meta_` aliases `r8_meta_`, so the model is used as is. A model with no
    schema metadata is an error, never a default."""
    if lm_model is not None and lm_model.r7_meta_ is None:
        raise lb.LockboxError("the LM model has no r8_meta_: load it with lm_r8.load_lm_r8")
    return lm_model


def _widen_mission_band(res: dict, margin: float) -> dict:
    e = float(res["E_J"])
    spread = float(margin) * e
    out = {**res}
    out["lo_J"] = min(float(res["lo_J"]), e - spread)
    out["hi_J"] = max(float(res["hi_J"]), e + spread)
    return out


def _compose_pre_soak_r8(
    profile: dict,
    bundle: dict,
    timings: dict | None,
    request: str,
    lm,
    lm_timings: dict | None,
    llm_blind_candidate: bool,
) -> dict:
    """The composition of `predict_mission_r8` up to (not including) the soak factor and the D3 = B widening: one code path for the
    freeze's mission predictions and for the soak exit check. Returns `{"res", "prof", "phase_tiers", "mt", "pimg", "rules"}`."""
    if request not in ("spec", "timed"):
        raise ValueError(f"request must be 'spec' or 'timed', got {request!r}")
    ctx, rl = bundle["ctx"], bundle["rules"]
    prof = {**profile, "phases": mission.expand_repeats(profile["phases"])}
    mission.validate_profile(prof)
    offsets = bundle.get("offsets")
    phases, mhz = prof["phases"], prof["cpu_mhz"]
    fan_refuse = {i: r7freeze.FAN_REFUSE for i in range(len(phases))} if prof["fan_mode"] != "full" else {}
    if not fan_refuse:
        lockbox4.check_offsets(prof, offsets)

    timed = request == "timed"
    recs, lmt = (dict(timings or {}), dict(lm_timings or {})) if timed else ({}, {})
    lm_eff = _lm_with_r7_meta(lm)
    lm_rec = (bundle.get("calibration") or {}).get("lm")
    if lm_rec and lmt:
        bad = sorted({
            str(r.calibration_sha256)[:12]
            for r in lmt.values()
            if r.calibration_sha256 != lm_rec["sha256"]
        })
        if bad:
            raise lb.LockboxError(f"lm_timings carry calibration sha256 {bad}, not frozen {lm_rec['sha256'][:12]}")

    base_ctx = r7freeze.tier_context(ctx, rl, recs)
    lm_fields = tiers.lm_context(lm_eff, lmt, mhz)
    extra_support = r7freeze.lm_support_fields(sorted({m for m, _ in lm_eff.seen_})) if llm_blind_candidate else {}
    base_ctx = dataclasses.replace(base_ctx, **lm_fields, **extra_support)
    tctx = tiers_r8.tier_context_r8(base_ctx, rl, ctx.int8_families, recs)

    # tiers_r8.tier_of_r8 decides int8 / fp16 / threads / batch / timing precisions directly
    refuse = dict(fan_refuse)
    mph = [i for i, p in enumerate(phases) if p["kind"] in mission.MODEL_KINDS and i not in refuse]
    keys = sorted({r7freeze._q7(phases[i]) for i in mph})
    quoted, feats, tier_of, _ = predict_per_image_r8(ctx, keys, mhz, rl, recs, request) if keys else ({}, pd.DataFrame(), {}, {})

    quote, blind = {}, set()
    for i in mph:
        ph = phases[i]
        odd = int(ph.get("threads", 4)) != 4 or int(ph.get("batch", 1)) != 1
        quote[i] = tiers_r8.tier_of_r8(tiers.request_of(ph), tctx, timed=timed) if odd else tier_of[r7freeze._q7(ph)]

    for i, ph in enumerate(phases):
        if ph["kind"] != "generate" or i in fan_refuse:
            continue
        req = tiers.request_of(ph)
        if (
            llm_blind_candidate
            and tctx.lm_has_data
            and tctx.lm_pinned
            and req.profile_rates == 0
            and (req.model, req.seq, req.quant) not in tctx.lm_timings
        ):
            quote[i] = tiers.llm_blind_support(req.model, req.quant, req.seq, mhz, tctx, req.threads, req.batch)
            if quote[i].tier != tiers.REFUSE:
                blind.add(i)
        else:
            quote[i] = tiers_r8.tier_of_r8(req, tctx, timed=timed)

    phase_tiers, refuse = tiers.tier_records(refuse, quote)
    live = [(i, p) for i, p in enumerate(phases) if i not in refuse]
    skip = {**refuse, **{i: "blind candidate" for i in blind}}
    rated, lm_flags = tiers.with_lm_rates(phases, tctx, skip)
    prof = {**prof, "phases": rated}
    info = {r7freeze._row_key(r): r for r in feats.itertuples()}
    pimg = {mission.phase_key(p): quoted[r7freeze._q7(p)] for _, p in live if p["kind"] in mission.MODEL_KINDS and r7freeze._q7(p) in quoted}

    def priced(kinds, mdl):
        out = {}
        for _, p in live:
            if p["kind"] in kinds:
                r = info[r7freeze._q7(p)]
                out[mission.phase_key(p)] = mdl.predict(
                    p["model"], int(p["imgsz"]), r.precision, mhz,
                    params=float(r.params), weight_bytes=float(r.weight_bytes),
                )
        return out

    import peripheral

    r6_idle = bundle.get("r6_idle")
    res = mission.compose(
        prof, pimg, priced(mission.LOAD_KINDS, bundle["load_model"]),
        lockbox4.idle_for(bundle["idle"], {**prof, "fan_mode": "full"} if fan_refuse else prof, offsets),
        offsets if prof["fan_mode"] != "full" and not fan_refuse else None,
        soak=None,
        swaps=priced(("swap",), bundle["swap_model"]),
        idle_model=bundle["idle_model"],
        lm=lm_eff,
        peripheral=bundle.get("peripheral"),
        refuse=refuse,
        wifi_idle_W=peripheral.r6_idle_full_W(r6_idle, mhz) if r6_idle is not None else float("nan"),
        wifi_associated=any(p["kind"] == "radio" for p in phases),
    )
    res["flags"] += lm_flags
    if recs and any(k in recs for k in keys):
        res["flags"] += [f for f in predict_per_image_calibrated_r8(ctx, keys, mhz, recs)[1]["flags"] if f not in res["flags"]]
    if any(t.tier == tiers.WIDE for i, t in phase_tiers.items() if prof["phases"][i]["kind"] in mission.MODEL_KINDS and i not in refuse):
        res["flags"].append(r7freeze.WIDE_FLAG)

    tiered = {i: t for i, t in phase_tiers.items() if prof["phases"][i]["kind"] in mission.MODEL_KINDS or prof["phases"][i]["kind"] == "generate"}
    mt = r7freeze.mission_tier(tiered, res["complete"]) if tiered else None
    return {"res": res, "prof": prof, "phase_tiers": phase_tiers, "mt": mt, "pimg": pimg, "rules": rl}


def mission_energy_no_soak_r8(profile: dict, ctx: R8Ctx, composers: dict, timings: dict | None = None, request: str = "spec") -> float:
    """`E_J` of a vision mission composed exactly as `predict_mission_r8` composes it, before `soak_r8.apply_soak` (the soak factor is
    fitted on these energies and later scales the freeze's predictions). `composers`: the `composers_r8` dict. Raises when a phase cannot
    be priced (an incomplete composition has no point energy)."""
    st = _compose_pre_soak_r8(profile, {"ctx": ctx, "rules": ctx.rules, **composers}, timings, request, None, None, False)
    if not st["res"]["complete"]:
        raise lb.LockboxError(f"mission {profile.get('name')!r} cannot be composed: {st['res'].get('flags')}")
    return float(st["res"]["E_J"])


def predict_mission_r8(
    profile: dict,
    bundle: dict,
    timings: dict | None = None,
    request: str = "spec",
    lm=None,
    lm_timings: dict | None = None,
    llm_blind_candidate: bool = False,
) -> dict:
    """Compose a mission under R8 rules (`tiers_r8.tier_of_r8`, `soak_r8.apply_soak` / D3=B wide scope, `LMR8Model`)."""
    st = _compose_pre_soak_r8(profile, bundle, timings, request, lm, lm_timings, llm_blind_candidate)
    res, prof, phase_tiers, mt, pimg, rl = st["res"], st["prof"], st["phase_tiers"], st["mt"], st["pimg"], st["rules"]
    reason = ""
    if rl["soak_enabled"] and res["duration_s"] > soak_r8.SOAK_SCOPE_S:
        sm = bundle.get("soak_model")
        if sm is None:
            raise lb.LockboxError("soak_enabled is True for mission > 1800 s, but bundle has no soak_model")
        res = soak_r8.apply_soak(res, sm)
    elif (scope_why := soak_r8.scope_reason(res["duration_s"], bool(rl["soak_enabled"]))) is not None:
        reason = scope_why
        if scope_why not in res["flags"]:
            res["flags"].append(scope_why)
        if mt != tiers.REFUSE:
            mt = tiers.WIDE
            res = _widen_mission_band(res, float(rl["margin"]))
            if r7freeze.WIDE_FLAG not in res["flags"]:
                res["flags"].append(r7freeze.WIDE_FLAG)

    sh = (bundle.get("share") or {}).get(prof["rig"])
    res.update({
        "profile": prof,
        "per_image": pimg,
        "tiers": tiers.tiers_result(phase_tiers),
        "mission_tier": mt,
        "reason": reason,
        "group": r7freeze.mission_group(prof["phases"]),
        "harness_share": sh,
        "board_J": mission.board(res["E_J"], sh) if sh is not None else None,
    })
    return res


def peripheral_reproducible_r8(res: dict, peripheral: pd.DataFrame | None, rules: dict | None = None) -> bool:
    """True when every camera/radio phase in `res['profile']` resolves to a reproducible row."""
    if peripheral is None:
        return False
    prof = res["profile"] if "profile" in res else res
    mhz = prof["cpu_mhz"]
    rmap = (rules or {}).get("peripheral_reproducible") or {}
    for ph in prof["phases"]:
        if ph["kind"] in ("camera", "radio"):
            prow = mission.peripheral_row(peripheral, ph, mhz)
            if prow is None:
                return False
            key = r7freeze.phase_unit_key(peripheral, ph, mhz)
            if key in rmap:
                if not rmap[key]:
                    return False
            elif "reproducible" in prow.index and not bool(prow["reproducible"]):
                return False
    return True


def _pickle_r8(obj, name: str, models_dir=None) -> dict:
    d = Path(models_dir) if models_dir is not None else settings.derived_dir() / "models" / BUNDLE_DIR
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{name}.pkl"
    data = pickle.dumps(obj)
    p.write_bytes(data)
    return {"path": str(p), "sha256": _sha256_bytes(data)}


def save_bundle_r8(bundle: dict, models_dir=None) -> dict:
    """Pickle R8 models/tables and return manifest records for `lockbox7_frozen.json`."""
    ctx: R8Ctx = bundle["ctx"]
    out: dict = {
        "threshold": float(ctx.threshold),
        "macs_range": [float(x) for x in ctx.macs_range],
        "rig": ctx.rig,
        "rules": bundle["rules"],
        "power_r8": {**_pickle_r8(ctx.power_r8, "power_r8", models_dir), "qcf_P": float(ctx.qcf_P)},
        "seen_r8": {**_pickle_r8(ctx.seen_r8, "seen_r8", models_dir), "qcf_seen": float(ctx.qcf_seen)},
        "unseen": {**_pickle_r8(ctx.unseen, "unseen", models_dir), "bands": dict(ctx.unseen.bands_)},
    }
    for k in ("load_model", "swap_model", "idle_model"):
        out[k] = _pickle_r8(bundle[k], k, models_dir)
    if bundle.get("soak_model") is not None:
        out["soak_model"] = _pickle_r8(bundle["soak_model"], "soak_model", models_dir)
    parts = {
        "train_models": list(ctx.train_models),
        "desc_train": ctx.desc_train,
        "static_table": ctx.static_table,
        "trained_classes": frozenset(ctx.trained_classes),
        "op_graph_dirs": [str(d) for d in ctx.op_graph_dirs],
        "idle": bundle["idle"],
        "offsets": bundle["offsets"],
        "harness_share": bundle["share"],
        "r6_idle": bundle.get("r6_idle"),
        "int8_families": frozenset(ctx.int8_families),
    }
    out["bundle"] = _pickle_r8(parts, "bundle_r8", models_dir)
    cal = bundle.get("calibration") or {}
    out["calibration"] = {"image": dict(ctx.calibration), "image_file": cal.get("image_file"), "lm": cal.get("lm")}
    for k, src in (("peak_model", "peak_model_file"), ("peripheral", "peripheral_file"), ("inputs", "inputs")):
        if bundle.get(src) is not None:
            out[k] = bundle[src]
    return out


def _collect_manifest_records(man: dict) -> list[tuple[str, dict]]:
    recs: list[tuple[str, dict]] = []
    for k in ("power_r8", "seen_r8", "unseen", "load_model", "swap_model", "idle_model", "soak_model", "bundle"):
        if k in man and isinstance(man[k], dict) and "path" in man[k]:
            recs.append((k, man[k]))
    for k in ("peak_model", "peripheral", "rules_json", "table", "exit_checks", "matrix_r8h", "protocol_amendment"):
        if k in man and isinstance(man[k], dict) and "path" in man[k]:
            recs.append((k, man[k]))
    cal = man.get("calibration") or {}
    for k in ("image_file", "lm"):
        if cal.get(k):
            recs.append((f"calibration.{k}", cal[k]))
    for k, v in (man.get("inputs") or {}).items():
        if isinstance(v, dict) and "path" in v:
            recs.append((f"inputs.{k}", v))
    for k, v in (man.get("predictions") or {}).items():
        if isinstance(v, dict) and "path" in v:
            recs.append((f"predictions.{k}", v))
    for k, v in (man.get("manifests_r8") or {}).items():
        if isinstance(v, dict) and "path" in v:
            recs.append((f"manifests_r8.{k}", v))
    for k, v in (man.get("hf_configs") or {}).items():
        if isinstance(v, dict) and "path" in v:
            recs.append((f"hf_configs.{k}", v))
    return recs


def load_bundle_r8(manifest=None) -> dict:
    """Verify every recorded sha256 in `lockbox7_frozen.json`, then unpickle and return the R8 bundle."""
    mp = Path(manifest or MANIFEST)
    if not mp.is_file():
        raise lb.LockboxError(f"R8 bundle not frozen ({mp} does not exist)")
    man = json.loads(mp.read_text())
    for req_k in ("rules", "bundle", "power_r8", "seen_r8", "unseen", "peak_model", "peripheral"):
        if req_k not in man:
            raise lb.LockboxError(f"{mp} lacks {req_k!r}: incomplete R8 freeze manifest")
    for label, rec in _collect_manifest_records(man):
        _check_sha_rec(rec, label)

    parts = lockbox4._load_pickle(man["bundle"])
    power_r8 = lockbox4._load_pickle(man["power_r8"])
    seen_r8 = lockbox4._load_pickle(man["seen_r8"])
    unseen = lockbox4._load_pickle(man["unseen"])
    qcf_P = float(man["power_r8"]["qcf_P"])
    qcf_seen = float(man["seen_r8"]["qcf_seen"])
    seen_w, new_w, pwr_w = _r7_compat_wrappers(power_r8, qcf_P, seen_r8, qcf_seen, unseen)
    cal = man.get("calibration") or {}
    ctx = R8Ctx(
        seen=seen_w,
        new=new_w,
        train_models=parts["train_models"],
        desc_train=parts["desc_train"],
        threshold=float(man["threshold"]),
        macs_range=tuple(man["macs_range"]),
        calibration=dict(cal.get("image") or {}),
        power=pwr_w,
        static_table=parts["static_table"],
        trained_classes=frozenset(parts["trained_classes"]),
        op_graph_dirs=tuple(parts["op_graph_dirs"]),
        rig=man.get("rig", r7freeze.RIG),
        power_r8=power_r8,
        qcf_P=qcf_P,
        seen_r8=seen_r8,
        qcf_seen=qcf_seen,
        unseen=unseen,
        rules=man["rules"],
        int8_families=frozenset(parts.get("int8_families", ())),
    )
    peak = peaks.load_peak_model(man["peak_model"]["path"], explicit=True)
    peri = pd.read_csv(man["peripheral"]["path"])
    soak_mdl = lockbox4._load_pickle(man["soak_model"]) if "soak_model" in man else None
    return {
        "ctx": ctx,
        "load_model": lockbox4._load_pickle(man["load_model"]),
        "swap_model": lockbox4._load_pickle(man["swap_model"]),
        "idle_model": lockbox4._load_pickle(man["idle_model"]),
        "soak_model": soak_mdl,
        "idle": parts["idle"],
        "offsets": parts["offsets"],
        "share": parts["harness_share"],
        "r6_idle": parts.get("r6_idle"),
        "rules": man["rules"],
        "calibration": {"image": ctx.calibration, "lm": cal.get("lm")},
        "peak_model": peak,
        "peripheral": peri,
        "man": man,
    }


def load_lm_calibration_r8(path: str | Path | None = None) -> dict:
    """Load LM timing calibration JSON, raising LockboxError if missing or malformed."""
    p = Path(LM_CALIBRATION if path is None else path)
    if not p.is_file():
        raise lb.LockboxError(f"LM timing calibration missing: {p}")
    try:
        return lm.load_lm_timing_calibration(p)
    except Exception as exc:
        raise lb.LockboxError(f"invalid LM timing calibration {p}: {exc}") from exc


def load_lm_timings_r8(paths, notes: list | None, lm_cal_path: str | Path | None = None) -> dict:
    """Load LM timing files mapped through `load_lm_calibration_r8`."""
    cal = load_lm_calibration_r8(lm_cal_path)
    return lm.load_lm_timing(paths, notes, calibration=cal)


def check_clean_git(repo_root: str | Path | None = None) -> None:
    """Refuse when working tree has uncommitted or untracked changes under analytics/, host/, or data/."""
    cwd = Path(repo_root or ROOT)
    proc = subprocess.run(
        ["git", "status", "--porcelain", "--", "analytics/", "host/", "data/"],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise lb.LockboxError(f"git status check failed ({proc.returncode}): {proc.stderr.strip()}")
    if proc.stdout.strip():
        lines = proc.stdout.strip().splitlines()
        raise lb.LockboxError(f"working tree is dirty in analytics/, host/, or data/: {lines[:5]}")


def parse_planned_start(planned_start: str | None) -> dt.datetime:
    """Parse mandatory `--planned-start ISO` timestamp as UTC-aware datetime."""
    if not planned_start or not str(planned_start).strip():
        raise lb.LockboxError("--planned-start ISO timestamp is required (P7-2)")
    try:
        return lm.parse_utc(str(planned_start).strip())
    except Exception as exc:
        raise lb.LockboxError(f"invalid --planned-start timestamp {planned_start!r}: {exc}") from exc


def check_24h_timing_separation(records, planned_start: str) -> str:
    """Verify every timing record's `started_utc` is >= 24 h before `planned_start`; return latest UTC ISO."""
    planned_dt = parse_planned_start(planned_start)
    cutoff = planned_dt - dt.timedelta(hours=24)
    stamps: list[tuple[dt.datetime, str]] = []
    for rec in records:
        started = getattr(rec, "started_utc", None)
        src = getattr(rec, "source", None) or getattr(rec, "sources", None) or "timing"
        if not started:
            raise lb.LockboxError(f"timing record {src} lacks started_utc (P7-2)")
        try:
            rec_dt = lm.parse_utc(str(started))
        except Exception as exc:
            raise lb.LockboxError(f"timing record {src} has invalid started_utc {started!r}: {exc}") from exc
        if rec_dt > cutoff:
            raise lb.LockboxError(
                f"timing record {src} ({rec_dt.isoformat()}) is less than 24 h before planned_start {planned_dt.isoformat()} (cutoff {cutoff.isoformat()})"
            )
        stamps.append((rec_dt, rec_dt.isoformat()))
    if not stamps:
        return ""
    return max(stamps, key=lambda pair: pair[0])[1]


def check_no_forbidden_wording(text: str, where: str) -> None:
    """Raise LockboxError if `text` contains any sealed-measurement / Ruling 82 wording."""
    low = text.lower()
    for word in FORBIDDEN_WORDING:
        if word in low:
            raise lb.LockboxError(f"forbidden wording {word!r} in {where}")


def check_protocol_append_r8(protocol_path: str | Path, amendment_path: str | Path) -> tuple[str, str]:
    """Everything `append_protocol_r8` refuses on, without writing: returns `(protocol text, amendment text)`."""
    pp = Path(protocol_path)
    ap = Path(amendment_path)
    if not pp.is_file():
        raise lb.LockboxError(f"PROTOCOL.md missing: {pp}")
    if not ap.is_file():
        raise lb.LockboxError(f"protocol amendment missing: {ap}")
    amend = ap.read_text()
    if not amend.strip():
        raise lb.LockboxError(f"protocol amendment {ap} is empty")
    body = pp.read_text()
    if amend.strip() in body:
        raise lb.LockboxError(f"{pp} already contains {ap.name}")
    check_no_forbidden_wording(amend, ap.name)
    return body, amend


def append_protocol_r8(protocol_path: str | Path, amendment_path: str | Path) -> dict:
    """Append `amendment_path` verbatim to the end of `protocol_path`; refuse if missing, empty, duplicate or carrying forbidden wording."""
    body, amend = check_protocol_append_r8(protocol_path, amendment_path)
    sep = "" if (not body or body.endswith("\n")) else "\n"
    Path(protocol_path).write_text(body + sep + amend)
    return _file_rec(amendment_path)


def freeze_all(
    planned_start: str,
    *,
    margin: float = 0.25,
    seed: int = 0,
    out_root: str | Path | None = None,
    dry_run: bool = False,
    check_git: bool | None = None,
    **kwargs,
) -> dict:
    """Run vision (`lockbox7`), LLM (`lmhold2`), and the PROTOCOL amendment together, atomically: every check of both freezes (pre-registration
    first) and every artifact is built in memory before the first file is written. `dry_run` requires `out_root`."""
    import lmhold2
    import lockbox7

    r8.check_prereg()
    if dry_run and out_root is None:
        raise lb.LockboxError("--dry-run requires --out-root: a dry run never writes to the committed frozen/ folders")
    if check_git is None:
        check_git = not dry_run
    root = Path(out_root) if out_root is not None else None
    frozen_dir = (root / "frozen") if root is not None else OUT_FROZEN
    frozen_llm_dir = (root / "frozen_llm") if root is not None else OUT_FROZEN_LLM
    eff_dry = dry_run or (root is not None)

    v_prep = lockbox7.prepare_freeze(
        planned_start=planned_start,
        margin=margin,
        seed=seed,
        out=frozen_dir,
        dry_run=eff_dry,
        check_git=check_git,
        table=kwargs.get("table"),
        lm_table=kwargs.get("lm_table"),
        lm_json=kwargs.get("lm_json"),
        exit_checks=kwargs.get("exit_checks"),
        peripheral=kwargs.get("peripheral"),
        calibration=kwargs.get("calibration"),
        lm_calibration=kwargs.get("lm_calibration"),
        amendment=kwargs.get("amendment"),
        protocol_md=kwargs.get("protocol_md"),
        manifests_dir=kwargs.get("manifests_dir"),
        changes_md=kwargs.get("changes_md"),
        timing_images=kwargs.get("timing_images"),
        timing_missions=kwargs.get("timing_missions"),
        timing_images_subs=kwargs.get("timing_images_subs"),
        peak_model_path=kwargs.get("peak_model_path"),
        composers=kwargs.get("composers"),
        matrix_path=kwargs.get("matrix_path"),
        op_graph_dirs=kwargs.get("op_graph_dirs"),
        precomputed_fits=kwargs.get("precomputed_fits"),
        trained_classes=kwargs.get("trained_classes"),
    )
    l_prep = lmhold2.prepare_freeze(
        planned_start=planned_start,
        margin=margin,
        out=frozen_llm_dir,
        frozen_dir=frozen_dir,
        dry_run=eff_dry,
        lm_json=kwargs.get("lm_json"),
        lm_calibration=kwargs.get("lm_calibration"),
        timing_lm=kwargs.get("timing_lm"),
        manifests_dir=kwargs.get("manifests_dir"),
        matrix_path=kwargs.get("matrix_path"),
        vision=v_prep,
    )
    protocol_path = Path(kwargs.get("protocol_md") or PROTOCOL_MD)
    amendment_path = Path(kwargs.get("amendment") or AMENDMENT_MD)
    if not eff_dry:
        check_protocol_append_r8(protocol_path, amendment_path)

    # every check has passed: the first write
    v_res = lockbox7.write_freeze(v_prep)
    l_res = lmhold2.write_freeze(l_prep)
    if not eff_dry:
        append_protocol_r8(protocol_path, amendment_path)
    return {"vision": v_res, "llm": l_res}


def add_freeze_subcommand(sub) -> None:
    """Register `cli.py r8 freeze` subparser."""
    p = sub.add_parser("freeze", help="freeze R8 predictors, rules, and holdout-2 quotes before measurement")
    p.add_argument("--planned-start", required=True, help="ISO-8601 UTC start of holdout-2 Monsoon runs (P7-2 >= 24h)")
    p.add_argument("--margin", type=float, default=0.25, help="wide-tier safety margin (default 0.25)")
    p.add_argument("--seed", type=int, default=0, help="random seed (default 0)")
    p.add_argument("--dry-run", action="store_true", help="write only under --out-root and leave PROTOCOL.md / runs.jsonl untouched")
    p.add_argument("--out-root", default=None, help="override output root (writes frozen/ and frozen_llm/ inside)")
    p.add_argument("--timing-images", default=None, help="override holdout-2 image timing directory")
    p.add_argument("--timing-images-subs", default=None, help="override holdout-2 substitute image timing directory (default <data root>/r8/timing/r8_d1/images_subs)")
    p.add_argument("--timing-missions", default=None, help="override holdout-2 mission timing directory")
    p.add_argument("--timing-lm", default=None, help="override holdout-2 LM timing directory")
    p.add_argument("--calibration", default=None, help="override image timing calibration JSON")
    p.add_argument("--lm-calibration", default=None, help="override LM timing calibration JSON")
    p.add_argument("--exit-checks", default=None, help="override reports/r8/exit_checks.csv")
    p.add_argument("--peripheral", default=None, help="override peripheral_power.csv")
    p.add_argument("--amendment", default=None, help="override protocol_amendment.md")
    p.add_argument("--manifests-dir", default=None, help="override host/manifests_r8 directory")


def run_cli_freeze(args) -> int:
    """Execute parsed `cli.py r8 freeze` command."""
    res = freeze_all(
        planned_start=args.planned_start,
        margin=args.margin,
        seed=args.seed,
        out_root=args.out_root,
        dry_run=args.dry_run,
        timing_images=args.timing_images,
        timing_images_subs=args.timing_images_subs,
        timing_missions=args.timing_missions,
        timing_lm=args.timing_lm,
        calibration=args.calibration,
        lm_calibration=args.lm_calibration,
        exit_checks=args.exit_checks,
        peripheral=args.peripheral,
        amendment=args.amendment,
        manifests_dir=args.manifests_dir,
    )
    print(
        f"r8 freeze complete (vision={len(res['vision']['pred'])} rows, "
        f"missions={len(res['vision']['mission'])}, llm={len(res['llm']['pred'])} rows, dry_run={args.dry_run})"
    )
    return 0
