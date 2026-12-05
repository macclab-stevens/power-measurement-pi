"""R7 Phase 7 freeze rules and tier details, as code (Task 5). Nothing here fits: the pre-registered protocol of
docs/superpowers/plans/2026-12-04-r7-phase7.md ("Pre-registered Phase 7 protocol", P7-1 ... P7-7), pinned to PREREG_COMMIT by a test, says
what the freeze does; this module holds the pieces that are rules rather than fits.

  freeze_rules      P7-4: the capabilities the ingest exits enable, read mechanically from reports/r7/exit_checks.csv (`load_exit_checks`);
                    a capability is on only when its criterion's status is exactly `met`. The result is written to frozen/rules.json.
  mission_tier / mission_group / widen / WIDE_FLAG    P7-5 (mission tier and group, the wide band of the R7 bundle)
  unit_key / phase_unit_key    the peripheral unit key shared by `peripheral_power.csv` rows and run-time phases
  lm_support_fields  the LM-side `tiers.Context` fields of the LLM support rule (P7-5)
  LOCKBOX6, SEEN_FAMILY_PREREG   the lockbox-6 registry (host/matrix_v8.py) and its pre-registered seen-family flags (P7-1)
  FROZEN_*, build_frozen_table   the frozen training table (P7-3): the R7 Mode A table rule over the R7 sources plus lockbox 5, one
                    cell filter (`r7.deploy_cells`), post-fix sources only (Ruling 80: `check_frozen_table`)
  r7_feature_rows   the one builder of R7 prediction rows (lockbox 6, mission phases): the frozen static table, else the lockbox-6
                    static files, through the same `tables.add_derived_columns` the table uses
  R7Ctx, predict_per_image, predict_per_image_calibrated_r7   the R7 per-image quotes, blind and calibrated, int8-aware
  train_idle_table_r7, cold_start_model_r7, fit_swap_idle_r7   the R7 training builders of the mission-side models, with explicit sources (S5)
  save_bundle, load_bundle, predict_mission, lm_calibration, load_lm_timings   the R7 bundle (B2): persisted under derived/models/lockbox6_r7,
                    checked by sha on load, composed with `mission.compose` for the freeze, the scorer and `cli.py mission-predict --bundle r7`
Later Phase 7 tasks add the freeze commands here.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import pickle
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

import calibrated
import data
import deploy
import lm
import lockbox as lb
import lockbox4
import lockbox5
import mission
import mode_a_models as mm
import opdata
import qc
import r7
import settings
import static
import tables
import tiers
from mode_a_models import family_of

HERE = Path(__file__).resolve().parent
PLAN = HERE.parent / "docs" / "superpowers" / "plans" / "2026-12-04-r7-phase7.md"
PREREG_COMMIT = "2852555457d39d77853e3e071fb1389ca639de7b"          # plan rev 1
PREREG_HEADING = "### Pre-registered Phase 7 protocol"
N_MIN = 3                                                           # rows a gate needs to be evaluable
MARGIN = tiers.MARGIN                                              # M, the default margin of the gates (the freeze records its own): one number (Ruling 85)
VIT_FAMILIES = r7.VIT_FAMILIES
OUT_FROZEN = r7.OUT / "frozen"
OUT_FROZEN_LLM = r7.OUT / "frozen_llm"
OUT_P7 = r7.OUT / "p7"
EXIT_CHECKS = r7.OUT / "exit_checks.csv"
RULES_SCHEMA = "r7-p7-rules-1"
CRITERIA = ("P3-a", "P3-b", "P4-a", "P4-b", "P4-c", "P5-a")         # the exits P7-4 reads (P5-b is scored, not a rule input)
LM_TRAIN_STEMS = ("smollm2-135m", "smollm2-360m", "qwen2.5-0.5b", "tinyllama-1.1b", "gemma-3-270m")     # the five LM training stems
LM_SEQ_RANGE = (32, 512)                                            # P7-5
WIDE_FLAG = "wide tier: band widened to at least ±M"
VIT_CAP_REASON = "ViT-family power unconfirmed (P3-b not met)"
FAN_REFUSE = ("fan auto/off not supported in the R7 bundle: fan offsets exist only in pre-fix data excluded by the user's decision, "
              "Ruling 80")                                                         # Ruling 98


def _load_lockbox6() -> list:
    """host/matrix_v8.py LOCKBOX6, imported by path as `lockbox5.mission_clocks` imports matrix_v6 (a test pins the registry)."""
    host = str(HERE.parent / "host")
    sys.path.insert(0, host)
    try:
        import matrix_v8
        return [tuple(c) for c in matrix_v8.LOCKBOX6]
    finally:
        sys.path.remove(host)


LOCKBOX6 = _load_lockbox6()      # (id, run model, short, imgsz, MHz, variant, group)
# P7-1: L01-L08 and L15-L20 have a family in the frozen training table, L09-L14 (alexnet, vgg, inception) do not. The freeze refuses
# when `family_of` over the frozen training table disagrees.
SEEN_FAMILY_PREREG = {c[0]: not 9 <= int(c[0][1:]) <= 14 for c in LOCKBOX6}


# ------------------------------------------------------------------ pre-registration guard

def prereg_section(text: str) -> str:
    """The lines from `PREREG_HEADING` up to, not including, the `---` line before `### Task 1` (the rule of `r7.protocol_section`)."""
    lines = text.splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith(PREREG_HEADING))
    for i in range(start + 1, len(lines)):
        if lines[i] == "---" and next((l for l in lines[i + 1:] if l.strip()), "").startswith("### Task 1"):
            return "\n".join(lines[start:i]) + "\n"
    raise ValueError("prereg_section: no `---` line before `### Task 1`")


def header_line(kind: str = "") -> str:
    """First line of every Phase 7 markdown report: the pre-registration commit, this plan and the ingest protocol commit;
    "exploratory" marks an exploratory file."""
    line = f"prereg_commit {PREREG_COMMIT} plan {PLAN.relative_to(HERE.parent)} protocol_commit {r7.PROTOCOL_COMMIT}"
    return line + (" exploratory" if kind == "exploratory" else "")


# ------------------------------------------------------------------ peripheral unit key

def _fmt(v) -> str:
    """One field of a unit key: "" for a missing value (NaN, None, empty), else `%g` of the number (15.0 -> "15", 0.0 -> "0")."""
    if v is None or (isinstance(v, str) and not v.strip()) or (not isinstance(v, str) and pd.isna(v)):
        return ""
    try:
        return "%g" % float(v)
    except (TypeError, ValueError):
        return str(v)


def unit_key(row) -> str:
    """`<kind>|<fps>|<mode>|<mbps>|<cpu_mhz>` of a `peripheral_power.csv` row (a Series or mapping), an empty field for a missing
    value: "camera|15|||2400", "radio||tx|5|2400", "radio||idle|0|2400". The one formatter every reader uses."""
    return "|".join(_fmt(row.get(k)) for k in ("kind", "fps", "mode", "mbps", "cpu_mhz"))


def phase_unit_key(table: pd.DataFrame | None, ph: dict, cpu_mhz) -> str | None:
    """The unit key of a run-time camera / radio phase: the phase is resolved to its `peripheral_power.csv` row through
    `mission.peripheral_row` first (a radio-idle phase carries no mbps, its row says 0.0), then formatted by `unit_key`, so a CSV row
    and the phase that prices from it give the same key. None when no row prices the phase (ondemand clock, unknown fps / mode)."""
    row = mission.peripheral_row(table, ph, cpu_mhz)
    return None if row is None else unit_key(row)


# ------------------------------------------------------------------ P7-4 decision rules

def load_exit_checks(path=None) -> pd.DataFrame:
    """The committed reports/r7/exit_checks.csv; FileNotFoundError when it does not exist (the freeze never defaults)."""
    p = Path(path or EXIT_CHECKS)
    if not p.is_file():
        raise FileNotFoundError(f"exit checks file {p} is missing: the freeze reads the ingest exits mechanically")
    return pd.read_csv(p)


def freeze_rules(exit_checks: pd.DataFrame | None, peripheral: pd.DataFrame | None, margin: float) -> dict:
    """P7-4: {schema, statuses, int8_enabled, vit_supported, llm_blind_candidate, llm_calibrated_enabled, fp16_enabled, train_precisions,
    capped_families, peripheral_reproducible, margin} from the exit frame (columns criterion_id, status). A capability is enabled only
    on the exact status `met`; `not met`, `not evaluable`, `deferred` and anything else disable it. A missing frame, a missing or a
    duplicated criterion row among CRITERIA raises ValueError. `peripheral_reproducible` is {unit key: bool} over the rows of
    `peripheral_power.csv` (`mission._reproducible`: False only when the row says so); empty without a table (P5-a applies per unit)."""
    if exit_checks is None or not {"criterion_id", "status"} <= set(exit_checks.columns):
        raise ValueError("freeze_rules: no exit checks frame (criterion_id, status)")
    ids = exit_checks["criterion_id"].astype(str)
    bad = [c for c in CRITERIA if (ids == c).sum() != 1]
    if bad:
        raise ValueError(f"freeze_rules: exit_checks has no single row for {', '.join(bad)}")
    st = {c: str(exit_checks.loc[ids == c, "status"].iloc[0]) for c in CRITERIA}
    met = {c: s == "met" for c, s in st.items()}
    repro = {}
    if peripheral is not None and len(peripheral):
        repro = {unit_key(r): bool(mission._reproducible(r)) for _, r in peripheral.iterrows()}
    return {"schema": RULES_SCHEMA, "statuses": st,
            "int8_enabled": met["P3-a"], "vit_supported": met["P3-b"],
            "llm_blind_candidate": met["P4-a"] and met["P4-b"], "llm_calibrated_enabled": met["P4-c"],
            "fp16_enabled": False,                                  # no Phase 3 criterion exists: fp16 stays refused (Ruling 34)
            "train_precisions": ["fp32", "int8"] if met["P3-a"] else ["fp32"],
            "capped_families": [] if met["P3-b"] else list(VIT_FAMILIES),
            "peripheral_reproducible": repro, "margin": float(margin)}


def lm_support_fields(stems=LM_TRAIN_STEMS, seq_range=LM_SEQ_RANGE) -> dict:
    """The `tiers.Context` fields of the LLM support rule (P7-5): the model types and the [min, max] linear_params of the training
    `stems` (data/hf_configs) and the accepted prompt range."""
    cfgs = [lm.load_config(s) for s in stems]
    lin = [float(lm.param_counts(c)["linear_params"]) for c in cfgs]
    return {"lm_model_types": frozenset(c["model_type"] for c in cfgs), "lm_linear_range": (min(lin), max(lin)),
            "lm_seq_range": tuple(seq_range)}


# ------------------------------------------------------------------ P7-5 mission tier, group, wide band

_RANK = {tiers.CALIBRATED: 3, tiers.BLIND: 2, tiers.WIDE: 1, tiers.REFUSE: 0}


def mission_tier(phase_tiers: dict, complete: bool) -> str:
    """The tier of a mission: the lowest of its model and generate phases (calibrated > blind-supported > wide > refuse). An incomplete
    mission (a refused phase or an unpriced camera / radio phase) is `refuse` (Ruling 36: not sized). Values are `tiers.Tier`, the
    `tiers_result` records or tier names. ValueError for a mission with no tiered phase."""
    if not phase_tiers:
        raise ValueError("mission_tier: no model or generate phase to tier")
    names = [t["tier"] if isinstance(t, dict) else getattr(t, "tier", t) for t in phase_tiers.values()]
    names = [tiers.TIER_ALIASES.get(n, n) for n in names]
    return tiers.REFUSE if not complete else min(names, key=_RANK.__getitem__)


def mission_group(phases) -> str:
    """`llm` if the mission has a generate phase, else `vit` if any model phase is of the vit / swin / maxvit family, else `core`."""
    if any(p["kind"] == "generate" for p in phases):
        return "llm"
    if any(p["kind"] in mission.MODEL_KINDS and family_of(p["model"]) in VIT_FAMILIES for p in phases):
        return "vit"
    return "core"


def widen(pi: mission.PerImage, m: float) -> mission.PerImage:
    """A wide per-image quote of the R7 bundle: each side's log half-width of the energy and latency band is raised to at least
    log(1 + m) (lo <= value / (1 + m), hi >= value * (1 + m)); a wider side and a NaN are left as they are."""
    f = 1.0 + float(m)

    def band(v, lo, hi):
        if not (v == v and v > 0):
            return lo, hi
        return (min(lo, v / f) if lo == lo else lo), (max(hi, v * f) if hi == hi else hi)

    e_lo, e_hi = band(pi.e_mJ, pi.e_lo_mJ, pi.e_hi_mJ)
    t_lo, t_hi = band(pi.t_ms, pi.t_lo_ms, pi.t_hi_ms)
    return dataclasses.replace(pi, e_lo_mJ=e_lo, e_hi_mJ=e_hi, t_lo_ms=t_lo, t_hi_ms=t_hi)


# ------------------------------------------------------------------ the frozen training table (P7-3)

def lockbox5_models() -> list:
    """The six lockbox-5 base models, from the one place that lists them (`lockbox5.CONFIGS`); a test pins the names."""
    return [m for m, _, _ in lockbox5.CONFIGS]


LOCKBOX5_MODELS = lockbox5_models()
FROZEN_SOURCES = r7.TRAIN_SOURCES + ("lockbox5",)
FROZEN_MODELS = r7.MODELS + LOCKBOX5_MODELS
FROZEN_STATIC_DIRS = r7.STATIC_DIRS + ("lockbox5_static",)    # never lockbox6_static: the novelty descriptor must not see holdout models
FROZEN_HOLDOUTS = ("lockbox", "lockbox6", "mission3", "lmhold")
FROZEN_PARAMS_EXTRA = (static.PARAMS_L5_CSV,)
PREFIX_SOURCES = ("v1", "v2", "lockbox")                      # Ruling 80: pre-fix and pre-R4 data never trains the frozen models
LOCKBOX6_STATIC = r7.HERE / "lockbox6_static"
FLOPS_L6_CSV = r7.HERE / "static_flops_l6.csv"
PARAMS_L6_CSV = r7.HERE / "static_params_l6.csv"
TIMING_QUANTS = ("fp32", "int8-static", "int8-dynamic")        # the timing records the R7 path reads (`calibrated.load_timing(quants=)`)
QUANT_OF_VARIANT = {"": "fp32", "int8s": "int8-static", "int8d": "int8-dynamic"}    # host/matrix_v8 variant -> quant string
RIG = "nov2026"


def frozen_static_features(cat: pd.DataFrame) -> pd.DataFrame:
    """`r7.static_features` plus the lockbox-5 layer tables (lockbox5_static) and whole-model parameter counts (static_params_l5.csv):
    whole-model MACs from static_flops.csv + static_flops_r7.csv, whole-model parameters from static_params_r7.csv + static_params_l5.csv."""
    extra = static.static_layer_tables()
    for d in FROZEN_STATIC_DIRS:
        extra.update(static.static_layer_tables(r7.HERE / d))
    return static.static_table(cat, extra, flops_extra=(static.FLOPS_R7_CSV,), params_basis="total", params_extra=FROZEN_PARAMS_EXTRA)


def frozen_qc_primary(cat: pd.DataFrame, der: pd.DataFrame) -> set:
    """`r7.qc_primary` plus the lockbox-5 cells that pass `qc.run_qc` with `qc.bounds_from_cfg()` (the R6 rule, run here)."""
    out = r7.qc_primary(cat, der)
    l5 = cat[cat["source"] == lockbox5.SOURCE].reset_index(drop=True)
    if len(l5):
        q = qc.run_qc(l5, der, qc.bounds_from_cfg())
        out |= set(q.loc[q["primary"].astype(bool), "cell_id"])
    return out


def check_frozen_table(t: pd.DataFrame, cat: pd.DataFrame) -> None:
    """ValueError when the table holds a cell of a pre-fix source (`PREFIX_SOURCES`, Ruling 80) or of a holdout source
    (`FROZEN_HOLDOUTS`) or of mission 2 (a mission source: it trains only the swap / idle models), judged on its `cell_ids` column through the catalogue; a cell id the catalogue does not know also raises."""
    src = dict(zip(cat["cell_id"], cat["source"]))
    ids = [i for i in ";".join(t["cell_ids"].astype(str)).split(";") if i]
    unknown = sorted(i for i in ids if i not in src)
    bad = sorted(i for i in ids if src.get(i) in set(PREFIX_SOURCES) | set(FROZEN_HOLDOUTS) | {lockbox5.MISSION_SOURCE})
    if unknown or bad:
        raise ValueError(f"the frozen table holds cells it must not: pre-fix or holdout {bad[:3]}, unknown {unknown[:3]}")


def build_frozen_table(inputs: tuple | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(frozen training table, model descriptor): the R7 Mode A table rule (`r7.deploy_cells`, v7 rows by P0) over FROZEN_SOURCES and
    FROZEN_MODELS, QC-primary cells (`frozen_qc_primary`), per-precision weight bytes and the int8 share on whole-model MACs
    (`share_basis="total"`). Runs `r7.check_pins()`; refuses a pre-fix or holdout cell (`check_frozen_table`). `inputs` = (catalogue,
    derive rows) lets the caller build them once."""
    r7.check_pins()
    cat, der = inputs if inputs else r7._inputs()
    qcf = pd.DataFrame({"cell_id": sorted(frozen_qc_primary(cat, der)), "primary": True})
    st = frozen_static_features(cat)
    t = tables.mode_a_table(r7.deploy_cells(cat, sources=FROZEN_SOURCES, models=FROZEN_MODELS), der, qcf, st,
                            holdouts=FROZEN_HOLDOUTS, precision_bytes=True, share_basis="total")
    check_frozen_table(t, cat)
    return t, static.model_descriptor(st)


# ------------------------------------------------------------------ R7 feature rows (training and prediction share them)

_FROZEN_STATIC: pd.DataFrame | None = None


def frozen_static_table() -> pd.DataFrame:
    """`frozen_static_features` of the real catalogue, built once per process (the table `r7_feature_rows` reads by default)."""
    global _FROZEN_STATIC
    if _FROZEN_STATIC is None:
        _FROZEN_STATIC = frozen_static_features(data.catalogue())
    return _FROZEN_STATIC


def _l6_static(missing: list, dirs, flops_path, params_path) -> pd.DataFrame:
    """Static features of (base_model, imgsz) pairs the frozen table does not hold: the fp32 layer tables of `dirs`, whole-model MACs
    and parameters from the lockbox-6 files. LockboxError when a layer table or a count is missing (nothing is guessed)."""
    feats = {}
    for m, sz in missing:
        for d in dirs:
            f = Path(d) / f"{m}_{sz}.csv"
            if f.is_file():
                feats[(m, sz)] = static.features_from_layer_table(pd.read_csv(f))
                break
        else:
            raise lb.LockboxError(f"no static features for {m} at {sz}: not in the frozen table and no {m}_{sz}.csv in "
                                  f"{[str(d) for d in dirs]} (tools/static_features.py writes it)")
    st = pd.DataFrame.from_dict(feats, orient="index")
    st.index = pd.MultiIndex.from_tuples(st.index, names=["base_model", "imgsz"])
    try:
        return static.add_params_total(static.add_flops(st.sort_index(), path=flops_path), path=params_path)
    except ValueError as exc:
        raise lb.LockboxError(str(exc)) from None


def r7_feature_rows(configs, table: pd.DataFrame | None = None, dirs=(LOCKBOX6_STATIC,), flops_path=FLOPS_L6_CSV,
                    params_path=PARAMS_L6_CSV, rig: str = RIG) -> pd.DataFrame:
    """Mode A feature rows of `configs` [(base_model, imgsz, cpu_mhz, quant)] (quant fp32, fp16, int8-static or int8-dynamic; a bare int8
    is int8-static), threads 4, batch 1, hooks off: every column of a frozen-table row except the measured targets. The static
    features are the frozen static table's (`table`, default `frozen_static_table()`) when the key is there, else from `dirs`
    (lockbox6_static) with `flops_path` / `params_path` (static_flops_l6.csv, static_params_l6.csv); the whole-model parameter count
    and the int8 share on whole-model MACs (`share_basis="total"`) are the training table's, through the same
    `tables.add_derived_columns(precision_bytes=True, share_basis="total")`. `n_quantized_modules` is Ruling 25's: 0 for fp32 and fp16,
    the Conv2d + Linear layer count for int8-static, the Linear count for int8-dynamic (`static.n_quantized_modules`; the Pi's own
    converted-module count of an int8-static training row can be lower or higher: an approximation). Training and prediction rows are
    built by this function's derived-column call alone, so they cannot drift."""
    cfgs = [(str(m), int(s), int(float(f)), "int8-static" if str(q) == "int8" else str(q)) for m, s, f, q in configs]
    bad = sorted({q for *_, q in cfgs} - {"fp32", "fp16", *TIMING_QUANTS})
    if bad:
        raise ValueError(f"r7_feature_rows: unknown quant {bad}")
    if not cfgs:
        raise ValueError("r7_feature_rows: no configurations")
    table = frozen_static_table() if table is None else table
    keys = sorted({(m, s) for m, s, *_ in cfgs})
    absent = [k for k in keys if k not in table.index]
    new = _l6_static(absent, dirs, flops_path, params_path) if absent else None
    rows = []
    for m, s, mhz, q in cfgs:
        src = table if (m, s) in table.index else new
        feat = src.loc[(m, s)].drop(labels=["cell_id"], errors="ignore").to_dict()
        prec = tiers.precision_of_quant(q)
        rows.append({"base_model": m, "variant": m, "imgsz": s, "cpu_mhz": mhz, "quant": q,
                     "n_quantized_modules": static.n_quantized_modules(feat, q), "rig": rig, **lockbox4.FIXED, **feat, "precision": prec})
    t = tables.add_derived_columns(pd.DataFrame(rows), precision_bytes=True, share_basis="total")
    t.insert(0, "config_key", [tables.config_key(r) for _, r in t.iterrows()])
    return t


# ------------------------------------------------------------------ R7 per-image quotes (blind, calibrated; int8-aware)

DEFAULT_OP_GRAPH_DIRS = (r7.HERE / "lockbox6_opgraph",)      # + <data root>/r7/opgraph, added where the data root is known (`op_graph_dirs`)


def op_graph_dirs() -> tuple:
    """The NUC op-graph folders, first match wins: analytics/lockbox6_opgraph, then ~/pi-power-data/r7/opgraph."""
    return DEFAULT_OP_GRAPH_DIRS + (settings.data_root() / "r7" / "opgraph",)


def trained_op_classes(profiles_dir) -> frozenset:
    """The op classes of the Pi profiles under `profiles_dir` (r6ops_d1; `opdata.load_profiles`), without the dispatch pseudo class."""
    fr = opdata.load_profiles(profiles_dir)
    return frozenset(c for c in fr["op_class"].unique() if c != "dispatch")


@dataclasses.dataclass
class R7Ctx:
    """What an R7 per-image quote needs, fitted once at the freeze: the AUTO_R6 selections of both regimes (`seen`, `new`:
    {target: {"model", "qcf", "qcf_physics"}} for energy_mJ and latency_ms), the training base models and their descriptor, the novelty
    threshold, the training MACs range, the timing calibration (`calibrated.load_timing_calibration`), the M4Physics mean_P_W
    `power` = (model, qcf), the frozen static table (None: `frozen_static_table()`), the op classes of the Pi profiles
    (`trained_classes`) and the op-graph folders. Nothing here reads a holdout."""
    seen: dict
    new: dict
    train_models: list
    desc_train: pd.DataFrame
    threshold: float
    macs_range: tuple
    calibration: dict
    power: tuple
    static_table: pd.DataFrame | None = None
    trained_classes: frozenset = frozenset()
    op_graph_dirs: tuple = DEFAULT_OP_GRAPH_DIRS
    rig: str = RIG


def _key(k) -> tuple:
    """(model, imgsz, quant) of a key given as (model, imgsz) (fp32) or (model, imgsz, quant); a bare int8 is int8-static."""
    q = str(k[2]) if len(k) > 2 else "fp32"
    return str(k[0]), int(k[1]), "int8-static" if q == "int8" else q


def _mhz(cpu_mhz) -> int:
    return deploy.ONDEMAND_MHZ if str(cpu_mhz) == "ondemand" else int(float(cpu_mhz))


def _row_key(r) -> tuple:
    return r.base_model, int(r.imgsz), r.quant


def _descriptor(desc_train: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
    """`lockbox.descriptor`, safe when the new models carry no attention: `static.model_descriptor` then drops `frac_attn`, which the
    training descriptor may have; the column is filled from the rows (the descriptor's own size rule: 640, else 224, else the only)."""
    new = feats[~feats["base_model"].isin(desc_train.index)]
    if new.empty:
        return desc_train
    st = new.drop_duplicates(["base_model", "imgsz"]).set_index(["base_model", "imgsz"])
    d = static.model_descriptor(st)
    if "frac_attn" in desc_train.columns and "frac_attn" not in d.columns:
        def pick(m):
            sizes = st.loc[m].index
            return st.loc[(m, 640 if 640 in sizes else 224 if 224 in sizes else sizes[0])]["frac_attn"]
        d["frac_attn"] = [float(pick(m)) for m in d.index]
    return pd.concat([desc_train, d[desc_train.columns]])


def blind_per_image(ctx: R7Ctx, keys, cpu_mhz) -> tuple:
    """({(model, imgsz, quant): mission.PerImage}, feature rows) of `keys` at `cpu_mhz` (`ondemand` is read at 2400 MHz): the seen-model
    AUTO_R6 for a training base model, the new-model one and its novelty flag otherwise; the band is the conformal half-width of the fit
    that predicts, M4Physics's `qcf_physics` (and `flagged`) where the MACs lie outside the training range (the guard's verdict), as
    `lockbox5.predict_per_image`. The rows are `r7_feature_rows`, so an int8 key carries its precision features."""
    mhz = _mhz(cpu_mhz)
    keys = sorted({_key(k) for k in keys})
    feats = r7_feature_rows([(m, s, mhz, q) for m, s, q in keys], ctx.static_table, rig=ctx.rig)
    nov = lb.novelty_by_model(_descriptor(ctx.desc_train, feats), feats["base_model"], ctx.train_models)
    pred = {t: {src: np.asarray(sel[t]["model"].predict(feats), float) for src, sel in (("seen", ctx.seen), ("new", ctx.new))}
            for t in lockbox4.MISSION_TARGETS}
    out = {}
    for i, r in enumerate(feats.itertuples()):
        src = "seen" if r.base_model in ctx.train_models else "new"
        sel, row = (ctx.seen if src == "seen" else ctx.new), feats.iloc[[i]]
        ext, q, v = {}, {}, {}
        for t in lockbox4.MISSION_TARGETS:
            g = sel[t]["model"]
            ext[t] = isinstance(g, mm.ExtrapolationGuard) and bool(g.extrapolated(row)[0])
            q[t] = sel[t].get("qcf_physics", sel[t]["qcf"]) if ext[t] else sel[t]["qcf"]
            v[t] = float(pred[t][src][i])
        out[_row_key(r)] = mission.PerImage(
            v["energy_mJ"], v["energy_mJ"] * math.exp(-q["energy_mJ"]), v["energy_mJ"] * math.exp(q["energy_mJ"]),
            v["latency_ms"], v["latency_ms"] * math.exp(-q["latency_ms"]), v["latency_ms"] * math.exp(q["latency_ms"]),
            bool((src == "new" and nov[r.base_model] > ctx.threshold) or any(ext.values())), float(nov[r.base_model]))
    return out, feats


def latency_clock_ratio_r7(ctx: R7Ctx, key, f_from, f_to) -> float:
    """t_hat(f_to) / t_hat(f_from): the R7 bundle's latency prediction of `key` at two clocks."""
    t = {f: blind_per_image(ctx, [key], f)[0][_key(key)].t_ms for f in {_mhz(f_from), _mhz(f_to)}}
    return t[_mhz(f_to)] / t[_mhz(f_from)]


def predict_per_image_calibrated_r7(ctx: R7Ctx, keys, cpu_mhz, timings: dict, calibration: dict | None = None) -> tuple:
    """({(model, imgsz, quant): PerImage tier calibrated}, notes) for the `keys` that have a record in `timings` (`calibrated.load_timing(
    quants=TIMING_QUANTS)`: {(model, imgsz, quant): TimingRecord}); the others are left to the blind path. Whatever the frozen rules say:
    this is the unrestricted calibrated prediction (the caller tiers it). Latency = timing mean x `scale` + `offset_ms`; power = the R7
    bundle's M4Physics `mean_P_W` on the key's `r7_feature_rows` row, so an int8 key carries its own precision features (quant,
    `quant_mac_share`, weight bytes); a record at another clock is moved by the R7 bundle's latency-model ratio and flagged, its band
    from `transfer_rel` when the calibration has it; band = power `qcf` (+) timing `rel` in log space, as `calibrated.py`; the blind
    novelty / extrapolation verdict is kept (Ruling 13). It never reads the R6 manifest. `calibration` defaults to `ctx.calibration`."""
    cal = calibration if calibration is not None else ctx.calibration
    mhz = _mhz(cpu_mhz)
    have = sorted({_key(k) for k in keys if _key(k) in timings})
    notes = {"flags": list(cal["flags"]), "calibration_sha256": cal["sha256"], "sources": {}}
    if not have:
        return {}, notes
    pmodel, qp = ctx.power
    blind, feats = blind_per_image(ctx, have, mhz)
    P = {_row_key(r): float(x) for r, x in zip(feats.itertuples(), pmodel.predict(feats))}
    off = cal.get("offset_ms", 0.0)
    out = {}
    for k in have:
        r = timings[k]
        t = r.t_mean_ms * cal["scale"] + off
        rel = cal["rel"]
        name = f"{k[0]}@{k[1]}" + ("" if k[2] == "fp32" else f" {k[2]}")
        if r.clock_mhz != mhz:
            t *= latency_clock_ratio_r7(ctx, k, r.clock_mhz, mhz)
            flag = f"{name}: clock-transferred latency (timed at {r.clock_mhz} MHz)"
            if cal.get("transfer_rel") is not None:
                rel, flag = cal["transfer_rel"], flag + " (band from the measured transfer spread)"
            notes["flags"].append(flag)
        qt = math.log1p(rel)
        q = math.hypot(qp, qt)
        e = t * P[k]
        b = blind[k]
        out[k] = mission.PerImage(e, e * math.exp(-q), e * math.exp(q), t, t * math.exp(-qt), t * math.exp(qt), b.flagged, b.novelty,
                                  "calibrated")
        if b.flagged:
            notes["flags"].append(f"{name}: calibrated latency, but power is extrapolated (novel model or MACs outside training)")
        notes["sources"][k] = {"source": r.source, "sha256": r.sha256}
    return out, notes


def tier_context(ctx: R7Ctx, rules: dict, timings: dict | None = None) -> tiers.Context:
    """The `tiers.Context` of the freeze rules (P7-4): training precisions (int8 only when P3-a is met), the ViT families capped at
    wide with their reason when P3-b is not met, the bundle's models, MACs range, novelty threshold and trained op classes, and the
    `timings` of a timed request."""
    lo, hi = ctx.macs_range
    return tiers.Context(timings=dict(timings or {}), train_models=frozenset(ctx.train_models),
                         train_precisions=frozenset(rules["train_precisions"]), macs_lo=float(lo), macs_hi=float(hi),
                         trained_classes=frozenset(ctx.trained_classes), novelty_threshold=ctx.threshold,
                         capped_families=frozenset(rules["capped_families"]), capped_reason=VIT_CAP_REASON if rules["capped_families"] else "")


def _op_graph(ctx: R7Ctx, model: str, imgsz: int):
    """The fp32 op graph of (model, imgsz) from the first folder of `ctx.op_graph_dirs` that has it, else None (tier says unchecked)."""
    for d in ctx.op_graph_dirs:
        p = Path(d) / f"{model}_{imgsz}.csv"
        if p.is_file():
            return opdata.load_op_graph(p)
    return None


def predict_per_image(ctx: R7Ctx, keys, cpu_mhz, rules: dict, timings: dict | None = None, request: str = "spec") -> tuple:
    """({key: PerImage} quoted, feature rows, {key: tiers.Tier}, {key: PerImage} unrestricted) of `keys` (model, imgsz[, quant]) at
    `cpu_mhz`. The unrestricted prediction of every key is computed first, before any refusal, cap or widening: the blind one for
    `request="spec"`, for `"timed"` the calibrated one (`predict_per_image_calibrated_r7`, from `timings`) where a record exists, else the
    blind one. Each key is tiered by `tiers.tier_of` on a Context built from `rules` (`tier_context`: refuse rules, ViT cap, calibrated,
    family / novelty / MACs range / op-class coverage of its fp32 op graph). The quoted dict leaves out refused keys and widens
    (`widen`, margin `rules["margin"]`) the wide ones. A calibrated tier needs a timing record of the request, so `spec` never has one."""
    if request not in ("spec", "timed"):
        raise ValueError(f"request must be 'spec' or 'timed', got {request!r}")
    keys = sorted({_key(k) for k in keys})
    recs = dict(timings or {}) if request == "timed" else {}
    unrestricted, feats = blind_per_image(ctx, keys, cpu_mhz)
    if recs:
        cal, _ = predict_per_image_calibrated_r7(ctx, keys, cpu_mhz, recs)
        unrestricted = {**unrestricted, **cal}
    tctx = tier_context(ctx, rules, recs)
    macs = {_row_key(r): float(r.macs) for r in feats.itertuples()}
    lo, hi = ctx.macs_range
    tier_of, out = {}, {}
    for k in keys:
        pi, m = unrestricted[k], macs[k]
        ext = m == m and not (lo <= m <= hi) and pi.novelty <= ctx.threshold      # MACs extrapolation, not novelty (as tiers.quote_tiers)
        t = tiers.tier_of(tiers.Request(model=k[0], imgsz=k[1], quant=k[2], macs=m, novel=bool(pi.flagged) and not ext,
                                        op_graph=_op_graph(ctx, k[0], k[1])), tctx)
        tier_of[k] = t
        if t.tier != tiers.REFUSE:
            out[k] = widen(pi, rules["margin"]) if t.tier == tiers.WIDE else pi
    return out, feats, tier_of, unrestricted


# ------------------------------------------------------------------ Task 8b: R7 training builders (S5), explicit sources

R7_MISSION_SOURCES = mission.TRAIN_MISSION_SOURCES + (lockbox5.MISSION_SOURCE,)     # P7-3: the swap / idle-decay fit adds mission 2 (spent, now training)
MANIFEST = OUT_FROZEN / "lockbox6_frozen.json"          # `load_bundle`'s default, read at call time (a test points it at a tmp dir)


def _check_sources(sources, what: str) -> None:
    """LockboxError when `sources` holds a pre-fix source (`PREFIX_SOURCES`) or a holdout (`FROZEN_HOLDOUTS`): Ruling 80, so the R7 bundle's
    mission-side models cannot be fitted on the cells the user ruled out, whatever the caller passes."""
    bad = sorted(set(sources) & (set(PREFIX_SOURCES) | set(FROZEN_HOLDOUTS)))
    if bad:
        raise lb.LockboxError(f"{what}: sources {bad} are pre-fix or holdout data and never train the R7 bundle (Ruling 80)")


def train_idle_table_r7(cat: pd.DataFrame, der: pd.DataFrame, ok: set, sources=FROZEN_SOURCES) -> pd.DataFrame:
    """`lockbox4.train_idle_table`'s rule over `sources` (default `FROZEN_SOURCES`): the QC-primary cells (`ok`, `frozen_qc_primary(cat,
    der)`) with a finite `baseline_W`, one baseline per cell whatever its workload, `deploy._idle_aggregate` by (rig, cpu_key, fan_mode).
    A v7 cell counts only when it is a P0 record cell (`r7.record_status`: not excluded, not exploratory). Only `sources` are read: a cell of
    another source is ignored. LockboxError for a Ruling 80 source or an empty table."""
    _check_sources(sources, "train_idle_table_r7")
    base = der.drop_duplicates("cell_id")[["cell_id", "baseline_W"]]
    c = cat[cat["source"].isin(sources) & cat["cell_id"].isin(ok)]
    v7 = c[c["source"] == r7.SOURCE]
    if len(v7):
        st = r7.record_status(r7.v7_cells(v7), r7.load_exclusions())               # v7_cells adds the LM cells' stem and seq
        c = c[~c["cell_id"].isin(set(v7["cell_id"]) - set(st.loc[st["status"] == "record", "cell_id"]))]
    c = c.merge(base, on="cell_id")
    c = c[np.isfinite(c["baseline_W"].astype(float))].copy()
    if c.empty:
        raise lb.LockboxError(f"no QC-primary cell of {tuple(sources)} has a baseline: the idle table is empty")
    c["cpu_key"] = [deploy.cpu_key(r) for _, r in c.iterrows()]
    return deploy._idle_aggregate(c)


def cold_start_model_r7(cat: pd.DataFrame, der: pd.DataFrame, table: pd.DataFrame, ok: set) -> mission.LoadModel:
    """`lockbox4.train_load_rows`' rule on the frozen table's cells: every cell of `r7.deploy_cells(cat, sources=FROZEN_SOURCES,
    models=FROZEN_MODELS)` that is in `ok`, its `load_weights` and `first:forward` trace phases (`mission.load_rows`), the parameter count
    of its configuration from the frozen `table` (whole-model basis; a configuration with none is dropped), then `mission.LoadModel.fit`.
    `der` is not read: `ok` is already derived from it (the argument keeps the builders' signature uniform)."""
    cells = r7.deploy_cells(cat, sources=FROZEN_SOURCES, models=FROZEN_MODELS)
    cells = cells[cells["cell_id"].isin(ok)].reset_index(drop=True)
    tab = table.drop_duplicates("config_key").set_index("config_key")
    keys = [tables.config_key(r) for _, r in cells.iterrows()]
    pe = {c: mission.cell_phase_energy(p) for c, p in zip(cells["cell_id"], cells["path"])}
    params = {c: float(tab.loc[k, "params"]) if k in tab.index else float("nan") for c, k in zip(cells["cell_id"], keys)}
    lr = mission.load_rows(cells, pe, params)
    if lr.empty:
        raise lb.LockboxError("cold_start_model_r7: no cell of the frozen sources has load_weights phases")
    return mission.LoadModel.fit(lr[np.isfinite(lr["params"])].reset_index(drop=True))


def fit_swap_idle_r7(cat: pd.DataFrame, idle: pd.DataFrame, params: dict, sources=R7_MISSION_SOURCES) -> tuple:
    """`lockbox5.fit_swap_idle`'s body over the aligned mission cells of `sources` (`lockbox5.mission_cells`): (swap model, idle-decay model,
    mission cells used, swap rows, idle rows). `params` = `mission.table_params(frozen table)`, `idle` the R7 idle table. LockboxError for a
    Ruling 80 source or when there are no swap or no idle phases."""
    _check_sources(sources, "fit_swap_idle_r7")
    mc = lockbox5.mission_cells(cat, sources)
    sw, ir = mission.swap_rows(mc, params), mission.idle_rows(mc, idle)
    if sw.empty or ir.empty:
        raise lb.LockboxError("the mission cells of the R7 mission sources have no swap or no idle phases to fit the swap and idle models on")
    return mission.LoadModel.fit(mission.swap_training(sw)), mission.IdleModel.fit(ir), mc, sw, ir


# ------------------------------------------------------------------ Task 8b: the R7 bundle (B2): save / load

BUNDLE_DIR = "lockbox6_r7"
PRIMARY = lockbox5.PRIMARY                                                # AUTO_R6: the predictor of record of both regimes
NO_BUNDLE = "R7 bundle not frozen: run lockbox6.py freeze"


def _pickle(obj, name: str, models_dir=None) -> dict:
    """{"path", "sha256"} of `obj` pickled under `models_dir`, default `settings.derived_dir() / "models" / "lockbox6_r7"` (as `lockbox5._pickle`)."""
    d = Path(models_dir) if models_dir is not None else settings.derived_dir() / "models" / BUNDLE_DIR
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{name}.pkl"
    p.write_bytes(pickle.dumps(obj))
    return {"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}


def save_bundle(bundle: dict, models_dir=None) -> dict:
    """Pickle every part of a fitted R7 bundle and return the manifest records the freeze writes into `lockbox6_frozen.json`.
    `bundle`: ctx (R7Ctx), load_model, swap_model, idle_model, idle, offsets, share, rules and, optional, r6_idle (the R6 frozen idle table the
    Wi-Fi association delta is defined against), calibration {"image": the timing calibration of the ctx, "lm": {path, sha256} of the LM
    timing calibration file, or None}. Records: seen_model / mode_a ({target/AUTO_R6: path, sha256, qcf, qcf_physics, macs_range}), power
    (M4Physics mean_P_W with its qcf), load_model, swap_model, idle_model, bundle (train models, descriptor, static table, idle table,
    offsets, harness share, trained classes, op-graph folders, R6 idle table), threshold, macs_range, rules, calibration, rig. The peak
    model and the peripheral table are files the freeze records itself (`peak_model`, `peripheral`: {path, sha256})."""
    ctx = bundle["ctx"]
    out: dict = {"threshold": float(ctx.threshold), "macs_range": [float(x) for x in ctx.macs_range], "rig": ctx.rig, "rules": bundle["rules"]}
    for grp, sel in (("seen_model", ctx.seen), ("mode_a", ctx.new)):
        out[grp] = {f"{t}/{PRIMARY}": {**_pickle(v["model"], f"{grp}_{t}", models_dir), "qcf": float(v["qcf"]),
                                       "qcf_physics": float(v.get("qcf_physics", v["qcf"])), "macs_range": out["macs_range"]}
                    for t, v in sel.items()}
    pmodel, qp = ctx.power
    out["power"] = {**_pickle(pmodel, "power_mean_P_W", models_dir), "qcf": float(qp)}
    for k in ("load_model", "swap_model", "idle_model"):
        out[k] = _pickle(bundle[k], k, models_dir)
    parts = {"train_models": list(ctx.train_models), "desc_train": ctx.desc_train, "static_table": ctx.static_table,
             "trained_classes": frozenset(ctx.trained_classes), "op_graph_dirs": [str(d) for d in ctx.op_graph_dirs],
             "idle": bundle["idle"], "offsets": bundle["offsets"], "harness_share": bundle["share"], "r6_idle": bundle.get("r6_idle")}
    out["bundle"] = _pickle(parts, "bundle", models_dir)
    cal = bundle.get("calibration") or {}
    out["calibration"] = {"image": dict(ctx.calibration), "image_file": cal.get("image_file"), "lm": cal.get("lm")}
    for k, src in (("peak_model", "peak_model_file"), ("peripheral", "peripheral_file"), ("inputs", "inputs")):
        if bundle.get(src) is not None:
            out[k] = bundle[src]
    return out


def _bundle_records(man: dict) -> list:
    """Every file record (path, sha256) of a manifest, in the order they are loaded."""
    recs = [r for g in ("seen_model", "mode_a") for r in man.get(g, {}).values()]
    recs += [man[k] for k in ("power", "load_model", "swap_model", "idle_model", "bundle") if k in man]
    cal = man.get("calibration") or {}
    recs += [r for r in (man.get("peak_model"), man.get("peripheral"), cal.get("image_file"), cal.get("lm")) if r]
    recs += list((man.get("inputs") or {}).values())
    return recs


INPUT_KEYS = ("lm_model", "lm_table", "static_flops_l6", "static_params_l6")      # fixed `inputs` records of a freeze (plus hf_config/<stem> ...)


def _require_records(man: dict, mp) -> None:
    """LockboxError when a manifest lacks a record the quote path reads (Ruling 96): the peripheral table, the peak model, the image
    timing calibration file and the LM timing calibration, or the `inputs` records (LM model files, HF configs, static and op-graph
    files); the image calibration's sha256 must be the recorded file's. Nothing falls back to a live file."""
    cal = man.get("calibration") or {}
    need = {"peripheral": man.get("peripheral"), "peak_model": man.get("peak_model"), "calibration.image": cal.get("image"),
            "calibration.image_file": cal.get("image_file"), "calibration.lm": cal.get("lm"),
            "inputs": man.get("inputs") if isinstance(man.get("inputs"), dict) else None}
    miss = [k for k, v in need.items() if not v]
    inp = man.get("inputs") or {}
    miss += [f"inputs.{k}" for k in INPUT_KEYS if k not in inp]
    if inp and not any(k.startswith("hf_config/") for k in inp):
        miss.append("inputs.hf_config/*")
    if miss:
        raise lb.LockboxError(f"{mp} lacks the record(s) {', '.join(miss)}: not a complete R7 freeze (the quote path would read live files)")
    if not cal["image"].get("sha256") or cal["image"].get("sha256") != cal["image_file"].get("sha256"):
        raise lb.LockboxError(f"{mp}: the image calibration's sha256 differs from its recorded file")


def load_bundle(manifest=None) -> dict:
    """The frozen R7 bundle: {"ctx": R7Ctx, "load_model", "swap_model", "idle_model", "idle", "offsets", "share", "rules", "calibration",
    "peak_model", "peripheral", "r6_idle", "man"} from `manifest` (default `MANIFEST`, resolved now: reports/r7/frozen/lockbox6_frozen.json).
    Every record's sha256 is checked (`lockbox4._check_sha`) before anything is unpickled. `peak_model` is the peak-model frame and
    `peripheral` the peripheral table (None when the manifest has none). LockboxError: "R7 bundle not frozen: run lockbox6.py freeze"
    without the manifest, "no rules" for one that lacks them, "changed since the freeze" for a missing or changed file."""
    mp = Path(manifest or MANIFEST)
    if not mp.is_file():
        raise lb.LockboxError(f"{NO_BUNDLE} ({mp} does not exist)")
    man = json.loads(mp.read_text())
    if "rules" not in man or "bundle" not in man:
        raise lb.LockboxError(f"{mp} has no rules or no bundle record: not a complete R7 freeze")
    _require_records(man, mp)
    for rec in _bundle_records(man):
        lockbox4._check_sha(rec)
    b = lockbox4._load_pickle(man["bundle"])
    pick = lambda grp: {t: {"model": lockbox4._load_pickle(man[grp][f"{t}/{PRIMARY}"]), "qcf": man[grp][f"{t}/{PRIMARY}"]["qcf"],   # noqa: E731
                            "qcf_physics": man[grp][f"{t}/{PRIMARY}"]["qcf_physics"]} for t in lockbox4.MISSION_TARGETS}
    cal = man.get("calibration") or {}
    ctx = R7Ctx(pick("seen_model"), pick("mode_a"), b["train_models"], b["desc_train"], man["threshold"], tuple(man["macs_range"]),
                dict(cal["image"]), (lockbox4._load_pickle(man["power"]), man["power"]["qcf"]), static_table=b["static_table"],
                trained_classes=frozenset(b["trained_classes"]), op_graph_dirs=tuple(b["op_graph_dirs"]), rig=man.get("rig", RIG))
    import peaks
    peak = peaks.load_peak_model(man["peak_model"]["path"], explicit=True)
    peri = pd.read_csv(man["peripheral"]["path"])
    return {"ctx": ctx, "load_model": lockbox4._load_pickle(man["load_model"]), "swap_model": lockbox4._load_pickle(man["swap_model"]),
            "idle_model": lockbox4._load_pickle(man["idle_model"]), "idle": b["idle"], "offsets": b["offsets"], "share": b["harness_share"],
            "rules": man["rules"], "calibration": {"image": ctx.calibration, "lm": cal.get("lm")}, "peak_model": peak, "peripheral": peri,
            "r6_idle": b.get("r6_idle"), "man": man}


# ------------------------------------------------------------------ Task 8b: the LM timing calibration of the bundle

def lm_calibration(bundle: dict, path=None) -> dict:
    """The LM timing calibration (`lm.load_lm_timing_calibration`) of a bundle: the file the freeze recorded (`bundle["calibration"]["lm"]`:
    path, sha256), or `path` when given, or the default reports/r7/p7/lm_timing_calibration.json where the bundle records none. The
    policy is explicit: a missing or invalid file raises LockboxError (no silent fall back to raw timings), and a file whose sha256 is not
    the frozen one raises "differs from the frozen" (the quote must be the one that was scored)."""
    rec = (bundle.get("calibration") or {}).get("lm")
    cal = lm.load_lm_timing_calibration(path if path is not None else (rec["path"] if rec else None))
    if rec and cal["sha256"] != rec["sha256"]:
        raise lb.LockboxError(f"LM timing calibration {cal['path']} differs from the frozen one (sha256 {cal['sha256'][:12]} vs "
                              f"{rec['sha256'][:12]} at the freeze)")
    return cal


def load_lm_timings(paths, notes: list | None, bundle: dict, calibration_path=None) -> dict:
    """`lm.load_lm_timing(paths, notes, calibration=lm_calibration(bundle))`: the one place the LM timing records of an R7 quote are built,
    so the freeze, the scorer and the CLI map them through the same calibration and the records say so (`LMTiming.calibrated`)."""
    return lm.load_lm_timing(paths, notes, calibration=lm_calibration(bundle, calibration_path))


# ------------------------------------------------------------------ Task 8b: the R7 mission composer (B2)

def _q7(ph: dict) -> tuple:
    """The R7 per-image key (model, imgsz, quant) of a model phase: a bare phase quant `int8` is int8-static, a missing one fp32."""
    return _key((ph["model"], ph["imgsz"], ph.get("quant") or "fp32"))


def predict_mission(profile: dict, bundle: dict, timings: dict | None = None, request: str = "spec", lm=None, lm_timings: dict | None = None,
                    llm_blind_candidate: bool = False) -> dict:
    """The R7 equivalent of `lockbox5.predict_mission`: `mission.compose` of `profile` (analytics format; repeats expanded and validated,
    fan offsets checked) with the R7 bundle `bundle` (`load_bundle`, or the same keys in memory). `request` "spec" quotes blind;
    "timed" uses `timings` (`calibrated.load_timing(quants=TIMING_QUANTS)`) for the image phases and `lm_timings` (`load_lm_timings`) for the
    generate phases, a model phase being calibrated where it has a record. Refusals and tiers follow the frozen rules (P7-4, P7-5): the
    Context is `tier_context(ctx, rules)` plus the LM side from `tiers.lm_context`; per-image quotes are `predict_per_image` (a refused
    key is not quoted, a wide one widened); load and swap energies come from the bundle's load and swap models with the R7 feature rows'
    `params` and `weight_bytes`; a generate phase is tiered by `tiers.tier_of` and priced with `lm` (`tiers.with_lm_rates` fills its rates
    from a record). A profile with a radio phase is composed with Wi-Fi associated for its whole duration (`wifi_associated`, P7-5), the
    delta taken against the R6 frozen idle table `bundle["r6_idle"]` (none: not computed, and flagged). `llm_blind_candidate` (the freeze's spec
    request of G1-G3 only; the CLI never sets it): a generate phase with no profile rates and no timing record is priced blind, with its tier
    from `tiers.llm_blind_support` (refused for threads, batch, quant; wide or blind-supported otherwise), where the quote path refuses it
    (Ruling 33); it bypasses `tiers.refused_phases`' generate rule and `with_lm_rates`' raise for exactly those phases and no others.
    The result is `compose`'s plus profile (expanded, with the filled rates), per_image ({phase key: PerImage}), tiers ({phase index:
    {tier, reason, unchecked}}), mission_tier (`mission_tier`, None for a mission with no model or generate phase), group, harness_share,
    board_J; `wifi_assoc_J` when the Wi-Fi term was added."""
    if request not in ("spec", "timed"):
        raise ValueError(f"request must be 'spec' or 'timed', got {request!r}")
    ctx, rl = bundle["ctx"], bundle["rules"]
    prof = {**profile, "phases": mission.expand_repeats(profile["phases"])}
    mission.validate_profile(prof)
    offsets = bundle.get("offsets")
    phases, mhz = prof["phases"], prof["cpu_mhz"]
    fan_refuse = {i: FAN_REFUSE for i in range(len(phases))} if prof["fan_mode"] != "full" else {}      # Ruling 98: refused, not an error
    if not fan_refuse:
        lockbox4.check_offsets(prof, offsets)
    recs, lmt = (dict(timings or {}), dict(lm_timings or {})) if request == "timed" else ({}, {})
    lm_rec = (bundle.get("calibration") or {}).get("lm")
    if lm_rec:           # Ruling 96: the frozen quote uses the frozen LM calibration; raw `lm.load_lm_timing` output is refused
        bad = sorted({str(getattr(r, "calibration_sha256", None))[:12] for r in lmt.values()
                      if getattr(r, "calibration_sha256", None) != lm_rec["sha256"]})
        if bad:
            raise lb.LockboxError(f"lm_timings carry calibration sha256 {bad}, not the frozen {lm_rec['sha256'][:12]}: build them with "
                                  "r7freeze.load_lm_timings")
    tctx = dataclasses.replace(tier_context(ctx, rl, recs), **tiers.lm_context(lm, lmt, mhz), **(lm_support_fields() if llm_blind_candidate else {}))
    refuse = {**tiers.refused_phases(phases, set(rl["train_precisions"])), **fan_refuse}   # the precision rule; generate phases are tiered below
    mph = [i for i, p in enumerate(phases) if p["kind"] in mission.MODEL_KINDS and i not in refuse]
    keys = sorted({_q7(phases[i]) for i in mph})
    quoted, feats, tier_of, _ = predict_per_image(ctx, keys, mhz, rl, recs, request) if keys else ({}, pd.DataFrame(), {}, {})
    quote, blind = {}, set()
    for i in mph:
        ph = phases[i]
        odd = int(ph.get("threads", 4)) != 4 or int(ph.get("batch", 1)) != 1           # the quote tiers a key at threads 4, batch 1: a phase that differs refuses
        quote[i] = tiers.tier_of(tiers.request_of(ph), tctx) if odd else tier_of[_q7(ph)]
    for i, ph in enumerate(phases):
        if ph["kind"] != "generate" or i in fan_refuse:
            continue
        req = tiers.request_of(ph)
        # X4: the blind candidate is exactly a rate-less, record-less generate phase of an LM that is there and a pinned clock; everything else
        # (profile rates, a record, no LM, ondemand) takes the quote path's rule, so a candidate can never lift a refusal that is not the blind one
        if (llm_blind_candidate and tctx.lm_has_data and tctx.lm_pinned and req.profile_rates == 0
                and (req.model, req.seq, req.quant) not in tctx.lm_timings):
            quote[i] = tiers.llm_blind_support(req.model, req.quant, req.seq, mhz, tctx, req.threads, req.batch)
            if quote[i].tier != tiers.REFUSE:
                blind.add(i)
        else:
            quote[i] = tiers.tier_of(req, tctx)
    phase_tiers, refuse = tiers.tier_records(refuse, quote)
    live = [(i, p) for i, p in enumerate(phases) if i not in refuse]
    skip = {**refuse, **{i: "blind candidate" for i in blind}}                         # with_lm_rates raises on a rate-less phase: skip the blind ones
    rated, lm_flags = tiers.with_lm_rates(phases, tctx, skip)
    prof = {**prof, "phases": rated}
    info = {_row_key(r): r for r in feats.itertuples()}
    pimg = {mission.phase_key(p): quoted[_q7(p)] for i, p in live if p["kind"] in mission.MODEL_KINDS and _q7(p) in quoted}

    def priced(kinds, mdl):
        out = {}
        for _, p in live:
            if p["kind"] in kinds:
                r = info[_q7(p)]
                out[mission.phase_key(p)] = mdl.predict(p["model"], int(p["imgsz"]), r.precision, mhz, params=float(r.params),
                                                        weight_bytes=float(r.weight_bytes))
        return out
    import peripheral                      # lazy: peripheral imports lockbox4 / lockbox5 in its function bodies
    r6_idle = bundle.get("r6_idle")
    res = mission.compose(prof, pimg, priced(mission.LOAD_KINDS, bundle["load_model"]), lockbox4.idle_for(bundle["idle"], {**prof, "fan_mode": "full"} if fan_refuse else prof, offsets),
                          offsets if prof["fan_mode"] != "full" and not fan_refuse else None, swaps=priced(("swap",), bundle["swap_model"]),
                          idle_model=bundle["idle_model"], lm=lm, peripheral=bundle.get("peripheral"), refuse=refuse,
                          wifi_idle_W=peripheral.r6_idle_full_W(r6_idle, mhz) if r6_idle is not None else float("nan"),
                          wifi_associated=any(p["kind"] == "radio" for p in phases))
    res["flags"] += lm_flags
    if recs and any(k in recs for k in keys):
        res["flags"] += [f for f in predict_per_image_calibrated_r7(ctx, keys, mhz, recs)[1]["flags"] if f not in res["flags"]]
    if any(t.tier == tiers.WIDE for i, t in phase_tiers.items() if prof["phases"][i]["kind"] in mission.MODEL_KINDS and i not in refuse):
        res["flags"].append(WIDE_FLAG)
    sh = (bundle.get("share") or {}).get(prof["rig"])
    tiered = {i: t for i, t in phase_tiers.items() if prof["phases"][i]["kind"] in mission.MODEL_KINDS or prof["phases"][i]["kind"] == "generate"}
    res.update({"profile": prof, "per_image": pimg, "tiers": tiers.tiers_result(phase_tiers),
                "mission_tier": mission_tier(tiered, res["complete"]) if tiered else None, "group": mission_group(prof["phases"]),
                "harness_share": sh, "board_J": mission.board(res["E_J"], sh) if sh is not None else None})
    return res


# ------------------------------------------------------------------ the PROTOCOL final amendment (Task 9)

SEALED_PLACEHOLDER = "<sealed-data manifest sha256: the freeze fills this field>"
P7_HOLDOUTS = ("lockbox6", "mission3", "lmhold", "lmgen")      # the sets P7-2 is stated for
_HEX64 = re.compile(r"[0-9a-f]{64}")


def p7_2_status(timing_end: str, monsoon_start: str, monsoon_end: str) -> str:
    """P7-2 'timing on a different day from every Monsoon holdout session' for one holdout, from ISO timestamps (all naive or all
    timezone-aware, else ValueError): `not met` when the timing ended after the Monsoon session began or on a calendar day it covers, `nominal` when it ended on an earlier day but less
    than 24 h before the session began, else `met`."""
    t, a, b = (datetime.fromisoformat(x) for x in (timing_end, monsoon_start, monsoon_end))
    if len({x.tzinfo is None for x in (t, a, b)}) != 1:
        raise ValueError("p7_2_status: naive and timezone-aware timestamps are mixed")
    if t >= a or a.date() <= t.date() <= b.date():          # ended after the session began, or on a day it covers
        return "not met"
    return "nominal" if a - t < timedelta(hours=24) else "met"


def _sha(man: dict, key: str, required: bool = True) -> str:
    v = man.get(key)
    if not v:
        if required:
            raise ValueError(f"protocol_amendment: man[{key!r}] is empty")
        return SEALED_PLACEHOLDER
    if not _HEX64.fullmatch(str(v)):
        raise ValueError(f"protocol_amendment: man[{key!r}] is not a sha256 hex digest")
    return str(v)


def _p7_2_text(man: dict) -> str:
    td, cd = man["timing_day"], man["cross_day"]
    missing = [h for h in P7_HOLDOUTS if h not in {r["holdout"] for r in man["p7_2"]}]
    if missing:
        raise ValueError(f"protocol_amendment: man['p7_2'] has no row for {', '.join(missing)}")
    rows, bad = [], []
    for r in man["p7_2"]:
        st = p7_2_status(r["timing_end"], r["monsoon_start"], r["monsoon_end"])
        why = {"met": "a different day, more than 24 h before the Monsoon session",
               "nominal": "a different calendar day, but under 24 h before the Monsoon session",
               "not met": "the same calendar day as Monsoon cells"}[st]
        rows.append(f"{r['holdout']}: {st} (timing ended {r['timing_end']}, Monsoon cells {r['monsoon_start']} to {r['monsoon_end']}; {why})")
        if st != "met":
            bad.append(r["holdout"])
    out = (f"P7-2 (timing on a different day from every Monsoon holdout session), per holdout: timing day {td['start']} to {td['end']}; "
           + "; ".join(rows) + f". The timing day moved from Dec 6 to Dec 4 (Ruling 81). The cross-day reproducibility sets (d1 {cd['d1']}, d2 {cd['d2']}) still measure the day-to-day latency spread "
           "that feeds the calibrated band.")
    if bad:
        out += (f" Consequence: the calibrated-tier results for {', '.join(bad)} use timing that is not fully separated from the Monsoon "
                "session, so they are optimistic relative to the pre-registered design and are flagged as such.")
    return out


def protocol_amendment(rules: dict, man: dict) -> str:
    """The PROTOCOL.md R7 final-form entry, rendered mechanically from `freeze_rules` (`rules`) and the freeze manifest `man`
    (date, prereg_commit, table_file, table_sha, n_configs, n_models, exit_sha, changes, sealed_sha, and for P7-2 `timing_day`
    {start, end}, `cross_day` {d1, d2} and `p7_2` [{holdout, timing_end, monsoon_start, monsoon_end}], ISO timestamps). The freeze
    appends it as the last top-level bullet of PROTOCOL.md, in the same commit as the frozen predictions. It states the sealed
    measurement (Ruling 82) and the actual P7-2 outcome (Ruling 91) plainly. `sealed_sha` is an input of the freeze; without it a
    visible placeholder is rendered, never an invented value. Malformed shas raise ValueError."""
    st = rules["statuses"]
    m = float(rules["margin"])
    margin = f"M = {m * 100:g} %" + (" (the default; Ruling 58)" if m == 0.25 else "")
    periph = sorted(k for k, ok in rules.get("peripheral_reproducible", {}).items() if not ok)
    changes = man.get("changes") or "none"
    if not isinstance(changes, str):
        changes = "; ".join(str(c) for c in changes) or "none"
    int8 = "enabled (P3-a met)" if rules["int8_enabled"] else f"refused (P3-a {st['P3-a']})"
    vit = "follow the general rules (P3-b met)" if rules["vit_supported"] else f"capped at wide (P3-b {st['P3-b']})"
    llm_blind = ("gated candidates, quote path still refuses (Ruling 33)" if rules["llm_blind_candidate"]
                 else f"exploratory (P4-a {st['P4-a']}, P4-b {st['P4-b']})")
    llm_cal = "enabled (P4-c met)" if rules["llm_calibrated_enabled"] else f"refused (P4-c {st['P4-c']})"
    blind_tier = ("the LLM holdout scores blind candidates under the LLM support rule" if rules["llm_blind_candidate"]
                  else "no LLM blind candidate exists (P4-a / P4-b), so blind LLM rows are exploratory")
    cons = []
    if not rules["int8_enabled"]:
        cons.append("int8 rows (blind and calibrated, lockbox 6 included) are scored for refusal correctness and are exploratory")
    if not rules["vit_supported"]:
        cons.append("ViT rows (vit, swin, maxvit) are capped at wide and exploratory, so BATTERY_READY_VIT is not evaluable (counts as not met)")
    if not rules["llm_blind_candidate"]:
        cons.append("blind LLM rows are exploratory, so BATTERY_READY_LLM is not evaluable (counts as not met)")
    if not rules["llm_calibrated_enabled"]:
        cons.append("timed LLM requests are refused (calibrated LLM check not met (Phase 4)) and exploratory")
    cons.append("P5-a applies per peripheral unit: a mission-3 row with a camera or radio phase is gated only if every peripheral unit it "
                "uses is reproducible, otherwise it is quoted with the widened band and flag and is exploratory")
    cons.append("fp16 stays refused because no Phase 3 criterion exists for it (Ruling 34)")
    sealed = _sha(man, "sealed_sha", required=False)
    return f"""- **{man['date']}, R7 final form (Phase 7; plan `docs/superpowers/plans/2026-12-04-r7-phase7.md`, pre-registered at
  `{man['prereg_commit']}`; frozen at tag `r7-frozen`, the LLM part at tag `r7-llm-frozen`)**. This entry completes the R7 draft.
  It is committed with the frozen predictions. All Phase 7 holdout cells (lockbox 6, mission 3 including the M3A radio block, the
  LLM holdout and the generate missions G1-G3) were measured BEFORE this commit, with their data sealed (see Sealed measurement).
  The quotes and the frozen fit hold for this Pi 5 unit.
  - **Margin.** {margin}. Gates: calibrated worst energy error ≤ M/2; blind-supported worst ≤ M;
    mission band coverage ≥ 80 % with median half-width ≤ M/3; peak-envelope coverage ≥ 90 %; at least 3 rows per gate,
    else not evaluable; not evaluable counts as not met.
  - **Training set.** The R7 table plus lockbox 5 (spent at R6, scored once); swap and idle models also on mission 2.
    Table `{man['table_file']}` sha256 `{_sha(man, 'table_sha')}`, {man['n_configs']} configurations, {man['n_models']} base models.
    Only post-fix data (v3 onward) trains the models, by the user's decision: v1, v2 and lockbox 1 are excluded and their files
    are kept.
  - **Quote model.** The R7 bundle refitted once at the freeze with GRIDS_R7: AUTO_R6 for energy and latency, M4Physics
    for the calibrated tier's power. `mission-predict` keeps the R6 bundle by default; `--bundle r7` selects R7.
  - **Decisions from the ingest exits** (`reports/r7/exit_checks.csv` sha256 `{_sha(man, 'exit_sha')}`): int8 {int8}; ViT families
    {vit}; blind LLM {llm_blind}; calibrated LLM {llm_cal}; fp16 refused; peripheral units not reproducible:
    {', '.join(periph) if periph else 'none'}. The int8 flow is PyTorch eager torch.ao with the qnnpack backend (confirmed by the user).
  - **Consequences.** {'; '.join(cons)}.
  - **Tiers.** refuse → ViT cap → calibrated → blind-supported (family, novelty, MACs range, ≥ 99 % of fp32 op-graph flops
    in trained op classes) → wide. Wide quotes carry a band of at least ±M and are never gated. LLMs: blind quotes stay
    refused (Ruling 33); {blind_tier}.
  - **Holdouts.** Lockbox 6 (20 configurations × 2, unseen families alexnet, vgg, inception), mission 3 (M3A camera +
    radio, M3B > 30 min, M3C; 3 repeats), LLM holdout (danube3-500m, llama-160m, qwen3-0.6b, gemma-3-1b; 12
    configurations × 2) and generate missions G1–G3. Changes before the freeze: {changes}.
  - **Sealed measurement (Ruling 82, the user's decision).** The Phase 7 holdouts were measured before the freeze, not after
    it; this replaces freeze-before-measure for this round only. Sealing procedure: the data stays on the EliteBook in runs/p7;
    nothing is packaged, copied, derived, QC'd or aligned by the controller or any agent until both tags exist; the controller
    reads only orchestrator pass/fail/stage lines, as needed to re-run failures; a sha256 manifest of runs/p7 is taken before
    unsealing, `{sealed}`, and recorded in the freeze commit message and in PROTOCOL.md; any choice change after cells started
    requires a ruling made without reading cell data.
  - **Timing day (Ruling 91).** {_p7_2_text(man)}
  - **Scoring.** Once per holdout, by `lockbox6.py score` and `lmhold.py score`; the split flags BATTERY_READY_CALIBRATED,
    _CORE, _VIT, _LLM by `cli.py battery-ready --round r7`, as the plan's P7-6 defines them. Spent holdouts stay
    exploratory.
"""
