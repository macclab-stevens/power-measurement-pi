"""R7 ingest: the v7 cells (Monsoon, 2026-12-03) in the catalogue, the record-of-measurement filter, QC and the derive check.

The protocol is pre-registered in the "Pre-registered evaluation protocol" section of
docs/superpowers/plans/2026-12-03-r7-ingest.md, pinned to the commit PROTOCOL_COMMIT (a test keeps the section at HEAD
byte-identical to that commit). P0 of the protocol says which v7 cells count: `record_status` implements it exactly, so every
later R7 table (Mode A, LM, peripheral) selects its rows from here and never from the catalogue flags (v7 rows are neither Mode A
nor Mode L eligible, see data.R7_SOURCES). This module fits nothing.

  python r7.py ingest        check the v7 pins, derive the catalogue, write reports/r7/{qc_v7.csv, qc_v7.md, v7_ledger.csv,
                             v7_derive_check.csv} and print the counts
  python r7.py table         check the pins, write reports/r7/mode_a_configs_r7.csv (the R7 Mode A table, protocol P3 "Rows":
                             R6's cell rule over r6.TRAIN_SOURCES plus the v7 record r7q cells, int8 share on whole-model
                             MACs) and print its composition. Fits nothing.
  python r7.py mode-a --split S --target T --grids {r7,r6} [--n-jobs N]
                             one Phase 3 Mode A run (protocol P3 "Runs") on the committed R7 table: parquet under
                             derived/mode_a_r7/, a runs.jsonl line (command "mode-a-r7"). Hours long: run it in the background.
  python r7.py lm            Phase 4 (protocol P4): the LM table of the P0 record, QC-primary cells, leave-one-LM-out for L0 and L1,
                             the pick, P4-a / P4-b / P4-c; writes reports/r7/{lm_table,lm_lomo,lm_calibrated,lm_exploratory}.csv,
                             lm_model.json and phase4_exit.{csv,md}
  python r7.py phase3        refuse unless all eight runs exist for the current table sha (in the committed reports/r7/phase3_runlog.jsonl
                             or the working runs.jsonl), then score P3-a and P3-b and write
                             reports/r7/{phase3_scores,phase3_rows,phase3_exit}.csv and phase3_exit.md
  python r7.py peripheral    Phase 5 (protocol P5): camera and radio steady power, peripheral_power.csv, duty check, phase5_exit.{csv,md}
  python r7.py exit-checks   the exit summary: every P3/P4/P5 criterion (status copied from phase{3,4,5}_exit.csv), its consequence on a
                             miss, the open items; verifies peripheral_power.csv against a fresh recomputation (Ruling 65); writes
                             reports/r7/exit_checks.{csv,md}, which the Phase 7 freeze reads
"""
import argparse
import copy
import hashlib
import json
import sys
import time
import uuid
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import data
import derive
import evaluate
import lm
import mode_a_models
import peripheral
import qc
import r6
import runlog
import settings
import static
import tables

HERE = Path(__file__).parent
OUT = HERE / "reports" / "r7"
SOURCE = "v7"
EXCLUSIONS = HERE.parent / "host" / "r7_exclusions.json"
# sha256 of the packaged v7 files the R7 numbers were computed on (a mismatch means different data: stop).
V7_PINS = {
    "dataset_index.csv": "d67e56a2243b301810239b734a6eb6e4a5087a7368d48ea169507bffffad5d1a",
    "excluded.csv": "349921b6134eabeb934e45cdb759fb92ae3a3bac5e740835db1e09de867c7bbc",
    "manifest.jsonl": "fc7c60949a8624f9be70634a248556e41b2e1ed2cb08caac55992a18eff4568a",
    "results.jsonl": "14d51b2c8411d3ae9e09e36c4864710067ebe7f9aff681df9ebf88a0eaec69bf"}
EXCLUSIONS_SHA256 = "24fee77e399a4a49e0c9e9941ea9b0fff87652aa0398c3c5543fd8ad0487011e"
HOT_QUANT, HOT_MHZ = "fp32", 2400                       # Ruling 43: the hot class, whose r7lmh cells are the record
NOSERVE_UNITS = {("qwen2.5-0.5b", "fp32", 512, 2400)}    # Ruling 48: record = the two r7lmhn cells
PROTOCOL_COMMIT = "58d64e524279359f3f97f787b9f9abdea850008f"      # plan rev 1
PLAN = HERE.parent / "docs" / "superpowers" / "plans" / "2026-12-03-r7-ingest.md"
PROTOCOL_HEADING = "### Pre-registered evaluation protocol"
EXIT_COLUMNS = ["criterion_id", "phase", "criterion", "statistic", "value_pct", "bound_pct", "status", "n",
                "protocol_ref", "evidence", "note"]
EXIT_STATUSES = ("met", "not met", "not evaluable", "deferred")
DERIVE_TOL = 1e-3                                       # raw derive against derived.json
LEDGER_COLUMNS = ["cell_id", "group", "kind", "unit", "status", "role", "reason"]
TABLE = OUT / "mode_a_configs_r7.csv"
POOLED = {"base_model": "yolo11n", "precision": "fp16", "imgsz": 640, "cpu_mhz": 2400}   # the row that pools v4 and v7 cells
TRAIN_SOURCES = r6.TRAIN_SOURCES + (SOURCE,)             # the lockbox 2-4 cells stay training rows, as in R6
HOLDOUTS = r6.HOLDOUTS                                   # lockbox, lockbox5, mission2
MODELS = r6.MODELS                                       # covers resnet50, mbv2, mbv3l, googlenet, shufv2 (VISION_MODELS lacks them)
STATIC_DIRS = r6.STATIC_DIRS + ("v7_static",)            # + the ViT-B/16 288 and 384 and Swin-T 288 layer tables
# Phase 3 (protocol P3): the M4Physics power grid gains mem_terms, every other grid is R6's. The deep copy matters: the
# M4Physics entry is a nested dict that mode_a_models.GRIDS shares, and the r6 comparison runs use that object unchanged.
GRIDS_R7 = copy.deepcopy(mode_a_models.GRIDS)
GRIDS_R7["M4Physics"]["mean_P_W"] = [{"alpha": a, "mem_terms": m} for m in (False, True) for a in (0.01, 0.1, 1, 10, 100)]
GRIDS = {"r7": GRIDS_R7, "r6": mode_a_models.GRIDS}
RUNS = {1: ("S-LOMO", "energy_mJ", "r7"), 2: ("S-LOMO", "mean_P_W", "r7"), 3: ("S-LVO", "energy_mJ", "r7"),
        4: ("S-LVO", "mean_P_W", "r7"), 5: ("S-LOMO", "latency_ms", "r7"), 6: ("S-LVO", "latency_ms", "r7"),
        7: ("S-LOMO", "energy_mJ", "r6"), 8: ("S-LOMO", "mean_P_W", "r6")}
RUN_ORDER = (2, 1, 4, 3, 5, 6, 8, 7)                     # the order the chain runs them in
RUN_COMMAND = "mode-a-r7"
RUN_DIR = "mode_a_r7"
VIT_FAMILIES = ("vit", "swin", "maxvit")                 # P3-b's rows
NEW_SIZES = {("vitb16", 288), ("vitb16", 384), ("swint", 288)}
P3A = {"run": 1, "candidate": "AUTO_R6", "group": "int8", "bound": 10.0, "n_expected": 36}
P3B = {"run": 2, "candidate": "M4Physics", "group": "ViT set", "bound": 8.0, "n_expected": 28}
SCORE_COLUMNS = ["run", "split", "target", "grids", "candidate", "group", "n", "mdape_pct", "maxape_pct", "worst_config"]
FEATURE_NOTES = (
    "Feature notes (rulings before any fit)\n\n"
    "- `params` (and `log_params`, `weight_bytes`) are whole-model counts: the parameters the inference forward reads "
    "(Ruling 55, with 55b and 55c; `static_params_r7.csv`, `params_basis=\"total\"`). The layer table's count is kept as `params_layer`.\n"
    "- The int8 share `quant_mac_share` is the quantized layers' fraction of whole-model MACs (Ruling S6/9, `share_basis=\"total\"`).\n")
UNIT_COLUMNS = ["stem", "quant", "seq", "cpu_mhz"]       # the unit tuple split out, empty for non-LM cells in the ledger


# ------------------------------------------------------------------ pins, header, exit rows, the pinned protocol

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def check_pins(root=None) -> None:
    """Raise ValueError, naming the file, when a packaged v7 file or host/r7_exclusions.json is not the pinned one."""
    root = Path(root) if root else settings.data_root()
    pins = [(root / SOURCE / name, sha) for name, sha in V7_PINS.items()] + [(EXCLUSIONS, EXCLUSIONS_SHA256)]
    for path, want in pins:
        if not path.is_file():
            raise ValueError(f"{path}: pinned R7 file is missing")
        got = _sha256(path)
        if got != want:
            raise ValueError(f"{path}: sha256 {got} differs from the pinned {want}")


def header_line(kind: str = "") -> str:
    """First line of every R7 report: the pinned protocol commit and the plan; "exploratory" marks an exploratory file."""
    line = f"protocol_commit {PROTOCOL_COMMIT} plan {PLAN.relative_to(HERE.parent)}"
    return line + (" exploratory" if kind == "exploratory" else "")


def exit_row(**fields) -> dict:
    """One exit-criterion row with exactly EXIT_COLUMNS (phase3/4/5_exit.csv and exit_checks.csv)."""
    missing, extra = [c for c in EXIT_COLUMNS if c not in fields], [k for k in fields if k not in EXIT_COLUMNS]
    if missing or extra:
        raise ValueError(f"exit_row: missing {missing}, unknown {extra}")
    if fields["status"] not in EXIT_STATUSES:
        raise ValueError(f"exit_row: status {fields['status']!r} is not one of {EXIT_STATUSES}")
    return {c: fields[c] for c in EXIT_COLUMNS}


def protocol_section(text: str) -> str:
    """The lines from the protocol heading up to, not including, the `---` line before `### Task 1`."""
    lines = text.splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith(PROTOCOL_HEADING))
    for i in range(start + 1, len(lines)):
        if lines[i] == "---" and next((l for l in lines[i + 1:] if l.strip()), "").startswith("### Task 1"):
            return "\n".join(lines[start:i]) + "\n"
    raise ValueError("protocol_section: no `---` line before `### Task 1`")


# ------------------------------------------------------------------ the v7 catalogue and protocol P0

def group_of(cell_id: str) -> str:
    return cell_id.split("_", 1)[0]


def kind_of(cell_id: str) -> str:
    """The r7p kind (camera, duty or radio): the second token of the id; empty for the other groups."""
    return cell_id.split("_")[1] if group_of(cell_id) == "r7p" else ""


def v7_cells(cat: pd.DataFrame) -> pd.DataFrame:
    """The catalogue's v7 rows plus group, kind and, for LM cells, stem, seq, gen and unit (stem, quant, seq, cpu_mhz)."""
    v = cat[cat["source"] == SOURCE].reset_index(drop=True).copy()
    v["group"] = v["cell_id"].map(group_of)
    v["kind"] = v["cell_id"].map(kind_of)
    stem, seq, gen = [], [], []
    for r in v.itertuples():
        if r.task == "lm":
            m = data.read_meta(r.path)
            stem.append(lm.bare_name(m["model"]))
            seq.append(int(m["seq_len"]))
            gen.append(int(m.get("gen_tokens") or 0))
        else:
            stem.append(None), seq.append(np.nan), gen.append(np.nan)
    v["stem"], v["seq"], v["gen"] = stem, seq, gen
    v["unit"] = [(s, q, int(n), int(c)) if t == "lm" else None
                 for s, q, n, c, t in zip(v["stem"], v["quant"], v["seq"].fillna(0), v["cpu_mhz"], v["task"])]
    return v


def load_exclusions() -> dict:
    """The "cells" dict of host/r7_exclusions.json: excluded id -> {reason, replacement}."""
    return json.loads(EXCLUSIONS.read_text())["cells"]


def _status(cid: str, group: str, kind: str, unit, quant: str, excl: dict) -> tuple[str, str, str]:
    """(status, role, reason) of one cell, protocol P0."""
    if cid in excl:
        return "excluded", "none", f"Ruling 47: {excl[cid].get('reason', '')}; replaced by {excl[cid].get('replacement')}"
    if group == "r7q":
        return "record", "p3", ""
    if group == "r7p":
        if kind == "duty":
            return "exploratory", "none", "Ruling 30: duty cycles, one repeat each"
        return "record", "p5", ""
    if group == "r7lmprobe":
        return "exploratory", "none", "probe: record r7lm cells measure its configuration"
    hot = unit is not None and unit[1] == HOT_QUANT and unit[3] == HOT_MHZ
    if group == "r7lm":
        if hot:
            return "exploratory", "none", "Ruling 43: hot class, r7lmh is the record"
        return "record", "p4-bf16" if quant == "bf16" else "p4", ""
    if group == "r7lmh":
        if unit in NOSERVE_UNITS:
            return "exploratory", "none", "Ruling 48: r7lmhn is the record for this unit"
        return "record", "p4", "Ruling 43: hot class record"
    if group == "r7lmhn":
        return "record", "p4", "Ruling 48: serve-less hot cell is the record"
    raise ValueError(f"record_status: unknown R7 group {group!r} for {cid}")


def record_status(cells: pd.DataFrame, exclusions: dict | None = None) -> pd.DataFrame:
    """Protocol P0 per cell: status record / exploratory / excluded, role (p3 r7q, p4 gated LM, p4-bf16, p5 camera and radio,
    none) and the reason that cites the ruling. `cells` needs cell_id, quant, cpu_mhz and, for LM cells, stem and seq."""
    excl = load_exclusions() if exclusions is None else exclusions
    rows = []
    for r in cells.itertuples():
        g, k = group_of(r.cell_id), kind_of(r.cell_id)
        unit = None
        if g.startswith("r7lm"):
            unit = (r.stem, r.quant, int(r.seq), int(r.cpu_mhz))
        st, role, why = _status(r.cell_id, g, k, unit, r.quant, excl)
        rows.append(dict(cell_id=r.cell_id, group=g, kind=k, unit=unit, status=st, role=role, reason=why))
    return pd.DataFrame(rows, columns=LEDGER_COLUMNS)


P0_EXPECTED = {"cells": 254, "excluded": 1, "record LM cells": 104, "exploratory LM cells": 23, "r7q record cells": 100,
               "r7p camera record cells": 12, "r7p radio record cells": 8, "r7p duty exploratory cells": 6}
P3_EXPECTED = {"configurations": 153, "base models": 35, "fp32": 113, "int8": 36, "fp16": 4}


def check_p0_counts(ledger: pd.DataFrame) -> list[str]:
    """The protocol's P0 expected counts (as packaged, before QC) against a ledger (`record_status` plus group / kind); returns the
    mismatches, empty when all hold. `ingest` refuses on any, as `lm` and `peripheral` do."""
    lm_ = ledger["group"].str.startswith("r7lm")
    rec, exp = ledger["status"] == "record", ledger["status"] == "exploratory"
    p = ledger["group"] == "r7p"
    got = {"cells": len(ledger), "excluded": int((ledger["status"] == "excluded").sum()), "record LM cells": int((lm_ & rec).sum()),
           "exploratory LM cells": int((lm_ & exp).sum()), "r7q record cells": int(((ledger["group"] == "r7q") & rec).sum()),
           "r7p camera record cells": int((p & rec & (ledger["kind"] == "camera")).sum()),
           "r7p radio record cells": int((p & rec & (ledger["kind"] == "radio")).sum()),
           "r7p duty exploratory cells": int((p & exp & (ledger["kind"] == "duty")).sum())}
    return [f"{k}: {got[k]}, expected {v}" for k, v in P0_EXPECTED.items() if got[k] != v]


def check_p3_counts(t: pd.DataFrame) -> list[str]:
    """The protocol's P3 composition of the R7 Mode A table (153 configurations, 35 base models, 113 fp32 / 36 int8 / 4 fp16 rows);
    returns the mismatches. `table` refuses on any."""
    n = t["precision"].value_counts()
    got = {"configurations": len(t), "base models": int(t["base_model"].nunique()), **{k: int(n.get(k, 0)) for k in ("fp32", "int8", "fp16")}}
    return [f"{k}: {got[k]}, expected {v}" for k, v in P3_EXPECTED.items() if got[k] != v]


QC_VOCAB_NOTE = ("v7 label vocabulary (Ruling 52): the known phase labels here are `qc.R7_KNOWN`, which extends R6's by the "
                 "run-time mission phases `mission:<i>:<kind>` and the end-of-run marker `done` (a harness event that run.py writes "
                 "in every cell; a trace sample falls inside its interval in 1 of 254 v7 cells by coincidence). R6's own QC, tables "
                 "and frozen outputs do not use the extension.")


# ------------------------------------------------------------------ QC and the derive check

def qc_v7(cat: pd.DataFrame, der: pd.DataFrame) -> pd.DataFrame:
    """qc.run_qc over the v7 rows with the v7-only known labels (mission:*, done)."""
    v = cat[cat["source"] == SOURCE].reset_index(drop=True)
    return qc.run_qc(v, der, qc.bounds_from_cfg(), known=qc.R7_KNOWN)


def qc_primary_v7() -> set:
    """The QC-primary v7 cell ids, from the committed reports/r7/qc_v7.csv."""
    p = OUT / "qc_v7.csv"
    if not p.is_file():
        raise FileNotFoundError(f"{p} is missing: run `python r7.py ingest`")
    q = pd.read_csv(p)
    return set(q.loc[q["primary"].astype(bool), "cell_id"])


def _rel(a, b) -> float:
    return abs(a - b) / abs(b) if b else (0.0 if a == b else float("inf"))


def derive_check(cells: pd.DataFrame, der: pd.DataFrame) -> pd.DataFrame:
    """One row per (LM cell, mode): derive's raw per-frame energy and latency (per image x batch) against derived.json by_mode,
    as relative differences. The slip-excluded energy (what lm.lm_table uses) is reported against derived.json too, but it is
    not tested: it differs by design in cells with slips. Only the raw columns are held to DERIVE_TOL."""
    d = der.set_index(["cell_id", "mode"])
    rows = []
    for c in cells.itertuples():
        by_mode = (data.read_json_opt(c.path, "derived.json") or {}).get("by_mode") or {}
        for mode, ref in by_mode.items():
            if (c.cell_id, mode) not in d.index:        # never skipped silently: a flagged row with NaN differences
                nan = float("nan")
                rows.append({"cell_id": c.cell_id, "mode": mode, "n_frames": 0, "energy_raw_mJ": nan,
                             "energy_json_mJ": nan, "energy_rel_diff": nan, "latency_raw_ms": nan, "latency_json_ms": nan,
                             "latency_rel_diff": nan, "energy_excl_mJ": nan, "energy_excl_rel_diff": nan, "missing": True})
                continue
            r = d.loc[(c.cell_id, mode)]
            b = float(r["batch"])
            e, t = float(r["energy_mJ_per_image_raw"]) * b, float(r["latency_ms_per_image_raw"]) * b
            ee, tt = float(ref["energy_per_frame_mJ"]), float(ref["latency_ms_per_frame"])
            ex = float(r["energy_mJ_per_image"]) * b
            rows.append({"cell_id": c.cell_id, "mode": mode, "n_frames": int(r["n_frames"]),
                         "energy_raw_mJ": e, "energy_json_mJ": ee, "energy_rel_diff": _rel(e, ee),
                         "latency_raw_ms": t, "latency_json_ms": tt, "latency_rel_diff": _rel(t, tt),
                         "energy_excl_mJ": ex, "energy_excl_rel_diff": _rel(ex, ee), "missing": False})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ the R7 Mode A table (protocol P3 "Rows")

def static_features(cat: pd.DataFrame) -> pd.DataFrame:
    """r6.static_features with the v7 layer-table folder and static_flops_r7.csv beside static_flops.csv: the R7 table's only
    source of whole-model MACs (R1-R6 paths read static_flops.csv alone). `params` is the whole-model parameter count of
    static_params_r7.csv (Ruling 55; `params_layer` keeps the layer table's), so log_params, weight_bytes and the model
    descriptor count the parameters the layer table misses (attention in_proj / out_proj, tokens, position tables)."""
    extra = static.static_layer_tables()
    for d in STATIC_DIRS:
        extra.update(static.static_layer_tables(HERE / d))
    return static.static_table(cat, extra, flops_extra=(static.FLOPS_R7_CSV,),
                              params_basis="total")


def deploy_cells(cat: pd.DataFrame, sources=None, models=None) -> pd.DataFrame:
    """The catalogue rows of the R7 table: r6.deploy_cells' five-clause filter (image task, base model in `models`, no serve
    rate / soak / concurrency, pinned clock, fan full, hooks off) over `sources`, where a v7 row is also kept only when
    it is a P0 record cell of role p3 (an r7q cell, not excluded). `sources` / `models` default to TRAIN_SOURCES / MODELS (the
    ingest table); the Phase 7 frozen table passes its own (`r7freeze.build_frozen_table`), so the filter has one copy.
    Reimplemented, not called: r6.deploy_cells reads r6.TRAIN_SOURCES. Sets `mode_a_eligible` for the kept rows, as r6's does."""
    sources = TRAIN_SOURCES if sources is None else tuple(sources)
    models = MODELS if models is None else tuple(models)
    c = cat[cat["source"].isin(sources)].copy()
    ok = ((c["task"] == "image") & c["base_model"].isin(models) & c["serve_fps"].isna() & c["soak_minutes"].isna()
          & c["concurrent_mode"].isna() & (c["governor"] == "pinned") & (c["fan_mode"] == "full")
          & (c["layer_hooks"].astype(str) == "off"))
    v7 = c[ok & (c["source"] == SOURCE)]            # image task only: P0 needs an LM unit's stem and seq, an image cell has none
    if len(v7):
        st = record_status(v7, load_exclusions())
        ok &= ~c["cell_id"].isin(set(v7["cell_id"]) - set(st.loc[(st["status"] == "record") & (st["role"] == "p3"), "cell_id"]))
    c["mode_a_eligible"] = ok
    return c[ok].reset_index(drop=True)


def missing_static(cat: pd.DataFrame) -> list:
    """The sorted (base_model, imgsz) pairs of the table's v7 r7q cells that have no row in static_features(cat)."""
    d = deploy_cells(cat)
    d = d[d["source"] == SOURCE]
    have = set(static_features(cat).index)
    return sorted({(r.base_model, int(r.imgsz)) for r in d.itertuples()} - have)


def qc_primary(cat: pd.DataFrame, der: pd.DataFrame) -> set:
    """QC-primary ids: R6's (reports/qc_cells.csv plus lockbox 4) and the v7 QC's (reports/r7/qc_v7.csv)."""
    return r6._qc_primary(cat, der) | qc_primary_v7()


def _inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    cat = data.catalogue()
    return cat, derive.derive_all(cat, cache=True)


def build_table(inputs: tuple | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(R7 configuration table, model descriptor): P3 "Rows". Weight bytes per precision, the int8 share on whole-model MACs
    (`share_basis="total"`; R7 prediction rows must use the same basis). `inputs` = (catalogue, derive rows) lets the caller
    build them once."""
    check_pins()
    cat, der = inputs if inputs else _inputs()
    qcf = pd.DataFrame({"cell_id": sorted(qc_primary(cat, der)), "primary": True})
    st = static_features(cat)
    t = tables.mode_a_table(deploy_cells(cat), der, qcf, st, holdouts=HOLDOUTS, precision_bytes=True, share_basis="total")
    return t, static.model_descriptor(st)


def table_report(t: pd.DataFrame, cat: pd.DataFrame, der: pd.DataFrame) -> list[str]:
    """The `table` command's printout: counts by precision, row origin and base model, the r7q configurations with no primary
    cell, and the pooled yolo11n fp16 2400 row (v4 cells against v7 cells)."""
    p = t[(t["base_model"] == POOLED["base_model"]) & (t["precision"] == POOLED["precision"])
          & (t["imgsz"] == POOLED["imgsz"]) & (t["cpu_mhz"] == POOLED["cpu_mhz"]) & (t["batch"] == 1)]
    if len(p) != 1:
        raise ValueError(f"table_report: expected one pooled {POOLED} row, found {len(p)}")
    src = cat.set_index("cell_id")["source"]
    origin = t["cell_ids"].map(lambda ids: "+".join(sorted({"v7" if src[i] == SOURCE else "R6" for i in ids.split(";")})))
    lines = [f"{len(t)} configurations, {t['base_model'].nunique()} base models, {int(t['n_cells'].sum())} cells"]
    lines.append("per precision: " + ", ".join(f"{k} {v}" for k, v in t["precision"].value_counts().items()))
    lines.append("per row origin: " + ", ".join(f"{k} {v}" for k, v in origin.value_counts().items()))
    lines.append("per base model:\n" + t.groupby("base_model").size().to_string())
    d = deploy_cells(cat)
    d = d[d["source"] == SOURCE]
    keys = pd.Series([tables.config_key(r) for _, r in d.iterrows()], index=d.index)
    dropped = sorted(set(keys) - set(t["config_key"]))
    lines.append(f"r7q configurations dropped for lack of a primary cell: {len(dropped)}" + "".join(f"\n  {k}" for k in dropped))
    f = der[der["mode"] == tables.MODE].set_index("cell_id")
    for r in p.itertuples():
        by = {"v4": [i for i in r.cell_ids.split(";") if src[i] == "v4"], "v7": [i for i in r.cell_ids.split(";") if src[i] == SOURCE]}
        lines.append(f"pooled {r.config_key}: n_cells {r.n_cells}")
        for col, name in [("energy_mJ_per_image", "energy mJ"), ("latency_ms_per_image", "latency ms"), ("mean_P_W", "power W")]:
            a, b = (float(f.loc[by[k], col].mean()) if by[k] else float("nan") for k in ("v4", "v7"))
            lines.append(f"  {name}: v4 cells ({len(by['v4'])}) {a:.4f}, v7 cells ({len(by['v7'])}) {b:.4f}, v7/v4 {b / a - 1:+.2%}")
    return lines


# ------------------------------------------------------------------ CLI

def cmd_ingest(a) -> int:
    check_pins()
    cat = data.catalogue()
    der = derive.derive_all(cat, cache=True)
    v = v7_cells(cat)
    der7 = der[der["cell_id"].isin(set(v["cell_id"]))]
    q = qc_v7(cat, der7)
    st = record_status(v, load_exclusions())
    ledger = st.merge(q[["cell_id", "include", "primary", "rules"]], on="cell_id", how="left")
    lm_unit = ledger["unit"].map(lambda u: u if u is not None else (None,) * 4)
    for i, col in enumerate(UNIT_COLUMNS):
        ledger[col] = lm_unit.map(lambda u, i=i: u[i])
    ledger["seq"] = ledger["seq"].astype("Int64")
    ledger["cpu_mhz"] = ledger["cpu_mhz"].astype("Int64")
    chk = derive_check(v[v["task"] == "lm"], der7)
    bad = check_p0_counts(ledger)
    if bad:
        print("ingest refuses: the counts differ from the protocol's (P0): " + "; ".join(bad))
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    q.to_csv(OUT / "qc_v7.csv", index=False)
    (OUT / "qc_v7.md").write_text(header_line() + "\n\n" + QC_VOCAB_NOTE + "\n\n" + qc.report_md(q, cat[cat["source"] == SOURCE], qc.bounds_from_cfg(),
                                                                        known=qc.R7_KNOWN))
    ledger.to_csv(OUT / "v7_ledger.csv", index=False)
    chk.to_csv(OUT / "v7_derive_check.csv", index=False)
    print(f"{len(v)} v7 cells")
    print(pd.crosstab(ledger["group"], ledger["status"], margins=True).to_string())
    rc = qc.rule_counts(q, cat[cat["source"] == SOURCE])
    print("QC rule counts (v7):")
    print(rc["all"].to_string())
    bad = ledger[(ledger["status"] == "record") & ~ledger["primary"].astype(bool)]
    print(f"record cells that are not QC-primary: {len(bad)}")
    for r in bad.itertuples():
        print(f"  {r.cell_id}: rules {r.rules or '-'}")
    w = chk.loc[chk["energy_rel_diff"].idxmax()]
    wl = chk.loc[chk["latency_rel_diff"].idxmax()]
    print(f"worst raw derive difference: energy {w['energy_rel_diff']:.3g} ({w['cell_id']} {w['mode']}), "
          f"latency {wl['latency_rel_diff']:.3g} ({wl['cell_id']} {wl['mode']}); "
          f"slip-excluded energy worst {chk['energy_excl_rel_diff'].max():.3g} (not tested)")
    print(f"derive rows missing: {int(chk['missing'].sum())}")
    return 0 if max(w["energy_rel_diff"], wl["latency_rel_diff"]) < DERIVE_TOL and not chk["missing"].any() else 1


def cmd_table(a) -> int:
    cat, der = _inputs()
    t, _ = build_table((cat, der))
    bad = check_p3_counts(t)
    if bad:
        print("table refuses: the counts differ from the protocol's (P3): " + "; ".join(bad))
        return 1
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(TABLE, index=False)
    print(f"-> {TABLE}")
    print("\n".join(table_report(t, cat, der)))
    return 0


# ------------------------------------------------------------------ Phase 3: the Mode A runs and the exit report

def load_table() -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """(committed R7 Mode A table, model descriptor, sha256 of its CSV text as r6.load_table computes it). The sha is what a
    run's runlog line carries and what `latest_run` matches, so a rebuilt table never reuses an old run."""
    t = pd.read_csv(TABLE)
    sha = hashlib.sha256(t.to_csv(index=False).encode()).hexdigest()
    return t, static.model_descriptor(static_features(data.catalogue())), sha


PHASE3_RUNLOG = OUT / "phase3_runlog.jsonl"             # the eight `mode-a-r7` runlog lines Phase 3 cites, committed (Ruling 76)


def _runlines(path) -> list:
    path = Path(path)
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.is_file() else []


def latest_run(split: str, target: str, grids: str, table_sha: str) -> dict | None:
    """The latest runlog line of command mode-a-r7 for (split, target, grids) on table `table_sha` whose parquet exists, with
    its `path` added; None when there is none. Lines come from the committed `PHASE3_RUNLOG` (analytics/runs.jsonl is never staged,
    so the run <-> table sha <-> code sha link is kept here) and from `runlog.DEFAULT_LOG`, which is read after it: a run id in both
    takes the working log's line, and the working log's runs are the later ones. Both are read at call time (tests monkeypatch them)."""
    by_id: dict = {}
    for rec in _runlines(PHASE3_RUNLOG) + _runlines(runlog.DEFAULT_LOG):
        by_id.pop(rec.get("run_id"), None)              # a re-listed run id moves to the working log's position
        by_id[rec.get("run_id")] = rec
    best = None
    for r in by_id.values():
        if (r.get("command"), r.get("split"), r.get("target"), r.get("grids"), r.get("table_sha256")) \
                != (RUN_COMMAND, split, target, grids, table_sha):
            continue
        p = settings.derived_dir() / RUN_DIR / f"{r['run_id']}.parquet"
        if p.is_file():
            best = {**r, "path": str(p)}
    return best


def cmd_mode_a(a) -> int:
    import mode_a
    import splits
    t, desc, sha = load_table()
    seed = settings.seed()
    sp = splits.make_splits(t, seed)[a.split]
    out = settings.derived_dir() / RUN_DIR
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    res = mode_a.run_split(t, sp, a.target, seed, desc, a.n_jobs, grids=GRIDS[a.grids])
    wall = time.perf_counter() - t0
    run_id = uuid.uuid4().hex
    res.to_parquet(out / f"{run_id}.parquet", index=False)
    runlog.append({"run_id": run_id, "command": RUN_COMMAND, "label": "monsoon", "split": a.split, "target": a.target,
                   "grids": a.grids, "seed": seed, "table_sha256": sha, "n_folds": len(sp), "wall_s": round(wall, 1),
                   "protocol_commit": PROTOCOL_COMMIT})
    g = res[res["candidate"] == "AUTO_R6"]
    print(f"monsoon {a.split} {a.target} grids {a.grids}: {len(sp)} folds, AUTO_R6 MdAPE "
          f"{evaluate.metrics(g['y_true'], g['y_pred'])['mdape']:.4f}, "
          f"{int(g['extrapolated'].sum())} extrapolated rows, {wall:.0f} s", flush=True)
    return 0


def _is_v7_row(cell_ids: str) -> bool:
    """A table row's origin is v7 when any of its cells is a v7 cell (a v7 group prefix r7q / r7lm... / r7p)."""
    return any(c.split("_", 1)[0].startswith("r7") for c in str(cell_ids).split(";"))


def _group_masks(d: pd.DataFrame) -> dict:
    """The score groups of P3 "Reported beside them", as boolean masks over `d` (results joined to the table)."""
    fam = d["base_model"].map(mode_a_models.family_of)
    v7 = d["cell_ids"].map(_is_v7_row)
    size = pd.Series([(m, int(i)) in NEW_SIZES for m, i in zip(d["base_model"], d["imgsz"])], index=d.index)
    return {"all": pd.Series(True, index=d.index), "fp32": d["precision"] == "fp32", "int8": d["precision"] == "int8",
            "fp16": d["precision"] == "fp16", "int8-static": d["quant"] == "int8-static",
            "int8-dynamic": d["quant"] == "int8-dynamic", "origin R6": ~v7, "origin v7": v7,
            "ViT set": fam.isin(VIT_FAMILIES), "vit-only": fam == "vit", "new sizes": size}


def _joined(res: pd.DataFrame, t: pd.DataFrame) -> pd.DataFrame:
    cols = ["config_key", "precision", "quant", "imgsz", "cell_ids"]
    d = res.merge(t[cols], on="config_key", how="left", validate="many_to_one")
    d["ape"] = (d["y_pred"] / d["y_true"] - 1).abs()
    return d


def phase3_scores(results: dict, t: pd.DataFrame) -> pd.DataFrame:
    """One row per (run, candidate, group): n, MdAPE and MaxAPE in percent, and the worst row's config_key. `results` is
    keyed by run number (RUNS); the groups are `_group_masks`'. A group with no rows has no row."""
    rows = []
    for n in sorted(results):
        split, target, grids = RUNS[n]
        d = _joined(results[n], t)
        masks = _group_masks(d)
        for cand, dc in d.groupby("candidate", sort=False):
            for name, m in masks.items():
                g = dc[m.loc[dc.index]]
                if not len(g):
                    continue
                rows.append({"run": n, "split": split, "target": target, "grids": grids, "candidate": cand, "group": name,
                             "n": len(g), "mdape_pct": 100 * g["ape"].median(), "maxape_pct": 100 * g["ape"].max(),
                             "worst_config": g.loc[g["ape"].idxmax(), "config_key"]})
    return pd.DataFrame(rows, columns=SCORE_COLUMNS)


def phase3_exit(scores: pd.DataFrame, run_ids: dict) -> pd.DataFrame:
    """Rows P3-a (run 1, AUTO_R6, int8 rows, MdAPE <= 10 %) and P3-b (run 2, M4Physics, vit / swin / maxvit rows, MaxAPE
    <= 8 %), computed on unrounded values; a bound is inclusive. A run absent from `scores` is a refusal (ValueError), a run
    without rows of the group is `not evaluable`."""
    missing = [r for r in (P3A["run"], P3B["run"]) if r not in set(scores["run"])]
    if missing:
        raise ValueError("phase3_exit: " + ", ".join(f"run {r} ({RUNS[r][0]} {RUNS[r][1]} {RUNS[r][2]})" for r in missing)
                         + " missing from the scores")
    out = []
    for crit, ref, stat, col, what in ((P3A, "P3-a", "MdAPE", "mdape_pct", "int8 energy, S-LOMO"),
                                       (P3B, "P3-b", "MaxAPE", "maxape_pct", "ViT power worst, S-LOMO")):
        g = scores[(scores["run"] == crit["run"]) & (scores["candidate"] == crit["candidate"]) & (scores["group"] == crit["group"])]
        n, val = (int(g["n"].iloc[0]), float(g[col].iloc[0])) if len(g) else (0, float("nan"))
        status = "not evaluable" if not len(g) or not np.isfinite(val) else ("met" if val <= crit["bound"] else "not met")
        note = f"{crit['candidate']} on the {crit['group']} rows of run {crit['run']}; n {n} (expected {crit['n_expected']})"
        if len(g):
            note += f"; worst row {g['worst_config'].iloc[0]}"
        out.append(exit_row(criterion_id=ref, phase="3", criterion=what, statistic=f"{stat} {crit['candidate']}",
                            value_pct=val, bound_pct=crit["bound"], status=status, n=n, protocol_ref=f"{ref} (protocol P3 Metrics)",
                            evidence=f"run {crit['run']} {run_ids.get(crit['run'], '')}".strip(), note=note))
    return pd.DataFrame(out, columns=EXIT_COLUMNS)


def mem_terms_picks(results: dict) -> pd.DataFrame:
    """Per run and outer fold: did M4Physics's inner CV choose mem_terms True? Read from the M4Physics rows' `params` JSON:
    the power params for mean_P_W runs, params["power"] for energy runs; latency runs have no power part and give no row, and a
    grid without the key (the r6 grids) reads as False."""
    rows = []
    for n in sorted(results):
        _, target, _ = RUNS[n]
        if target == "latency_ms":
            continue
        d = results[n]
        d = d[d["candidate"] == "M4Physics"]
        for fold, g in d.groupby("fold", sort=True):
            p = json.loads(g["params"].iloc[0])
            pw = p.get("power", {}) if target == "energy_mJ" else p
            rows.append({"run": n, "fold": fold, "mem_terms": bool(pw.get("mem_terms", False))})
    return pd.DataFrame(rows, columns=["run", "fold", "mem_terms"]).astype({"mem_terms": bool})


def _md_table(df: pd.DataFrame, floatfmt: str = "{:.2f}") -> str:
    cols = list(df.columns)
    fmt = lambda v: floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v)   # noqa: E731
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def _score_grid(scores: pd.DataFrame, run: int, cands, groups) -> pd.DataFrame:
    """Rows = candidate x group, columns n, MdAPE %, MaxAPE %, worst config, of one run."""
    s = scores[(scores["run"] == run) & scores["candidate"].isin(cands) & scores["group"].isin(groups)].copy()
    s["_c"] = s["candidate"].map({c: i for i, c in enumerate(cands)})
    s["_g"] = s["group"].map({g: i for i, g in enumerate(groups)})
    return s.sort_values(["_c", "_g"])[["candidate", "group", "n", "mdape_pct", "maxape_pct", "worst_config"]]


def phase3_rows(results: dict, t: pd.DataFrame) -> pd.DataFrame:
    """The scored rows of P3-a and P3-b: config_key, y_true, y_pred and ape (a fraction), with the criterion id."""
    parts = []
    for crit, ref in ((P3A, "P3-a"), (P3B, "P3-b")):
        d = _joined(results[crit["run"]], t)
        d = d[(d["candidate"] == crit["candidate"]) & _group_masks(d)[crit["group"]]]
        parts.append(d.assign(criterion_id=ref, run=crit["run"])[["criterion_id", "run", "candidate", "base_model", "config_key",
                                                                   "y_true", "y_pred", "ape"]])
    return pd.concat(parts, ignore_index=True)


def phase3_md(scores, exit_df, rows, picks, run_ids, walls, sha) -> str:
    """phase3_exit.md: header, pins and ids, feature notes, the two criteria, per-precision tables, losers, mem_terms picks,
    r7 against r6 grids and the worst rows."""
    L = [header_line(), "", "# Phase 3 exit report (protocol P3): int8, fp16 and ViT input sizes", "",
         "pins OK (`check_pins()`: the four v7 files and host/r7_exclusions.json match the pinned sha256).", "",
         f"table sha256 `{sha}` (`mode_a_configs_r7.csv`)", "",
         _md_table(pd.DataFrame([{"run": n, "split": RUNS[n][0], "target": RUNS[n][1], "grids": RUNS[n][2],
                                  "run_id": run_ids[n], "wall_s": walls.get(n)} for n in sorted(run_ids)]), "{:.1f}"), "",
         "## " + FEATURE_NOTES.rstrip(), "",
         "## The two criteria", "",
         "Met when the unrounded value is <= the bound. A miss changes nothing in the quote path (protocol P3 On a miss).", "",
         _md_table(exit_df[["criterion_id", "criterion", "statistic", "value_pct", "bound_pct", "status", "n", "evidence"]], "{:.4f}"), ""]
    for _, r in exit_df.iterrows():
        L.append(f"- {r['criterion_id']}: {r['statistic']} {r['value_pct']:.4f} % against {r['bound_pct']} %, "
                 f"**{r['status']}**, n {r['n']}. {r['note']}")
    L += ["", "## Per precision, per split (AUTO_R6 and M4Physics, r7 grids)", ""]
    groups = ["all", "fp32", "fp16", "int8"]
    for split in ("S-LOMO", "S-LVO"):
        for target in ("energy_mJ", "mean_P_W", "latency_ms"):
            n = next(k for k, v in RUNS.items() if v == (split, target, "r7"))
            L += [f"### {split} {target} (run {n})", "", _md_table(_score_grid(scores, n, ["AUTO_R6", "M4Physics"], groups)), ""]
    L += ["## Further breakdowns (int8 kind, row origin, ViT sets, new sizes)", ""]
    more = ["int8-static", "int8-dynamic", "origin R6", "origin v7", "ViT set", "vit-only", "new sizes"]
    for n in (1, 2):
        L += [f"### run {n} ({RUNS[n][1]})", "", _md_table(_score_grid(scores, n, ["AUTO_R6", "M4Physics"], more)), ""]
    L += ["## Losers: every candidate on the criterion rows", ""]
    for crit, ref in ((P3A, "P3-a"), (P3B, "P3-b")):
        key = "mdape_pct" if ref == "P3-a" else "maxape_pct"                  # each table is ordered by its criterion's statistic
        g = scores[(scores["run"] == crit["run"]) & (scores["group"] == crit["group"])].sort_values(key)
        L += [f"### {ref}: run {crit['run']}, group {crit['group']} (sorted by {key})", "",
              _md_table(g[["candidate", "n", "mdape_pct", "maxape_pct", "worst_config"]]), ""]
    L += ["### Every candidate, all rows, runs 1-8", "",
          _md_table(scores[scores["group"] == "all"].sort_values(["run", "mdape_pct"])[["run", "split", "target", "grids", "candidate", "n", "mdape_pct", "maxape_pct"]]), ""]
    L += ["## mem_terms picks (M4Physics power part, outer folds that chose mem_terms True)", ""]
    if len(picks):
        pk = picks.groupby("run")["mem_terms"].agg(["sum", "count"]).reset_index()
        pk.columns = ["run", "folds_true", "folds"]
        pk["split"] = pk["run"].map(lambda n: RUNS[n][0])
        pk["target"] = pk["run"].map(lambda n: RUNS[n][1])
        pk["grids"] = pk["run"].map(lambda n: RUNS[n][2])
        L += [_md_table(pk[["run", "split", "target", "grids", "folds_true", "folds"]]), ""]
    L += ["## r7 grids against r6 grids (S-LOMO)", ""]
    for a, b, cand in ((1, 7, "AUTO_R6"), (2, 8, "M4Physics"), (1, 7, "M4Physics"), (2, 8, "AUTO_R6")):
        sa, sb = (scores[(scores["run"] == k) & (scores["candidate"] == cand)].set_index("group") for k in (a, b))
        cmp = pd.DataFrame({"n": sa["n"], "mdape_r7": sa["mdape_pct"], "mdape_r6": sb["mdape_pct"],
                            "maxape_r7": sa["maxape_pct"], "maxape_r6": sb["maxape_pct"]}).reindex(
            ["all", "fp32", "fp16", "int8", "ViT set", "vit-only", "new sizes"]).dropna().reset_index()
        L += [f"### {cand}, {RUNS[a][1]}: run {a} (r7) against run {b} (r6)", "", _md_table(cmp), ""]
    L += ["## Worst rows", ""]
    for ref in ("P3-a", "P3-b"):
        w = rows[rows["criterion_id"] == ref].sort_values("ape", ascending=False).head(8).copy()
        w["ape_pct"] = 100 * w["ape"]
        L += [f"### {ref}", "", _md_table(w[["config_key", "y_true", "y_pred", "ape_pct"]], "{:.4g}"), ""]
    return "\n".join(L) + "\n"


def cmd_phase3(a) -> int:
    t, _, sha = load_table()
    recs = {n: latest_run(*RUNS[n], sha) for n in RUNS}
    miss = [n for n, r in recs.items() if r is None]
    if miss:
        print(f"phase3 refuses: {len(miss)} of 8 runs missing for table sha {sha}: "
              + ", ".join(f"run {n} ({RUNS[n][0]} {RUNS[n][1]} grids {RUNS[n][2]})" for n in miss))
        return 1
    check_pins()
    results = {n: pd.read_parquet(r["path"]) for n, r in recs.items()}
    run_ids = {n: r["run_id"] for n, r in recs.items()}
    walls = {n: r.get("wall_s") for n, r in recs.items()}
    scores = phase3_scores(results, t)
    ex = phase3_exit(scores, run_ids)
    rows = phase3_rows(results, t)
    picks = mem_terms_picks(results)
    OUT.mkdir(parents=True, exist_ok=True)
    scores.to_csv(OUT / "phase3_scores.csv", index=False)
    rows.to_csv(OUT / "phase3_rows.csv", index=False)
    ex.to_csv(OUT / "phase3_exit.csv", index=False)
    (OUT / "phase3_exit.md").write_text(phase3_md(scores, ex, rows, picks, run_ids, walls, sha))
    print(ex[["criterion_id", "value_pct", "bound_pct", "status", "n"]].to_string(index=False))
    print(f"-> {OUT}")
    return 0


# ------------------------------------------------------------------ Phase 4: the LM fits (protocol P4)

LM_VARIANTS = {"L0": {"alpha": 1.0}, "L1": {"alpha": 1.0, "per_quant": True}}    # the two declared variants, nothing else
PICK_MARGIN_PT = 0.1                                     # L1 must beat L0 by more than this many points of mean energy MdAPE
P4_EXPECTED = {"configs": 52, "gated": 50, "bf16": 2, "cells_per_config": 2}
P4A = {"id": "P4-a", "phase": "decode", "bound": 10.0, "what": "decode per token, leave-one-LM-out"}
P4B = {"id": "P4-b", "phase": "prefill", "bound": 15.0, "what": "prefill per token, leave-one-LM-out"}
P4C_BOUND = 5.0
P4C_LABEL = "calibrated (repeat-latency surrogate)"      # no LM timing.py records exist: every output carries this label
LM_CELL_MEASURES = lm.MEASURES


def lm_cells(inputs: tuple | None = None) -> pd.DataFrame:
    """Every v7 LM cell that `lm.lm_cell_table` reads, with its P0 `status` / `role` (the ledger rules, `record_status`) and its
    QC `primary` flag (reports/r7/qc_v7.csv). Not a fit input by itself: `lm_record_table` keeps the record, primary rows, and the
    exploratory report reads the others (Ruling 53: lm_table filters on source and task only, so it must never see this frame)."""
    check_pins()
    cat, der = inputs if inputs else _inputs()
    v = v7_cells(cat)
    v = v[v["task"] == "lm"].reset_index(drop=True)
    st = record_status(v, load_exclusions()).set_index("cell_id")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        cells = lm.lm_cell_table(v, der[der["cell_id"].isin(set(v["cell_id"]))])
    cells["status"] = cells["cell_id"].map(st["status"])
    cells["role"] = cells["cell_id"].map(st["role"])
    cells["group"] = cells["cell_id"].map(group_of)
    cells["primary"] = cells["cell_id"].isin(qc_primary_v7())
    return cells


def lm_record_table(inputs: tuple | None = None, allc: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(per-cell rows, aggregated table) of the P0 record LM cells that are QC-primary, each with a `role` column (`p4` gated,
    `p4-bf16` exploratory). The aggregated frame is `lm.lm_table` run on exactly those cells (Ruling 53). A record cell that is not
    primary is dropped, never replaced by an exploratory one; a configuration left with one cell keeps it (n_cells 1)."""
    check_pins()
    cat, der = inputs if inputs else _inputs()
    allc = lm_cells((cat, der)) if allc is None else allc            # cmd_lm passes its own frame: one derive pass, not two
    keep = allc[(allc["status"] == "record") & allc["role"].isin(["p4", "p4-bf16"]) & allc["primary"]].reset_index(drop=True)
    sub = cat[cat["cell_id"].isin(set(keep["cell_id"]))]
    table = lm.lm_table(sub, der[der["cell_id"].isin(set(keep["cell_id"]))])
    role = keep.drop_duplicates(lm.CONFIG_KEY).set_index(lm.CONFIG_KEY)["role"]
    table["role"] = [role[tuple(k)] for k in table[lm.CONFIG_KEY].itertuples(index=False)]
    return keep.drop(columns=["status", "group", "primary"]), table


def check_p4_counts(cells: pd.DataFrame, table: pd.DataFrame) -> list[str]:
    """The protocol's expected counts (P0 / P4); returns the mismatches (empty when all hold)."""
    bad = []
    g = table[table["role"] == "p4"]
    for what, got, want in (("configurations", len(table), P4_EXPECTED["configs"]), ("gated", len(g), P4_EXPECTED["gated"]),
                            ("bf16", int((table["role"] == "p4-bf16").sum()), P4_EXPECTED["bf16"]),
                            ("cells", len(cells), 2 * P4_EXPECTED["configs"])):
        if got != want:
            bad.append(f"{what}: {got}, expected {want}")
    if not (table["n_cells"] == P4_EXPECTED["cells_per_config"]).all():
        bad.append(f"configurations without n_cells 2: {int((table['n_cells'] != 2).sum())}")
    return bad


def _mdape(ape) -> float:
    return float(100 * np.median(ape))


def _energy_pick_score(frame: pd.DataFrame) -> float:
    """The pick rule's statistic: the mean of the decode and prefill energy MdAPE (percent) of a lomo frame."""
    return (_mdape(frame["ape_decode_mJ"]) + _mdape(frame["ape_prefill_mJ"])) / 2


def lm_variants(table: pd.DataFrame) -> tuple[dict, dict]:
    """Leave-one-LM-out for L0 and L1 (`LM_VARIANTS`) on the gated rows of `table` (quant fp32 / int8-dynamic), then the P4 pick:
    the lower mean of (decode, prefill) energy MdAPE; L1 wins only when lower by more than PICK_MARGIN_PT, otherwise L0. Returns
    ({variant: lomo frame with the pred_* columns}, {variant, params, scores, margin_pt})."""
    g = table[table["quant"].isin(lm.GATED_QUANTS)].reset_index(drop=True)
    frames = {v: lm.LMModel.lomo(g, p) for v, p in LM_VARIANTS.items()}
    scores = {v: _energy_pick_score(f) for v, f in frames.items()}
    best = "L1" if scores["L0"] - scores["L1"] > PICK_MARGIN_PT else "L0"
    return frames, {"variant": best, "params": dict(LM_VARIANTS[best]), "scores": scores, "margin_pt": PICK_MARGIN_PT}


def lm_calibrated(cells: pd.DataFrame, lomo_pred: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    """P4-c on the pairs (i, j) of each gated configuration: yhat_i = j's measured ms per token x the configuration's leave-one-LM-out
    `pred_<phase>_P_W` (`lomo_pred` is the picked variant's lomo frame), y_i = i's measured mJ per token; APE = |yhat / y - 1|.
    `cells` is the per-cell frame (`lm.lm_cell_table` columns). Returns (one row per pair and phase, the configurations with
    fewer than two cells: not evaluable, as key tuples)."""
    key = lm.CONFIG_KEY
    pred = lomo_pred.set_index(key)
    rows, short = [], []
    for k, grp in cells.groupby(key, sort=True):
        if len(grp) < 2:
            short.append(tuple(k))
            continue
        for i in grp.index:
            for j in grp.index:
                if i == j:
                    continue
                for ph in ("decode", "prefill"):
                    yhat = float(grp.loc[j, f"{ph}_ms_per_token"]) * float(pred.loc[k, f"pred_{ph}_P_W"])
                    y = float(grp.loc[i, f"{ph}_mJ_per_token"])
                    rows.append({**dict(zip(key, k)), "phase": ph, "cell_i": grp.loc[i, "cell_id"], "cell_j": grp.loc[j, "cell_id"],
                                 "y_mJ": y, "yhat_mJ": yhat, "ape": abs(yhat / y - 1.0)})
    cols = key + ["phase", "cell_i", "cell_j", "y_mJ", "yhat_mJ", "ape"]
    return pd.DataFrame(rows, columns=cols), short


def _bound_status(value: float, bound: float) -> str:
    return "not evaluable" if not np.isfinite(value) else ("met" if value <= bound else "not met")


def phase4_exit(frame: pd.DataFrame, pairs: pd.DataFrame, short: list, variant: str) -> pd.DataFrame:
    """P4-a, P4-b and P4-c rows (unrounded, inclusive bounds). P4-a / P4-b: the larger of the ms and mJ leave-one-LM-out MdAPE of
    the phase, both in the note. P4-c: the larger of the decode and prefill MdAPE over the pairs, labelled as a surrogate."""
    out = []
    for c in (P4A, P4B):
        ph = c["phase"]
        ms, mj = _mdape(frame[f"ape_{ph}_ms"]), _mdape(frame[f"ape_{ph}_mJ"])
        val = max(ms, mj)
        out.append(exit_row(criterion_id=c["id"], phase="4", criterion=c["what"], statistic=f"MdAPE max(ms, mJ per token) {variant}",
                            value_pct=val, bound_pct=c["bound"], status=_bound_status(val, c["bound"]), n=len(frame),
                            protocol_ref=f"{c['id']} (protocol P4 Metrics)", evidence=f"lm_lomo.csv variant {variant}",
                            note=f"{ph} ms per token {ms:.4f} %, mJ per token {mj:.4f} %; both must be <= {c['bound']} %"))
    per = {ph: _mdape(pairs.loc[pairs["phase"] == ph, "ape"]) if (pairs["phase"] == ph).any() else float("nan")
           for ph in ("decode", "prefill")}
    val = max(per.values()) if all(np.isfinite(list(per.values()))) else float("nan")
    n = int((pairs["phase"] == "decode").sum())
    note = (f"{P4C_LABEL}; decode {per['decode']:.4f} %, prefill {per['prefill']:.4f} %; each must be <= {P4C_BOUND} %; "
            f"{n} pairs per phase; {len(short)} configuration(s) with fewer than two cells not evaluable")
    out.append(exit_row(criterion_id="P4-c", phase="4", criterion=f"{P4C_LABEL} LLM energy per token",
                        statistic=f"MdAPE max(decode, prefill) {variant}", value_pct=val, bound_pct=P4C_BOUND,
                        status=_bound_status(val, P4C_BOUND), n=n, protocol_ref="P4-c (protocol P4 Metrics)",
                        evidence="lm_calibrated.csv", note=note))
    return pd.DataFrame(out, columns=EXIT_COLUMNS)


def _breakdown(frame: pd.DataFrame, by: str) -> pd.DataFrame:
    """Per value of `by`: n and MdAPE / MaxAPE (percent) of the ms and mJ per token of both phases and of the power."""
    rows = []
    for v, g in frame.groupby(by, sort=True):
        r = {by: v, "n": len(g)}
        for ph in ("decode", "prefill"):
            for short, name in (("ms", "ms"), ("mJ", "mJ"), ("P", "P")):
                r[f"{ph}_{name}_md"] = _mdape(g[f"ape_{ph}_{short}"])
            r[f"{ph}_mJ_max"] = 100 * float(g[f"ape_{ph}_mJ"].max())
        rows.append(r)
    return pd.DataFrame(rows)


def _pairs_breakdown(pairs: pd.DataFrame, by: str) -> pd.DataFrame:
    rows = []
    for (v, ph), g in pairs.groupby([by, "phase"], sort=True):
        rows.append({by: v, "phase": ph, "n": len(g), "mdape_pct": _mdape(g["ape"]), "maxape_pct": 100 * float(g["ape"].max())})
    return pd.DataFrame(rows)


def _phase_stats(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    rows = []
    for ph in ("decode", "prefill"):
        for short in ("ms", "P", "mJ"):
            a = frame[f"ape_{ph}_{short}"]
            rows.append({"set": label, "phase": ph, "target": short, "n": len(a), "mdape_pct": _mdape(a), "maxape_pct": 100 * float(a.max())})
    return pd.DataFrame(rows)


def in_sample_frame(table: pd.DataFrame, params: dict) -> pd.DataFrame:
    """The picked variant fitted on all gated rows and scored on them: the ape_* columns, as `lomo`'s (in-sample, optimistic)."""
    g = table[table["quant"].isin(lm.GATED_QUANTS)].reset_index(drop=True)
    p = lm.LMModel().fit(g, params).predict_table(g)
    o = g[lm.CONFIG_KEY].copy()
    for ph in ("prefill", "decode"):
        for short, col in (("ms", f"{ph}_ms_per_token"), ("P", f"{ph}_P_W"), ("mJ", f"{ph}_mJ_per_token")):
            o[f"ape_{ph}_{short}"] = (p[col] / g[col] - 1.0).abs()
    return o


def lm_band(frame: pd.DataFrame) -> float:
    """`LMModel.calibrate_band`'s number: the 90th percentile of the leave-one-LM-out energy APE over both phases."""
    return float(np.quantile(np.concatenate([frame["ape_prefill_mJ"].to_numpy(float), frame["ape_decode_mJ"].to_numpy(float)]), 0.9))


def _rel_rows(section: str, unit: str, cell: str, ref: str, value: pd.Series, ref_value: pd.Series, **extra) -> list[dict]:
    return [{"section": section, "unit": unit, "cell_id": cell, "ref": ref, "measure": m, "value": float(value[m]),
             "ref_value": float(ref_value[m]), "diff": float(value[m] - ref_value[m]), "rel_diff": float(value[m] / ref_value[m] - 1.0),
             **extra} for m in LM_CELL_MEASURES]


def _unit_str(r) -> str:
    return f"{r['model']} {r['quant']} s{int(r['seq'])} {int(r['cpu_mhz'])}"


def lm_exploratory(allc: pd.DataFrame, record: pd.DataFrame, table: pd.DataFrame, picked_variant: str, params: dict) -> pd.DataFrame:
    """The exploratory comparisons (long format: one row per cell and per-token measure; `value` is the exploratory cell's, `ref_value`
    the reference's, rel_diff = value / ref - 1). Nothing here enters a fit or a gated statistic. Sections:
      hot-r7lm-vs-r7lmh   each kept hot-class r7lm cell against the mean of the unit's record cells (Ruling 43)
      r01-vs-r02          the excluded smollm2-360m int8d s512 2400 _r01 against _r02 (Ruling 47)
      r7lmh-r01-vs-r7lmhn the Ruling 48 exploratory r7lmh cell against the mean of the two r7lmhn record cells
      probe-vs-record     the probe cell against the mean of the record r7lm cells of its configuration
      bf16-prediction     the bf16 record configurations: measured against the picked gated fit (n/a under L1)."""
    rows = []
    mean = lambda df: df[LM_CELL_MEASURES].mean()                           # noqa: E731
    rec = allc[(allc["status"] == "record") & allc["primary"]]
    unit_cols = ["model", "quant", "seq", "cpu_mhz"]

    def rec_of(r, groups=None):
        m = (rec[unit_cols].apply(tuple, axis=1) == tuple(r[unit_cols]))
        if groups:
            m &= rec["group"].isin(groups)
        return rec[m]
    for _, r in allc[(allc["status"] == "exploratory") & (allc["group"] == "r7lm")].iterrows():
        ref = rec_of(r)
        if len(ref):
            rows += _rel_rows("hot-r7lm-vs-r7lmh", _unit_str(r), r["cell_id"], ";".join(ref["cell_id"]), r, mean(ref), primary=bool(r["primary"]))
    for _, r in allc[allc["status"] == "excluded"].iterrows():
        ref = allc[allc["cell_id"] == r["cell_id"].rsplit("_r", 1)[0] + "_r02"]
        if len(ref):
            rows += _rel_rows("r01-vs-r02", _unit_str(r), r["cell_id"], ref["cell_id"].iloc[0], r, ref.iloc[0], primary=bool(r["primary"]))
    for _, r in allc[(allc["status"] == "exploratory") & (allc["group"] == "r7lmh")].iterrows():
        ref = rec_of(r, ["r7lmhn"])
        if len(ref):
            rows += _rel_rows("r7lmh-r01-vs-r7lmhn", _unit_str(r), r["cell_id"], ";".join(ref["cell_id"]), r, mean(ref), primary=bool(r["primary"]))
    for _, r in allc[allc["group"] == "r7lmprobe"].iterrows():
        ref = rec_of(r, ["r7lm"])
        if len(ref):
            rows += _rel_rows("probe-vs-record", _unit_str(r), r["cell_id"], ";".join(ref["cell_id"]), r, mean(ref), primary=bool(r["primary"]))
    b = table[table["role"] == "p4-bf16"]
    if len(b) and not params.get("per_quant"):
        g = table[table["quant"].isin(lm.GATED_QUANTS)].reset_index(drop=True)
        pred = lm.LMModel().fit(g, params).predict_table(b)
        for i, r in b.iterrows():
            rows += _rel_rows("bf16-prediction", _unit_str(r), f"{r['model']}_bf16_s{int(r['seq'])}_{int(r['cpu_mhz'])}",
                              f"picked fit {picked_variant}", r, pred.loc[i], primary=True)
    elif len(b):
        for _, r in b.iterrows():
            rows.append({"section": "bf16-prediction", "unit": _unit_str(r), "cell_id": "", "ref": f"picked fit {picked_variant}: n/a under L1",
                         "measure": "n/a", "value": np.nan, "ref_value": np.nan, "diff": np.nan, "rel_diff": np.nan, "primary": True})
    cols = ["section", "unit", "cell_id", "ref", "measure", "value", "ref_value", "diff", "rel_diff", "primary"]
    return pd.DataFrame(rows, columns=cols).assign(status="exploratory")        # every row says so (Global Constraints)


def phase4_md(ex: pd.DataFrame, pick: dict, frames: dict, picked: pd.DataFrame, insample: pd.DataFrame, pairs: pd.DataFrame, short: list,
              band: float, table: pd.DataFrame, dropped: list, expl: pd.DataFrame, coefs: dict, bf16: pd.DataFrame, sha: str) -> str:
    v = pick["variant"]
    L = [header_line(), "", "# Phase 4 exit report (protocol P4): LLMs", "",
         "pins OK (`check_pins()`). Files: `lm_table.csv` (52 record configurations, with `role`), `lm_lomo.csv` (both variants), "
         "`lm_calibrated.csv` (the P4-c pairs), `lm_model.json`, `lm_exploratory.csv` (exploratory), `phase4_exit.csv`.", "",
         f"`lm_table.csv` sha256 `{sha}`. Rows: the P0 record LM cells that are QC-primary; {int(table['n_cells'].sum())} cells, "
         f"{len(table)} configurations ({int((table['role'] == 'p4').sum())} gated, {int((table['role'] == 'p4-bf16').sum())} bf16). "
         f"Record cells dropped as not QC-primary: {len(dropped)}" + "".join(f" {d}" for d in dropped) + ".", "",
         "## The three criteria", "",
         f"Picked variant **{v}**, leave-one-LM-out on the 50 gated configurations (fp32 and int8-dynamic, threads 4). A criterion is met "
         "when its unrounded value is <= its bound. Blind LLM quotes stay refused (Ruling 33) whatever the result.", "",
         _md_table(ex[["criterion_id", "criterion", "statistic", "value_pct", "bound_pct", "status", "n"]], "{:.4f}"), ""]
    for _, r in ex.iterrows():
        L.append(f"- {r['criterion_id']}: {r['value_pct']:.4f} % against {r['bound_pct']} %, **{r['status']}**. {r['note']}")
    L += ["", f"P4-c is the {P4C_LABEL}: no LM `timing.py` record exists, and the offset between LM timing runs and trace latency is "
          "unmeasured. Its latency is the other repeat's trace latency.", "",
          "## The two variants (leave-one-LM-out, gated rows)", "",
          _md_table(pd.DataFrame([{"variant": k, "params": json.dumps(LM_VARIANTS[k]), "pick_score": pick["scores"][k],
                                   "decode_ms_md": _mdape(f["ape_decode_ms"]), "decode_mJ_md": _mdape(f["ape_decode_mJ"]),
                                   "prefill_ms_md": _mdape(f["ape_prefill_ms"]), "prefill_mJ_md": _mdape(f["ape_prefill_mJ"]),
                                   "decode_mJ_max": 100 * f["ape_decode_mJ"].max(), "prefill_mJ_max": 100 * f["ape_prefill_mJ"].max()}
                                  for k, f in frames.items()]), "{:.3f}"), "",
         f"Pick rule: the lower mean of (decode energy MdAPE, prefill energy MdAPE); L1 wins only when lower by more than "
         f"{PICK_MARGIN_PT} point, a tie gives L0. L0 {pick['scores']['L0']:.4f}, L1 {pick['scores']['L1']:.4f}, difference "
         f"{pick['scores']['L0'] - pick['scores']['L1']:+.4f}: **{v}**.", "",
         f"## The picked variant {v}: errors", "",
         _md_table(pd.concat([_phase_stats(picked, "leave-one-LM-out"), _phase_stats(insample, "in-sample")], ignore_index=True)), "",
         "## Band", "", f"`band` {band:.6f} (90th percentile of the leave-one-LM-out energy APE over both phases), `band_source` \"lomo\". "
         "The in-sample band is not used.", "", "## Coefficients of the final fit (all 50 gated configurations)", "",
         "```", "\n".join(f"{k} {c:.6g}" for k, c in coefs.items()), "```", ""]
    for by in ("quant", "seq", "cpu_mhz"):
        L += [f"## Breakdown by {by} (leave-one-LM-out, {v}; MdAPE and MaxAPE in percent)", "", _md_table(_breakdown(picked, by)), ""]
    for by in ("quant", "seq", "cpu_mhz"):
        L += [f"## P4-c pairs by {by} ({P4C_LABEL})", "", _md_table(_pairs_breakdown(pairs, by)), ""]
    if short:
        L += ["Configurations with fewer than two primary cells (not evaluable for P4-c): " + "; ".join(map(str, short)), ""]
    held = picked.groupby("model")[["ape_decode_mJ", "ape_prefill_mJ"]].median().mul(100).reset_index()
    L += ["## Per held-out LM (median energy APE, percent)", "", _md_table(held), ""]
    L += ["## Exploratory: bf16 configurations (measured against the picked gated fit)", ""]
    if len(bf16) and (bf16["measure"] != "n/a").any():
        L += [_md_table(bf16), ""]
    else:
        L += [f"n/a under {v} (bf16 is not a fitted quant)." if v == "L1" else "no bf16 rows.", ""]
    L += ["## Exploratory comparisons (`lm_exploratory.csv`; none enters a fit or a statistic)", ""]
    for sec, g in expl.groupby("section", sort=False):
        d = g[g["measure"].isin(["decode_ms_per_token", "decode_mJ_per_token", "prefill_ms_per_token", "prefill_mJ_per_token"])]
        if not len(d):
            L.append(f"- {sec}: {g['ref'].iloc[0]}")
            continue
        L.append(f"- {sec}: {d['cell_id'].nunique()} cell(s); median relative difference of the per-token measures "
                 + ", ".join(f"{m} {100 * x:+.2f} %" for m, x in d.groupby("measure")["rel_diff"].median().items())
                 + f"; largest |difference| {100 * d['rel_diff'].abs().max():.2f} %.")
    return "\n".join(L) + "\n"


def cmd_lm(a) -> int:
    cat, der = _inputs()
    allc = lm_cells((cat, der))
    cells, table = lm_record_table((cat, der), allc)
    bad = check_p4_counts(cells, table)
    if bad:
        print("lm refuses: the counts differ from the protocol's (P0, P4): " + "; ".join(bad))
        return 1
    dropped = sorted(allc.loc[(allc["status"] == "record") & allc["role"].isin(["p4", "p4-bf16"]) & ~allc["primary"], "cell_id"])
    gated = table[table["role"] == "p4"].reset_index(drop=True)
    gcells = cells[cells["role"] == "p4"].reset_index(drop=True)
    frames, pick = lm_variants(gated)
    v, params = pick["variant"], pick["params"]
    picked = frames[v]
    pairs, short = lm_calibrated(gcells, picked)
    ex = phase4_exit(picked, pairs, short, v)
    ins = in_sample_frame(gated, params)
    band = lm_band(picked)
    model = lm.LMModel().fit(gated, params).set_band(band, "lomo")
    expl = lm_exploratory(allc, cells, table, v, params)
    bf16 = expl[expl["section"] == "bf16-prediction"][["unit", "measure", "value", "ref_value", "rel_diff"]]
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "lm_table.csv", index=False)
    pd.concat([f.assign(variant=k) for k, f in frames.items()], ignore_index=True)[["variant"] + list(picked.columns)].to_csv(
        OUT / "lm_lomo.csv", index=False)
    pairs.to_csv(OUT / "lm_calibrated.csv", index=False)
    expl.to_csv(OUT / "lm_exploratory.csv", index=False)
    ex.to_csv(OUT / "phase4_exit.csv", index=False)
    phase4 = dict(zip(ex["criterion_id"], ex["status"]))
    lm.write_lm_model(OUT / "lm_table.csv", v, params, band, phase4, PROTOCOL_COMMIT, out=OUT / "lm_model.json")
    sha = lm._file_sha256(OUT / "lm_table.csv")
    (OUT / "phase4_exit.md").write_text(phase4_md(ex, pick, frames, picked, ins, pairs, short, band, table, dropped, expl,
                                                  model.coefficients(), bf16, sha))
    print(f"{len(table)} configurations ({len(gated)} gated), {len(cells)} cells; dropped not-primary record cells: {len(dropped)}")
    print("pick scores: " + ", ".join(f"{k} {x:.4f}" for k, x in pick["scores"].items()) + f" -> {v}")
    print(ex[["criterion_id", "value_pct", "bound_pct", "status", "n"]].to_string(index=False))
    print(f"band {band:.4f}; -> {OUT}")
    return 0


# ------------------------------------------------------------------ Phase 5: camera and radio power

P5_EXPECTED = {"camera": 6, "radio": 4, "repeats": 2}     # protocol P5 Unit: 6 camera units, 4 radio units, 2 repeats each
P5A_BOUND = 3.0


def check_p5_counts(rp: pd.DataFrame) -> list[str]:
    """The protocol's unit counts (P5); returns the mismatches (empty when all hold)."""
    bad = [f"{k} units: {int((rp['kind'] == k).sum())}, expected {P5_EXPECTED[k]}" for k in ("camera", "radio")
           if int((rp["kind"] == k).sum()) != P5_EXPECTED[k]]
    if not (rp["n_cells"] == P5_EXPECTED["repeats"]).all():
        bad.append(f"units without {P5_EXPECTED['repeats']} cells: {int((rp['n_cells'] != P5_EXPECTED['repeats']).sum())}")
    return bad


def phase5_exit(rp: pd.DataFrame) -> pd.DataFrame:
    """P5-a (every unit has two passing repeats and the steady-power rel_range <= 3.0 %; the value is the worst unit's) and P5-b
    (deferred to Phase 7). A unit with fewer than two passing repeats makes P5-a not evaluable."""
    worst = rp.loc[rp["rel_range"].idxmax()] if rp["rel_range"].notna().any() else None
    short = rp[rp["n_pass"] < 2]
    val = 100.0 * float(worst["rel_range"]) if worst is not None else float("nan")
    status = "not evaluable" if len(short) or worst is None else _bound_status(val, P5A_BOUND)
    unit = lambda u: f"{u['kind']} " + (f"fps {u['fps']:g}" if u["kind"] == "camera" else f"{u['mode']} {u['mbps']:g} Mbit/s") + f" @ {int(u['cpu_mhz'])} MHz"   # noqa: E731
    note = (f"worst unit {unit(worst)}" if worst is not None else "no unit evaluable") + \
        (f"; {len(short)} unit(s) with fewer than two passing repeats: " + ", ".join(unit(u) for _, u in short.iterrows()) if len(short) else "") + \
        f"; {int(rp['reproducible'].sum())} of {len(rp)} units reproducible"
    return pd.DataFrame([
        exit_row(criterion_id="P5-a", phase="5", criterion="camera and radio steady power reproducible across repeats",
                 statistic="worst-unit (max - min) / mean of the two repeats' steady power", value_pct=val, bound_pct=P5A_BOUND,
                 status=status, n=len(rp), protocol_ref="P5-a (protocol P5 Metric)", evidence="peripheral_cells.csv, peripheral_power.csv",
                 note=note),
        exit_row(criterion_id="P5-b", phase="5", criterion="one mission-3 profile uses both camera and radio", statistic="deferred",
                 value_pct=float("nan"), bound_pct=float("nan"), status="deferred", n=0, protocol_ref="P5-b (protocol P5)",
                 evidence="", note="mission 3 (Phase 7)")], columns=EXIT_COLUMNS)


def phase5_md(ex: pd.DataFrame, rp: pd.DataFrame, rows: pd.DataFrame, table: pd.DataFrame, delta: float | None, dc: pd.DataFrame) -> str:
    """phase5_exit.md: header, the criteria, the per-unit table, failed filters, the Wi-Fi delta and the exploratory duty check."""
    fails = rows[~rows["passes"].astype(bool)]
    u = rp.assign(P_W=table.set_index(peripheral.UNIT_KEYS).reindex(pd.MultiIndex.from_frame(rp[peripheral.UNIT_KEYS])).P_W.to_numpy())
    u = u[["kind", "fps", "mode", "mbps", "cpu_mhz", "n_pass", "P_W", "rel_range", "rel_range_phase", "rel_range_dynamic", "reproducible"]]
    u = u.assign(rel_range=100 * u["rel_range"], rel_range_phase=100 * u["rel_range_phase"], rel_range_dynamic=100 * u["rel_range_dynamic"])
    L = [header_line(), "", "# Phase 5 exit report (protocol P5): camera and radio", "",
         f"Files: `peripheral_cells.csv` (one row per record r7p camera or radio cell, with the filters), `peripheral_power.csv` "
         f"(the table `mission.compose` prices from), `duty_check.csv` (exploratory), `phase5_exit.csv`. {len(rows)} cells, "
         f"{len(rp)} units; the claim is reproducibility (leave-one-repeat-out), nothing is fitted.", "",
         "## The criteria", "",
         _md_table(ex[["criterion_id", "criterion", "statistic", "value_pct", "bound_pct", "status", "n", "note"]], "{:.4f}"), "",
         "P5-a is met when every unit has two passing repeats and the unrounded steady-power rel_range is <= 3.0 %; the value is "
         "the worst unit's. P5-b is deferred to Phase 7. On a miss the row stays in `peripheral_power.csv` with its widened band and "
         "`reproducible` False, and `compose` flags it in every quote that uses it.", "",
         "## Per unit", "",
         "rel_range columns are percent of the mean over the passing repeats; `rel_range_dynamic` (P - baseline_W) is exploratory: "
         "the dynamic part is a few tenths of a watt, so its relative spread is large.", "",
         _md_table(u, "{:.3f}"), "",
         "## Failed filters", ""]
    L += ["none: every record cell passes (alignment, QC-primary, fps_ok / rate_ok, link and device checks)."] if fails.empty else \
        [f"- {r.cell_id}: {r.why}" for r in fails.itertuples()]
    L += ["", "## Wi-Fi association delta", "",
          (f"`peripheral.wifi_assoc_delta_W()` at 2400 MHz: **{delta:+.4f} W** (radio idle row of `peripheral_power.csv` minus the R6 "
           f"frozen idle power for nov2026, 2400 MHz, fan full)." if delta is not None else "no radio idle row at 2400 MHz."), "",
          "## Duty check (exploratory)", "",
          "Exploratory, never gated (protocol Exploratory; Ruling 30: sequential duty cycles, one repeat each). The six `r7p_duty_*` cells "
          "are priced with the `mission-predict` defaults, the R6 bundle and the table above, and compared with the measured energy of "
          "their `mission:*` labels.", "",
          _md_table(dc[["cell_id", "pred_J", "truth_J", "ape_pct"] + [f"ape_pct_{k}" for k in peripheral.DUTY_KINDS] + ["complete"]], "{:.2f}"), "",
          f"Whole-mission APE: median {dc['ape_pct'].median():.2f} %, max {dc['ape_pct'].max():.2f} % (exploratory)."]
    return "\n".join(L) + "\n"


def peripheral_rows(out=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(v7 catalogue rows, per-cell rows) of the record r7p camera and radio cells: the one place `peripheral` is fed, so the
    `peripheral` command and the exit-checks drift guard rebuild from the same inputs. The QC flags are read from `out`/qc_v7.csv
    (default OUT)."""
    cat = data.catalogue()
    v = v7_cells(cat)
    led = record_status(v, load_exclusions())
    ids = set(led.loc[(led["role"] == "p5") & (led["status"] == "record"), "cell_id"])
    qcf = pd.read_csv((Path(out) if out else OUT) / "qc_v7.csv")
    return v, peripheral.cell_rows(v[v["cell_id"].isin(ids)].reset_index(drop=True), qcf)


def cmd_peripheral(a) -> int:
    check_pins()
    v, rows = peripheral_rows()
    rp = peripheral.repro(rows)
    bad = check_p5_counts(rp)
    if len(rows) != 20:
        bad.append(f"cells: {len(rows)}, expected 20")
    if bad:
        print("peripheral refuses: the counts differ from the protocol's (P0, P5): " + "; ".join(bad))
        return 1
    table = peripheral.build_table(rows, rp)
    ex = phase5_exit(rp)
    delta = peripheral.wifi_assoc_delta_W(table, 2400)
    dc = peripheral.duty_check(table, v)
    OUT.mkdir(parents=True, exist_ok=True)
    rows.to_csv(OUT / "peripheral_cells.csv", index=False)
    table.to_csv(OUT / "peripheral_power.csv", index=False)
    dc.to_csv(OUT / "duty_check.csv", index=False)
    ex.to_csv(OUT / "phase5_exit.csv", index=False)
    (OUT / "phase5_exit.md").write_text(phase5_md(ex, rp, rows, table, delta, dc))
    print(rp[["kind", "fps", "mode", "mbps", "cpu_mhz", "n_pass", "rel_range"]].to_string(index=False))
    print(ex[["criterion_id", "value_pct", "bound_pct", "status", "n"]].to_string(index=False))
    print(f"wifi_assoc_delta_W {delta}; duty whole-mission APE % " + ", ".join(f"{x:.2f}" for x in dc["ape_pct"]) + f"; -> {OUT}")
    return 0


# ------------------------------------------------------------------ Task 8: the exit summary Phase 7 reads

PHASE_FILES = {3: ("phase3_exit.csv", "Task 3", ("P3-a", "P3-b")), 4: ("phase4_exit.csv", "Task 4", ("P4-a", "P4-b", "P4-c")),
               5: ("phase5_exit.csv", "Task 5", ("P5-a", "P5-b"))}
# Protocol "On a miss", text only (numbers come from the exit rows). Printed for every criterion whose status is not met / not evaluable.
CONSEQUENCE = {
    "P3-a": "P3-a not met: the R6 bundle stays the quote model; int8 stays refused (Ruling 34); the number goes to the Phase 7 freeze "
            "decision, which is the user's; no model iteration on these rows here",
    "P3-b": "P3-b not met: the R6 bundle (AUTO_R6, fp32 only) stays the quote model and Ruling 34 keeps refusing int8 and fp16; the number "
            "and the worst rows go to the Phase 7 freeze decision, which is the user's; no model iteration on these rows here",
    "P4-a": "P4-a not met: blind LLM quotes stay refused (Ruling 33), whatever the result; the number goes to the Phase 7 freeze decision; "
            "confirming blind LLM quotes is the LLM holdout's job (Phase 7)",
    "P4-b": "P4-b not met: blind LLM quotes stay refused (Ruling 33), whatever the result; the number goes to the Phase 7 freeze decision; "
            "confirming blind LLM quotes is the LLM holdout's job (Phase 7)",
    "P4-c": "P4-c not met: blind LLM quotes stay refused (Ruling 33), and mission-predict also refuses calibrated generate phases, with the "
            "reason calibrated LLM check not met (Phase 4)",
    "P5-a": "P5-a not met: every unit stays in peripheral_power.csv with its widened band and reproducible False, and compose flags it in "
            "every quote that uses it; no unit is dropped silently",
    "P5-b": "P5-b is deferred to Phase 7 (one mission-3 profile uses both camera and radio, protocol P5)",
}
EXPLORATORY_OUTPUTS = (
    ("lm_exploratory.csv", "Phase 4: the 21 kept hot-class r7lm cells (Ruling 43), the Ruling 47 / 48 side-by-sides, the probe cell and "
                           "the bf16 configurations; none enters a fit or a statistic"),
    ("duty_check.csv", "Phase 5: the six r7p duty cells priced with the mission-predict defaults and compared with their measured energy "
                       "(Ruling 30: sequential duty cycles, one repeat each)"),
    ("peripheral_cells.csv, column rel_range_dynamic", "Phase 5: the dynamic-power spread (P - baseline_W): a few tenths of a watt, so its "
                                                      "relative spread is large"),
)
DRIFT_TOL = 1e-9


def exit_checks(out=None) -> pd.DataFrame:
    """The 7 rows P3-a ... P5-b, copied from the committed phase{3,4,5}_exit.csv (status never recomputed). Raises, naming the file and the
    task that writes it, when a file is missing, has columns other than EXIT_COLUMNS, or lacks a criterion."""
    out = Path(out) if out else OUT
    frames = []
    for name, task, ids in PHASE_FILES.values():
        path = out / name
        if not path.is_file():
            raise FileNotFoundError(f"{path}: missing, written by {task} (python r7.py {'phase3' if task == 'Task 3' else 'lm' if task == 'Task 4' else 'peripheral'})")
        df = pd.read_csv(path)
        if list(df.columns) != EXIT_COLUMNS:
            raise ValueError(f"{path} ({task}): columns {list(df.columns)} differ from EXIT_COLUMNS {EXIT_COLUMNS}")
        miss = [i for i in ids if i not in set(df["criterion_id"])]
        if miss:
            raise ValueError(f"{path}: lacks criterion {', '.join(miss)} ({task} writes it)")
        frames.append(df.set_index("criterion_id").loc[list(ids)].reset_index())
    ex = pd.concat(frames, ignore_index=True)[EXIT_COLUMNS]
    bad = sorted(set(ex["status"]) - set(EXIT_STATUSES))
    if bad:
        raise ValueError(f"exit rows carry statuses {bad} outside {EXIT_STATUSES}")
    return ex


def check_peripheral_drift(out=None, rebuilt: pd.DataFrame | None = None) -> None:
    """Ruling 65: the committed peripheral_power.csv must equal a fresh `peripheral.build_table` over the packaged cells (floats within
    DRIFT_TOL). Raises ValueError, naming the first difference. `rebuilt` lets a test pass the fresh table."""
    path = (Path(out) if out else OUT) / "peripheral_power.csv"
    if rebuilt is None:
        _, rows = peripheral_rows(out)
        rebuilt = peripheral.build_table(rows, peripheral.repro(rows))
    got = pd.read_csv(path)
    if list(got.columns) != list(rebuilt.columns):
        raise ValueError(f"{path} drifts from a fresh recomputation: columns {list(got.columns)} vs {list(rebuilt.columns)}")
    if len(got) != len(rebuilt):
        raise ValueError(f"{path} drifts from a fresh recomputation: {len(got)} rows vs {len(rebuilt)}")
    for c in rebuilt.columns:
        a, b = got[c].reset_index(drop=True), rebuilt[c].reset_index(drop=True)
        if b.dtype == bool:
            same = (a.astype(bool) == b).all()
        elif pd.api.types.is_numeric_dtype(b):
            same = np.allclose(pd.to_numeric(a, errors="coerce").to_numpy(float), b.to_numpy(float), rtol=DRIFT_TOL, atol=DRIFT_TOL, equal_nan=True)
        else:
            same = (a.fillna("").astype(str) == b.fillna("").astype(str)).all()
        if not same:
            raise ValueError(f"{path} drifts from a fresh recomputation: column {c} differs (rerun `python r7.py peripheral` or find the change)")


def _table_sha(out: Path) -> str:
    """The Mode A table's sha256 as `load_table` computes it (of the re-serialised CSV text: the one phase3_exit.md and the runlog carry)."""
    return hashlib.sha256(pd.read_csv(out / "mode_a_configs_r7.csv").to_csv(index=False).encode()).hexdigest()


def exit_checks_md(ex: pd.DataFrame, out: Path) -> str:
    """exit_checks.md: header, pins, the shas, the table, the consequences of each miss, the exploratory outputs and the open items."""
    t = ex.assign(Value=ex["value_pct"].map(lambda v: "" if pd.isna(v) else f"{v:.4f} %"),
                  Bound=ex["bound_pct"].map(lambda v: "" if pd.isna(v) else f"{v:.1f} %"),
                  Evidence=["; ".join(x for x in (r.protocol_ref, r.evidence, r.note) if isinstance(x, str) and x).replace("|", "\\|") for r in ex.itertuples()])   # worst-row keys hold pipes
    t = t.rename(columns={"criterion_id": "ID", "phase": "Phase", "criterion": "Criterion", "statistic": "Statistic", "status": "Status"})
    t = t[["ID", "Phase", "Criterion", "Statistic", "Value", "Bound", "Status", "n", "Evidence"]]
    misses = ex[ex["status"].isin(("not met", "not evaluable"))]
    L = [header_line(), "", "# R7 ingest exit summary (protocol P3, P4, P5)", "",
         "pins OK (check_pins() OK: the four v7 files and host/r7_exclusions.json match the pinned sha256); `peripheral_power.csv` equals "
         "a fresh recomputation by `peripheral.build_table` (Ruling 65 drift guard).", "",
         f"- R7 Mode A table sha256 `{_table_sha(out)}` (`mode_a_configs_r7.csv`, as the runlog and phase3_exit.md carry it)",
         f"- `lm_model.json` sha256 `{_sha256(out / 'lm_model.json')}`",
         f"- `peripheral_power.csv` sha256 `{_sha256(out / 'peripheral_power.csv')}`", "",
         "## Criteria", "",
         "Copied from `phase3_exit.csv`, `phase4_exit.csv` and `phase5_exit.csv` (statuses are never recomputed here). A criterion is met when "
         "its unrounded value is <= its bound; a criterion that cannot be computed is not evaluable and counts as not met.", "",
         _md_table(t, "{:.4f}"), "",
         "## Consequences of a miss", ""]
    L += [f"- {CONSEQUENCE[r.criterion_id]}" for r in misses.itertuples()] or ["none: every criterion is met."]
    L += ["", "## Feature notes", "",
          "The R7 table's `params`, `log_params` and `weight_bytes` are whole-model counts (Ruling 55 with 55b and 55c) and its int8 share "
          "is on whole-model MACs (Ruling S6/9). `phase3_exit.md` has the section \"Feature notes\" that states both; read P3-a and P3-b "
          "with it."]
    L += ["", "## Exploratory outputs", "",
          "Each is labelled exploratory, never in a fit or a gated statistic."] + \
        [f"- `{f}` (exploratory): {why}" for f, why in EXPLORATORY_OUTPUTS]
    L += ["", "## Open items", "",
          "- LM timing runs: no LM `timing.py` records exist, so P4-c is a surrogate (calibrated (repeat-latency surrogate)); the offset between "
          "LM timing runs and trace latency is unmeasured.",
          "- P5-b (one mission-3 profile uses both camera and radio) is deferred to Phase 7, mission 3."]
    return "\n".join(L) + "\n"


def cmd_exit_checks(a) -> int:
    """Write exit_checks.csv and exit_checks.md; exit 1 and write nothing when a phase file is missing or malformed, or the
    committed peripheral table has drifted. The markdown (which reads the shas of three committed files) is built inside the refusal."""
    try:
        check_pins()
        ex = exit_checks()
        check_peripheral_drift()
        md = exit_checks_md(ex, OUT)
    except (FileNotFoundError, ValueError) as exc:
        print(f"exit-checks refuses: {exc}")
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    ex.to_csv(OUT / "exit_checks.csv", index=False)
    (OUT / "exit_checks.md").write_text(md)
    print(ex[["criterion_id", "value_pct", "bound_pct", "status", "n"]].to_string(index=False))
    print(f"-> {OUT}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ingest")
    sub.add_parser("table")
    p = sub.add_parser("mode-a")
    p.add_argument("--split", choices=["S-LOMO", "S-LVO"], required=True)
    p.add_argument("--target", choices=["energy_mJ", "mean_P_W", "latency_ms"], required=True)
    p.add_argument("--grids", choices=sorted(GRIDS), required=True)
    p.add_argument("--n-jobs", type=int, default=4)
    sub.add_parser("phase3")
    sub.add_parser("lm")
    sub.add_parser("peripheral")
    sub.add_parser("exit-checks")
    a = ap.parse_args(argv)
    return {"ingest": cmd_ingest, "table": cmd_table, "mode-a": cmd_mode_a, "phase3": cmd_phase3, "lm": cmd_lm, "peripheral": cmd_peripheral,
            "exit-checks": cmd_exit_checks}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
