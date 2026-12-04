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
  python r7.py phase3        refuse unless all eight runs exist for the current table sha, then score P3-a and P3-b and write
                             reports/r7/{phase3_scores,phase3_rows,phase3_exit}.csv and phase3_exit.md
"""
import argparse
import copy
import hashlib
import json
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

import data
import derive
import evaluate
import lm
import mode_a_models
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


def deploy_cells(cat: pd.DataFrame) -> pd.DataFrame:
    """The catalogue rows of the R7 table: r6.deploy_cells' five-clause filter (image task, base model in MODELS, no serve
    rate / soak / concurrency, pinned clock, fan full, hooks off) over TRAIN_SOURCES, where a v7 row is also kept only when
    it is a P0 record cell of role p3 (an r7q cell, not excluded). Reimplemented, not called: r6.deploy_cells reads
    r6.TRAIN_SOURCES. Sets `mode_a_eligible` for the kept rows, as r6's does."""
    c = cat[cat["source"].isin(TRAIN_SOURCES)].copy()
    ok = ((c["task"] == "image") & c["base_model"].isin(MODELS) & c["serve_fps"].isna() & c["soak_minutes"].isna()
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
    OUT.mkdir(parents=True, exist_ok=True)
    q.to_csv(OUT / "qc_v7.csv", index=False)
    (OUT / "qc_v7.md").write_text(header_line() + "\n\n" + qc.report_md(q, cat[cat["source"] == SOURCE], qc.bounds_from_cfg(),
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
    OUT.mkdir(parents=True, exist_ok=True)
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


def latest_run(split: str, target: str, grids: str, table_sha: str) -> dict | None:
    """The latest runlog line of command mode-a-r7 for (split, target, grids) on table `table_sha` whose parquet exists, with
    its `path` added; None when there is none. The log is read at call time (tests monkeypatch runlog.DEFAULT_LOG)."""
    log = Path(runlog.DEFAULT_LOG)
    if not log.is_file():
        return None
    best = None
    for line in log.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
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
        g = scores[(scores["run"] == crit["run"]) & (scores["group"] == crit["group"])].sort_values("mdape_pct")
        L += [f"### {ref}: run {crit['run']}, group {crit['group']}", "",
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
    a = ap.parse_args(argv)
    return {"ingest": cmd_ingest, "table": cmd_table, "mode-a": cmd_mode_a, "phase3": cmd_phase3}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
