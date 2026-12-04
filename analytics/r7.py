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
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import data
import derive
import lm
import qc
import r6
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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ingest")
    sub.add_parser("table")
    a = ap.parse_args(argv)
    return {"ingest": cmd_ingest, "table": cmd_table}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
