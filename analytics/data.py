"""Cell discovery and readers. Optional files return None; run_meta.json is the truth."""
import json
import math
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import settings

SOURCES = ("v1", "v2", "v3", "v4", "lockbox", "lockbox2", "lockbox3", "v5", "lockbox4", "mission", "v6", "lockbox5", "mission2", "v7", "lockbox6", "mission3", "lmhold",
           "r8a", "r8lm", "r8soak", "r8p", "lockbox7", "mission4", "lmhold2")
# never training data in R1-R3: every fit and table excludes them. R4 (r4.py) trains on the hooks-off cells of lockbox 2,
# which was scored once with the frozen R3 models; lockbox 3 is R4's own holdout. R5 (r5.py) trains on lockbox 2 and 3;
# lockbox4 and mission are R5's holdouts. R6 (r6.py) trains on lockbox 4 too; lockbox5 and mission2 are R6's holdouts (v6 is
# the R6 training missions: mission cells, never Mode A rows).
HOLDOUT_SOURCES = ("lockbox", "lockbox2", "lockbox3", "lockbox4", "mission", "lockbox5", "mission2", "lockbox6", "mission3", "lmhold",
                   "lockbox7", "mission4", "lmhold2")
# R7 (r7.py): v7 cells are selected by r7.py's own rules (protocol P0). v7 is not a holdout source, so training_cells keeps
# its rows. _row marks them neither Mode A nor Mode L eligible: `mode_a_eligible` gates the Mode A tables and static_table, but
# `mode_l_eligible` is read nowhere in analytics, and windows.build_windows iterates training_cells, so the windows cache
# covers the v7 cells too (its key includes the cell list). Downstream Mode L stays QC-gated, because qc_cells.csv has no v7 ids.
# lm.lm_table and the other training_cells readers see the v7 rows as well, so R7 code must hand lm_table (and any ungated
# builder) the P0 record-filtered catalogue; r6_cells (cli.py qc, deploy._primary) drops v7 for the R6 reports.
R7_SOURCES = ("v7",)
VISION_MODELS = ["yolov8n", "yolov8s", "yolov8m", "yolo11n", "yolo11s", "yolo11m",
                 "effb0", "mbv3", "resnet18",
                 # v3 (2026-11-24): yolo12n (calibration, now training data), attention and modern architectures
                 "yolo12n", "yolo12s", "swint", "vitb16", "convnextt", "maxvitt"]  # Mode A groups; splits.VISION re-exports this


def cell_dirs(root=None) -> list[Path]:
    """root/{v1,v2,lockbox}/cells/* directories (missing sources skipped), sorted."""
    root = Path(root) if root else settings.data_root()
    out: list[Path] = []
    for src in SOURCES:
        d = root / src / "cells"
        if d.is_dir():
            out += sorted(p for p in d.iterdir() if p.is_dir())
    return out


def read_meta(cell) -> dict:
    return json.loads((Path(cell) / "run_meta.json").read_text())


def read_json_opt(cell, name) -> dict | None:
    p = Path(cell) / name
    return json.loads(p.read_text()) if p.is_file() else None


def read_csv_opt(cell, name) -> pd.DataFrame | None:
    """Read cell/name or cell/name.gz (compression inferred); None if neither exists."""
    for cand in (name, name + ".gz"):
        p = Path(cell) / cand
        if p.is_file():
            return pd.read_csv(p)
    return None


def read_trace(cell, columns) -> pd.DataFrame:
    """Column-projected read of power_trace.parquet; string columns come back as plain str."""
    tbl = pq.read_table(Path(cell) / "power_trace.parquet", columns=list(columns))
    for i, f in enumerate(tbl.schema):
        if pa.types.is_dictionary(f.type):
            tbl = tbl.set_column(i, f.name, tbl.column(i).cast(f.type.value_type))
    return tbl.to_pandas()


def precision_of(quant, executed_dtype) -> str:
    quant = quant or "fp32"
    if str(quant).startswith("int8"):
        return "int8"
    if quant == "fp16" or executed_dtype == "float16":
        return "fp16"
    if quant == "bf16" or executed_dtype == "bfloat16":
        return "bf16"
    return "fp32"


def _nan(x) -> float:
    return float("nan") if x is None else float(x)


def _n_modules(qm) -> int:
    if qm is None:
        return 0
    return len(qm) if isinstance(qm, (list, tuple, dict)) else int(qm)


def _load_indexes(root: Path) -> dict:
    idx = {}
    for src in SOURCES:
        p = root / src / "dataset_index.csv"
        if p.is_file():
            df = pd.read_csv(p, dtype={"cell_id": str})
            idx[src] = df.drop_duplicates("cell_id", keep="last").set_index("cell_id")
    return idx


def variant_of(m: dict, base: str, quant: str) -> str:
    """The cell's variant: run_meta's, defaulting to the base model (v1 classifier cells have none). An fp32 cell whose variant is
    only the model string it ran (`torchvision:resnet18`, or the run's own `model` value) is the base model itself; genuine
    variant names (`yolo11n_int8s`, `yolo11n_fp16`) and non-fp32 cells keep theirs."""
    v = m.get("variant")
    if not v:
        return base
    if quant == "fp32" and (v == m.get("model") or str(v).startswith("torchvision:")):
        return base
    return v


def rig_of(meta: dict) -> str:
    """The measurement rig of a cell: `oct2026` for the kernel 6.18.50 cells (v1), `nov2026` for every later one."""
    return "oct2026" if str((meta or {}).get("kernel", "")).startswith("6.18.50") else "nov2026"


def _row(cell: Path, src: str, ix: pd.Series, m: dict) -> dict:
    quant = m.get("quant") or "fp32"
    base = ix["model_key"]
    pinned = m.get("cpu_mhz_pinned")
    pc = m.get("perf_counters") or {}
    conc = m.get("concurrent")
    serve, soak = _nan(m.get("serve_fps")), _nan(m.get("soak_minutes"))
    conc_mode = conc.get("mode") if isinstance(conc, dict) else None
    governor, fan = m.get("governor") or "pinned", m.get("fan_mode") or "full"
    has_counters = (cell / "counters.csv").is_file() and bool(pc.get("enabled"))
    task = m["task"]
    lock = src in HOLDOUT_SOURCES   # a lockbox cell is never training data, whatever model it measures
    return {
        "cell_id": cell.name, "source": src, "path": str(cell), "task": task,
        "model_key": base, "base_model": base, "variant": variant_of(m, base, quant),
        "precision": precision_of(quant, m.get("executed_dtype")), "quant": quant,
        "n_quantized_modules": _n_modules(m.get("quantized_modules")),
        "imgsz": m.get("imgsz"), "batch": m.get("batch") or 1, "threads": m.get("threads") or 4,
        "cpu_mhz": int(pinned if pinned is not None else ix["cpu_mhz"]),
        "governor": governor, "fan_mode": fan, "serve_fps": serve, "soak_minutes": soak,
        "concurrent_mode": conc_mode,
        "input_source": (m.get("inputs") or {}).get("source") or "repeat",
        "family": "v1" if src == "v1" else ix["family"],
        "repeat": int(ix["repeat"]),
        "rig": rig_of(m),
        "dataset_version": int(m.get("dataset_version") or 1),
        "holdout": m.get("holdout"),
        "has_counters": has_counters,
        "mode_a_eligible": bool(not lock and src not in R7_SOURCES and task == "image" and base in VISION_MODELS and math.isnan(serve)
                                and math.isnan(soak) and conc is None and governor == "pinned"
                                and fan == "full"),
        "mode_l_eligible": has_counters and not lock and src not in R7_SOURCES,
        "layer_hooks": m.get("layer_hooks") or "on",   # every cell before v3 ran with the hooks on
    }


CATALOGUE_COLUMNS = [
    "cell_id", "source", "path", "task", "model_key", "base_model", "variant", "precision", "quant",
    "n_quantized_modules", "imgsz", "batch", "threads", "cpu_mhz", "governor", "fan_mode",
    "serve_fps", "soak_minutes", "concurrent_mode", "input_source", "family", "repeat", "rig",
    "dataset_version", "holdout", "has_counters", "mode_a_eligible", "mode_l_eligible", "layer_hooks"]


def training_cells(cat: pd.DataFrame) -> pd.DataFrame:
    """The catalogue rows that may enter a fit, a table or a published result: every source except `lockbox`.
    Every training and reporting path calls this, so none relies only on the eligibility flags."""
    if "source" not in cat.columns:          # a hand-built table with no source column has no lockbox rows
        return cat.reset_index(drop=True)
    return cat[~cat["source"].isin(HOLDOUT_SOURCES)].reset_index(drop=True)


def catalogue(root=None) -> pd.DataFrame:
    """One row per cell (reads run_meta.json and the dataset_index.csv files only)."""
    root = Path(root) if root else settings.data_root()
    idx = _load_indexes(root)
    rows = []
    for cell in cell_dirs(root):
        src = cell.parent.parent.name
        table = idx.get(src)
        if table is None or cell.name not in table.index:
            raise KeyError(f"cell {cell.name} ({src}) is missing from {src}/dataset_index.csv")
        rows.append(_row(cell, src, table.loc[cell.name], read_meta(cell)))
    return pd.DataFrame(rows, columns=CATALOGUE_COLUMNS)


def r6_cells(cat: pd.DataFrame) -> pd.DataFrame:
    """training_cells minus the R7 sources: the cells of the R1-R6 QC report (`cli.py qc`) and of deploy's tables, so that
    regenerating them gives the rows it gave before v7 was catalogued (v7 has its own QC, reports/r7/qc_v7.*)."""
    c = training_cells(cat)
    return c[~c["source"].isin(R7_SOURCES)].reset_index(drop=True) if "source" in c.columns else c
