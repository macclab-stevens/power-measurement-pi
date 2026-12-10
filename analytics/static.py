"""Static (a priori) model features from a layer table. No torch: the same function reads a Pi
`layer_table.csv` and the one `tools/static_features.py` writes for a not-yet-measured model."""
import math
from pathlib import Path

import numpy as np
import pandas as pd

import data

GROUPS = ["conv", "linear", "norm", "act", "pool", "other"]
CLASS_GROUPS = {
    **dict.fromkeys(["Conv2d", "ConvTranspose2d"], "conv"),
    "Linear": "linear",
    **dict.fromkeys(["BatchNorm2d", "BatchNorm1d", "LayerNorm", "GroupNorm"], "norm"),
    **dict.fromkeys(["SiLU", "ReLU", "ReLU6", "Hardswish", "Hardsigmoid", "Sigmoid", "GELU", "Tanh"],
                    "act"),
    **dict.fromkeys(["MaxPool2d", "AvgPool2d", "AdaptiveAvgPool2d"], "pool"),
}
MACS_AGREE_TOL = 1e-3   # candidate cells of one (model, imgsz) must agree on macs within 0.1 %


def _is_leaf(s: pd.Series) -> pd.Series:
    """`leaf` is a bool in memory but the string 'True'/'False' once read back from CSV."""
    return s.map(lambda v: v is True or str(v).strip().lower() in ("true", "1"))


def n_module_calls(lt: pd.DataFrame, batch: int = 1) -> float:
    """Per-image count of module (forward-hook) calls: the sum over ALL rows, containers and leaves, of
    the multiplicity round(count / min_positive_leaf_count), divided by `batch`. This is the number of
    hook invocations a measured (instrumented) cell paid for per image. The multiplicity unit is the
    smallest positive leaf count, as for the MAC features (the smallest positive count over all rows if
    there are no leaf rows). 0.0 when no row has a positive count."""
    count = pd.to_numeric(lt["count"], errors="coerce").fillna(0)
    ref = count[_is_leaf(lt["leaf"]) & (count > 0)]
    if not len(ref):
        ref = count[count > 0]
    if not len(ref):
        return 0.0
    return float((count / ref.min()).round().sum()) / batch


def features_from_layer_table(lt: pd.DataFrame, batch: int = 1) -> dict:
    """Per-image static features over the leaf rows of a layer table (see Task 4 brief).

    A row's per-inference multiplicity is round(count / min_count), min_count being the smallest
    positive leaf count; MACs and activation bytes are divided by `batch`, params are not."""
    is_leaf = _is_leaf(lt["leaf"])
    leaf = lt[is_leaf].copy()
    count = pd.to_numeric(leaf["count"], errors="coerce").fillna(0)
    pos = count[count > 0]
    mult = (count / pos.min()).round() if len(pos) else count * 0
    macs_row = pd.to_numeric(leaf["macs"], errors="coerce").fillna(0) * mult
    params_row = pd.to_numeric(leaf["params"], errors="coerce").fillna(0)
    bm = pd.to_numeric(leaf["bytes_moved"], errors="coerce").fillna(0)
    act_row = (bm - 4 * params_row).clip(lower=0) * mult
    group = leaf["class"].map(lambda c: CLASS_GROUPS.get(c, "other"))
    uniq = leaf.drop_duplicates("path")
    params = float(pd.to_numeric(uniq["params"], errors="coerce").fillna(0).sum())
    total = float(macs_row.sum())
    out = {
        "macs": total / batch,
        "params": params,
        "weight_bytes": 4 * params,
        "act_bytes": float(act_row.sum()) / batch,
        "depth": int(leaf["path"].astype(str).str.count(r"\.").max()) + 1 if len(leaf) else 0,
        "n_leaf": int(len(uniq)),
        "n_module_calls": n_module_calls(lt, batch),
    }
    upath_group = uniq["class"].map(lambda c: CLASS_GROUPS.get(c, "other"))
    for g in GROUPS:
        out[f"n_{g}"] = int((upath_group == g).sum())
    for g in GROUPS:
        out[f"frac_macs_{g}"] = float(macs_row[group == g].sum()) / total if total > 0 else math.nan
    return out


BYTES_PER_PARAM = {"fp32": 4.0, "fp16": 2.0, "int8": 1.0}   # the same table as mission.BYTES_PER_PARAM


def quantized_mac_share(feat, quant: str, macs_total=None) -> float:
    """Fraction of a model's MACs that run in quantized modules, from the FP32 graph's `frac_macs_*` (a quantized module
    reports 0 MACs in its own layer table, so the share has to come from the fp32 graph of the same model).
    APPROXIMATION: the share is the MAC fraction of the module types the Pi-side variant quantizes (src/ Task 9):
    `int8-static` (and a bare `int8`, read as the static variant) quantizes every Conv2d and Linear (conv + linear MACs;
    attention matrix products and norms stay float), `int8-dynamic` only nn.Linear (linear MACs). Per-module counts
    (`n_quantized_modules`) would be exact but the fp32 layer table has no per-module MACs by instance for the variant.
    fp32 and fp16 have no quantized modules: 0.
    `macs_total` (R7, the whole-model MAC count of tools/flop_count.py) rebases the share: the layer table misses the
    functional matrix products (attention: vit_b_16 holds 1.13e10 of 1.76e10 MACs, swin_t 2.98e9 of 4.49e9), so the share
    of the whole model is the layer-table share x feat["macs"] / macs_total, clipped to [0, 1]. A missing or non-finite
    `macs_total` raises ValueError. Without it the layer-table share is returned, as in R1-R6."""
    q = str(quant)
    if not q.startswith("int8"):
        return 0.0
    conv, lin = float(feat["frac_macs_conv"]), float(feat["frac_macs_linear"])
    share = lin if q == "int8-dynamic" else conv + lin
    if macs_total is None:
        return share
    try:
        total = float(macs_total)
    except (TypeError, ValueError):
        total = float("nan")
    if not math.isfinite(total) or total <= 0:
        raise ValueError(f"quantized_mac_share: macs_total must be finite and positive, got {macs_total!r}")
    return float(min(1.0, max(0.0, share * float(feat["macs"]) / total)))


def n_quantized_modules(feat, quant: str) -> int:
    """Modules the variant quantizes, from the fp32 graph's unique-layer counts `n_conv` / `n_linear`: int8-static (and a
    bare `int8`) every Conv2d + Linear, int8-dynamic the Linear layers; fp32 and fp16 0. APPROXIMATES the Pi's
    `count_quantized_modules`, which counts converted quantized modules (fused conv-bn-relu blocks count once, so the Pi's
    count can be lower). A missing count column raises (no placeholder)."""
    q = str(quant)
    if not q.startswith("int8"):
        return 0
    cols = ("n_linear",) if q == "int8-dynamic" else ("n_conv", "n_linear")
    miss = [c for c in cols if c not in feat or not math.isfinite(float(feat[c]))]
    if miss:
        raise ValueError(f"cannot count the modules {q} quantizes: the fp32 layer data has no {miss}")
    return int(sum(float(feat[c]) for c in cols))


def weight_bytes(params: float, precision: str, quant_share: float = 1.0) -> float:
    """Weight bytes of `params` parameters at `precision`: params x bytes per parameter (fp32 4, fp16 2); for int8
    params x (share x 1 + (1 - share) x 4), `quant_share` the MAC fraction in quantized modules (the rest stays fp32)."""
    if precision == "int8":
        return float(params) * (quant_share * BYTES_PER_PARAM["int8"] + (1.0 - quant_share) * BYTES_PER_PARAM["fp32"])
    return float(params) * BYTES_PER_PARAM.get(precision, 4.0)


def static_layer_tables(static_dir=None) -> dict:
    """{(base_model, imgsz): layer table} from `static_dir`/<base_model>_<imgsz>.csv (default analytics/static_v3/):
    layer tables built on the NUC by tools/static_features.py for configurations whose cells ran with the hooks off and
    so wrote none. A missing folder gives {}."""
    d = Path(static_dir) if static_dir else Path(__file__).parent / "static_v3"
    out = {}
    if d.is_dir():
        for p in sorted(d.glob("*_*.csv")):
            m, s = p.stem.rsplit("_", 1)
            out[(m, int(s))] = pd.read_csv(p)
    return out


def static_table(cat: pd.DataFrame, extra: dict | None = None, flops_extra=(), params_basis: str = "layer",
                 params_path=None, params_extra=()) -> pd.DataFrame:
    """Static features per (base_model, imgsz) from FP32 batch-1 Mode A cells that have a
    layer_table.csv. The first cell by cell_id supplies the row; every candidate must agree on
    `macs` within 0.1 % (else ValueError). No QC input: selection is by configuration only.
    `extra` ({(base_model, imgsz): layer table}, see `static_layer_tables`) fills configurations no cell covers;
    a cell's own layer table always wins. `flops_extra` (R7: static_flops_r7.csv) are further whole-model MAC files read
    by `add_flops` beside static_flops.csv; the default () reads static_flops.csv alone, so R1-R6 tables are unchanged.
    `params_basis` "layer" (default, R1-R6) keeps the layer table's leaf-module parameter count; "total" (R7, Ruling 55)
    takes the whole-model count of static_params_r7.csv (`add_params_total`); `params_extra` (Phase 7: static_params_l5.csv) are
    further count files read beside it, as `flops_extra` is for the MACs."""
    sel = data.training_cells(cat)
    sel = sel[sel["mode_a_eligible"].astype(bool) & (sel["precision"] == "fp32")
              & (sel["batch"] == 1)].sort_values("cell_id")
    feats: dict = {}
    for r in sel.itertuples():
        lt = data.read_csv_opt(Path(r.path), "layer_table.csv")
        if lt is None:
            continue
        f = features_from_layer_table(lt, batch=1)
        key = (r.base_model, int(r.imgsz))
        if key not in feats:
            feats[key] = {"cell_id": r.cell_id, **f}
            continue
        ref = feats[key]
        if abs(f["macs"] - ref["macs"]) > MACS_AGREE_TOL * max(abs(ref["macs"]), 1.0):
            raise ValueError(f"layer tables of {key} disagree on macs: {ref['cell_id']}="
                             f"{ref['macs']} vs {r.cell_id}={f['macs']}")
    for key, lt in (extra or {}).items():          # configurations whose cells have no layer table (hooks off)
        if key not in feats:
            feats[key] = {"cell_id": f"static:{key[0]}_{key[1]}", **features_from_layer_table(lt, batch=1)}
    st = pd.DataFrame.from_dict(feats, orient="index")
    st.index = pd.MultiIndex.from_tuples(st.index, names=["base_model", "imgsz"])
    st = add_flops(st.sort_index(), extra_paths=flops_extra)
    if params_basis not in ("layer", "total"):
        raise ValueError(f"params_basis must be 'layer' or 'total', got {params_basis!r}")
    return add_params_total(st, params_path, extra_paths=params_extra) if params_basis == "total" else st


FLOPS_CSV = Path(__file__).parent / "static_flops.csv"       # sha256 pinned in reports/r6/lockbox5_frozen.json: never edit
FLOPS_R7_CSV = Path(__file__).parent / "static_flops_r7.csv"  # R7 rows (ViT-B/16 288 and 384, Swin-T 288); R7 path only


PARAMS_R7_CSV = Path(__file__).parent / "static_params_r7.csv"   # whole-model parameter counts (tools/param_count.py), R7 only
PARAMS_L5_CSV = Path(__file__).parent / "static_params_l5.csv"   # the same for the six lockbox-5 models (the frozen table, Phase 7)


def add_params_total(st: pd.DataFrame, path=None, extra_paths=()) -> pd.DataFrame:
    """R7 (Ruling 55): `st` with `params` and `weight_bytes` (4 x params) replaced by the whole-model parameter count of
    static_params_r7.csv (columns base_model, imgsz, params_total), the layer table's count kept as `params_layer` and the new
    one also as `params_total`. The layer table sums leaf modules only and misses parameters held elsewhere
    (nn.MultiheadAttention's in_proj / out_proj: ViT-B/16 58 M against 86.6 M, class tokens, position embeddings). A
    (base_model, imgsz) with no count raises ValueError. `extra_paths` (Phase 7: static_params_l5.csv) are read beside `path`;
    a (base_model, imgsz) in two files raises ValueError, as in `add_flops`. Never called on an R1-R6 path."""
    p = Path(path) if path else PARAMS_R7_CSV
    if not p.is_file():
        raise ValueError(f"{p} is missing: run tools/param_count.py")
    pt = pd.read_csv(p).set_index(["base_model", "imgsz"])["params_total"]
    for e in extra_paths:
        more = pd.read_csv(e).set_index(["base_model", "imgsz"])["params_total"]
        dup = [k for k in more.index if k in pt.index]
        if dup:
            raise ValueError(f"whole-model parameter counts of {dup[:3]} are in both {p.name} and {Path(e).name}")
        pt = pd.concat([pt, more])
    missing = [k for k in st.index if k not in pt.index]
    if missing:
        raise ValueError(f"no whole-model parameter count in {p.name} for {missing[:3]}; run tools/param_count.py")
    st = st.copy()
    st["params_layer"] = st["params"]
    st["params_total"] = [float(pt.loc[k]) for k in st.index]
    st["params"] = st["params_total"]
    st["weight_bytes"] = 4 * st["params_total"]
    return st


def add_flops(st: pd.DataFrame, path=None, extra_paths=()) -> pd.DataFrame:
    """`st` (indexed by base_model, imgsz, with `macs`) plus macs_total (whole-model count, tools/flop_count.py),
    macs_attn = max(0, macs_total - macs) (matrix products the layer table misses: attention) and
    frac_attn = macs_attn / macs_total. With no static_flops.csv the three columns are absent (R1 / R2 tables);
    a configuration missing from an existing file raises ValueError. `extra_paths` (R7) are read beside `path`; a
    (base_model, imgsz) in two files raises ValueError (one source per configuration)."""
    p = Path(path) if path else FLOPS_CSV
    if not p.is_file():
        return st
    fl = pd.read_csv(p).set_index(["base_model", "imgsz"])["macs_total"]
    for e in extra_paths:
        more = pd.read_csv(e).set_index(["base_model", "imgsz"])["macs_total"]
        dup = [k for k in more.index if k in fl.index]
        if dup:
            raise ValueError(f"whole-model MACs of {dup[:3]} are in both {p.name} and {Path(e).name}")
        fl = pd.concat([fl, more])
    missing = [k for k in st.index if k not in fl.index]
    if missing:
        raise ValueError(f"no whole-model MAC count in {p.name} for {missing[:3]}; run tools/flop_count.py")
    st = st.copy()
    st["macs_total"] = [float(fl.loc[k]) for k in st.index]
    st["macs_attn"] = np.maximum(0.0, st["macs_total"] - st["macs"])
    st["frac_attn"] = st["macs_attn"] / st["macs_total"]
    return st


def model_descriptor(st: pd.DataFrame) -> pd.DataFrame:
    """Per base model: log_params, log_macs_per_px, depth, frac_macs_* at imgsz 640 if present,
    else 224, else the model's only imgsz (ValueError if several and neither)."""
    rows = {}
    for model, sub in st.groupby(level="base_model"):
        sizes = sub.index.get_level_values("imgsz")
        if 640 in sizes:
            size = 640
        elif 224 in sizes:                       # R4: the torchvision models are also measured at 320 px
            size = 224
        elif len(sizes) == 1:
            size = int(sizes[0])
        else:
            raise ValueError(f"{model}: several imgsz {sorted(sizes)} and none is 640 or 224")
        r = sub.loc[(model, size)]
        rows[model] = {
            "log_params": float(np.log(r["params"])),
            "log_macs_per_px": float(np.log(r["macs"] / size ** 2)),
            "depth": r["depth"],
            **{f"frac_macs_{g}": r[f"frac_macs_{g}"] for g in GROUPS},
            **({"frac_attn": float(r["frac_attn"])} if "frac_attn" in r.index else {}),
        }
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "base_model"
    if "frac_attn" in out.columns and out["frac_attn"].max() <= ATTN_VARY:
        out = out.drop(columns="frac_attn")       # no attention model: the R1 / R2 descriptor, unchanged
    return out.sort_index()


ATTN_VARY = 0.02    # frac_attn above this in some model: attention is present and enters descriptors and features
