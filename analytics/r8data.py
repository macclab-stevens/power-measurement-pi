"""R8 data layer: sources, table builders (Mode A, LM, peak cells, long runs) and holdout-2 guards.

Why a separate module: R7's frozen artifacts and `r7freeze` / `r7` must stay byte-reproducible, while R8 absorbs
lockbox 6, mission 3, lmhold and Block 1 (r8a, r8lm, r8soak) into training and keeps holdout 2 (lockbox7, mission4,
lmhold2) and pre-fix sources (v1, v2, lockbox) strictly out of every fit.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import data
import derive
import lm
import lockbox4
import lockbox5
import mission
import peaks
import qc
import r7
import r7freeze
import settings
import static
import tables

HERE = Path(__file__).resolve().parent
TRAIN_NEW = ("lockbox6", "mission3", "lmhold", "r8a", "r8lm", "r8soak")
R8_TRAIN_SOURCES = r7freeze.FROZEN_SOURCES + TRAIN_NEW
R8_MISSION_SOURCES = r7freeze.R7_MISSION_SOURCES + ("mission3",)
HOLDOUT2_SOURCES = ("lockbox7", "mission4", "lmhold2")
R8_HOLDOUTS = ("lockbox", *HOLDOUT2_SOURCES)
# Block 1d (host/matrix_r8.py groups r8p, r8p-radio): the camera and radio units the frozen R7 peripheral table lacks. Source r8p feeds only
# peripheral_r8 (the R8 peripheral table), never a Mode A, LM, peak or long-run table, so it is in none of the lists above.
PERIPHERAL_SOURCES_R8 = ("r8p",)
R8P_CELL_IDS = tuple(f"r8p_{u}_{mhz}_r{r:02d}" for u, mhz in (("camera_fps5", 2000), ("radio_tx5", 2000), ("radio_tx5", 1500),
                                                                  ("radio_idle", 2000), ("radio_idle", 1500)) for r in (0, 1))
R8_STATIC_DIRS = r7freeze.FROZEN_STATIC_DIRS + ("lockbox6_static",)

# Block 1a vision fill shorts (docs/review/r8-evidence/rev1_block1a_fill.csv, already_in_r7 == False) and Block 1c soak shorts
BLOCK1A_MODELS = ("vitb16", "vitb32", "swint", "swins", "maxvitt", "convnextt", "convnexts", "regnetx400", "regnety800", "squeezenet11")
SOAK_MODELS = ("yolo11s", "resnet50")
NEW_PEAK_SOURCES = ("lockbox6", "lmhold", "r8a", "r8lm")
EXCLUSIONS_FILES = (HERE.parent / "host" / "p7_exclusions.json", HERE.parent / "host" / "r8_exclusions.json")
LONG_RUN_COLS = ["run_id", "source", "duration_s", "truth_J", "infer_duty", "idle_share"]


def models_r8() -> tuple[str, ...]:
    """Sorted, unique base models eligible for the R8 Mode A table."""
    l6 = [c[2] for c in r7freeze.LOCKBOX6]
    return tuple(sorted(set(r7freeze.FROZEN_MODELS) | set(l6) | set(BLOCK1A_MODELS) | set(SOAK_MODELS)))


def _excluded_ids() -> set[str]:
    """Excluded cell IDs from committed host exclusion files (p7_exclusions.json and optional r8_exclusions.json)."""
    out: set[str] = set()
    for p in EXCLUSIONS_FILES:
        if p.is_file():
            out |= set((json.loads(p.read_text()).get("cells") or {}).keys())
    return out


def check_disjoint(train_ids: set[str], cat: pd.DataFrame) -> None:
    """Raise ValueError naming up to three IDs if any training cell belongs to a holdout-2 source."""
    src = dict(zip(cat["cell_id"], cat["source"]))
    bad = sorted(i for i in train_ids if src.get(i) in HOLDOUT2_SOURCES)
    if bad:
        raise ValueError(f"training cells overlap holdout 2: {bad[:3]}")


def _refuse(ids, cat: pd.DataFrame, extra_forbidden: set[str] | tuple[str, ...] = ()) -> None:
    """ValueError naming up to three offending cell IDs when `ids` contains a pre-fix, holdout-2, mission-2, extra-forbidden, or unknown cell."""
    id_list = [str(i) for i in ids if i]
    if not id_list:
        return
    src = dict(zip(cat["cell_id"], cat["source"]))
    unknown = sorted({i for i in id_list if i not in src})
    forbidden = set(r7freeze.PREFIX_SOURCES) | set(HOLDOUT2_SOURCES) | {lockbox5.MISSION_SOURCE} | set(extra_forbidden)
    bad = sorted({i for i in id_list if src.get(i) in forbidden})
    if unknown or bad:
        raise ValueError(f"the R8 table holds cells it must not: pre-fix or holdout {bad[:3]}, unknown {unknown[:3]}")


def check_r8_table(t: pd.DataFrame, cat: pd.DataFrame) -> None:
    """ValueError naming up to three offending cell IDs when `t` contains a pre-fix, holdout-2, mission-2, or unknown cell."""
    if t.empty:
        return
    ids = [i for i in ";".join(t["cell_ids"].astype(str)).split(";") if i]
    _refuse(ids, cat)


def r8_qc_primary(cat: pd.DataFrame, der: pd.DataFrame) -> set[str]:
    """QC-primary cell IDs across R8 training sources (R7 frozen QC + QC over lockbox6/mission3/lmhold/r8a/r8lm/r8soak)."""
    out = set(r7freeze.frozen_qc_primary(cat, der))
    sub = cat[cat["source"].isin(TRAIN_NEW)].reset_index(drop=True)
    if len(sub):
        q = qc.run_qc(sub, der, qc.bounds_from_cfg(), known=qc.R7_KNOWN)
        out |= set(q.loc[q["primary"].astype(bool), "cell_id"])
    return out - _excluded_ids()


def _merge_csv_col(paths: list[Path], col: str) -> pd.Series:
    """Merge `(base_model, imgsz) -> col` across CSVs, allowing identical duplicates and rejecting conflicting ones."""
    merged: dict[tuple[str, int], float] = {}
    for p in paths:
        if not p.is_file():
            continue
        df = pd.read_csv(p)
        for r in df.itertuples():
            key = (str(r.base_model), int(r.imgsz))
            val = float(getattr(r, col))
            if key in merged and not np.isclose(merged[key], val, rtol=1e-9, atol=0.0):
                raise ValueError(f"conflicting {col} for {key} in {p.name}: {merged[key]} vs {val}")
            merged[key] = val
    idx = pd.MultiIndex.from_tuples(list(merged.keys()), names=["base_model", "imgsz"])
    return pd.Series(list(merged.values()), index=idx, dtype=float)


def r8_static_features(cat: pd.DataFrame) -> pd.DataFrame:
    """Static features for R8: `r7freeze.frozen_static_features` plus `lockbox6_static`, `FLOPS_L6_CSV`, and `PARAMS_L6_CSV`."""
    extra = static.static_layer_tables()
    for d in R8_STATIC_DIRS:
        extra.update(static.static_layer_tables(r7.HERE / d))

    # Build base per-(base_model, imgsz) layer features using `static.static_table` selection rule
    sel = data.training_cells(cat)
    sel = sel[sel["mode_a_eligible"].astype(bool) & (sel["precision"] == "fp32") & (sel["batch"] == 1)].sort_values("cell_id")
    feats: dict[tuple[str, int], dict] = {}
    for r in sel.itertuples():
        lt = data.read_csv_opt(Path(r.path), "layer_table.csv")
        if lt is None:
            continue
        f = static.features_from_layer_table(lt, batch=1)
        key = (r.base_model, int(r.imgsz))
        if key not in feats:
            feats[key] = {"cell_id": r.cell_id, **f}
            continue
        ref = feats[key]
        if abs(f["macs"] - ref["macs"]) > static.MACS_AGREE_TOL * max(abs(ref["macs"]), 1.0):
            raise ValueError(f"layer tables of {key} disagree on macs: {ref['cell_id']}={ref['macs']} vs {r.cell_id}={f['macs']}")
    for key, lt in extra.items():
        if key not in feats:
            feats[key] = {"cell_id": f"static:{key[0]}_{key[1]}", **static.features_from_layer_table(lt, batch=1)}

    st = pd.DataFrame.from_dict(feats, orient="index")
    st.index = pd.MultiIndex.from_tuples(st.index, names=["base_model", "imgsz"])
    st = st.sort_index()

    # Merge whole-model MACs and total params across R7 + L5 + L6 tables (L6 overlaps swint@288 and shufv2x15@224 identically)
    flops = _merge_csv_col([static.FLOPS_CSV, static.FLOPS_R7_CSV, r7freeze.FLOPS_L6_CSV], "macs_total")
    missing_fl = [k for k in st.index if k not in flops.index]
    if missing_fl:
        raise ValueError(f"no whole-model MAC count for {missing_fl[:3]}")
    st["macs_total"] = [float(flops.loc[k]) for k in st.index]
    st["macs_attn"] = np.maximum(0.0, st["macs_total"] - st["macs"])
    st["frac_attn"] = st["macs_attn"] / st["macs_total"]

    params = _merge_csv_col([static.PARAMS_R7_CSV, *r7freeze.FROZEN_PARAMS_EXTRA, r7freeze.PARAMS_L6_CSV], "params_total")
    missing_pt = [k for k in st.index if k not in params.index]
    if missing_pt:
        raise ValueError(f"no whole-model parameter count for {missing_pt[:3]}")
    st["params_layer"] = st["params"]
    st["params_total"] = [float(params.loc[k]) for k in st.index]
    st["params"] = st["params_total"]
    st["weight_bytes"] = 4 * st["params_total"]
    return st


def build_r8_table(inputs: tuple | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build `(Mode A training table, model descriptor)` for R8 over post-fix training sources including Block 1a and lockbox 6."""
    if inputs is None:
        r7.check_pins()
        cat, der = r7._inputs()
    else:
        cat, der = inputs
    qcf = pd.DataFrame({"cell_id": sorted(r8_qc_primary(cat, der)), "primary": True})
    st = r8_static_features(cat)
    cells = r7.deploy_cells(cat, sources=R8_TRAIN_SOURCES, models=models_r8())
    t = tables.mode_a_table(cells, der, qcf, st, holdouts=R8_HOLDOUTS, precision_bytes=True, share_basis="total")
    check_r8_table(t, cat)
    if t.empty:
        cols = ["log_params", "log_macs_per_px", "depth", *[f"frac_macs_{g}" for g in static.GROUPS]]
        return t, pd.DataFrame(columns=cols)
    used_ids = {i for i in ";".join(t["cell_ids"].astype(str)).split(";") if i}
    check_disjoint(used_ids, cat)
    sub_st = st[st.index.get_level_values("base_model").isin(set(t["base_model"]))]
    return t, static.model_descriptor(sub_st)


def _is_mission_cell(row) -> bool:
    raw = getattr(row, "path", None)
    if raw is not None and pd.notna(raw) and str(raw):
        p = Path(str(raw))
        if (p / "run_meta.json").is_file() and (data.read_meta(p).get("mission") or {}):
            return True
    return str(getattr(row, "base_model", "")).startswith("mission_")


def build_r8_lm(inputs: tuple | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build `(per-cell LM rows, aggregated LM table)` over R7 record cells + QC-primary `lmhold` and `r8lm` cells."""
    if inputs is None:
        r7.check_pins()
        cat, der = r7._inputs()
    else:
        cat, der = inputs

    parts: list[pd.DataFrame] = []
    if (cat["source"] == r7.SOURCE).any() and (inputs is None or (settings.data_root() / r7.SOURCE / "dataset_index.csv").is_file()):
        r7_cells, _ = r7.lm_record_table((cat, der))
        if len(r7_cells):
            parts.append(r7_cells)

    ok = r8_qc_primary(cat, der)
    new_srcs = tuple(s for s in ("lmhold", "r8lm") if (cat["source"] == s).any())
    if new_srcs:
        sub = cat[cat["source"].isin(new_srcs) & (cat["task"] == "lm") & cat["cell_id"].isin(ok)].copy()
        if len(sub):
            keep_mask = [not _is_mission_cell(r) for r in sub.itertuples()]
            sub = sub[keep_mask].reset_index(drop=True)
        if len(sub):
            new_cells = lm.lm_cell_table(sub, der[der["cell_id"].isin(set(sub["cell_id"]))], sources=new_srcs)
            if len(new_cells):
                new_cells["role"] = np.where(new_cells["quant"] == "bf16", "p4-bf16", "p4")
                parts.append(new_cells)

    if not parts:
        return pd.DataFrame(columns=[*lm.CELL_COLUMNS, "role"]), pd.DataFrame(columns=[*lm.TABLE_COLUMNS, "role"])

    cells = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["cell_id"]).reset_index(drop=True)
    _refuse(cells["cell_id"], cat)
    check_disjoint(set(cells["cell_id"]), cat)
    table = lm._aggregate(cells)
    role_map = cells.drop_duplicates(lm.CONFIG_KEY).set_index(lm.CONFIG_KEY)["role"]
    table["role"] = [role_map[tuple(k)] for k in table[lm.CONFIG_KEY].itertuples(index=False)]
    return cells, table


def peak_cell_ids(cat: pd.DataFrame, *, der: pd.DataFrame | None = None) -> list[str]:
    """Sorted cell IDs for the R8 peak model: R7 peak cells + QC-primary threads=4/batch=1/hooks=off lockbox6, lmhold (non-mission), r8a, r8lm; never soak, prefix, or holdout 2."""
    cat_ids = set(cat["cell_id"])
    ids: set[str] = set()
    frozen_csv = r7freeze.OUT_FROZEN / "mode_a_configs_r7f.csv"
    if (cat["source"] == r7.SOURCE).any() and (settings.data_root() / r7.SOURCE / "dataset_index.csv").is_file() and frozen_csv.is_file():
        ids |= set(peaks.r7_train_cells(cat, frozen_csv)) & cat_ids
    elif frozen_csv.is_file():
        ids |= set(peaks.train_cell_ids(frozen_csv, threads=lockbox4.FIXED["threads"], batch=lockbox4.FIXED["batch"])) & cat_ids

    sub = cat[cat["source"].isin(NEW_PEAK_SOURCES)].copy()
    if len(sub):
        if der is None:
            der = derive.derive_all(cat, cache=True) if "path" in cat.columns else pd.DataFrame(columns=derive.COLUMNS)
        ok_qc = r8_qc_primary(cat, der)
        sub = sub[sub["cell_id"].isin(ok_qc)]
        if "threads" in sub.columns:
            sub = sub[sub["threads"] == lockbox4.FIXED["threads"]]
        if "batch" in sub.columns:
            sub = sub[sub["batch"] == lockbox4.FIXED["batch"]]
        if "layer_hooks" in sub.columns:
            sub = sub[sub["layer_hooks"].astype(str) == lockbox4.FIXED["layer_hooks"]]
        if "governor" in sub.columns:
            sub = sub[sub["governor"].astype(str) == "pinned"]
        if "fan_mode" in sub.columns:
            sub = sub[sub["fan_mode"].astype(str) == "full"]
        for col in ("serve_fps", "soak_minutes", "concurrent_mode"):
            if col in sub.columns:
                sub = sub[sub[col].isna()]
        if "quant" in sub.columns:
            sub = sub[sub["quant"].astype(str) != "bf16"]
        if "base_model" in sub.columns:
            sub = sub[~sub["base_model"].astype(str).str.startswith("mission_")]
        if "path" in sub.columns:
            sub = sub[[not _is_mission_cell(r) for r in sub.itertuples()]]
        ids |= set(sub["cell_id"])

    ids -= _excluded_ids()
    _refuse(ids, cat, extra_forbidden={"r8soak"})
    check_disjoint(ids, cat)
    return sorted(ids)


def long_runs(cat: pd.DataFrame, der: pd.DataFrame) -> pd.DataFrame:
    """Long-run summary frame `(run_id, source, duration_s, truth_J, infer_duty, idle_share)` for M3B and the two r8soak cells."""
    ok = r8_qc_primary(cat, der)
    rows: list[dict] = []
    used_ids: set[str] = set()

    # M3B (mission3): aggregate QC-primary M3B repeats into one run_id = "M3B"
    m3 = cat[(cat["source"] == "mission3") & cat["cell_id"].isin(ok)].copy()
    m3b_rows: list[dict] = []
    for c in m3.itertuples():
        is_m3b = str(getattr(c, "base_model", "")) == "mission_M3B"
        if not is_m3b and getattr(c, "path", None) and (Path(c.path) / "run_meta.json").is_file():
            is_m3b = (data.read_meta(c.path).get("mission") or {}).get("name") == "M3B"
        if not is_m3b:
            continue
        pe = mission.cell_phase_energy(c.path)
        mpe = pe[pe["phase"].str.startswith(mission.MISSION_LABEL)]
        if mpe.empty:
            continue
        dur = float(mpe["dur_s"].sum())
        e_tot = float(mpe["E_J"].sum())
        if dur <= 0 or e_tot <= 0:
            continue
        inf_dur = float(mpe[mpe["phase"].str.endswith((":infer", ":generate"))]["dur_s"].sum())
        idl_e = float(mpe[mpe["phase"].str.endswith(":idle")]["E_J"].sum())
        m3b_rows.append({"duration_s": dur, "truth_J": e_tot, "infer_duty": inf_dur / dur, "idle_share": idl_e / e_tot})
        used_ids.add(str(c.cell_id))
    if m3b_rows:
        m3b_df = pd.DataFrame(m3b_rows)
        rows.append({
            "run_id": "M3B", "source": "mission3",
            "duration_s": float(m3b_df["duration_s"].mean()),
            "truth_J": float(m3b_df["truth_J"].mean()),
            "infer_duty": float(m3b_df["infer_duty"].mean()),
            "idle_share": float(m3b_df["idle_share"].mean()),
        })

    # r8soak: continuous 35-min soak cells (forward loop only: infer_duty = 1.0, idle_share = 0.0)
    sk = cat[(cat["source"] == "r8soak") & cat["cell_id"].isin(ok)].sort_values("cell_id")
    if len(sk) and len(der):
        fder = der[der["mode"] == tables.MODE].drop_duplicates("cell_id").set_index("cell_id")
        for c in sk.itertuples():
            if c.cell_id not in fder.index:
                continue
            r = fder.loc[c.cell_id]
            n_img, e_img, t_img = float(r["n_images"]), float(r["energy_mJ_per_image"]), float(r["latency_ms_per_image"])
            if np.isfinite(n_img) and np.isfinite(e_img) and np.isfinite(t_img) and n_img > 0 and e_img > 0 and t_img > 0:
                rows.append({
                    "run_id": c.cell_id, "source": "r8soak",
                    "duration_s": n_img * t_img / 1000.0,
                    "truth_J": n_img * e_img / 1000.0,
                    "infer_duty": 1.0,
                    "idle_share": 0.0,
                })
                used_ids.add(str(c.cell_id))

    _refuse(used_ids, cat)
    check_disjoint(used_ids, cat)
    return pd.DataFrame(rows, columns=LONG_RUN_COLS)
