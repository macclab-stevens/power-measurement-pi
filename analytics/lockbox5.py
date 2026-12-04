"""Lockbox 5 and mission holdout 2 (R6): predictions frozen and committed before any lockbox-5 or mission-2 cell is measured,
then scored once. Pre-registered in docs/review/2026-12-02-r6-plan.md, host/matrix_v6.py and host/missions/Q{1,2,3}.json.

Lockbox 5: six never-collected models (yolov8l at 640 px, five torchvision models at 224 px), hooks off, 4 threads, fp32,
batch 1, at the clocks of CONFIGS. Every one has a family in the R6 training table, so `seen_family` is True throughout;
`extrapolated` (from the size guard) is stored too: yolov8l has more MACs than any training model. Missions Q1-Q3 at the clocks of
host/matrix_v6.py HOLDOUT_MISSIONS, fan full, nov2026, every model in training.

`freeze` refuses once any lockbox-5 or mission-2 cell exists or a predictions file exists, and when no v6 cell exists (the swap
and idle models are fitted on the v6 training missions and the R5 missions). It fits on the R6 table only (`r6.load_table`,
Monsoon label). The predictor of record is `AUTO_R6` (role primary: AUTO, and M4Physics outside the training MACs range); every
other Mode A candidate is stored as secondary. Lockbox 5: every candidate in the new-model regime
(`mode_a.fit_candidates(..., r4=True)`); the interval of record is the base-model conformal one (`lo90`, `hi90`; M4Physics's
half-width on an extrapolated row). Missions: per-image energy and latency of each (model, imgsz) from AUTO_R6 fitted in the
seen-model regime, the swap model (`mission.LoadModel` fitted on the in-process loads of the mission and v6 cells), the idle-decay
model (`mission.IdleModel`, same cells), the R5 cold-start model for `cold_start` phases, the idle table of the R6 training
cells, then `mission.compose` per profile. All models are pickled under derived/models/lockbox5_r6/. It writes
reports/r6/lockbox5_predictions.csv, mission2_predictions.csv and lockbox5_frozen.json. Commit reports/r6/ and tag `r6-frozen`
before measuring.

`score` refuses when reports/r6/lockbox5.md exists (scored once), when a pinned hash differs, or when a cell started before the
freeze. A code change is refused unless `allow_code_change`, which labels the result exploratory. It fits nothing. Scored as
lockbox 4 was (`lockbox4.score_missions`, `lockbox4.kind_table`, `lockbox4.gates` for the numbers) with AUTO_R6 as the primary.

  uv run python lockbox5.py freeze [--n-jobs 4]
  uv run python lockbox5.py score [--allow-code-change]
"""
import argparse
import dataclasses
import hashlib
import json
import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import data
import deploy
import derive
import lockbox as lb
import lockbox2 as lb2
import lockbox4
import lockbox_checks as checks
import lockbox_score as ls
import mission
import mode_a
import mode_a_models as mm
import qc as qcm
import r5
import r6
import runlog
import settings
import static
import tables
import tiers

SOURCE = "lockbox5"
MISSION_SOURCE = "mission2"
PRIMARY = mode_a.AUTO_R6
CONFIGS = [("yolov8l", 640, 2000), ("mnasnet05", 224, 2400), ("squeezenet10", 224, 2000),
           ("resnext50", 224, 1500), ("effv2s", 224, 2400), ("swinv2t", 224, 2000)]
# pre-registered (docs/review/2026-12-02-r6-plan.md): the R6 training data holds a model of the same family for all six; yolov8l is
# larger in MACs than any of them (the guard's case)
SEEN_FAMILY_PREREG = {m: True for m, _, _ in CONFIGS}
SIMILAR = {"yolov8l": "yolov8n / s / m (larger in MACs than any training model)", "mnasnet05": "mnasnet10",
           "squeezenet10": "squeezenet11", "resnext50": "resnet50 (grouped convolutions are new)",
           "effv2s": "effb0 / b1 / b2 (fused-MBConv is new)", "swinv2t": "swint / swins"}
FIXED = lockbox4.FIXED
MISSIONS = ("Q1", "Q2", "Q3")
MISSION_DIR = lockbox4.MISSION_DIR
MISSION_FIXED = {"rig": "nov2026", "fan_mode": "full"}
# clocks of the mission-holdout-2 profiles: host/matrix_v6.py HOLDOUT_MISSIONS (`mission_clocks` reads it when it imports; this
# constant is the fallback, and a test pins the two equal)
MISSION_MHZ = {"Q1": 2400, "Q2": 2400, "Q3": 2000}
REGIME, SEEN_REGIME = lockbox4.REGIME, lockbox4.SEEN_REGIME
MISSION_TARGETS = lockbox4.MISSION_TARGETS
OUT = settings.HERE / "reports" / "r6"
PRED = OUT / "lockbox5_predictions.csv"
MISSION_PRED = OUT / "mission2_predictions.csv"
MANIFEST = OUT / "lockbox5_frozen.json"
REPORT = OUT / "lockbox5.md"
STATIC_DIR = settings.HERE / "lockbox5_static"
STATIC_DIRS = (STATIC_DIR, *lockbox4.STATIC_DIRS)
PRED_COLS = [*lockbox4.PRED_COLS, "extrapolated"]
SCORE_FILES = {"mode_a_summary": "lockbox5_mode_a_summary.csv", "seen_unseen": "lockbox5_seen_unseen.csv",
               "mission_summary": "mission2_summary.csv"}


def cells_exist(sources=(SOURCE, MISSION_SOURCE)) -> bool:
    return lockbox4.cells_exist(sources)


def mission_clocks() -> dict:
    """{profile: cpu_mhz} of the holdout missions: host/matrix_v6.py HOLDOUT_MISSIONS when it can be imported, else MISSION_MHZ."""
    host = str(settings.HERE.parent / "host")
    try:
        sys.path.insert(0, host)
        import matrix_v6
        got = {n: int(m) for n, m in matrix_v6.HOLDOUT_MISSIONS}
    except Exception:       # noqa: BLE001 - the host scripts are optional here; the constant is the pre-registration
        got = dict(MISSION_MHZ)
    finally:
        if host in sys.path:
            sys.path.remove(host)
    return got


# ------------------------------------------------------------------ families

def seen_family(train_models, configs=CONFIGS) -> dict:
    """{model: bool}: does a base model of the same architecture family (`mode_a_models.family_of`) belong to `train_models`?
    LockboxError when a lockbox model is itself in training, or when a label differs from SEEN_FAMILY_PREREG."""
    tm = set(train_models)
    leaked = sorted(m for m, _, _ in configs if m in tm)
    if leaked:
        raise lb.LockboxError(f"lockbox-5 models in the training table: {leaked}")
    fams = {mm.family_of(m) for m in tm}
    out = {m: mm.family_of(m) in fams for m, _, _ in configs}
    bad = {m: v for m, v in out.items() if SEEN_FAMILY_PREREG.get(m) != v}
    if bad:
        raise lb.LockboxError(f"family labels differ from the pre-registration (docs/review/2026-12-02-r6-plan.md): {bad}; the "
                              f"training table holds {sorted(tm)}")
    return out


def _check_training(t: pd.DataFrame, cat: pd.DataFrame) -> None:
    """LockboxError if the R6 table holds a cell of a holdout source (lockbox, lockbox5 or mission2)."""
    src = dict(zip(cat["cell_id"], cat["source"]))
    ids = set(";".join(t["cell_ids"].astype(str)).split(";"))
    bad = sorted(i for i in ids if src.get(i) in r6.HOLDOUTS)
    if bad:
        raise lb.LockboxError(f"holdout cells in the R6 table: {bad[:3]}")


# ------------------------------------------------------------------ feature rows, pickles

def feature_rows() -> tuple:
    """(feature rows of the lockbox-5 configurations, {(model, imgsz): static CSV sha256}); static CSVs of lockbox5_static."""
    return lockbox4.build_rows(CONFIGS, None, (STATIC_DIR,))


def _pickle(obj, name: str) -> dict:
    d = settings.derived_dir() / "models" / "lockbox5_r6"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{name}.pkl"
    p.write_bytes(pickle.dumps(obj))
    return {"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}


def _records(man: dict) -> list:
    return lockbox4._records(man) + [man[k] for k in ("swap_model", "idle_model") if k in man]


# ------------------------------------------------------------------ lockbox-5 predictions

def predict_mode_a(fits: dict, feats, shas, desc_train, train_models, threshold, seen: dict) -> tuple:
    """(prediction rows, {target/candidate: pickle record}) of every candidate fitted in the new-model regime; `fits` {target:
    mode_a.fit_candidates result}. AUTO_R6 is the primary: on a row outside the training MACs range it has M4Physics's
    conformal half-width (`qcf_physics`). `extrapolated` is the guard's verdict on the configuration, the same for every candidate."""
    desc = lb.descriptor(desc_train, feats)
    nov = lb.novelty_by_model(desc, feats["base_model"], train_models)
    rows, frozen = [], {}
    for target, fit in fits.items():
        guard = fit.get(PRIMARY, {}).get("model")
        ext = guard.extrapolated(feats) if isinstance(guard, mm.ExtrapolationGuard) else np.zeros(len(feats), bool)
        for cand, f in fit.items():
            rec = _pickle(f["model"], f"mode_a_{target}_{cand}")
            frozen[f"{target}/{cand}"] = {**rec, "params": f["params"], "chosen": f["chosen"], "score": f["score"],
                                          "qcf": f["qcf"], **({"qcf_physics": f["qcf_physics"], "macs_range": list(f["macs_range"])}
                                                              if cand == PRIMARY and "qcf_physics" in f else {})}
            pred = np.asarray(f["model"].predict(feats), float)
            q = np.where(ext, f["qcf_physics"], f["qcf"]) if cand == PRIMARY and "qcf_physics" in f else np.full(len(feats), f["qcf"])
            for i, r in enumerate(feats.itertuples()):
                n = nov[r.base_model]
                rows.append({"config_key": r.config_key, "model": r.base_model, "imgsz": int(r.imgsz), "cpu_mhz": int(r.cpu_mhz),
                             "candidate": cand, "role": "primary" if cand == PRIMARY else "secondary",
                             "chosen": f["chosen"], "target": target, "pred": float(pred[i]),
                             "lo90": float(pred[i] * np.exp(-q[i])), "hi90": float(pred[i] * np.exp(q[i])),
                             "lo90_r3": float(pred[i] * np.exp(f["q5"])), "hi90_r3": float(pred[i] * np.exp(f["q95"])),
                             "novelty": n, "threshold": threshold, "flagged": bool(n > threshold),
                             "seen_family": bool(seen[r.base_model]), "model_sha256": rec["sha256"],
                             "static_csv_sha256": shas[(r.base_model, int(r.imgsz))], "extrapolated": bool(ext[i])})
    return pd.DataFrame(rows, columns=PRED_COLS), frozen


# ------------------------------------------------------------------ the mission side

def predict_per_image(ctx: lockbox4.Ctx, keys, cpu_mhz, rig: str = "nov2026") -> tuple:
    """`lockbox4.predict_per_image` for AUTO_R6 selections: a (model, imgsz) outside the training MACs range (the guard's
    `extrapolated`) has the band of M4Physics (`qcf_physics` of the selection) and is flagged, like a novelty-flagged model."""
    out, feats = lockbox4.predict_per_image(ctx, keys, cpu_mhz, rig)
    for i, r in enumerate(feats.itertuples()):
        sel = ctx.seen if r.base_model in ctx.train_models else ctx.new
        row = feats.iloc[[i]]
        ext = {t: isinstance(sel[t]["model"], mm.ExtrapolationGuard) and bool(sel[t]["model"].extrapolated(row)[0])
               for t in MISSION_TARGETS}
        if not any(ext.values()):
            continue
        k = lockbox4.row_key(r)
        pi = out[k]
        qe = sel["energy_mJ"]["qcf_physics"] if ext["energy_mJ"] else sel["energy_mJ"]["qcf"]
        qt = sel["latency_ms"]["qcf_physics"] if ext["latency_ms"] else sel["latency_ms"]["qcf"]
        out[k] = dataclasses.replace(pi, e_lo_mJ=float(pi.e_mJ * np.exp(-qe)), e_hi_mJ=float(pi.e_mJ * np.exp(qe)),
                                     t_lo_ms=float(pi.t_ms * np.exp(-qt)), t_hi_ms=float(pi.t_ms * np.exp(qt)), flagged=True)
    return out, feats


def predict_mission(profile: dict, ctx: lockbox4.Ctx, load_model: mission.LoadModel, swap_model: mission.LoadModel,
                    idle_model: mission.IdleModel, idle: pd.DataFrame, offsets: dict | None = None,
                    share: dict | None = None, per_image_override: dict | None = None, train_precisions=None, lm=None, tier_ctx=None) -> dict:
    """mission.compose of `profile` (analytics format; `repeat` items are expanded; kinds idle, cold_start / load, swap, infer)
    with per-image predictions from `ctx`, the cold-start and swap models, the idle-decay model and the frozen idle table. Adds
    profile (the expanded one), per_image, board_J and harness_share to the result (as `lockbox4.predict_mission`). `per_image_override` ({(model, imgsz): PerImage}, the R7
    calibrated tier) replaces the blind per-image prediction of those keys. A model phase whose precision is not in
    `train_precisions` (default: the bundle's FIXED precision, fp32) is refused, not priced: Ruling 34, `tiers.precision_refusal`,
    timed or not (complete is False and the phase record carries the reason). `lm` and `tier_ctx` as `lockbox4.predict_mission`:
    generate phases are priced from the LM model when `tiers` calls them calibrated, else refused."""
    prof = {**profile, "phases": mission.expand_repeats(profile["phases"])}
    mission.validate_profile(prof)
    lockbox4.check_offsets(prof, offsets)
    refuse = tiers.refused_phases(prof["phases"], {FIXED["precision"]} if train_precisions is None else train_precisions, tier_ctx)
    live = [p for i, p in enumerate(prof["phases"]) if i not in refuse]
    keys = sorted({mission.phase_key(p) for p in live if p["kind"] in mission.MODEL_KINDS})
    pimg, feats = predict_per_image(ctx, keys, prof["cpu_mhz"], prof["rig"]) if keys else ({}, pd.DataFrame())
    unused = sorted(k for k in (per_image_override or {}) if k not in pimg)
    if unused:      # e.g. a calibrated fp32 entry for a phase that runs fp16: its key is (model, imgsz, quant)
        warnings.warn(f"per_image_override keys not used by this profile (phase keys: {sorted(pimg)}): {unused}", stacklevel=2)
    pimg = {**pimg, **{k: v for k, v in (per_image_override or {}).items() if k in pimg}}   # R7 calibrated entries replace blind ones
    params = {mission.feature_key(r): (float(r.params), float(r.weight_bytes)) for r in feats.itertuples()}

    phase_tiers = None
    if tier_ctx is not None:        # every quote says its tier (R7 final-review item 4); threads / batch refusals join `refuse`
        phase_tiers, refuse = tiers.tier_records(refuse, tiers.quote_tiers(prof["phases"], pimg, feats, tier_ctx, refuse))
    lm_flags = []
    if tier_ctx is not None:        # S8: calibrated generate phases get both rates from one source
        phases, lm_flags = tiers.with_lm_rates(prof["phases"], tier_ctx, refuse)
        prof = {**prof, "phases": phases}

    def models(kinds, mdl):    # the phase's precision (R7; fp32 unless the phase says otherwise) sets the weight bytes
        return {k: mdl.predict(k[0], k[1], k[2] if len(k) > 2 else "fp32", prof["cpu_mhz"], params=params[k][0],
                               weight_bytes=params[k][1] if len(k) > 2 else None)
                for k in sorted({mission.phase_key(p) for p in live if p["kind"] in kinds})}
    import peripheral                      # lazy: peripheral imports lockbox4 / lockbox5 in its function bodies
    res = mission.compose(prof, pimg, models(mission.LOAD_KINDS, load_model), lockbox4.idle_for(idle, prof, offsets),
                          offsets if prof["fan_mode"] != "full" else None, swaps=models(("swap",), swap_model),
                          idle_model=idle_model, lm=lm, refuse=refuse, wifi_idle_W=peripheral.r6_idle_full_W(idle, prof["cpu_mhz"]))
    res["flags"] += lm_flags
    if phase_tiers is not None:
        res["tiers"] = tiers.tiers_result(phase_tiers)
    sh = (share or {}).get(prof["rig"])
    res.update({"profile": prof, "per_image": pimg, "harness_share": sh,
                "board_J": mission.board(res["E_J"], sh) if sh is not None else None})
    return res


def load_profile_file(name: str, clocks: dict | None = None) -> tuple:
    """(analytics profile of host/missions/<name>.json at its holdout clock with swap phases, its sha256)."""
    p = MISSION_DIR / f"{name}.json"
    if not p.is_file():
        raise lb.LockboxError(f"mission profile {p} is missing")
    clocks = mission_clocks() if clocks is None else clocks
    if name not in clocks:
        raise lb.LockboxError(f"no clock for mission {name!r}: {clocks}")
    return (mission.expand_profile(json.loads(p.read_text()), clocks[name], MISSION_FIXED["fan_mode"], MISSION_FIXED["rig"], "swap"),
            runlog.file_hash(p))


# ------------------------------------------------------------------ training inputs of the composer models

def mission_cells(cat: pd.DataFrame, sources=mission.TRAIN_MISSION_SOURCES) -> pd.DataFrame:
    """The catalogue rows of mission cells of `sources` whose alignment.json passes (as `lockbox4.score_missions` requires)."""
    c = cat[cat["source"].isin(sources)]
    ok = [bool((data.read_json_opt(p, "alignment.json") or {}).get("pass")) for p in c["path"]]
    return c[ok].reset_index(drop=True)


def train_idle_table(cat: pd.DataFrame, der: pd.DataFrame, ok: set) -> pd.DataFrame:
    """`lockbox4.train_idle_table` over the R6 training cells (r6.TRAIN_SOURCES: lockbox 4 included)."""
    return lockbox4.train_idle_table(cat[cat["source"].isin(r6.TRAIN_SOURCES)].assign(source="v5"), der, ok)   # its filter is r5's


def cold_start_model(cat: pd.DataFrame, der: pd.DataFrame, table: pd.DataFrame | None = None) -> mission.LoadModel:
    """R5's cold-start load model (`lockbox4.train_load_rows`: every QC-primary hooks-off R5 training cell's load_weights and
    first:forward phases), parameter counts from the R6 table."""
    table = pd.read_csv(r6.TABLE) if table is None else table
    return mission.LoadModel.fit(lockbox4.train_load_rows(cat, r6._qc_primary(cat, der), table))


def fit_swap_idle(cat: pd.DataFrame, idle: pd.DataFrame, params: dict) -> tuple:
    """(swap model, idle model, mission cells used, swap rows, idle rows) fitted on every aligned mission and v6 cell."""
    mc = mission_cells(cat)
    sw, ir = mission.swap_rows(mc, params), mission.idle_rows(mc, idle)
    if sw.empty or ir.empty:
        raise lb.LockboxError("the mission and v6 cells have no swap or no idle phases to fit the swap and idle models on")
    return mission.LoadModel.fit(mission.swap_training(sw)), mission.IdleModel.fit(ir), mc, sw, ir


def load_bundle(manifest: Path | None = None) -> dict:
    """The frozen R6 bundle of the manifest: ctx (AUTO_R6 selections), load_model, swap_model, idle_model, idle, offsets, share,
    man. LockboxError when it is not frozen."""
    mp = Path(manifest or MANIFEST)
    if not mp.is_file():
        raise lb.LockboxError(f"{mp} does not exist: run `uv run python lockbox5.py freeze` first (it needs the v6 training cells)")
    man = json.loads(mp.read_text())
    if "bundle" not in man:
        raise lb.LockboxError(f"{mp} has no mission bundle")
    b = lockbox4._load_pickle(man["bundle"])

    def pick(grp):
        out = {}
        for t in MISSION_TARGETS:
            rec = man[grp][f"{t}/{PRIMARY}"]
            out[t] = {"model": lockbox4._load_pickle(rec), "qcf": rec["qcf"], "qcf_physics": rec.get("qcf_physics", rec["qcf"])}
        return out
    ctx = lockbox4.Ctx(pick("seen_model"), pick("mode_a"), b["train_models"], b["desc_train"], man["threshold"], b["static_table"],
                       STATIC_DIRS)
    return {"ctx": ctx, "load_model": lockbox4._load_pickle(man["load_model"]), "swap_model": lockbox4._load_pickle(man["swap_model"]),
            "idle_model": lockbox4._load_pickle(man["idle_model"]), "idle": b["idle"], "offsets": b["offsets"],
            "share": b["harness_share"], "man": man}


# ------------------------------------------------------------------ freeze

def freeze(seed: int, n_jobs: int = 4) -> dict:
    if cells_exist():
        raise lb.LockboxError("lockbox-5 or mission-2 cells already exist: the predictions must be frozen and committed first")
    for p in (PRED, MISSION_PRED):
        if p.exists():
            raise lb.LockboxError(f"{p} exists: it is the committed record of the frozen predictions")
    cat = data.catalogue()
    if not (cat["source"] == "v6").any():
        raise lb.LockboxError("no v6 cell exists: the swap and idle models are fitted on the v6 training missions "
                              "(host/matrix_v6.py train); collect them first")
    t, desc_train, table_sha = r6.load_table("monsoon")
    _check_training(t, cat)
    train_models = sorted(set(t["base_model"]))
    seen = seen_family(train_models)
    runs = r6.latest_runs("mode-a-r6")
    if ("monsoon", "S-LOMO", "energy_mJ") not in runs:
        raise lb.LockboxError("no S-LOMO energy Mode A run of the current R6 table in runs.jsonl (the novelty threshold): "
                              "run `uv run python r6.py mode-a --split S-LOMO --target energy_mJ`")
    threshold = lb.threshold_from_slomo(pd.read_parquet(runs[("monsoon", "S-LOMO", "energy_mJ")]))
    feats, shas = feature_rows()
    clocks = mission_clocks()
    profiles, pshas = {}, {}
    for n in MISSIONS:
        profiles[n], pshas[n] = load_profile_file(n, clocks)
    # every fit: lockbox 5 (new-model, all targets) and the mission models (seen-model, energy and latency)
    desc_new = lb.descriptor(desc_train, feats)
    jobs = [(REGIME, tg, desc_new) for tg in r6.TARGETS] + [(SEEN_REGIME, tg, desc_train) for tg in MISSION_TARGETS]
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=n_jobs)(delayed(mode_a.fit_candidates)(t, tg, seed, d, rg, r4=True) for rg, tg, d in jobs)
    fits = {(rg, tg): r for (rg, tg, _), r in zip(jobs, res)}
    pred, frozen_a = predict_mode_a({tg: fits[(REGIME, tg)] for tg in r6.TARGETS}, feats, shas, desc_train, train_models,
                                    threshold, seen)
    frozen_seen, seen_sel = {}, {}
    for tg in MISSION_TARGETS:
        f = fits[(SEEN_REGIME, tg)][PRIMARY]
        frozen_seen[f"{tg}/{PRIMARY}"] = {**_pickle(f["model"], f"seen_{tg}_{PRIMARY}"), "params": f["params"], "chosen": f["chosen"],
                                          "score": f["score"], "qcf": f["qcf"], "qcf_physics": f["qcf_physics"],
                                          "macs_range": list(f["macs_range"])}
        seen_sel[tg] = {"model": f["model"], "qcf": f["qcf"], "qcf_physics": f["qcf_physics"]}
    new_sel = {tg: {k: fits[(REGIME, tg)][PRIMARY][k] for k in ("model", "qcf", "qcf_physics")} for tg in MISSION_TARGETS}
    der = derive.derive_all(cat, cache=True)
    ok = r6._qc_primary(cat, der)
    st = r6.static_features(cat)
    idle = train_idle_table(cat, der, ok)
    lm = cold_start_model(cat, der, t)
    sm, im, mc, sw, ir = fit_swap_idle(cat, idle, mission.table_params(t))
    qcf = pd.DataFrame({"cell_id": sorted(ok), "primary": True})
    offsets = deploy.fan_offsets(deploy.cell_table(cat, der, qcf))
    share = {}
    for rig in mission.RIGS:
        try:
            share[rig] = mission.harness_share(rig, t)
        except ValueError:
            pass
    ctx = lockbox4.Ctx(seen_sel, new_sel, train_models, desc_train, threshold, st, STATIC_DIRS)
    mrows = []
    for n, prof in profiles.items():
        mrows += lockbox4.mission_rows(n, predict_mission(prof, ctx, lm, sm, im, idle, offsets, share))
    mpred = pd.DataFrame(mrows, columns=lockbox4.MISSION_COLS)
    mpred["i"] = mpred["i"].astype("Int64")
    bundle = {"idle": idle, "offsets": offsets, "harness_share": share, "desc_train": desc_train, "train_models": train_models,
              "static_table": st}
    OUT.mkdir(parents=True, exist_ok=True)
    pred.to_csv(PRED, index=False)
    mpred.to_csv(MISSION_PRED, index=False)
    ext = pred.drop_duplicates("model").set_index("model")["extrapolated"].astype(bool).to_dict()
    man = {"seed": seed, "frozen_at_ns": time.time_ns(), "regime": REGIME, "seen_regime": SEEN_REGIME, "primary": PRIMARY,
           "configs": [f"{m}:{s}@{mhz}" for m, s, mhz in CONFIGS], "similar_to": SIMILAR, "fixed": FIXED,
           "seen_family": seen, "extrapolated": ext,
           "interval": "base-model conformal (lo90, hi90; M4Physics's half-width on an extrapolated row); R3-style fold quantiles "
                       "kept as lo90_r3, hi90_r3",
           "predictions_csv": PRED.name, "predictions_sha256": runlog.file_hash(PRED),
           "mission_predictions_csv": MISSION_PRED.name, "mission_predictions_sha256": runlog.file_hash(MISSION_PRED),
           "mode_a": frozen_a, "seen_model": frozen_seen, "load_model": _pickle(lm, "load_model"),
           "swap_model": {**_pickle(sm, "swap_model"), "n_rows": len(sw), "n_cells": int(sw["cell_id"].nunique()),
                          "models": sorted(set(sw["base_model"])), "q_log": sm.q},
           "idle_model": {**_pickle(im, "idle_model"), "n_phases": int(ir.groupby(["cell_id", "label"]).ngroups),
                          "n_cells": int(ir["cell_id"].nunique())},
           "idle_model_params": im.describe(), "swap_training_cells": sorted(mc["cell_id"]),
           "bundle": _pickle(bundle, "bundle"), "static_csv_sha256": {f"{m}:{s}": h for (m, s), h in shas.items()},
           "static_flops_sha256": runlog.file_hash(static.FLOPS_CSV), "threshold": threshold,
           "missions": {n: {"path": f"host/missions/{n}.json", "sha256": h, "cpu_mhz": clocks[n]} for n, h in pshas.items()},
           "mission_fixed": MISSION_FIXED, "mission_clocks": clocks,
           "training": {"table": str(r6.TABLE.relative_to(settings.HERE)), "table_sha256": table_sha,
                        "table_file_sha256": runlog.file_hash(r6.TABLE), "n_configs": len(t), "base_models": train_models},
           "code": checks.code_pin()}
    MANIFEST.write_text(json.dumps(man, indent=2, sort_keys=True, default=str) + "\n")
    runlog.append({"command": "lockbox5-freeze", "seed": seed, "predictions_sha256": man["predictions_sha256"],
                   "mission_predictions_sha256": man["mission_predictions_sha256"],
                   "manifest_sha256": runlog.file_hash(MANIFEST), "n_rows": len(pred), "n_mission_rows": len(mpred),
                   "idle_model": im.describe(),
                   "auto_chosen": {k: v["chosen"] for k, v in frozen_a.items() if k.endswith(f"/{PRIMARY}")}})
    return {"pred": pred, "mission": mpred, "manifest": man}


# ------------------------------------------------------------------ scoring

def seen_unseen_table(sa: pd.DataFrame, candidate: str = PRIMARY) -> pd.DataFrame:
    """`lockbox4.seen_unseen_table` of `candidate` (rows seen / unseen family), plus an `extrapolated` row group (the guard's
    configurations, reported only: no gate reads it). `sa` has seen_family and extrapolated."""
    a = sa[sa["candidate"] == candidate].assign(candidate=mode_a.AUTO)
    t = lockbox4.seen_unseen_table(a)
    ex = a[a["extrapolated"].astype(bool)]
    if len(ex):
        e = lockbox4.seen_unseen_table(ex.assign(seen_family=False))
        t = pd.concat([t, e[e["group"] == "unseen"].assign(group="extrapolated")], ignore_index=True)
    return t


def score(seed: int, allow_code_change: bool = False) -> dict:
    if REPORT.exists():
        raise lb.LockboxError(f"{REPORT} exists: lockbox 5 is scored once")
    man = json.loads(MANIFEST.read_text())
    for p, k in ((PRED, "predictions_sha256"), (MISSION_PRED, "mission_predictions_sha256")):
        if runlog.file_hash(p) != man[k]:
            raise lb.LockboxError(f"{p} changed since the freeze")
    for n, rec in man["missions"].items():
        if runlog.file_hash(settings.HERE.parent / rec["path"]) != rec["sha256"]:
            raise lb.LockboxError(f"mission profile {rec['path']} changed since the freeze")
    for rec in _records(man):
        lockbox4._check_sha(rec)               # the models are not used here, only their identity
    code = checks.check_code(man["code"], allow_code_change)
    exploratory = bool(code["changed_files"]) or code["relation"] == "not an ancestor of HEAD"
    cat = data.catalogue()
    cat_l, cat_m = cat[cat["source"] == SOURCE], cat[cat["source"] == MISSION_SOURCE]
    for c, s in ((cat_l, SOURCE), (cat_m, MISSION_SOURCE)):
        if c.empty:
            raise lb.LockboxError(f"no {s} cells under {settings.data_root() / s / 'cells'}")
    early = [r["cell_id"] for _, r in pd.concat([cat_l, cat_m]).iterrows()
             if int(data.read_meta(r["path"])["t0_real_ns"]) <= int(man["frozen_at_ns"])]
    if early:
        raise lb.LockboxError(f"lockbox-5 or mission-2 cells started before the freeze: {early[:3]}")
    der = derive.derive_all(cat, cache=True)
    pred = pd.read_csv(PRED)
    qc_l = qcm.run_qc(cat_l, der)
    truth = ls.truth_table(cat_l, der, qc_l)
    sa = ls.score_mode_a(pred, truth)
    one = pred.drop_duplicates("model").set_index("model")
    sa["seen_family"] = sa["model"].map(one["seen_family"]).astype(bool)
    sa["extrapolated"] = sa["model"].map(one["extrapolated"]).astype(bool)
    summ = lb2.summarise(sa)
    su = seen_unseen_table(sa)
    qc_train = pd.DataFrame({"cell_id": sorted(r6._qc_primary(cat, der)), "primary": True})
    cat_t = cat[~cat["source"].isin(data.HOLDOUT_SOURCES)]
    idle = deploy.idle_table(cat_t, der, qc_train)
    calc = ls.calculator_posthoc_gap(cat_l, der, qc_l, pred, idle, deploy.cell_table(cat_t, der, qc_train))
    mcells, mphases, msum, excluded = lockbox4.score_missions(cat_m, pd.read_csv(MISSION_PRED))
    kinds = lockbox4.kind_table(mphases)
    OUT.mkdir(parents=True, exist_ok=True)
    sa.to_csv(OUT / "lockbox5_mode_a.csv", index=False)
    summ.to_csv(OUT / SCORE_FILES["mode_a_summary"], index=False)
    su.to_csv(OUT / SCORE_FILES["seen_unseen"], index=False)
    calc.to_csv(OUT / "lockbox5_calc.csv", index=False)
    mcells.to_csv(OUT / "mission2_scores.csv", index=False)
    mphases.to_csv(OUT / "mission2_phase_scores.csv", index=False)
    msum.to_csv(OUT / SCORE_FILES["mission_summary"], index=False)
    kinds.to_csv(OUT / "mission2_kind_scores.csv", index=False)
    label = ("EXPLORATORY: the scoring code changed since the freeze (" + ", ".join(code["changed_files"]) + ")"
             if exploratory else "confirmatory: frozen models, frozen predictions, unchanged code")
    REPORT.write_text(render(truth, sa, summ, su, calc, mcells, mphases, msum, kinds, excluded, man, label))
    runlog.append({"command": "lockbox5-score", "seed": seed, "label": label, "n_cells": len(cat_l), "n_mission_cells": len(cat_m),
                   "n_mission_scored": len(mcells), "n_primary": int(qc_l["primary"].sum())})
    return {"summary": summ, "seen_unseen": su, "calc": calc, "mission": mcells, "mission_summary": msum, "kinds": kinds,
            "label": label, "sa": sa}


def render(truth, sa, summ, su, calc, mcells, mphases, msum, kinds, excluded, man, label) -> str:
    md = lb2._md
    seen, ext = man["seen_family"], man["extrapolated"]
    p = sa[sa["candidate"] == PRIMARY]
    auto = sa[sa["candidate"] == mode_a.AUTO].set_index(["model", "target"])["ape"]
    x = p[p["extrapolated"].astype(bool)].assign(
        auto_ape=lambda d: [auto.get((m, t), np.nan) for m, t in zip(d["model"], d["target"])])
    L = [f"# Lockbox 5 and mission holdout 2 (R6), scored once\n\n**{label}.** Predictions frozen at "
         f"{time.strftime('%Y-%m-%d %H:%M:%S %Z', time.localtime(man['frozen_at_ns'] / 1e9))} "
         f"(`lockbox5_predictions.csv` sha256 `{man['predictions_sha256'][:16]}`, `mission2_predictions.csv` sha256 "
         f"`{man['mission_predictions_sha256'][:16]}`), before any lockbox-5 or mission-2 cell. Predictor of record: {PRIMARY}. "
         "Configurations: "
         + ", ".join(f"{c} ({'seen' if seen[c.split(':')[0]] else 'unseen'} family{', extrapolated' if ext.get(c.split(':')[0]) else ''}, "
                     f"similar to {man['similar_to'][c.split(':')[0]]})" for c in man["configs"])
         + "; hooks off, 4 threads, fp32. Interval of record: base-model conformal (`inside_90`). Percent columns are percent.\n",
         "## Truth\n", md(truth.drop(columns=["cell_ids"], errors="ignore")),
         f"## Mode A, every candidate ({PRIMARY} is the primary)\n", md(summ, pct=("mdape", "mape", "maxape", "inside_90")),
         f"## Mode A per configuration ({PRIMARY})\n",
         md(p[["model", "seen_family", "extrapolated", "imgsz", "target", "pred", "lo90", "hi90", "truth", "ape", "inside", "novelty",
               "flagged"]], pct=("ape",)),
         f"## {PRIMARY}, seen and unseen families, and the extrapolated configurations\n", md(su, pct=("mdape", "maxape", "inside_90")),
         "## Extrapolated rows (outside the training MACs range): the guard's M4Physics against AUTO\n",
         md(x[["model", "target", "pred", "truth", "ape", "auto_ape", "inside"]], pct=("ape", "auto_ape")),
         "## Deployment calculator (serve phase, predicted duration)\n",
         md(calc[["cell_id", "measured_J", "predicted_J_oh0", "ape_oh0", "predicted_J_est", "ape_est"]] if len(calc) else calc,
            pct=("ape_oh0", "ape_est")),
         "## Missions: total energy per cell\n", md(mcells.drop(columns=["flags"], errors="ignore"), pct=("ape", "rel_half_width")),
         "## Missions: summary by profile (half-width and error relative to the energy; G4 is hw_over_err)\n",
         md(msum, pct=("mdape", "maxape", "coverage", "median_half_width", "median_abs_error")),
         "## Missions: error by phase kind (idle, swap, infer)\n", md(kinds, pct=("median_ape",))]
    if excluded:
        L += ["## Mission cells not scored\n", "\n".join(f"- {c}: {w}" for c, w in excluded) + "\n"]
    return "\n".join(L)


# ------------------------------------------------------------------ battery-ready gates

def gates(frames: dict, candidate: str = PRIMARY) -> list:
    """Gates G0-G6 of docs/battery-ready.md (`lockbox4.gates`: same thresholds) with `candidate` as the predictor of record, from
    the frames {"mode_a_summary", "seen_unseen", "mission_summary"} of `score`. G5 reads the unseen-family group; when lockbox 5
    has none (every model has a family in training) the gate is reported as not applicable (passed None) rather than failed for a
    missing row. Returns [{gate, criterion, value, passed, detail}]."""
    f = dict(frames)
    ms = f.get("mode_a_summary")
    if ms is not None and len(ms):
        f["mode_a_summary"] = ms[ms["candidate"] == candidate].assign(candidate=mode_a.AUTO)
    rows = lockbox4.gates(f)
    for r in rows:
        r["criterion"] = r["criterion"].replace("lockbox-4 AUTO", f"lockbox-5 {candidate}").replace("family AUTO", f"family {candidate}")
    su = f.get("seen_unseen")
    if su is not None and len(su) and not (su["group"] == "unseen").any():
        g5 = next(r for r in rows if r["gate"] == "G5")
        g5.update({"value": "n/a: no unseen-family model in lockbox 5", "passed": None})
    return rows


def read_score_frames(out_dir=None) -> dict:
    """The score CSVs of `out_dir` (default reports/r6); FileNotFoundError naming the missing ones."""
    d = Path(out_dir or OUT)
    miss = [n for n in SCORE_FILES.values() if not (d / n).is_file()]
    if miss:
        raise FileNotFoundError(f"missing score file(s) in {d}: {', '.join(miss)} (run `lockbox5.py score` first)")
    return {k: pd.read_csv(d / n) for k, n in SCORE_FILES.items()}


# ------------------------------------------------------------------ command line

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("freeze")
    p.add_argument("--n-jobs", type=int, default=4)
    p = sub.add_parser("score")
    p.add_argument("--allow-code-change", action="store_true")
    a = ap.parse_args(argv)
    seed = settings.seed()
    try:
        if a.cmd == "freeze":
            out = freeze(seed, a.n_jobs)
            p = out["pred"]
            print(p[p["role"] == "primary"][["model", "seen_family", "extrapolated", "imgsz", "cpu_mhz", "target", "chosen", "pred",
                                             "lo90", "hi90", "flagged"]].to_string(index=False))
            m = out["mission"]
            print(m[m["label"] == lockbox4.TOTAL][["profile", "E_J", "lo_J", "hi_J", "Wh", "board_J", "flags"]].to_string(index=False))
            print(f"frozen -> {PRED}, {MISSION_PRED}; commit reports/r6/ and tag r6-frozen before measuring lockbox 5 and the missions")
        else:
            out = score(seed, a.allow_code_change)
            print(out["label"])
            s = out["summary"]
            print(s[s["candidate"].isin([PRIMARY, "AUTO", "M1Ridge", "M4Physics", "M5Pooled"])].to_string(index=False))
            print(out["seen_unseen"].to_string(index=False))
            print(out["mission_summary"].to_string(index=False))
            print(out["kinds"].to_string(index=False))
    except lb.LockboxError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
