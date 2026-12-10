"""Lockbox 4 and the mission holdout (R5): predictions frozen and committed before any lockbox-4 or mission cell is measured,
then scored once. Pre-registered in host/matrix_v5.py, host/missions/P{1,2,3}.json and analytics/PROTOCOL.md (R5).

Lockbox 4: six never-collected torchvision models, 224 px, hooks off, 4 threads, fp32, batch 1, at the clocks of CONFIGS.
Three belong to a family the R5 training data holds (shufv2x15, regnety800, vitl32), three to a family it does not
(densenet121, googlenet, squeezenet11); `seen_family` is computed from the R5 training base models at freeze time and
checked against that pre-registration. Missions: P1-P3 at 2400 MHz, fan full, nov2026, every model in training.

`freeze` refuses once any lockbox-4 or mission cell exists or a predictions file exists. It fits on the R5 table only
(`r5.load_table`, Monsoon label). Lockbox 4: every Mode A candidate, M5Pooled included, and AUTO in the new-model regime
(`mode_a.fit_candidates(..., r4=True)`); the interval of record is the base-model conformal one (`lo90`, `hi90`).
Missions: per-image energy and latency of each (model, imgsz) from AUTO fitted in the seen-model regime (the models are in
training), the load-phase model (`mission.LoadModel`) fitted on every QC-primary hooks-off R5 training cell, the idle table
of the R5 training cells, then `mission.compose` per profile. All models are pickled under derived/models/lockbox4_r5/.
It writes reports/r5/lockbox4_predictions.csv, mission_predictions.csv and lockbox4_frozen.json. Commit reports/r5/ and
tag `r5-frozen` before measuring.

`score` refuses when reports/r5/lockbox4.md exists (scored once), when a pinned hash differs, or when a cell started before
the freeze. A code change is refused unless `allow_code_change`, which labels the result exploratory. It fits nothing.
Lockbox 4 is scored like lockbox 3 (no Mode L) with a seen / unseen split; a mission cell (alignment.json pass) is scored
on the energy of the trace samples labelled `mission:*`, in total and per phase label.

`gates` evaluates the battery-ready gates (docs/battery-ready.md) from the score files; `cli.py battery-ready` prints them.
`predict_mission` is `cli.py mission-predict`: a profile through the frozen bundle.

  uv run python lockbox4.py freeze [--n-jobs 4]
  uv run python lockbox4.py score [--allow-code-change]
"""
import argparse
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import data
import deploy
import derive
import evaluate as ev
import lockbox as lb
import lockbox2 as lb2
import lockbox_checks as checks
import lockbox_score as ls
import mission
import mode_a
import tiers
import mode_a_models as mm
import qc as qcm
import r5
import runlog
import settings
import static
import tables

SOURCE = "lockbox4"
MISSION_SOURCE = "mission"
CONFIGS = [("shufv2x15", 224, 2000), ("regnety800", 224, 1500), ("vitl32", 224, 2400),
           ("densenet121", 224, 2400), ("googlenet", 224, 2000), ("squeezenet11", 224, 1500)]
# pre-registered (host/matrix_v5.py, PROTOCOL.md R5): does the R5 training data hold a model of the same family
SEEN_FAMILY_PREREG = {"shufv2x15": True, "regnety800": True, "vitl32": True,
                      "densenet121": False, "googlenet": False, "squeezenet11": False}
SIMILAR = {"shufv2x15": "shufv2 / shufv2x05", "regnety800": "regnetx400", "vitl32": "vitb16 / vitb32",
           "densenet121": "none (new family)", "googlenet": "none (new family)", "squeezenet11": "none (new family)"}
FIXED = {"precision": "fp32", "batch": 1, "threads": 4, "layer_hooks": "off"}
MISSIONS = ("P1", "P2", "P3")
MISSION_DIR = settings.HERE.parent / "host" / "missions"
MISSION_FIXED = {"rig": "nov2026", "cpu_mhz": 2400, "fan_mode": "full"}
REGIME, SEEN_REGIME = "new-model", "seen-model"
MISSION_TARGETS = ("energy_mJ", "latency_ms")
OUT = settings.HERE / "reports" / "r5"
PRED = OUT / "lockbox4_predictions.csv"
MISSION_PRED = OUT / "mission_predictions.csv"
MANIFEST = OUT / "lockbox4_frozen.json"
REPORT = OUT / "lockbox4.md"
STATIC_DIR = settings.HERE / "lockbox4_static"
STATIC_DIRS = (STATIC_DIR, *(settings.HERE / d for d in reversed(r5.STATIC_DIRS)), settings.HERE / "lockbox_static",
               settings.HERE / "static_v3")
PRED_COLS = ["config_key", "model", "imgsz", "cpu_mhz", "candidate", "role", "chosen", "target", "pred", "lo90", "hi90",
             "lo90_r3", "hi90_r3", "novelty", "threshold", "flagged", "seen_family", "model_sha256", "static_csv_sha256"]
MISSION_COLS = ["profile", "i", "label", "kind", "model", "imgsz", "E_J", "lo_J", "hi_J", "duration_s", "Wh", "board_J", "flags"]
TOTAL = "TOTAL"
MISSION_LABEL = "mission:"

# gates (docs/battery-ready.md)
G1_MDAPE, G2_MAXAPE, G3_MDAPE, G4_COVERAGE, G4_RATIO, G5_MDAPE = 0.08, 0.20, 0.10, 0.80, 1.5, 0.25


def cells_exist(sources=(SOURCE, MISSION_SOURCE)) -> bool:
    for s in sources:
        d = settings.data_root() / s / "cells"
        if d.is_dir() and any(p.is_dir() for p in d.iterdir()):
            return True
    return False


# ------------------------------------------------------------------ families

def seen_family(train_models, configs=CONFIGS) -> dict:
    """{model: bool}: does a base model of the same architecture family (`mode_a_models.family_of`) belong to `train_models`?
    LockboxError when a lockbox model is itself in training, or when a label differs from SEEN_FAMILY_PREREG."""
    tm = set(train_models)
    leaked = sorted(m for m, _, _ in configs if m in tm)
    if leaked:
        raise lb.LockboxError(f"lockbox-4 models in the training table: {leaked}")
    fams = {mm.family_of(m) for m in tm}
    out = {m: mm.family_of(m) in fams for m, _, _ in configs}
    bad = {m: v for m, v in out.items() if SEEN_FAMILY_PREREG.get(m) != v}
    if bad:
        raise lb.LockboxError(f"family labels differ from the pre-registration (host/matrix_v5.py): {bad}; the training "
                              f"table holds {sorted(tm)}")
    return out


# ------------------------------------------------------------------ feature rows

def _static_features(model: str, imgsz: int, table, dirs) -> tuple:
    """(static feature dict, static CSV sha256 or None): the training static table first (a cell's own layer table, as the
    fit saw it), else the first directory of `dirs` holding <model>_<imgsz>.csv."""
    key = (model, int(imgsz))
    if table is not None and len(table) and key in table.index:
        return table.loc[key].drop(labels=["cell_id"], errors="ignore").to_dict(), None
    for d in dirs:
        p = checks.static_csv_path(d, model, imgsz)
        if p.is_file():
            return static.features_from_layer_table(pd.read_csv(p)), runlog.file_hash(p)
    raise lb.LockboxError(f"static features file {checks.static_csv_path('<dir>', model, imgsz).name} is missing: not in the "
                          f"training static table and not in {[str(d) for d in dirs]} (tools/static_features.py writes it)")


QUANT_OF = {"fp32": "fp32", "fp16": "fp16", "int8": "int8-static"}   # a request's precision -> the row's `quant`


def build_rows(configs, table=None, dirs=(), rig: str = "nov2026", precision: dict | None = None) -> tuple:
    """(Mode A feature rows of `configs` [(model, imgsz, cpu_mhz)], {(model, imgsz): static CSV sha256 or None}).
    `precision` {(model, imgsz): fp32 | int8 | fp16} (R7; default fp32 for every key, FIXED unchanged) sets the row's
    precision and quant, and, off fp32, its weight_bytes (`static.weight_bytes`: the static features are the fp32 graph's,
    4 x params). A bare `int8` means int8-static (every Conv2d and Linear); int8-dynamic is reachable only through the
    `tables.mode_a_table(precision_bytes=True)` path (rows whose `quant` says so). n_quantized_modules is the count
    `static.n_quantized_modules` derives from the fp32 layer data (0 for fp32 and fp16). Threads, batch and hooks stay FIXED."""
    rows, shas = [], {}
    precision = precision or {}
    for model, imgsz, mhz in configs:
        feat, shas[(model, int(imgsz))] = _static_features(model, imgsz, table, dirs)
        prec = precision.get((model, int(imgsz)), FIXED["precision"])
        if prec not in QUANT_OF:
            raise lb.LockboxError(f"precision must be one of {tuple(QUANT_OF)}, got {prec!r} for {(model, imgsz)}")
        quant = QUANT_OF[prec]
        if prec != "fp32":
            feat = {**feat, "weight_bytes": static.weight_bytes(feat["params"], prec, static.quantized_mac_share(feat, quant))}
        rows.append({"base_model": model, "variant": model, "imgsz": int(imgsz), "cpu_mhz": int(mhz), "quant": quant,
                     "n_quantized_modules": static.n_quantized_modules(feat, quant), "rig": rig, **FIXED, **feat, "precision": prec})
    st = static.add_flops(pd.DataFrame(rows).set_index(["base_model", "imgsz"])).reset_index()
    t = tables.add_derived_columns(st)
    t.insert(0, "config_key", [tables.config_key(r) for _, r in t.iterrows()])
    return t, shas


def feature_rows() -> tuple:
    """(feature rows of the lockbox-4 configurations, {(model, imgsz): static CSV sha256}); static CSVs of lockbox4_static."""
    return build_rows(CONFIGS, None, (STATIC_DIR,))


# ------------------------------------------------------------------ pickles

def _pickle(obj, name: str) -> dict:
    d = settings.derived_dir() / "models" / "lockbox4_r5"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{name}.pkl"
    p.write_bytes(pickle.dumps(obj))
    return {"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}


def _load_pickle(rec: dict):
    p = Path(rec["path"])
    if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != rec["sha256"]:
        raise lb.LockboxError(f"frozen model {p} is missing or changed since the freeze")
    return pickle.loads(p.read_bytes())


def _check_sha(rec: dict) -> None:
    p = Path(rec["path"])
    if not p.is_file() or runlog.file_hash(p) != rec["sha256"]:
        raise lb.LockboxError(f"frozen model {p} is missing or changed since the freeze")


def _records(man: dict) -> list:
    out = [r for k in ("mode_a", "seen_model") for r in man.get(k, {}).values()]
    return out + [man[k] for k in ("load_model", "bundle") if k in man]


# ------------------------------------------------------------------ lockbox-4 predictions

def predict_mode_a(fits: dict, feats, shas, desc_train, train_models, threshold, seen: dict) -> tuple:
    """(prediction rows, {target/candidate: pickle record}) of every candidate fitted in the new-model regime;
    `fits` {target: mode_a.fit_candidates result}."""
    desc = lb.descriptor(desc_train, feats)
    nov = lb.novelty_by_model(desc, feats["base_model"], train_models)
    rows, frozen = [], {}
    for target, fit in fits.items():
        for cand, f in fit.items():
            rec = _pickle(f["model"], f"mode_a_{target}_{cand}")
            frozen[f"{target}/{cand}"] = {**rec, "params": f["params"], "chosen": f["chosen"], "score": f["score"],
                                          "qcf": f["qcf"]}
            pred = np.asarray(f["model"].predict(feats), float)
            for i, r in enumerate(feats.itertuples()):
                n = nov[r.base_model]
                rows.append({"config_key": r.config_key, "model": r.base_model, "imgsz": int(r.imgsz), "cpu_mhz": int(r.cpu_mhz),
                             "candidate": cand, "role": "primary" if cand == mode_a.AUTO else "secondary",
                             "chosen": f["chosen"], "target": target, "pred": float(pred[i]),
                             "lo90": float(pred[i] * np.exp(-f["qcf"])), "hi90": float(pred[i] * np.exp(f["qcf"])),
                             "lo90_r3": float(pred[i] * np.exp(f["q5"])), "hi90_r3": float(pred[i] * np.exp(f["q95"])),
                             "novelty": n, "threshold": threshold, "flagged": bool(n > threshold),
                             "seen_family": bool(seen[r.base_model]), "model_sha256": rec["sha256"],
                             "static_csv_sha256": shas[(r.base_model, int(r.imgsz))]})
    return pd.DataFrame(rows, columns=PRED_COLS), frozen


# ------------------------------------------------------------------ the mission side

class Ctx:
    """What a per-image prediction needs: the AUTO models of both regimes (`seen`, `new`: {target: {"model", "qcf"}}), the
    training base models and their descriptor, the novelty threshold, the training static table and extra static dirs."""

    def __init__(self, seen: dict, new: dict, train_models, desc_train, threshold: float, static_table=None, dirs=STATIC_DIRS):
        self.seen, self.new, self.train_models = seen, new, sorted(set(train_models))
        self.desc_train, self.threshold, self.static_table, self.dirs = desc_train, float(threshold), static_table, tuple(dirs)


row_key = mission.feature_key       # (model, imgsz) at fp32, else (model, imgsz, precision): the key of `mission.phase_key`


def predict_per_image(ctx: Ctx, keys, cpu_mhz, rig: str = "nov2026") -> tuple:
    """({(model, imgsz): mission.PerImage}, feature rows) of `keys` at `cpu_mhz` (`ondemand` is read at 2400 MHz). A model in
    training uses the seen-model AUTO; any other the new-model AUTO and its novelty flag (flagged above the threshold).
    The band is the conformal half-width of the fit that predicts. A key is (model, imgsz) for fp32 or (model, imgsz,
    precision) (R7, `mission.phase_key`); the result and the feature rows are keyed the same way."""
    mhz = deploy.ONDEMAND_MHZ if str(cpu_mhz) == "ondemand" else int(float(cpu_mhz))
    keys = sorted(set((str(k[0]), int(k[1])) + ((str(k[2]),) if len(k) > 2 and str(k[2]) != "fp32" else ()) for k in keys))
    parts = []
    for prec in sorted({k[2] if len(k) > 2 else "fp32" for k in keys}):      # one build_rows per precision
        sub = [k for k in keys if (k[2] if len(k) > 2 else "fp32") == prec]
        parts.append(build_rows([(k[0], k[1], mhz) for k in sub], ctx.static_table, ctx.dirs, rig,
                                {(k[0], k[1]): prec for k in sub})[0])
    feats = pd.concat(parts, ignore_index=True) if len(parts) > 1 else parts[0]
    nov = lb.novelty_by_model(lb.descriptor(ctx.desc_train, feats), feats["base_model"], ctx.train_models)
    pred = {t: {} for t in MISSION_TARGETS}
    for t in MISSION_TARGETS:
        for src, sel in (("seen", ctx.seen), ("new", ctx.new)):
            pred[t][src] = (np.asarray(sel[t]["model"].predict(feats), float), float(sel[t]["qcf"]))
    out = {}
    for i, r in enumerate(feats.itertuples()):
        s = "seen" if r.base_model in ctx.train_models else "new"
        (e, qe), (t_, qt) = pred["energy_mJ"][s], pred["latency_ms"][s]
        flagged = s == "new" and nov[r.base_model] > ctx.threshold
        out[row_key(r)] = mission.PerImage(
            float(e[i]), float(e[i] * np.exp(-qe)), float(e[i] * np.exp(qe)), float(t_[i]), float(t_[i] * np.exp(-qt)),
            float(t_[i] * np.exp(qt)), bool(flagged), float(nov[r.base_model]))
    return out, feats


def idle_band(row) -> mission.Idle:
    """Idle power with the band P +/- 1.645 iqr / 1.349 (as `mission.mission_validate`) from an idle-table row."""
    p = float(row["P_idle_W"])
    half = mission.Z90 * float(row["iqr_W"]) / mission.IQR_TO_SD
    return mission.Idle(p, p - half, p + half)


def idle_for(idle: pd.DataFrame, profile: dict, offsets: dict | None = None) -> mission.Idle:
    """The Idle of the profile's (rig, cpu_key, fan_mode). A fan with no idle row is the `full` row plus the fan's idle
    offset; LockboxError when neither exists."""
    ck, fan, rig = mission.cpu_key_of(profile["cpu_mhz"]), profile["fan_mode"], profile["rig"]
    m = idle[(idle["rig"] == rig) & (idle["cpu_key"] == ck)]
    r = m[m["fan_mode"] == fan]
    if len(r):
        return idle_band(r.iloc[0])
    f = m[m["fan_mode"] == "full"]
    if fan != "full" and len(f) and offsets and fan in offsets and np.isfinite(offsets[fan]["idle_W"]):
        b = idle_band(f.iloc[0])
        d = float(offsets[fan]["idle_W"])
        return mission.Idle(b.P_W + d, b.lo_W + d, b.hi_W + d)
    raise lb.LockboxError(f"no idle power for (rig, cpu_key, fan_mode) = ({rig!r}, {ck!r}, {fan!r}) in the frozen idle table")


def check_offsets(profile: dict, offsets) -> None:
    fan = profile["fan_mode"]
    if fan != "full" and not (offsets and fan in offsets and np.isfinite(offsets[fan]["idle_W"])
                              and np.isfinite(offsets[fan]["active_W"])):
        raise lb.LockboxError(f"no measured fan offsets for fan_mode {fan!r}; only `full` is supported without them")


def predict_mission(profile: dict, ctx: Ctx, load_model: mission.LoadModel, idle: pd.DataFrame, offsets: dict | None = None,
                    share: dict | None = None, train_precisions=None, lm=None, tier_ctx=None,
                    wifi_idle_W: float = float("nan")) -> dict:
    """mission.compose of `profile` (analytics format; `repeat` items are expanded) with per-image predictions from `ctx`, the
    load model and the frozen idle table. Adds profile (the expanded one), board_J and harness_share to the result. This idle
    table is R5's, so `wifi_idle_W` (the R6 fan-full idle the Wi-Fi delta needs, `mission.compose`) is NaN by default and the
    Wi-Fi flag says the delta is not computed. A model phase
    whose precision is not in `train_precisions` (default: the bundle's FIXED precision, fp32) is refused, not priced
    (Ruling 34: `tiers.precision_refusal`). `lm` (lm.LMModel) prices `generate` phases; with `tier_ctx` (`tiers.quote_context`) a
    generate phase is tiered first (Ruling 33, P4, S8): refused unless calibrated, and a timing record's rates fill it."""
    prof = {**profile, "phases": mission.expand_repeats(profile["phases"])}
    mission.validate_profile(prof)
    check_offsets(prof, offsets)
    refuse = tiers.refused_phases(prof["phases"], {FIXED["precision"]} if train_precisions is None else train_precisions, tier_ctx)
    live = [p for i, p in enumerate(prof["phases"]) if i not in refuse]
    keys = sorted({mission.phase_key(p) for p in live if p["kind"] in ("load", "infer")})
    pimg, feats = predict_per_image(ctx, keys, prof["cpu_mhz"], prof["rig"]) if keys else ({}, pd.DataFrame())
    params = {row_key(r): (float(r.params), float(r.weight_bytes)) for r in feats.itertuples()}
    phase_tiers = None
    if tier_ctx is not None:        # every quote says its tier (R7 final-review item 4); threads / batch refusals join `refuse`
        phase_tiers, refuse = tiers.tier_records(refuse, tiers.quote_tiers(prof["phases"], pimg, feats, tier_ctx, refuse))
    lm_flags = []
    if tier_ctx is not None:        # S8: calibrated generate phases get both rates from one source
        phases, lm_flags = tiers.with_lm_rates(prof["phases"], tier_ctx, refuse)
        prof = {**prof, "phases": phases}
    loads = {k: load_model.predict(k[0], k[1], k[2] if len(k) > 2 else "fp32", prof["cpu_mhz"], params=params[k][0],
                                   weight_bytes=params[k][1] if len(k) > 2 else None)
             for k in sorted({mission.phase_key(p) for p in live if p["kind"] == "load"})}
    res = mission.compose(prof, pimg, loads, idle_for(idle, prof, offsets), offsets if prof["fan_mode"] != "full" else None,
                          lm=lm, refuse=refuse, wifi_idle_W=wifi_idle_W)
    res["flags"] += lm_flags
    if phase_tiers is not None:
        res["tiers"] = tiers.tiers_result(phase_tiers)
    sh = (share or {}).get(prof["rig"])
    res.update({"profile": prof, "per_image": pimg, "harness_share": sh,
                "board_J": mission.board(res["E_J"], sh) if sh is not None else None})
    return res


def explain(res: dict, bat: dict | None = None, pk: dict | None = None, show_peaks: bool = False) -> str:
    """Text of a composed mission (`predict_mission`): per-phase table, per-image predictions, total with band, board energy,
    flags and, when `bat` (mission.battery) is given, the battery block (required capacity with its margin, the converter
    efficiency sensitivity, the assumptions). `show_peaks` adds the peak block of `pk` (mission.mission_peaks), or
    `peaks: no peak model` when `pk` is None."""
    ph = pd.DataFrame([{**{k: p[k] for k in ("i", "kind", "model", "E_J", "lo_J", "hi_J", "duration_s")},
                        "share_%": p["share_pct"]} for p in res["phases"]]).round(3)
    qt = res.get("tiers")          # R7: the support tier of each quoted phase (`tiers.tier_of`), absent for a quote made without a tier context
    key_tier: dict = {}
    for i, t in (qt or {}).items():
        p = res["profile"]["phases"][i]
        if p["kind"] in mission.MODEL_KINDS:
            key_tier.setdefault(mission.phase_key(p), t["tier"])
    if qt:
        ph["quote_tier"] = [(qt.get(p["i"]) or {}).get("tier", "") for p in res["phases"]]
    pi = pd.DataFrame([{"model": k[0], "imgsz": k[1], "precision": k[2] if len(k) > 2 else "fp32", "e_mJ": v.e_mJ, "e_lo": v.e_lo_mJ, "e_hi": v.e_hi_mJ, "t_ms": v.t_ms,
                        "novelty": v.novelty, "flagged": v.flagged, "tier": v.tier, **({"quote_tier": key_tier.get(k, "")} if qt else {})}
                       for k, v in sorted(res["per_image"].items())]).round(3)
    note = ["calibrated: measured latency on this Pi 5 unit x predicted power (exploratory until lockbox 6)"] \
        if len(pi) and (pi["tier"] == "calibrated").any() else []      # an idle-only mission has no per-image rows
    blocks: dict = {}
    for i, t in (qt or {}).items():
        blocks.setdefault((t["tier"], t["reason"], tuple(t["unchecked"])), []).append(i)
    tier_lines = ["tiers (support tier of each quoted phase, tiers.tier_of):"] + [
        f"  {tier}: {reason}" + (f" [unchecked: {', '.join(unch)}]" if unch else "") + f" (phases {', '.join(map(str, ix))})"
        for (tier, reason, unch), ix in blocks.items()] + [""] if blocks else []
    L = ["phases (J, 90 % band):", ph.to_string(index=False), "", "per image:", *note, pi.to_string(index=False), "", *tier_lines,
         f"total {res['E_J']:.2f} J ({res['Wh']:.4f} Wh), 90 % band {res['lo_J']:.2f} - {res['hi_J']:.2f} J, "
         f"duration {res['duration_s']:.1f} s" + ("" if res["complete"] else " LOWER BOUND (incomplete): unpriced phases are left out")]
    if res.get("board_J") is not None:
        L.append(f"board energy {res['board_J']:.2f} J = Monsoon x (1 - {res['harness_share']:.3f}); "
                 f"{mission.HARNESS_ASSUMPTION}")
    if res.get("wifi_assoc_J"):       # Task 8 minor: the Wi-Fi term is in the total but is no phase, so say where the missing share is
        L.append(f"phase shares are of the total; the Wi-Fi association term ({res['wifi_assoc_J']:.2f} J, "
                 f"{100.0 * res['wifi_assoc_J'] / res['E_J']:.1f} %) is not a phase")
    L.append("for this Pi 5 unit: a quote for one board, not a model-wide guarantee")      # M5: every quote carries the label
    L += [f"flag: {f}" for f in res["flags"]]
    unpriced = [p for p in res["phases"] if p.get("E_J") is None]
    if bat and unpriced:      # Ruling 36: never size a battery from an incomplete mission
        what = "; ".join(f"{p['i']} {p['kind']}: {p.get('reason') or 'unsupported phase kind'}" for p in unpriced)
        L += ["", f"required capacity: NOT SIZED \u2014 {len(unpriced)} phase(s) not priced ({what})"]
    elif bat:
        L += ["", f"battery: draws {bat['battery_J']:.1f} J ({bat['battery_Wh']:.4f} Wh) per mission, "
                  f"{100 * bat['fraction_of_usable']:.2f} % of the usable {bat['usable_Wh']:.2f} Wh, "
                  f"{bat['missions_per_charge']:.1f} missions per charge"]
        basis = "board upper band" if res.get("board_J") is not None else \
            "no harness share for this rig: Monsoon upper band (conservative)"
        L += [f"required capacity {bat['required_Wh']:.4f} Wh = {basis} {bat['hi_board_J']:.1f} J / 3600 x (1 + margin) / "
              f"(conv_eff x usable), margin {100 * bat['margin']:.0f} %",
              "sensitivity of the required capacity to the converter efficiency:"]
        L += [f"  conv_eff {r['conv_eff']:.2f}: {r['required_Wh']:.4f} Wh" for r in bat["sensitivity"]]
        L += bat["assumptions"]
    if show_peaks:
        if pk is None:
            L += ["", "peaks: no peak model"]
        else:
            L += ["", f"peaks (p99 over 10 ms and max over 1 ms; current at {mission.SUPPLY_V} V, the Pi 5 supply voltage):",
                  pd.DataFrame([{"i": p["i"], "kind": p["kind"], "model": p["model"], "mean_W": p["mean_W"], "p99_W": p["p99_W"],
                                 "peak_W": p["peak_W"], "peak_A_5V1": p["peak_A_5V1"], "ratios": p["family"],
                                 "via": p["via"] if p["kind"] != p["via"] else ""}
                                for p in pk["phases"]]).round(3).to_string(index=False),
                  f"peak {pk['peak_W']:.2f} W = {pk['peak_A_5V1']:.2f} A at {mission.SUPPLY_V} V (phase {pk['peak_phase']}), "
                  f"p99 over 10 ms up to {pk['p99_W']:.2f} W",
                  "load / swap phases report the same model's infer peak: they end with the first forward (via infer)",
                  "peaks are Monsoon-side values (they include the harness), which is conservative for sizing"]
            if pk.get("excluded"):
                by: dict = {}
                for x in pk["excluded"]:
                    by.setdefault(x["reason"], []).append(str(x["i"]))
                L.append("peak excludes phases " + "; ".join(f"{', '.join(ix)}: {why}" for why, ix in by.items()))
    return "\n".join(L)


def mission_rows(name: str, res: dict) -> list:
    """CSV rows (MISSION_COLS) of one composed mission: a row per phase and a TOTAL row."""
    ph = res["profile"]["phases"]
    rows = [{"profile": name, "i": p["i"], "label": ph[p["i"]].get("label") or f"{MISSION_LABEL}{p['i']}:{p['kind']}",
             "kind": p["kind"], "model": p["model"], "imgsz": ph[p["i"]].get("imgsz"), "E_J": p["E_J"], "lo_J": p["lo_J"],
             "hi_J": p["hi_J"], "duration_s": p["duration_s"]} for p in res["phases"]]
    rows.append({"profile": name, "i": np.nan, "label": TOTAL, "kind": TOTAL, "E_J": res["E_J"], "lo_J": res["lo_J"],
                 "hi_J": res["hi_J"], "duration_s": res["duration_s"], "Wh": res["Wh"], "board_J": res["board_J"],
                 "flags": ";".join(res["flags"])})
    return rows


def load_profile_file(name: str) -> tuple:
    """(analytics profile of host/missions/<name>.json at the mission configuration, its sha256)."""
    p = MISSION_DIR / f"{name}.json"
    if not p.is_file():
        raise lb.LockboxError(f"mission profile {p} is missing")
    return mission.expand_profile(json.loads(p.read_text()), **MISSION_FIXED), runlog.file_hash(p)


def train_load_rows(cat: pd.DataFrame, ok: set, table: pd.DataFrame) -> pd.DataFrame:
    """LoadModel training rows: every QC-primary hooks-off R5 training cell (`r5.deploy_cells`), its load_weights and
    first:forward trace phases, parameter count from the R5 table."""
    cells = r5.deploy_cells(cat)
    cells = cells[cells["cell_id"].isin(ok)].reset_index(drop=True)
    tab = table.drop_duplicates("config_key").set_index("config_key")
    keys = [tables.config_key(r) for _, r in cells.iterrows()]
    pe = {c: mission.cell_phase_energy(p) for c, p in zip(cells["cell_id"], cells["path"])}
    params = {c: float(tab.loc[k, "params"]) if k in tab.index else float("nan") for c, k in zip(cells["cell_id"], keys)}
    lr = mission.load_rows(cells, pe, params)
    return lr[np.isfinite(lr["params"])].reset_index(drop=True)


def train_idle_table(cat: pd.DataFrame, der: pd.DataFrame, ok: set) -> pd.DataFrame:
    """deploy.idle_table over the R5 training cells (TRAIN_SOURCES, lockbox 2 and 3 included, QC-primary)."""
    base = der.drop_duplicates("cell_id")[["cell_id", "baseline_W"]]
    c = cat[cat["source"].isin(r5.TRAIN_SOURCES) & cat["cell_id"].isin(ok)].merge(base, on="cell_id")
    c = c[np.isfinite(c["baseline_W"].astype(float))].copy()
    if c.empty:
        raise lb.LockboxError("no QC-primary R5 training cell has a baseline: the idle table is empty")
    c["cpu_key"] = [deploy.cpu_key(r) for _, r in c.iterrows()]
    return deploy._idle_aggregate(c)


def load_bundle(manifest: Path | None = None) -> dict:
    """The frozen R5 bundle of the manifest: ctx, load_model, idle, offsets, share, man. LockboxError when it is not frozen."""
    mp = Path(manifest or MANIFEST)
    if not mp.is_file():
        raise lb.LockboxError(f"{mp} does not exist: run `uv run python lockbox4.py freeze` first (it needs the v5 training cells)")
    man = json.loads(mp.read_text())
    if "bundle" not in man:
        raise lb.LockboxError(f"{mp} has no mission bundle")
    b = _load_pickle(man["bundle"])
    pick = lambda grp: {t: {"model": _load_pickle(man[grp][f"{t}/{mode_a.AUTO}"]), "qcf": man[grp][f"{t}/{mode_a.AUTO}"]["qcf"]}   # noqa: E731
                        for t in MISSION_TARGETS}
    ctx = Ctx(pick("seen_model"), pick("mode_a"), b["train_models"], b["desc_train"], man["threshold"], b["static_table"])
    return {"ctx": ctx, "load_model": _load_pickle(man["load_model"]), "idle": b["idle"], "offsets": b["offsets"],
            "share": b["harness_share"], "man": man}


# ------------------------------------------------------------------ freeze

def _check_training(t: pd.DataFrame, cat: pd.DataFrame) -> None:
    """LockboxError if the R5 table holds a cell of a holdout source (lockbox, lockbox4 or mission)."""
    src = dict(zip(cat["cell_id"], cat["source"]))
    ids = set(";".join(t["cell_ids"].astype(str)).split(";"))
    bad = sorted(i for i in ids if src.get(i) in r5.HOLDOUTS)
    if bad:
        raise lb.LockboxError(f"holdout cells in the R5 table: {bad[:3]}")


def freeze(seed: int, n_jobs: int = 4) -> dict:
    if cells_exist():
        raise lb.LockboxError("lockbox-4 or mission cells already exist: the predictions must be frozen and committed first")
    for p in (PRED, MISSION_PRED):
        if p.exists():
            raise lb.LockboxError(f"{p} exists: it is the committed record of the frozen predictions")
    t, desc_train, table_sha = r5.load_table("monsoon")
    cat = data.catalogue()
    _check_training(t, cat)
    train_models = sorted(set(t["base_model"]))
    seen = seen_family(train_models)
    runs = r5.latest_runs("mode-a-r5")
    if ("monsoon", "S-LOMO", "energy_mJ") not in runs:
        raise lb.LockboxError("no S-LOMO energy Mode A run of the current R5 table in runs.jsonl (the novelty threshold): "
                              "run `uv run python r5.py mode-a --split S-LOMO --target energy_mJ`")
    threshold = lb.threshold_from_slomo(pd.read_parquet(runs[("monsoon", "S-LOMO", "energy_mJ")]))
    feats, shas = feature_rows()
    profiles, pshas = {}, {}
    for n in MISSIONS:
        profiles[n], pshas[n] = load_profile_file(n)
    # every fit: lockbox 4 (new-model, all targets) and the mission models (seen-model, energy and latency)
    desc_new = lb.descriptor(desc_train, feats)
    jobs = [(REGIME, tg, desc_new) for tg in r5.TARGETS] + [(SEEN_REGIME, tg, desc_train) for tg in MISSION_TARGETS]
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=n_jobs)(delayed(mode_a.fit_candidates)(t, tg, seed, d, rg, r4=True) for rg, tg, d in jobs)
    fits = {(rg, tg): r for (rg, tg, _), r in zip(jobs, res)}
    pred, frozen_a = predict_mode_a({tg: fits[(REGIME, tg)] for tg in r5.TARGETS}, feats, shas, desc_train, train_models,
                                    threshold, seen)
    frozen_seen, seen_sel = {}, {}
    for tg in MISSION_TARGETS:
        f = fits[(SEEN_REGIME, tg)][mode_a.AUTO]
        frozen_seen[f"{tg}/{mode_a.AUTO}"] = {**_pickle(f["model"], f"seen_{tg}_{mode_a.AUTO}"), "params": f["params"],
                                              "chosen": f["chosen"], "score": f["score"], "qcf": f["qcf"]}
        seen_sel[tg] = {"model": f["model"], "qcf": f["qcf"]}
    new_sel = {tg: {"model": fits[(REGIME, tg)][mode_a.AUTO]["model"], "qcf": fits[(REGIME, tg)][mode_a.AUTO]["qcf"]}
               for tg in MISSION_TARGETS}
    der = derive.derive_all(cat, cache=True)
    ok = r5._qc_primary(cat, der)
    st = r5.static_features(cat)
    lm = mission.LoadModel.fit(train_load_rows(cat, ok, t))
    idle = train_idle_table(cat, der, ok)
    qcf = pd.DataFrame({"cell_id": sorted(ok), "primary": True})
    offsets = deploy.fan_offsets(deploy.cell_table(cat, der, qcf))
    share = {}
    for rig in mission.RIGS:
        try:
            share[rig] = mission.harness_share(rig, t)
        except ValueError:
            pass
    ctx = Ctx(seen_sel, new_sel, train_models, desc_train, threshold, st)
    mrows = []
    for n, prof in profiles.items():
        mrows += mission_rows(n, predict_mission(prof, ctx, lm, idle, offsets, share))
    mpred = pd.DataFrame(mrows, columns=MISSION_COLS)
    mpred["i"] = mpred["i"].astype("Int64")
    bundle = {"idle": idle, "offsets": offsets, "harness_share": share, "desc_train": desc_train, "train_models": train_models,
              "static_table": st}
    OUT.mkdir(parents=True, exist_ok=True)
    pred.to_csv(PRED, index=False)
    mpred.to_csv(MISSION_PRED, index=False)
    man = {"seed": seed, "frozen_at_ns": time.time_ns(), "regime": REGIME, "seen_regime": SEEN_REGIME,
           "configs": [f"{m}:{s}@{mhz}" for m, s, mhz in CONFIGS], "similar_to": SIMILAR, "fixed": FIXED,
           "seen_family": seen, "interval": "base-model conformal (lo90, hi90); R3-style fold quantiles kept as lo90_r3, hi90_r3",
           "predictions_csv": PRED.name, "predictions_sha256": runlog.file_hash(PRED),
           "mission_predictions_csv": MISSION_PRED.name, "mission_predictions_sha256": runlog.file_hash(MISSION_PRED),
           "mode_a": frozen_a, "seen_model": frozen_seen, "load_model": _pickle(lm, "load_model"),
           "bundle": _pickle(bundle, "bundle"), "static_csv_sha256": {f"{m}:{s}": h for (m, s), h in shas.items()},
           "static_flops_sha256": runlog.file_hash(static.FLOPS_CSV), "threshold": threshold,
           "missions": {n: {"path": f"host/missions/{n}.json", "sha256": h} for n, h in pshas.items()},
           "mission_fixed": MISSION_FIXED,
           "training": {"table": str(r5.TABLE.relative_to(settings.HERE)), "table_sha256": table_sha,
                        "table_file_sha256": runlog.file_hash(r5.TABLE), "n_configs": len(t), "base_models": train_models},
           "code": checks.code_pin()}
    MANIFEST.write_text(json.dumps(man, indent=2, sort_keys=True, default=str) + "\n")
    runlog.append({"command": "lockbox4-freeze", "seed": seed, "predictions_sha256": man["predictions_sha256"],
                   "mission_predictions_sha256": man["mission_predictions_sha256"],
                   "manifest_sha256": runlog.file_hash(MANIFEST), "n_rows": len(pred), "n_mission_rows": len(mpred),
                   "auto_chosen": {k: v["chosen"] for k, v in frozen_a.items() if k.endswith("/AUTO")}})
    return {"pred": pred, "mission": mpred, "manifest": man}


# ------------------------------------------------------------------ scoring

def seen_unseen_table(sa: pd.DataFrame) -> pd.DataFrame:
    """AUTO per target and seen / unseen family (`sa` has seen_family): n configurations and models, MdAPE, MaxAPE, inside the
    90 % interval, number flagged and `all_flagged` (every configuration of the group novelty-flagged). Fractions."""
    rows = []
    a = sa[sa["candidate"] == mode_a.AUTO]
    for target, gt in a.groupby("target", sort=False):
        for label, g in (("seen", gt[gt["seen_family"]]), ("unseen", gt[~gt["seen_family"]])):
            if g.empty:
                continue
            ok = g[np.isfinite(g["truth"])]
            m = ev.metrics(ok["truth"], ok["pred"]) if len(ok) else {"mdape": np.nan, "maxape": np.nan}
            rows.append({"target": target, "group": label, "n": len(ok), "n_models": g["model"].nunique(),
                         "mdape": m["mdape"], "maxape": m["maxape"], "inside_90": float(ok["inside"].mean()) if len(ok) else np.nan,
                         "n_flagged": int(g["flagged"].sum()), "all_flagged": bool(g["flagged"].all())})
    return pd.DataFrame(rows)


def score_missions(cat_m: pd.DataFrame, mpred: pd.DataFrame) -> tuple:
    """(per-cell frame, per-phase frame, summary frame, excluded [(cell_id, why)]) of the mission cells against the frozen
    mission predictions. A cell needs alignment.json `pass`; truth is the energy of the trace samples labelled `mission:*`
    (`mission.cell_phase_energy`), per label for the phases. Summary rows: group `all` and one per profile."""
    tot = mpred[mpred["label"] == TOTAL].set_index("profile")
    ph = mpred[mpred["label"] != TOTAL]
    cells, phases, excluded = [], [], []
    for _, c in cat_m.sort_values("cell_id").iterrows():
        meta = data.read_meta(c["path"])
        name = (meta.get("mission") or {}).get("name")
        if name not in tot.index:
            excluded.append((c["cell_id"], f"profile {name!r} has no frozen prediction"))
            continue
        if not (data.read_json_opt(c["path"], "alignment.json") or {}).get("pass"):
            excluded.append((c["cell_id"], "alignment.json does not pass"))
            continue
        pe = mission.cell_phase_energy(c["path"])
        pe = pe[pe["phase"].str.startswith(MISSION_LABEL)].set_index("phase")
        tr, p = float(pe["E_J"].sum()), tot.loc[name]
        cells.append({"cell_id": c["cell_id"], "profile": name, "truth_J": tr, "pred_J": p["E_J"], "lo_J": p["lo_J"],
                      "hi_J": p["hi_J"], "abs_err_J": abs(p["E_J"] - tr), "ape": abs(p["E_J"] - tr) / tr,
                      "inside": bool(p["lo_J"] <= tr <= p["hi_J"]), "half_width_J": (p["hi_J"] - p["lo_J"]) / 2.0,
                      "rel_half_width": (p["hi_J"] - p["lo_J"]) / 2.0 / p["E_J"], "truth_s": float(pe["dur_s"].sum()),
                      "pred_s": p["duration_s"], "flags": p["flags"] if isinstance(p["flags"], str) else ""})
        for r in ph[ph["profile"] == name].itertuples():
            y = float(pe.loc[r.label, "E_J"]) if r.label in pe.index else float("nan")
            phases.append({"cell_id": c["cell_id"], "profile": name, "i": int(r.i), "label": r.label, "kind": r.kind,
                           "model": r.model, "truth_J": y, "pred_J": r.E_J, "lo_J": r.lo_J, "hi_J": r.hi_J,
                           "ape": abs(r.E_J - y) / y if y > 0 else float("nan"),
                           "err_pct": 100 * (r.E_J - y) / y if y > 0 else float("nan"),
                           "inside": bool(r.lo_J <= y <= r.hi_J) if np.isfinite(y) else False})
    return pd.DataFrame(cells), pd.DataFrame(phases), mission_summary(pd.DataFrame(cells)), excluded


def mission_summary(cells: pd.DataFrame) -> pd.DataFrame:
    """n, MdAPE, MaxAPE, coverage, and the G4 quantity: the median band half-width over the median absolute error, both
    relative (half-width / predicted energy, |error| / measured energy; `hw_over_err`) and in J. Rows `all` and per profile."""
    cols = ["group", "n", "mdape", "maxape", "coverage", "median_half_width", "median_abs_error", "hw_over_err",
            "median_half_width_J", "median_abs_error_J"]
    rows = []
    for label, g in [("all", cells)] + [(n, x) for n, x in cells.groupby("profile", sort=True)] if len(cells) else []:
        hw, er = float(g["rel_half_width"].median()), float(g["ape"].median())
        rows.append({"group": label, "n": len(g), "mdape": float(g["ape"].median()), "maxape": float(g["ape"].max()),
                     "coverage": float(g["inside"].mean()), "median_half_width": hw, "median_abs_error": er,
                     "hw_over_err": hw / er if er > 0 else float("inf"), "median_half_width_J": float(g["half_width_J"].median()),
                     "median_abs_error_J": float(g["abs_err_J"].median())})
    return pd.DataFrame(rows, columns=cols)


def kind_table(phases: pd.DataFrame) -> pd.DataFrame:
    """Per phase kind: n, median |error| and signed error in percent, share of the predicted and measured energy."""
    if not len(phases):
        return pd.DataFrame()
    ok = phases[np.isfinite(phases["ape"])]
    rows = []
    for k, g in ok.groupby("kind", sort=True):
        rows.append({"kind": k, "n": len(g), "median_ape": float(g["ape"].median()), "median_err_pct": float(g["err_pct"].median()),
                     "truth_J": float(g["truth_J"].sum()), "pred_J": float(g["pred_J"].sum()),
                     "total_err_pct": 100 * float(g["pred_J"].sum() / g["truth_J"].sum() - 1)})
    return pd.DataFrame(rows)


def score(seed: int, allow_code_change: bool = False) -> dict:
    if REPORT.exists():
        raise lb.LockboxError(f"{REPORT} exists: lockbox 4 is scored once")
    man = json.loads(MANIFEST.read_text())
    for p, k in ((PRED, "predictions_sha256"), (MISSION_PRED, "mission_predictions_sha256")):
        if runlog.file_hash(p) != man[k]:
            raise lb.LockboxError(f"{p} changed since the freeze")
    for n, rec in man["missions"].items():
        if runlog.file_hash(settings.HERE.parent / rec["path"]) != rec["sha256"]:
            raise lb.LockboxError(f"mission profile {rec['path']} changed since the freeze")
    for rec in _records(man):
        _check_sha(rec)                        # the models are not used here, only their identity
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
        raise lb.LockboxError(f"lockbox-4 or mission cells started before the freeze: {early[:3]}")
    der = derive.derive_all(cat, cache=True)
    pred = pd.read_csv(PRED)
    qc_l = qcm.run_qc(cat_l, der)
    truth = ls.truth_table(cat_l, der, qc_l)
    sa = ls.score_mode_a(pred, truth)
    sa["seen_family"] = sa["model"].map(pred.drop_duplicates("model").set_index("model")["seen_family"]).astype(bool)
    summ = lb2.summarise(sa)
    su = seen_unseen_table(sa)
    qc_train = pd.DataFrame({"cell_id": sorted(r5._qc_primary(cat, der)), "primary": True})
    cat_t = cat[~cat["source"].isin(data.HOLDOUT_SOURCES)]
    idle = deploy.idle_table(cat_t, der, qc_train)
    calc = ls.calculator_posthoc_gap(cat_l, der, qc_l, pred, idle, deploy.cell_table(cat_t, der, qc_train))
    mcells, mphases, msum, excluded = score_missions(cat_m, pd.read_csv(MISSION_PRED))
    sa.to_csv(OUT / "lockbox4_mode_a.csv", index=False)
    summ.to_csv(OUT / "lockbox4_mode_a_summary.csv", index=False)
    su.to_csv(OUT / "lockbox4_seen_unseen.csv", index=False)
    calc.to_csv(OUT / "lockbox4_calc.csv", index=False)
    mcells.to_csv(OUT / "mission_scores.csv", index=False)
    mphases.to_csv(OUT / "mission_phase_scores.csv", index=False)
    msum.to_csv(OUT / "mission_summary.csv", index=False)
    label = ("EXPLORATORY: the scoring code changed since the freeze (" + ", ".join(code["changed_files"]) + ")"
             if exploratory else "confirmatory: frozen models, frozen predictions, unchanged code")
    REPORT.write_text(render(truth, sa, summ, su, calc, mcells, mphases, msum, excluded, man, label))
    runlog.append({"command": "lockbox4-score", "seed": seed, "label": label, "n_cells": len(cat_l), "n_mission_cells": len(cat_m),
                   "n_mission_scored": len(mcells), "n_primary": int(qc_l["primary"].sum())})
    return {"summary": summ, "seen_unseen": su, "calc": calc, "mission": mcells, "mission_summary": msum, "label": label, "sa": sa}


def render(truth, sa, summ, su, calc, mcells, mphases, msum, excluded, man, label) -> str:
    md = lb2._md
    seen = man["seen_family"]
    L = [f"# Lockbox 4 and the mission holdout (R5), scored once\n\n**{label}.** Predictions frozen at "
         f"{time.strftime('%Y-%m-%d %H:%M:%S %Z', time.localtime(man['frozen_at_ns'] / 1e9))} "
         f"(`lockbox4_predictions.csv` sha256 `{man['predictions_sha256'][:16]}`, `mission_predictions.csv` sha256 "
         f"`{man['mission_predictions_sha256'][:16]}`), before any lockbox-4 or mission cell. Configurations: "
         + ", ".join(f"{c} ({'seen' if seen[c.split(':')[0]] else 'unseen'} family, similar to {man['similar_to'][c.split(':')[0]]})"
                     for c in man["configs"])
         + "; hooks off, 4 threads, fp32. Interval of record: base-model conformal (`inside_90`). Percent columns are percent.\n",
         "## Truth\n", md(truth.drop(columns=["cell_ids"], errors="ignore")),
         "## Mode A, every candidate (AUTO is the primary)\n", md(summ, pct=("mdape", "mape", "maxape", "inside_90")),
         "## Mode A per configuration (AUTO)\n",
         md(sa[sa["candidate"] == mode_a.AUTO][["model", "seen_family", "imgsz", "target", "pred", "lo90", "hi90", "truth", "ape",
                                                 "inside", "novelty", "flagged"]], pct=("ape",)),
         "## AUTO, seen and unseen families\n", md(su, pct=("mdape", "maxape", "inside_90")),
         "## Deployment calculator (serve phase, predicted duration)\n",
         md(calc[["cell_id", "measured_J", "predicted_J_oh0", "ape_oh0", "predicted_J_est", "ape_est"]] if len(calc) else calc,
            pct=("ape_oh0", "ape_est")),
         "## Missions: total energy per cell\n",
         md(mcells.drop(columns=["flags"], errors="ignore"), pct=("ape", "rel_half_width")),
         "## Missions: summary (half-width and error relative to the energy; G4 is hw_over_err)\n",
         md(msum, pct=("mdape", "maxape", "coverage", "median_half_width", "median_abs_error")),
         "## Missions: error by phase kind\n", md(kind_table(mphases), pct=("median_ape",))]
    if excluded:
        L += ["## Mission cells not scored\n", "\n".join(f"- {c}: {w}" for c, w in excluded) + "\n"]
    return "\n".join(L)


# ------------------------------------------------------------------ battery-ready gates

def _row(df, **kw):
    """The first row of `df` matching every `kw` (a column equals the value), or None."""
    if df is None or not len(df):
        return None
    m = pd.Series(True, index=df.index)
    for k, v in kw.items():
        m &= df[k] == v
    return df[m].iloc[0] if m.any() else None


def gates(frames: dict) -> list:
    """Gates G0-G6 of docs/battery-ready.md from the score frames {"mode_a_summary", "seen_unseen", "mission_summary"} (the
    CSVs of `score`). Returns [{gate, criterion, value, passed, detail}]; passed is True / False, or None for the
    documentation gates G0 and G6 (`value` "documented"). A missing frame or row fails its gate."""
    out = []

    def add(g, crit, value, passed, detail=""):
        out.append({"gate": g, "criterion": crit, "value": value, "passed": passed, "detail": detail})

    def pct(x):
        return f"{100 * x:.1f} %"
    add("G0", "scope: CPU PyTorch vision inference on the Pi 5, hooks off", "documented", None, "analytics/PROTOCOL.md")
    a = _row(frames.get("mode_a_summary"), target="energy_mJ", candidate=mode_a.AUTO)
    add("G1", f"lockbox-4 AUTO energy MdAPE <= {100 * G1_MDAPE:.0f} %", pct(a["mdape"]) if a is not None else "missing",
        bool(a["mdape"] <= G1_MDAPE) if a is not None else False)
    s = _row(frames.get("seen_unseen"), target="energy_mJ", group="seen")
    add("G2", f"seen-family AUTO energy MaxAPE <= {100 * G2_MAXAPE:.0f} %", pct(s["maxape"]) if s is not None else "missing",
        bool(s["maxape"] <= G2_MAXAPE) if s is not None else False)
    m = _row(frames.get("mission_summary"), group="all")
    add("G3", f"mission total-energy MdAPE <= {100 * G3_MDAPE:.0f} %", pct(m["mdape"]) if m is not None else "missing",
        bool(m["mdape"] <= G3_MDAPE) if m is not None else False)
    if m is None:
        add("G4", f"mission 90 % coverage >= {100 * G4_COVERAGE:.0f} % and median half-width <= {G4_RATIO} x median |error|",
            "missing", False)
    else:
        ok = bool(m["coverage"] >= G4_COVERAGE and m["hw_over_err"] <= G4_RATIO)
        add("G4", f"mission 90 % coverage >= {100 * G4_COVERAGE:.0f} % and median half-width <= {G4_RATIO} x median |error|",
            f"coverage {pct(m['coverage'])}, half-width / error {m['hw_over_err']:.2f}", ok)
    u = _row(frames.get("seen_unseen"), target="energy_mJ", group="unseen")
    if u is None:
        add("G5", f"unseen-family AUTO energy MdAPE < {100 * G5_MDAPE:.0f} %, or every unseen model novelty-flagged", "missing", False)
    else:
        ok = bool(u["mdape"] < G5_MDAPE or u["all_flagged"])
        add("G5", f"unseen-family AUTO energy MdAPE < {100 * G5_MDAPE:.0f} %, or every unseen model novelty-flagged",
            f"MdAPE {pct(u['mdape'])}, all flagged {bool(u['all_flagged'])}", ok)
    add("G6", "board-corrected energy reported beside the Monsoon energy; harness loss a one-signed bias", "documented", None,
        "composer output (mission.board)")
    return out


def battery_ready(rows: list) -> tuple:
    """(ready, [failed gate names]): ready when every gate with a True / False verdict passed."""
    failed = [r["gate"] for r in rows if r["passed"] is False]
    return not failed, failed


def read_score_frames(out_dir=None) -> dict:
    """The score CSVs of `out_dir` (default reports/r5); FileNotFoundError naming the missing ones."""
    d = Path(out_dir or OUT)
    names = {"mode_a_summary": "lockbox4_mode_a_summary.csv", "seen_unseen": "lockbox4_seen_unseen.csv",
             "mission_summary": "mission_summary.csv"}
    miss = [n for n in names.values() if not (d / n).is_file()]
    if miss:
        raise FileNotFoundError(f"missing score file(s) in {d}: {', '.join(miss)} (run `lockbox4.py score` first)")
    return {k: pd.read_csv(d / n) for k, n in names.items()}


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
            print(p[p["role"] == "primary"][["model", "seen_family", "imgsz", "cpu_mhz", "target", "chosen", "pred", "lo90", "hi90",
                                             "flagged"]].to_string(index=False))
            m = out["mission"]
            print(m[m["label"] == TOTAL][["profile", "E_J", "lo_J", "hi_J", "Wh", "board_J", "flags"]].to_string(index=False))
            print(f"frozen -> {PRED}, {MISSION_PRED}; commit reports/r5/ and tag r5-frozen before measuring lockbox 4 and the missions")
        else:
            out = score(seed, a.allow_code_change)
            print(out["label"])
            s = out["summary"]
            print(s[s["candidate"].isin(["AUTO", "M1Ridge", "M4Physics", "M5Pooled"])].to_string(index=False))
            print(out["seen_unseen"].to_string(index=False))
            print(out["mission_summary"].to_string(index=False))
    except lb.LockboxError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
