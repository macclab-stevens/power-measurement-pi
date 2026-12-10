"""Holdout-2 freeze entry point for vision (`lockbox7`) and missions (`M4A`..`M4L`).

Prepares and writes frozen R8 rules, predictions, expected-vs-frozen tiers, peak
predictions, pickled bundle, and sha256 manifest (`lockbox7_frozen.json`) before any
holdout-2 cell is measured. Reuses R7 helpers via parameter passing where generic.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile
import time

import numpy as np
import pandas as pd

import calibrated
import data
import derive
import lm
import lm_r8
import lockbox as lb
import lockbox4
import lockbox6
import lockbox_checks as checks
import mission
import peaks
import peaks_r8
import r7
import r7freeze
import r8
import r8data
import r8freeze
import r8score
import runlog
import settings
import soak_r8
import tiers

HOLDOUT = "lockbox7"
MISSION_HOLDOUT = "mission4"
SOURCES = ("lockbox7", "mission4", "lmhold2")
SCHEMA = "r8-lockbox7-freeze-1"
OUT = r8freeze.OUT_FROZEN

FILES = {
    "pred": "lockbox7_predictions.csv",
    "mission": "mission4_predictions.csv",
    "rules": "rules.json",
    "table": "mode_a_configs_r8f.csv",
    "peak_model": "peak_model_r8.csv",
    "peaks": "peak_predictions.csv",
    "expected": "expected_vs_frozen_tiers.csv",
    "manifest": "lockbox7_frozen.json",
}

PRED_COLS = [*lockbox6.PRED_COLS]
MISSION_PRED_COLS = [*lockbox6.MISSION_PRED_COLS, "reason"]
PEAK_COLS = [*lockbox6.PEAK_COLS]
EXPECTED_COLS = [*lockbox6.EXPECTED_COLS]

CHANGE_FORMS = re.compile(
    r"^(substitute|drop|no\s+timing(?:\s+file)?(?:\s+for)?)\s+((?:L7-)?[CTI]\d{2})\b(.*)$",
    re.I,
)
ID_MENTION = re.compile(r"\b((?:L7-)?[CTI]\d{2})\b", re.I)


def host():
    """Load `host/matrix_r8h.py` by path without polluting `sys.path` permanently."""
    hdir = str(settings.HERE.parent / "host")
    sys.path.insert(0, hdir)
    try:
        import matrix_r8h

        return matrix_r8h
    finally:
        if hdir in sys.path:
            sys.path.remove(hdir)


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _text_sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _rec(path) -> dict:
    return {"path": str(path), "sha256": _sha(path)}


def cells_exist() -> bool:
    """True when any holdout-2 cell directory exists under `<data root>/<source>/cells`."""
    return lockbox4.cells_exist(SOURCES)


def parse_changes(path) -> dict:
    """Parse optional `host/r8_holdout2_changes.md` into substitute / drop / no_timing ID sets."""
    out = {"lines": [], "substitute": set(), "drop": set(), "no_timing": set()}
    p = Path(path)
    if not p.is_file():
        return out
    h = host()
    valid = {c[0].upper() for c in h.LOCKBOX7}
    for raw in p.read_text().splitlines():
        line = lockbox6._clean_change_line(raw)
        if not line:
            continue
        m = CHANGE_FORMS.match(line)
        if not m:
            if ID_MENTION.search(line):
                raise lb.LockboxError(
                    f"{p.name} line {raw.strip()!r} mentions a lockbox-7 id outside supported forms "
                    "`substitute ID by ...`, `drop ID ...`, `no timing file for ID ...`"
                )
            continue
        kind = m.group(1).lower()
        uid = m.group(2).upper().removeprefix("L7-")
        if uid not in valid:
            raise lb.LockboxError(f"{p.name} line {raw.strip()!r}: {uid} is not a lockbox-7 id")
        if kind.startswith("no"):
            out["no_timing"].add(uid)
        else:
            out[kind].add(uid)
        out["lines"].append(line)
    return out


def _cfg_dict(cid: str, run_m: str, short: str, sz: int, mhz: int, q: str, grp: str, change: str = "") -> dict:
    nq = r8freeze.norm_quant_r8(q)
    return {
        "id": cid,
        "config_key": f"{short}|{nq}|{sz}|1|4|{mhz}|full",
        "model": short,
        "run_model": run_m,
        "imgsz": int(sz),
        "cpu_mhz": int(mhz),
        "quant": nq,
        "group": grp,
        "key": (short, int(sz), nq),
        "change": change,
    }


def lockbox_configs(changes: dict | None = None) -> list[dict]:
    """Return the frozen lockbox-7 vision configurations (24 less any dropped) after applying any documented substitutions."""
    h = host()
    ch = changes or {"substitute": set(), "drop": set(), "no_timing": set()}
    out = []
    for cid, run_m, short, sz, mhz, q, grp in h.LOCKBOX7:
        if cid in ch["drop"]:                      # a dropped configuration is not predicted (as lockbox6 does); the change line stays in the manifest
            continue
        notes = []
        if cid in ch["substitute"]:
            sub = h.SUBSTITUTES[cid]
            run_m, short, sz, mhz, q = sub
            notes.append(f"substitute {cid} -> {short}@{sz}")
        if cid in ch["no_timing"]:
            notes.append(f"no timing file for {cid}")
        out.append(_cfg_dict(cid, run_m, short, sz, mhz, q, grp, "; ".join(notes)))
    return out


def all_candidate_configs() -> list[dict]:
    """All primary and fallback lockbox-7 vision configurations."""
    h = host()
    seen, out = set(), []
    for cid, run_m, short, sz, mhz, q, grp in h.LOCKBOX7:
        for rm, sh, s, f, qq in [(run_m, short, sz, mhz, q), h.SUBSTITUTES[cid]]:
            c = _cfg_dict(cid, rm, sh, s, f, qq, grp)
            k = (c["model"], c["imgsz"], c["cpu_mhz"], c["quant"])
            if k not in seen:
                seen.add(k)
                out.append(c)
    return out


def _lookup_timing(timings: dict, key: tuple, mhz: int):
    rec = timings.get((key, int(mhz)))
    if rec is not None:
        return rec
    rec = timings.get(key)
    if rec is not None and int(rec.clock_mhz) == int(mhz):
        return rec
    return None


def usable_timings(configs: list[dict], timings: dict, changes: dict) -> dict:
    """Validate that every vision config has a timing record at its pinned clock unless listed as `no timing file`."""
    ok, missing = {}, []
    for c in configs:
        rec = _lookup_timing(timings, c["key"], c["cpu_mhz"])
        if rec is not None:
            ok[(c["key"], int(c["cpu_mhz"]))] = rec
        elif c["id"] not in changes["no_timing"]:
            missing.append(f"{c['id']} {c['model']}@{c['imgsz']} {c['quant']} {c['cpu_mhz']} MHz")
    if missing:
        raise lb.LockboxError(
            f"no valid timing file for {missing} and {r8freeze.HOLDOUT_CHANGES.name} does not list them as `no timing file for <id>`"
        )
    return ok


def check_disjoint_r8(table: pd.DataFrame, configs: list[dict], lm_cfgs: list, lm_table: pd.DataFrame | None = None) -> None:
    """Refuse if any holdout-2 vision config overlaps the R8 training table, the training table uses a holdout-2 source, or a holdout-2 LM
    configuration (`(id, stem, quant, seq, mhz)`) has a stem among the R8 LM training stems (`r8freeze.LM_TRAIN_STEMS_R8` and, when given,
    the stems of `lm_table`)."""
    h = host()
    r8freeze._check_r8_sources(table, "check_disjoint_r8")
    train_keys = {
        h.norm_key(str(r.base_model), int(r.imgsz), int(r.cpu_mhz), str(r.quant))
        for r in table.itertuples()
    }
    bad = [
        c["id"] for c in configs
        if h.norm_key(c["model"], c["imgsz"], c["cpu_mhz"], c["quant"]) in train_keys
    ]
    if bad:
        raise lb.LockboxError(f"holdout-2 vision configuration(s) {bad} collide with R8 training table")
    if "cell_id" in table.columns:
        ids = set(table["cell_id"].astype(str))
        bad_id = sorted(cid for cid in ids if cid.startswith(("lockbox7_", "mission4_", "lmhold2_")))
        if bad_id:
            raise lb.LockboxError(f"training table contains holdout-2 cell id(s): {bad_id[:5]}")
    train_stems = set(r8freeze.LM_TRAIN_STEMS_R8)
    if lm_table is not None:
        train_stems |= set(lm_table["model"].astype(str)) | (set(lm_table["base_model"].astype(str)) if "base_model" in lm_table.columns else set())
    bad_lm = sorted(str(c[0]) for c in lm_cfgs if str(c[1]) in train_stems)
    if bad_lm:
        raise lb.LockboxError(f"holdout-2 LM configuration(s) {bad_lm} use a stem of the R8 LM training set")


def expected_tiers(cid: str, quant: str, group: str, rules: dict) -> dict:
    """Expected tier label and allowed tier tuple per request (`spec`, `timed`) under R8 rules."""
    bs = (tiers.BLIND, tiers.WIDE)
    cal = (tiers.CALIBRATED,)
    wide = (tiers.WIDE,)
    ref = (tiers.REFUSE,)
    prec = tiers.precision_of_quant(quant)
    vit = group == "vit"
    vit_ok = bool(rules["vit_supported"])
    i8_cal = bool(rules["int8_cal_enabled"])
    i8_blind = bool(rules["int8_blind_enabled"])

    if prec == "fp32":
        if vit and not vit_ok:
            return {"spec": ("wide (capped)", wide), "timed": ("wide (capped)", wide)}
        return {"spec": ("BS (blind-supported, else wide)", bs), "timed": ("calibrated", cal)}

    # int8 (I01-I04)
    if vit and not vit_ok:
        spec = ("refuse", ref) if not i8_blind else ("wide (capped)", wide)
        timed = ("refuse", ref) if not i8_cal else ("wide (capped)", wide)
        return {"spec": spec, "timed": timed}
    return {
        "spec": ("BS (blind-supported, else wide)", bs) if i8_blind else ("refuse", ref),
        "timed": ("calibrated", cal) if i8_cal else ("refuse", ref),
    }


def expected_vs_frozen(pred: pd.DataFrame, cfgs_by_id: dict, rules: dict) -> pd.DataFrame:
    """Compare frozen tier of every vision prediction row against P8 expected tiers."""
    rows = []
    for r in pred.itertuples():
        c = cfgs_by_id[r.id]
        label, allowed = expected_tiers(r.id, c["quant"], c["group"], rules)[r.request]
        rows.append({
            "id": r.id,
            "request": r.request,
            "expected": label,
            "frozen_tier": r.tier,
            "match": r.tier in allowed,
        })
    return pd.DataFrame(rows, columns=EXPECTED_COLS)


def predict_lockbox(bundle: dict, configs: list[dict], timings: dict, seen: dict, latest_timing_utc: str) -> pd.DataFrame:
    """Predict all 24 vision configurations for both `spec` and `timed` requests (48 rows)."""
    ctx, rules = bundle["ctx"], bundle["rules"]
    rows = []
    for c in configs:
        k = c["key"]
        rec_c = _lookup_timing(timings, k, c["cpu_mhz"])
        for req in ("spec", "timed"):
            recs = {k: rec_c} if (req == "timed" and rec_c is not None) else {}
            quoted, feats, tier_map, unres = r8freeze.predict_per_image_r8(ctx, [k], c["cpu_mhz"], rules, recs, req)
            t = tier_map[k]
            up = unres[k]
            pi = quoted.get(k)
            rec = recs.get(k)
            qt = tiers.tier_of(tiers.Request(model=k[0], imgsz=k[1], quant=k[2], macs=float(feats["macs"].iloc[0])),
                               r7freeze.tier_context(ctx, rules, recs))
            role = lockbox6.role_of(t.tier, req)
            p7_2_st = "pending" if (req == "timed" and rec is not None) else ""
            rows.append({
                "id": c["id"],
                "config_key": c["config_key"],
                "model": c["model"],
                "imgsz": c["imgsz"],
                "cpu_mhz": c["cpu_mhz"],
                "quant": c["quant"],
                "precision": tiers.precision_of_quant(c["quant"]),
                "group": c["group"],
                "family": tiers.family_of(c["model"]),
                "seen_family": bool(seen.get(c["id"], False)),
                "request": req,
                "tier": t.tier,
                "quote_tier": qt.tier,
                "reason": t.reason,
                "role": role,
                "pred": pi.e_mJ if pi is not None else np.nan,
                "lo": pi.e_lo_mJ if pi is not None else np.nan,
                "hi": pi.e_hi_mJ if pi is not None else np.nan,
                "latency_ms": pi.t_ms if pi is not None else np.nan,
                "latency_lo_ms": pi.t_lo_ms if pi is not None else np.nan,
                "latency_hi_ms": pi.t_hi_ms if pi is not None else np.nan,
                "pred_unrestricted": up.e_mJ,
                "lo_unrestricted": up.e_lo_mJ,
                "hi_unrestricted": up.e_hi_mJ,
                "latency_unrestricted_ms": up.t_ms,
                "novelty": up.novelty,
                "threshold": float(ctx.threshold),
                "flagged": bool(up.flagged),
                "unchecked": t.unchecked,
                "timing_mean_ms": float(rec.t_mean_ms) if rec is not None else np.nan,
                "timing_sha256": rec.sha256 if rec is not None else "",
                "p7_2_status": p7_2_st,
                "change": c["change"],
            })
    return pd.DataFrame(rows, columns=PRED_COLS)


def predict_missions(bundle: dict, profiles: dict, timings: dict) -> tuple[pd.DataFrame, dict, dict]:
    """Predict M4A..M4L missions across `spec` and `timed`, checking peripheral reproducibility and soak/D3=B."""
    peri = bundle.get("peripheral")
    rows, results, roles = [], {}, {}
    for name, prof in profiles.items():
        mhz = int(prof["cpu_mhz"])
        prof_timings = {
            (k[0] if isinstance(k[0], tuple) else k): v
            for k, v in timings.items()
            if int(v.clock_mhz) == mhz
        }
        for req in ("spec", "timed"):
            res = r8freeze.predict_mission_r8(prof, bundle, prof_timings, req)
            results[(name, req)] = res
            tier = res["mission_tier"] or tiers.REFUSE
            repro = r8freeze.peripheral_reproducible_r8(res, peri, bundle.get("rules"))
            role = lockbox6.role_of(tier, req) if (res["complete"] and repro) else "exploratory"
            roles[(name, req)] = role
            m_models = [ph["model"] for ph in res["profile"]["phases"] if ph["kind"] in mission.MODEL_KINDS]
            qt = tier
            for r in lockbox4.mission_rows(name, res):
                rows.append({
                    **r,
                    "request": req,
                    "tier": tier,
                    "quote_tier": qt,
                    "group": res["group"],
                    "role": role,
                    "complete": bool(res["complete"]),
                    "p7_2_status": "pending" if req == "timed" else "",
                    "reason": res.get("reason", ""),
                })
            del m_models
    df = pd.DataFrame(rows, columns=MISSION_PRED_COLS)
    df["i"] = df["i"].astype("Int64")
    return df, results, roles


def predict_peaks(pred: pd.DataFrame, results: dict, peak_model: pd.DataFrame, mission_roles: dict) -> pd.DataFrame:
    """Build peak predictions for all 48 lockbox-7 rows and 10 mission rows using `peaks_r8`."""
    rows = []
    for r in pred.itertuples():
        e_val = r.pred if pd.notna(r.pred) else r.pred_unrestricted
        lat_val = r.latency_ms if pd.notna(r.latency_ms) else r.latency_unrestricted_ms
        mean_W = float(e_val) / max(float(lat_val), 1e-9)
        ratio = peaks_r8.peak_ratios_r8(peak_model, r.model, "infer", min_cells=peaks_r8.MIN_FAMILY_CELLS)
        if ratio is None:
            raise lb.LockboxError(f"peak model has no row for {r.model} (infer)")
        rows.append({
            "holdout": HOLDOUT,
            "id": r.id,
            "model": r.model,
            "request": r.request,
            "tier": r.tier,
            "role": r.role,
            "mean_W": mean_W,
            "r_max_1ms": float(ratio["r_max_1ms"]),
            "r_p99_10ms": float(ratio["r_p99_10ms"]),
            "family": ratio["family"],
            "pred_peak_W": mean_W * float(ratio["r_max_1ms"]),
            "p99_W": mean_W * float(ratio["r_p99_10ms"]),
            "peak_A_5V1": (mean_W * float(ratio["r_max_1ms"])) / mission.SUPPLY_V,
            "peak_phase": "infer",
            "note": "" if ratio["family"] != peaks.POOLED else "pooled fallback (<15 cells)",
        })
    for (name, req), res in results.items():
        pk = mission.mission_peaks(res, peak_model)
        if pk is None:
            continue
        top = max(pk["phases"], key=lambda p: p["peak_W"]) if pk.get("phases") else {}
        mw = float(top.get("mean_W", 0.0))
        pw = float(pk["peak_W"])
        rows.append({
            "holdout": MISSION_HOLDOUT,
            "id": name,
            "model": top.get("model", ""),
            "request": req,
            "tier": res["mission_tier"] or tiers.REFUSE,
            "role": mission_roles[(name, req)],
            "mean_W": mw,
            "r_max_1ms": pw / mw if mw > 0 else np.nan,
            "r_p99_10ms": float(top.get("p99_W", np.nan)) / mw if mw > 0 else np.nan,
            "family": top.get("family", ""),
            "pred_peak_W": pw,
            "p99_W": float(pk.get("p99_W", np.nan)),
            "peak_A_5V1": pw / 5.1,
            "peak_phase": top.get("kind", "infer"),
            "note": "",
        })
    return pd.DataFrame(rows, columns=PEAK_COLS)


def _load_manifests(manifests_dir: Path) -> dict[str, dict]:
    h = host()
    out = {}
    missing = []
    for g in h.GROUPS:
        p = manifests_dir / f"{g}.jsonl"
        if not p.is_file():
            missing.append(str(p))
        else:
            out[g] = _rec(p)
    if missing:
        raise lb.LockboxError(f"holdout-2 manifest(s) missing: {missing}")
    return out


def _hf_config_records() -> dict[str, dict]:
    h = host()
    stems = set(r8freeze.LM_TRAIN_STEMS_R8) | {s for _, s, *_ in h.LM_HOLDOUT2}
    out = {}
    for s in sorted(stems):
        p = lm.CONFIG_DIR / f"{s}.json"
        if p.is_file():
            out[s] = _rec(p)
    return out


def _input_records(configs: list[dict], lm_json_path: Path | None) -> dict[str, dict]:
    out = {}
    if lm_json_path is not None and lm_json_path.is_file():
        out["lm_model"] = _rec(lm_json_path)
        meta = json.loads(lm_json_path.read_text())
        lt_p = lm_json_path.parent / meta["lm_table"]
        if lt_p.is_file():
            out["lm_table"] = _rec(lt_p)
    for csv_p, name in ((r8freeze.FLOPS_L7_CSV, "static_flops_l7"), (r8freeze.PARAMS_L7_CSV, "static_params_l7")):
        if csv_p.is_file():
            out[name] = _rec(csv_p)
    for c in configs:
        m, s = c["model"], c["imgsz"]
        for d in r8freeze.STATIC_DIRS:
            p = Path(d) / f"{m}_{s}.csv"
            if p.is_file():
                out[f"static/{m}_{s}"] = _rec(p)
                break
        for d in r8freeze.DEFAULT_OP_GRAPH_DIRS:
            p = Path(d) / f"{m}_{s}.csv"
            if p.is_file():
                out[f"opgraph/{m}_{s}"] = _rec(p)
                break
    return out


def load_image_timings(images_dir, subs_dir, warns: list) -> dict:
    """The image timing records of the freeze and of the scorer's recompute: `images_dir`, plus `subs_dir` (the timings of the pre-registered
    substitutes, P8-5) when it is a folder. LockboxError for a record found in both."""
    img_t = calibrated.load_timing_by_clock(Path(images_dir), warns, quants=r7freeze.TIMING_QUANTS)
    if subs_dir is not None and Path(subs_dir).is_dir():
        sub_t = calibrated.load_timing_by_clock(Path(subs_dir), warns, quants=r7freeze.TIMING_QUANTS)
        both = sorted(set(img_t) & set(sub_t))
        if both:
            raise lb.LockboxError(f"timing record(s) {both} exist in both {images_dir} and {subs_dir}")
        img_t = {**img_t, **sub_t}
    return img_t


def _resolve_composers(cat, der, t: pd.DataFrame, compos: dict | None, rules: dict) -> dict:
    """The mission-side models: `compos` as given, else the R8 builders on the catalogue (`r8freeze.composers_r8`) plus the fitted soak model
    when `rules["soak_enabled"]`. No stub, no default: a missing catalogue, key or file raises."""
    if compos is not None:
        return dict(compos)
    if cat is None or der is None:
        raise lb.LockboxError("the R8 mission-side models are fitted on the catalogue: cat and der are required when no composers are given")
    comp = r8freeze.composers_r8(cat, der, t, r8data.r8_qc_primary(cat, der))
    comp["r6_idle"] = lockbox6._r6_idle()                   # the Wi-Fi association delta (P7-5) is defined against the R6 frozen idle
    comp["soak_model"] = None
    if rules["soak_enabled"]:
        soak_p = r8.OUT / "soak_model.json"
        if not soak_p.is_file():
            raise lb.LockboxError(f"soak_enabled is True, but {soak_p} is missing")
        comp["soak_model"] = soak_r8.SoakModel.from_state(json.loads(soak_p.read_text()))
    return comp


def prepare_freeze(
    planned_start: str,
    *,
    seed: int = 0,
    margin: float = 0.25,
    out=None,
    dry_run: bool = False,
    check_git: bool | None = None,
    table: pd.DataFrame | None = None,
    lm_table: pd.DataFrame | None = None,
    lm_json=None,
    exit_checks=None,
    peripheral=None,
    calibration=None,
    lm_calibration=None,
    amendment=None,
    protocol_md=None,
    manifests_dir=None,
    changes_md=None,
    timing_images=None,
    timing_missions=None,
    peak_model_path=None,
    composers: dict | None = None,
    matrix_path=None,
    op_graph_dirs=None,
    precomputed_fits: dict | None = None,
    trained_classes=None,
    timing_images_subs=None,
) -> dict:
    """Validate every precondition and build all frozen R8 vision/mission artifacts in memory."""
    out_dir = Path(out or OUT)
    if check_git is None:
        check_git = not dry_run
    if check_git:
        r8freeze.check_clean_git()
    r8freeze.parse_planned_start(planned_start)
    if cells_exist():
        raise lb.LockboxError("lockbox7, mission4, or lmhold2 cells exist under data root; holdout must freeze before measurement")

    P = {k: out_dir / v for k, v in FILES.items()}
    for k in ("pred", "mission", "manifest", "rules"):
        if P[k].exists():
            raise lb.LockboxError(f"{P[k]} already exists: freeze refuses to overwrite committed predictions")

    ex_path = Path(exit_checks or r8.EXIT_CHECKS)
    peri_path = Path(peripheral or r8freeze.PERIPHERAL_CSV)
    cal_path = Path(calibration or r8freeze.CALIBRATION)
    lmcal_path = Path(lm_calibration or r8freeze.LM_CALIBRATION)
    amend_path = Path(amendment or r8freeze.AMENDMENT_MD)
    proto_path = Path(protocol_md or r8freeze.PROTOCOL_MD)
    man_dir = Path(manifests_dir or r8freeze.MANIFESTS_DIR)
    lm_json_p = Path(lm_json) if lm_json is not None else Path(lm_r8.R8_LM_JSON)

    for what, p in (
        ("exit_checks.csv", ex_path),
        ("peripheral_power.csv", peri_path),
        ("timing calibration", cal_path),
        ("LM timing calibration", lmcal_path),
        ("protocol_amendment.md", amend_path),
        ("PROTOCOL.md", proto_path),
    ):
        if not p.is_file():
            raise lb.LockboxError(f"{what} is missing: {p}")

    manifests = _load_manifests(man_dir)
    exits_df = pd.read_csv(ex_path)
    rules = r8.freeze_rules(exits_df, margin=margin)
    peri_df = pd.read_csv(peri_path)
    cal = calibrated.load_timing_calibration(cal_path)
    lmcal = r8freeze.load_lm_calibration_r8(lmcal_path)

    changes = parse_changes(changes_md or r8freeze.HOLDOUT_CHANGES)
    configs = lockbox_configs(changes)

    r8_troot = settings.data_root() / "r8" / "timing" / "r8_d1"
    if timing_images is None:
        timing_images = r8_troot / "images"
        if timing_images_subs is None:
            timing_images_subs = r8_troot / "images_subs"
    timing_images = Path(timing_images)
    timing_missions = Path(timing_missions or (r8_troot / "missions"))
    subs_dir = Path(timing_images_subs) if timing_images_subs is not None else None

    warns: list = []
    img_t = load_image_timings(timing_images, subs_dir, warns)
    mis_t = calibrated.load_timing_by_clock(timing_missions, warns, quants=r7freeze.TIMING_QUANTS)
    if not img_t:
        raise lb.LockboxError(f"no usable image timing records in {timing_images}")
    if not mis_t:
        raise lb.LockboxError(f"no usable mission timing records in {timing_missions}")

    timed = usable_timings(configs, img_t, changes)
    all_recs = [*img_t.values(), *mis_t.values()]
    latest_utc = r8freeze.check_24h_timing_separation(all_recs, planned_start)

    h = host()
    profiles, pshas = {}, {}
    missions_dir = settings.HERE.parent / "host" / "missions"
    for name, mhz, _, _, _ in h.MISSIONS4:
        mp = missions_dir / f"{name}.json"
        if not mp.is_file():
            raise lb.LockboxError(f"mission profile missing: {mp}")
        profiles[name] = mission.expand_profile(json.loads(mp.read_text()), mhz, "full", r7freeze.RIG, "swap")
        pshas[name] = _sha(mp)

    amend_txt = amend_path.read_text()
    if not dry_run and amend_txt.strip() in proto_path.read_text():
        raise lb.LockboxError(f"{proto_path} already contains {amend_path.name}")

    cat, der = (None, None)
    if table is None:
        r7.check_pins()
        cat, der = r7._inputs()
        tbl, _ = r8data.build_r8_table((cat, der))
        if lm_table is None:
            _, lm_table = r8data.build_r8_lm((cat, der))
    else:
        tbl = table.copy()

    check_disjoint_r8(tbl, all_candidate_configs(), h.LM_HOLDOUT2, lm_table)
    pf = precomputed_fits or {}
    ctx = r8freeze.fit_ctx_r8(
        tbl, None, rules, calibration=cal, lm_table=lm_table,
        op_graph_dirs=op_graph_dirs,
        nested_p=pf.get("nested_p"),
        slomo_df=pf.get("slomo_df"),
        nest_loco=pf.get("nest_loco"),
        trained_classes=trained_classes,
    )

    cand_models = {(c["model"], int(c["imgsz"])) for c in all_candidate_configs()}
    mis_models = {
        (ph["model"], int(ph["imgsz"]))
        for pr in profiles.values()
        for ph in mission.expand_repeats(pr["phases"])
        if ph["kind"] in mission.MODEL_KINDS
    }
    lockbox6.check_op_graphs(ctx, cand_models | mis_models)

    comp = _resolve_composers(cat, der, tbl, composers, rules)
    pm_path = Path(peak_model_path or (r8.OUT / "peak_model_r8.csv"))
    if pm_path.is_file():
        pm_df = peaks.load_peak_model(pm_path, explicit=True)
    elif cat is not None:
        pm_df, _ = peaks_r8.build_r8_peak_model(cat, r8data.peak_cell_ids(cat), q=rules["peak_q"])
    else:
        raise lb.LockboxError(f"peak model file missing: {pm_path}")

    bundle = {
        "ctx": ctx,
        "load_model": comp["load_model"],
        "swap_model": comp["swap_model"],
        "idle_model": comp["idle_model"],
        "soak_model": comp.get("soak_model"),
        "idle": comp["idle"],
        "offsets": comp.get("offsets"),
        "share": comp["share"],
        "r6_idle": comp.get("r6_idle"),
        "rules": rules,
        "peripheral": peri_df,
        "calibration": {"image": cal, "image_file": _rec(cal_path), "lm": {"path": str(lmcal_path), "sha256": lmcal["sha256"]}},
    }

    train_fams = {tiers.family_of(m) for m in ctx.train_models}
    seen_map = {c["id"]: tiers.family_of(c["model"]) in train_fams for c in configs}
    pred = predict_lockbox(bundle, configs, timed, seen_map, latest_utc)
    mpred, mres, mroles = predict_missions(bundle, profiles, mis_t)
    pk_df = predict_peaks(pred, mres, pm_df, mroles)
    exp_df = expected_vs_frozen(pred, {c["id"]: c for c in configs}, rules)

    mat_path = Path(matrix_path) if matrix_path is not None else Path(h.__file__).resolve()
    rules_text = json.dumps(rules, indent=2, sort_keys=True) + "\n"
    pm_text = pm_df.to_csv(index=False)
    inputs = _input_records(configs, lm_json_p)
    hf_configs = _hf_config_records()
    pins = {                                     # what `lmhold2` pins; the files are written after every check of both freezes has passed
        "peak_model": {"path": str(P["peak_model"]), "sha256": _text_sha(pm_text)},
        "matrix_r8h": _rec(mat_path),
        "hf_configs": hf_configs,
        "manifests_r8": manifests,
        "missions": {n: {"path": f"host/missions/{n}.json", "sha256": sh} for n, sh in sorted(pshas.items())},
        "inputs": inputs,
    }
    # every text this freeze writes is checked for forbidden wording before the first write
    for name, text in (
        (FILES["pred"], pred.to_csv(index=False)),
        (FILES["mission"], mpred.to_csv(index=False)),
        (FILES["peaks"], pk_df.to_csv(index=False)),
        (FILES["expected"], exp_df.to_csv(index=False)),
        (FILES["table"], tbl.to_csv(index=False)),
        (FILES["peak_model"], pm_text),
        (FILES["rules"], rules_text),
        ("protocol amendment", amend_txt),
        ("holdout changes", "\n".join(changes["lines"])),
        ("timing warnings", "\n".join(map(str, warns))),
        ("configs", json.dumps([{k: v for k, v in c.items() if k != "key"} for c in configs], default=str)),
    ):
        r8freeze.check_no_forbidden_wording(text, name)
    return {
        "seed": seed,
        "margin": float(margin),
        "planned_start": planned_start,
        "latest_timing_utc": latest_utc,
        "dry_run": dry_run,
        "out": out_dir,
        "P": P,
        "rules": rules,
        "table": tbl,
        "peak_model": pm_df,
        "peripheral": peri_df,
        "peri_path": peri_path,
        "ex_path": ex_path,
        "cal_path": cal_path,
        "lmcal_path": lmcal_path,
        "amend_path": amend_path,
        "proto_path": proto_path,
        "matrix_path": mat_path,
        "lm_json_path": lm_json_p,
        "manifests": manifests,
        "changes": changes,
        "configs": configs,
        "profiles": profiles,
        "pshas": pshas,
        "timed": timed,
        "mis_t": mis_t,
        "timing_images": timing_images,
        "timing_missions": timing_missions,
        "warns": warns,
        "bundle": bundle,
        "pred": pred,
        "mission": mpred,
        "peaks": pk_df,
        "expected": exp_df,
        "inputs": inputs,
        "hf_configs": hf_configs,
        "pins": pins,
        "rules_text": rules_text,
        "peak_model_text": pm_text,
        "rules_rec": {"path": str(P["rules"]), "sha256": _text_sha(rules_text)},
        "timing_images_subs": subs_dir,
    }


def write_freeze(prep: dict) -> dict:
    """Write all frozen lockbox-7 CSVs, pickles, and `lockbox7_frozen.json`."""
    out_dir: Path = prep["out"]
    out_dir.mkdir(parents=True, exist_ok=True)
    P = prep["P"]

    prep["table"].to_csv(P["table"], index=False)
    P["peak_model"].write_text(prep["peak_model_text"])
    P["rules"].write_text(prep["rules_text"])
    prep["pred"].to_csv(P["pred"], index=False)
    prep["mission"].to_csv(P["mission"], index=False)
    prep["peaks"].to_csv(P["peaks"], index=False)
    prep["expected"].to_csv(P["expected"], index=False)

    models_dir = (out_dir.parent / "models") if prep["dry_run"] else None
    bundle = {
        **prep["bundle"],
        "peak_model_file": _rec(P["peak_model"]),
        "peripheral_file": _rec(prep["peri_path"]),
        "inputs": prep["inputs"],
    }
    records = r8freeze.save_bundle_r8(bundle, models_dir=models_dir)

    man = {
        "schema": SCHEMA,
        "dry_run": prep["dry_run"],
        "seed": prep["seed"],
        "frozen_at_ns": time.time_ns(),
        "margin": prep["margin"],
        "prereg_commit": r8.PREREG_COMMIT,
        "planned_start": prep["planned_start"],
        "latest_timing_utc": prep["latest_timing_utc"],
        "p7_2_status": "pending",
        **records,
        "rules_json": _rec(P["rules"]),
        "table": {
            **_rec(P["table"]),
            "n_configs": int(len(prep["table"])),
            "n_models": int(prep["table"]["base_model"].nunique()),
        },
        "exit_checks": _rec(prep["ex_path"]),
        "protocol_amendment": _rec(prep["amend_path"]),
        "matrix_r8h": _rec(prep["matrix_path"]),
        "manifests_r8": prep["manifests"],
        "hf_configs": prep["hf_configs"],
        "holdout_changes": {
            **(_rec(r8freeze.HOLDOUT_CHANGES) if r8freeze.HOLDOUT_CHANGES.is_file() else {"path": str(r8freeze.HOLDOUT_CHANGES), "sha256": None}),
            "lines": prep["changes"]["lines"],
        },
        "timing": {
            "images": {
                "dir": str(prep["timing_images"]),
                "subs_dir": None if prep["timing_images_subs"] is None else str(prep["timing_images_subs"]),
                "files": {
                    f"{(k[0][0] if isinstance(k[0], tuple) else k[0])}|{(k[0][1] if isinstance(k[0], tuple) else k[1])}|{(k[0][2] if isinstance(k[0], tuple) else k[2])}|{v.clock_mhz}": {
                        "path": v.source, "sha256": v.sha256, "started_utc": v.started_utc
                    }
                    for k, v in sorted(prep["timed"].items())
                },
            },
            "missions": {
                "dir": str(prep["timing_missions"]),
                "files": {
                    f"{(k[0][0] if isinstance(k[0], tuple) else k[0])}|{(k[0][1] if isinstance(k[0], tuple) else k[1])}|{(k[0][2] if isinstance(k[0], tuple) else k[2])}|{v.clock_mhz}": {
                        "path": v.source, "sha256": v.sha256, "started_utc": v.started_utc
                    }
                    for k, v in sorted(prep["mis_t"].items())
                },
            },
            "warnings": prep["warns"],
        },
        "calibration_files": {"image": _rec(prep["cal_path"]), "lm": _rec(prep["lmcal_path"])},
        "configs": [{k: v for k, v in c.items() if k != "key"} for c in prep["configs"]],
        "missions": {
            n: {"path": f"host/missions/{n}.json", "sha256": h}
            for n, h in sorted(prep["pshas"].items())
        },
        "predictions": {k: _rec(P[k]) for k in ("pred", "mission", "peaks", "expected")},
        "code": checks.code_pin(),
    }
    man_text = json.dumps(man, indent=2, sort_keys=True, default=str) + "\n"
    r8freeze.check_no_forbidden_wording(man_text, P["manifest"].name)
    P["manifest"].write_text(man_text)

    if not prep["dry_run"]:
        runlog.append({
            "command": "lockbox7-freeze",
            "seed": prep["seed"],
            "margin": prep["margin"],
            "manifest_sha256": _sha(P["manifest"]),
            "predictions_sha256": _sha(P["pred"]),
            "mission_predictions_sha256": _sha(P["mission"]),
            "n_rows": len(prep["pred"]),
            "n_mission_rows": len(prep["mission"]),
        })
    return {
        "pred": prep["pred"],
        "mission": prep["mission"],
        "peaks": prep["peaks"],
        "expected": prep["expected"],
        "manifest": man,
        "rules": prep["rules"],
        "out": out_dir,
    }


def freeze(**kwargs) -> dict:
    """Validate, build, and write the frozen lockbox-7 / mission-4 R8 artifacts."""
    return write_freeze(prepare_freeze(**kwargs))


# ------------------------------------------------------------------ score (Task 12): holdout 2 is scored once, after the freeze

SCORE_OUT = r8.OUT                                              # where the score files and lockbox7.md go (reports/r8); tests monkeypatch it
EXCLUSIONS = settings.HERE.parent / "host" / "r8_exclusions.json"   # optional, same shape as p7_exclusions.json; absent means no exclusions
REPORT_NAME = "lockbox7.md"
PHASE_SCORES = "mission4_phase_scores.csv"
SCORE_SOURCES = (HOLDOUT, MISSION_HOLDOUT)
FRAME_NAMES = ("energy", "missions", "peaks", "refusals", "exploratory")


def _bundle(manifest) -> dict:
    """The frozen R8 bundle (seam: tests replace it)."""
    return r8freeze.load_bundle_r8(manifest)


def _catalogue() -> pd.DataFrame:
    return data.catalogue()


def _check_manifest_files(man: dict, frozen: Path) -> None:
    """LockboxError when a frozen prediction file, rules.json or a mission profile differs from the manifest's sha256."""
    for k in ("pred", "mission", "peaks", "expected"):
        if _sha(frozen / FILES[k]) != man["predictions"][k]["sha256"]:
            raise lb.LockboxError(f"{frozen / FILES[k]} changed since the freeze")
    if _sha(frozen / FILES["rules"]) != man["rules_json"]["sha256"]:
        raise lb.LockboxError(f"{frozen / FILES['rules']} changed since the freeze")
    for n, rec in man["missions"].items():
        if _sha(settings.HERE.parent / rec["path"]) != rec["sha256"]:
            raise lb.LockboxError(f"mission profile {rec['path']} changed since the freeze")


def image_truth_r8(cells: pd.DataFrame, der: pd.DataFrame, qc_df: pd.DataFrame) -> pd.DataFrame:
    """`lockbox6.image_truth` per clock, with a `cpu_mhz` column: lockbox 7 holds one (model, imgsz, quant) at two clocks (T01 / T02, T04 /
    T05), which R7's truth (keyed without the clock) would pool."""
    frames = []
    for mhz, g in cells.groupby(cells["cpu_mhz"].astype(int), sort=True) if len(cells) else []:
        t = lockbox6.image_truth(g.reset_index(drop=True), der, qc_df)
        t.insert(3, "cpu_mhz", int(mhz))
        frames.append(t)
    if not frames:
        return pd.DataFrame(columns=["base_model", "imgsz", "quant", "cpu_mhz", "config_key", "n_cells", "cell_ids", "energy_mJ", "latency_ms", "mean_P_W"])
    return pd.concat(frames, ignore_index=True)


def energy_frame_r8(pred: pd.DataFrame, truth: pd.DataFrame, holdout: str = HOLDOUT) -> pd.DataFrame:
    """`lockbox6.energy_frame` with each prediction row matched to the truth of its own clock (`image_truth_r8`); rows keep the frozen order."""
    parts = []
    for mhz, p in pred.groupby(pred["cpu_mhz"].astype(int), sort=False):
        t = truth[truth["cpu_mhz"].astype(int) == int(mhz)] if len(truth) else truth
        e = lockbox6.energy_frame(p, t, holdout)
        e.index = p.index
        parts.append(e)
    return pd.concat(parts).sort_index().reset_index(drop=True)[lockbox6.ENERGY_COLS]


def recompute_tiers_r8(bundle: dict, man: dict, pred: pd.DataFrame, mpred: pd.DataFrame, timing_images=None, timing_missions=None) -> tuple[dict, dict]:
    """({(id, request): tier}, {(profile, request): mission tier}) recomputed from the frozen bundle and the timing files the manifest names (every
    file's sha256 is checked against the record): the freeze's own `predict_per_image_r8` per configuration and request and `predict_mission_r8` per
    profile and request, with the freeze's pairing of a request with its timing records (`predict_lockbox`, `predict_missions`)."""
    ctx, rules = bundle["ctx"], bundle["rules"]
    img_dir = Path(timing_images or man["timing"]["images"]["dir"])
    subs_dir = None if timing_images is not None else man["timing"]["images"].get("subs_dir")      # the folder the freeze read C06 etc. from
    mis_dir = Path(timing_missions or man["timing"]["missions"]["dir"])
    warns: list = []
    img_t = load_image_timings(img_dir, subs_dir, warns)
    mis_t = calibrated.load_timing_by_clock(mis_dir, warns, quants=r7freeze.TIMING_QUANTS)
    for grp, t in (("images", img_t), ("missions", mis_t)):
        want = {k: v["sha256"] for k, v in man["timing"][grp]["files"].items() if v.get("sha256")}
        got = {f"{(k[0][0] if isinstance(k[0], tuple) else k[0])}|{(k[0][1] if isinstance(k[0], tuple) else k[1])}|{(k[0][2] if isinstance(k[0], tuple) else k[2])}|{v.clock_mhz}": v.sha256
               for k, v in t.items()}
        bad = sorted(k for k, h in want.items() if got.get(k) != h)
        if bad:
            raise lb.LockboxError(f"timing files of {bad} changed since the freeze")
    cfg: dict = {}
    for r in pred.drop_duplicates(["id", "request"]).itertuples():
        key = (r.model, int(r.imgsz), r.quant)
        rec = _lookup_timing(img_t, key, int(r.cpu_mhz)) if r.request == "timed" else None
        _, _, tier_map, _ = r8freeze.predict_per_image_r8(ctx, [key], int(r.cpu_mhz), rules, {key: rec} if rec is not None else {}, r.request)
        cfg[(r.id, r.request)] = tier_map[key].tier
    mis: dict = {}
    clocks = {n: int(mhz) for n, mhz, *_ in host().MISSIONS4}
    for name in sorted(set(mpred["profile"])):
        mp = settings.HERE.parent / man["missions"][name]["path"]
        prof = mission.expand_profile(json.loads(mp.read_text()), clocks[name], "full", r7freeze.RIG, "swap")
        prof_t = {(k[0] if isinstance(k[0], tuple) else k): v for k, v in mis_t.items() if int(v.clock_mhz) == clocks[name]}
        for request in ("spec", "timed"):
            res = r8freeze.predict_mission_r8(prof, bundle, prof_t, request)
            mis[(name, request)] = res["mission_tier"] or tiers.REFUSE
    return cfg, mis


def _record_times(man: dict) -> tuple[dict, dict]:
    """({"model|imgsz|quant|mhz": started_utc} of the image timing records, {mhz: latest started_utc} of the mission timing records) the freeze pinned."""
    img = {k: v["started_utc"] for k, v in man["timing"]["images"]["files"].items()}
    mis: dict = {}
    for k, v in man["timing"]["missions"]["files"].items():
        mhz = int(k.rsplit("|", 1)[1])
        if mhz not in mis or r8score._utc(v["started_utc"]) > r8score._utc(mis[mhz]):
            mis[mhz] = v["started_utc"]
    return img, mis


def score(seed: int, allow_code_change: bool = False, out=None, frozen=None) -> dict:
    """Score lockbox 7 and mission 4 once. Reads the frozen files of `frozen` (default `OUT`) and the measured cells (`host/r8_exclusions.json`
    honoured), writes the five frames, `lockbox7_score_meta.json`, `mission4_phase_scores.csv` and `lockbox7.md` to `out` (default `SCORE_OUT`)
    through a temporary folder, the report last, so a crash leaves nothing.

    Order: report absent, the freeze manifest, the frozen files' sha256, the code pin, the cells, every cell started after the freeze manifest time
    (the cells are measured after the freeze; no sealed measurement exists in R8), the frozen tiers recomputed (refusal correctness), QC, frames.
    `role` and `tier` are the frozen ones, never re-derived from a number; a mission that is long, refused or exploratory is scored as it was
    frozen. The P7-2 status of a timed row is computed here: `met` when its timing record started at least 24 h before the first holdout-2 cell of
    the set, `not met` otherwise, `not applicable` for a request that used no record.

    The code pin (`lockbox_checks.check_code`) covers every analytics `*.py`, uv.lock, pyproject.toml and config.toml: the freeze must be made
    after the last analytics code commit, or this refuses (or, with `allow_code_change`, labels EVERY output exploratory)."""
    out, frozen = Path(out or SCORE_OUT), Path(frozen or OUT)
    if (out / REPORT_NAME).exists():
        raise lb.LockboxError(f"{out / REPORT_NAME} exists: lockbox 7 is scored once")
    man_path = frozen / FILES["manifest"]
    if not man_path.is_file():
        raise lb.LockboxError(f"{man_path} does not exist: freeze lockbox 7 first")
    man = json.loads(man_path.read_text())
    _check_manifest_files(man, frozen)
    code = checks.check_code(man["code"], allow_code_change)
    label, exploratory = r8score.label_of(code)
    bundle = _bundle(man_path)
    pred, mpred, ppred = (pd.read_csv(frozen / FILES[k]) for k in ("pred", "mission", "peaks"))
    cat = _catalogue()
    ex_map, ex_rec = r8score.load_exclusions_checked(EXCLUSIONS, cat, SCORE_SOURCES)
    cells = lockbox6.holdout_cells(cat, SCORE_SOURCES, ex_map)
    excluded = cells.attrs["excluded"]
    for s in SCORE_SOURCES:
        if cells[cells["source"] == s].empty:
            raise lb.LockboxError(f"no {s} cells under {settings.data_root() / s / 'cells'}")
    r8score.check_started_after(lockbox6.holdout_cells(cat, SCORE_SOURCES, ()), man["frozen_at_ns"])      # every holdout-2 cell, excluded ones too
    first = r8score.first_cell_utc(cells)
    img_utc, mis_utc = _record_times(man)
    clocks = {n: int(mhz) for n, mhz, *_ in host().MISSIONS4}
    pred = r8score.relabel(pred, lambda r: img_utc.get(f"{r['model']}|{int(r['imgsz'])}|{r['quant']}|{int(r['cpu_mhz'])}"), first)
    mpred = r8score.relabel(mpred, lambda r: mis_utc.get(clocks.get(r["profile"])), first, key=("profile", "request"))
    der = derive.derive_all(cells)
    cfg_tiers, mis_tiers = recompute_tiers_r8(bundle, man, pred, mpred)
    lockbox6.refusal_check(pred, cfg_tiers)
    lockbox6.refusal_check(mpred.rename(columns={"profile": "id"}), {(k[0], k[1]): v for k, v in mis_tiers.items()})
    mrole = {(r.profile, r.request): ("gated" if (mpred[(mpred["profile"] == r.profile) & (mpred["request"] == r.request)]["role"] == "gated").any() else "exploratory")
             for r in mpred.drop_duplicates(["profile", "request"]).itertuples()}
    lockbox6.peak_check(ppred, {**cfg_tiers, **mis_tiers}, {**{(r.id, r.request): r.role for r in pred.itertuples()}, **mrole})
    qc_df = lockbox6.holdout_qc(cells, der)
    li, mi = cells[cells["source"] == HOLDOUT].reset_index(drop=True), cells[cells["source"] == MISSION_HOLDOUT].reset_index(drop=True)
    li_s, mi_s = lockbox6.scorable(li, qc_df), lockbox6.scorable(mi, qc_df, peripheral_filters=True)
    dropped = li_s.attrs["dropped"] + mi_s.attrs["dropped"]
    truth = image_truth_r8(li_s, der, qc_df)
    energy = energy_frame_r8(pred, truth, HOLDOUT)
    missions = lockbox6.mission_frame(mi_s, mpred, MISSION_HOLDOUT)
    phases = lockbox6.phase_frame(mi_s, mpred, MISSION_HOLDOUT)
    status = {(r.id, r.request): r.p7_2_status for r in pred.itertuples()}
    status.update({(r.profile, r.request): r.p7_2_status for r in mpred.drop_duplicates(["profile", "request"]).itertuples()})
    imgc = lockbox6._image_cells(li_s, pred)
    pk_i = lockbox6.peak_frame(imgc, ppred[ppred["holdout"] == HOLDOUT], lockbox6.IMAGE_PEAK_LABELS, HOLDOUT)
    mg = dict(zip(missions["mission"], missions["group"]))
    mic = mi_s.assign(pred_id=[lockbox6._mission_name(p) for p in mi_s["path"]], group=[mg.get(lockbox6._mission_name(p), "") for p in mi_s["path"]])
    pk_m = lockbox6.peak_frame(mic, ppred[ppred["holdout"] == MISSION_HOLDOUT], lockbox6.MISSION_PEAK_LABELS, MISSION_HOLDOUT)
    pk_m["group"] = [g or mg.get(i, "") for g, i in zip(pk_m["group"], pk_m["id"])]
    pk_i["group"] = [g or dict(zip(pred["id"], pred["group"])).get(i, "") for g, i in zip(pk_i["group"], pk_i["id"])]
    peaks_df = pd.concat([pk_i, pk_m], ignore_index=True)
    peaks_df["p7_2_status"] = [status.get((i, r), "") for i, r in zip(peaks_df["id"], peaks_df["request"])]
    frames = {"energy": energy, "missions": missions, "peaks": peaks_df, "refusals": lockbox6.refusal_frame(energy, missions),
              "exploratory": lockbox6.exploratory_frame(energy)}
    text = render(frames, truth, phases, man, label, dropped, excluded, qc_df, ex_rec)
    r8score.check_report_wording(text, REPORT_NAME)
    r8score.publish(out, frames, "lockbox7", {"lockbox7_score_meta.json": r8score.meta_json(label, exploratory, code, ex_rec), PHASE_SCORES: phases}, REPORT_NAME, text)
    runlog.append({"command": "lockbox7-score", "seed": seed, "label": label, "n_cells": len(cells), "n_scored_image_cells": len(li_s),
                   "n_scored_mission_cells": len(mi_s), "n_dropped": len(dropped), "n_excluded": len(excluded), "manifest_sha256": _sha(man_path)})
    return {**frames, "truth": truth, "phases": phases, "label": label, "report": text, "dropped": dropped}


def _flag_table(frames: dict, man: dict) -> str:
    import lockbox2 as lb2
    fr = {k: frames[k] for k in ("energy", "missions", "peaks")}
    fl = tiers.split_flags({**fr, "scored": {"lockbox7"}, "llm_calibrated_enabled": bool(man["rules"]["llm_calibrated_enabled"]), "frozen_m": man["margin"]},
                           man["margin"], man["margin"], holdout_sets=("lockbox7", "lmhold2"))
    rows = [{"flag": k, "ready": r["ready"], "gate": g["gate"], "passed": g["passed"], "value": g["value"]} for k, r in fl.items() for g in r["gates"]]
    return lb2._md(pd.DataFrame(rows))


def render(frames: dict, truth: pd.DataFrame, phases: pd.DataFrame, man: dict, label: str, dropped: list, excluded: list, qc_df, exclusions: dict | None = None) -> str:
    """lockbox7.md: header (measured after the freeze), truth, energy per request and tier, missions, peaks, refusals with their exploratory ape,
    wide-band coverage, the P7-2 status of the gated rows, phase-kind errors and the lockbox-7-only flags (the LLM holdout is a separate report)."""
    import lockbox2 as lb2
    en, ms, pk = frames["energy"], frames["missions"], frames["peaks"]

    def agg(df, ape, cov, by):
        rows = []
        for k, g in df.groupby(by, sort=True):
            k = k if isinstance(k, tuple) else (k,)
            a = g[ape].astype(float)
            rows.append({**dict(zip(by, k)), "rows": len(g), "gated": int((g["role"] == "gated").sum()),
                         "median_ape": float(a.median()) if a.notna().any() else float("nan"), "max_ape": float(a.max()) if a.notna().any() else float("nan"),
                         "coverage": float(g[cov].dropna().astype(bool).mean()) if g[cov].notna().any() else float("nan")})
        return pd.DataFrame(rows)
    wide = en[(en["tier"] == tiers.WIDE) & en["covered"].notna()]
    gated = pd.concat([en[en["role"] == "gated"], ms[(ms["role"] == "gated") & (ms["cell_id"] != "")]])
    p7 = gated["p7_2_status"].astype(str).replace("", "none").value_counts() if len(gated) else pd.Series(dtype=int)
    head = r8score.header(label, "Lockbox 7 and mission holdout 4 (R8)", man, "Vision (lockbox7) and missions M4A-M4L (mission4)")
    L = [head + "Excluded by `host/r8_exclusions.json`: " + (", ".join(excluded) or "none") + ". Dropped (not QC-primary, alignment, P5 filters): "
         + ("; ".join(f"{c} ({w})" for c, w in dropped) or "none") + ".\n"
         + (r8score.exclusions_line(exclusions) if exclusions is not None else ""),
         "## Truth (mean energy per image over the scorable cells)\n\n" + lb2._md(truth.drop(columns=["cell_ids"], errors="ignore")),
         "## Energy, per request and tier (percent in APE)\n\n" + lb2._md(agg(en, "ape", "covered", ["request", "tier"]), pct=("median_ape", "max_ape", "coverage")),
         "## Missions, per request and tier\n\n" + lb2._md(agg(ms[ms["cell_id"] != ""], "ape", "covered", ["request", "tier"]), pct=("median_ape", "max_ape", "coverage")),
         "## Peaks, per request and tier (coverage = measured peak inside the envelope)\n\n"
         + lb2._md(pk.groupby(["request", "tier"]).agg(rows=("id", "size"), coverage=("covered", lambda x: float(x.dropna().astype(bool).mean())
                                                                                         if x.notna().any() else float("nan"))).reset_index(), pct=("coverage",)),
         "## Refusals (frozen reason; exploratory APE of the unrestricted prediction: what the refusal avoided)\n\n"
         + lb2._md(frames["refusals"].drop(columns=["holdout"]), pct=("ape_unrestricted",)),
         "## Wide-tier band coverage (exploratory, never gated)\n\n"
         + (f"{int(wide['covered'].astype(bool).sum())} of {len(wide)} wide rows have the truth inside the widened band.\n" if len(wide) else "_no scored wide rows_\n"),
         "## P7-2 status of the gated rows (24 h between the timing record and the first holdout-2 cell; carried, nothing excluded)\n\n"
         + ("".join(f"- {k}: {v} rows\n" for k, v in p7.items()) or "_no gated rows_\n"),
         "## Phase-kind errors (mission cells; percent)\n\n"
         + "".join(f"### {r} request\n\n" + lb2._md(lockbox4.kind_table(phases[phases["request"] == r]), pct=("median_ape",)) + "\n" for r in ("spec", "timed")),
         "## Flags from lockbox 7 alone (the LLM holdout is a separate report; `cli.py battery-ready --round r8` reads every score file)\n\n" + _flag_table(frames, man)]
    return "\n".join(L)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="R8 lockbox-7 / mission-4 freeze")
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze", help="freeze lockbox-7 predictions before measurement")
    f.add_argument("--planned-start", required=True)
    f.add_argument("--margin", type=float, default=0.25)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--dry-run", action="store_true")
    q = sub.add_parser("score", help="score the frozen holdout-2 vision and mission-4 predictions against the measured cells (once)")
    q.add_argument("--allow-code-change", action="store_true", help="score although the code changed since the freeze (outputs say EXPLORATORY)")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "freeze":
        freeze(planned_start=args.planned_start, margin=args.margin, seed=args.seed, dry_run=args.dry_run)
        return 0
    if args.cmd == "score":
        try:
            res = score(settings.seed(), args.allow_code_change)
        except (lb.LockboxError, ValueError, OSError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(res["label"])
        print(f"scored -> {SCORE_OUT}; flags: cli.py battery-ready --round r8")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
