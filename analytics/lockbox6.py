"""Lockbox 6 and mission holdout 3 (R7 Phase 7): the freeze. Pre-registered in docs/superpowers/plans/2026-12-04-r7-phase7.md (P7-1 ... P7-6),
host/matrix_v8.py (LOCKBOX6, SUBSTITUTES, MISSION3) and host/missions/M3{A,B,C}.json.

`freeze` fits the R7 bundle once on the frozen training table (`r7freeze.build_frozen_table`: the R7 table plus lockbox 5, post-fix data only),
quotes every lockbox-6 configuration (spec and timed) and every mission-3 profile (spec and timed) with it, and writes everything P7-3 lists to
reports/r7/frozen/: rules.json, mode_a_configs_r7f.csv, lockbox6_predictions.csv, mission3_predictions.csv, peak_predictions.csv,
peak_model_r7.csv, expected_vs_frozen_tiers.csv and lockbox6_frozen.json (every model pickle, input file and prediction file with its sha256;
`r7freeze.load_bundle` refuses a bundle whose record or file is missing or changed). It appends `r7freeze.protocol_amendment` to PROTOCOL.md.

Ruling 82 (sealed measurement): the holdout Monsoon cells were measured before the freeze and their data stays sealed on the EliteBook, so no
lockbox6 / mission3 cell may exist under the data root here; the freeze refuses if one does, if any frozen output exists, if an input is missing
or if the amendment input lacks the sealed manifest sha256. Nothing is written before every check and every prediction has succeeded.

Row status (P7-4 / P7-5, no new rule): `tier` is `tiers.tier_of` of the frozen rules (`quote_tier`, what the quote path returns, is the same value:
the quote path and the freeze share `r7freeze.predict_per_image`); `role` is gated only when the tier is calibrated (timed) or blind-supported
(spec); a mission row is also gated only if the mission is complete and every peripheral unit it uses is reproducible (P5-a, per unit). A refused
or capped row carries its unrestricted prediction. A calibrated row of a holdout whose P7-2 status is `not met` or `nominal` carries
`p7_2_status` (Ruling 94): the amendment says such rows are flagged.

  uv run python lockbox6.py freeze --amendment-input FILE.json [--n-jobs 4] [--margin 0.25] [--timing-images DIR] [--timing-missions DIR]
                                   [--calibration PATH] [--lm-calibration PATH] [--sealed-sha SHA256]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

import calibrated
import data
import deploy
import derive
import lm
import lockbox as lb
import lockbox4
import lockbox5
import lockbox_checks as checks
import mission
import mode_a
import mode_a_models as mm
import peaks
import r7
import r7freeze
import runlog
import settings
import tiers

SOURCES = ("lockbox6", "mission3")
HOLDOUT, MISSION_HOLDOUT = "lockbox6", "mission3"
SCHEMA = "r7-p7-lockbox6-freeze-1"
OUT = r7freeze.OUT_FROZEN
PROTOCOL_MD = settings.HERE / "PROTOCOL.md"
PERIPHERAL_CSV = r7.OUT / "peripheral_power.csv"
HOLDOUT_CHANGES = r7freeze.OUT_P7 / "holdout_changes.md"
CALIBRATION = r7freeze.OUT_P7 / "timing_calibration_p7.json"
LM_CALIBRATION = r7freeze.OUT_P7 / "lm_timing_calibration.json"
R6OPS_DIR = lambda: settings.data_root() / "r7" / "timing" / "r6ops_d1"          # noqa: E731 - resolved at call time
TIMING_IMAGES = lambda: settings.data_root() / "r7" / "timing" / "p7_d2" / "images"      # noqa: E731
TIMING_MISSIONS = lambda: settings.data_root() / "r7" / "timing" / "p7_d2" / "missions"  # noqa: E731
MISSIONS = ("M3A", "M3B", "M3C")
MISSION_MHZ = {"M3A": 2400, "M3B": 2000, "M3C": 1500}          # fallback of `mission_clocks` (a test pins it to matrix_v8.MISSION3)
MISSION_FIXED = {"rig": r7freeze.RIG, "fan_mode": "full"}
REGIME, SEEN_REGIME = lockbox4.REGIME, lockbox4.SEEN_REGIME
FILES = {"rules": "rules.json", "table": "mode_a_configs_r7f.csv", "pred": "lockbox6_predictions.csv", "mission": "mission3_predictions.csv",
         "peaks": "peak_predictions.csv", "peak_model": "peak_model_r7.csv", "expected": "expected_vs_frozen_tiers.csv",
         "manifest": "lockbox6_frozen.json"}
PRED_COLS = ["id", "config_key", "model", "imgsz", "cpu_mhz", "quant", "precision", "group", "family", "seen_family", "request", "tier",
             "quote_tier", "reason", "role", "pred", "lo", "hi", "latency_ms", "latency_lo_ms", "latency_hi_ms", "pred_unrestricted",
             "lo_unrestricted", "hi_unrestricted", "latency_unrestricted_ms", "novelty", "threshold", "flagged", "unchecked", "timing_mean_ms",
             "timing_sha256", "p7_2_status", "change"]
MISSION_PRED_COLS = [*lockbox4.MISSION_COLS, "request", "tier", "quote_tier", "group", "role", "complete", "p7_2_status"]
PEAK_COLS = ["holdout", "id", "model", "request", "tier", "role", "mean_W", "r_max_1ms", "r_p99_10ms", "family", "pred_peak_W", "p99_W",
             "peak_A_5V1", "peak_phase", "note"]
EXPECTED_COLS = ["id", "request", "expected", "frozen_tier", "match"]
ID_MENTION = re.compile(r"\bL(?:0[1-9]|1\d|20)\b", re.I)                  # a lockbox-6 id L01 .. L20 anywhere in a line
CHANGE_FORMS = re.compile(r"^(?:(substitute)\s+(L\d\d)\s+by\s+\S|(drop)\s+(L\d\d)\b|(no\s+timing)\s+file\s+for\s+(L\d\d)\b)", re.I)


# ------------------------------------------------------------------ small helpers

def cells_exist(sources=SOURCES) -> bool:
    """True when `<data root>/<source>/cells` holds a cell of lockbox6 or mission3 (Ruling 82: the sealed data is not on this machine)."""
    return lockbox4.cells_exist(sources)


def _sha(p) -> str:
    return runlog.file_hash(p)


def _rec(p) -> dict:
    return {"path": str(p), "sha256": _sha(p)}


def _host():
    """host/matrix_v8 by path (as `r7freeze._load_lockbox6`)."""
    host = str(settings.HERE.parent / "host")
    sys.path.insert(0, host)
    try:
        import matrix_v8
        return matrix_v8
    finally:
        sys.path.remove(host)


def mission_clocks() -> dict:
    """{profile: MHz} of host/matrix_v8.py MISSION3. An import error is raised, not hidden (`MISSION_MHZ` is only the test pin of the same values)."""
    return {n: int(m) for n, m, _ in _host().MISSION3}


def load_profile_file(name: str, clock: int) -> tuple:
    """(analytics profile of host/missions/<name>.json at `clock` with swap phases, its sha256)."""
    p = lockbox4.MISSION_DIR / f"{name}.json"
    if not p.is_file():
        raise lb.LockboxError(f"mission profile {p} is missing")
    return mission.expand_profile(json.loads(p.read_text()), clock, MISSION_FIXED["fan_mode"], MISSION_FIXED["rig"], "swap"), _sha(p)


def _clean_change_line(line: str) -> str:
    """One markdown line without its decoration: bold and code marks removed, leading `|`, `-`, `*`, `+`, `>` and blanks stripped, a trailing `|`
    (table row) stripped. Inner text, the reason included, is kept."""
    s = line.replace("**", "").replace("__", "").replace("`", "")
    return re.sub(r"^[\s|>*+\-]+", "", s).strip().rstrip("|").strip()


def parse_changes(path) -> dict:
    """{"lines": [text], "substitute": {id}, "drop": {id}, "no_timing": {id}} of holdout_changes.md (absent file: nothing), parsed per line.
    The controller (Task 15) writes one change per line, as a plain line, a markdown bullet (`-`, `*`), with bold, or as a table row (a
    leading `|` is stripped), case-insensitive, the reason after the id free text:

        substitute L07 by <model> \u2014 <reason>
        drop L13 \u2014 <reason>
        no timing file for L11 \u2014 <reason>

    `lines` keeps each such line whole (reason included, decoration removed). A line that mentions an id L01 .. L20 and matches none of the
    forms (or names an id outside L01 .. L20 in a form) raises LockboxError, so nothing is silently ignored; a line with no id is prose. A
    substitution does not excuse a missing timing file: only `no timing file for <id>` does (`usable_timings`)."""
    p = Path(path)
    out = {"lines": [], "substitute": set(), "drop": set(), "no_timing": set()}
    if not p.is_file():
        return out
    valid = {c[0] for c in r7freeze.LOCKBOX6}
    for raw in p.read_text().splitlines():
        line = _clean_change_line(raw)
        m = CHANGE_FORMS.match(line)
        if not m:
            if ID_MENTION.search(line):
                raise lb.LockboxError(f"holdout_changes.md line {raw.strip()!r} mentions a lockbox-6 id but is none of the forms "
                                      "`substitute Lnn by <model> - <reason>`, `drop Lnn - <reason>`, `no timing file for Lnn - <reason>`")
            continue
        kind, uid = next((g, m.group(i + 2).upper()) for i, g in enumerate(m.groups()) if i % 2 == 0 and g)
        if uid not in valid:
            raise lb.LockboxError(f"holdout_changes.md line {raw.strip()!r}: {uid} is not a lockbox-6 id")
        out["no_timing" if kind.lower() == "no timing" else kind.lower()].add(uid)
        out["lines"].append(line)
    return out


def lockbox_configs(changes: dict) -> list:
    """The configurations actually run: LOCKBOX6 with every listed drop removed and every listed substitution replaced (the id keeps its slot).
    [{id, model, imgsz, mhz, quant, group, change, key}]. LockboxError for a substitution with no pre-registered substitute."""
    sub = _host().SUBSTITUTES
    bad = sorted(changes["substitute"] - set(sub))
    if bad:
        raise lb.LockboxError(f"holdout_changes.md substitutes {bad}, which have no pre-registered substitute (P7-1)")
    out = []
    for uid, _run, short, imgsz, mhz, variant, group in r7freeze.LOCKBOX6:
        change = ""
        if uid in changes["drop"]:
            continue
        if uid in changes["substitute"]:
            _run, short, imgsz, mhz, variant = sub[uid]
            change = f"substitute {uid}"
        quant = r7freeze.QUANT_OF_VARIANT[variant]
        out.append({"id": uid, "model": short, "imgsz": int(imgsz), "mhz": int(mhz), "quant": quant, "group": group, "change": change,
                    "key": (short, int(imgsz), quant)})
    return out


def all_candidate_configs() -> list:
    """Every lockbox-6 configuration and every pre-registered substitute (leak, family and op-graph checks cover all of them)."""
    out = lockbox_configs({"substitute": set(), "drop": set(), "no_timing": set()})
    for uid, (_run, short, imgsz, mhz, variant) in sorted(_host().SUBSTITUTES.items()):
        quant = r7freeze.QUANT_OF_VARIANT[variant]
        out.append({"id": uid, "model": short, "imgsz": int(imgsz), "mhz": int(mhz), "quant": quant, "group": "", "change": f"substitute {uid}",
                    "key": (short, int(imgsz), quant)})
    return out


# ------------------------------------------------------------------ refusals

def check_leaks_and_families(t: pd.DataFrame, configs=None) -> dict:
    """LockboxError when a lockbox-6 (base_model, imgsz, precision) is in the training table `t` or `family_of` over it disagrees with
    `r7freeze.SEEN_FAMILY_PREREG`. {id: seen_family} of the primary configurations."""
    configs = all_candidate_configs() if configs is None else configs
    have = set(zip(t["base_model"], t["imgsz"].astype(int), t["precision"]))
    leaked = sorted(f"{c['id']} {c['model']}@{c['imgsz']}" for c in configs
                    if (c["model"], c["imgsz"], tiers.precision_of_quant(c["quant"])) in have)
    if leaked:
        raise lb.LockboxError(f"lockbox-6 configurations in the frozen training table: {leaked}")
    fams = {mm.family_of(m) for m in set(t["base_model"])}
    seen, bad = {}, {}
    for c in configs:                       # per configuration: a substitute (same id) never masks its primary
        v = mm.family_of(c["model"]) in fams
        if r7freeze.SEEN_FAMILY_PREREG.get(c["id"]) != v:
            bad[f"{c['id']} {c['model']}"] = v
        if not c["change"]:
            seen[c["id"]] = v
    if bad:
        raise lb.LockboxError(f"family labels differ from the pre-registration (P7-1 SEEN_FAMILY_PREREG): {bad}; the training table holds "
                              f"families {sorted(fams)}")
    return seen


def lm_train_stems(path=None) -> tuple:
    """The training LM stems of lm_model.json: the models of the gated rows of the lm_table.csv it names (sorted)."""
    path = Path(lm.R7_LM_JSON if path is None else path)
    meta = json.loads(path.read_text())
    t = pd.read_csv(path.parent / meta["lm_table"])
    return tuple(sorted(set(t.loc[t["quant"].isin(meta["gated_quants"]), "model"])))


def check_lm_stems(path=None) -> None:
    """LockboxError unless `r7freeze.LM_TRAIN_STEMS` is the training stems of lm_model.json (Ruling 85 (6))."""
    got = lm_train_stems(path)
    if tuple(sorted(r7freeze.LM_TRAIN_STEMS)) != got:
        raise lb.LockboxError(f"r7freeze.LM_TRAIN_STEMS {sorted(r7freeze.LM_TRAIN_STEMS)} differ from lm_model.json's training stems {list(got)}")


def check_op_graphs(ctx: r7freeze.R7Ctx, models) -> dict:
    """{(model, imgsz): path} of the op graph of every (model, imgsz) in `models`; LockboxError listing those without one (a missing graph would
    silently give an unchecked blind-supported tier)."""
    found, missing = {}, []
    for m, s in sorted(set(models)):
        p = next((Path(d) / f"{m}_{s}.csv" for d in ctx.op_graph_dirs if (Path(d) / f"{m}_{s}.csv").is_file()), None)
        (found.__setitem__((m, s), p) if p else missing.append(f"{m}_{s}"))
    if missing:
        raise lb.LockboxError(f"no op graph for {missing} in {[str(d) for d in ctx.op_graph_dirs]}: the tier would be 'unchecked'")
    return found


def amendment_input(path=None, sealed_sha: str | None = None) -> dict:
    """The amendment inputs the controller supplies (a JSON file): date, sealed_sha, timing_day, cross_day, p7_2 and optionally changes; `sealed_sha`
    overrides the file's. LockboxError for a missing file, a missing, placeholder or non-sha256 sealed sha, or missing keys."""
    d = {}
    if path is not None:
        p = Path(path)
        if not p.is_file():
            raise lb.LockboxError(f"amendment input {p} does not exist")
        d = json.loads(p.read_text())
    if sealed_sha:
        d["sealed_sha"] = sealed_sha
    return validate_amendment(d)


def validate_amendment(d: dict) -> dict:
    """The checks of `amendment_input` on a dict (`freeze(amendment=...)` runs them too): a 64-hex lowercase sealed sha that is not the
    placeholder, and the keys date, timing_day, cross_day, p7_2."""
    s = d.get("sealed_sha")
    if not s or s == r7freeze.SEALED_PLACEHOLDER or not re.fullmatch(r"[0-9a-f]{64}", str(s)):
        raise lb.LockboxError("the sealed-data manifest sha256 is missing, a placeholder or not a sha256 hex digest (M6): pass --sealed-sha or "
                              "sealed_sha in the amendment input")
    miss = [k for k in ("date", "timing_day", "cross_day", "p7_2") if k not in d]
    if miss:
        raise lb.LockboxError(f"amendment input lacks {miss}")
    return d


def p7_2_statuses(inp: dict) -> dict:
    """{holdout: met | nominal | not met} from the amendment input's p7_2 rows (`r7freeze.p7_2_status`); every P7 holdout must have a row."""
    miss = [h for h in r7freeze.P7_HOLDOUTS if h not in {r["holdout"] for r in inp["p7_2"]}]
    if miss:
        raise lb.LockboxError(f"amendment input p7_2 has no row for {miss}")
    return {r["holdout"]: r7freeze.p7_2_status(r["timing_end"], r["monsoon_start"], r["monsoon_end"]) for r in inp["p7_2"]}


# ------------------------------------------------------------------ row status

def role_of(tier: str, request: str) -> str:
    """gated iff the tier is calibrated (timed request) or blind-supported (spec request); everything else is exploratory."""
    return "gated" if tier == (tiers.CALIBRATED if request == "timed" else tiers.BLIND) else "exploratory"


def expected_tiers(uid: str, rules: dict) -> dict:
    """P7-1 "Expected tier of each lockbox-6 configuration under the frozen rules": {request: (label, allowed tiers)}. BS† (blind-supported
    when novelty is off, the MACs are inside the range and >= 99 % of flops are in trained classes, else wide) allows both."""
    n = int(uid[1:])
    a, b = rules["int8_enabled"], rules["vit_supported"]
    bs, cal, wide, ref = (tiers.BLIND, tiers.WIDE), (tiers.CALIBRATED,), (tiers.WIDE,), (tiers.REFUSE,)
    BS = "BS (blind-supported, else wide)"
    if n <= 6 or n in (9, 11, 13):
        return {"spec": (BS, bs) if n <= 6 else ("wide", wide), "timed": ("calibrated", cal)}
    if n in (7, 8):
        return {"spec": (BS, bs), "timed": ("calibrated", cal)} if a else {r: ("refuse", ref) for r in ("spec", "timed")}
    if n in (10, 12, 14):
        return {"spec": ("wide", wide), "timed": ("calibrated", cal)} if a else {r: ("refuse", ref) for r in ("spec", "timed")}
    if n <= 18:
        return {"spec": (BS, bs), "timed": ("calibrated", cal)} if b else {r: ("wide (capped)", wide) for r in ("spec", "timed")}
    if not a:
        return {r: ("refuse", ref) for r in ("spec", "timed")}
    return {"spec": (BS, bs), "timed": ("calibrated", cal)} if b else {r: ("wide (capped)", wide) for r in ("spec", "timed")}


def expected_vs_frozen(pred: pd.DataFrame, rules: dict) -> pd.DataFrame:
    """One row per frozen lockbox-6 row: the P7-1 expectation, the frozen tier and whether it is allowed (a mismatch is reported, not an error)."""
    rows = []
    for r in pred.itertuples():
        label, allowed = expected_tiers(r.id, rules)[r.request]
        rows.append({"id": r.id, "request": r.request, "expected": label, "frozen_tier": r.tier, "match": r.tier in allowed})
    return pd.DataFrame(rows, columns=EXPECTED_COLS)


# ------------------------------------------------------------------ predictions: lockbox 6

def usable_timings(configs: list, timings: dict, changes: dict) -> dict:
    """{key: TimingRecord} of the configurations whose timing record exists at the configuration's clock. LockboxError for a configuration
    without one that holdout_changes.md does not list as `no timing file for <id>` (P7-2; a substitution alone does not excuse it)."""
    ok, missing = {}, []
    for c in configs:
        r = timings.get(c["key"])
        if r is not None and r.clock_mhz == c["mhz"]:
            ok[c["key"]] = r
        elif c["id"] not in changes["no_timing"]:
            missing.append(f"{c['id']} {c['model']}@{c['imgsz']} {c['quant']} {c['mhz']} MHz")
    if missing:
        raise lb.LockboxError(f"no valid timing file for {missing} and holdout_changes.md does not list them as `no timing file for <id>`")
    return ok


def predict_lockbox(bundle: dict, configs: list, timings: dict, seen: dict, p7_2: dict) -> pd.DataFrame:
    """The lockbox-6 predictions (PRED_COLS): every configuration x {spec, timed} (timed only where a timing record exists), quoted by
    `r7freeze.predict_per_image` at the configuration's clock. A refused row has NaN `pred / lo / hi` and its unrestricted prediction."""
    ctx, rules = bundle["ctx"], bundle["rules"]
    rows = []
    for request in ("spec", "timed"):
        for mhz in sorted({c["mhz"] for c in configs}):
            cs = [c for c in configs if c["mhz"] == mhz and (request == "spec" or c["key"] in timings)]
            if not cs:
                continue
            quoted, feats, tier_of, unres = r7freeze.predict_per_image(ctx, [c["key"] for c in cs], mhz, rules,
                                                                       {c["key"]: timings[c["key"]] for c in cs if c["key"] in timings}, request)
            ck = {r7freeze._row_key(r): r.config_key for r in feats.itertuples()}
            for c in cs:
                k, t, u, q = c["key"], tier_of[c["key"]], unres[c["key"]], quoted.get(c["key"])
                nan = float("nan")
                rec = timings.get(k) if request == "timed" else None
                rows.append({
                    "id": c["id"], "config_key": ck[k], "model": c["model"], "imgsz": c["imgsz"], "cpu_mhz": mhz, "quant": c["quant"],
                    "precision": tiers.precision_of_quant(c["quant"]), "group": c["group"], "family": mm.family_of(c["model"]),
                    "seen_family": seen[c["id"]], "request": request, "tier": t.tier, "quote_tier": t.tier, "reason": t.reason,
                    "role": role_of(t.tier, request),
                    "pred": q.e_mJ if q else nan, "lo": q.e_lo_mJ if q else nan, "hi": q.e_hi_mJ if q else nan,
                    "latency_ms": q.t_ms if q else nan, "latency_lo_ms": q.t_lo_ms if q else nan, "latency_hi_ms": q.t_hi_ms if q else nan,
                    "pred_unrestricted": u.e_mJ, "lo_unrestricted": u.e_lo_mJ, "hi_unrestricted": u.e_hi_mJ, "latency_unrestricted_ms": u.t_ms,
                    "novelty": u.novelty, "threshold": ctx.threshold, "flagged": bool(u.flagged), "unchecked": ";".join(t.unchecked),
                    "timing_mean_ms": rec.t_mean_ms if rec else nan, "timing_sha256": rec.sha256 if rec else "",
                    "p7_2_status": p7_2.get(HOLDOUT, "") if t.tier == tiers.CALIBRATED else "", "change": c["change"]})
    out = pd.DataFrame(rows, columns=PRED_COLS)
    if not np.isfinite(out[["pred_unrestricted", "lo_unrestricted", "hi_unrestricted"]].to_numpy(float)).all():
        raise lb.LockboxError("a lockbox-6 row has no finite unrestricted prediction")
    return out


# ------------------------------------------------------------------ predictions: mission 3

def peripheral_reproducible(res: dict, peripheral: pd.DataFrame | None, rules: dict) -> bool:
    """P5-a per unit: every camera / radio phase of the mission resolves to a peripheral row whose unit is reproducible."""
    for ph in res["profile"]["phases"]:
        if ph["kind"] in ("camera", "radio"):
            key = r7freeze.phase_unit_key(peripheral, ph, res["profile"]["cpu_mhz"])
            if key is None or not rules.get("peripheral_reproducible", {}).get(key, False):
                return False
    return True


def predict_missions(bundle: dict, profiles: dict, timings: dict, p7_2: dict) -> tuple:
    """(rows (MISSION_PRED_COLS), {(profile, request): result}) of every mission-3 profile x {spec, timed} by `r7freeze.predict_mission`; the
    mission tier is the quote tier. A mission row is gated only if its tier is the request's gated one, the mission is complete and every
    peripheral unit it uses is reproducible."""
    rules, rows, results = bundle["rules"], [], {}
    for name, prof in profiles.items():
        for request in ("spec", "timed"):
            res = r7freeze.predict_mission(prof, bundle, timings=timings if request == "timed" else None, request=request)
            results[(name, request)] = res
            tier = res["mission_tier"] or "none"
            gated = (role_of(tier, request) == "gated" and bool(res["complete"])
                     and peripheral_reproducible(res, bundle.get("peripheral"), rules))
            for r in lockbox4.mission_rows(name, res):
                rows.append({**r, "request": request, "tier": tier, "quote_tier": tier, "group": res["group"],
                             "role": "gated" if gated else "exploratory", "complete": bool(res["complete"]),
                             "p7_2_status": p7_2.get(MISSION_HOLDOUT, "") if tier == tiers.CALIBRATED else ""})
    out = pd.DataFrame(rows, columns=MISSION_PRED_COLS)
    out["i"] = out["i"].astype("Int64")
    return out, results


def predict_peaks(pred: pd.DataFrame, results: dict, peak_model: pd.DataFrame, mission_roles: dict) -> pd.DataFrame:
    """peak_predictions.csv: per lockbox-6 row, the frozen (else unrestricted) mean power e / t x the family's `r_max_1ms` for kind `infer`;
    per mission x request `mission.mission_peaks`."""
    rows = []
    for r in pred.itertuples():
        e, t = (r.pred, r.latency_ms) if np.isfinite(r.pred) else (r.pred_unrestricted, r.latency_unrestricted_ms)
        ratio = peaks.peak_ratios(peak_model, r.model, "infer")
        w = e / t
        rows.append({"holdout": HOLDOUT, "id": r.id, "model": r.model, "request": r.request, "tier": r.tier, "role": r.role, "mean_W": w,
                     "r_max_1ms": ratio["r_max_1ms"] if ratio else float("nan"), "r_p99_10ms": ratio["r_p99_10ms"] if ratio else float("nan"),
                     "family": ratio["family"] if ratio else "", "pred_peak_W": w * ratio["r_max_1ms"] if ratio else float("nan"),
                     "p99_W": w * ratio["r_p99_10ms"] if ratio else float("nan"), "peak_A_5V1": w * ratio["r_max_1ms"] / mission.SUPPLY_V if ratio else float("nan"),
                     "peak_phase": "", "note": "" if np.isfinite(r.pred) else "unrestricted prediction (refused row)"})
    for (name, request), res in results.items():
        pk = mission.mission_peaks(res, peak_model)
        tier = res["mission_tier"] or "none"
        role = mission_roles[(name, request)]
        rows.append({"holdout": MISSION_HOLDOUT, "id": name, "model": "", "request": request, "tier": tier, "role": role,
                     "mean_W": float("nan"), "r_max_1ms": float("nan"), "r_p99_10ms": float("nan"), "family": "",
                     "pred_peak_W": pk["peak_W"] if pk else float("nan"), "p99_W": pk["p99_W"] if pk else float("nan"),
                     "peak_A_5V1": pk["peak_A_5V1"] if pk else float("nan"), "peak_phase": pk["peak_phase"] if pk else "",
                     "note": "" if pk else "no peak model rows for any phase"})
    return pd.DataFrame(rows, columns=PEAK_COLS)


# ------------------------------------------------------------------ the fits (seams: tests monkeypatch these)

def _load_world() -> tuple:
    """(catalogue, derive rows, frozen table, model descriptor, frozen static table) from the real data."""
    cat = data.catalogue()
    der = derive.derive_all(cat, cache=True)
    t, desc = r7freeze.build_frozen_table((cat, der))
    return cat, der, t, desc, r7freeze.frozen_static_features(cat)


def _qc_ok(cat: pd.DataFrame, der: pd.DataFrame) -> set:
    return r7freeze.frozen_qc_primary(cat, der)


def _threshold() -> float:
    """Novelty threshold: `lockbox.threshold_from_slomo` of the latest ingest run 1 (S-LOMO, energy_mJ, r7 grids) parquet (`r7.latest_run`)."""
    sha = r7.load_table()[2]
    run = r7.latest_run("S-LOMO", "energy_mJ", "r7", sha)
    if run is None:
        raise lb.LockboxError("no S-LOMO energy_mJ mode-a-r7 run (grids r7) of the committed ingest table: the novelty threshold needs it")
    return lb.threshold_from_slomo(pd.read_parquet(run["path"]))


def _fit_all(t: pd.DataFrame, desc_train: pd.DataFrame, desc_new: pd.DataFrame, seed: int, n_jobs: int) -> dict:
    """{(regime, target): mode_a.fit_candidates result} with grids r7.GRIDS_R7: the new-model regime for energy, latency and mean_P_W (the
    calibrated tier's power) on `desc_new`, the seen-model regime for energy and latency on `desc_train`; AUTO_R6 selections."""
    jobs = [(REGIME, tg, desc_new) for tg in ("energy_mJ", "latency_ms", "mean_P_W")] + [(SEEN_REGIME, tg, desc_train) for tg in lockbox4.MISSION_TARGETS]
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=n_jobs)(delayed(mode_a.fit_candidates)(t, tg, seed, d, rg, grids=r7.GRIDS_R7, r4=True) for rg, tg, d in jobs)
    return {(rg, tg): r for (rg, tg, _), r in zip(jobs, res)}


def _composers(cat: pd.DataFrame, der: pd.DataFrame, t: pd.DataFrame, ok: set) -> dict:
    """The mission-side models of the R7 bundle by the Task 8b builders: idle table, cold-start, swap and idle-decay models, fan offsets, harness
    share. The fan offsets read no pre-fix source (Ruling 80); they are NaN for fan auto / off when only v2 held those cells."""
    idle = r7freeze.train_idle_table_r7(cat, der, ok)
    ld = r7freeze.cold_start_model_r7(cat, der, t, ok)
    sw, im, mc, swr, ir = r7freeze.fit_swap_idle_r7(cat, idle, mission.table_params(t))
    keep = cat[~cat["source"].isin(set(r7freeze.PREFIX_SOURCES) | set(r7freeze.FROZEN_HOLDOUTS))]
    offsets = deploy.fan_offsets(deploy.cell_table(keep, der, pd.DataFrame({"cell_id": sorted(ok), "primary": True})))
    share = {}
    for rig in mission.RIGS:
        try:
            share[rig] = mission.harness_share(rig, t)
        except ValueError:
            pass
    return {"idle": idle, "load_model": ld, "swap_model": sw, "idle_model": im, "offsets": offsets, "share": share,
            "swap_cells": sorted(mc["cell_id"]), "swap_rows": len(swr), "idle_describe": im.describe()}


def _peak_model(cat: pd.DataFrame, table_csv) -> pd.DataFrame:
    return peaks.build_r7_peak_model(cat, table_csv)


def _r6_idle(manifest=None) -> pd.DataFrame:
    """The R6 frozen idle table (the Wi-Fi association delta is defined against it)."""
    return lockbox5.load_bundle(manifest)["idle"]


def assemble_ctx(fits: dict, t: pd.DataFrame, desc_train: pd.DataFrame, threshold: float, calibration: dict, static_table: pd.DataFrame,
                 trained_classes, op_graph_dirs) -> r7freeze.R7Ctx:
    """The fully filled R7Ctx: seen / new AUTO_R6 selections (qcf, qcf_physics), train_models, the 41-row descriptor with frac_attn, threshold,
    calibration, power = M4Physics mean_P_W + qcf, the explicit static table, macs_range from the layer-table `macs` column, trained classes
    (non-empty) and op-graph folders."""
    pick = lambda regime: {tg: {k: fits[(regime, tg)][mode_a.AUTO_R6][k] for k in ("model", "qcf", "qcf_physics")}      # noqa: E731
                           for tg in lockbox4.MISSION_TARGETS}
    seen, new = pick(SEEN_REGIME), pick(REGIME)
    pw = fits[(REGIME, "mean_P_W")][mode_a.GUARD_FALLBACK]
    macs = (float(t["macs"].min()), float(t["macs"].max()))
    for sel in (seen, new):
        for tg, v in sel.items():
            g = v["model"]
            if not isinstance(g, mm.ExtrapolationGuard) or (g.macs_lo, g.macs_hi) != macs:
                raise lb.LockboxError(f"the {tg} AUTO_R6 selection is not a guard over the layer-table macs range {macs}")
    train_models = sorted(set(t["base_model"]))
    if "frac_attn" not in desc_train.columns or set(desc_train.index) != set(train_models):
        raise lb.LockboxError("the training descriptor needs frac_attn and one row per training base model")
    if not len(trained_classes):
        raise lb.LockboxError("no trained op classes (the r6ops_d1 profiles gave none): every tier would be unchecked or wide")
    return r7freeze.R7Ctx(seen, new, train_models, desc_train, float(threshold), macs, dict(calibration), (pw["model"], float(pw["qcf"])),
                          static_table=static_table, trained_classes=frozenset(trained_classes), op_graph_dirs=tuple(op_graph_dirs))


def input_records(op_graphs: dict, configs: list) -> dict:
    """Path + sha256 of every file the quote path reads besides the pickles (Ruling 96): lm_model.json and its lm_table.csv, the HF configs of the LM
    training stems, the lockbox-6 static layer tables of the configurations, static_flops_l6.csv, static_params_l6.csv and the op-graph CSVs used."""
    out = {"lm_model": _rec(lm.R7_LM_JSON), "lm_table": _rec(Path(lm.R7_LM_JSON).parent / json.loads(Path(lm.R7_LM_JSON).read_text())["lm_table"])}
    for s in sorted(r7freeze.LM_TRAIN_STEMS):
        out[f"hf_config/{s}"] = _rec(lm.CONFIG_DIR / f"{s}.json")
    out["static_flops_l6"], out["static_params_l6"] = _rec(r7freeze.FLOPS_L6_CSV), _rec(r7freeze.PARAMS_L6_CSV)
    for c in configs:
        p = r7freeze.LOCKBOX6_STATIC / f"{c['model']}_{c['imgsz']}.csv"
        if p.is_file():
            out[f"static/{p.name}"] = _rec(p)
    for (m, s), p in sorted(op_graphs.items()):
        out[f"opgraph/{m}_{s}"] = _rec(p)
    return out


# ------------------------------------------------------------------ freeze

def freeze(seed: int, margin: float = 0.25, n_jobs: int = 4, timing_images=None, timing_missions=None, calibration=None, lm_calibration=None,
           amendment: dict | None = None, out=None, r6_manifest=None, out_root=None) -> dict:
    """Freeze lockbox 6 and mission 3 (see the module docstring): `prepare_freeze` (everything in memory, every refusal) then `write_freeze`.
    `out_root` makes a dry run: the same code path, every output (pickles included) under `out_root`, no PROTOCOL.md append, no runlog line."""
    dry = out_root is not None
    prep = prepare_freeze(seed, margin, n_jobs, timing_images, timing_missions, calibration, lm_calibration, amendment,
                          out_root if dry else out, r6_manifest, dry_run=dry)
    return write_freeze(prep)


def prepare_freeze(seed: int, margin: float = 0.25, n_jobs: int = 4, timing_images=None, timing_missions=None, calibration=None,
                   lm_calibration=None, amendment: dict | None = None, out=None, r6_manifest=None, dry_run: bool = False) -> dict:
    """Every check, fit and prediction of the freeze, in memory: nothing is written under `out`, the derived dir or PROTOCOL.md (a temporary
    folder holds the table CSV the peak model reads). Returns what `write_freeze` writes. `amendment` is `amendment_input(...)`'s dict."""
    out = Path(out or OUT)
    timing_images = Path(timing_images or TIMING_IMAGES())
    timing_missions = Path(timing_missions or TIMING_MISSIONS())
    calibration, lm_calibration = Path(calibration or CALIBRATION), Path(lm_calibration or LM_CALIBRATION)
    P = {k: out / v for k, v in FILES.items()}
    if cells_exist():
        raise lb.LockboxError("lockbox6 or mission3 cells exist under the data root: the holdout data is sealed elsewhere (Ruling 82) and the "
                              "freeze must come first")
    for k in ("pred", "mission", "manifest"):
        if P[k].exists():
            raise lb.LockboxError(f"{P[k]} exists: it is the committed record of the frozen predictions")
    for what, p in (("exit_checks.csv", r7freeze.EXIT_CHECKS), ("peripheral_power.csv", PERIPHERAL_CSV), ("timing calibration", calibration),
                    ("LM timing calibration", lm_calibration), ("PROTOCOL.md", PROTOCOL_MD), ("lm_model.json", lm.R7_LM_JSON)):
        if not Path(p).is_file():
            raise lb.LockboxError(f"{what} {p} is missing")
    inp = validate_amendment(dict(amendment)) if amendment is not None else amendment_input()
    p7 = p7_2_statuses(inp)
    check_lm_stems()
    exits, peri = r7freeze.load_exit_checks(r7freeze.EXIT_CHECKS), pd.read_csv(PERIPHERAL_CSV)
    rules = r7freeze.freeze_rules(exits, peri, margin)
    changes = parse_changes(HOLDOUT_CHANGES)
    configs = lockbox_configs(changes)
    cal = calibrated.load_timing_calibration(calibration)
    lmcal = lm.load_lm_timing_calibration(lm_calibration)
    warns: list = []
    img_t = calibrated.load_timing(timing_images, warns, quants=r7freeze.TIMING_QUANTS)
    mis_t = calibrated.load_timing(timing_missions, warns, quants=r7freeze.TIMING_QUANTS)
    if not mis_t:
        raise lb.LockboxError(f"no valid mission timing file in {timing_missions}")
    timed = usable_timings(configs, img_t, changes)
    clocks = mission_clocks()
    profiles, pshas = {}, {}
    for n in MISSIONS:
        profiles[n], pshas[n] = load_profile_file(n, clocks[n])
    r7freeze.protocol_amendment(rules, _amend_man(inp, rules, {"table_file": "x", "table_sha": "0" * 64, "n_configs": 0, "n_models": 0,
                                                              "exit_sha": "0" * 64}, changes))          # every amendment input is valid before anything is written
    if not dry_run and "R7 final form (Phase 7" in PROTOCOL_MD.read_text():
        raise lb.LockboxError(f"{PROTOCOL_MD} already holds the R7 final form amendment")

    cat, der, t, desc_train, st = _load_world()
    r7freeze.check_frozen_table(t, cat)
    seen = check_leaks_and_families(t)
    ok = _qc_ok(cat, der)
    threshold = _threshold()
    classes = r7freeze.trained_op_classes(R6OPS_DIR())
    dirs = r7freeze.op_graph_dirs()
    feats_all = r7freeze.r7_feature_rows([(c["model"], c["imgsz"], c["mhz"], c["quant"]) for c in all_candidate_configs()], st)
    desc_new = r7freeze._descriptor(desc_train, feats_all)
    fits = _fit_all(t, desc_train, desc_new, seed, n_jobs)
    ctx = assemble_ctx(fits, t, desc_train, threshold, cal, st, classes, dirs)
    mission_models = {(p["model"], int(p["imgsz"])) for pr in profiles.values() for p in pr["phases"] if p["kind"] in mission.MODEL_KINDS}
    graphs = check_op_graphs(ctx, {(c["model"], c["imgsz"]) for c in all_candidate_configs()} | mission_models)
    comp = _composers(cat, der, t, ok)
    r6idle = _r6_idle(r6_manifest)
    with tempfile.TemporaryDirectory() as td:        # the peak model reads the table CSV; its sha is the one the written file will have
        tcsv = Path(td) / FILES["table"]
        t.to_csv(tcsv, index=False)
        table_sha, pm = _sha(tcsv), _peak_model(cat, tcsv)
    inputs = input_records(graphs, all_candidate_configs())
    bundle = {"ctx": ctx, "load_model": comp["load_model"], "swap_model": comp["swap_model"], "idle_model": comp["idle_model"], "idle": comp["idle"],
              "offsets": comp["offsets"], "share": comp["share"], "rules": rules, "r6_idle": r6idle,
              "calibration": {"image_file": _rec(calibration), "lm": {"path": str(lm_calibration), "sha256": lmcal["sha256"]}},
              "peripheral_file": _rec(PERIPHERAL_CSV), "inputs": inputs}
    live = {**bundle, "peripheral": peri, "peak_model": pm}
    pred = predict_lockbox(live, configs, timed, seen, p7)
    mpred, results = predict_missions(live, profiles, mis_t, p7)
    mroles = {k: "gated" if (mpred[(mpred["profile"] == k[0]) & (mpred["request"] == k[1])]["role"] == "gated").any() else "exploratory"
              for k in results}
    ppred = predict_peaks(pred, results, pm, mroles)
    exp = expected_vs_frozen(pred, rules)
    text = r7freeze.protocol_amendment(rules, _amend_man(inp, rules, {"table_file": f"reports/r7/frozen/{FILES['table']}", "table_sha": table_sha,
                                                                      "n_configs": len(t), "n_models": int(t["base_model"].nunique()),
                                                                      "exit_sha": _sha(r7freeze.EXIT_CHECKS)}, changes))
    return {"seed": seed, "margin": float(margin), "dry_run": dry_run, "out": out, "P": P, "rules": rules, "t": t, "table_sha": table_sha,
            "pm": pm, "bundle": bundle, "pred": pred, "mission": mpred, "results": results, "peaks": ppred, "expected": exp, "text": text,
            "inp": inp, "p7": p7, "changes": changes, "configs": configs, "seen": seen, "timed": timed, "mis_t": mis_t, "warns": warns,
            "timing_images": timing_images, "timing_missions": timing_missions, "calibration": calibration, "lm_calibration": lm_calibration,
            "inputs": inputs, "comp": comp, "clocks": clocks, "pshas": pshas}


def write_freeze(prep: dict) -> dict:
    """Write what `prepare_freeze` computed: the table and peak model CSVs, the pickles (`r7freeze.save_bundle`; under `out/models` in a dry
    run), rules.json, the prediction files, the manifest, then (not in a dry run) the runlog line and the PROTOCOL.md amendment last."""
    P, out, t, rules = prep["P"], prep["out"], prep["t"], prep["rules"]
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(P["table"], index=False)
    if _sha(P["table"]) != prep["table_sha"]:
        raise lb.LockboxError("the written table differs from the one the amendment's sha256 was taken on")
    prep["pm"].to_csv(P["peak_model"], index=False)
    bundle = {**prep["bundle"], "peak_model_file": _rec(P["peak_model"])}
    records = r7freeze.save_bundle(bundle, models_dir=out / "models" if prep["dry_run"] else None)
    P["rules"].write_text(json.dumps(rules, indent=2, sort_keys=True) + "\n")
    pred, mpred, exp = prep["pred"], prep["mission"], prep["expected"]
    pred.to_csv(P["pred"], index=False)
    mpred.to_csv(P["mission"], index=False)
    prep["peaks"].to_csv(P["peaks"], index=False)
    exp.to_csv(P["expected"], index=False)
    changes, inputs, comp, timed, mis_t = prep["changes"], prep["inputs"], prep["comp"], prep["timed"], prep["mis_t"]
    man = {"schema": SCHEMA, "dry_run": prep["dry_run"], "seed": prep["seed"], "frozen_at_ns": time.time_ns(), "margin": prep["margin"],
           "prereg_commit": r7freeze.PREREG_COMMIT, "protocol_commit": r7.PROTOCOL_COMMIT, "rules": rules, "rules_json": _rec(P["rules"]), **records,
           "table": {**_rec(P["table"]), "n_configs": len(t), "n_models": int(t["base_model"].nunique()), "base_models": sorted(set(t["base_model"])),
                     "ingest_table": _rec(r7.TABLE)},
           "exit_checks": _rec(r7freeze.EXIT_CHECKS),
           "timing": {"images": {"dir": str(prep["timing_images"]), "files": {f"{k[0]}|{k[1]}|{k[2]}": {"path": v.source, "sha256": v.sha256} for k, v in sorted(timed.items())}},
                      "missions": {"dir": str(prep["timing_missions"]), "files": {f"{k[0]}|{k[1]}|{k[2]}": {"path": v.source, "sha256": v.sha256} for k, v in sorted(mis_t.items())}},
                      "warnings": prep["warns"]},
           "calibration_files": {"image": _rec(prep["calibration"]), "lm": _rec(prep["lm_calibration"])},
           "holdout_changes": {**(_rec(HOLDOUT_CHANGES) if HOLDOUT_CHANGES.is_file() else {"path": str(HOLDOUT_CHANGES), "sha256": None}),
                               "lines": changes["lines"]},
           "configs": [{k: v for k, v in c.items() if k != "key"} for c in prep["configs"]], "seen_family": prep["seen"],
           "missions": {n: {"path": f"host/missions/{n}.json", "sha256": h, "cpu_mhz": prep["clocks"][n]} for n, h in prep["pshas"].items()},
           "static": {k: v for k, v in inputs.items() if k.startswith(("static", "opgraph"))},
           "matrix_v8": _rec(settings.HERE.parent / "host" / "matrix_v8.py"),
           "manifests_p7": {p.name: _sha(p) for p in sorted((settings.HERE.parent / "host" / "manifests_p7").glob("*.jsonl"))},
           "p7_2_status": prep["p7"], "sealed_sha": prep["inp"]["sealed_sha"], "predictions": {k: _rec(P[k]) for k in ("pred", "mission", "peaks", "expected")},
           "tier_counts": pred.groupby(["request", "tier", "role"]).size().rename("n").reset_index().to_dict("records"),
           "expected_mismatches": exp.loc[~exp["match"], ["id", "request", "frozen_tier"]].to_dict("records"),
           "idle_model_params": comp["idle_describe"], "swap_training_cells": comp["swap_cells"], "code": checks.code_pin()}
    P["manifest"].write_text(json.dumps(man, indent=2, sort_keys=True, default=str) + "\n")
    if not prep["dry_run"]:
        runlog.append({"command": "lockbox6-freeze", "seed": prep["seed"], "margin": prep["margin"], "manifest_sha256": _sha(P["manifest"]),
                       "predictions_sha256": _sha(P["pred"]), "mission_predictions_sha256": _sha(P["mission"]), "n_rows": len(pred),
                       "n_mission_rows": len(mpred)})
        append_protocol(PROTOCOL_MD, prep["text"])               # last: every other output exists
    return {"pred": pred, "mission": mpred, "peaks": prep["peaks"], "expected": exp, "manifest": man, "results": prep["results"], "rules": rules,
            "dry_run": prep["dry_run"], "out": out}


def _amend_man(inp: dict, rules: dict, table: dict, changes: dict) -> dict:
    chg = inp.get("changes") or "; ".join(changes["lines"]) or "none"
    return {"date": inp["date"], "prereg_commit": r7freeze.PREREG_COMMIT, "sealed_sha": inp["sealed_sha"], "changes": chg,
            "timing_day": inp["timing_day"], "cross_day": inp["cross_day"], "p7_2": inp["p7_2"], **table}


def append_protocol(path, text: str) -> None:
    """Append the amendment at the end of PROTOCOL.md as a top-level bullet; LockboxError when it is already there."""
    p = Path(path)
    body = p.read_text()
    if "R7 final form (Phase 7" in body:
        raise lb.LockboxError(f"{p} already holds the R7 final form amendment")
    p.write_text(body.rstrip("\n") + "\n" + text.rstrip("\n") + "\n")


# ------------------------------------------------------------------ command line

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("freeze")
    p.add_argument("--n-jobs", type=int, default=4)
    p.add_argument("--margin", type=float, default=0.25)
    p.add_argument("--timing-images", default=str(TIMING_IMAGES()))
    p.add_argument("--timing-missions", default=str(TIMING_MISSIONS()))
    p.add_argument("--calibration", default=str(CALIBRATION))
    p.add_argument("--lm-calibration", default=str(LM_CALIBRATION))
    p.add_argument("--amendment-input", help="JSON: date, sealed_sha, timing_day, cross_day, p7_2 [, changes]")
    p.add_argument("--sealed-sha", help="sha256 of the sealed-data manifest (overrides the input file's)")
    p.add_argument("--out-root", help="dry run: write every output (pickles included) under this folder, not reports/r7/frozen, and skip the "
                                      "PROTOCOL.md append and the runlog line")
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    try:
        out = freeze(settings.seed(), a.margin, a.n_jobs, a.timing_images, a.timing_missions, a.calibration, a.lm_calibration,
                     amendment_input(a.amendment_input, a.sealed_sha), out_root=a.out_root)
    except (lb.LockboxError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    p = out["pred"]
    pd.set_option("display.width", 220)
    print(p[["id", "model", "imgsz", "cpu_mhz", "quant", "request", "tier", "role", "pred", "lo", "hi"]].to_string(index=False))
    m = out["mission"]
    print(m[m["label"] == lockbox4.TOTAL][["profile", "request", "tier", "role", "E_J", "lo_J", "hi_J", "Wh", "board_J"]].to_string(index=False))
    if out["manifest"]["expected_mismatches"]:
        print("tiers that differ from the P7-1 expectation:", out["manifest"]["expected_mismatches"])
    if out["dry_run"]:
        print(f"dry run -> {out['out']} (PROTOCOL.md and reports/r7/frozen untouched); nothing to commit")
    else:
        print(f"frozen -> {OUT}; commit reports/r7/frozen/ and PROTOCOL.md, tag r7-frozen, before measuring")
    return 0


if __name__ == "__main__":
    sys.exit(main())
