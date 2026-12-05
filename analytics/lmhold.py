"""LLM holdout (R7 Phase 7, Task 12): the 12 configurations H01-H12 and the generate missions G1-G3 (source `lmhold`), frozen
separately from the CNN / ViT freeze (`lockbox6.py`). Pre-registered in P7-1 (LLM holdout), P7-4, P7-5 and P7-6 of the Phase 7 plan.

`freeze` fits nothing. It reads the CNN / ViT freeze's `frozen/rules.json` and `frozen/peak_model_r7.csv` (so that freeze comes first),
the R7 LM (`lm.load_r7_lm`), the LM timing calibration (Task 15's `reports/r7/p7/lm_timing_calibration.json`) and the 24 `lm_holdout`
timing files, and writes `reports/r7/frozen_llm/`:

  lmhold_predictions.csv      configuration x phase (prefill, decode) x request (spec, timed): per-token ms, W and mJ with the band
  lmgen_predictions.csv       G1-G3 x request: `lockbox4.MISSION_COLS` plus request, tier, role, group, complete, quote_tier, ...
  lmhold_peak_predictions.csv predicted mean power x r_max_1ms of the frozen peak model (family `llm`); missions by `mission_peaks`
  lmhold_frozen.json          the manifest: rules, margin, every input with its sha256, P7-2 status, counts, the code pin

Row status (the freeze applies P7-4 / P7-5 mechanically; the rules are read from the file, never defaulted):

  spec,  support rule passes, P4-a and P4-b met   blind-supported   gated
  spec,  support rule passes, either not met      blind-supported   exploratory (a candidate)
  spec,  support rule fails                       wide              exploratory
  timed, P4-c met                                 calibrated        gated
  timed, P4-c not met                             refuse            exploratory (the calibrated prediction is frozen anyway)
  G1-G3  `r7freeze.mission_tier`; gated only when blind-supported with P4-a/b met (spec) or calibrated with P4-c met (timed) and complete

`quote_tier` is what the quote path (`tiers.tier_of`) returns for the same request: refuse for every spec LLM row (Ruling 33). The
`pred_unrestricted_*` columns hold the model's number whatever the tier (an LLM prediction is never capped, so they equal the frozen
ones; they exist so a refused row still carries its number, as in the lockbox-6 files). Every timed / calibrated row and every G row
carries `p7_2_status` of its holdout (`lmhold` for H01-H12, `lmgen` for G1-G3), from `r7freeze.p7_2_status` over the timestamps the
controller passes (Ruling 94): a spec row uses no timing, so its status is `not applicable`. The Pi timing record's prefill latency is per request
and its decode latency per token (Ruling 68a): `lm.load_lm_timing` divides the prefill frame by `seq`, so every rate here is per token.

Integrity (Ruling 99): the freeze verifies lm_model.json, lm_table.csv, `frozen/peak_model_r7.csv`, matrix_v8.py, the four holdout HF configs and the
G1-G3 profiles against the sha256 records of the CNN / ViT freeze manifest (`verify_pins`; the HF config and profile records are `lmhold_inputs`,
written by `lockbox6.freeze`), asserts the bundle records the LM timing calibration (`calibration.lm`), refuses a P7-2 row whose timing_end is before
the latest started_utc of its timing files or that disagrees with the manifest's `p7_2_status`, refuses two rows for one holdout, and never gates a
timed row on a timing record the calibration did not map (listed in `no_timed_request`). Without `--p7-2` the statuses come from the manifest's
`p7_2_status` (it records no timestamps, so timing_end is then not cross-checked; the LLM manifest says `p7_2_timing_end_checked: false`).

`score` (Task 12b, once, Task 20) reads the frozen files and the measured `lmhold` cells (G1-G3 cells are the ones with a `mission` in run_meta.json),
with the shared helpers of `lockbox6.py`: QC and scorable cells, the LM truth `lm.lm_cell_table(..., sources=("lmhold",))` (mean prefill / decode mJ
per token per configuration), `mission_frame` (truth: the `mission:*` labels), `peak_frame` (largest `P_W_max_1ms` over prefill / decode, or the
`mission:*` labels), `refusal_check` (every frozen tier is recomputed from the frozen inputs with the freeze's own tier code), `write_frames`.
Every holdout cell's run_meta.json sha256 must equal its entry of `frozen/p7_sealed_manifest.sha256`, the sealed-data manifest copied by the freeze (Ruling 102 / 103). Roles and tiers are the
frozen ones; a number never makes a row gated. Writes `lmhold_{energy,missions,peaks,refusals}.csv` and `lmhold.md`.

  python lmhold.py freeze [--margin 0.25] [--timing-lm DIR] [--lm-calibration PATH] [--p7-2 FILE]
  python lmhold.py score [--allow-code-change]
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import data
import derive
import lm
import lockbox as lb
import lockbox4
import lockbox6
import lockbox_checks as checks
import mission
import peaks
import r7
import r7freeze
import runlog
import settings
import tiers

HERE = Path(__file__).resolve().parent
SOURCE = "lmhold"
SCHEMA = "r7-p7-lmhold-frozen-1"
HOLDOUT_CONFIG, HOLDOUT_GEN = "lmhold", "lmgen"          # the P7-2 holdout names of H01-H12 and of G1-G3
OUT = r7freeze.OUT_FROZEN_LLM                            # read at call time through this module's attribute (tests monkeypatch it)
FROZEN = r7freeze.OUT_FROZEN                             # the CNN / ViT freeze: frozen/rules.json, frozen/peak_model_r7.csv
RULES_NAME, PEAK_NAME = "rules.json", "peak_model_r7.csv"
MANIFEST_NAME, PRED_NAME, GEN_NAME, PEAK_PRED_NAME = "lmhold_frozen.json", "lmhold_predictions.csv", "lmgen_predictions.csv", "lmhold_peak_predictions.csv"
OUT_NAMES = (MANIFEST_NAME, PRED_NAME, GEN_NAME, PEAK_PRED_NAME)
MISSION_DIR = lockbox4.MISSION_DIR
MISSION_FIXED = {"fan_mode": "full"}
REQUESTS = ("spec", "timed")
PHASES = ("prefill", "decode")
NOT_APPLICABLE = "not applicable"                                   # p7_2_status of a request that uses no timing record
DEFAULT_MARGIN = 0.25
EXPECTED_SUPPORT = {"danube3-500m": tiers.BLIND, "llama-160m": tiers.BLIND, "qwen3-0.6b": tiers.WIDE, "gemma-3-1b": tiers.BLIND}   # P7-1, advisory

PRED_COLS = ["holdout", "id", "config_key", "model", "quant", "seq", "gen", "cpu_mhz", "threads", "group", "request", "phase", "tier", "role",
             "reason", "quote_tier", "quote_reason", "pred_ms_per_token", "pred_P_W", "pred_mJ_per_token", "lo_mJ_per_token", "hi_mJ_per_token",
             "pred_unrestricted_mJ_per_token", "lo_unrestricted_mJ_per_token", "hi_unrestricted_mJ_per_token", "band_rel", "band_source",
             "p7_2_status", "flags"]
GEN_COLS = [*lockbox4.MISSION_COLS, "holdout", "request", "tier", "role", "group", "complete", "reason", "quote_tier", "E_J_unrestricted",
            "lo_J_unrestricted", "hi_J_unrestricted", "numbers_from", "p7_2_status"]
PEAK_COLS = ["holdout", "id", "request", "phase", "tier", "role", "family", "pred_mean_W", "r_max_1ms", "pred_peak_W", "p7_2_status"]


def timing_dir() -> Path:
    return settings.data_root() / "r7" / "timing" / "p7_d2" / "lm_holdout"


def default_calibration() -> Path:
    return r7freeze.OUT_P7 / "lm_timing_calibration.json"


def registry() -> tuple:
    """(LM_HOLDOUT, GENERATE) of host/matrix_v8.py, imported by path as `r7freeze._load_lockbox6` does: H01-H12 as (id, stem, quant, seq,
    MHz) with gen 32 and threads 4, and G1-G3 as (profile, MHz, stem, quant, seq, gen)."""
    host = str(HERE.parent / "host")
    sys.path.insert(0, host)
    try:
        import matrix_v8
        return [tuple(c) for c in matrix_v8.LM_HOLDOUT], [tuple(g) for g in matrix_v8.GENERATE], Path(matrix_v8.__file__)
    finally:
        sys.path.remove(host)


def cells_exist() -> bool:
    """True when `<data root>/lmhold/cells` holds a cell (lmgen cells live in the same source)."""
    return lockbox4.cells_exist((SOURCE,))


# ------------------------------------------------------------------ inputs

def p7_2_statuses(rows) -> tuple:
    """({holdout: status}, rows) of the P7-2 timestamps the controller passes: a list of {holdout, timing_end, monsoon_start, monsoon_end}
    (ISO), or {"p7_2": that list} (the controller's amendment input). `lmhold` and `lmgen` are both required (Ruling 94 / N2) and each at
    most once; the status is `r7freeze.p7_2_status`, which refuses mixed naive / aware timestamps. LockboxError for anything else."""
    if isinstance(rows, dict):
        rows = rows.get("p7_2")
    if not isinstance(rows, list) or not rows:
        raise lb.LockboxError("p7_2: need a list of {holdout, timing_end, monsoon_start, monsoon_end} rows (Ruling 94)")
    out = {}
    for r in rows:
        try:
            h, st = str(r["holdout"]), r7freeze.p7_2_status(r["timing_end"], r["monsoon_start"], r["monsoon_end"])
        except (KeyError, TypeError, ValueError) as exc:
            raise lb.LockboxError(f"p7_2 row {r!r} is unusable: {exc}") from None
        if h in out:
            raise lb.LockboxError(f"p7_2 has two rows for {h}: one row per holdout (a later row must not overwrite an earlier one silently)")
        out[h] = st
    missing = [h for h in (HOLDOUT_CONFIG, HOLDOUT_GEN) if h not in out]
    if missing:
        raise lb.LockboxError(f"p7_2 has no row for {', '.join(missing)}: every timed / calibrated LLM row carries its holdout's status (Ruling 94)")
    return out, rows


def _load_p7_2(p7_2, man: dict) -> tuple:
    """(statuses, rows, timing_end_checkable) of `p7_2` (rows, a JSON path or None). None reads the `p7_2_status` the CNN / ViT freeze manifest `man`
    records (Task 10 stores the statuses of the amendment input, not its timestamps): `lmhold` and `lmgen` are required, no rows are
    returned and timing_end cannot be cross-checked (the manifest says so). Rows are checked by `check_p7_2_rows` against the timing files
    and the manifest's statuses."""
    if p7_2 is None:
        rec = man.get("p7_2_status")
        if not isinstance(rec, dict) or not rec:
            raise lb.LockboxError("no P7-2 timestamps: pass --p7-2 FILE (rows of {holdout, timing_end, monsoon_start, monsoon_end}); the CNN / ViT "
                                  "freeze manifest records no p7_2_status")
        miss = [h for h in (HOLDOUT_CONFIG, HOLDOUT_GEN) if h not in rec]
        if miss:
            raise lb.LockboxError(f"the CNN / ViT freeze manifest has no P7-2 status for {', '.join(miss)}: pass --p7-2 FILE (Ruling 94)")
        return {str(h): str(v) for h, v in rec.items()}, [], False
    if isinstance(p7_2, (str, Path)):
        try:
            p7_2 = json.loads(Path(p7_2).read_text())
        except (OSError, ValueError) as exc:
            raise lb.LockboxError(f"P7-2 file {p7_2} is unreadable: {exc}") from None
    status, rows = p7_2_statuses(p7_2)
    return status, rows, True


def check_p7_2_rows(rows: list, status: dict, lmt: dict, cfgs: list, gens: list, man: dict) -> None:
    """Ruling 99 (Minors 4 and 9). For each of `lmhold` (the H01-H12 timing records) and `lmgen` (those G1-G3 use): `timing_end` must not be before
    the latest `started_utc` of its timing files (else a wrong status could be frozen as `met`; a naive timestamp is read as UTC), and the
    status the rows give must equal the one the CNN / ViT freeze manifest recorded for it. LockboxError otherwise."""
    keys = {HOLDOUT_CONFIG: [(c[1], c[3], c[2], c[4]) for c in cfgs], HOLDOUT_GEN: [(g[2], g[4], g[3], g[1]) for g in gens]}
    for r in rows:
        h = str(r["holdout"])
        recs = [lmt[k] for k in keys.get(h, []) if k in lmt]
        if recs:
            last = max(recs, key=lambda x: lm._utc(x.started_utc))
            if lm._utc(last.started_utc) > lm._utc(r["timing_end"]):
                raise lb.LockboxError(f"P7-2 row {h}: timing_end {r['timing_end']} is before the started_utc {last.started_utc} of a timing file "
                                      f"({Path(last.sources[0]).name}): timing cannot end before its last file starts")
    rec = man.get("p7_2_status") or {}
    for h in (HOLDOUT_CONFIG, HOLDOUT_GEN):
        if h in rec and str(rec[h]) != status[h]:
            raise lb.LockboxError(f"P7-2 status of {h} from --p7-2 is {status[h]!r} but the CNN / ViT freeze manifest records {rec[h]!r}: "
                                  f"one status per holdout")


def _pin_checks(man: dict, peak_path: Path, matrix_path: Path, stems: list, gens: list) -> tuple:
    """([(name, live path, record)], [names of the missing records]) the freeze verifies against the CNN / ViT manifest `man` (Ruling 99, Important 1)."""
    lmj = Path(lm.R7_LM_JSON)
    try:
        table = lmj.parent / json.loads(lmj.read_text())["lm_table"]
    except (OSError, ValueError, KeyError) as exc:
        raise lb.LockboxError(f"{lmj} is unreadable: {exc}") from None
    want = [("lm_model", lmj, ("inputs", "lm_model")), ("lm_table", table, ("inputs", "lm_table")),
            ("peak_model", peak_path, ("peak_model",)), ("matrix_v8", matrix_path, ("matrix_v8",))]
    want += [(f"hf_config/{s}", lm.CONFIG_DIR / f"{s}.json", ("lmhold_inputs", "hf_config", s)) for s in stems]
    want += [(f"profile {g[0]}", MISSION_DIR / f"{g[0]}.json", ("lmhold_inputs", "profiles", g[0])) for g in gens]
    got, missing = [], []
    for name, path, keys in want:
        rec = _dig(man, keys)
        if not isinstance(rec, dict) or not rec.get("sha256"):
            missing.append(".".join(keys) if len(keys) < 3 else f"lmhold_inputs.{name}")
        else:
            got.append((name, path, rec))
    return got, missing


def _dig(d, keys):
    for k in keys:
        d = d.get(k) if isinstance(d, dict) else None
    return d


def verify_pins(man: dict, peak_path: Path, matrix_path: Path, stems: list, gens: list) -> list:
    """Ruling 99 (Important 1): lm_model.json, lm_table.csv, `peak_path`, matrix_v8.py, the HF configs of `stems` and the profiles of `gens` must each have
    the sha256 the CNN / ViT freeze manifest `man` recorded (`inputs`, `peak_model`, `matrix_v8`, `lmhold_inputs`). LockboxError for a
    missing record (listed) or a file that differs (every difference listed). Returns the names verified."""
    got, missing = _pin_checks(man, peak_path, matrix_path, stems, gens)
    if missing:
        raise lb.LockboxError(f"the CNN / ViT freeze manifest has no record {', '.join(f'`{m}`' for m in missing)}: it does not pin what the LLM freeze reads "
                              f"(Ruling 96 / 99)")
    bad = [f"{n} ({p})" for n, p, rec in got if runlog.file_hash(p) != rec["sha256"]]
    if bad:
        raise lb.LockboxError(f"a file differs from the CNN / ViT freeze manifest's sha256 record: {'; '.join(bad)}")
    return [n for n, _, _ in got]


def _load_rules(margin: float) -> tuple:
    p = Path(FROZEN) / RULES_NAME
    try:
        rules = json.loads(p.read_text())
        need = ("schema", "llm_blind_candidate", "llm_calibrated_enabled", "margin")
        miss = [k for k in need if k not in rules]
        if miss or rules["schema"] != r7freeze.RULES_SCHEMA:
            raise ValueError(f"schema {rules.get('schema')!r} / missing {miss}")
    except (OSError, ValueError) as exc:
        raise lb.LockboxError(f"{p} is unreadable or not a {r7freeze.RULES_SCHEMA} file: {exc}") from None
    if not np.isclose(float(rules["margin"]), float(margin)):
        raise lb.LockboxError(f"--margin {margin} differs from the CNN / ViT freeze's margin {rules['margin']} in {p}: one margin per freeze")
    return rules, runlog.file_hash(p)


def _load_lm(rules: dict):
    model = lm.load_r7_lm()
    if model is None:
        raise lb.LockboxError(f"the R7 LM is missing ({lm.R7_LM_JSON}): the LLM freeze needs lm_model.json")
    stems = {m for m, _ in model.seen_}
    if stems != set(r7freeze.LM_TRAIN_STEMS):
        raise lb.LockboxError(f"LM_TRAIN_STEMS {sorted(r7freeze.LM_TRAIN_STEMS)} differ from the training stems of lm_model.json {sorted(stems)}")
    if bool(model.r7_meta_["calibrated_ok"]) != bool(rules["llm_calibrated_enabled"]):
        raise lb.LockboxError(f"lm_model.json calibrated_ok {model.r7_meta_['calibrated_ok']} disagrees with the frozen rules' "
                              f"llm_calibrated_enabled {rules['llm_calibrated_enabled']}")
    return model


# ------------------------------------------------------------------ rows

def _flags(stem: str, quant: str, lm_model, rec, request: str) -> list:
    """The flags a row carries: an unseen LM, the in-sample band, and for a timed row the timing calibration state."""
    out = [f"LM {stem} {quant} not in training data: predicted from its config"] if (stem, quant) not in lm_model.seen_ else []
    if getattr(lm_model, "band_source_", "in-sample") != "lomo":
        out.append(mission.LM_BAND_IN_SAMPLE)
    if request == "timed":
        sha = getattr(rec, "calibration_sha256", None)
        out.append(f"LM timing calibrated ({sha[:12]})" if getattr(rec, "calibrated", False) and sha else tiers.LM_SCALE_FLAG)
        out.append(mission.LM_CALIBRATED_BAND)
    return out


def _tier_pair(request: str, stem: str, quant: str, seq: int, mhz: int, threads: int, lm_model, lmt: dict) -> tuple:
    """(tier, quote tier) of one configuration row (`tiers.Tier` each): spec is `tiers.llm_blind_support` (quote: `tier_of` without a record, which
    refuses a blind LLM, Ruling 33), timed `tiers.tier_of` with the record (the quote path's tier too). The freeze and the scorer's refusal
    check both call this, so the tier that was frozen is the tier that is recomputed."""
    base = tiers.Context(**tiers.lm_context(lm_model, {}, mhz), **r7freeze.lm_support_fields())
    req = tiers.request_of({"kind": "generate", "model": stem, "prompt_tokens": seq, "quant": quant})
    if request == "spec":
        return tiers.llm_blind_support(stem, quant, seq, mhz, base, threads, 1), tiers.tier_of(req, base)
    t = tiers.tier_of(req, dataclasses.replace(base, **tiers.lm_context(lm_model, lmt, mhz)))
    return t, t


def _timed_gap(key: tuple, lmt: dict, uncal: dict) -> str | None:
    """Why `key` (stem, seq, quant, MHz) has no timed request, or None when its record is usable: absent, one mode missing, or (Ruling 99,
    Minor 3) a record the LM timing calibration did not map (a calibration with no map for a mode it has): never gated on raw timing."""
    stem, seq, quant, mhz = key
    where = f"at {mhz} MHz for {stem} seq {seq} {quant}"
    if key in uncal:
        return f"LM timing record {where} is not calibrated (the calibration has no map for a mode the record has)"
    rec = lmt.get(key)
    if rec is None or not rec.complete:
        return f"no complete LM timing record {where}" + ("" if rec is None else " (one mode missing)")
    return None


def _config_rows(cfg: tuple, lm_model, lmt: dict, rules: dict, status: dict, uncal: dict | None = None) -> tuple:
    """(rows, absent) of one configuration (id, stem, quant, seq, MHz): both phases of the spec request and, when a complete
    timing record exists, of the timed request. `absent` is the reason the timed request is missing, else None."""
    cid, stem, quant, seq, mhz = cfg
    gen, threads = 32, 4
    key = (stem, seq, quant, mhz)
    pred = lm_model.predict(stem, quant, seq, mhz, threads)           # decode is the step at KV context seq, as the cells measure it
    band, src = float(lm_model.band_), lm_model.band_source_
    rec = lmt.get(key)
    rows, absent = [], None
    for request in REQUESTS:
        if request == "timed":
            absent = _timed_gap(key, lmt, uncal or {})
            if absent:
                continue
        t, quote = _tier_pair(request, stem, quant, seq, mhz, threads, lm_model, lmt)
        if request == "spec":
            gated = t.tier == tiers.BLIND and bool(rules["llm_blind_candidate"])
            reason = t.reason + ("" if rules["llm_blind_candidate"] or t.tier != tiers.BLIND else " (candidate: P4-a and P4-b not both met)")
        else:
            gated = t.tier == tiers.CALIBRATED and bool(rules["llm_calibrated_enabled"])
            reason = t.reason
        st = status[HOLDOUT_CONFIG] if request == "timed" else NOT_APPLICABLE
        for ph in PHASES:
            ms = float(getattr(rec, f"{ph}_ms_per_token")) if request == "timed" else float(pred[f"{ph}_ms_per_token"])
            w = float(pred[f"{ph}_P_W"])
            mj = ms * w                                                 # ms x W = mJ
            rows.append({"holdout": HOLDOUT_CONFIG, "id": cid, "config_key": f"{stem}|{quant}|{seq}|{gen}|{mhz}|{threads}", "model": stem,
                         "quant": quant, "seq": seq, "gen": gen, "cpu_mhz": mhz, "threads": threads, "group": "llm", "request": request,
                         "phase": ph, "tier": t.tier, "role": "gated" if gated else "exploratory", "reason": reason,
                         "quote_tier": quote.tier, "quote_reason": quote.reason, "pred_ms_per_token": ms, "pred_P_W": w,
                         "pred_mJ_per_token": mj, "lo_mJ_per_token": mj * (1 - band), "hi_mJ_per_token": mj * (1 + band),
                         "pred_unrestricted_mJ_per_token": mj, "lo_unrestricted_mJ_per_token": mj * (1 - band),
                         "hi_unrestricted_mJ_per_token": mj * (1 + band), "band_rel": band, "band_source": src, "p7_2_status": st,
                         "flags": ";".join(_flags(stem, quant, lm_model, rec, request))})
    return rows, absent


def _peak_rows(rows: list, peak_model: pd.DataFrame) -> list:
    out = []
    for r in rows:
        ratio = peaks.peak_ratios(peak_model, f"hf-config:{r['model']}", r["phase"])
        if ratio is None:
            raise lb.LockboxError(f"the peak model has no row for kind {r['phase']} (family llm or pooled)")
        out.append({"holdout": HOLDOUT_CONFIG, "id": r["id"], "request": r["request"], "phase": r["phase"], "tier": r["tier"], "role": r["role"],
                    "family": ratio["family"], "pred_mean_W": r["pred_P_W"], "r_max_1ms": float(ratio["r_max_1ms"]),
                    "pred_peak_W": r["pred_P_W"] * float(ratio["r_max_1ms"]), "p7_2_status": r["p7_2_status"]})
    return out


def _mission_role(request: str, tier, complete: bool, rules: dict) -> str:
    ok = (tier == tiers.BLIND and rules["llm_blind_candidate"]) if request == "spec" else (tier == tiers.CALIBRATED and rules["llm_calibrated_enabled"])
    return "gated" if ok and complete else "exploratory"


def _profile(g: tuple, bundle: dict) -> dict:
    """The run-time profile of G1-G3 `g` = (profile, MHz, stem, quant, seq, gen), expanded at its clock with the cell quant."""
    name, mhz, _, quant = g[:4]
    path = MISSION_DIR / f"{name}.json"
    if not path.is_file():
        raise lb.LockboxError(f"mission profile {path} is missing")
    return mission.expand_profile(json.loads(path.read_text()), mhz, MISSION_FIXED["fan_mode"], bundle["ctx"].rig, "swap", quant=quant)


def _mission_rows(g: tuple, bundle: dict, lm_model, lmt: dict, rules: dict, status: dict, peak_model: pd.DataFrame, uncal: dict | None = None) -> tuple:
    """(mission rows, peak rows, absent reasons) of G1-G3 `g` = (profile, MHz, stem, quant, seq, gen) for both requests."""
    name, mhz, stem, quant, seq, gen = g
    prof = _profile(g, bundle)
    unres = copy.copy(lm_model)                                         # the same fit with the calibrated check forced on: the unrestricted number
    unres.r7_meta_ = {**lm_model.r7_meta_, "calibrated_ok": True}
    rows, prow, absent = [], [], []
    for request in REQUESTS:
        if request == "timed" and (why := _timed_gap((stem, seq, quant, mhz), lmt, uncal or {})):
            absent.append(f"{name} timed: {why}")
            continue
        kw = dict(request=request, lm_timings=lmt, llm_blind_candidate=(request == "spec"))     # the freeze's spec request prices blind
        res = r7freeze.predict_mission(prof, bundle, lm=lm_model, **kw)
        quote = r7freeze.predict_mission(prof, bundle, lm=lm_model, request=request, lm_timings=lmt) if request == "spec" else res
        full = res if res["complete"] else r7freeze.predict_mission(prof, bundle, lm=unres, **kw)
        mt = res["mission_tier"]
        role = _mission_role(request, mt, res["complete"], rules)
        reason = "; ".join(f"phase {i}: {t['reason']}" for i, t in res["tiers"].items())
        st = status[HOLDOUT_GEN] if request == "timed" else NOT_APPLICABLE
        for r in lockbox4.mission_rows(name, full):
            r.update({"holdout": HOLDOUT_GEN, "request": request, "tier": mt, "role": role, "group": res["group"], "complete": res["complete"],
                      "reason": reason, "quote_tier": quote["mission_tier"], "numbers_from": "frozen" if full is res else "unrestricted",
                      "p7_2_status": st})
            if r["label"] == lockbox4.TOTAL:
                r.update({"E_J_unrestricted": full["E_J"], "lo_J_unrestricted": full["lo_J"], "hi_J_unrestricted": full["hi_J"]})
            rows.append(r)
        pk = mission.mission_peaks(full, peak_model)
        if pk is not None:
            top = max(pk["phases"], key=lambda p: p["peak_W"])
            prow.append({"holdout": HOLDOUT_GEN, "id": name, "request": request, "phase": "mission", "tier": mt, "role": role,
                         "family": top["family"], "pred_mean_W": top["mean_W"], "r_max_1ms": top["peak_W"] / top["mean_W"],
                         "pred_peak_W": pk["peak_W"], "p7_2_status": st})
    return rows, prow, absent


# ------------------------------------------------------------------ freeze

def freeze(margin: float = DEFAULT_MARGIN, timing_lm=None, lm_calibration=None, p7_2=None) -> dict:
    """Freeze the LLM holdout (module docstring). Refuses (lockbox.LockboxError) when an `lmhold` cell exists, when any file of
    `frozen_llm/` exists, when the CNN / ViT freeze's `frozen/rules.json` or `frozen/peak_model_r7.csv` is missing, for a margin that
    differs from the rules', an LM model that is missing or disagrees with the rules, a missing calibration or timing folder, and
    P7-2 rows without `lmhold` and `lmgen` (`p7_2`: rows, a JSON path or None for the CNN / ViT manifest's). A configuration or
    generate mission without a complete timing record has no timed request (listed in the manifest as `no_timed_request`).
    Returns {pred, gen, peaks, manifest}."""
    out = Path(OUT)
    if cells_exist():
        raise lb.LockboxError("lmhold cells already exist: the LLM holdout must be frozen and committed before it is measured")
    present = [out / n for n in OUT_NAMES if (out / n).exists()]
    if present:
        raise lb.LockboxError(f"{present[0]} exists: it is the committed record of the frozen LLM predictions")
    for n in (RULES_NAME, PEAK_NAME):
        if not (Path(FROZEN) / n).is_file():
            raise lb.LockboxError(f"{Path(FROZEN) / n} is missing: run the CNN / ViT freeze (lockbox6.py freeze) first")
    rules, rules_sha = _load_rules(margin)
    lm_model = _load_lm(rules)
    cal_path = Path(lm_calibration) if lm_calibration is not None else default_calibration()
    bundle = r7freeze.load_bundle()
    if bundle["rules"] != rules:
        raise lb.LockboxError("the R7 bundle's rules differ from frozen/rules.json: the two freezes must read the same exit checks")
    man0 = bundle.get("man") or {}
    sealed = man0.get("sealed_sha")
    if not sealed or not re.fullmatch(r"[0-9a-f]{64}", str(sealed)):
        raise lb.LockboxError("the CNN / ViT freeze manifest records no sealed_sha (Ruling 82): the LLM freeze needs it to score sealed cells")
    status, p7_rows, checkable = _load_p7_2(p7_2, man0)
    if not ((bundle.get("calibration") or {}).get("lm") or {}).get("sha256"):
        raise lb.LockboxError("the CNN / ViT freeze manifest has no calibration.lm record: the LM timing calibration must be pinned by it (Ruling 99)")
    cal = r7freeze.lm_calibration(bundle, cal_path)                       # a missing / invalid file, or a different one from the bundle's, raises
    peak_path = Path(FROZEN) / PEAK_NAME
    cfgs, gens, matrix_path = registry()
    pinned = verify_pins(man0, peak_path, matrix_path, sorted({c[1] for c in cfgs}), gens)
    tdir = Path(timing_lm) if timing_lm is not None else timing_dir()
    notes: list = []
    lmt_all = lm.load_lm_timing(tdir, notes, calibration=cal)
    if not lmt_all:
        raise lb.LockboxError(f"no usable LM timing record under {tdir}" + (f" ({notes[0]})" if notes else ""))
    if checkable:
        check_p7_2_rows(p7_rows, status, lmt_all, cfgs, gens, man0)
    uncal = {k: r for k, r in lmt_all.items() if not r.calibrated}          # Ruling 99, Minor 3: never gated on raw timing
    lmt = {k: r for k, r in lmt_all.items() if r.calibrated}
    peak_model = peaks.load_peak_model(peak_path, explicit=True)
    prows, krows, absent = [], [], []
    for cfg in cfgs:
        rows, why = _config_rows(cfg, lm_model, lmt, rules, status, uncal)
        prows += rows
        krows += _peak_rows(rows, peak_model)
        if why:
            absent.append(f"{cfg[0]} timed: {why}")
    grows = []
    for g in gens:
        rows, prow, why = _mission_rows(g, bundle, lm_model, lmt, rules, status, peak_model, uncal)
        grows += rows
        krows += prow
        absent += why
    pred = pd.DataFrame(prows, columns=PRED_COLS)
    gen = pd.DataFrame(grows, columns=GEN_COLS)
    gen["i"] = gen["i"].astype("Int64")
    pk = pd.DataFrame(krows, columns=PEAK_COLS)
    spec = pred[(pred["request"] == "spec") & (pred["phase"] == "prefill")].set_index("model")["tier"].to_dict()
    mismatch = {s: {"expected": e, "frozen": spec.get(s)} for s, e in EXPECTED_SUPPORT.items() if spec.get(s) != e}
    out.mkdir(parents=True, exist_ok=True)
    pred.to_csv(out / PRED_NAME, index=False)
    gen.to_csv(out / GEN_NAME, index=False)
    pk.to_csv(out / PEAK_PRED_NAME, index=False)
    sha = runlog.file_hash
    man = {"schema": SCHEMA, "frozen_at_ns": time.time_ns(), "frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "margin": float(margin), "prereg_commit": r7freeze.PREREG_COMMIT, "protocol_commit": r7.PROTOCOL_COMMIT,
           "rules": rules, "rules_file": {"path": str(Path(FROZEN) / RULES_NAME), "sha256": rules_sha},
           "peak_model": {"path": str(peak_path), "sha256": sha(peak_path)},
           "lm_model": {"path": str(lm.R7_LM_JSON), "sha256": sha(lm.R7_LM_JSON), "variant": lm_model.r7_meta_.get("variant"),
                        "lm_table_sha256": lm_model.r7_meta_["lm_table_sha256"], "band": lm_model.band_, "band_source": lm_model.band_source_,
                        "training_stems": sorted({m for m, _ in lm_model.seen_}), "calibrated_ok": bool(lm_model.r7_meta_["calibrated_ok"])},
           "lm_calibration": {"path": cal["path"], "sha256": cal["sha256"], "modes": cal["modes"]},
           "timing": {"dir": str(tdir), "files": {Path(s).name: sha(s) for r in lmt_all.values() for s in r.sources}, "records": len(lmt_all),
                      "uncalibrated": sorted("|".join(map(str, k)) for k in uncal), "notes": notes},
           "p7_2": [{**r, "status": status[str(r["holdout"])]} for r in p7_rows], "p7_2_status": status, "p7_2_timing_end_checked": checkable,
           "sealed_sha": sealed, "pinned_to_cnn_vit_manifest": pinned,
           "configs": [{"id": c[0], "stem": c[1], "quant": c[2], "seq": c[3], "cpu_mhz": c[4]} for c in cfgs],
           "generate": [{"profile": g[0], "cpu_mhz": g[1], "stem": g[2], "quant": g[3], "seq": g[4], "gen": g[5],
                         "path": f"host/missions/{g[0]}.json", "sha256": sha(MISSION_DIR / f"{g[0]}.json")} for g in gens],
           "matrix_v8": {"path": str(matrix_path), "sha256": sha(matrix_path)},
           "hf_configs": {s: sha(lm.CONFIG_DIR / f"{s}.json") for s in sorted({c[1] for c in cfgs})},
           "counts": {"predictions": len(pred), "gen_rows": len(gen), "peaks": len(pk),
                      "spec_rows": int((pred["request"] == "spec").sum()), "timed_rows": int((pred["request"] == "timed").sum()),
                      "gated": int((pred["role"] == "gated").sum()), "exploratory": int((pred["role"] == "exploratory").sum())},
           "no_timed_request": absent, "expected_support": EXPECTED_SUPPORT, "expected_support_mismatch": mismatch,
           "predictions_sha256": sha(out / PRED_NAME), "gen_predictions_sha256": sha(out / GEN_NAME),
           "peak_predictions_sha256": sha(out / PEAK_PRED_NAME), "code": checks.code_pin()}
    (out / MANIFEST_NAME).write_text(json.dumps(man, indent=2, sort_keys=True, default=str) + "\n")
    runlog.append({"command": "lmhold-freeze", "margin": float(margin), "manifest_sha256": sha(out / MANIFEST_NAME),
                   "predictions_sha256": man["predictions_sha256"], "n_rows": len(pred), "n_gen_rows": len(gen),
                   "rules": {k: rules[k] for k in ("llm_blind_candidate", "llm_calibrated_enabled")}})
    return {"pred": pred, "gen": gen, "peaks": pk, "manifest": man}


# ------------------------------------------------------------------ score (Task 12b)

SCORE_OUT = r7.OUT                                              # where lmhold.md and lmhold_*.csv go (reports/r7); tests monkeypatch it
REPORT_NAME = "lmhold.md"
CONFIG_KEY = ["model", "quant", "seq", "gen", "cpu_mhz", "threads"]
ENERGY_COLS = ["holdout", "id", "config_key", "model", "quant", "seq", "gen", "cpu_mhz", "group", "request", "phase", "tier", "quote_tier", "role",
               "pred", "lo", "hi", "truth", "ape", "covered", "n_cells", "reason", "p7_2_status", "pred_unrestricted", "ape_unrestricted",
               "covered_unrestricted"]
SEALED_KEYS = ("run_meta_sha256", "sha256")


def _bundle():
    """The frozen R7 bundle (seam: tests replace it)."""
    return r7freeze.load_bundle()


def _catalogue() -> pd.DataFrame:
    return data.catalogue()


SEALED_NAME = "p7_sealed_manifest.sha256"                       # the sealed-data manifest the CNN / ViT freeze copies into frozen/ (Ruling 103)


def _verify_sealed_local(cells: pd.DataFrame, sealed_manifest, sealed_sha) -> None:
    """Local fallback of `lockbox6.verify_sealed_cells(cells, sealed_manifest, sealed_sha)` (Ruling 102 / 103; the controller removes it at merge):
    `sealed_manifest` is a sha256sum-format file whose own sha256 must be `sealed_sha`; every cell's run_meta.json sha256 must equal the entry whose
    path ends `<cell_id>/run_meta.json`. LockboxError for a missing file, a wrong manifest sha, a missing entry or a mismatch."""
    p = Path(sealed_manifest)
    if not p.is_file():
        raise lb.LockboxError(f"sealed-data manifest {p} does not exist (the freeze copies it into frozen/)")
    if not sealed_sha or runlog.file_hash(p) != sealed_sha:
        raise lb.LockboxError(f"sealed-data manifest {p} has another sha256 than the freeze's sealed_sha {str(sealed_sha)[:12]}")
    entries = {}
    for line in p.read_text().splitlines():
        m = re.match(r"^([0-9a-f]{64})\s+\*?(.+?)\s*$", line)
        if m and m.group(2).endswith("/run_meta.json"):
            entries[Path(m.group(2)).parent.name] = m.group(1)
    bad = []
    for c in cells.itertuples():
        if c.cell_id not in entries:
            bad.append(f"{c.cell_id}: not in the sealed manifest")
        elif runlog.file_hash(Path(c.path) / "run_meta.json") != entries[c.cell_id]:
            bad.append(f"{c.cell_id}: run_meta.json differs from the sealed record")
    if bad:
        raise lb.LockboxError(f"{len(bad)} holdout cell(s) are not the sealed cells (Ruling 102): {bad[:5]}")


def verify_sealed(cells: pd.DataFrame, sealed_manifest, sealed_sha) -> None:
    """`lockbox6.verify_sealed_cells(cells, sealed_manifest, sealed_sha)` (Task 11's shared helper) when it exists, else the local fallback above."""
    getattr(lockbox6, "verify_sealed_cells", _verify_sealed_local)(cells, sealed_manifest, sealed_sha)


def _timings(man: dict, bundle: dict) -> tuple:
    """(calibrated records, uncalibrated records) of the frozen timing folder as the freeze built them: through the frozen calibration, with every
    file's sha256 and the set of files checked against the manifest (a file that is new or changed since the freeze changes the record)."""
    cal = r7freeze.lm_calibration(bundle, man["lm_calibration"]["path"])
    if cal["sha256"] != man["lm_calibration"]["sha256"]:
        raise lb.LockboxError("the LM timing calibration changed since the LLM freeze")
    lmt_all = lm.load_lm_timing(Path(man["timing"]["dir"]), [], calibration=cal)
    got = {Path(s).name: runlog.file_hash(s) for r in lmt_all.values() for s in r.sources}
    if got != man["timing"]["files"]:
        raise lb.LockboxError(f"the LM timing files differ from the LLM freeze's record: {sorted(set(got.items()) ^ set(man['timing']['files'].items()))[:3]}")
    return {k: r for k, r in lmt_all.items() if r.calibrated}, {k: r for k, r in lmt_all.items() if not r.calibrated}


def recompute_tiers(man: dict, bundle: dict, lm_model, pred: pd.DataFrame, gen: pd.DataFrame) -> tuple:
    """({(id, request): tier}, {(profile, request): mission tier or "none"}) recomputed from the frozen inputs (the freeze manifest `man`, the bundle,
    the LM model and the timing files, each checked against the manifest) with the freeze's own tier code (`_tier_pair`, `r7freeze.predict_mission`)."""
    lmt, _ = _timings(man, bundle)
    cfgs, gens, matrix_path = registry()
    verify_pins(bundle["man"], Path(FROZEN) / PEAK_NAME, matrix_path, sorted({c[1] for c in cfgs}), gens)
    cfg = {}
    for c in cfgs:
        for request in REQUESTS:
            if request == "timed" and _timed_gap((c[1], c[3], c[2], c[4]), lmt, {}):
                continue
            cfg[(c[0], request)] = _tier_pair(request, c[1], c[2], c[3], c[4], 4, lm_model, lmt)[0].tier
    mis = {}
    for g in gens:
        prof = _profile(g, bundle)
        for request in REQUESTS:
            if request == "timed" and _timed_gap((g[2], g[4], g[3], g[1]), lmt, {}):
                continue
            res = r7freeze.predict_mission(prof, bundle, lm=lm_model, request=request, lm_timings=lmt, llm_blind_candidate=(request == "spec"))
            mis[(g[0], request)] = res["mission_tier"] or "none"
    return cfg, mis


def _truth(cfg_cells: pd.DataFrame, der: pd.DataFrame) -> pd.DataFrame:
    """The configuration truth: `lm.lm_cell_table(..., sources=("lmhold",))` over the scorable configuration cells, averaged per configuration
    (mean prefill / decode mJ per token and the cells counted), with `cell_ids` and the per-cell table's rows in `.attrs["cells"]`."""
    ct = lm.lm_cell_table(cfg_cells, der, sources=(SOURCE,))
    if not len(ct):
        out = pd.DataFrame(columns=[*CONFIG_KEY, "prefill_mJ_per_token", "decode_mJ_per_token", "n_cells", "cell_ids"])
    else:
        g = ct.groupby(CONFIG_KEY, sort=True, as_index=False)
        out = g.agg(prefill_mJ_per_token=("prefill_mJ_per_token", "mean"), decode_mJ_per_token=("decode_mJ_per_token", "mean"),
                    n_cells=("cell_id", "size"), cell_ids=("cell_id", lambda x: ";".join(sorted(x))))
    out.attrs["cells"] = ct
    return out


def _key(r) -> tuple:
    return (r.model, r.quant, int(r.seq), int(r.gen), int(r.cpu_mhz), int(r.threads))


def energy_frame(pred: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """One row per frozen prediction row (configuration x request x phase) with the measured mean mJ per token of that configuration and phase (NaN
    and n_cells 0 when it has no scorable cell), the frozen ape and band coverage and the unrestricted prediction's (exploratory). `tier` and
    `role` are the frozen ones, never re-derived from a number."""
    tr = {_key(t): t for t in truth.itertuples()}
    rows = []
    for r in pred.itertuples():
        t = tr.get(_key(r))
        y, n = (float(getattr(t, f"{r.phase}_mJ_per_token")), int(t.n_cells)) if t is not None else (float("nan"), 0)
        rows.append({"holdout": r.holdout, "id": r.id, "config_key": r.config_key, "model": r.model, "quant": r.quant, "seq": int(r.seq), "gen": int(r.gen),
                     "cpu_mhz": int(r.cpu_mhz), "group": r.group, "request": r.request, "phase": r.phase, "tier": r.tier, "quote_tier": r.quote_tier,
                     "role": r.role, "pred": r.pred_mJ_per_token, "lo": r.lo_mJ_per_token, "hi": r.hi_mJ_per_token, "truth": y,
                     "ape": lockbox6._ape(r.pred_mJ_per_token, y), "covered": lockbox6._covered(r.lo_mJ_per_token, r.hi_mJ_per_token, y), "n_cells": n,
                     "reason": r.reason, "p7_2_status": r.p7_2_status if isinstance(r.p7_2_status, str) else "",
                     "pred_unrestricted": r.pred_unrestricted_mJ_per_token, "ape_unrestricted": lockbox6._ape(r.pred_unrestricted_mJ_per_token, y),
                     "covered_unrestricted": lockbox6._covered(r.lo_unrestricted_mJ_per_token, r.hi_unrestricted_mJ_per_token, y)})
    return pd.DataFrame(rows, columns=ENERGY_COLS)


def _peak_pred(ppred: pd.DataFrame) -> pd.DataFrame:
    """The configuration peak predictions per cell x request: a cell's measured peak is the largest over prefill and decode (P7-6), so its frozen
    envelope is the larger of the two phases' (tier, role and status are the same for both)."""
    c = ppred[ppred["holdout"] == HOLDOUT_CONFIG]
    if not len(c):
        return c
    g = c.groupby(["holdout", "id", "request"], sort=False, as_index=False).agg(tier=("tier", "first"), role=("role", "first"),
                                                                                   pred_peak_W=("pred_peak_W", "max"), p7_2_status=("p7_2_status", "first"))
    return g


def _read_frozen(frozen: Path) -> tuple:
    man_path = frozen / MANIFEST_NAME
    if not man_path.is_file():
        raise lb.LockboxError(f"{man_path} does not exist: freeze the LLM holdout first (lmhold.py freeze)")
    man = json.loads(man_path.read_text())
    if man.get("schema") != SCHEMA:
        raise lb.LockboxError(f"{man_path}: schema {man.get('schema')!r} is not {SCHEMA}")
    for k, n in (("predictions_sha256", PRED_NAME), ("gen_predictions_sha256", GEN_NAME), ("peak_predictions_sha256", PEAK_PRED_NAME)):
        if runlog.file_hash(frozen / n) != man[k]:
            raise lb.LockboxError(f"{frozen / n} changed since the freeze")
    rp = Path(FROZEN) / RULES_NAME
    if runlog.file_hash(rp) != man["rules_file"]["sha256"]:
        raise lb.LockboxError(f"{rp} changed since the freeze")
    out = []
    for n in (PRED_NAME, GEN_NAME, PEAK_PRED_NAME):
        df = pd.read_csv(frozen / n)
        df["p7_2_status"] = df["p7_2_status"].astype(object).where(df["p7_2_status"].notna(), "").astype(str)     # the string "not applicable" survives
        out.append(df)
    return man, man_path, *out


def score(allow_code_change: bool = False, out=None, frozen=None) -> dict:
    """Score the LLM holdout and G1-G3 once (module docstring). Reads the frozen files of `frozen` (default `OUT`), the measured `lmhold` cells (host/
    p7_exclusions.json honoured), writes `lmhold_{energy,missions,peaks,refusals}.csv` and `lmhold.md` to `out` (default `SCORE_OUT`).
    Order: the freeze files, the code pin, the cells and their sealed run_meta sha256 (`frozen/p7_sealed_manifest.sha256`, Ruling 102 / 103), the
    frozen tiers recomputed (refusal correctness), QC, scorable, then the frames. Nothing is written before every check has passed."""
    out, frozen = Path(out or SCORE_OUT), Path(frozen or OUT)
    report = out / REPORT_NAME
    if report.exists():
        raise lb.LockboxError(f"{report} exists: the LLM holdout is scored once")
    man, man_path, pred, gen, ppred = _read_frozen(frozen)
    code = checks.check_code(man["code"], allow_code_change)
    exploratory = bool(code["changed_files"]) or code["relation"] == "not an ancestor of HEAD"
    bundle = _bundle()
    if bundle["rules"] != man["rules"]:
        raise lb.LockboxError("the R7 bundle's rules differ from the LLM freeze's")
    lm_model = lm.load_r7_lm()
    if lm_model is None or runlog.file_hash(lm.R7_LM_JSON) != man["lm_model"]["sha256"]:
        raise lb.LockboxError(f"{lm.R7_LM_JSON} changed since the LLM freeze")
    cat = _catalogue()
    cells = lockbox6.holdout_cells(cat, (SOURCE,), lockbox6.load_exclusions())
    excluded = cells.attrs["excluded"]
    if cells.empty:
        raise lb.LockboxError(f"no {SOURCE} cells under {settings.data_root() / SOURCE / 'cells'}")
    verify_sealed(cells, Path(FROZEN) / SEALED_NAME, man.get("sealed_sha"))         # Ruling 102 / 103: before any derive
    early = lockbox6.check_started_after(cells, man["frozen_at_ns"], man.get("sealed_sha"))
    cfg_tiers, mis_tiers = recompute_tiers(man, bundle, lm_model, pred, gen)
    lockbox6.refusal_check(pred, cfg_tiers)
    lockbox6.refusal_check(gen.rename(columns={"profile": "id"}), {(k[0], k[1]): v for k, v in mis_tiers.items()})
    der = derive.derive_all(cells)
    qc_df = lockbox6.holdout_qc(cells, der)
    is_gen = np.array([bool((data.read_meta(p).get("mission") or {})) for p in cells["path"]], dtype=bool)
    cfg_s, gen_s = (lockbox6.scorable(x, qc_df) for x in (cells[~is_gen].reset_index(drop=True), cells[is_gen].reset_index(drop=True)))
    dropped = cfg_s.attrs["dropped"] + gen_s.attrs["dropped"]
    if cfg_s.empty:
        raise lb.LockboxError(f"no scorable {SOURCE} configuration cell (dropped: {dropped[:3]})")
    truth = _truth(cfg_s, der)
    energy = energy_frame(pred, truth)
    missions = lockbox6.mission_frame(gen_s, gen, HOLDOUT_GEN)
    pid = {r.cell_id: f"{r.model}|{r.quant}|{r.seq}|{r.gen}|{r.cpu_mhz}|{r.threads}" for r in truth.attrs["cells"].itertuples()}
    cid = dict(zip(pred["config_key"], pred["id"]))
    cfg_c = cfg_s[cfg_s["cell_id"].isin(pid)].assign(pred_id=lambda d: [cid.get(pid[c], "") for c in d["cell_id"]], group="llm")
    gen_c = gen_s.assign(pred_id=[lockbox6._mission_name(p) for p in gen_s["path"]], group="llm")
    pk = pd.concat([lockbox6.peak_frame(cfg_c, _peak_pred(ppred), lockbox6.LM_PEAK_LABELS, HOLDOUT_CONFIG),
                    lockbox6.peak_frame(gen_c, ppred[ppred["holdout"] == HOLDOUT_GEN], lockbox6.MISSION_PEAK_LABELS, HOLDOUT_GEN)], ignore_index=True)
    pk["group"] = "llm"
    frames = {"energy": energy, "missions": missions, "peaks": pk, "refusals": lockbox6.refusal_frame(energy, missions)}
    label = ("EXPLORATORY: the scoring code changed since the freeze (" + ", ".join(code["changed_files"]) + ")"
             if exploratory else "confirmatory: frozen models, frozen predictions, unchanged code")
    text = render(frames, truth, man, label, dropped, excluded, early, len(cfg_s) + len(gen_s))
    lockbox6.write_frames(frames, "lmhold", out)
    report.write_text(text)
    runlog.append({"command": "lmhold-score", "label": label, "n_cells": len(cells), "n_scored_config_cells": len(cfg_s), "n_scored_gen_cells": len(gen_s),
                   "n_dropped": len(dropped), "n_excluded": len(excluded), "manifest_sha256": runlog.file_hash(man_path)})
    return {**frames, "truth": truth, "label": label, "report": text, "dropped": dropped, "early": early}


def _agg(df: pd.DataFrame, ape: str, by: list) -> pd.DataFrame:
    rows = []
    for k, g in df.groupby(by, sort=True):
        k = k if isinstance(k, tuple) else (k,)
        a = g[ape].astype(float) if ape in g else pd.Series(dtype=float)
        rows.append({**dict(zip(by, k)), "rows": len(g), "gated": int((g["role"] == "gated").sum()),
                     "median_ape": float(a.median()) if a.notna().any() else float("nan"), "max_ape": float(a.max()) if a.notna().any() else float("nan"),
                     "coverage": float(g["covered"].dropna().astype(bool).mean()) if g["covered"].notna().any() else float("nan")})
    return pd.DataFrame(rows)


def render(frames: dict, truth: pd.DataFrame, man: dict, label: str, dropped: list, excluded: list, early: list, n_scored: int) -> str:
    """lmhold.md: header, truth, energy / missions / peaks per request and tier, the exploratory rows, refusals with their exploratory ape, the P7-2
    status of the gated rows (Ruling 94) and the LLM flag from this holdout alone (the other flags need lockbox 6: `cli.py battery-ready --round r7`)."""
    import lockbox2 as lb2
    en, ms, pk = frames["energy"], frames["missions"], frames["peaks"]
    fl = tiers.split_flags({"energy": en, "missions": ms, "peaks": pk, "scored": {"lmhold"}, "llm_calibrated_enabled": bool(man["rules"]["llm_calibrated_enabled"]),
                            "frozen_m": man["margin"]}, man["margin"], man["margin"])["BATTERY_READY_LLM"]
    flag = lb2._md(pd.DataFrame([{"gate": g["gate"], "passed": g["passed"], "value": g["value"]} for g in fl["gates"]]))
    x = en[en["role"] == "exploratory"]
    gated = pd.concat([en[en["role"] == "gated"], ms[(ms["role"] == "gated") & (ms["cell_id"] != "")]])
    p7 = gated["p7_2_status"].astype(str).replace("", "none").value_counts() if len(gated) else pd.Series(dtype=int)
    L = [r7freeze.header_line("exploratory" if label.startswith("EXPLORATORY") else "") + "\n",
         f"# LLM holdout and generate missions G1-G3 (R7 Phase 7), scored once\n\n**{label}.** Predictions frozen at {man['frozen_at']}; the holdout cells were "
         f"measured sealed before the freeze (Ruling 82; sealed manifest sha256 `{man.get('sealed_sha')}`); every one of the {n_scored} scored cells has the "
         f"run_meta.json sha256 of its sealed entry (Ruling 102); {len(early)} cells started before the freeze. M = {man['margin']:g}. Excluded by "
         f"`host/p7_exclusions.json`: {', '.join(excluded) or 'none'}. Dropped (not QC-primary, alignment): "
         + ("; ".join(f"{c} ({w})" for c, w in dropped) or "none") + ".\n",
         "## Truth (mean mJ per token over the scorable cells of a configuration)\n\n" + lb2._md(truth.drop(columns=["cell_ids"], errors="ignore")),
         "## Energy, per request, tier and phase (percent in APE)\n\n" + lb2._md(_agg(en, "ape", ["request", "tier", "phase"]), pct=("median_ape", "max_ape", "coverage")),
         "## Missions G1-G3, per request and tier (the calibrated band is the LM LOMO band, Ruling 97)\n\n"
         + lb2._md(_agg(ms[ms["cell_id"] != ""], "ape", ["request", "tier"]), pct=("median_ape", "max_ape", "coverage")),
         "## Peaks, per request and tier (coverage = measured peak inside the envelope)\n\n"
         + lb2._md(pk.groupby(["request", "tier"]).agg(rows=("id", "size"), coverage=("covered", lambda c: float(c.dropna().astype(bool).mean())
                                                                                      if c.notna().any() else float("nan"))).reset_index(), pct=("coverage",)),
         "## Exploratory energy rows (never part of a gate; ape of the frozen number and of the unrestricted one)\n\n"
         + lb2._md(x[["id", "model", "quant", "request", "phase", "tier", "truth", "pred", "ape", "pred_unrestricted", "ape_unrestricted"]], pct=("ape", "ape_unrestricted")),
         "## Refusals (frozen reason; exploratory ape of the unrestricted prediction)\n\n" + lb2._md(frames["refusals"].drop(columns=["holdout"]), pct=("ape_unrestricted",)),
         "## P7-2 status of the gated rows (Ruling 94: carried, nothing excluded)\n\n" + ("".join(f"- {k}: {v} rows\n" for k, v in p7.items()) or "_no gated rows_\n"),
         "## BATTERY_READY_LLM from this holdout alone (the other flags need lockbox 6: `cli.py battery-ready --round r7`)\n\n" + flag]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("freeze")
    p.add_argument("--margin", type=float, default=DEFAULT_MARGIN)
    p.add_argument("--timing-lm", default=None, help="LM holdout timing folder (default ~/pi-power-data/r7/timing/p7_d2/lm_holdout)")
    p.add_argument("--lm-calibration", default=None, help="LM timing calibration (default reports/r7/p7/lm_timing_calibration.json)")
    p.add_argument("--p7-2", default=None, help="JSON of P7-2 rows {holdout, timing_end, monsoon_start, monsoon_end} (default: the p7_2 of "
                                                "frozen/lockbox6_frozen.json)")
    q = sub.add_parser("score", help="score the frozen LLM holdout against the measured lmhold cells (once; Task 20)")
    q.add_argument("--allow-code-change", action="store_true", help="score although the code changed since the freeze (outputs say EXPLORATORY)")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "freeze":
            out = freeze(a.margin, a.timing_lm, a.lm_calibration, a.p7_2)
            p, m = out["pred"], out["manifest"]
            print(p.groupby(["request", "tier", "role"]).size().rename("rows").reset_index().to_string(index=False))
            g = out["gen"]
            print(g[g["label"] == lockbox4.TOTAL][["profile", "request", "tier", "role", "E_J", "lo_J", "hi_J", "complete"]].to_string(index=False))
            for line in m["no_timed_request"]:
                print(f"WARNING no timed request: {line}")
            if m["expected_support_mismatch"]:
                print(f"WARNING spec support differs from the P7-1 expectation: {m['expected_support_mismatch']}")
            print(f"frozen -> {OUT}; commit reports/r7/frozen_llm/, tag r7-llm-frozen, before measuring the LLM holdout")
        else:
            out = score(a.allow_code_change)
            print(out["label"])
            print(f"scored -> {SCORE_OUT}; flags: cli.py battery-ready --round r7")
    except lb.LockboxError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
