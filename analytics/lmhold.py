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

`score` (Task 12b, after Task 11's shared scoring helpers exist) is a stub.

  python lmhold.py freeze [--margin 0.25] [--timing-lm DIR] [--lm-calibration PATH] [--p7-2 FILE]
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import lm
import lockbox as lb
import lockbox4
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
    (ISO), or {"p7_2": that list} (the freeze manifest's key). `lmhold` and `lmgen` are both required (Ruling 94 / N2); the status is
    `r7freeze.p7_2_status`, which refuses mixed naive / aware timestamps. LockboxError for anything else."""
    if isinstance(rows, dict):
        rows = rows.get("p7_2")
    if not isinstance(rows, list) or not rows:
        raise lb.LockboxError("p7_2: need a list of {holdout, timing_end, monsoon_start, monsoon_end} rows (Ruling 94)")
    out = {}
    for r in rows:
        try:
            out[str(r["holdout"])] = r7freeze.p7_2_status(r["timing_end"], r["monsoon_start"], r["monsoon_end"])
        except (KeyError, TypeError, ValueError) as exc:
            raise lb.LockboxError(f"p7_2 row {r!r} is unusable: {exc}") from None
    missing = [h for h in (HOLDOUT_CONFIG, HOLDOUT_GEN) if h not in out]
    if missing:
        raise lb.LockboxError(f"p7_2 has no row for {', '.join(missing)}: every timed / calibrated LLM row carries its holdout's status (Ruling 94)")
    return out, rows


def _load_p7_2(p7_2) -> tuple:
    """`p7_2_statuses` of `p7_2` (rows, a JSON path or None). None reads the `p7_2` of the CNN / ViT freeze manifest, when it has one."""
    if p7_2 is None:
        mp = Path(r7freeze.MANIFEST)
        p7_2 = json.loads(mp.read_text()).get("p7_2") if mp.is_file() else None
        if p7_2 is None:
            raise lb.LockboxError(f"no P7-2 timestamps: pass --p7-2 FILE (rows of {{holdout, timing_end, monsoon_start, monsoon_end}}); "
                                  f"{mp} has none")
    elif isinstance(p7_2, (str, Path)):
        try:
            p7_2 = json.loads(Path(p7_2).read_text())
        except (OSError, ValueError) as exc:
            raise lb.LockboxError(f"P7-2 file {p7_2} is unreadable: {exc}") from None
    return p7_2_statuses(p7_2)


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


def _config_rows(cfg: tuple, lm_model, lmt: dict, rules: dict, status: dict) -> tuple:
    """(rows, absent) of one configuration (id, stem, quant, seq, MHz): both phases of the spec request and, when a complete
    timing record exists, of the timed request. `absent` is the reason the timed request is missing, else None."""
    cid, stem, quant, seq, mhz = cfg
    gen, threads = 32, 4
    key = (stem, seq, quant, mhz)
    pred = lm_model.predict(stem, quant, seq, mhz, threads)           # decode is the step at KV context seq, as the cells measure it
    band, src = float(lm_model.band_), lm_model.band_source_
    base = tiers.Context(**tiers.lm_context(lm_model, {}, mhz), **r7freeze.lm_support_fields())
    rec = lmt.get(key)
    rows, absent = [], None
    for request in REQUESTS:
        if request == "spec":
            t = tiers.llm_blind_support(stem, quant, seq, mhz, base, threads, 1)
            quote = tiers.tier_of(tiers.request_of({"kind": "generate", "model": stem, "prompt_tokens": seq, "quant": quant}), base)
            gated = t.tier == tiers.BLIND and bool(rules["llm_blind_candidate"])
            reason = t.reason + ("" if rules["llm_blind_candidate"] or t.tier != tiers.BLIND else " (candidate: P4-a and P4-b not both met)")
        else:
            if rec is None or not rec.complete:
                absent = f"no complete LM timing record at {mhz} MHz for {stem} seq {seq} {quant}" + ("" if rec is None else " (one mode missing)")
                continue
            ctx = dataclasses.replace(base, **tiers.lm_context(lm_model, lmt, mhz))
            t = quote = tiers.tier_of(tiers.request_of({"kind": "generate", "model": stem, "prompt_tokens": seq, "quant": quant}), ctx)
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


def _mission_rows(g: tuple, bundle: dict, lm_model, lmt: dict, rules: dict, status: dict, peak_model: pd.DataFrame) -> tuple:
    """(mission rows, peak rows, absent reasons) of G1-G3 `g` = (profile, MHz, stem, quant, seq, gen) for both requests."""
    name, mhz, stem, quant, seq, gen = g
    path = MISSION_DIR / f"{name}.json"
    if not path.is_file():
        raise lb.LockboxError(f"mission profile {path} is missing")
    prof = mission.expand_profile(json.loads(path.read_text()), mhz, MISSION_FIXED["fan_mode"], bundle["ctx"].rig, "swap", quant=quant)
    unres = copy.copy(lm_model)                                         # the same fit with the calibrated check forced on: the unrestricted number
    unres.r7_meta_ = {**lm_model.r7_meta_, "calibrated_ok": True}
    rows, prow, absent = [], [], []
    for request in REQUESTS:
        rec = lmt.get((stem, seq, quant, mhz))
        if request == "timed" and (rec is None or not rec.complete):
            absent.append(f"{name} timed: no complete LM timing record at {mhz} MHz for {stem} seq {seq} {quant}")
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
    status, p7_rows = _load_p7_2(p7_2)
    lm_model = _load_lm(rules)
    cal_path = Path(lm_calibration) if lm_calibration is not None else default_calibration()
    bundle = r7freeze.load_bundle()
    if bundle["rules"] != rules:
        raise lb.LockboxError("the R7 bundle's rules differ from frozen/rules.json: the two freezes must read the same exit checks")
    cal = r7freeze.lm_calibration(bundle, cal_path)                       # a missing / invalid file, or a different one from the bundle's, raises
    tdir = Path(timing_lm) if timing_lm is not None else timing_dir()
    notes: list = []
    lmt = lm.load_lm_timing(tdir, notes, calibration=cal)
    if not lmt:
        raise lb.LockboxError(f"no usable LM timing record under {tdir}" + (f" ({notes[0]})" if notes else ""))
    peak_path = Path(FROZEN) / PEAK_NAME
    peak_model = peaks.load_peak_model(peak_path, explicit=True)
    cfgs, gens, matrix_path = registry()
    prows, krows, absent = [], [], []
    for cfg in cfgs:
        rows, why = _config_rows(cfg, lm_model, lmt, rules, status)
        prows += rows
        krows += _peak_rows(rows, peak_model)
        if why:
            absent.append(f"{cfg[0]} timed: {why}")
    grows = []
    for g in gens:
        rows, prow, why = _mission_rows(g, bundle, lm_model, lmt, rules, status, peak_model)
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
           "timing": {"dir": str(tdir), "files": {Path(s).name: sha(s) for r in lmt.values() for s in r.sources}, "records": len(lmt),
                      "notes": notes},
           "p7_2": [{**r, "status": r7freeze.p7_2_status(r["timing_end"], r["monsoon_start"], r["monsoon_end"])} for r in p7_rows],
           "p7_2_status": status,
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

def score(*args, **kwargs):
    raise NotImplementedError("lmhold.score is written after Task 11 creates the shared scoring helpers (Task 12b)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("freeze")
    p.add_argument("--margin", type=float, default=DEFAULT_MARGIN)
    p.add_argument("--timing-lm", default=None, help="LM holdout timing folder (default ~/pi-power-data/r7/timing/p7_d2/lm_holdout)")
    p.add_argument("--lm-calibration", default=None, help="LM timing calibration (default reports/r7/p7/lm_timing_calibration.json)")
    p.add_argument("--p7-2", default=None, help="JSON of P7-2 rows {holdout, timing_end, monsoon_start, monsoon_end} (default: the p7_2 of "
                                                "frozen/lockbox6_frozen.json)")
    sub.add_parser("score")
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
            score()
    except lb.LockboxError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
