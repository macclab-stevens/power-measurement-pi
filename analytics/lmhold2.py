"""Holdout-2 freeze entry point for LLM configurations (`H21`..`H30`) and missions (`G4`..`G6`).

Reuses `LMR8Model`, `tiers_r8`, `peaks_r8`, and `r8freeze.predict_mission_r8`. Pins
every shared input against `lockbox7_frozen.json`, enforces P7-2 24h timing separation
against `--planned-start`, and emits predictions for all configs/missions in both
`spec` and `timed` requests.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

import data
import derive
import lm
import lm_r8
import lmhold
import lockbox as lb
import lockbox4
import lockbox6
import lockbox7
import lockbox_checks as checks
import mission
import peaks
import peaks_r8
import r7freeze
import r8
import r8freeze
import r8score
import runlog
import settings
import tiers
import tiers_r8

HOLDOUT_CONFIG = "lmhold2"
HOLDOUT_GEN = "lmgen2"
SCHEMA = "r8-lmhold2-freeze-1"
OUT = r8freeze.OUT_FROZEN_LLM

PRED_NAME = "lmhold2_predictions.csv"
GEN_NAME = "lmgen2_predictions.csv"
PEAK_PRED_NAME = "lmhold2_peak_predictions.csv"
MANIFEST_NAME = "lmhold2_frozen.json"
OUT_NAMES = (PRED_NAME, GEN_NAME, PEAK_PRED_NAME, MANIFEST_NAME)

PRED_COLS = [*lmhold.PRED_COLS]
GEN_COLS = [*lmhold.GEN_COLS]
PEAK_COLS = [*lmhold.PEAK_COLS]


def registry() -> tuple[list, list, Path]:
    """Return `(LM_HOLDOUT2, GENERATE4, matrix_r8h_path)` from `host/matrix_r8h.py`."""
    h = lockbox7.host()
    return list(h.LM_HOLDOUT2), list(h.GENERATE4), Path(h.__file__).resolve()


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_pins(
    man: dict,
    peak_path: Path | None,
    matrix_path: Path,
    stems: list[str],
    gens: list,
    manifests_dir: Path,
) -> list[str]:
    """Verify every shared file sha256 matches `lockbox7_frozen.json`."""
    checks_list: list[tuple[str, Path, dict]] = []
    missing: list[str] = []

    def _add(name: str, path: Path, rec: dict | None):
        if not isinstance(rec, dict) or not rec.get("sha256"):
            missing.append(name)
        else:
            checks_list.append((name, path, rec))

    if peak_path is not None:
        _add("peak_model", peak_path, man.get("peak_model"))
    elif not isinstance(man.get("peak_model"), dict) or not man["peak_model"].get("sha256"):      # not on disk yet: the pin record must exist
        missing.append("peak_model")
    _add("matrix_r8h", matrix_path, man.get("matrix_r8h"))

    hf = man.get("hf_configs") or {}
    for s in sorted(set(stems)):
        _add(f"hf_configs.{s}", lm.CONFIG_DIR / f"{s}.json", hf.get(s))

    mr8 = man.get("manifests_r8") or {}
    for g in ("lmh2", "lmgen2"):
        _add(f"manifests_r8.{g}", manifests_dir / f"{g}.jsonl", mr8.get(g))

    mis_man = man.get("missions") or {}
    mdir = settings.HERE.parent / "host" / "missions"
    for g in gens:
        name = g[0]
        p = mdir / f"{name}.json"
        if not p.is_file():
            missing.append(f"mission.{name}")
        elif name in mis_man:
            checks_list.append((f"mission.{name}", p, mis_man[name]))

    inp = man.get("inputs") or {}
    if "lm_model" in inp:
        lp = Path(inp["lm_model"]["path"])
        checks_list.append(("inputs.lm_model", lp, inp["lm_model"]))
    if "lm_table" in inp:
        ltp = Path(inp["lm_table"]["path"])
        checks_list.append(("inputs.lm_table", ltp, inp["lm_table"]))

    if missing:
        raise lb.LockboxError(
            f"lockbox7_frozen.json lacks pin record(s) {', '.join(missing)}: run vision freeze cleanly first"
        )

    bad = [f"{n} ({p})" for n, p, rec in checks_list if not p.is_file() or runlog.file_hash(p) != rec["sha256"]]
    if bad:
        raise lb.LockboxError(f"pin sha256 mismatch against lockbox7_frozen.json: {'; '.join(bad)}")
    return [n for n, _, _ in checks_list]


def _lm_tier_pair(
    request: str,
    stem: str,
    quant: str,
    seq: int,
    mhz: int,
    threads: int,
    lm_model,
    lmt: dict,
    rules: dict,
) -> tuple[tiers.Tier, tiers.Tier, bool]:
    """Return `(freeze_tier, quote_tier, is_blind_candidate)` for an LM configuration."""
    lm_eff = r8freeze._lm_with_r7_meta(lm_model)
    stems = sorted({m for m, _ in lm_eff.seen_})
    lm_fields = tiers.lm_context(lm_eff, lmt if request == "timed" else {}, mhz)
    base_ctx = tiers.Context(**lm_fields, **r7freeze.lm_support_fields(stems))
    r8_ctx = tiers_r8.tier_context_r8(base_ctx, rules, ())
    req = tiers.Request(llm=True, model=stem, quant=quant, seq=seq, threads=threads, batch=1)
    quote = tiers_r8.tier_of_r8(req, r8_ctx, timed=(request == "timed"))

    if request == "spec":
        cand = tiers.llm_blind_support(stem, quant, seq, mhz, base_ctx, threads, 1)
        return cand, quote, (cand.tier != tiers.REFUSE)
    return quote, quote, False


def _config_rows(
    cfg: tuple,
    lm_model,
    lmt: dict,
    rules: dict,
    uncal: dict | None = None,
) -> tuple[list[dict], str | None]:
    """Build 4 rows (2 requests x 2 phases) for one holdout-2 LM config, never dropping missing timed records."""
    cid, stem, quant, seq, mhz = cfg
    gen, threads = 32, 4
    key = (stem, seq, quant, mhz)
    pred = lm_model.predict(stem, quant, seq, mhz, threads)
    band = float(lm_model.band_)
    src = str(lm_model.band_source_)
    gap = lmhold._timed_gap(key, lmt, uncal or {})
    rec = None if gap else lmt.get(key)
    rows: list[dict] = []

    for request in ("spec", "timed"):
        eff_lmt = lmt if (request == "timed" and rec is not None) else {}
        t, quote, is_blind_cand = _lm_tier_pair(request, stem, quant, seq, mhz, threads, lm_model, eff_lmt, rules)
        if request == "spec":
            gated = bool(is_blind_cand and t.tier == tiers.BLIND and rules.get("llm_blind_candidate"))
            reason = t.reason + ("" if rules.get("llm_blind_candidate") or t.tier != tiers.BLIND else " (P4-a/P4-b not both met)")
        else:
            gated = bool(rec is not None and t.tier == tiers.CALIBRATED and rules.get("llm_calibrated_enabled"))
            reason = t.reason if rec is not None else (gap or "no timing record for calibrated tier")
            if not rules.get("llm_calibrated_enabled") and t.tier == tiers.CALIBRATED:
                t = tiers.Tier(tiers.REFUSE, "calibrated LM disabled (P4-c not met)")
                gated = False

        st = "pending" if (request == "timed" and rec is not None) else lmhold.NOT_APPLICABLE
        for ph in ("prefill", "decode"):
            w = float(pred[f"{ph}_P_W"])
            ms_pred = float(pred[f"{ph}_ms_per_token"])
            ms = float(getattr(rec, f"{ph}_ms_per_token")) if (request == "timed" and rec is not None) else ms_pred
            mj = ms * w
            mj_unr = mj if (request == "timed" and rec is not None) else (ms_pred * w)
            flags = [src]
            if (stem, quant) not in lm_model.seen_:
                flags.append(f"LM {stem} {quant} unseen")
            if request == "timed" and rec is not None:
                flags.append("calibrated LM rate")
            rows.append({
                "holdout": HOLDOUT_CONFIG,
                "id": cid,
                "config_key": f"{stem}|{quant}|{seq}|{gen}|{mhz}|{threads}",
                "model": stem,
                "quant": quant,
                "seq": seq,
                "gen": gen,
                "cpu_mhz": mhz,
                "threads": threads,
                "group": "llm",
                "request": request,
                "phase": ph,
                "tier": t.tier,
                "role": "gated" if gated else "exploratory",
                "reason": reason,
                "quote_tier": quote.tier,
                "quote_reason": quote.reason,
                "pred_ms_per_token": ms,
                "pred_P_W": w,
                "pred_mJ_per_token": mj,
                "lo_mJ_per_token": mj * (1.0 - band),
                "hi_mJ_per_token": mj * (1.0 + band),
                "pred_unrestricted_mJ_per_token": mj_unr,
                "lo_unrestricted_mJ_per_token": mj_unr * (1.0 - band),
                "hi_unrestricted_mJ_per_token": mj_unr * (1.0 + band),
                "band_rel": band,
                "band_source": src,
                "p7_2_status": st,
                "flags": ";".join(flags),
            })
    return rows, gap


def _mission_role(request: str, tier: str, complete: bool, repro: bool, rules: dict) -> str:
    if not complete or not repro:
        return "exploratory"
    if request == "spec":
        return "gated" if (tier == tiers.BLIND and rules.get("llm_blind_candidate")) else "exploratory"
    return "gated" if (tier == tiers.CALIBRATED and rules.get("llm_calibrated_enabled")) else "exploratory"


def _mission_rows(
    g: tuple,
    bundle: dict,
    lm_model,
    lmt: dict,
    rules: dict,
    peak_model: pd.DataFrame,
    uncal: dict | None = None,
) -> tuple[list[dict], list[dict], list[str]]:
    """Predict one generate mission (G4-G6) in both `spec` and `timed`, never omitting either request."""
    name, mhz, stem, quant, seq, _ = g
    mp = settings.HERE.parent / "host" / "missions" / f"{name}.json"
    prof = mission.expand_profile(json.loads(mp.read_text()), mhz, "full", bundle["ctx"].rig, "swap", quant=quant)
    lm_eff = r8freeze._lm_with_r7_meta(lm_model)
    unres = copy.copy(lm_eff)
    unres.r7_meta_ = {**lm_eff.r8_meta_, "calibrated_ok": True}
    unres.r8_meta_ = dict(unres.r7_meta_)

    peri = bundle.get("peripheral")
    repro = r8freeze.peripheral_reproducible_r8(prof, peri, rules)
    rows: list[dict] = []
    prow: list[dict] = []
    absent: list[str] = []

    for request in ("spec", "timed"):
        gap = lmhold._timed_gap((stem, seq, quant, mhz), lmt, uncal or {}) if request == "timed" else None
        if gap:
            absent.append(f"{name} timed: {gap}")
        kw = dict(request=request, lm_timings=lmt if (request == "timed" and not gap) else {}, llm_blind_candidate=(request == "spec"))
        res = r8freeze.predict_mission_r8(prof, bundle, lm=lm_eff, **kw)
        quote = r8freeze.predict_mission_r8(prof, bundle, lm=lm_eff, request=request, lm_timings=lmt if not gap else {}) if request == "spec" else res
        full = res if res["complete"] else r8freeze.predict_mission_r8(prof, bundle, lm=unres, request="spec", llm_blind_candidate=True)
        mt = res["mission_tier"] or tiers.REFUSE
        role = _mission_role(request, mt, bool(res["complete"]), repro, rules)
        reason = "; ".join(f"phase {i}: {t['reason']}" for i, t in res["tiers"].items())
        st = "pending" if (request == "timed" and not gap) else lmhold.NOT_APPLICABLE

        for r in lockbox4.mission_rows(name, full):
            r.update({
                "holdout": HOLDOUT_GEN,
                "request": request,
                "tier": mt,
                "role": role,
                "group": res["group"],
                "complete": bool(res["complete"]),
                "reason": reason,
                "quote_tier": quote["mission_tier"] or tiers.REFUSE,
                "numbers_from": "frozen" if full is res else "unrestricted",
                "p7_2_status": st,
            })
            if r["label"] == lockbox4.TOTAL:
                r.update({
                    "E_J_unrestricted": float(full["E_J"]),
                    "lo_J_unrestricted": float(full["lo_J"]),
                    "hi_J_unrestricted": float(full["hi_J"]),
                })
            rows.append(r)

        pk = mission.mission_peaks(full, peak_model)
        if pk is not None and pk.get("phases"):
            top = max(pk["phases"], key=lambda p: p["peak_W"])
            prow.append({
                "holdout": HOLDOUT_GEN,
                "id": name,
                "request": request,
                "phase": "mission",
                "tier": mt,
                "role": role,
                "family": top["family"],
                "pred_mean_W": float(top["mean_W"]),
                "r_max_1ms": float(top["peak_W"]) / max(float(top["mean_W"]), 1e-9),
                "pred_peak_W": float(pk["peak_W"]),
                "p7_2_status": st,
            })
    return rows, prow, absent


def _peak_rows(rows: list[dict], peak_model: pd.DataFrame) -> list[dict]:
    out = []
    for r in rows:
        ratio = peaks_r8.peak_ratios_r8(peak_model, f"hf-config:{r['model']}", r["phase"], min_cells=peaks_r8.MIN_FAMILY_CELLS)
        if ratio is None:
            raise lb.LockboxError(f"peak model has no row for LM phase {r['phase']}")
        out.append({
            "holdout": HOLDOUT_CONFIG,
            "id": r["id"],
            "request": r["request"],
            "phase": r["phase"],
            "tier": r["tier"],
            "role": r["role"],
            "family": ratio["family"],
            "pred_mean_W": r["pred_P_W"],
            "r_max_1ms": float(ratio["r_max_1ms"]),
            "pred_peak_W": float(r["pred_P_W"]) * float(ratio["r_max_1ms"]),
            "p7_2_status": r["p7_2_status"],
        })
    return out


def _text_sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _timing_record(tdir: Path, records) -> dict:
    """{"dir", "files": {name relative to dir: {"path", "sha256"}}} of every timing file the records were built from (the freeze's evidence, as
    `lockbox7` records its image timing files)."""
    files: dict = {}
    for r in records:
        for src in r.sources:
            p = Path(src)
            try:
                name = str(p.relative_to(tdir))
            except ValueError:
                name = p.name
            files[name] = {"path": str(p), "sha256": _sha(p)}
    return {"dir": str(tdir), "files": dict(sorted(files.items()))}


def check_timing_files(man: dict, tdir: Path, records) -> None:
    """LockboxError when the LM timing files the records are built from are not exactly the files the freeze recorded (`man["timing_lm"]`), or when
    one of them is missing or has another sha256."""
    rec = man.get("timing_lm")
    if not isinstance(rec, dict) or not isinstance(rec.get("files"), dict) or not rec["files"]:
        raise lb.LockboxError("lmhold2_frozen.json records no LM timing files (timing_lm)")
    want = {n: f["sha256"] for n, f in rec["files"].items()}
    bad = sorted(n for n, h in want.items() if not (tdir / n).is_file() or _sha(tdir / n) != h)
    if bad:
        raise lb.LockboxError(f"LM timing files {bad} are missing or changed since the freeze")
    got = _timing_record(tdir, records)["files"]
    extra = sorted(set(got) - set(want))
    if extra:
        raise lb.LockboxError(f"LM timing files {extra} were not part of the freeze")


def prepare_freeze(
    *,
    planned_start: str,
    margin: float = 0.25,
    out=None,
    frozen_dir=None,
    dry_run: bool = False,
    lm_json=None,
    lm_calibration=None,
    timing_lm=None,
    manifests_dir=None,
    matrix_path=None,
    vision: dict | None = None,
) -> dict:
    """Run every check of the LLM freeze and build all its artifacts in memory; nothing is written.

    `vision`: the in-memory result of `lockbox7.prepare_freeze` (the vision files do not exist yet, so the bundle, rules, peak model and the
    pins come from it); without it they are read from `frozen_dir` (the vision freeze already written)."""
    r8freeze.parse_planned_start(planned_start)
    if lockbox7.cells_exist():
        raise lb.LockboxError("lmhold2 / holdout-2 cells exist under data root; freeze must come before measurement")

    out_dir = Path(out or OUT)
    for name in OUT_NAMES:
        if (out_dir / name).exists():
            raise lb.LockboxError(f"{out_dir / name} already exists: freeze refuses to overwrite frozen predictions")

    if vision is None:
        fdir = Path(frozen_dir or lockbox7.OUT)
        man_path = fdir / lockbox7.FILES["manifest"]
        rules_path = fdir / lockbox7.FILES["rules"]
        peak_path = fdir / lockbox7.FILES["peak_model"]
        for what, p in (("lockbox7_frozen.json", man_path), ("rules.json", rules_path), ("peak_model_r8.csv", peak_path)):
            if not p.is_file():
                raise lb.LockboxError(f"{what} missing at {p}: run lockbox7 freeze first")
        rules = json.loads(rules_path.read_text())
        bundle = r8freeze.load_bundle_r8(man_path)
        pins = bundle["man"]
        peak_model = peaks.load_peak_model(peak_path, explicit=True)
        rules_rec = {"path": str(rules_path), "sha256": _sha(rules_path)}
        peak_rec = {"path": str(peak_path), "sha256": _sha(peak_path)}
        peak_check_path = peak_path
    else:
        rules, bundle, pins, peak_model = vision["rules"], vision["bundle"], vision["pins"], vision["peak_model"]
        rules_rec, peak_rec, peak_check_path = vision["rules_rec"], pins["peak_model"], None

    if abs(float(rules["margin"]) - float(margin)) > 1e-12:
        raise lb.LockboxError(f"margin {margin} differs from frozen rules margin {rules['margin']}")

    lm_cal_rec = (bundle.get("calibration") or {}).get("lm") or {}
    if not lm_cal_rec.get("sha256"):
        raise lb.LockboxError("lockbox7_frozen.json has no calibration.lm sha256")
    cal_path = Path(lm_calibration or lm_cal_rec["path"])
    cal = r8freeze.load_lm_calibration_r8(cal_path)
    if cal["sha256"] != lm_cal_rec["sha256"]:
        raise lb.LockboxError(f"LM calibration {cal_path} sha256 differs from lockbox7_frozen.json")

    lm_json_p = Path(lm_json or lm_r8.R8_LM_JSON)
    if not lm_json_p.is_file():
        raise lb.LockboxError(f"LM model file missing: {lm_json_p}")
    lm_model = lm_r8.load_lm_r8(lm_json_p)
    if lm_model is None:
        raise lb.LockboxError(f"failed to load LM model from {lm_json_p}")

    vision_man_path = (Path(vision["out"]) if vision is not None else fdir) / lockbox7.FILES["manifest"]
    cfgs, gens, default_matrix = registry()
    mat_path = Path(matrix_path) if matrix_path is not None else default_matrix
    man_dir = Path(manifests_dir or r8freeze.MANIFESTS_DIR)
    pinned = verify_pins(
        pins, peak_check_path, mat_path,
        sorted({c[1] for c in cfgs} | {m for m, _ in lm_model.seen_}),
        gens, man_dir,
    )

    tdir = Path(timing_lm) if timing_lm is not None else (settings.data_root() / "r8" / "timing" / "r8_d1" / "lm_holdout2")
    notes: list = []
    lmt_all = r8freeze.load_lm_timings_r8(tdir, notes, cal_path)
    if not lmt_all:
        raise lb.LockboxError(f"no usable LM timing records in {tdir}" + (f" ({notes[0]})" if notes else ""))
    latest_utc = r8freeze.check_24h_timing_separation(list(lmt_all.values()), planned_start)
    timing_rec = _timing_record(tdir, lmt_all.values())

    uncal = {k: r for k, r in lmt_all.items() if not r.calibrated}
    lmt = {k: r for k, r in lmt_all.items() if r.calibrated}

    prows, krows, absent = [], [], []
    for cfg in cfgs:
        rows, gap = _config_rows(cfg, lm_model, lmt, rules, uncal)
        prows.extend(rows)
        krows.extend(_peak_rows(rows, peak_model))
        if gap:
            absent.append(f"{cfg[0]} timed: {gap}")

    grows = []
    for g in gens:
        rows, prow, gaps = _mission_rows(g, bundle, lm_model, lmt, rules, peak_model, uncal)
        grows.extend(rows)
        krows.extend(prow)
        absent.extend(gaps)

    pred = pd.DataFrame(prows, columns=PRED_COLS)
    gen = pd.DataFrame(grows, columns=GEN_COLS)
    gen["i"] = gen["i"].astype("Int64")
    pk = pd.DataFrame(krows, columns=PEAK_COLS)
    texts = {PRED_NAME: pred.to_csv(index=False), GEN_NAME: gen.to_csv(index=False), PEAK_PRED_NAME: pk.to_csv(index=False)}

    man = {
        "schema": SCHEMA,
        "dry_run": dry_run,
        "frozen_at_ns": time.time_ns(),
        "margin": float(margin),
        "prereg_commit": r8.PREREG_COMMIT,
        "planned_start": planned_start,
        "latest_timing_utc": latest_utc,
        "timing_lm": timing_rec,
        "p7_2_status": "pending",
        "rules": rules,
        "rules_file": rules_rec,
        "peak_model": peak_rec,
        "lm_model": {
            "path": str(lm_json_p),
            "sha256": _sha(lm_json_p),
            "variant": lm_model.r8_meta_.get("variant"),
            "band_q": float(lm_model.r8_meta_["band_q"]),
            "band": float(lm_model.band_),
            "band_source": str(lm_model.band_source_),
            "calibrated_ok": bool(lm_model.r8_meta_["calibrated_ok"]),
        },
        "lm_calibration": {"path": str(cal_path), "sha256": cal["sha256"], "modes": cal["modes"]},
        "pinned_to_vision_manifest": _sha(vision_man_path) if vision is None else None,   # filled by write_freeze when the vision file is not written yet
        "pinned_files": pinned,
        "matrix_r8h": {"path": str(mat_path), "sha256": _sha(mat_path)},
        "manifests_r8": {g: {"path": str(man_dir / f"{g}.jsonl"), "sha256": _sha(man_dir / f"{g}.jsonl")} for g in ("lmh2", "lmgen2")},
        "no_timed_request": absent,
        "predictions_sha256": _text_sha(texts[PRED_NAME]),
        "gen_predictions_sha256": _text_sha(texts[GEN_NAME]),
        "peak_predictions_sha256": _text_sha(texts[PEAK_PRED_NAME]),
        "code": checks.code_pin(),
    }
    man_txt = json.dumps(man, indent=2, sort_keys=True, default=str) + "\n"
    texts[MANIFEST_NAME] = man_txt
    for name, text in texts.items():                                      # before the first write of either freeze
        r8freeze.check_no_forbidden_wording(text, name)
    return {"pred": pred, "gen": gen, "peaks": pk, "manifest": man, "out": out_dir, "texts": texts, "margin": float(margin), "dry_run": dry_run,
            "vision_manifest_path": vision_man_path}


def write_freeze(prep: dict) -> dict:
    """Write the prepared LLM freeze files (`prepare_freeze`); the checks have all passed already."""
    out_dir: Path = prep["out"]
    out_dir.mkdir(parents=True, exist_ok=True)
    if prep["manifest"].get("pinned_to_vision_manifest") is None:                       # the vision freeze is written first: pin the file as written
        vp = Path(prep["vision_manifest_path"])
        if not vp.is_file():
            raise lb.LockboxError(f"the vision manifest {vp} does not exist: write the vision freeze first")
        prep["manifest"]["pinned_to_vision_manifest"] = _sha(vp)
        prep["texts"][MANIFEST_NAME] = json.dumps(prep["manifest"], indent=2, sort_keys=True, default=str) + "\n"
        r8freeze.check_no_forbidden_wording(prep["texts"][MANIFEST_NAME], MANIFEST_NAME)
    for name in (PRED_NAME, GEN_NAME, PEAK_PRED_NAME, MANIFEST_NAME):
        (out_dir / name).write_text(prep["texts"][name])
    if not prep["dry_run"]:
        runlog.append({
            "command": "lmhold2-freeze",
            "margin": prep["margin"],
            "manifest_sha256": _sha(out_dir / MANIFEST_NAME),
            "predictions_sha256": prep["manifest"]["predictions_sha256"],
            "n_rows": len(prep["pred"]),
            "n_gen_rows": len(prep["gen"]),
        })
    return {"pred": prep["pred"], "gen": prep["gen"], "peaks": prep["peaks"], "manifest": prep["manifest"], "out": out_dir}


def freeze(**kwargs) -> dict:
    """Validate, build, and write the frozen LLM holdout-2 artifacts (the vision freeze must already be on disk, or pass `vision=`)."""
    return write_freeze(prepare_freeze(**kwargs))


# ------------------------------------------------------------------ score (Task 12): LLM holdout 2 and G4-G6 are scored once, after the freeze

SCORE_OUT = r8.OUT                                              # where lmhold2_*.csv and lmhold2.md go (reports/r8); tests monkeypatch it
REPORT_NAME = "lmhold2.md"
META_NAME = "lmhold2_score_meta.json"
DEFAULT_TIMING_LM = lambda: settings.data_root() / "r8" / "timing" / "r8_d1" / "lm_holdout2"      # noqa: E731  (the freeze's default; the manifest records no folder)


def _catalogue() -> pd.DataFrame:
    return data.catalogue()


def _read_frozen(frozen: Path) -> tuple:
    """(manifest, manifest path, predictions, generate predictions, peak predictions) of the LLM freeze, every file checked against the manifest."""
    man_path = frozen / MANIFEST_NAME
    if not man_path.is_file():
        raise lb.LockboxError(f"{man_path} does not exist: freeze the LLM holdout 2 first (lmhold2.py freeze)")
    man = json.loads(man_path.read_text())
    if man.get("schema") != SCHEMA:
        raise lb.LockboxError(f"{man_path}: schema {man.get('schema')!r} is not {SCHEMA}")
    for k, n in (("predictions_sha256", PRED_NAME), ("gen_predictions_sha256", GEN_NAME), ("peak_predictions_sha256", PEAK_PRED_NAME)):
        if _sha(frozen / n) != man[k]:
            raise lb.LockboxError(f"{frozen / n} changed since the freeze")
    rec = man["rules_file"]
    if _sha(rec["path"]) != rec["sha256"]:
        raise lb.LockboxError(f"{rec['path']} changed since the freeze")
    out = []
    for n in (PRED_NAME, GEN_NAME, PEAK_PRED_NAME):
        df = pd.read_csv(frozen / n)
        df["p7_2_status"] = df["p7_2_status"].astype(object).where(df["p7_2_status"].notna(), "").astype(str)
        out.append(df)
    return man, man_path, *out


def check_score_pins(man: dict, vision_frozen=None) -> None:
    """LockboxError when the vision manifest file differs from `man["pinned_to_vision_manifest"]` or the frozen peak model file differs from
    `man["peak_model"]["sha256"]` (the two files the LLM predictions were built on)."""
    vp = Path(vision_frozen or lockbox7.OUT) / lockbox7.FILES["manifest"]
    want = man.get("pinned_to_vision_manifest")
    if not isinstance(want, str) or not want:
        raise lb.LockboxError("lmhold2_frozen.json does not pin the vision manifest (pinned_to_vision_manifest)")
    if not vp.is_file() or _sha(vp) != want:
        raise lb.LockboxError(f"the vision manifest {vp} is missing or changed since the LLM freeze")
    pm = man.get("peak_model") or {}
    if not pm.get("path") or not pm.get("sha256"):
        raise lb.LockboxError("lmhold2_frozen.json records no peak model pin (peak_model)")
    if not Path(pm["path"]).is_file() or _sha(pm["path"]) != pm["sha256"]:
        raise lb.LockboxError(f"the peak model {pm['path']} is missing or changed since the freeze")


def recompute_tiers_r8(man: dict, pred: pd.DataFrame, gen: pd.DataFrame, vision_frozen=None, timing_lm=None) -> tuple[dict, dict]:
    """({(id, request): tier}, {(profile, request): mission tier}) recomputed with the freeze's own row code (`_config_rows`, `_mission_rows`) from
    the frozen inputs: the LM model and the LM calibration (each checked against the manifest's sha256), the vision freeze's bundle (`vision_frozen`,
    default `lockbox7.OUT`), the frozen peak model and the LM timing records (`timing_lm`, default the freeze's folder; the manifest records the
    folder's latest record time, not its files)."""
    rules = man["rules"]
    lm_p, cal_p = Path(man["lm_model"]["path"]), Path(man["lm_calibration"]["path"])
    if _sha(lm_p) != man["lm_model"]["sha256"]:
        raise lb.LockboxError(f"{lm_p} changed since the freeze")
    cal = r8freeze.load_lm_calibration_r8(cal_p)
    if cal["sha256"] != man["lm_calibration"]["sha256"]:
        raise lb.LockboxError(f"the LM timing calibration {cal_p} changed since the freeze")
    lm_model = lm_r8.load_lm_r8(lm_p)
    bundle = r8freeze.load_bundle_r8(Path(vision_frozen or lockbox7.OUT) / lockbox7.FILES["manifest"])
    pm = peaks.load_peak_model(Path(man["peak_model"]["path"]), explicit=True)
    notes: list = []
    tdir = Path(timing_lm) if timing_lm is not None else Path((man.get("timing_lm") or {}).get("dir") or DEFAULT_TIMING_LM())
    check_timing_files(man, tdir, ())                                                 # every recorded file present and unchanged, before loading
    lmt_all = r8freeze.load_lm_timings_r8(tdir, notes, cal_p)
    check_timing_files(man, tdir, lmt_all.values())                                   # and no file outside the freeze's set
    uncal = {k: r for k, r in lmt_all.items() if not r.calibrated}
    lmt = {k: r for k, r in lmt_all.items() if r.calibrated}
    cfgs, gens, _ = registry()
    cfg: dict = {}
    for c in cfgs:
        rows, _gap = _config_rows(c, lm_model, lmt, rules, uncal)
        for r in rows:
            cfg.setdefault((r["id"], r["request"]), r["tier"])
    mis: dict = {}
    for g in gens:
        rows, _prow, _gaps = _mission_rows(g, bundle, lm_model, lmt, rules, pm, uncal)
        for r in rows:
            mis.setdefault((r["profile"], r["request"]), r["tier"])
    return cfg, mis


def _truth_r8(cfg_cells: pd.DataFrame, der: pd.DataFrame) -> pd.DataFrame:
    """The configuration truth of the `lmhold2` cells (`lmhold._truth` reads the R7 source name): mean prefill / decode mJ per token per
    configuration and the cells counted, the per-cell table in `.attrs["cells"]`."""
    ct = lm.lm_cell_table(cfg_cells, der, sources=(HOLDOUT_CONFIG,))
    if not len(ct):
        out = pd.DataFrame(columns=[*lmhold.CONFIG_KEY, "prefill_mJ_per_token", "decode_mJ_per_token", "n_cells", "cell_ids"])
    else:
        out = ct.groupby(lmhold.CONFIG_KEY, sort=True, as_index=False).agg(
            prefill_mJ_per_token=("prefill_mJ_per_token", "mean"), decode_mJ_per_token=("decode_mJ_per_token", "mean"),
            n_cells=("cell_id", "size"), cell_ids=("cell_id", lambda x: ";".join(sorted(x))))
    out.attrs["cells"] = ct
    return out


def _peak_pred_r8(ppred: pd.DataFrame) -> pd.DataFrame:
    """The configuration peak predictions per id x request: a cell's measured peak is the largest over prefill and decode, so its envelope is the
    larger of the two phases' (`lmhold._peak_pred` for the `lmhold2` holdout)."""
    c = ppred[ppred["holdout"] == HOLDOUT_CONFIG]
    if not len(c):
        return c
    return c.groupby(["holdout", "id", "request"], sort=False, as_index=False).agg(
        tier=("tier", "first"), role=("role", "first"), pred_peak_W=("pred_peak_W", "max"), p7_2_status=("p7_2_status", "first"))


def score(allow_code_change: bool = False, out=None, frozen=None, vision_frozen=None, timing_lm=None) -> dict:
    """Score the LLM holdout 2 and G4-G6 once (the order and the rules of `lockbox7.score`). Reads the frozen files of `frozen` (default `OUT`) and
    the measured `lmhold2` cells (`host/r8_exclusions.json` honoured), writes `lmhold2_{energy,missions,peaks,refusals}.csv`,
    `lmhold2_score_meta.json` and `lmhold2.md` to `out` (default `SCORE_OUT`). `vision_frozen` and `timing_lm` only feed the tier recomputation.
    The P7-2 status of a timed row is `met` when the freeze's latest LM timing record started at least 24 h before the first lmhold2 cell."""
    out, frozen = Path(out or SCORE_OUT), Path(frozen or OUT)
    if (out / REPORT_NAME).exists():
        raise lb.LockboxError(f"{out / REPORT_NAME} exists: the LLM holdout 2 is scored once")
    man, man_path, pred, gen, ppred = _read_frozen(frozen)
    code = checks.check_code(man["code"], allow_code_change)
    label, exploratory = r8score.label_of(code)
    check_score_pins(man, vision_frozen)
    cat = _catalogue()
    ex_map, ex_rec = r8score.load_exclusions_checked(lockbox7.EXCLUSIONS, cat, (HOLDOUT_CONFIG,))
    cells = lockbox6.holdout_cells(cat, (HOLDOUT_CONFIG,), ex_map)
    excluded = cells.attrs["excluded"]
    if cells.empty:
        raise lb.LockboxError(f"no {HOLDOUT_CONFIG} cells under {settings.data_root() / HOLDOUT_CONFIG / 'cells'}")
    r8score.check_started_after(lockbox6.holdout_cells(cat, (HOLDOUT_CONFIG,), ()), man["frozen_at_ns"])      # every holdout-2 cell, excluded ones too
    first = r8score.first_cell_utc(cells)
    latest = man.get("latest_timing_utc")
    pred, gen = (r8score.relabel(df, lambda r: latest, first, key=key) for df, key in ((pred, ("id", "request")), (gen, ("profile", "request"))))
    cfg_tiers, mis_tiers = recompute_tiers_r8(man, pred, gen, vision_frozen, timing_lm)
    lockbox6.refusal_check(pred, cfg_tiers)
    lockbox6.refusal_check(gen.rename(columns={"profile": "id"}), {(k[0], k[1]): v for k, v in mis_tiers.items()})
    der = derive.derive_all(cells)
    qc_df = lockbox6.holdout_qc(cells, der)
    is_gen = np.array([bool((data.read_meta(p).get("mission") or {})) for p in cells["path"]], dtype=bool)
    cfg_s, gen_s = (lockbox6.scorable(x, qc_df) for x in (cells[~is_gen].reset_index(drop=True), cells[is_gen].reset_index(drop=True)))
    dropped = cfg_s.attrs["dropped"] + gen_s.attrs["dropped"]
    if cfg_s.empty:
        raise lb.LockboxError(f"no scorable {HOLDOUT_CONFIG} configuration cell (dropped: {dropped[:3]})")
    truth = _truth_r8(cfg_s, der)
    energy = lmhold.energy_frame(pred, truth)
    missions = lockbox6.mission_frame(gen_s, gen, HOLDOUT_GEN)
    pid = {r.cell_id: f"{r.model}|{r.quant}|{r.seq}|{r.gen}|{r.cpu_mhz}|{r.threads}" for r in truth.attrs["cells"].itertuples()}
    cid = dict(zip(pred["config_key"], pred["id"]))
    cfg_c = cfg_s[cfg_s["cell_id"].isin(pid)].assign(pred_id=lambda d: [cid.get(pid[c], "") for c in d["cell_id"]], group="llm")
    gen_c = gen_s.assign(pred_id=[lockbox6._mission_name(p) for p in gen_s["path"]], group="llm")
    pk = pd.concat([lockbox6.peak_frame(cfg_c, _peak_pred_r8(ppred), lockbox6.LM_PEAK_LABELS, HOLDOUT_CONFIG),
                    lockbox6.peak_frame(gen_c, ppred[ppred["holdout"] == HOLDOUT_GEN], lockbox6.MISSION_PEAK_LABELS, HOLDOUT_GEN)], ignore_index=True)
    pk["group"] = "llm"
    status = {(r.id, r.request): r.p7_2_status for r in pred.itertuples()}
    status.update({(r.profile, r.request): r.p7_2_status for r in gen.drop_duplicates(["profile", "request"]).itertuples()})
    pk["p7_2_status"] = [status.get((i, r), "") for i, r in zip(pk["id"], pk["request"])]
    frames = {"energy": energy, "missions": missions, "peaks": pk, "refusals": lockbox6.refusal_frame(energy, missions)}
    text = render(frames, truth, man, label, dropped, excluded, len(cfg_s) + len(gen_s), ex_rec)
    r8score.check_report_wording(text, REPORT_NAME)
    r8score.publish(out, frames, "lmhold2", {META_NAME: r8score.meta_json(label, exploratory, code, ex_rec)}, REPORT_NAME, text)
    runlog.append({"command": "lmhold2-score", "label": label, "n_cells": len(cells), "n_scored_config_cells": len(cfg_s), "n_scored_gen_cells": len(gen_s),
                   "n_dropped": len(dropped), "n_excluded": len(excluded), "manifest_sha256": _sha(man_path)})
    return {**frames, "truth": truth, "label": label, "report": text, "dropped": dropped}


def render(frames: dict, truth: pd.DataFrame, man: dict, label: str, dropped: list, excluded: list, n_scored: int, exclusions: dict | None = None) -> str:
    """lmhold2.md: header (measured after the freeze), truth, energy / missions / peaks per request and tier, the exploratory rows, refusals with
    their exploratory ape, the P7-2 status of the gated rows and the LLM flag from this holdout alone (`cli.py battery-ready --round r8` joins it
    with lockbox 7)."""
    import lockbox2 as lb2
    en, ms, pk = frames["energy"], frames["missions"], frames["peaks"]
    fl = tiers.split_flags({"energy": en, "missions": ms, "peaks": pk, "scored": {HOLDOUT_CONFIG}, "llm_calibrated_enabled": bool(man["rules"]["llm_calibrated_enabled"]),
                            "frozen_m": man["margin"]}, man["margin"], man["margin"], holdout_sets=("lockbox7", HOLDOUT_CONFIG))["BATTERY_READY_LLM"]
    flag = lb2._md(pd.DataFrame([{"gate": g["gate"], "passed": g["passed"], "value": g["value"]} for g in fl["gates"]]))
    x = en[en["role"] == "exploratory"]
    gated = pd.concat([en[en["role"] == "gated"], ms[(ms["role"] == "gated") & (ms["cell_id"] != "")]])
    p7 = gated["p7_2_status"].astype(str).replace("", "none").value_counts() if len(gated) else pd.Series(dtype=int)
    head = r8score.header(label, "LLM holdout 2 and generate missions G4-G6 (R8)", man, f"{n_scored} scored cells of lmhold2")
    L = [head + "Excluded by `host/r8_exclusions.json`: " + (", ".join(excluded) or "none") + ". Dropped (not QC-primary, alignment): "
         + ("; ".join(f"{c} ({w})" for c, w in dropped) or "none") + ".\n"
         + (r8score.exclusions_line(exclusions) if exclusions is not None else ""),
         "## Truth (mean mJ per token over the scorable cells of a configuration)\n\n" + lb2._md(truth.drop(columns=["cell_ids"], errors="ignore")),
         "## Energy, per request, tier and phase (percent in APE)\n\n" + lb2._md(lmhold._agg(en, "ape", ["request", "tier", "phase"]), pct=("median_ape", "max_ape", "coverage")),
         "## Missions G4-G6, per request and tier (the band is the LM LOMO band)\n\n"
         + lb2._md(lmhold._agg(ms[ms["cell_id"] != ""], "ape", ["request", "tier"]), pct=("median_ape", "max_ape", "coverage")),
         "## Peaks, per request and tier (coverage = measured peak inside the envelope)\n\n"
         + lb2._md(pk.groupby(["request", "tier"]).agg(rows=("id", "size"), coverage=("covered", lambda c: float(c.dropna().astype(bool).mean())
                                                                                      if c.notna().any() else float("nan"))).reset_index(), pct=("coverage",)),
         "## Exploratory energy rows (never part of a gate; ape of the frozen number and of the unrestricted one)\n\n"
         + lb2._md(x[["id", "model", "quant", "request", "phase", "tier", "truth", "pred", "ape", "pred_unrestricted", "ape_unrestricted"]], pct=("ape", "ape_unrestricted")),
         "## Refusals (frozen reason; exploratory ape of the unrestricted prediction)\n\n" + lb2._md(frames["refusals"].drop(columns=["holdout"]), pct=("ape_unrestricted",)),
         "## P7-2 status of the gated rows (24 h between the latest LM timing record and the first lmhold2 cell; carried, nothing excluded)\n\n"
         + ("".join(f"- {k}: {v} rows\n" for k, v in p7.items()) or "_no gated rows_\n"),
         "## BATTERY_READY_LLM from this holdout alone (the other flags need lockbox 7: `cli.py battery-ready --round r8`)\n\n" + flag]
    return "\n".join(L)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="R8 lmhold2 / lmgen2 freeze")
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze", help="freeze LM holdout-2 predictions before measurement")
    f.add_argument("--planned-start", required=True)
    f.add_argument("--margin", type=float, default=0.25)
    f.add_argument("--dry-run", action="store_true")
    q = sub.add_parser("score", help="score the frozen LLM holdout 2 and G4-G6 predictions against the measured cells (once)")
    q.add_argument("--allow-code-change", action="store_true", help="score although the code changed since the freeze (outputs say EXPLORATORY)")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "freeze":
        freeze(planned_start=args.planned_start, margin=args.margin, dry_run=args.dry_run)
        return 0
    if args.cmd == "score":
        try:
            res = score(args.allow_code_change)
        except (lb.LockboxError, ValueError, OSError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(res["label"])
        print(f"scored -> {SCORE_OUT}; flags: cli.py battery-ready --round r8")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
