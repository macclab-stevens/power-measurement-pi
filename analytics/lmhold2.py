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
import time

import numpy as np
import pandas as pd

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
        "pinned_to_vision_manifest": pinned,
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
    return {"pred": pred, "gen": gen, "peaks": pk, "manifest": man, "out": out_dir, "texts": texts, "margin": float(margin), "dry_run": dry_run}


def write_freeze(prep: dict) -> dict:
    """Write the prepared LLM freeze files (`prepare_freeze`); the checks have all passed already."""
    out_dir: Path = prep["out"]
    out_dir.mkdir(parents=True, exist_ok=True)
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


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="R8 lmhold2 / lmgen2 freeze")
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze", help="freeze LM holdout-2 predictions before measurement")
    f.add_argument("--planned-start", required=True)
    f.add_argument("--margin", type=float, default=0.25)
    f.add_argument("--dry-run", action="store_true")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "freeze":
        freeze(planned_start=args.planned_start, margin=args.margin, dry_run=args.dry_run)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
