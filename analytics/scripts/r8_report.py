"""Generate the R8 final markdown report from committed frozen files and, once they exist, the holdout-2 score files.

Every number is read at run time from a file: the frozen manifests and rules, the exit checks, the R7 frozen manifest, the catalogue, the
peripheral table and the score frames (`lockbox7_*`, `lmhold2_*`). The flags and gates are those of `cli._battery_ready_r8`
(`tiers.read_score_frames` + `tiers.split_flags`); nothing of the gate arithmetic is repeated here. A column a score file lacks prints `n/a`.

    python scripts/r8_report.py [--out reports/r8/r8_report.md]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ANALYTICS_DIR = Path(__file__).resolve().parent.parent
if str(ANALYTICS_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYTICS_DIR))

import r8  # noqa: E402
import r8score  # noqa: E402
import tiers  # noqa: E402

R8_DIR = ANALYTICS_DIR / "reports" / "r8"
R7_DIR = ANALYTICS_DIR / "reports" / "r7"
DEFAULT_OUT = R8_DIR / "r8_report.md"
DEFAULT_EXCLUSIONS = ANALYTICS_DIR.parent / "host" / "r8_exclusions.json"

NOT_SCORED = "_not scored yet_"
NA = "n/a"
PERCENT = 100.0
TRAIN_SOURCES = ("r8a", "r8lm", "r8soak", "r8p")
HOLDOUT_SOURCES = ("lockbox7", "mission4", "lmhold2")
SCORE_PREFIXES = ("lockbox7", "lmhold2")
BLOCKS = {"r8a": "Block 1a (vision fill)", "r8lm": "Block 1b (LM stems)", "r8soak": "Block 1c (soak cells)",
          "r8p": "Block 1d (peripheral fill)", "lockbox7": "holdout 2: vision configurations", "mission4": "holdout 2: missions",
          "lmhold2": "holdout 2: LLM configurations"}

H_EXIT = "## 1. Exit outcomes and rules"
H_COMP = "## 2. Composition measured"
H_GATES = "## 3. Gate table"
H_REFUSALS = "## 4. Refusals and what they avoided"
H_FAMILY = "## 5. Calibrated vs blind per family"
H_SEEN = "## 6. Seen-model band: K = models (R8) against K = 5 (R7)"
H_LM = "## 7. LM band at K = stems"
H_SOAK = "## 8. Soak outcome"
H_OPEN = "## 9. Open items"
SECTION_HEADINGS = (H_EXIT, H_COMP, H_GATES, H_REFUSALS, H_FAMILY, H_SEEN, H_LM, H_SOAK, H_OPEN)
SCORE_SECTIONS = (H_GATES, H_REFUSALS, H_FAMILY)


def _json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _dig(d: Any, *keys: str) -> Any:
    """`d[k1][k2]...` or None when any step is missing."""
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def _utc_ns(ns: Any) -> str:
    """A nanosecond epoch as `YYYY-MM-DD HH:MM:SS UTC`, `n/a` when missing."""
    try:
        return pd.Timestamp(int(ns), unit="ns", tz="UTC").strftime("%Y-%m-%d %H:%M:%S UTC")
    except (TypeError, ValueError):
        return NA


def _num(val: Any, fmt: str = ".4g", scale: float = 1.0, suffix: str = "") -> str:
    """A number formatted, `n/a` when it is missing, NaN or not a number."""
    try:
        x = float(val)
    except (TypeError, ValueError):
        return NA
    return NA if math.isnan(x) else f"{x * scale:{fmt}}{suffix}"


def _md(rows: list[dict], cols: list[str]) -> str:
    if not rows:
        return "_none_\n"
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    return head + "".join("| " + " | ".join(str(r.get(c, NA)).replace("|", "/") for c in cols) + " |\n" for r in rows)


def _col(df: pd.DataFrame, name: str) -> pd.Series | None:
    return df[name] if name in df.columns else None


# ------------------------------------------------------------------ inputs

def load_inputs(frozen_dir: Path, frozen_llm_dir: Path, r8_dir: Path, r7_dir: Path) -> dict:
    """The committed frozen inputs. A missing required file raises FileNotFoundError naming it."""
    return {
        "man": _json(Path(frozen_dir) / "lockbox7_frozen.json"),
        "rules": _json(Path(frozen_dir) / "rules.json"),
        "llm_man": _json(Path(frozen_llm_dir) / "lmhold2_frozen.json"),
        "exits": pd.read_csv(Path(r8_dir) / "exit_checks.csv"),
        "peri": pd.read_csv(Path(r8_dir) / "peripheral_power_r8.csv"),
        "lm_model": _json(Path(r8_dir) / "lm_r8_model.json"),
        "r7_man": _json(Path(r7_dir) / "frozen" / "lockbox6_frozen.json"),
        "r7_lm": _json(Path(r7_dir) / "lm_model.json"),
    }


def read_catalogue_counts(catalogue: pd.DataFrame | None = None) -> dict[str, int] | None:
    """{source: cells} of the catalogue (the one given, else `data.catalogue()`), None when the dataset cannot be read."""
    try:
        if catalogue is None:
            import data
            catalogue = data.catalogue()
        return {str(k): int(v) for k, v in catalogue["source"].value_counts().items()}
    except Exception:       # no dataset on this machine, or a malformed index: the section says n/a
        return None


def read_exclusions(path: Path | None) -> dict[str, str] | None:
    """{cell id: reason} of the optional exclusions file, {} when it is absent, None when it cannot be read."""
    if path is None or not Path(path).is_file():
        return {}
    try:
        cells = _json(Path(path)).get("cells") or {}
        return {str(c): str(rec.get("reason", "") if isinstance(rec, dict) else rec) for c, rec in sorted(cells.items())}
    except Exception:
        return None


# ------------------------------------------------------------------ score files

def read_scores(score_dir: Path, fallback_m: float) -> dict | None:
    """{frames, flags, refusals, exploratory} of the score files in `score_dir`, or None when no set is scored. The flags are those of
    `cli._battery_ready_r8`: `tiers.read_score_frames` then `tiers.split_flags` with the frozen M of the frames (else `fallback_m`)."""
    frames = tiers.read_score_frames(score_dir, prefixes=SCORE_PREFIXES)
    if frames is None:
        return None
    frozen = frames.get("frozen_m", fallback_m)
    flags = tiers.split_flags(frames, frozen, frozen, holdout_sets=SCORE_PREFIXES)
    ref = []
    for prefix in SCORE_PREFIXES:
        p = Path(score_dir) / f"{prefix}_refusals.csv"
        if p.is_file():
            ref.append(pd.read_csv(p))
    return {"frames": frames, "flags": flags, "frozen_m": frozen, "exploratory": bool(frames.get("exploratory")),
            "refusals": pd.concat(ref, ignore_index=True) if ref else None}


def _gate_state(gate: dict) -> str:
    """met / not met / not evaluable, from the gate's own verdict and text (`tiers.NOT_EVALUABLE`)."""
    if gate["passed"]:
        return "met"
    v = str(gate["value"])
    return "not evaluable" if (tiers.NOT_EVALUABLE in v or v.startswith("NaN or missing")) else "not met"


def render_gate_table(scores: dict | None) -> str:
    if scores is None:
        return NOT_SCORED + "\n"
    rows = []
    for flag, r in scores["flags"].items():
        for g in r["gates"]:
            rows.append({"flag": flag, "gate": g["gate"], "result": _gate_state(g), "value and threshold": g["value"]})
    out = _md(rows, ["flag", "gate", "result", "value and threshold"]) + "\n"
    for flag, r in scores["flags"].items():
        out += f"- {flag}: **{'true' if r['ready'] else 'false'}**" + (f" ({r['note']})" if r["note"] else "") + "\n"
    sc = ", ".join(sorted(scores["frames"].get("scored") or [])) or "none"
    return out + f"\nScore sets present: {sc}. Margin M = {_num(scores['frozen_m'])}.\n"


def render_refusals(scores: dict | None) -> str:
    if scores is None or scores["refusals"] is None:
        return NOT_SCORED + "\n"
    df = scores["refusals"]
    if not len(df):
        return "_none_\n"
    need = [c for c in ("kind", "reason") if c in df.columns]
    rows = []
    for key, g in df.groupby(need, sort=True, dropna=False) if need else [((), df)]:
        key = key if isinstance(key, tuple) else (key,)
        ape = pd.to_numeric(g["ape_unrestricted"], errors="coerce").dropna() if "ape_unrestricted" in g.columns else None
        row = dict(zip(need, key))
        row.update({"rows": len(g),
                    "median ape of the unrestricted prediction (%)": NA if ape is None or not len(ape) else _num(ape.median(), ".1f", PERCENT),
                    "max ape of the unrestricted prediction (%)": NA if ape is None or not len(ape) else _num(ape.max(), ".1f", PERCENT)})
        rows.append(row)
    cols = need + ["rows", "median ape of the unrestricted prediction (%)", "max ape of the unrestricted prediction (%)"]
    return _md(rows, cols)


def render_family(scores: dict | None) -> str:
    if scores is None:
        return NOT_SCORED + "\n"
    en = scores["frames"].get("energy")
    if en is None or not len(en) or not {"role", "request", "tier"} <= set(en.columns):
        return NA + ": the energy frame has no role, request or tier column.\n"
    en = en[en["role"] == "gated"].copy()
    en["mode"] = en["tier"].map(lambda t: tiers.TIER_ALIASES.get(t, t))
    rows = []
    for mode, request, label in ((tiers.CALIBRATED, "timed", "calibrated (timed)"), (tiers.BLIND, "spec", "blind-supported (spec)")):
        sel = en[(en["mode"] == mode) & (en["request"] == request)]
        group_cols = [c for c in ("group", "family") if c in sel.columns]
        for key, g in (sel.groupby(group_cols, sort=True, dropna=False) if group_cols else [((), sel)]):
            key = key if isinstance(key, tuple) else (key,)
            kv = dict(zip(group_cols, key))
            ape = pd.to_numeric(g["ape"], errors="coerce").dropna() if "ape" in g.columns else None
            n = int(g["id"].nunique()) if "id" in g.columns else len(g)
            family = kv.get("family", NA)
            rows.append({"quote": label, "group": kv.get("group", NA), "family": NA if pd.isna(family) else family, "configurations": n,
                         "median ape (%)": NA if ape is None or not len(ape) else _num(ape.median(), ".1f", PERCENT),
                         "worst ape (%)": NA if ape is None or not len(ape) else _num(ape.max(), ".1f", PERCENT)})
    return _md(rows, ["quote", "group", "family", "configurations", "median ape (%)", "worst ape (%)"])


# ------------------------------------------------------------------ frozen-input sections

def render_exit(inp: dict) -> str:
    man, rules, ex = inp["man"], inp["rules"], inp["exits"]
    rows = [{"criterion": r.criterion_id, "statistic": r.statistic, "value (%)": _num(r.value_pct, ".2f"), "bound (%)": _num(r.bound_pct, ".2f"),
             "n": _num(r.n, ".0f"), "status": r.status, "fallback or note": r.note} for r in ex.itertuples()]
    out = (f"Margin M = {_num(man.get('margin'))} (frozen manifest); tag `{r8score.FREEZE_TAG}`, predictions frozen at {_utc_ns(man.get('frozen_at_ns'))}.\n\n"
           + _md(rows, ["criterion", "statistic", "value (%)", "bound (%)", "n", "status", "fallback or note"]) + "\n**Frozen rules (`rules.json`)**\n\n")
    rrows = [{"rule": k, "value": json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v} for k, v in sorted(rules.items())]
    return out + _md(rrows, ["rule", "value"])


def render_composition(counts: dict[str, int] | None, exclusions: dict[str, str] | None) -> str:
    if counts is None:
        out = f"{NA}: the catalogue could not be read.\n"
    else:
        rows = [{"source": s, "role": "training" if s in TRAIN_SOURCES else "holdout 2", "block": BLOCKS[s], "cells": counts.get(s, 0)}
                for s in TRAIN_SOURCES + HOLDOUT_SOURCES]
        out = _md(rows, ["source", "role", "block", "cells"])
    if exclusions is None:
        return out + f"\nExcluded cells: {NA} (the exclusions file could not be read).\n"
    ex = "; ".join(f"{c} ({w})" for c, w in exclusions.items()) or "none"
    return out + f"\nExcluded cells (`host/r8_exclusions.json`, optional): {ex}.\n"


def render_seen(inp: dict) -> str:
    man, r7m, ex = inp["man"], inp["r7_man"], inp["exits"]
    s = ex[ex["criterion_id"] == "S-seen"]
    k_models = _num(s["n"].iloc[0], ".0f") if len(s) else NA
    cov = _num(s["value_pct"].iloc[0], ".1f") if len(s) else NA
    def q_pct(q):           # the band is yhat * exp(-/+ q): its upper edge as a percentage above the prediction
        try:
            return _num(math.expm1(float(q)), ".1f", 100.0, " %")
        except (TypeError, ValueError):
            return NA
    q8, q7e, q7l = _dig(man, "seen_r8", "qcf_seen"), _dig(r7m, "seen_model", "energy_mJ/AUTO_R6", "qcf"), _dig(r7m, "seen_model", "latency_ms/AUTO_R6", "qcf")
    rows = [
        {"regime": "R8: K = models (nested LOCO, conformal)", "energy q (log)": _num(q8), "energy band upper edge": q_pct(q8),
         "latency q (log)": NA, "K": k_models, "source": "lockbox7_frozen.json seen_r8; exit_checks.csv S-seen"},
        {"regime": "R7: K = 5 folds", "energy q (log)": _num(q7e), "energy band upper edge": q_pct(q7e),
         "latency q (log)": _num(q7l), "K": "5 folds", "source": "reports/r7/frozen/lockbox6_frozen.json seen_model"},
    ]
    return ("Both rounds use the same quantity: the log-scale conformal half-width q (`mode_a.conformal_halfwidth`); the band is "
            "prediction x exp(-/+ q).\n\n"
            + _md(rows, ["regime", "energy q (log)", "energy band upper edge", "latency q (log)", "K", "source"])
            + f"\nS-seen leave-one-model-out coverage of the R8 band: {cov} % over {k_models} models "
              f"(rules `seen_band`: {rules_seen_band(inp)}).\n")


def rules_seen_band(inp: dict) -> str:
    return str(inp["rules"].get("seen_band", NA))


def render_lm(inp: dict) -> str:
    lm_man = inp["llm_man"]
    seen = _dig(inp["lm_model"], "coefficients", "seen") or []
    stems = sorted({str(x[0]) for x in seen if isinstance(x, (list, tuple)) and x})
    rows = [
        {"round": "R8", "band": _num(_dig(lm_man, "lm_model", "band")), "band_q": _num(_dig(lm_man, "lm_model", "band_q")),
         "source of the band": _dig(lm_man, "lm_model", "band_source") or NA, "K": f"{len(stems)} stems" if stems else NA,
         "file": "lmhold2_frozen.json lm_model; lm_r8_model.json"},
        {"round": "R7", "band": _num(inp["r7_lm"].get("band")), "band_q": NA, "source of the band": inp["r7_lm"].get("band_source", NA),
         "K": NA, "file": "reports/r7/lm_model.json"},
    ]
    return _md(rows, ["round", "band", "band_q", "source of the band", "K", "file"])


def render_soak(inp: dict) -> str:
    rules, ex = inp["rules"], inp["exits"]
    enabled = rules.get("soak_enabled")
    if enabled is None:
        return f"{NA}: `soak_enabled` is not in the frozen rules.\n"
    s = ex[ex["criterion_id"] == "S-soak"]
    stat = (f"S-soak: leave-one-long-run-out max error {_num(s['value_pct'].iloc[0], '.2f')} % against the bound "
            f"{_num(s['bound_pct'].iloc[0], '.2f')} % (n {_num(s['n'].iloc[0], '.0f')}), status {s['status'].iloc[0]}.") if len(s) else f"S-soak: {NA}."
    if enabled:
        what = "**D3 = A** (`soak_enabled` true in the frozen rules): missions over 30 min use the duty-weighted soak model."
    else:
        what = ("**D3 = B** (`soak_enabled` false in the frozen rules): missions over 30 min are flagged, not corrected "
                "(the soak model is not applied; those quotes are tiered wide).")
    return f"{what}\n\n{stat}\n"


def render_open_items(inp: dict) -> str:
    rules, peri = inp["rules"], inp["peri"]
    r8p = peri[peri["cell_ids"].astype(str).str.contains("r8p_")] if "cell_ids" in peri.columns else peri.iloc[0:0]
    prows = []
    for r in r8p.itertuples():
        unit = f"{r.kind} " + (f"fps{r.fps:g}" if r.kind == "camera" else (f"{r.mode}" + ("" if pd.isna(r.mbps) or r.mode == "idle" else f"{r.mbps:g}")))
        prows.append({"unit": unit, "clock (MHz)": _num(r.cpu_mhz, ".0f"), "P (W)": _num(r.P_W, ".3f"),
                      "cells": _num(r.n_cells, ".0f"), "reproducible": getattr(r, "reproducible", NA)})
    total = sum(int(r["cells"]) for r in prows if r["cells"] != NA)
    capped = ", ".join(rules.get("capped_families", [])) or NA
    int8 = {k: rules.get(k) for k in sorted(rules) if k.startswith("int8_") and k.endswith("_enabled")}
    int8_txt = ", ".join(f"`{k}` {str(v).lower()}" for k, v in int8.items()) or NA
    out = ("- Block 1d peripheral fill: measured as training data before tag `r8-frozen` and used by the frozen peripheral table "
           f"(`peripheral_power_r8.csv`); {total} cells in {len(prows)} units:\n\n" + _md(prows, ["unit", "clock (MHz)", "P (W)", "cells", "reproducible"]) + "\n")
    out += ("- The original BATTERY_READY_LLM G-band criterion stays at M/3 (user decision D5); any later user acceptance is recorded separately.\n"
            f"- ViT is capped: `capped_families` = {capped}; `vit_supported` = {str(rules.get('vit_supported')).lower()}.\n"
            f"- int8 is refused: {int8_txt}.\n")
    return out


# ------------------------------------------------------------------ report

def build_report(*, frozen_dir: Path | None = None, frozen_llm_dir: Path | None = None, r8_dir: Path | None = None,
                 r7_dir: Path | None = None, score_dir: Path | None = None, exclusions: Path | None = DEFAULT_EXCLUSIONS,
                 catalogue: pd.DataFrame | None = None) -> str:
    r8_dir = Path(r8_dir or R8_DIR)
    inp = load_inputs(Path(frozen_dir or r8_dir / "frozen"), Path(frozen_llm_dir or r8_dir / "frozen_llm"), r8_dir, Path(r7_dir or R7_DIR))
    scores = read_scores(Path(score_dir or r8_dir), float(inp["man"]["margin"]))
    counts = read_catalogue_counts(catalogue)
    head = r8.header_line("exploratory" if scores and scores["exploratory"] else "")
    deviation_path = r8_dir / "schedule_deviation.json"
    acceptance_path = r8_dir / "user_acceptance.json"
    acceptance = []
    if acceptance_path.is_file():
        record = _json(acceptance_path)
        for flag, decision in record['decisions'].items():
            if decision['accepted']:
                acceptance += [f"**User acceptance: {flag} accepted** (recorded {record['recorded_utc']}). "
                               f"{decision['basis']} Original frozen score passed: "
                               f"{str(decision['original_frozen_score_passed']).lower()}. "
                               "The original gate table below is retained. See `user_acceptance.json`.", ""]
    deviation = []
    if deviation_path.is_file():
        record = _json(deviation_path)
        deviation = ["**Protocol deviation:** Collection was expedited at the user's request "
                     f"(recorded {record['recorded_utc']}). The frozen models, predictions, thresholds and scoring code were preserved. "
                     "P7-2 timing separation was not met for affected rows. The numerical gate results below do not establish "
                     "compliance with the original 24-hour timing-separation protocol. See `schedule_deviation.json` "
                     "and the score files' `p7_2_status` columns.", ""]
    parts = [head, "", *deviation, *acceptance, "# R8 final report", "",
             f"Predictions frozen at tag `{r8score.FREEZE_TAG}` (commit {r8score.freeze_commit(inp['man'])}), margin M = {_num(inp['man']['margin'])}; "
             "holdout 2 is scored once by `lockbox7.py score` and `lmhold2.py score`, the flags by `cli.py battery-ready --round r8`."
             + ("" if scores else " The holdout-2 score files are not present yet."), "",
             H_EXIT, "", render_exit(inp), "",
             H_COMP, "", render_composition(counts, read_exclusions(exclusions)), "",
             H_GATES, "", render_gate_table(scores), "",
             H_REFUSALS, "", render_refusals(scores), "",
             H_FAMILY, "", render_family(scores), "",
             H_SEEN, "", render_seen(inp), "",
             H_LM, "", render_lm(inp), "",
             H_SOAK, "", render_soak(inp), "",
             H_OPEN, "", render_open_items(inp)]
    text = "\n".join(parts).rstrip() + "\n"
    r8score.check_report_wording(text, "r8_report.md")
    return text


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(DEFAULT_OUT), help=f"report path (default {DEFAULT_OUT})")
    args = ap.parse_args(argv)
    text = build_report()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
