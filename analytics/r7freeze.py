"""R7 Phase 7 freeze rules and tier details, as code (Task 5). Nothing here fits: the pre-registered protocol of
docs/superpowers/plans/2026-12-04-r7-phase7.md ("Pre-registered Phase 7 protocol", P7-1 ... P7-7), pinned to PREREG_COMMIT by a test, says
what the freeze does; this module holds the pieces that are rules rather than fits.

  freeze_rules      P7-4: the capabilities the ingest exits enable, read mechanically from reports/r7/exit_checks.csv (`load_exit_checks`);
                    a capability is on only when its criterion's status is exactly `met`. The result is written to frozen/rules.json.
  mission_tier / mission_group / widen / WIDE_FLAG    P7-5 (mission tier and group, the wide band of the R7 bundle)
  unit_key / phase_unit_key    the peripheral unit key shared by `peripheral_power.csv` rows and run-time phases
  lm_support_fields  the LM-side `tiers.Context` fields of the LLM support rule (P7-5)
  LOCKBOX6, SEEN_FAMILY_PREREG   the lockbox-6 registry (host/matrix_v8.py) and its pre-registered seen-family flags (P7-1)
Later Phase 7 tasks add the frozen table, the R7 per-image quotes and the freeze commands here.
"""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import pandas as pd

import lm
import mission
import r7
import tiers
from mode_a_models import family_of

HERE = Path(__file__).resolve().parent
PLAN = HERE.parent / "docs" / "superpowers" / "plans" / "2026-12-04-r7-phase7.md"
PREREG_COMMIT = "2852555457d39d77853e3e071fb1389ca639de7b"          # plan rev 1
PREREG_HEADING = "### Pre-registered Phase 7 protocol"
N_MIN = 3                                                           # rows a gate needs to be evaluable
MARGIN = 0.25                                                       # M, the default margin of the gates (the freeze records its own)
VIT_FAMILIES = r7.VIT_FAMILIES
OUT_FROZEN = r7.OUT / "frozen"
OUT_FROZEN_LLM = r7.OUT / "frozen_llm"
OUT_P7 = r7.OUT / "p7"
EXIT_CHECKS = r7.OUT / "exit_checks.csv"
RULES_SCHEMA = "r7-p7-rules-1"
CRITERIA = ("P3-a", "P3-b", "P4-a", "P4-b", "P4-c", "P5-a")         # the exits P7-4 reads (P5-b is scored, not a rule input)
LM_TRAIN_STEMS = ("smollm2-135m", "smollm2-360m", "qwen2.5-0.5b", "tinyllama-1.1b", "gemma-3-270m")     # the five LM training stems
LM_SEQ_RANGE = (32, 512)                                            # P7-5
WIDE_FLAG = "wide tier: band widened to at least ±M"
VIT_CAP_REASON = "ViT-family power unconfirmed (P3-b not met)"


def _load_lockbox6() -> list:
    """host/matrix_v8.py LOCKBOX6, imported by path as `lockbox5.mission_clocks` imports matrix_v6 (a test pins the registry)."""
    host = str(HERE.parent / "host")
    sys.path.insert(0, host)
    try:
        import matrix_v8
        return [tuple(c) for c in matrix_v8.LOCKBOX6]
    finally:
        sys.path.remove(host)


LOCKBOX6 = _load_lockbox6()      # (id, run model, short, imgsz, MHz, variant, group)
# P7-1: L01-L08 and L15-L20 have a family in the frozen training table, L09-L14 (alexnet, vgg, inception) do not. The freeze refuses
# when `family_of` over the frozen training table disagrees.
SEEN_FAMILY_PREREG = {c[0]: not 9 <= int(c[0][1:]) <= 14 for c in LOCKBOX6}


# ------------------------------------------------------------------ pre-registration guard

def prereg_section(text: str) -> str:
    """The lines from `PREREG_HEADING` up to, not including, the `---` line before `### Task 1` (the rule of `r7.protocol_section`)."""
    lines = text.splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith(PREREG_HEADING))
    for i in range(start + 1, len(lines)):
        if lines[i] == "---" and next((l for l in lines[i + 1:] if l.strip()), "").startswith("### Task 1"):
            return "\n".join(lines[start:i]) + "\n"
    raise ValueError("prereg_section: no `---` line before `### Task 1`")


def header_line(kind: str = "") -> str:
    """First line of every Phase 7 markdown report: the pre-registration commit, this plan and the ingest protocol commit;
    "exploratory" marks an exploratory file."""
    line = f"prereg_commit {PREREG_COMMIT} plan {PLAN.relative_to(HERE.parent)} protocol_commit {r7.PROTOCOL_COMMIT}"
    return line + (" exploratory" if kind == "exploratory" else "")


# ------------------------------------------------------------------ peripheral unit key

def _fmt(v) -> str:
    """One field of a unit key: "" for a missing value (NaN, None, empty), else `%g` of the number (15.0 -> "15", 0.0 -> "0")."""
    if v is None or (isinstance(v, str) and not v.strip()) or (not isinstance(v, str) and pd.isna(v)):
        return ""
    try:
        return "%g" % float(v)
    except (TypeError, ValueError):
        return str(v)


def unit_key(row) -> str:
    """`<kind>|<fps>|<mode>|<mbps>|<cpu_mhz>` of a `peripheral_power.csv` row (a Series or mapping), an empty field for a missing
    value: "camera|15|||2400", "radio||tx|5|2400", "radio||idle|0|2400". The one formatter every reader uses."""
    return "|".join(_fmt(row.get(k)) for k in ("kind", "fps", "mode", "mbps", "cpu_mhz"))


def phase_unit_key(table: pd.DataFrame | None, ph: dict, cpu_mhz) -> str | None:
    """The unit key of a run-time camera / radio phase: the phase is resolved to its `peripheral_power.csv` row through
    `mission.peripheral_row` first (a radio-idle phase carries no mbps, its row says 0.0), then formatted by `unit_key`, so a CSV row
    and the phase that prices from it give the same key. None when no row prices the phase (ondemand clock, unknown fps / mode)."""
    row = mission.peripheral_row(table, ph, cpu_mhz)
    return None if row is None else unit_key(row)


# ------------------------------------------------------------------ P7-4 decision rules

def load_exit_checks(path=None) -> pd.DataFrame:
    """The committed reports/r7/exit_checks.csv; FileNotFoundError when it does not exist (the freeze never defaults)."""
    p = Path(path or EXIT_CHECKS)
    if not p.is_file():
        raise FileNotFoundError(f"exit checks file {p} is missing: the freeze reads the ingest exits mechanically")
    return pd.read_csv(p)


def freeze_rules(exit_checks: pd.DataFrame | None, peripheral: pd.DataFrame | None, margin: float) -> dict:
    """P7-4: {schema, statuses, int8_enabled, vit_supported, llm_blind_candidate, llm_calibrated_enabled, fp16_enabled, train_precisions,
    capped_families, peripheral_reproducible, margin} from the exit frame (columns criterion_id, status). A capability is enabled only
    on the exact status `met`; `not met`, `not evaluable`, `deferred` and anything else disable it. A missing frame, a missing or a
    duplicated criterion row among CRITERIA raises ValueError. `peripheral_reproducible` is {unit key: bool} over the rows of
    `peripheral_power.csv` (`mission._reproducible`: False only when the row says so); empty without a table (P5-a applies per unit)."""
    if exit_checks is None or not {"criterion_id", "status"} <= set(exit_checks.columns):
        raise ValueError("freeze_rules: no exit checks frame (criterion_id, status)")
    ids = exit_checks["criterion_id"].astype(str)
    bad = [c for c in CRITERIA if (ids == c).sum() != 1]
    if bad:
        raise ValueError(f"freeze_rules: exit_checks has no single row for {', '.join(bad)}")
    st = {c: str(exit_checks.loc[ids == c, "status"].iloc[0]) for c in CRITERIA}
    met = {c: s == "met" for c, s in st.items()}
    repro = {}
    if peripheral is not None and len(peripheral):
        repro = {unit_key(r): bool(mission._reproducible(r)) for _, r in peripheral.iterrows()}
    return {"schema": RULES_SCHEMA, "statuses": st,
            "int8_enabled": met["P3-a"], "vit_supported": met["P3-b"],
            "llm_blind_candidate": met["P4-a"] and met["P4-b"], "llm_calibrated_enabled": met["P4-c"],
            "fp16_enabled": False,                                  # no Phase 3 criterion exists: fp16 stays refused (Ruling 34)
            "train_precisions": ["fp32", "int8"] if met["P3-a"] else ["fp32"],
            "capped_families": [] if met["P3-b"] else list(VIT_FAMILIES),
            "peripheral_reproducible": repro, "margin": float(margin)}


def lm_support_fields(stems=LM_TRAIN_STEMS, seq_range=LM_SEQ_RANGE) -> dict:
    """The `tiers.Context` fields of the LLM support rule (P7-5): the model types and the [min, max] linear_params of the training
    `stems` (data/hf_configs) and the accepted prompt range."""
    cfgs = [lm.load_config(s) for s in stems]
    lin = [float(lm.param_counts(c)["linear_params"]) for c in cfgs]
    return {"lm_model_types": frozenset(c["model_type"] for c in cfgs), "lm_linear_range": (min(lin), max(lin)),
            "lm_seq_range": tuple(seq_range)}


# ------------------------------------------------------------------ P7-5 mission tier, group, wide band

_RANK = {tiers.CALIBRATED: 3, tiers.BLIND: 2, tiers.WIDE: 1, tiers.REFUSE: 0}


def mission_tier(phase_tiers: dict, complete: bool) -> str:
    """The tier of a mission: the lowest of its model and generate phases (calibrated > blind-supported > wide > refuse). An incomplete
    mission (a refused phase or an unpriced camera / radio phase) is `refuse` (Ruling 36: not sized). Values are `tiers.Tier`, the
    `tiers_result` records or tier names. ValueError for a mission with no tiered phase."""
    if not phase_tiers:
        raise ValueError("mission_tier: no model or generate phase to tier")
    names = [t["tier"] if isinstance(t, dict) else getattr(t, "tier", t) for t in phase_tiers.values()]
    names = [tiers.TIER_ALIASES.get(n, n) for n in names]
    return tiers.REFUSE if not complete else min(names, key=_RANK.__getitem__)


def mission_group(phases) -> str:
    """`llm` if the mission has a generate phase, else `vit` if any model phase is of the vit / swin / maxvit family, else `core`."""
    if any(p["kind"] == "generate" for p in phases):
        return "llm"
    if any(p["kind"] in mission.MODEL_KINDS and family_of(p["model"]) in VIT_FAMILIES for p in phases):
        return "vit"
    return "core"


def widen(pi: mission.PerImage, m: float) -> mission.PerImage:
    """A wide per-image quote of the R7 bundle: each side's log half-width of the energy and latency band is raised to at least
    log(1 + m) (lo <= value / (1 + m), hi >= value * (1 + m)); a wider side and a NaN are left as they are."""
    f = 1.0 + float(m)

    def band(v, lo, hi):
        if not (v == v and v > 0):
            return lo, hi
        return (min(lo, v / f) if lo == lo else lo), (max(hi, v * f) if hi == hi else hi)

    e_lo, e_hi = band(pi.e_mJ, pi.e_lo_mJ, pi.e_hi_mJ)
    t_lo, t_hi = band(pi.t_ms, pi.t_lo_ms, pi.t_hi_ms)
    return dataclasses.replace(pi, e_lo_mJ=e_lo, e_hi_mJ=e_hi, t_lo_ms=t_lo, t_hi_ms=t_hi)
