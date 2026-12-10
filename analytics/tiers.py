"""R7 support tiers and split battery-readiness flags.

A request (model, imgsz, precision, threads, batch) lands in one of four tiers, in this order of precedence:
  refuse            a rule the models cannot answer: LLM without LM training data, threads != 4, batch != 1, or a precision outside
                    the training precisions, timed or not (Ruling 34, amending 28: the power for that precision is untrained and the
                    calibrated quote path is fp32-only). `precision_refusal` is the one rule, shared with mission-predict.
  calibrated        a valid timing record exists for (model, imgsz, quant) at a training precision: energy = measured latency x
                    predicted power.
  blind-supported   family in the training table (`family_of`), novelty flag false, MACs inside the training range, no op class
                    without a training coefficient (Ruling 23: `unseen_classes` non-empty -> wide) and >= 99 % of static flops in
                    op classes present in the Pi profile training set. The last criterion needs a NUC op graph; without one it is
                    reported "unchecked" in `Tier.unchecked`, not failed.
  wide              everything else (a quote with a wide band).

Gates in the margin M (default 0.25, the freeze's value) come from the lockbox-6 / LLM-holdout score frames (P7-6; see `split_flags`):
  energy   columns holdout, id, group, request (spec | timed), tier, role (gated | exploratory), ape, p7_2_status
  missions columns holdout, group, request, tier, role, covered (measured inside the 90 % band), half_width_rel, p7_2_status
  peaks    columns holdout, group, request, tier, role, covered (measured peak inside the peak envelope), p7_2_status
Only gated rows enter a statistic; a frame without tier / request / role makes every gate not evaluable (nothing is pooled). A NaN in a
gated row fails its gate with a reason; fewer than N_MIN rows is not evaluable. `group` is core / vit / llm. G-cal: worst calibrated ape
<= M/2; G-blind: worst blind-supported ape <= M; G-band: mission coverage >= 80 % and median half-width <= M/3; G-peak: peak coverage
>= 90 %. BATTERY_READY_CALIBRATED needs G-cal, G-band, G-peak over the timed calibrated rows of every group; _CORE / _VIT / _LLM need them over
the spec blind-supported rows of that group (a group with no rows is not evaluable, not ready). The 99 % criterion uses the op graph's flops column
(flops = 2 x MACs, so the share equals the static-MAC share).
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pandas as pd

import mission
from mode_a_models import family_of

CALIBRATED, BLIND, WIDE, REFUSE = "calibrated", "blind-supported", "wide", "refuse"
MACS_TRAIN_FLOPS_FRACTION = 0.99
MARGIN = 0.25
COVERAGE_BAND, COVERAGE_PEAK = 0.80, 0.90
GROUPS = ("core", "vit", "llm")
LM_CLOCKS = frozenset({1500.0, 2000.0, 2400.0})     # the pinned clocks the LM model was trained at (P7-5)
LLM_BLIND_REFUSE = "blind LLM not confirmed (LLM holdout pending)"
NOT_SCORED = "not scored yet (lockbox 6 not measured)"
SCORE_FILES = {"energy": "lockbox6_energy.csv", "missions": "lockbox6_missions.csv", "peaks": "lockbox6_peaks.csv"}
OUT = Path(__file__).resolve().parent / "reports" / "r7"


@dataclasses.dataclass(frozen=True)
class Request:
    model: str                      # analytics short name
    imgsz: int = 224
    quant: str = "fp32"
    threads: int = 4
    batch: int = 1
    macs: float = float("nan")
    novel: bool = False             # the novelty flag of the power/latency model
    llm: bool = False
    seq: int = 0                    # LLM sequence length (the LM timing key is (model, seq, quant))
    op_graph: pd.DataFrame | None = None     # NUC op graph (opdata.load_op_graph): op_class, flops
    unseen_classes: tuple = ()      # M6OpSum.unseen_classes(op graph), when known
    profile_rates: int = 0          # LLM: how many of tokens_per_s / prefill_tokens_per_s the phase carries (0, 1 or 2)


@dataclasses.dataclass(frozen=True)
class Context:
    timings: dict = dataclasses.field(default_factory=dict)   # calibrated.load_timing: (model, imgsz, quant) -> TimingRecord
    train_models: frozenset = frozenset()
    train_precisions: frozenset = frozenset({"fp32"})
    macs_lo: float = 0.0
    macs_hi: float = float("inf")
    trained_classes: frozenset = frozenset()  # op classes in the Pi profile training set
    lm_has_data: bool = False
    lm_timings: dict = dataclasses.field(default_factory=dict)  # (model, seq, quant) -> valid LM timing record (at the mission clock)
    lm_quants: frozenset = frozenset()      # the LM model's training precisions (lm_model.json gated_quants); empty = not checked
    lm_pinned: bool = True                  # the mission clock is pinned (False for ondemand: the LM model has no clock transfer)
    lm_calibrated_ok: bool = True           # P4-c met (lm_model.json calibrated_ok): calibrated generate phases may be quoted
    novelty_threshold: float | None = None  # the bundle's novelty threshold: tells a novelty flag from the MACs-extrapolation flag (M3)
    # Phase 7 (P7-4 / P7-5); the defaults keep every R6 / ingest caller as it was
    capped_families: frozenset = frozenset()  # families capped at wide in every request, timed or not (P3-b not met: the ViT families)
    capped_reason: str = ""                 # the reason a capped request carries
    lm_model_types: frozenset = frozenset()  # HF model_type of the LM training stems (`llm_blind_support`)
    lm_linear_range: tuple = (0.0, float("inf"))    # [min, max] linear_params of the LM training stems
    lm_seq_range: tuple = (0, float("inf"))         # [min, max] prompt length the blind LLM rule accepts


@dataclasses.dataclass(frozen=True)
class Tier:
    tier: str
    reason: str
    unchecked: tuple = ()


def precision_of_quant(quant) -> str:
    """The precision of a quant string: every int8-* variant is `int8`, anything else is itself (`fp32` when empty)."""
    q = str(quant or "fp32")
    return "int8" if q.startswith("int8") else q


def precision_refusal(quant, train_precisions, timed: bool = False) -> str | None:
    """Ruling 34: the refusal reason for a request whose precision is not a training precision of the bundle, else None. One
    rule for `tier_of` and for the mission-predict quote path (`lockbox4/5.predict_mission`), so they cannot drift. `timed` is
    accepted and ignored on purpose: a timing file does not unlock an untrained precision, because the power for that precision is
    untrained and the calibrated quote path is fp32-only."""
    if precision_of_quant(quant) in {precision_of_quant(q) for q in train_precisions}:
        return None
    return f"precision {quant} is not a training precision of the frozen bundle (refuse; tiers.tier_of)"


def request_of(ph: dict, *, macs: float = float("nan"), novel: bool = False) -> Request:
    """The one place a phase becomes a `Request` (shared by `refused_phases` and the quote path). A `generate` phase is an LLM
    request keyed (model, prompt_tokens, quant) with `profile_rates` = how many of its two rates it carries; a model phase
    (`mission.MODEL_KINDS`) is a vision request; any other kind raises ValueError."""
    if ph["kind"] == "generate":
        import lm                                    # lazy, as mission._generate does
        return Request(model=lm.bare_name(ph["model"]), llm=True, seq=int(ph["prompt_tokens"]), quant=ph.get("quant") or "fp32",
                       threads=int(ph.get("threads", 4)), batch=1,
                       profile_rates=sum(bool(ph.get(k)) for k in ("tokens_per_s", "prefill_tokens_per_s")))
    if ph["kind"] in mission.MODEL_KINDS:
        return Request(model=ph["model"], imgsz=int(ph["imgsz"]), quant=ph.get("quant") or "fp32", threads=int(ph.get("threads", 4)),
                       batch=int(ph.get("batch", 1)), macs=macs, novel=novel)
    raise ValueError(f"no tier request for a {ph['kind']!r} phase")


def refused_phases(phases, train_precisions, ctx: Context | None = None) -> dict:
    """{phase index: reason} of the model phases (load / cold_start / swap / infer) whose `quant` is not a training precision.
    With `ctx`, every `generate` phase is also tiered (`tier_of(request_of(ph), ctx)`) and refused, with the tier's reason,
    unless it is calibrated (Ruling 33, P4 "On a miss", S8)."""
    out = {}
    for i, p in enumerate(phases):
        if p["kind"] in mission.MODEL_KINDS and (r := precision_refusal(p.get("quant") or "fp32", train_precisions)):
            out[i] = r
        elif ctx is not None and p["kind"] == "generate" and (t := tier_of(request_of(p), ctx)).tier != CALIBRATED:
            out[i] = t.reason
    return out


LM_SCALE_FLAG = "LM timing scale uncalibrated (timing.py vs trace latency not measured for LM)"
LM_PROFILE_FLAG = "LM rates from the profile (no timing record used)"


def with_lm_rates(phases, ctx: Context, refuse) -> tuple:
    """(copies of `phases`, flags): an unrefused `generate` phase without profile rates gets `tokens_per_s` and
    `prefill_tokens_per_s` from its LM timing record (1000 / ms per token); one with both profile rates stays as is. Never divides
    by None: a record lacking a mode, no record, or one profile rate reaching here unrefused raises ValueError (`refused_phases`
    prevents it). A record from a calibrated `lm.load_lm_timing` gives the flag "LM timing calibrated (<file sha, 12 hex>)" in place
    of `LM_SCALE_FLAG`."""
    out, flags = [], []
    for i, p in enumerate(phases):
        p = dict(p)
        if p["kind"] == "generate" and i not in refuse:
            req = request_of(p)
            name = f"phase {i} (generate {req.model} seq {req.seq} {req.quant})"
            if req.profile_rates == 2:
                if LM_PROFILE_FLAG not in flags:
                    flags.append(LM_PROFILE_FLAG)
            elif req.profile_rates == 1:
                missing = "prefill_tokens_per_s" if p.get("tokens_per_s") else "tokens_per_s"
                raise ValueError(f"{name}: the profile gives only one rate, {missing} is missing (both from one source)")
            else:
                rec = ctx.lm_timings.get((req.model, req.seq, req.quant))
                import lm
                miss = [m for m, v in (("prefill", getattr(rec, "prefill_ms_per_token", None)),
                                       ("decode", getattr(rec, "decode_ms_per_token", None))) if not lm.rate_usable(v)]
                if rec is None or miss:
                    raise ValueError(f"{name}: no usable LM timing record, missing {', '.join(miss) if rec is not None else 'prefill, decode'}")
                p["tokens_per_s"] = 1000.0 / rec.decode_ms_per_token
                p["prefill_tokens_per_s"] = 1000.0 / rec.prefill_ms_per_token
                sha = getattr(rec, "calibration_sha256", None)       # Task 8: a calibrated record says so, with its file's sha
                flag = f"LM timing calibrated ({sha[:12]})" if getattr(rec, "calibrated", False) and sha else LM_SCALE_FLAG
                if flag not in flags:
                    flags.append(flag)
        out.append(p)
    return out, flags


def quote_tiers(phases, per_image: dict, feats: pd.DataFrame, ctx: Context, refuse) -> dict:
    """{phase index: Tier} of every model phase (load / cold_start / swap / infer) and every `generate` phase whose index is not in
    `refuse` (those carry their own reason; `tier_records` merges them). A model phase is `tier_of(request_of(ph, macs, novel), ctx)`
    with the MACs of its feature row (`feats`, keyed by `mission.feature_key`) and the novelty flag of its `per_image` entry; a
    `generate` phase is `tier_of(request_of(ph), ctx)` (calibrated here: `refused_phases` already refused the others). No op graph
    is passed, so blind-supported says its op-class coverage is unchecked. A model phase with no per-image entry is skipped
    (`mission.compose` reports it). `wide` is a label only: no band changes until the Phase 7 final form defines one."""
    macs = {mission.feature_key(r): float(r.macs) for r in feats.itertuples()} if len(feats) else {}
    out = {}
    for i, ph in enumerate(phases):
        if i in refuse:
            continue
        if ph["kind"] == "generate":
            out[i] = tier_of(request_of(ph), ctx)
        elif ph["kind"] in mission.MODEL_KINDS and (k := mission.phase_key(ph)) in per_image:
            m, pi = macs.get(k, float("nan")), per_image[k]
            # R6's `flagged` is also set for MACs extrapolation: when the MACs are out of range and the novelty score is not above
            # the bundle's threshold, the flag is the extrapolation's, so the tier says "MACs outside the training range" (M3)
            ext = m == m and not (ctx.macs_lo <= m <= ctx.macs_hi) and (ctx.novelty_threshold is None or pi.novelty <= ctx.novelty_threshold)
            out[i] = tier_of(request_of(ph, macs=m, novel=bool(pi.flagged) and not ext), ctx)
    return out


def tier_records(refuse: dict, quote: dict) -> tuple:
    """(phase_tiers, refuse) of one quote: `quote` ({index: Tier} from `quote_tiers`) plus a `refuse` tier with its existing reason for
    every index already in `refuse`; every live phase tiered `refuse` (threads, batch) joins a copy of `refuse` with the tier's
    reason, so `mission.compose` does not price it."""
    refuse = dict(refuse)
    pt = {i: Tier(REFUSE, r) for i, r in refuse.items()}
    for i, t in quote.items():
        pt[i] = t
        if t.tier == REFUSE:
            refuse[i] = t.reason
    return pt, refuse


def tiers_result(phase_tiers: dict) -> dict:
    """The `res["tiers"]` record: {phase index: {tier, reason, unchecked}}."""
    return {i: {"tier": t.tier, "reason": t.reason, "unchecked": t.unchecked} for i, t in sorted(phase_tiers.items())}


def quote_context(bundle: dict, *, timings=None, lm_model=None, lm_timings=None, cpu_mhz) -> Context:
    """The `Context` of the quote path: the bundle's training models, precisions and MAC range (the R6 `ExtrapolationGuard`'s
    macs_lo / macs_hi, else unbounded), the image `timings`, and the LM side: `lm_has_data` when an LM model is given, its gated
    precisions and `calibrated_ok` (Task 4's `lm_model.json`, as `r7_meta_`), and the LM timing records at the pinned `cpu_mhz`
    (the LM model has no clock transfer, so `ondemand` keeps none). Profile rates are not turned into records: `request_of`
    counts them."""
    guard = bundle["ctx"].new["energy_mJ"]["model"]
    prec = (bundle.get("man") or {}).get("fixed", {}).get("precision")
    if prec is None:
        import lockbox4                              # lazy: lockbox4 imports tiers
        prec = lockbox4.FIXED["precision"]
    return Context(timings=dict(timings or {}), train_models=frozenset(bundle["ctx"].train_models), train_precisions=frozenset({prec}),
                   macs_lo=getattr(guard, "macs_lo", 0.0), macs_hi=getattr(guard, "macs_hi", float("inf")),
                   novelty_threshold=getattr(bundle["ctx"], "threshold", None), **lm_context(lm_model, lm_timings, cpu_mhz))


def lm_context(lm_model, lm_timings, cpu_mhz) -> dict:
    """The LM-side `Context` fields (`Context(**lm_context(...))` or `dataclasses.replace`): `lm_has_data` when an LM model is given,
    its gated precisions (`lm_quants`) and `lm_calibrated_ok` from `lm_model.r7_meta_` (Task 4's `lm_model.json`), `lm_pinned` (the
    LM model has no clock transfer, so `ondemand` is not) and `lm_timings`, the LM timing records at the pinned `cpu_mhz` re-keyed
    (model, seq, quant). Raises ValueError when a given model has no `r7_meta_` or it lacks `calibrated_ok` or `gated_quants`: nothing
    defaults (M8). Without a model every field is the Context default. Used by `quote_context` and the R7 composer."""
    clock = None if str(cpu_mhz) == "ondemand" else int(float(cpu_mhz))
    f = {"lm_pinned": clock is not None,
         "lm_timings": {k[:3]: v for k, v in (lm_timings or {}).items() if clock is not None and k[3] == clock}}
    if lm_model is None:
        return {"lm_has_data": False, "lm_quants": frozenset(), "lm_calibrated_ok": True, **f}
    meta = getattr(lm_model, "r7_meta_", None)
    if meta is None:
        raise ValueError("lm_context: the LM model has no r7_meta_ (load it with lm.load_r7_lm)")
    miss = [k for k in ("calibrated_ok", "gated_quants") if k not in meta]
    if miss:
        raise ValueError(f"lm_context: r7_meta_ lacks {', '.join(miss)}: nothing defaults")
    return {"lm_has_data": True, "lm_quants": frozenset(meta["gated_quants"]), "lm_calibrated_ok": bool(meta["calibrated_ok"]), **f}


def trained_flops_fraction(graph: pd.DataFrame, trained) -> float:
    """Share of the graph's static flops in op classes of `trained`; 1.0 for a graph with no flops."""
    tot = float(graph["flops"].sum())
    return 1.0 if tot <= 0 else float(graph.loc[graph["op_class"].isin(set(trained)), "flops"].sum()) / tot


def tier_of(req: Request, ctx: Context) -> Tier:
    if req.llm:
        # Ruling 33: no LM data -> refuse first (even a timed LLM: the calibrated quote needs a predicted power). With LM data an
        # LLM is keyed by (model, seq, quant) and never reaches the vision family / MACs checks; blind LLM stays refused until
        # the LLM holdout (Phase 4) is confirmed.
        if not ctx.lm_has_data:
            return Tier(REFUSE, f"refuse rule llm-without-lm-data: {mission.NO_LM_DATA}")
        if req.threads != 4:
            return Tier(REFUSE, f"refuse rule threads: {req.threads} threads (trained at 4 only)")
        if req.batch != 1:
            return Tier(REFUSE, f"refuse rule batch: batch {req.batch} (trained at 1 only)")
        if ctx.lm_quants and req.quant not in ctx.lm_quants:
            return Tier(REFUSE, f"LM precision {req.quant} is not a training precision")
        if not ctx.lm_pinned:           # whatever the rates: mission._generate needs a pinned clock, so refuse instead of crashing
            return Tier(REFUSE, "a generate phase needs a pinned cpu_mhz (the LM model is fitted at pinned clocks)")
        key = (req.model, int(req.seq), req.quant)
        if req.profile_rates == 1:      # S8: both rates from one source, so a mix with a timing record is refused too
            return Tier(REFUSE, "LM rates: the profile gives only one of tokens_per_s / prefill_tokens_per_s; a calibrated generate "
                                "phase needs both from one source (an LM timing record at the mission clock, or the profile)")
        if req.profile_rates == 2:
            reason = "LM rates from the profile"
        elif key in ctx.lm_timings:
            rec = ctx.lm_timings[key]
            if not getattr(rec, "complete", True):      # an object() record counts as complete
                import lm
                miss = "prefill" if not lm.rate_usable(getattr(rec, "prefill_ms_per_token", None)) else "decode"
                return Tier(REFUSE, f"LM timing record for {req.model} seq {req.seq} {req.quant} at the mission clock lacks "
                                    f"{miss} (both modes needed)")
            reason = "valid LM timing record"
        else:
            return Tier(REFUSE, LLM_BLIND_REFUSE)
        if not ctx.lm_calibrated_ok:
            return Tier(REFUSE, "calibrated LLM check not met (Phase 4)")
        return Tier(CALIBRATED, reason)
    if req.threads != 4:
        return Tier(REFUSE, f"refuse rule threads: {req.threads} threads (trained at 4 only)")
    if req.batch != 1:
        return Tier(REFUSE, f"refuse rule batch: batch {req.batch} (trained at 1 only)")
    if (why := precision_refusal(req.quant, ctx.train_precisions, timed=(req.model, int(req.imgsz), req.quant) in ctx.timings)):
        return Tier(REFUSE, why)          # Ruling 34: before the timing check, a timed untrained precision is refused too
    if family_of(req.model) in ctx.capped_families:     # P7-5 precedence: after the refuse rules, before calibrated (a timing file does not lift it)
        return Tier(WIDE, ctx.capped_reason)
    if (req.model, int(req.imgsz), req.quant) in ctx.timings:
        return Tier(CALIBRATED, "valid timing record")
    fam = family_of(req.model)
    if fam not in {family_of(m) for m in ctx.train_models}:
        return Tier(WIDE, f"family {fam} is not in the training table")
    if req.novel:
        return Tier(WIDE, "novelty flag set")
    if req.macs != req.macs:      # NaN: the caller did not give the MACs (M12)
        return Tier(WIDE, "MACs unknown")
    if not (ctx.macs_lo <= req.macs <= ctx.macs_hi):
        return Tier(WIDE, f"MACs {req.macs:.3g} outside the training range [{ctx.macs_lo:.3g}, {ctx.macs_hi:.3g}]")
    if req.unseen_classes:
        return Tier(WIDE, f"op class without a training coefficient: {', '.join(sorted(req.unseen_classes))}")
    if req.op_graph is None:
        return Tier(BLIND, "blind-supported (op-class coverage unchecked: no op graph)", ("op-class coverage",))
    frac = trained_flops_fraction(req.op_graph, ctx.trained_classes)
    if frac < MACS_TRAIN_FLOPS_FRACTION:
        return Tier(WIDE, f"only {100 * frac:.1f} % of static flops in trained op classes (< 99 %)")
    return Tier(BLIND, f"blind-supported ({100 * frac:.1f} % of flops in trained op classes)")


def llm_blind_support(model, quant, seq, cpu_mhz, ctx: Context, threads: int = 4, batch: int = 1) -> Tier:
    """P7-5 LLM support rule for a blind (no timing record) LLM request. Refuse for threads != 4, batch != 1 and a quant that is not a
    gated LM quant (`ctx.lm_quants`, or `lm.GATED_QUANTS` when that is empty). Blind-supported when also the clock is pinned in
    {1500, 2000, 2400}, the config's `model_type` is one of `ctx.lm_model_types`, its `linear_params` lie inside `ctx.lm_linear_range`
    and `seq` inside `ctx.lm_seq_range`; otherwise wide, with the failed condition as the reason. The quote path's `tier_of` LLM
    branch does not call this: a blind LLM stays refused there until a ruling enables it (P7-4)."""
    import lm                                        # lazy, as request_of does
    if threads != 4:
        return Tier(REFUSE, f"refuse rule threads: {threads} threads (trained at 4 only)")
    if batch != 1:
        return Tier(REFUSE, f"refuse rule batch: batch {batch} (trained at 1 only)")
    gated = ctx.lm_quants or frozenset(lm.GATED_QUANTS)
    if quant not in gated:
        return Tier(REFUSE, f"LM precision {quant} is not a gated LM quant ({', '.join(sorted(gated))})")
    cfg = lm.load_config(model)
    lin = float(lm.param_counts(cfg)["linear_params"])
    mhz = None if str(cpu_mhz) == "ondemand" else float(cpu_mhz)
    lo, hi = ctx.lm_linear_range
    slo, shi = ctx.lm_seq_range
    if mhz not in LM_CLOCKS:
        return Tier(WIDE, f"clock {cpu_mhz} is not a pinned LM training clock {sorted(LM_CLOCKS)}")
    if cfg.get("model_type") not in ctx.lm_model_types:
        return Tier(WIDE, f"model_type {cfg.get('model_type')} is not a training model type ({', '.join(sorted(ctx.lm_model_types)) or 'none'})")
    if not lo <= lin <= hi:
        return Tier(WIDE, f"linear_params {lin:.4g} outside the training range [{lo:.4g}, {hi:.4g}]")
    if not slo <= int(seq) <= shi:
        return Tier(WIDE, f"seq {seq} outside the training range [{slo}, {shi}]")
    return Tier(BLIND, "blind-supported LLM (model_type, linear_params, seq and clock inside the training set)")


# ------------------------------------------------------------------ gates (P7-6)

TIER_ALIASES = {"blind": BLIND, BLIND: BLIND, CALIBRATED: CALIBRATED}
N_MIN = 3                                           # rows a gate needs to be evaluable (P7-6); fewer is "not evaluable" = not met
NOT_EVALUABLE = "not evaluable"
HOLDOUT_SET = {"lockbox6": "lockbox6", "mission3": "lockbox6", "lmhold": "lmhold", "lmgen": "lmhold"}   # frame `holdout` -> the score set that wrote it
FLAG_GROUP = {"CORE": "core", "VIT": "vit", "LLM": "llm"}
_NEED = {"energy": ["ape"], "missions": ["covered", "half_width_rel"], "peaks": ["covered"]}


def _fail(gate: str, value: str) -> dict:
    return {"gate": gate, "passed": False, "value": value, "p7_2": {}}


def _p7_2(df) -> dict:
    """{status: rows} of the non-empty `p7_2_status` labels of the rows a gate used (Ruling 94: the statistic is as pre-registered; the label is added)."""
    if df is None or "p7_2_status" not in df.columns:
        return {}
    c = df["p7_2_status"]
    s = c.astype(object).where(c.notna(), "").astype(str)
    return {k: int(v) for k, v in s[s != ""].value_counts().items()}


def _label(p7: dict) -> str:
    return "" if not p7 else "; P7-2 status of the rows: " + ", ".join(f"{k} {v}" for k, v in sorted(p7.items()))


def _gate(name: str, df, kind: str, request: str, tier: str, group: str | None, m: float) -> dict:
    """One gate over the rows of `df` with role gated, `request`, `tier` (aliases normalized) and `group` (None: every group).
    The rows' `role`, `request` and `tier` columns are required (a frame without them is not evaluable, never pooled). `kind` is energy
    (max ape <= m_bound), missions (coverage >= 80 % and median half_width_rel <= M/3) or peaks (coverage >= 90 %)."""
    if df is None or not len(df):
        return _fail(name, f"{NOT_EVALUABLE}: no {kind} frame rows")
    need = ["role", "request", "tier"] + (["group"] if group else [])
    if (miss := [c for c in need if c not in df.columns]):
        return _fail(name, f"{NOT_EVALUABLE}: the {kind} frame has no {', '.join(miss)} column")
    sel = df[(df["role"] == "gated") & (df["request"] == request) & (df["tier"].map(lambda t: TIER_ALIASES.get(t, t)) == tier)]
    if group:
        sel = sel[sel["group"] == group]
    n = int(sel["id"].nunique()) if kind == "energy" and "id" in sel.columns else len(sel)
    if n == 0:
        return _fail(name, f"{NOT_EVALUABLE}: no gated {request} {tier} rows" + (f" of group {group}" if group else ""))
    if n < N_MIN:
        return _fail(name, f"{NOT_EVALUABLE}: {n} rows < N_MIN {N_MIN}")
    p7 = _p7_2(sel)
    bad = [c for c in _NEED[kind] if c not in sel.columns or sel[c].isna().any()]
    if bad:
        return {**_fail(name, f"NaN or missing in {', '.join(bad)} ({NOT_EVALUABLE} for those rows)"), "p7_2": p7}
    if kind == "energy":
        limit = m if tier == BLIND else m / 2
        w = float(sel["ape"].max())
        ok, value = w <= limit, f"worst {100 * w:.1f} % vs <= {100 * limit:.2f} % (n {n})"
    elif kind == "missions":
        cov, hw = float(sel["covered"].astype(bool).mean()), float(sel["half_width_rel"].median())
        ok = cov >= COVERAGE_BAND and hw <= m / 3
        value = f"coverage {100 * cov:.0f} % (>= 80 %), median half-width {100 * hw:.1f} % (<= {100 * m / 3:.1f} %) (n {n})"
    else:
        cov = float(sel["covered"].astype(bool).mean())
        ok, value = cov >= COVERAGE_PEAK, f"coverage {100 * cov:.0f} % (>= 90 %) (n {n})"
    return {"gate": name, "passed": bool(ok), "value": value + _label(p7), "p7_2": p7}


def _scored_holdouts(frames: dict):
    """The score sets present: `frames["scored"]` when given, else the sets of the `holdout` columns; None when neither says (no check)."""
    if frames.get("scored") is not None:
        return set(frames["scored"])
    got = {HOLDOUT_SET.get(h, h) for k in ("energy", "missions", "peaks") if frames.get(k) is not None and "holdout" in frames[k].columns
           for h in frames[k]["holdout"].dropna().unique()}
    return got or None


def split_flags(frames: dict, m: float = MARGIN, frozen_m: float | None = None,
                holdout_sets: tuple[str, str] = ("lockbox6", "lmhold")) -> dict:
    """{flag: {"ready", "gates": [{gate, passed, value, p7_2}], "note", "exploratory", "p7_2"}} for BATTERY_READY_CALIBRATED / _CORE / _VIT / _LLM,
    the table of P7-6 exactly. Frames (`energy`, `missions`, `peaks`, from `read_score_frames`) carry `role`, `request`, `tier` and, for the
    group flags, `group`; a frame without one of those columns makes every gate that needs it not evaluable (nothing is pooled). Rows with
    role exploratory, or tier wide / refuse, never enter a statistic. CALIBRATED: gated timed calibrated rows of every group (energy max
    ape <= M/2; missions coverage >= 80 % and median half_width_rel <= M/3; peaks coverage >= 90 %). CORE / VIT / LLM: gated spec
    blind-supported rows of that group (energy max ape <= M, the same band and peak gates). Fewer than N_MIN rows (configurations for energy,
    cells otherwise) is not evaluable, which is not met. A flag whose holdout is not in `frames["scored"]` prints "not evaluable:
    <holdout> not scored" (CALIBRATED needs lmhold only when `frames["llm_calibrated_enabled"]`, P4-c, which defaults to True).
    `m` other than `frozen_m` (default: `frames["frozen_m"]`, else MARGIN) marks the flag exploratory. Gates report the `p7_2_status` counts
    of their rows (Ruling 94)."""
    en, ms, pk = (frames.get(k) for k in ("energy", "missions", "peaks"))
    frozen_m = frozen_m if frozen_m is not None else frames.get("frozen_m", MARGIN)
    exploratory = abs(m - frozen_m) > 1e-12
    code_expl = bool(frames.get("exploratory"))             # scored with --allow-code-change: every flag is exploratory
    scored = _scored_holdouts(frames)
    llm_cal = frames.get("llm_calibrated_enabled", True)
    out = {}
    for name, (tier, request, group) in {"CALIBRATED": (CALIBRATED, "timed", None), **{k: (BLIND, "spec", g) for k, g in FLAG_GROUP.items()}}.items():
        need = {holdout_sets[1]} if name == "LLM" else {holdout_sets[0]} | ({holdout_sets[1]} if name == "CALIBRATED" and llm_cal else set())
        missing = sorted(need - scored) if scored is not None else []
        if missing:
            gates = [_fail(g, f"{NOT_EVALUABLE}: {', '.join(missing)} not scored") for g in ("G-cal" if name == "CALIBRATED" else "G-blind", "G-band", "G-peak")]
        else:
            gates = [_gate("G-cal" if tier == CALIBRATED else "G-blind", en, "energy", request, tier, group, m),
                     _gate("G-band", ms, "missions", request, tier, group, m), _gate("G-peak", pk, "peaks", request, tier, group, m)]
        p7: dict = {}
        for g in gates:
            for k, v in g["p7_2"].items():
                p7[k] = p7.get(k, 0) + v
        why = ([f"margin {m:g} is not the frozen M {frozen_m:g}"] if exploratory else []) + (
            ([("score_meta.json is missing (fail safe): not shown confirmatory" if "is missing" in str(frames.get("exploratory_label", ""))
               else "scored with --allow-code-change: the code changed since the freeze")] if code_expl else []))
        out[f"BATTERY_READY_{name}"] = {"ready": all(g["passed"] for g in gates), "gates": gates, "exploratory": bool(exploratory or code_expl), "p7_2": p7,
                                        "note": "exploratory: " + "; ".join(why) if why else ""}
    return out


def _frozen(d: Path) -> dict:
    """{frozen_m, llm_calibrated_enabled} of `d/frozen/rules.json` when it exists (the freeze's record), else {} (defaults: MARGIN, P4-c required)."""
    p = d / "frozen" / "rules.json"
    if not p.is_file():
        return {}
    r = json.loads(p.read_text())
    return {"frozen_m": float(r["margin"]), "llm_calibrated_enabled": bool(r["llm_calibrated_enabled"])}


def read_score_frames(out_dir=None, prefixes: tuple[str, ...] = ("lockbox6", "lmhold")):
    """The score frames of `out_dir` (default reports/r7): `lockbox6_{energy,missions,peaks}.csv` and `lmhold_*` concatenated into one frame each
    (a `holdout` column marks the rows), plus `scored` (the sets whose three files exist: a partial set counts as not scored) and the freeze's
    `frozen_m` / `llm_calibrated_enabled` when `frozen/rules.json` exists, and `exploratory` / `exploratory_label` from the `<set>_score_meta.json`
    sidecars `score` writes (True when any set was scored with --allow-code-change, or has no sidecar: fail safe). None when no set is scored (then `battery-ready` says so)."""
    d = Path(out_dir or OUT)
    scored, parts, expl, labels = set(), {k: [] for k in SCORE_FILES}, False, []
    for prefix in prefixes:
        names = {k: n.replace("lockbox6", prefix) for k, n in SCORE_FILES.items()}
        if all((d / n).is_file() for n in names.values()):
            scored.add(prefix)
            sidecar = d / f"{prefix}_score_meta.json"
            if not sidecar.is_file():                       # fail safe: no sidecar, no proof the score was confirmatory
                expl, labels = True, labels + [f"EXPLORATORY: {sidecar.name} is missing, so the {prefix} score cannot be shown confirmatory"]
            else:
                meta = json.loads(sidecar.read_text())
                if meta.get("exploratory"):
                    expl, labels = True, labels + [meta.get("label", "EXPLORATORY")]
            for k, n in names.items():
                parts[k].append(pd.read_csv(d / n))
    if not scored:
        return None
    out = {k: pd.concat(v, ignore_index=True) for k, v in parts.items()}
    return {**out, "scored": scored, "exploratory": expl, "exploratory_label": "; ".join(labels), **_frozen(d)}
