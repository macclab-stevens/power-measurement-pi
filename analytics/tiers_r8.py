"""R8 support tiers (P8-4): int8-static/dynamic split, P3-a/P3-a_cal/P3-b gating, and D3=B soak scope.

R7 treated all int8 variants under one `int8_enabled` flag; R8 separates calibrated int8 (`int8_cal_enabled`, P3-a_cal)
from blind int8 (`int8_blind_enabled`, P3-a), restricts `int8-static` to non-ViT families and `int8-dynamic` to ViT
families (`r7freeze.VIT_FAMILIES`), requires `(family, quant)` to appear in the R8 training table (`int8_families`), and
always refuses `fp16`. Delegating after those checks to `tiers.tier_of` preserves the ViT cap, calibrated, blind-supported,
and LLM precedence without duplicating R7 logic."""
from __future__ import annotations

import dataclasses

import r7freeze
import soak_r8
import tiers

R8_RULES_SCHEMA = "r8-rules-1"


@dataclasses.dataclass(frozen=True)
class R8Context(tiers.Context):
    """R8 tier context extending `tiers.Context` with P8-4 int8, soak, and trained `(family, quant)` rules."""

    int8_cal_enabled: bool = False
    int8_blind_enabled: bool = False
    int8_families: frozenset = frozenset()
    soak_enabled: bool = True


def tier_context_r8(ctx: tiers.Context, rules: dict, int8_families, timings=None) -> R8Context:
    """Build an `R8Context` from base `ctx`, P8-4 `rules` dict, trained `(family, quant)` pairs, and optional `timings`."""
    base = {f.name: getattr(ctx, f.name) for f in dataclasses.fields(tiers.Context)}
    base["timings"] = dict(ctx.timings) if timings is None else dict(timings)
    if "train_precisions" in rules:
        base["train_precisions"] = frozenset(rules["train_precisions"])
    if "capped_families" in rules:
        capped = frozenset(rules["capped_families"])
    elif "vit_supported" in rules:
        capped = frozenset() if rules["vit_supported"] else frozenset(r7freeze.VIT_FAMILIES)
    else:
        raise ValueError("tier_context_r8: rules must provide 'capped_families' or 'vit_supported'")
    base["capped_families"] = capped
    base["capped_reason"] = (ctx.capped_reason or r7freeze.VIT_CAP_REASON) if capped else ""
    return R8Context(
        **base,
        int8_cal_enabled=bool(rules.get("int8_cal_enabled", False)),
        int8_blind_enabled=bool(rules.get("int8_blind_enabled", False)),
        int8_families=frozenset((str(f), str(q)) for f, q in int8_families),
        soak_enabled=bool(rules.get("soak_enabled", True)),
    )


def tier_of_r8(req: tiers.Request, ctx: R8Context, timed: bool) -> tiers.Tier:
    """Apply P8-4 R8 tier rules in precedence order: LLM -> fp16 -> threads / batch -> int8 rules -> `tiers.tier_of`."""
    if req.llm:
        return tiers.tier_of(req, ctx)
    if tiers.precision_of_quant(req.quant) == "fp16":
        return tiers.Tier(tiers.REFUSE, "fp16 is refused in R8 (P8-4: fp16_enabled is false)")
    if req.threads != 4 or req.batch != 1:
        return tiers.tier_of(req, ctx)
    eff_ctx = ctx if timed else dataclasses.replace(ctx, timings={})
    if tiers.precision_of_quant(req.quant) == "int8":
        fam = tiers.family_of(req.model)
        if req.quant == "int8-static" and fam in r7freeze.VIT_FAMILIES:
            return tiers.Tier(tiers.REFUSE, f"int8-static is not supported for ViT-family {fam} (P8-4)")
        if req.quant == "int8-dynamic" and fam not in r7freeze.VIT_FAMILIES:
            return tiers.Tier(tiers.REFUSE, f"int8-dynamic is not supported for non-ViT family {fam} (P8-4)")
        # Controller ruling (fix round 1): a timed request without a matching timing record is treated as not timed.
        has_timing = timed and (req.model, int(req.imgsz), req.quant) in ctx.timings
        if has_timing and not ctx.int8_cal_enabled:
            return tiers.Tier(tiers.REFUSE, "calibrated int8 is disabled (P3-a_cal not met)")
        if not has_timing and not ctx.int8_blind_enabled:
            return tiers.Tier(tiers.REFUSE, "blind int8 is disabled (P3-a not met)")
        if (fam, req.quant) not in ctx.int8_families:
            return tiers.Tier(tiers.REFUSE, f"({fam}, {req.quant}) has no int8 training rows (P8-4)")
        return tiers.tier_of(req, dataclasses.replace(eff_ctx, train_precisions=ctx.train_precisions | {"int8"}))
    return tiers.tier_of(req, eff_ctx)


def mission_scope_tier(duration_s: float, ctx: R8Context) -> tiers.Tier | None:
    """Return a `WIDE` tier with the D3=B reason when soak is disabled and `duration_s` exceeds 1800 s, else None."""
    reason = soak_r8.scope_reason(duration_s, ctx.soak_enabled)
    return None if reason is None else tiers.Tier(tiers.WIDE, reason)
