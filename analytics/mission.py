"""Mission energy composer: the energy of an ordered list of phases (idle, model load, inference bursts, closed-loop
serving with gaps) from per-image predictions, a load-phase model and the measured idle power, validated by replaying
every measured R4 hooks-off cell as a small mission (idle, load, warm-up and forward frames, serve requests with gaps).

Interval rule. A model's per-image error is shared by every image of the mission that uses it (same model, same
configuration), so within one (model, imgsz) the phase deltas (point - low, high - point) of all its load and infer
phases are ADDED (fully correlated: the band of an infer phase scales with its number of images, never with its square
root). Different (model, imgsz) groups are independent of each other and of the idle group: their lower deltas combine in
quadrature, as do their upper deltas. All idle phases (and the idle time inside closed-loop gaps) share one idle power, so
the idle group's deltas are added before entering the quadrature. The infer phase's own band is its per-image band only
(e_lo, t_lo / e_hi, t_hi through deploy.predict); the idle time inside its gaps is charged to the idle group.

Assumptions. Per-image energy and latency are the caller's (held-out Mode A) predictions at the profile's clock; the
infer arithmetic is deploy.predict, not re-implemented; a soak factor ramps with each infer phase's own duration
(deploy.predict), a lower bound for a mission of several phases; with a fan other than `full` the Idle given is for that
fan and the offsets' idle_W is taken back out before deploy.predict adds it.
R7 `camera{duration_s, fps}` and `radio{duration_s, mode idle|tx, mbps}`: energy = measured phase power x duration, from the
table reports/r7/peripheral_power.csv (kind, fps | mode + mbps, cpu_mhz, P_W, lo_W, hi_W; an `idle` radio phase has mbps 0);
the match is exact on kind + fps (camera) or kind + mode + mbps (radio) + a pinned cpu_mhz, and a phase without a row (or a
missing table) is unsupported with the reason "no peripheral data". The band is the row's, deltas of phases on the same row
add (one measured power), different rows combine in quadrature. A camera row may carry startup_s and startup_J (absent: 0):
the phase energy is startup_J + P_W x max(0, duration_s - startup_s), the band applies to the steady part only and startup_J
is taken at face value. Other unsupported phase kinds (capture, ...)
are reported with E_J None and left out of the totals, so `complete` is False. Harness loss: the Monsoon trace includes the
rig's I2R loss, so board energy = E * (1 - share) with `harness_share` from the R4 table; this is a one-signed bias
(Monsoon >= board), not a +/- uncertainty, and the band is not widened for it.

R6 phase kinds (docs/review/2026-12-02-r6-plan.md): `idle`, `cold_start`, `swap`, `infer`. `cold_start` is the R5 load phase
(framework import plus construction, what the cells' load_weights and first:forward phases measure) and `load` stays accepted as
its alias. `swap` is a model reload inside a running process (src/mission_profile.py run-time kind `load`), modelled by a
LoadModel fitted on the in-process loads of the mission cells (`swap_rows`); its band joins its model's group like a cold start.
`IdleModel` replaces the constant idle power of an idle phase by P0 * [r + (1 - r) exp(-t / tau)] (a long idle cools below the
2 s baselines the idle table comes from); the idle time inside the gaps of an infer phase keeps the constant power.
`r6_replay` checks both on the spent mission cells (exploratory).

R7 `generate` (lm.py): `{"kind": "generate", "model", "quant" (fp32|int8-dynamic|bf16), "prompt_tokens", "new_tokens", "gap_s",
"requests"}` = R x (prefill + N decode steps) + R gaps at idle power from an `lm.LMModel` passed to `compose(lm=...)`;
`tokens_per_s` / `prefill_tokens_per_s` calibrate the time per token. Without an LM model it is unsupported ("no LM training data").

  uv run python cli.py mission-validate [--source r4|r5]    reports/r5/mission_validate{,_summary}.csv
  uv run python cli.py mission-replay                       reports/r6/mission_replay.csv (exploratory, spent data)
"""
import ast
import copy
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import data
import deploy
import derive
import mode_a
import r4
import tables

HERE = Path(__file__).parent
OUT = HERE / "reports" / "r5"
R6_OUT = HERE / "reports" / "r6"
RIGS = ("nov2026", "oct2026")
CPU_MHZ = (1500, 2000, 2400)
FAN_MODES = ("full", "auto", "off")
KNOWN_KINDS = ("idle", "cold_start", "swap", "load", "infer", "generate", "camera", "radio")
PERIPHERAL_KINDS = ("camera", "radio")
RADIO_MODES = ("idle", "tx")
PERIPHERAL_CSV = HERE / "reports" / "r7" / "peripheral_power.csv"
NO_PERIPHERAL_DATA = "no peripheral data"
FAN_FLAG = "peripheral power measured at fan full"
LOAD_KINDS = ("cold_start", "load")   # `load` is the R5 name of cold_start
MODEL_KINDS = ("cold_start", "load", "swap", "infer")
Z90 = 1.645
IQR_TO_SD = 1.349
HARNESS_ASSUMPTION = "harness loss is a one-signed bias (Monsoon >= board), not a +/- uncertainty"
DCDC_ASSUMPTION = "assumption: DC-DC efficiency {:.2f}"
USABLE_ASSUMPTION = "assumption: usable capacity {:.0f} %"
SYNC_LABELS = ("sync:start", "sync:end")
LOAD_LABELS = ("load_weights", "first:forward")
IDLE_LABELS = ("idle", "baseline_A", "baseline_B")
INFER_LABELS = ("warmup", "forward", "serve")
BYTES_PER_PARAM = {"fp32": 4.0, "fp16": 2.0, "int8": 1.0}
QUANTS = tuple(BYTES_PER_PARAM)   # the phase `quant` field (R7); absent means fp32
GENERATE_QUANTS = ("fp32", "int8-dynamic", "bf16")   # the LM's own quant (lm.LM_QUANTS), distinct from the image QUANTS above
NO_LM_DATA = "no LM training data"
LM_BAND_IN_SAMPLE = "LM band is in-sample (not validated)"
LM_CALIBRATED_BAND = "calibrated generate: the band is the blind model's band, unchanged"
FP16_FLAG = ("fp16 speed on the Pi 5 CPU is model-dependent (resnet18 ran 1.6x faster, vit_b_16 about 200x slower than fp32); "
             "fp16 is not quoted until fp16 power data exists (Phase 3)")


def phase_key(ph: dict) -> tuple:
    """Key of a phase's per-image / load prediction: (model, imgsz) for fp32 (as R5/R6 keyed them), (model, imgsz, quant)
    otherwise, so one mission can hold the same model at two precisions."""
    q = ph.get("quant") or "fp32"
    return (ph.get("model"), int(ph["imgsz"])) + (() if q == "fp32" else (q,))


def feature_key(r) -> tuple:
    """(model, imgsz) of a feature row at fp32, else (model, imgsz, precision): the key of `phase_key`. Lives here so `tiers` and
    `lockbox4` share it without `tiers` importing `lockbox4` (which imports `tiers`); `lockbox4.row_key` is an alias."""
    return (r.base_model, int(r.imgsz)) + (() if r.precision == "fp32" else (r.precision,))


@dataclass(frozen=True)
class PerImage:
    """Per-image prediction of one (model, imgsz) at the profile's clock, with its 90 % band (energy mJ, latency ms)."""
    e_mJ: float
    e_lo_mJ: float
    e_hi_mJ: float
    t_ms: float
    t_lo_ms: float
    t_hi_ms: float
    flagged: bool = False
    novelty: float = 0.0
    tier: str = "blind"   # `blind` (static features only) or `calibrated` (measured Pi latency x predicted power, R7)


@dataclass(frozen=True)
class LoadPred:
    """Weight-load phase (load_weights plus first forward): energy with its 90 % band, and duration."""
    E_J: float
    lo_J: float
    hi_J: float
    t_s: float


@dataclass(frozen=True)
class Idle:
    """Idle power (W) with its 90 % band for the profile's (rig, cpu_key, fan_mode)."""
    P_W: float
    lo_W: float
    hi_W: float


# ------------------------------------------------------------------ profile

def cpu_key_of(cpu_mhz) -> str:
    """`ondemand`, else str(int(cpu_mhz)) (deploy.cpu_key semantics)."""
    return "ondemand" if str(cpu_mhz) == "ondemand" else str(int(float(cpu_mhz)))


def _num(ph: dict, key: str, i: int, default=None, positive: bool = False) -> float:
    v = ph.get(key, default)
    if v is None:
        raise ValueError(f"phase {i} ({ph.get('kind')}): missing {key}")
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"phase {i} ({ph.get('kind')}): {key} must be a number, got {v!r}") from None
    if not math.isfinite(x) or x < 0 or (positive and x <= 0):
        raise ValueError(f"phase {i} ({ph.get('kind')}): {key} must be {'positive' if positive else 'non-negative'}, got {v!r}")
    return x


def validate_profile(p: dict) -> None:
    """Raise ValueError with a clear message for a missing or unknown rig / cpu_mhz / fan_mode, empty phases, negative
    durations or counts, or an infer phase without n_images. Phase kinds outside KNOWN_KINDS pass (they are reported as
    unsupported by `compose`)."""
    if not isinstance(p, dict):
        raise ValueError("profile must be a dict")
    if p.get("rig") not in RIGS:
        raise ValueError(f"rig must be one of {RIGS}, got {p.get('rig')!r}")
    c = p.get("cpu_mhz")
    try:
        ok = str(c) == "ondemand" or int(float(c)) in CPU_MHZ
    except (TypeError, ValueError):
        ok = False
    if not ok:
        raise ValueError(f"cpu_mhz must be one of {CPU_MHZ} or 'ondemand', got {c!r}")
    if p.get("fan_mode") not in FAN_MODES:
        raise ValueError(f"fan_mode must be one of {FAN_MODES}, got {p.get('fan_mode')!r}")
    ph = p.get("phases")
    if not isinstance(ph, list) or not ph:
        raise ValueError("profile has no phases")
    for i, x in enumerate(ph):
        if not isinstance(x, dict) or "kind" not in x:
            raise ValueError(f"phase {i}: needs a kind")
        k = x["kind"]
        if k == "idle":
            _num(x, "duration_s", i)
        elif k in MODEL_KINDS:
            if not x.get("model") or x.get("imgsz") is None:
                raise ValueError(f"phase {i} ({k}): needs model and imgsz")
            if x.get("quant") not in (None,) + QUANTS:
                raise ValueError(f"phase {i} ({k}): quant must be one of {QUANTS}, got {x.get('quant')!r}")
            if k == "infer":
                if x.get("n_images") is None:
                    raise ValueError(f"phase {i} (infer): needs n_images")
                _num(x, "n_images", i)
                _num(x, "gap_s", i, 0.0)
                _num(x, "overhead_s", i, 0.0)
                _num(x, "batch", i, 1, positive=True)
        elif k == "generate":
            if not x.get("model"):
                raise ValueError(f"phase {i} (generate): needs model")
            if x.get("quant") not in (None,) + GENERATE_QUANTS:
                raise ValueError(f"phase {i} (generate): quant must be one of {GENERATE_QUANTS}, got {x.get('quant')!r}")
            _num(x, "prompt_tokens", i, positive=True)
            _num(x, "new_tokens", i, positive=True)
            _num(x, "requests", i, 1, positive=True)
            _num(x, "gap_s", i, 0.0)
            for key in ("tokens_per_s", "prefill_tokens_per_s"):
                if x.get(key) is not None:
                    _num(x, key, i, positive=True)
        elif k in PERIPHERAL_KINDS:
            _num(x, "duration_s", i)
            if k == "camera":
                _num(x, "fps", i, positive=True)
            else:
                if x.get("mode") not in RADIO_MODES:
                    raise ValueError(f"phase {i} (radio): mode must be one of {RADIO_MODES}, got {x.get('mode')!r}")
                if x["mode"] == "tx":
                    _num(x, "mbps", i, positive=True)
        elif x.get("duration_s") is not None:
            _num(x, "duration_s", i)


# ------------------------------------------------------------------ composer

def _idle_df(profile: dict, idle: Idle, offsets: dict | None) -> pd.DataFrame:
    """One-row idle table for deploy.predict (fan `full` row); the fan's idle offset is taken back out so predict adds it
    back and reproduces `idle.P_W`."""
    p = float(idle.P_W)
    fan = profile["fan_mode"]
    if fan != "full" and offsets and fan in offsets:
        p -= float(offsets[fan]["idle_W"])
    half = (idle.hi_W - idle.lo_W) / (2 * Z90) * IQR_TO_SD
    return pd.DataFrame([{"rig": profile["rig"], "cpu_key": cpu_key_of(profile["cpu_mhz"]), "fan_mode": "full",
                          "P_idle_W": p, "n": 1, "iqr_W": half * 2}])


def _infer(profile, ph, pi: PerImage, tab, offsets, soak) -> tuple[dict, float, float]:
    """(deploy.predict result at the point estimate, lower and upper delta in J)."""
    scen = {"cpu_key": cpu_key_of(profile["cpu_mhz"]), "fan_mode": profile["fan_mode"], "rig": profile["rig"],
            "n_images": float(ph["n_images"]), "gap_s": float(ph.get("gap_s", 0.0) or 0.0),
            "batch": float(ph.get("batch", 1) or 1), "overhead_s": float(ph.get("overhead_s", 0.0) or 0.0)}
    pt = deploy.predict(scen, pi.e_mJ, pi.t_ms, tab, offsets, soak)
    lo = deploy.predict(scen, pi.e_lo_mJ, pi.t_lo_ms, tab, offsets, soak)["E_J"]
    hi = deploy.predict(scen, pi.e_hi_mJ, pi.t_hi_ms, tab, offsets, soak)["E_J"]
    return pt, max(0.0, pt["E_J"] - lo), max(0.0, hi - pt["E_J"])


# R7: a mission past the soak ramp composed without a soak factor (the mission-predict path) is flagged, not silently
# predicted at the short-cell rate (docs/battery-ready.md: longer missions are "extrapolated and flagged")
SOAK_NOT_MODELLED = f"longer than {deploy.SOAK_RAMP_S / 60:.0f} min: soak (thermal drift) not modelled"


def _generate(profile: dict, ph: dict, lm_model) -> tuple[float, float, float, float, str, float, list, tuple]:
    """(busy E_J, lower delta J, upper delta J, busy duration_s, tier, gap_s in total, flags, (prefill_P_W, decode_P_W)) of a `generate` phase (R7): R requests
    of a prefill over `prompt_tokens` and `new_tokens` decode steps, each followed by a gap of gap_s; `compose` charges the
    gaps at idle power and adds their band to the idle group, as for an infer phase.

    Blind: per-token time, power and energy from `lm_model.predict` (lm.LMModel): prefill at context prompt_tokens, decode at
    the mean context of the generation (lm.decode_context). Calibrated: measured `tokens_per_s` (decode) and optionally
    `prefill_tokens_per_s` replace the predicted time per token, keeping the predicted power (energy = power / rate)."""
    import lm
    P, N = int(ph["prompt_tokens"]), int(ph["new_tokens"])
    R = int(ph.get("requests", 1) or 1)
    if str(profile["cpu_mhz"]) == "ondemand":
        raise ValueError("a generate phase needs a pinned cpu_mhz (the LM model is fitted at pinned clocks)")
    name, q, mhz = lm.bare_name(ph["model"]), ph.get("quant") or "fp32", float(profile["cpu_mhz"])
    band = getattr(lm_model, "band_", None)
    if band is None:
        raise ValueError("the LM model has no band (set_band / calibrate_band / fit): a generate phase needs its +/- fraction")
    flags = []
    if getattr(lm_model, "band_source_", "in-sample") != "lomo":
        flags.append(LM_BAND_IN_SAMPLE)
    seen = getattr(lm_model, "seen_", None)
    if seen is not None and (name, q) not in seen:
        flags.append(f"LM {name} {q} not in training data: predicted from its config")
    pre = lm_model.predict(name, q, P, mhz)
    dec = lm_model.predict(name, q, lm.decode_context(P, N), mhz)
    t_pre, e_pre = pre["prefill_ms_per_token"], pre["prefill_mJ_per_token"]
    t_dec, e_dec = dec["decode_ms_per_token"], dec["decode_mJ_per_token"]
    tier = "blind"
    if ph.get("prefill_tokens_per_s"):
        t_pre = 1000.0 / float(ph["prefill_tokens_per_s"])
        e_pre = t_pre * pre["prefill_P_W"]
        tier = "calibrated"
    if ph.get("tokens_per_s"):
        t_dec = 1000.0 / float(ph["tokens_per_s"])
        e_dec = t_dec * dec["decode_P_W"]
        tier = "calibrated"
    busy_s = R * (P * t_pre + N * t_dec) / 1000.0
    e_busy = R * (P * e_pre + N * e_dec) / 1000.0
    if tier == "calibrated":
        flags.append(LM_CALIBRATED_BAND)
    band = float(band)
    return e_busy, band * e_busy, band * e_busy, busy_s, tier, R * float(ph.get("gap_s", 0.0) or 0.0), flags, (float(pre["prefill_P_W"]), float(dec["decode_P_W"]))


def load_peripheral(path=None) -> pd.DataFrame | None:
    """The phase-power table (PERIPHERAL_CSV unless `path`); None when the file does not exist (it is produced from measured
    cells later), which `compose` treats as no matching row."""
    path = PERIPHERAL_CSV if path is None else path
    return pd.read_csv(path) if os.path.exists(path) else None


def peripheral_row(table: pd.DataFrame | None, ph: dict, cpu_mhz):
    """The row of `table` for a camera / radio phase (kind + fps | kind + mode + mbps, + cpu_mhz), or None. The clock must be
    pinned; numbers match to 1e-9 relative."""
    need = {"camera": ("fps",), "radio": ("mode", "mbps")}.get(ph["kind"], ())
    if table is None or len(table) == 0 or str(cpu_mhz) == "ondemand" or any(
            c not in table.columns for c in ("kind", "cpu_mhz", "P_W", "lo_W", "hi_W") + need):
        return None
    t = table[table["kind"] == ph["kind"]]
    m = np.isclose(pd.to_numeric(t["cpu_mhz"], errors="coerce"), float(cpu_mhz))
    if ph["kind"] == "camera":
        m &= np.isclose(pd.to_numeric(t["fps"], errors="coerce"), float(ph["fps"]))
    else:
        mode = ph["mode"]
        mbps = float(ph.get("mbps") or 0.0) if mode == "tx" else 0.0
        m &= (t["mode"] == mode).to_numpy() & np.isclose(pd.to_numeric(t["mbps"], errors="coerce").fillna(0.0), mbps)
    t = t[m]
    return t.iloc[0] if len(t) else None


def _reproducible(prow) -> bool:
    """False only when the peripheral row says so (Phase 5: the repeat range exceeded 3 %); a table without the column is trusted."""
    v = prow.get("reproducible")
    return True if v is None or (not isinstance(v, str) and pd.isna(v)) else str(v).strip().lower() not in ("false", "0", "no")


def compose(profile: dict, per_image: dict, loads: dict, idle: Idle, offsets: dict | None = None,
            soak: float | None = None, swaps: dict | None = None, idle_model: "IdleModel | None" = None,
            lm=None, peripheral: pd.DataFrame | None = None, refuse: dict | None = None,
            wifi_idle_W: float | None = None, wifi_associated: bool = False) -> dict:
    """Energy of the mission `profile` (see the module docstring for the interval rule).

    per_image {(model, imgsz): PerImage}, loads {(model, imgsz): LoadPred} for `cold_start` (and `load`) phases and swaps
    {(model, imgsz): LoadPred} for `swap` phases (a swap's deltas join its model's group). With `idle_model` an `idle` phase
    is its decay energy at the idle power `idle.P_W` and its band joins the idle group; without it the constant-power
    behaviour of R5. `lm` (an lm.LMModel, R7) makes `generate` phases supported (R requests x (prefill over the prompt + N decode
    steps) + R gaps at idle power, see `_generate`); without it a generate phase is unsupported with reason "no LM training
    data". `peripheral` (the peripheral_power.csv table; default: that file, read once if a camera / radio phase is present)
    prices camera and radio phases. Returns E_J, lo_J, hi_J, Wh, duration_s, complete, flags and phases ({i, kind, model,
    E_J, lo_J, hi_J, duration_s, share_pct}); an unsupported phase has E_J None and is left out of the totals. `refuse`
    ({phase index: reason}, Ruling 34: `tiers.refused_phases`) marks those phases refused (not priced, `complete` False, the reason
    in the phase record and the flags); their predictions need not be in `per_image` / `loads` / `swaps`. Camera and radio rows are
    measured at fan full: a mission at another fan mode prices them unchanged and says so in a flag. `wifi_idle_W` is the idle the
    Wi-Fi flag's delta is taken against, `peripheral.wifi_assoc_delta_W`'s definition (the R6 frozen idle, nov2026, fan full): the
    caller passes it (NaN: not available, as on the R5 bundle). None: `idle.P_W` at fan full, and no delta at another fan mode,
    where `idle.P_W` carries the fan offset. `wifi_associated` (R7 composer, P7-5; the R6 paths never pass it): a profile with a radio
    phase is priced with Wi-Fi associated for the whole mission, i.e. `wifi_assoc_delta_W` x the priced non-radio seconds is added
    to the idle group with the radio-idle row's band (lo_W / hi_W minus the idle power) and replaces the "priced with Wi-Fi off"
    flag; no delta (no radio-idle row at the clock, no fan-full idle) leaves the term out and the flag as without it; no radio phase,
    no term and no Wi-Fi flag. With the term added the result also has `wifi_assoc_J` (its energy, which is in `E_J` but in no phase
    record, so the phase shares sum to less than 100 %: `lockbox4.explain` footnotes it)."""
    validate_profile(profile)
    tab = _idle_df(profile, idle, offsets)
    groups: dict = {}                     # group key -> [sum of lower deltas, sum of upper deltas]

    def add(key, dlo, dhi):
        g = groups.setdefault(key, [0.0, 0.0])
        g[0] += dlo
        g[1] += dhi

    if peripheral is None and any(x["kind"] in PERIPHERAL_KINDS for x in profile["phases"]):
        peripheral = load_peripheral()
    phases, flags, total, dur_total, complete, wifi_J = [], [], 0.0, 0.0, True, None
    for i, ph in enumerate(profile["phases"]):
        k = ph["kind"]
        row = {"i": i, "kind": k, "model": ph.get("model")}
        key = phase_key(ph) if ph.get("imgsz") is not None else None
        if refuse and i in refuse:
            complete = False
            flags.append(f"refused phase {i} ({k} {ph.get('model')}): {refuse[i]}")
            phases.append({**row, "E_J": None, "lo_J": None, "hi_J": None, "duration_s": ph.get("duration_s"),
                           "share_pct": None, "reason": refuse[i]})
            continue
        if ph.get("quant") == "fp16" and k in MODEL_KINDS and FP16_FLAG not in flags:
            flags.append(FP16_FLAG)
        if k == "idle":
            d = float(ph["duration_s"])
            if idle_model is not None:
                e, lo_, hi_ = idle_model.predict(idle.P_W, d, cpu_key_of(profile["cpu_mhz"]))
                dlo, dhi = max(0.0, e - lo_), max(0.0, hi_ - e)
            else:
                e = idle.P_W * d
                dlo, dhi = max(0.0, (idle.P_W - idle.lo_W) * d), max(0.0, (idle.hi_W - idle.P_W) * d)
            add(("idle",), dlo, dhi)
        elif k in LOAD_KINDS or k == "swap":
            table, what = (swaps, "swap") if k == "swap" else (loads, "load")
            if not table or key not in table:
                raise ValueError(f"phase {i}: no {what} prediction for {key}")
            lp = table[key]
            e, d = lp.E_J, lp.t_s
            dlo, dhi = max(0.0, lp.E_J - lp.lo_J), max(0.0, lp.hi_J - lp.E_J)
            add(key, dlo, dhi)
        elif k == "infer":
            if key not in per_image:
                raise ValueError(f"phase {i}: no per-image prediction for {key}")
            pi = per_image[key]
            pt, dlo, dhi = _infer(profile, ph, pi, tab, offsets, soak)
            e, d = pt["E_J"], pt["busy_s"] + pt["idle_s"]
            add(key, dlo, dhi)
            if pt["idle_s"] > 0:          # idle time inside the gaps shares the idle power
                add(("idle",), pt["idle_s"] * max(0.0, idle.P_W - idle.lo_W), pt["idle_s"] * max(0.0, idle.hi_W - idle.P_W))
            if pi.flagged and f"novelty-flagged model {ph['model']}" not in flags:
                flags.append(f"novelty-flagged model {ph['model']}")
        elif k == "generate" and lm is not None:
            eb, dlo, dhi, busy_s, tier, gap_s, gflags, pw = _generate(profile, ph, lm)
            flags += [f for f in gflags if f not in flags]
            q = ph.get("quant") or "fp32"
            add(("lm", ph["model"], q), dlo, dhi)
            e, d = eb + idle.P_W * gap_s, busy_s + gap_s
            row.update(prefill_P_W=pw[0], decode_P_W=pw[1])      # the phase's busy powers: mission_peaks sizes the peak from them
            if gap_s > 0:
                add(("idle",), gap_s * max(0.0, idle.P_W - idle.lo_W), gap_s * max(0.0, idle.hi_W - idle.P_W))
            row["tier"] = tier
        elif k in PERIPHERAL_KINDS and (prow := peripheral_row(peripheral, ph, profile["cpu_mhz"])) is not None:
            d = float(ph["duration_s"])
            su_s, su_J = (float(prow.get(c) if pd.notna(prow.get(c)) else 0.0) for c in ("startup_s", "startup_J"))
            steady = max(0.0, d - su_s)      # camera warm-up (startup_s, startup_J) is charged as measured; P_W x the rest
            e = su_J + float(prow["P_W"]) * steady
            row["P_W"] = float(prow["P_W"])                      # mission_peaks: the peak of the phase is this power x r(kind)
            dlo = max(0.0, float(prow["P_W"] - prow["lo_W"])) * steady
            dhi = max(0.0, float(prow["hi_W"] - prow["P_W"])) * steady
            add(("peripheral",) + tuple(str(prow.get(c)) for c in ("kind", "fps", "mode", "mbps")), dlo, dhi)
            if profile["fan_mode"] != "full" and (f := f"{FAN_FLAG} (priced unchanged at fan {profile['fan_mode']})") not in flags:
                flags.append(f)
            if not _reproducible(prow) and (f := f"{k} power not reproducible within 3 % across repeats (Phase 5): band "
                                           f"\u00b1{100.0 * (float(prow['hi_W']) / float(prow['P_W']) - 1.0):.1f} %") not in flags:
                flags.append(f)
        else:
            complete = False
            reason = NO_LM_DATA if k == "generate" else NO_PERIPHERAL_DATA if k in PERIPHERAL_KINDS else None
            flags.append(f"unsupported phase kind {k}" + (f": {reason}" if reason else ""))
            phases.append({**row, "E_J": None, "lo_J": None, "hi_J": None, "duration_s": ph.get("duration_s"),
                           "share_pct": None, **({"reason": reason} if reason else {})})
            continue
        total += e
        dur_total += d
        phases.append({**row, "E_J": e, "lo_J": e - dlo, "hi_J": e + dhi, "duration_s": d})
    if peripheral is not None and any(x["kind"] == "radio" for x in profile["phases"]):
        import peripheral as _periph               # lazy, as in `peripheral.py` (which imports `mission` lazily too)
        base = idle.P_W if wifi_idle_W is None and profile["fan_mode"] == "full" else wifi_idle_W
        if base is None or not np.isfinite(base):
            flags.append(f"Wi-Fi association delta not computed at fan {profile['fan_mode']}: it is defined against the R6 fan-full idle")
        elif (delta := _periph.wifi_assoc_delta_W(peripheral, profile["cpu_mhz"], base)) is not None:   # the one definition (Ruling S3)
            non_radio = sum(p["duration_s"] for p in phases if p["kind"] != "radio" and p["E_J"] is not None)
            if non_radio > 0:                      # M1: with no priced non-radio time there is nothing under-quoted
                if wifi_associated:                # S4 (P7-5): Wi-Fi stays associated for the whole mission: add the measured delta
                    ridle = peripheral_row(peripheral, {"kind": "radio", "mode": "idle"}, profile["cpu_mhz"])
                    total += delta * non_radio
                    wifi_J = delta * non_radio     # not a phase record: `wifi_assoc_J` lets `explain` say why the shares sum below 100 %
                    add(("idle",), max(0.0, float(ridle["P_W"] - ridle["lo_W"])) * non_radio,
                        max(0.0, float(ridle["hi_W"] - ridle["P_W"])) * non_radio)
                    flags.append(f"Wi-Fi associated for the whole mission: +{delta:.2f} W x {non_radio:.0f} s added (P7-5)")
                else:
                    flags.append(f"non-radio phases priced with Wi-Fi off: if Wi-Fi stays associated add about {delta:.2f} W x {non_radio:.0f} s")
    for p in phases:
        p["share_pct"] = 100.0 * p["E_J"] / total if p["E_J"] is not None and total > 0 else (None if p["E_J"] is None else 0.0)
    lo = total - math.sqrt(sum(g[0] ** 2 for g in groups.values()))
    hi = total + math.sqrt(sum(g[1] ** 2 for g in groups.values()))
    if dur_total > deploy.SOAK_RAMP_S:
        flags.append("soak extrapolated" if soak is not None and np.isfinite(soak) else SOAK_NOT_MODELLED)
    return {"E_J": total, "lo_J": lo, "hi_J": hi, "Wh": total / 3600.0, "duration_s": dur_total,
            "complete": complete, "flags": flags, "phases": phases, **({} if wifi_J is None else {"wifi_assoc_J": wifi_J})}


# ------------------------------------------------------------------ run-time profiles (src/mission_profile.py format)

FLOP_COUNT = HERE.parent / "tools" / "flop_count.py"


def run_model_keys() -> dict:
    """{torchvision name: analytics base-model name}: the KEYS dict of tools/flop_count.py, read without importing it (the
    module imports torch). One source for the short names of the lockbox, v5 and mission models."""
    for node in ast.parse(FLOP_COUNT.read_text()).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "KEYS" for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError(f"no KEYS dict in {FLOP_COUNT}")


def short_model(run_model: str) -> str:
    """Analytics base-model name of a run.py `--model` string: `yolo11n.pt` -> `yolo11n`, `torchvision:<name>` -> KEYS[name] (the name itself when KEYS lacks it)."""
    if run_model.startswith("torchvision:"):
        name = run_model.split(":", 1)[1]
        keys = run_model_keys()
        return keys.get(name, name)   # a torchvision model missing from KEYS keeps its own name (as flop_count.py does)
    return run_model.removesuffix(".pt")


def expand_repeats(phases: list) -> list:
    """The phase list with every `repeat{times, phases}` item (nesting allowed) replaced by its phases, `times` times, in
    execution order (copies; the order src/mission_profile.py `expand` uses)."""
    out = []
    for ph in phases:
        if ph.get("kind") == "repeat":
            for _ in range(int(ph["times"])):
                out += expand_repeats(ph["phases"])
        else:
            out.append(copy.deepcopy(ph))
    return out


def expand_profile(src_profile: dict, cpu_mhz, fan_mode: str, rig: str, load_kind: str = "load", quant: str | None = None) -> dict:
    """Analytics profile of a run-time profile (host/missions/P*.json, src/mission_profile.py): repeats expanded, model strings
    mapped to analytics names, an infer phase given the imgsz of its model's latest load phase. Phase `i` is the index in
    the expanded list and `label` = `mission:<i>:<kind>` of the run-time kind, the marker run.py writes into the trace for that
    phase. The run-time `load` (a model reloaded inside the running process) becomes the analytics kind `load_kind`: `load`
    (the R5 default, an alias of `cold_start`), `cold_start` or, as R6 does, `swap`. `quant` (R7, the cell's `--quant`): given, every
    `generate` phase gets it as its `quant` (a run-time generate phase has none; `model` keeps its `hf-config:` string, which
    `lm.bare_name` strips); None leaves generate phases as they were (fp32 downstream)."""
    if load_kind not in LOAD_KINDS + ("swap",):
        raise ValueError(f"load_kind must be one of {LOAD_KINDS + ('swap',)}, got {load_kind!r}")
    gen_quant = quant                  # `quant` below is the per-model precision of the latest load
    items, imgsz, quant = expand_repeats(src_profile["phases"]), {}, {}
    for i, it in enumerate(items):
        it["i"], it["label"] = i, f"mission:{i}:{it['kind']}"
        if it["kind"] == "generate" and gen_quant is not None:
            it["quant"] = gen_quant
        if it["kind"] in ("load", "infer"):
            raw = it["model"]
            if it["kind"] == "load":
                imgsz[raw] = int(it["imgsz"])
                quant[raw] = it.get("quant") or "fp32"
            elif raw not in imgsz:
                raise ValueError(f"phase {i}: infer of {raw!r} before any load phase of it")
            if quant[raw] != "fp32":      # an infer runs the precision of its model's latest load (R7); fp32 phases carry no field
                it.setdefault("quant", quant[raw])
            it["run_model"], it["model"], it["imgsz"] = raw, short_model(raw), imgsz[raw]
            if it["kind"] == "load":
                it["kind"] = load_kind
    return {"name": src_profile.get("name"), "rig": rig, "cpu_mhz": cpu_mhz, "fan_mode": fan_mode, "phases": items}


def as_analytics_profile(profile: dict, cpu_mhz=None, fan_mode: str = "full", rig: str = "nov2026",
                         load_kind: str = "swap", quant: str | None = None) -> dict:
    """`profile` itself when it is in the analytics format (it names a rig or a clock), else the `expand_profile` of a
    run-time profile (host/missions/*.json) at `cpu_mhz`, `fan_mode` and `rig`. Its in-process loads become `load_kind`,
    `swap` by default, as R6 reads the holdout missions. `quant` (R7) is the LM quant of the run-time profile's generate phases
    (`expand_profile`). A run-time profile without `cpu_mhz` is a ValueError."""
    if "rig" in profile or "cpu_mhz" in profile:
        return profile
    if cpu_mhz is None:
        raise ValueError("a run-time profile (host/missions format: no rig or clock) needs the clock: pass --cpu-mhz")
    return expand_profile(profile, cpu_mhz, fan_mode, rig, load_kind, quant)


# ------------------------------------------------------------------ board label and battery

def harness_share(rig: str, table=None) -> float:
    """Median over the R4 table rows of `rig` of 1 - mean_P_board_W / mean_P_W: the share of the Monsoon power that is
    harness loss (one-signed bias, see the module docstring). `table` is a path or frame (default the R4 table)."""
    t = pd.read_csv(r4.TABLE if table is None else table) if not isinstance(table, pd.DataFrame) else table
    t = t[t["rig"] == rig]
    if t.empty:
        raise ValueError(f"no R4 table rows for rig {rig!r}")
    return float((1.0 - t["mean_P_board_W"] / t["mean_P_W"]).median())


def board(E_J: float, share: float) -> float:
    """Board energy = Monsoon energy * (1 - harness share)."""
    return E_J * (1.0 - share)


CONV_EFF_SENSITIVITY = (0.80, 0.90, 0.95)
UNIT_ASSUMPTION = "for this Pi 5 unit; converter efficiency and usable fraction are assumptions"
SUPPLY_V = 5.1                      # Pi 5 supply voltage: peak current is reported here (Ruling 6)


def required_Wh(hi_board_J: float, margin: float, conv_eff: float, usable: float) -> float:
    """Battery capacity that covers the board upper band with a safety margin: hi / 3600 * (1 + margin) / (conv_eff * usable)."""
    return hi_board_J / 3600.0 * (1.0 + margin) / (conv_eff * usable)


def battery(E_board_J: float, battery_Wh: float | None = None, mAh: float | None = None, volts: float | None = None,
            conv_eff: float = 0.90, usable: float = 0.80, hi_board_J: float | None = None, margin: float = 0.25) -> dict:
    """Energy drawn from the battery for a board energy: E_board / conv_eff, against usable * capacity. Capacity is
    `battery_Wh` or `mAh` * `volts` / 1000 (exactly one form, else ValueError). Returns battery_J, battery_Wh (drawn),
    usable_Wh, fraction_of_usable, missions_per_charge, required_Wh (the board upper band `hi_board_J`, else E_board_J, with
    the safety `margin` through the converter and the usable fraction), a `sensitivity` of required_Wh to the converter
    efficiency (CONV_EFF_SENSITIVITY) and the assumptions."""
    by_mah = mAh is not None or volts is not None
    if (battery_Wh is not None) == by_mah:
        raise ValueError("give the capacity as battery_Wh, or as mAh and volts (exactly one form)")
    if by_mah:
        if mAh is None or volts is None:
            raise ValueError("mAh and volts go together")
        battery_Wh = mAh * volts / 1000.0
    drawn_J = E_board_J / conv_eff
    hi_J = E_board_J if hi_board_J is None else hi_board_J
    usable_Wh = battery_Wh * usable
    frac = drawn_J / 3600.0 / usable_Wh
    return {"battery_J": drawn_J, "battery_Wh": drawn_J / 3600.0, "usable_Wh": usable_Wh, "fraction_of_usable": frac,
            "missions_per_charge": 1.0 / frac if frac > 0 else float("inf"),
            "hi_board_J": hi_J, "margin": margin, "required_Wh": required_Wh(hi_J, margin, conv_eff, usable),
            "sensitivity": [{"conv_eff": e, "required_Wh": required_Wh(hi_J, margin, e, usable)} for e in CONV_EFF_SENSITIVITY],
            "assumptions": [DCDC_ASSUMPTION.format(conv_eff), USABLE_ASSUMPTION.format(100 * usable), UNIT_ASSUMPTION]}


PEAK_KIND = {"idle": "idle", "infer": "infer", "load": "infer", "cold_start": "infer", "swap": "infer"}
PEAK_KIND_R7 = {"camera": "camera", "radio": "radio", "generate": "generate"}   # priced from the phase's own power (R7 Phase 7)


def mission_peaks(res: dict, model: pd.DataFrame | None) -> dict | None:
    """Peak power and current of every phase of a composed mission `res` (lockbox4.predict_mission) from a peak model
    (peaks.peak_model), None without one. A phase's mean power is E_J / duration_s; for an infer phase, and for a load /
    swap / cold_start phase (see below), the busy power e_mJ / t_ms of the model's per-image prediction (the phase mean
    is diluted by the gaps, or includes the load). Per phase: mean_W, p99_W (mean x r_p99_10ms), peak_W (mean x
    r_max_1ms), peak_A_5V1 = peak_W / 5.1 V, the ratio family and `via`. A load phase ends with the first forward, its
    highest-power part, and its composed mean includes that forward while a load ratio is relative to the load_weights
    mean, so it reports the same model's infer peak (`via` = infer, Ruling 16); the `load` rows of the model are not used.
    R7: a `generate` phase takes max(prefill_P_W x r(prefill), decode_P_W x r(decode)) with the `llm` family (the powers are in the
    phase record `compose` writes; `via` is the winning part) and a camera / radio phase its peripheral row's `P_W` x r(kind)
    (family `peripheral`). A phase without a usable per-image entry (missing, t_ms <= 0) or ratio row or power, a kind outside
    PEAK_KIND / PEAK_KIND_R7 or an unpriced phase is skipped and listed in `excluded` ({i, kind, reason}; `explain` prints "peak excludes phases ..."). Monsoon-side values: they
    include the harness, which is conservative for sizing."""
    if model is None:
        return None
    import peaks
    prof = res["profile"]["phases"]
    out, excluded = [], []        # excluded: the phases the peak could not cover (Ruling 36), each with its reason

    def skip(p, why):
        excluded.append({"i": p["i"], "kind": p["kind"], "reason": why})
    def num(v):
        return float(v) if v is not None and np.isfinite(float(v)) and float(v) > 0 else None
    for p in res["phases"]:
        kind = PEAK_KIND.get(p["kind"])
        if kind is None and p["kind"] not in PEAK_KIND_R7:
            skip(p, f"no peak model for kind {p['kind']}")
            continue
        if p.get("E_J") is None:
            skip(p, "not priced" if kind is not None else f"no peak model for kind {p['kind']}")    # R6 wording for the R7 kinds
            continue
        if kind is None:               # R7 camera / radio / generate: the peak of the phase's own power
            if p["kind"] == "generate":
                cand = [(k, num(p.get(f"{k}_P_W"))) for k in ("prefill", "decode")]
                why = "no LM power"
            else:
                cand, why = [(p["kind"], num(p.get("P_W")))], "no peripheral power"
            ok = [(k, w, r) for k, w in cand if w is not None and (r := peaks.peak_ratios(model, p.get("model"), k)) is not None]
            if not ok:
                skip(p, why if all(w is None for _, w in cand) else f"no peak model for kind {p['kind']}")
                continue
            k, w, r = max(ok, key=lambda x: x[1] * x[2]["r_max_1ms"])
            p99 = max(w2 * r2["r_p99_10ms"] for _, w2, r2 in ok)       # a generate phase's p99 is the larger of its two parts
            out.append({"i": p["i"], "kind": p["kind"], "model": p.get("model"), "mean_W": w, "p99_W": p99,
                        "peak_W": w * r["r_max_1ms"], "peak_A_5V1": w * r["r_max_1ms"] / SUPPLY_V, "family": r["family"], "via": k})
            continue
        if kind == "infer":
            pi = res["per_image"].get(phase_key(prof[p["i"]]))
            if pi is None or not pi.t_ms > 0:
                skip(p, "no per-image prediction")
                continue
            mean = pi.e_mJ / pi.t_ms
        else:
            mean = p["E_J"] / p["duration_s"] if p["duration_s"] else float("nan")
        r = peaks.peak_ratios(model, p.get("model"), kind)
        if r is None or not np.isfinite(mean):
            skip(p, f"no peak ratio for {p.get('model') or 'idle'} {kind}" if r is None else "no mean power")
            continue
        out.append({"i": p["i"], "kind": p["kind"], "model": p.get("model"), "mean_W": mean, "p99_W": mean * r["r_p99_10ms"],
                    "peak_W": mean * r["r_max_1ms"], "peak_A_5V1": mean * r["r_max_1ms"] / SUPPLY_V, "family": r["family"],
                    "via": kind})
    if not out:
        return None
    top = max(out, key=lambda p: p["peak_W"])
    return {"phases": out, "peak_W": top["peak_W"], "p99_W": max(p["p99_W"] for p in out), "peak_A_5V1": top["peak_A_5V1"],
            "peak_phase": top["i"], "excluded": excluded}


# ------------------------------------------------------------------ truth from the trace

def cell_phase_energy(cell) -> pd.DataFrame:
    """phase, E_J, dur_s per trace phase label (NaN labels dropped): E = sum P_W * dt, dt = median diff of t_s."""
    tr = data.read_trace(cell, ["t_s", "P_W", "phase"])
    dt = float(np.median(np.diff(tr["t_s"].to_numpy(float))))
    g = tr.dropna(subset=["phase"]).groupby("phase", sort=True)["P_W"].agg(["sum", "size"])
    return pd.DataFrame({"phase": g.index.astype(str), "E_J": g["sum"].to_numpy(float) * dt,
                         "dur_s": g["size"].to_numpy(float) * dt}).reset_index(drop=True)


def _truth(pe: pd.DataFrame) -> pd.DataFrame:
    return pe[~pe["phase"].isin(SYNC_LABELS) & (pe["phase"].str.strip() != "")]


def mission_truth_J(cell, pe: pd.DataFrame | None = None) -> float:
    """Measured mission energy: every phase label except the harness artifacts sync:start / sync:end and NaN / empty labels."""
    return float(_truth(cell_phase_energy(cell) if pe is None else pe)["E_J"].sum())


# ------------------------------------------------------------------ load-phase model

LOAD_FEATURES = ["log_weight_bytes", "is_ultralytics", "cpu_ghz"]
LOAD_TARGETS = {"E": "E_load_J", "t": "t_load_s"}


def log_weight_bytes(params: float, precision: str) -> float:
    return float(np.log(float(params) * BYTES_PER_PARAM.get(precision, 4.0)))


def _x(log_wb, ultra, ghz) -> np.ndarray:
    return np.column_stack([np.ones(len(np.atleast_1d(log_wb))), np.atleast_1d(log_wb).astype(float),
                            np.atleast_1d(ultra).astype(float), np.atleast_1d(ghz).astype(float)])


def _rows_x(rows: pd.DataFrame) -> np.ndarray:
    return _x(rows["log_weight_bytes"], rows["is_ultralytics"], rows["cpu_ghz"])


def _ols(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(X, y, rcond=None)[0]


class LoadModel:
    """Load-phase energy and duration from weight bytes, family and clock: OLS of log E_load_J and log t_load_s on
    LOAD_FEATURES. The 90 % interval is a per-base-model conformal half-width (log scale, each model weighted equally,
    mode_a.conformal_halfwidth) of the leave-one-model-out residuals; NaN with fewer than three base models.
    `fit(rows)` needs columns base_model, imgsz, params, precision, cpu_mhz, E_load_J, t_load_s."""

    def __init__(self, coef: dict, q: dict, params: dict):
        self.coef, self.q, self.params = coef, q, params

    @staticmethod
    def _prep(rows: pd.DataFrame) -> pd.DataFrame:
        r = rows.reset_index(drop=True).copy()
        r["log_weight_bytes"] = [log_weight_bytes(p, pr) for p, pr in zip(r["params"], r["precision"])]
        r["is_ultralytics"] = r["base_model"].astype(str).str.startswith("yolo").astype(float)
        r["cpu_ghz"] = r["cpu_mhz"].astype(float) / 1000.0
        return r

    @classmethod
    def _coef(cls, r: pd.DataFrame) -> dict:
        X = _rows_x(r)
        return {k: _ols(X, np.log(r[c].to_numpy(float))) for k, c in LOAD_TARGETS.items()}

    @classmethod
    def fit(cls, rows: pd.DataFrame) -> "LoadModel":
        r = cls._prep(rows)
        coef = cls._coef(r)
        models = r["base_model"].astype(str).to_numpy()
        res = {k: np.full(len(r), np.nan) for k in LOAD_TARGETS}
        uniq = sorted(set(models))
        if len(uniq) >= 3:
            for m in uniq:
                te = models == m
                c = cls._coef(r[~te])
                for k, col in LOAD_TARGETS.items():
                    res[k][te] = np.log(r.loc[te, col].to_numpy(float)) - _rows_x(r[te]) @ c[k]
        w = 1.0 / pd.Series(models).map(pd.Series(models).value_counts()).to_numpy(float)   # each model sums to 1
        q = {k: (mode_a.conformal_halfwidth(res[k], w, alpha=0.1, n_folds=len(uniq)) if len(uniq) >= 3 else float("nan"))
             for k in LOAD_TARGETS}
        params = {(str(b), int(s)): float(p) for b, s, p in zip(r["base_model"], r["imgsz"], r["params"])}
        return cls(coef, q, params)

    def predict(self, base_model: str, imgsz: int, precision: str, cpu_mhz, params: float | None = None,
                weight_bytes: float | None = None) -> LoadPred:
        """LoadPred at the clock (`ondemand` is read at 2400 MHz). `params` overrides the fitted-model lookup (a model
        the fit never saw). `weight_bytes` (R7) overrides params x BYTES_PER_PARAM[precision], e.g. the int8 weight bytes
        of a model only partly quantized."""
        if params is None:
            if (str(base_model), int(imgsz)) not in self.params:
                raise KeyError(f"no parameter count for {(base_model, imgsz)}; pass params=")
            params = self.params[(str(base_model), int(imgsz))]
        mhz = deploy.ONDEMAND_MHZ if str(cpu_mhz) == "ondemand" else float(cpu_mhz)
        lwb = log_weight_bytes(params, precision) if weight_bytes is None else float(np.log(float(weight_bytes)))
        x = _x([lwb], [float(str(base_model).startswith("yolo"))], [mhz / 1000.0])
        e = float(np.exp(x @ self.coef["E"])[0])
        t = float(np.exp(x @ self.coef["t"])[0])
        qe = self.q["E"]
        return LoadPred(E_J=e, lo_J=e * math.exp(-qe), hi_J=e * math.exp(qe), t_s=t)

    @classmethod
    def lomo(cls, rows: pd.DataFrame) -> pd.DataFrame:
        """Held-out prediction per row (model refit, and its conformal band, without the row's base model): rows plus
        E_pred_J, lo_J, hi_J, t_pred_s."""
        r = rows.reset_index(drop=True)
        out = []
        for m in sorted(r["base_model"].astype(str).unique()):
            te = r["base_model"].astype(str) == m
            mdl = cls.fit(r[~te])
            for i, x in r[te].iterrows():
                p = mdl.predict(x["base_model"], x["imgsz"], x["precision"], x["cpu_mhz"], params=x["params"])
                out.append({"idx": i, "E_pred_J": p.E_J, "lo_J": p.lo_J, "hi_J": p.hi_J, "t_pred_s": p.t_s})
        o = pd.DataFrame(out).set_index("idx").sort_index()
        return pd.concat([r, o], axis=1)


def load_rows(cells: pd.DataFrame, pe_by_cell: dict, params_by_cell: dict) -> pd.DataFrame:
    """LoadModel training rows, one per cell: E_load_J and t_load_s are the load_weights plus first:forward trace phases."""
    rows = []
    for c in cells.itertuples():
        pe = pe_by_cell[c.cell_id].set_index("phase")
        ph = [x for x in LOAD_LABELS if x in pe.index]
        if "load_weights" not in ph:
            continue
        rows.append({"cell_id": c.cell_id, "base_model": c.base_model, "imgsz": int(c.imgsz), "precision": c.precision,
                     "cpu_mhz": int(c.cpu_mhz), "params": params_by_cell[c.cell_id],
                     "E_load_J": float(pe.loc[ph, "E_J"].sum()), "t_load_s": float(pe.loc[ph, "dur_s"].sum())})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ swap model and idle decay (R6)

MISSION_LABEL = "mission:"
TRAIN_MISSION_SOURCES = ("mission", "v6")   # R5 missions (spent, now training) and the v6 training missions
SWAP_DROP_FIRST_USE = True     # R6 ruling: a first-use swap also imports its framework (a one-time event, not a swap), so it is not swap training data
IDLE_MIN_S = 5.0                            # shortest idle phase the decay is fitted on
IDLE_TAU_RANGE = (1.0, 300.0)               # s
_IDLE_LABEL = re.compile(r"^mission:\d+:idle$")


def mission_profile_of(cell, cpu_mhz, fan_mode: str, rig: str, load_kind: str = "swap") -> dict:
    """Analytics profile (`expand_profile`) of the run-time profile a mission cell recorded in run_meta.json."""
    meta = data.read_meta(cell)
    prof = (meta.get("mission") or {}).get("profile")
    if not prof:
        raise ValueError(f"cell {cell} has no mission profile in run_meta.json")
    return expand_profile(prof, cpu_mhz, fan_mode, rig, load_kind)


def table_params(table: pd.DataFrame | None = None) -> dict:
    """{(base_model, imgsz): params} of a Mode A table (default the R6 table reports/r6/mode_a_configs_r6.csv)."""
    if table is None:
        import r6
        table = pd.read_csv(r6.TABLE)
    t = table.drop_duplicates(["base_model", "imgsz"])
    return {(str(b), int(s)): float(p) for b, s, p in zip(t["base_model"], t["imgsz"], t["params"])}


def swap_rows(cells: pd.DataFrame, params: dict | None = None) -> pd.DataFrame:
    """LoadModel training rows of the in-process model swaps: one row per trace phase `mission:<i>:load` of every mission cell
    (`cells`: catalogue rows with cell_id, path, cpu_mhz, fan_mode, rig). E_load_J and t_load_s are that phase's trace energy
    and duration, the model and its imgsz come from the profile recorded in the cell (`short_model` names), precision is fp32,
    params from `params` {(base_model, imgsz): params} (default `table_params()`; ValueError for a model without one).
    Columns of `load_rows` plus profile, label and `first_use`: the swap is the first load of its framework (torchvision or
    ultralytics) in the process, whose first import the cold start did not pay (the cell's own model is the cold start's), so it
    carries a one-time import cost (T1's first torchvision swap: about 8 J against 2 J for the same model after a torchvision
    cold start)."""
    params = table_params() if params is None else params
    rows = []
    for c in cells.itertuples():
        prof = mission_profile_of(c.path, c.cpu_mhz, c.fan_mode, c.rig, "swap")
        pe = cell_phase_energy(c.path).set_index("phase")
        fw = lambda m: "torchvision" if str(m).startswith("torchvision:") else "ultralytics"   # noqa: E731
        used = {fw(data.read_meta(c.path).get("model"))}
        for ph in prof["phases"]:
            first = ph["kind"] == "swap" and fw(ph["run_model"]) not in used
            if ph["kind"] == "swap":
                used.add(fw(ph["run_model"]))
            if ph["kind"] != "swap" or ph["label"] not in pe.index:
                continue
            k = (ph["model"], int(ph["imgsz"]))
            if k not in params:
                raise ValueError(f"no parameter count for swapped model {k} (cell {c.cell_id})")
            rows.append({"cell_id": c.cell_id, "base_model": ph["model"], "imgsz": k[1], "precision": "fp32",
                         "cpu_mhz": int(c.cpu_mhz), "params": params[k], "E_load_J": float(pe.loc[ph["label"], "E_J"]),
                         "t_load_s": float(pe.loc[ph["label"], "dur_s"]), "profile": prof["name"], "label": ph["label"],
                         "first_use": bool(first)})
    return pd.DataFrame(rows, columns=["cell_id", "base_model", "imgsz", "precision", "cpu_mhz", "params", "E_load_J",
                                       "t_load_s", "profile", "label", "first_use"])


def swap_training(rows: pd.DataFrame, drop_first_use: bool | None = None) -> pd.DataFrame:
    """The `swap_rows` the swap model is fitted on: all of them, or without the first-use swaps when `drop_first_use` (default
    SWAP_DROP_FIRST_USE)."""
    return rows[~rows["first_use"]] if (SWAP_DROP_FIRST_USE if drop_first_use is None else drop_first_use) else rows


def _decay(t, r, tau):
    return r + (1.0 - r) * np.exp(-np.asarray(t, float) / tau)


def _fit_decay(t, y, w) -> tuple:
    """(r, tau) minimising sum w (y - [r + (1 - r) exp(-t / tau)])^2: a grid over tau in IDLE_TAU_RANGE with r in closed form
    (clipped to [0, 2]), polished with scipy.optimize.curve_fit inside the same bounds."""
    t, y, w = (np.asarray(a, float) for a in (t, y, w))

    def sse(r, tau):
        return float((w * (y - _decay(t, r, tau)) ** 2).sum())
    best = None
    for tau in np.geomspace(*IDLE_TAU_RANGE, 150):
        e = np.exp(-t / tau)
        u = 1.0 - e
        den = float((w * u * u).sum())
        r = float(np.clip((w * u * (y - e)).sum() / den, 0.0, 2.0)) if den > 0 else 1.0
        s = sse(r, tau)
        if best is None or s < best[0]:
            best = (s, r, float(tau))
    _, r, tau = best
    try:
        from scipy.optimize import curve_fit
        p, _ = curve_fit(_decay, t, y, p0=(r, tau), sigma=1.0 / np.sqrt(w), bounds=([0.0, IDLE_TAU_RANGE[0]], [2.0, IDLE_TAU_RANGE[1]]))
        if sse(*p) <= best[0]:
            r, tau = float(p[0]), float(p[1])
    except (ImportError, RuntimeError, ValueError):
        pass
    return r, tau


def idle_rows(cells: pd.DataFrame, idle: pd.DataFrame, min_s: float = IDLE_MIN_S) -> pd.DataFrame:
    """IdleModel training rows: per second of every idle phase `mission:<i>:idle` of at least `min_s` of the mission cells
    (`cells` as for `swap_rows`; `idle` the idle table with rig, cpu_key, fan_mode, P_idle_W). One row per one-second bin of the
    trace (the last bin may be shorter): cell_id, profile, label, cpu_key, t_s (centre of the bin, seconds since the phase
    started), w_s (bin length), P_W (mean power in the bin) and P0_W (the idle table's power of the cell's rig, clock and fan)."""
    out = []
    for c in cells.itertuples():
        ck = cpu_key_of(c.cpu_mhz)
        m = idle[(idle["rig"] == c.rig) & (idle["cpu_key"].astype(str) == ck) & (idle["fan_mode"] == c.fan_mode)]
        if m.empty:
            raise ValueError(f"no idle-table row for (rig, cpu_key, fan_mode) = ({c.rig!r}, {ck!r}, {c.fan_mode!r}) (cell {c.cell_id})")
        p0 = float(m["P_idle_W"].iloc[0])
        name = (data.read_meta(c.path).get("mission") or {}).get("name")
        tr = data.read_trace(c.path, ["t_s", "P_W", "phase"])
        t_all = tr["t_s"].to_numpy(float)
        dt = float(np.median(np.diff(t_all)))
        lab = tr["phase"].astype(object)
        for label in sorted({x for x in lab.dropna().unique() if _IDLE_LABEL.match(str(x))}):
            g = tr[lab == label]
            n = len(g)
            if n * dt < min_s:
                continue
            k = np.floor(np.arange(n) * dt + 1e-6).astype(int)     # the tolerance keeps float steps like 100 * 0.01 in their bin
            cnt = np.bincount(k).astype(float)
            mean = np.bincount(k, weights=g["P_W"].to_numpy(float)) / cnt
            w = cnt * dt
            centre = np.arange(len(cnt)) + w / 2.0
            out.append(pd.DataFrame({"cell_id": c.cell_id, "profile": name, "label": label, "cpu_key": ck, "t_s": centre,
                                     "w_s": w, "P_W": mean, "P0_W": p0}))
    cols = ["cell_id", "profile", "label", "cpu_key", "t_s", "w_s", "P_W", "P0_W"]
    return pd.concat(out, ignore_index=True)[cols] if out else pd.DataFrame(columns=cols)


class IdleModel:
    """Idle power that decays after inference: P(t) = P0 [r + (1 - r) exp(-t / tau)], t seconds since the idle phase started,
    P0 the idle-table power. The energy of an idle of duration d is P0 [r d + (1 - r) tau (1 - exp(-d / tau))]. (r, tau) is
    fitted per cpu_key (a cpu_key with fewer than MIN_PHASES phases takes the pooled fit, as does a clock never fitted); the
    90 % band is the per-cell-weighted conformal half-width `q` (log scale, `mode_a.conformal_halfwidth`) of
    log(E_truth / E_pred) over the training idle phases (their in-sample predictions: two parameters per clock)."""

    MIN_PHASES = 3

    def __init__(self, params: dict, pooled: tuple, q: float, n_phases: dict):
        self.params, self.pooled, self.q, self.n_phases = params, pooled, float(q), n_phases

    @classmethod
    def fit(cls, phases: pd.DataFrame) -> "IdleModel":
        """`phases`: `idle_rows` output (cell_id, label, cpu_key, t_s, w_s, P_W, P0_W)."""
        d = phases.copy()
        d["y"] = d["P_W"].astype(float) / d["P0_W"].astype(float)
        d["cpu_key"] = d["cpu_key"].astype(str)
        ph = d.groupby(["cell_id", "label"], sort=True).agg(cpu_key=("cpu_key", "first"), P0=("P0_W", "first"),
                                                            dur=("w_s", "sum")).reset_index()
        ph["E"] = d.assign(e=d["P_W"] * d["w_s"]).groupby(["cell_id", "label"], sort=True)["e"].sum().to_numpy()
        n_ph = ph.groupby("cpu_key").size().to_dict()
        pooled = _fit_decay(d["t_s"], d["y"], d["w_s"])
        params = {ck: _fit_decay(g["t_s"], g["y"], g["w_s"]) for ck, g in d.groupby("cpu_key") if n_ph[ck] >= cls.MIN_PHASES}
        mdl = cls(params, pooled, float("nan"), n_ph)
        pred = np.array([mdl.predict(p0, du, ck)[0] for p0, du, ck in zip(ph["P0"], ph["dur"], ph["cpu_key"])])
        res = np.log(ph["E"].to_numpy(float) / pred)
        w = 1.0 / ph["cell_id"].map(ph["cell_id"].value_counts()).to_numpy(float)   # each cell sums to 1
        mdl.q = mode_a.conformal_halfwidth(res, w, alpha=0.1, n_folds=ph["cell_id"].nunique())
        return mdl

    def params_for(self, cpu_key) -> tuple:
        return self.params.get(str(cpu_key), self.pooled)

    def energy_per_W(self, d: float, cpu_key) -> float:
        """Energy of an idle of `d` seconds per watt of P0."""
        r, tau = self.params_for(cpu_key)
        return r * d + (1.0 - r) * tau * (1.0 - math.exp(-d / tau))

    def predict(self, P0: float, d: float, cpu_key) -> tuple:
        """(E_J, lo_J, hi_J) of an idle of `d` seconds at idle-table power `P0` (W) and clock `cpu_key`."""
        e = float(P0) * self.energy_per_W(float(d), cpu_key)
        return e, e * math.exp(-self.q), e * math.exp(self.q)

    def describe(self) -> dict:
        """JSON-able parameters: per cpu_key and pooled (r, tau), phase counts and q."""
        return {"per_cpu_key": {k: {"r": v[0], "tau_s": v[1], "n_phases": int(self.n_phases.get(k, 0))} for k, v in sorted(self.params.items())},
                "pooled": {"r": self.pooled[0], "tau_s": self.pooled[1], "n_phases": int(sum(self.n_phases.values()))},
                "q_log": self.q}


# ------------------------------------------------------------------ replay of the spent missions (exploratory)

REPLAY_LABEL = ("EXPLORATORY: spent data (R5 missions P1-P3, v6 training missions T1); swap and idle models refitted "
                "leave-one-profile-out; infer phases take their measured energy")


def _kind_energy(prof: dict, pe: pd.DataFrame) -> pd.DataFrame:
    """Per mission phase: i, label, kind, model, imgsz, duration_s (profile), truth_J (trace) of one cell."""
    pe = pe.set_index("phase")
    rows = [{"i": ph["i"], "label": ph["label"], "kind": ph["kind"], "model": ph.get("model"), "imgsz": ph.get("imgsz"),
             "duration_s": ph.get("duration_s"), "truth_J": float(pe.loc[ph["label"], "E_J"]) if ph["label"] in pe.index else np.nan}
            for ph in prof["phases"]]
    return pd.DataFrame(rows)


def r6_replay(out_dir=None, cat: pd.DataFrame | None = None, der: pd.DataFrame | None = None, sources=TRAIN_MISSION_SOURCES,
              idle: pd.DataFrame | None = None, params: dict | None = None, cold: "LoadModel | None" = None) -> pd.DataFrame:
    """Leave-one-profile-out replay of the swap and idle models on the spent mission cells (`sources`, alignment pass): the
    profile's own cells are left out of both fits, then every swap and idle phase of the profile is predicted and compared with
    its trace energy; infer phases take their measured energy, so only the two new models are tested. The same is done with R5's
    composition (cold-start load model at every `load`, constant idle power). `cat`, `der`, `idle` (training idle table),
    `params` and `cold` (R5 cold-start model) default to the real data; all five are arguments so a test can run it on synthetic
    cells. One row per cell and scope (swap, idle, swap+idle, mission) and model set (r6, r5): truth_J, pred_J, ape, err_pct;
    written to `out_dir`/mission_replay.csv (default reports/r6) with the EXPLORATORY label in every row."""
    import lockbox5
    if cat is None:
        cat = data.catalogue()
    mc = lockbox5.mission_cells(cat, sources)
    if mc.empty:
        raise FileNotFoundError(f"no aligned mission cells in sources {sources} under {data.settings.data_root()}")
    if idle is None or cold is None:
        der = derive.derive_all(cat, cache=True) if der is None else der
    if idle is None:
        import r6
        idle = lockbox5.train_idle_table(cat, der, r6._qc_primary(cat, der))
    if cold is None:
        cold = lockbox5.cold_start_model(cat, der)
    params = table_params() if params is None else params
    sw, ir = swap_rows(mc, params), idle_rows(mc, idle)
    profs = {c.cell_id: mission_profile_of(c.path, c.cpu_mhz, c.fan_mode, c.rig, "swap") for c in mc.itertuples()}
    rows = []
    for g in sorted({p["name"] for p in profs.values()}):
        swm = LoadModel.fit(swap_training(sw[sw["profile"] != g]))
        idm = IdleModel.fit(ir[ir["profile"] != g])
        for c in mc[[profs[i]["name"] == g for i in mc["cell_id"]]].itertuples():
            prof, ck = profs[c.cell_id], cpu_key_of(c.cpu_mhz)
            p0 = float(idle[(idle["rig"] == c.rig) & (idle["cpu_key"].astype(str) == ck) & (idle["fan_mode"] == c.fan_mode)]["P_idle_W"].iloc[0])
            ph = _kind_energy(prof, cell_phase_energy(c.path))
            ph = ph[ph["label"].str.startswith(MISSION_LABEL) & np.isfinite(ph["truth_J"])]
            preds = {"r6": [], "r5": []}
            for p in ph.itertuples():
                if p.kind == "infer":
                    a = b = p.truth_J
                elif p.kind == "idle":
                    a, b = idm.predict(p0, p.duration_s, ck)[0], p0 * p.duration_s
                else:
                    k = (p.model, int(p.imgsz))
                    a = swm.predict(k[0], k[1], "fp32", c.cpu_mhz, params=params[k]).E_J
                    b = cold.predict(k[0], k[1], "fp32", c.cpu_mhz, params=params[k]).E_J
                preds["r6"].append(a)
                preds["r5"].append(b)
            ph = ph.assign(r6=preds["r6"], r5=preds["r5"])
            for scope, sel in (("swap", ph["kind"] == "swap"), ("idle", ph["kind"] == "idle"),
                               ("swap+idle", ph["kind"].isin(["swap", "idle"])), ("mission", ph["kind"].notna())):
                s = ph[sel]
                if s.empty:
                    continue
                for mset in ("r6", "r5"):
                    t, p_ = float(s["truth_J"].sum()), float(s[mset].sum())
                    rows.append({"profile": g, "cell_id": c.cell_id, "cpu_mhz": int(c.cpu_mhz), "scope": scope, "model_set": mset,
                                 "truth_J": t, "pred_J": p_, "ape": abs(p_ - t) / t, "err_pct": 100 * (p_ / t - 1),
                                 "status": REPLAY_LABEL})
    v = pd.DataFrame(rows)
    out = Path(out_dir) if out_dir else R6_OUT
    out.mkdir(parents=True, exist_ok=True)
    v.to_csv(out / "mission_replay.csv", index=False)
    return v


def replay_summary(v: pd.DataFrame) -> pd.DataFrame:
    """Per profile, scope and model set: cells, median APE, and the signed error of the summed energy (percent)."""
    g = v.groupby(["profile", "scope", "model_set"], sort=True)
    return pd.DataFrame({"n": g.size(), "median_ape_pct": 100 * g["ape"].median(),
                         "total_err_pct": 100 * (g["pred_J"].sum() / g["truth_J"].sum() - 1)}).reset_index()


# ------------------------------------------------------------------ validation by replay

def auto_preds(source: str = "r4") -> pd.DataFrame:
    """Held-out S-LOMO AUTO predictions per configuration (index config_key) as PerImage columns e_mJ, e_lo_mJ, e_hi_mJ,
    t_ms, t_lo_ms, t_hi_ms, flagged, novelty: the latest `mode-a-r4` (source r4) or `mode-a-r5` (source r5) runs of the
    monsoon label; mean over a configuration's AUTO rows, conformal 90 % band. FileNotFoundError if a run is missing."""
    if source == "r4":
        runs = r4.latest_runs("mode-a-r4")
    elif source == "r5":
        import r5
        runs = r5.latest_runs("mode-a-r5")
    else:
        raise ValueError(f"source must be r4 or r5, got {source!r}")
    got = {}
    for tgt in ("energy_mJ", "latency_ms"):
        p = runs.get(("monsoon", "S-LOMO", tgt))
        if p is None:
            raise FileNotFoundError(f"no {source} S-LOMO Mode A run for target {tgt} (monsoon) of the current table in "
                                    f"runs.jsonl; run `uv run python {source}.py mode-a --split S-LOMO`")
        d = pd.read_parquet(p)
        d = d[d["candidate"] == "AUTO"]
        g = d.groupby("config_key")[["y_pred", "lo90_cf", "hi90_cf", "lo90", "hi90", "novelty"]].mean()
        g["flagged"] = d.groupby("config_key")["flagged"].max().astype(bool)
        lo = g["lo90_cf"].where(g["lo90_cf"].notna(), g["lo90"]).where(lambda s: s.notna(), g["y_pred"])
        hi = g["hi90_cf"].where(g["hi90_cf"].notna(), g["hi90"]).where(lambda s: s.notna(), g["y_pred"])
        got[tgt] = g.assign(lo=lo, hi=hi)
    e, t = got["energy_mJ"], got["latency_ms"]
    out = pd.DataFrame({"e_mJ": e["y_pred"], "e_lo_mJ": e["lo"], "e_hi_mJ": e["hi"]}).join(
        pd.DataFrame({"t_ms": t["y_pred"], "t_lo_ms": t["lo"], "t_hi_ms": t["hi"]}), how="inner")
    out["flagged"] = e["flagged"] | t["flagged"].reindex(out.index).fillna(False)
    out["novelty"] = e["novelty"]
    out.attrs["source"] = source
    return out


def _share(d: dict, total: float) -> dict:
    return {k: (v / total if total > 0 else float("nan")) for k, v in d.items()}


def _summary(v: pd.DataFrame, source: str, skipped: int) -> pd.DataFrame:
    def mdape(x):
        return float(x.median())
    s = {"source": source, "n": len(v), "skipped": skipped, "mdape": mdape(v["ape"]), "maxape": float(v["ape"].max()),
         "model_balanced_mdape": float(v.groupby("base_model")["ape"].median().median()),
         "coverage90": float(v["inside"].mean()), "naive_mdape": mdape(v["naive_ape"]),
         "naive_model_balanced_mdape": float(v.groupby("base_model")["naive_ape"].median().median())}
    return pd.DataFrame([s])


def mission_validate(source: str = "r4", out_dir=None, cat: pd.DataFrame | None = None,
                     der: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Replay every QC-primary hooks-off image cell of the R4 table as a mission and compare the composed energy with the
    measured trace energy (`mission_truth_J`). Phases: idle (trace idle + baseline_A + baseline_B), load, one infer of
    (warmup_passes + frames_done) * batch images, and when serve_requests > 0 an infer of serve_requests * batch images
    with the cell's serve gap. Per-image predictions are the held-out S-LOMO AUTO ones of `source`; the load phase is the
    LoadModel with the cell's base model left out; idle is deploy.idle_table without the cell, band P +/- 1.645 iqr / 1.349.
    The naive baseline is n_images * e only (load and idle ignored). Writes mission_validate.csv and
    mission_validate_summary.csv to `out_dir` (default reports/r5). Returns (per-cell frame, summary frame)."""
    cat = data.catalogue() if cat is None else cat
    der = derive.derive_all(cat, cache=True) if der is None else der
    pred = auto_preds(source)
    ok = r4._qc_primary(cat, der)
    cells = r4.deploy_cells(cat)
    cells = cells[cells["cell_id"].isin(ok)].reset_index(drop=True)
    qcf = pd.DataFrame({"cell_id": sorted(ok), "primary": True})
    tab = pd.read_csv(r4.TABLE).drop_duplicates("config_key").set_index("config_key")
    keys = [tables.config_key(r) for _, r in cells.iterrows()]
    pe = {c: cell_phase_energy(p) for c, p in zip(cells["cell_id"], cells["path"])}
    params = {c: float(tab.loc[k, "params"]) if k in tab.index else float("nan") for c, k in zip(cells["cell_id"], keys)}
    lr = load_rows(cells, pe, params)
    lr = lr[np.isfinite(lr["params"])].reset_index(drop=True)
    lomo = LoadModel.lomo(lr).set_index("cell_id")
    rows, skipped = [], 0
    for (_, c), k in zip(cells.iterrows(), keys):
        cid = c["cell_id"]
        if k not in pred.index or cid not in lomo.index:
            skipped += 1
            continue
        m = data.read_meta(c["path"])
        batch = int(c["batch"])
        fwd = (m.get("frames_done") or {}).get("forward")
        if fwd is None:
            skipped += 1
            continue
        t = pe[cid].set_index("phase")
        dur = lambda labels: float(t["dur_s"].reindex(labels).fillna(0).sum())      # noqa: E731
        en = lambda labels: float(t["E_J"].reindex(labels).fillna(0).sum())         # noqa: E731
        try:
            it = deploy.idle_table(cat, der, qcf, exclude_cell=cid)
            ir = it[(it["rig"] == c["rig"]) & (it["cpu_key"] == deploy.cpu_key(c)) & (it["fan_mode"] == c["fan_mode"])]
        except KeyError:
            ir = pd.DataFrame()
        if ir.empty:
            skipped += 1
            continue
        p0, half = float(ir["P_idle_W"].iloc[0]), Z90 * float(ir["iqr_W"].iloc[0]) / IQR_TO_SD
        idle = Idle(p0, p0 - half, p0 + half)
        key = (c["base_model"], int(c["imgsz"]))
        pr = pred.loc[k]
        pi = PerImage(float(pr["e_mJ"]), float(pr["e_lo_mJ"]), float(pr["e_hi_mJ"]), float(pr["t_ms"]),
                      float(pr["t_lo_ms"]), float(pr["t_hi_ms"]), bool(pr["flagged"]), float(pr["novelty"]))
        lo_ = lomo.loc[cid]
        ld = LoadPred(float(lo_["E_pred_J"]), float(lo_["lo_J"]), float(lo_["hi_J"]), float(lo_["t_pred_s"]))
        n1 = (int(m.get("warmup_passes") or 0) + int(fwd)) * batch
        phases = [{"kind": "idle", "duration_s": dur(IDLE_LABELS)}, {"kind": "load", "model": key[0], "imgsz": key[1]},
                  {"kind": "infer", "model": key[0], "imgsz": key[1], "n_images": n1, "gap_s": 0.0, "batch": batch}]
        n_srv = int(m.get("serve_requests") or 0) * batch
        if n_srv > 0:
            phases.append({"kind": "infer", "model": key[0], "imgsz": key[1], "n_images": n_srv, "batch": batch,
                           "gap_s": float(m.get("serve_gap_ms", deploy.DEFAULT_SERVE_GAP_MS)) / 1000.0, "overhead_s": 0.0})
        prof = {"rig": c["rig"], "cpu_mhz": int(c["cpu_mhz"]), "fan_mode": c["fan_mode"], "phases": phases}
        res = compose(prof, {key: pi}, {key: ld}, idle)
        tr = _truth(t.reset_index())
        truth = float(tr["E_J"].sum())
        modelled = LOAD_LABELS + IDLE_LABELS + INFER_LABELS
        t_load, t_idle, t_inf = en(LOAD_LABELS), en(IDLE_LABELS), en(INFER_LABELS)
        unmodelled = float(tr.loc[~tr["phase"].isin(modelled), "E_J"].sum())
        naive = (n1 + n_srv) * pi.e_mJ / 1000.0
        by = {p["kind"]: 0.0 for p in res["phases"]}
        for p in res["phases"]:
            by[p["kind"]] += p["E_J"]
        rows.append({"cell_id": cid, "base_model": c["base_model"], "imgsz": key[1], "precision": c["precision"],
                     "batch": batch, "cpu_mhz": int(c["cpu_mhz"]), "truth_J": truth, "pred_J": res["E_J"],
                     "lo_J": res["lo_J"], "hi_J": res["hi_J"], "ape": abs(res["E_J"] - truth) / truth,
                     "inside": bool(res["lo_J"] <= truth <= res["hi_J"]),
                     **_share({"truth_share_load": t_load, "truth_share_infer": t_inf, "truth_share_idle": t_idle}, truth),
                     **_share({"pred_share_load": by["load"], "pred_share_infer": by["infer"],
                               "pred_share_idle": by["idle"]}, res["E_J"]),
                     "unmodelled_J": unmodelled, "naive_J": naive, "naive_ape": abs(naive - truth) / truth,
                     "flagged": pi.flagged})
    v = pd.DataFrame(rows)
    s = _summary(v, source, skipped)
    out = Path(out_dir) if out_dir else OUT
    out.mkdir(parents=True, exist_ok=True)
    v.to_csv(out / "mission_validate.csv", index=False)
    s.to_csv(out / "mission_validate_summary.csv", index=False)
    return v, s
