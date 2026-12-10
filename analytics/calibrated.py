"""R7 calibrated tier: energy per image = latency measured on this Pi 5 unit x predicted mean power.

A model timed on the Pi with `src/timing.py` (schema `r7-timing-1`) keeps the blind R6 power model (M4Physics of the frozen R6
manifest, `mean_P_W`) but takes its latency from the measurement instead of the static-feature latency model. The latency is the
timing file's MEAN per image: the R6 table's `latency_ms` is the mean of the trace's per-frame durations and energy per image is
a mean of per-frame energy, so mean latency x mean power is the consistent product (the median is kept for reports).

Bare `timing.py` latency runs about 1.5 % below `run.py` under measurement conditions (perf counters, Monsoon sampler, sysfs
sampler), so `t = timing mean x scale + offset_ms` (affine: bare timing also misses a fixed per-frame cost) with `scale`, `offset_ms` and the
spread `rel` from `reports/r7/timing_calibration.json` (written by `calibrated-check`); absent that file the scale is 1 and the flag
`timing scale uncalibrated` is raised. A timing taken at another clock than the mission's is calibrated at the clock it was timed
at, then moved by the bundle's latency-model ratio t_hat(f_mission) / t_hat(f_timed) and flagged; its band uses the measured
`transfer_rel` when the file has it.

Band: half-width in log space sqrt(q_P^2 + q_t^2) around e (lo = e exp(-q), hi = e exp(q)); q_P is the conformal half-width of the
power model (`qcf`, a log-space half-width like every lockbox5 band) and q_t = log(1 + rel) for the timing (log(1 + transfer_rel) for a clock-transferred one). Exploratory until
lockbox 6: nothing here has been scored on a held-out set.
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import json
import math
from pathlib import Path

import deploy
import lockbox as lb
import lockbox4
import lockbox5
import mission
import settings

SCHEMA = "r7-timing-1"
POWER_RECORD = "mean_P_W/M4Physics"      # key in man["mode_a"]
CLOCKS = (1500, 2000, 2400)
# Relative spread of a repeated timing of one configuration (3 %): a placeholder replaced by the measured reproducibility spread
# (`calibrated-check` writes it to the timing calibration file as `rel`).
LATENCY_TRANSFER_REL = 0.03
TIMING_CALIBRATION = settings.HERE / "reports" / "r7" / "timing_calibration.json"
UNCALIBRATED_FLAG = "timing scale uncalibrated"
RIG = "nov2026"


@dataclasses.dataclass(frozen=True)
class TimingRecord:
    """One timing file: latency per image (mean and median, ms) of (base model, imgsz, quant) at `clock_mhz`."""
    model: str
    imgsz: int
    quant: str
    t_mean_ms: float
    t_median_ms: float
    clock_mhz: int
    source: str
    sha256: str
    started_utc: str
    threads: int = 4
    batch: int = 1


def _nearest_clock(mhz: float) -> int:
    return min(CLOCKS, key=lambda c: abs(c - mhz))


def record_clock(d: dict) -> int:
    """Clock (MHz, nearest grid clock) of a parsed `r7-timing-1` record: the requested one, else the pinned arm_mhz_max
    (shared with analytics/opdata.py so per-op profiles and timing records agree on the clock)."""
    mhz = d.get("cpu_mhz_requested")
    return _nearest_clock(float(d["arm_mhz_max"] if mhz is None else mhz))


def _when(r: TimingRecord) -> dt.datetime:
    t = dt.datetime.fromisoformat(r.started_utc)
    return t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)


def _files(paths) -> list:
    out = []
    for p in ([paths] if isinstance(paths, (str, Path)) else list(paths)):
        p = Path(p)
        if p.is_dir():
            out += sorted(p.glob("*.json"))
        elif p.is_file():
            out.append(p)
        else:
            raise lb.LockboxError(f"timing file or directory {p} does not exist")
    return out


def _record(p: Path) -> TimingRecord:
    raw = p.read_bytes()
    d = json.loads(raw)
    if not isinstance(d, dict) or d.get("schema") != SCHEMA:
        raise ValueError(f"not a {SCHEMA} file")
    if d.get("refused"):
        raise ValueError(f"refused run ({d.get('refused_reason')})")
    if d.get("task", "image") != "image":      # M2: LM timings (prefill / decode) get their own loader with the Phase 4 wiring
        raise ValueError(f"task {d.get('task')!r} is not an image timing (LM timings are not read here)")
    lat = d["latency_ms_per_image"]
    clock = record_clock(d)
    t = float(lat["mean"])
    if not math.isfinite(t) or t <= 0:
        raise ValueError(f"latency mean {lat['mean']!r} is not positive")
    dt.datetime.fromisoformat(str(d["started_utc"]))          # ValueError (skipped with a warning) when unparseable
    return TimingRecord(mission.short_model(d["model"]), int(d["imgsz"]), str(d["quant"]), t, float(lat["median"]), clock,
                        str(p), hashlib.sha256(raw).hexdigest(), str(d["started_utc"]), int(d["threads"]), int(d["batch"]))


def load_timing_by_clock(paths, warnings: list | None = None, quants=("fp32",)) -> dict:
    """{((base_model, imgsz, quant), clock_mhz): TimingRecord}: every clock kept, the latest `started_utc` winning per key and clock.
    A refused, unreadable or foreign file is skipped with a line appended to `warnings`; so is a file of threads != 4 or batch != 1
    (the frozen power model covers only `lockbox4.FIXED`, so such a timing must not feed the calibrated tier). A record whose `quant`
    is not in `quants` is dropped with a warning too: the default ("fp32",) keeps R6's behaviour (Ruling 34); the R7 path passes the
    precisions of its bundle (`r7freeze.TIMING_QUANTS`). Keys keep the timing file's quant string."""
    warnings = [] if warnings is None else warnings
    best: dict = {}
    for p in _files(paths):
        try:
            r = _record(p)
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            warnings.append(f"skipped timing file {p}: {exc}")
            continue
        if r.threads != 4 or r.batch != 1:
            warnings.append(f"skipped timing file {p}: threads {r.threads} batch {r.batch} (the frozen power model covers "
                            "threads 4, batch 1 only)")
            continue
        if r.quant not in quants:   # Ruling 34: the tier label (tiers.tier_of) and the quote path agree: an untrained precision is refused
            warnings.append(f"{p}: quant {r.quant} timings are not used yet ({', '.join(quants)} only); {r.model} stays blind")
            continue
        k = ((r.model, r.imgsz, r.quant), r.clock_mhz)
        if k not in best or _when(r) > _when(best[k]):
            best[k] = r
    return best


def load_timing(paths, warnings: list | None = None, prefer_mhz: int | None = None, quants=("fp32",)) -> dict:
    """{(base_model, imgsz, quant): TimingRecord} from `r7-timing-1` files (a path, or a directory of *.json, or a list of them),
    collapsed from `load_timing_by_clock`: across clocks the one nearest `prefer_mhz` (ondemand reads 2400; a tie goes to the
    higher clock), then the latest. `quants` as in `load_timing_by_clock`."""
    best = load_timing_by_clock(paths, warnings, quants)
    want = None if prefer_mhz is None else _mhz(prefer_mhz)
    # nearest clock to the wanted one (a tie goes to the higher clock), then the latest start
    rank = lambda x: (0 if want is None else (-abs(x.clock_mhz - want), x.clock_mhz), _when(x))   # noqa: E731
    out: dict = {}
    for (key, clock), r in best.items():
        if key not in out or rank(r) > rank(out[key]):
            out[key] = r
    return out


def load_timing_calibration(path=None) -> dict:
    """{scale, offset_ms, rel, transfer_rel, sha256, flags} of the timing calibration file (default `TIMING_CALIBRATION`). Absent: scale 1.0, rel
    `LATENCY_TRANSFER_REL`, no sha and the flag `timing scale uncalibrated`. A file without offset_ms reads 0, without transfer_rel None."""
    p = Path(TIMING_CALIBRATION if path is None else path)
    if not p.is_file():
        return {"scale": 1.0, "offset_ms": 0.0, "rel": LATENCY_TRANSFER_REL, "transfer_rel": None,
                "sha256": None, "flags": [UNCALIBRATED_FLAG]}
    raw = p.read_bytes()
    try:
        d = json.loads(raw)
        scale, rel = float(d["scale"]), float(d["rel"])
        off = float(d.get("offset_ms", 0.0))
        tr = None if d.get("transfer_rel") is None else float(d["transfer_rel"])
    except (ValueError, KeyError, TypeError) as exc:
        raise lb.LockboxError(f"timing calibration {p} is unreadable or lacks scale / rel: {exc!r}") from None
    if not (math.isfinite(scale) and scale > 0 and math.isfinite(rel) and 0 <= rel < 1):
        raise lb.LockboxError(f"timing calibration {p}: need a finite scale > 0 and rel in [0, 1), got scale={scale}, rel={rel}")
    if not (math.isfinite(off) and abs(off) < 50):
        raise lb.LockboxError(f"timing calibration {p}: need a finite |offset_ms| < 50, got {off}")
    if tr is not None and not (math.isfinite(tr) and 0 <= tr < 1):
        raise lb.LockboxError(f"timing calibration {p}: transfer_rel must be null or in [0, 1), got {tr}")
    return {"scale": scale, "offset_ms": off, "rel": rel, "transfer_rel": tr, "sha256": hashlib.sha256(raw).hexdigest(), "flags": []}


def load_power_model(man: dict) -> tuple:
    """(frozen M4Physics `mean_P_W` model, its conformal log-space half-width) from the R6 manifest. No refit fallback."""
    rec = (man.get("mode_a") or {}).get(POWER_RECORD)
    if not rec:
        raise lb.LockboxError(f"the frozen manifest has no mode_a record {POWER_RECORD!r}: the calibrated tier needs it")
    return lockbox4._load_pickle(rec), float(rec["qcf"])


def _mhz(cpu_mhz) -> int:
    return deploy.ONDEMAND_MHZ if str(cpu_mhz) == "ondemand" else int(float(cpu_mhz))


def latency_clock_ratio(ctx, base_model: str, imgsz: int, f_from, f_to, rig: str = RIG) -> float:
    """t_hat(f_to) / t_hat(f_from): the bundle's latency prediction of (base_model, imgsz) at two clocks."""
    t = {f: lockbox5.predict_per_image(ctx, [(base_model, int(imgsz))], f, rig)[0][(base_model, int(imgsz))].t_ms
         for f in {_mhz(f_from), _mhz(f_to)}}
    return t[_mhz(f_to)] / t[_mhz(f_from)]


def predict_per_image_calibrated(ctx, keys, cpu_mhz, timings: dict, power: tuple, calibration: dict | None = None,
                                 rig: str = RIG) -> tuple:
    """({(model, imgsz): PerImage tier calibrated}, notes) for the `keys` that have an fp32 record in `timings`; the others are
    left to the blind path. `power` is (model, q_P) from `load_power_model`. notes: flags (list, for the mission's flag lines),
    calibration_sha256 and per-key `sources` (timing file, sha256)."""
    cal = calibration if calibration is not None else load_timing_calibration()
    mhz = _mhz(cpu_mhz)
    have = sorted({(str(m), int(s)) for m, s in keys if (str(m), int(s), "fp32") in timings})
    notes = {"flags": list(cal["flags"]), "calibration_sha256": cal["sha256"], "sources": {}}
    if not have:
        return {}, notes
    pmodel, qp = power
    blind, feats = lockbox5.predict_per_image(ctx, have, mhz, rig)
    P = dict(zip(zip(feats["base_model"], feats["imgsz"].astype(int)), (float(x) for x in pmodel.predict(feats))))
    off = cal.get("offset_ms", 0.0)
    out = {}
    for k in have:
        r = timings[(*k, "fp32")]
        t = r.t_mean_ms * cal["scale"] + off
        rel = cal["rel"]
        if r.clock_mhz != mhz:
            t *= latency_clock_ratio(ctx, k[0], k[1], r.clock_mhz, mhz, rig)
            flag = f"{k[0]}@{k[1]}: clock-transferred latency (timed at {r.clock_mhz} MHz)"
            if cal.get("transfer_rel") is not None:
                rel, flag = cal["transfer_rel"], flag + " (band from the measured transfer spread)"
            notes["flags"].append(flag)
        qt = math.log1p(rel)
        q = math.hypot(qp, qt)
        e = t * P[k]
        b = blind[k]            # the power is still the blind prediction: keep its novelty and extrapolation verdict
        out[k] = mission.PerImage(e, e * math.exp(-q), e * math.exp(q), t, t * math.exp(-qt), t * math.exp(qt), b.flagged,
                                  b.novelty, "calibrated")
        if b.flagged:
            notes["flags"].append(f"{k[0]}@{k[1]}: calibrated latency, but power is extrapolated "
                                  "(novel model or MACs outside training)")
        notes["sources"][k] = {"source": r.source, "sha256": r.sha256}
    return out, notes
