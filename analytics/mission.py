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
fan and the offsets' idle_W is taken back out before deploy.predict adds it. Unsupported phase kinds (capture, radio, ...)
are reported with E_J None and left out of the totals, so `complete` is False. Harness loss: the Monsoon trace includes the
rig's I2R loss, so board energy = E * (1 - share) with `harness_share` from the R4 table; this is a one-signed bias
(Monsoon >= board), not a +/- uncertainty, and the band is not widened for it.

  uv run python cli.py mission-validate [--source r4|r5]    reports/r5/mission_validate{,_summary}.csv
"""
import ast
import copy
import math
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
RIGS = ("nov2026", "oct2026")
CPU_MHZ = (1500, 2000, 2400)
FAN_MODES = ("full", "auto", "off")
KNOWN_KINDS = ("idle", "load", "infer")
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
    durations or counts, or an infer phase without n_images. Phase kinds outside idle, load, infer pass (they are reported
    as unsupported by `compose`)."""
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
        elif k in ("load", "infer"):
            if not x.get("model") or x.get("imgsz") is None:
                raise ValueError(f"phase {i} ({k}): needs model and imgsz")
            if k == "infer":
                if x.get("n_images") is None:
                    raise ValueError(f"phase {i} (infer): needs n_images")
                _num(x, "n_images", i)
                _num(x, "gap_s", i, 0.0)
                _num(x, "overhead_s", i, 0.0)
                _num(x, "batch", i, 1, positive=True)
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


def compose(profile: dict, per_image: dict, loads: dict, idle: Idle, offsets: dict | None = None,
            soak: float | None = None) -> dict:
    """Energy of the mission `profile` (see the module docstring for the interval rule).

    per_image {(model, imgsz): PerImage} and loads {(model, imgsz): LoadPred}. Returns E_J, lo_J, hi_J, Wh, duration_s,
    complete, flags and phases ({i, kind, model, E_J, lo_J, hi_J, duration_s, share_pct}); an unsupported phase has
    E_J None and is left out of the totals."""
    validate_profile(profile)
    tab = _idle_df(profile, idle, offsets)
    groups: dict = {}                     # group key -> [sum of lower deltas, sum of upper deltas]

    def add(key, dlo, dhi):
        g = groups.setdefault(key, [0.0, 0.0])
        g[0] += dlo
        g[1] += dhi

    phases, flags, total, dur_total, complete = [], [], 0.0, 0.0, True
    for i, ph in enumerate(profile["phases"]):
        k = ph["kind"]
        row = {"i": i, "kind": k, "model": ph.get("model")}
        key = (ph.get("model"), int(ph["imgsz"])) if ph.get("imgsz") is not None else None
        if k == "idle":
            d = float(ph["duration_s"])
            e = idle.P_W * d
            dlo, dhi = max(0.0, (idle.P_W - idle.lo_W) * d), max(0.0, (idle.hi_W - idle.P_W) * d)
            add(("idle",), dlo, dhi)
        elif k == "load":
            if key not in loads:
                raise ValueError(f"phase {i}: no load prediction for {key}")
            lp = loads[key]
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
        else:
            complete = False
            flags.append(f"unsupported phase kind {k}")
            phases.append({**row, "E_J": None, "lo_J": None, "hi_J": None, "duration_s": ph.get("duration_s"),
                           "share_pct": None})
            continue
        total += e
        dur_total += d
        phases.append({**row, "E_J": e, "lo_J": e - dlo, "hi_J": e + dhi, "duration_s": d})
    for p in phases:
        p["share_pct"] = 100.0 * p["E_J"] / total if p["E_J"] is not None and total > 0 else (None if p["E_J"] is None else 0.0)
    lo = total - math.sqrt(sum(g[0] ** 2 for g in groups.values()))
    hi = total + math.sqrt(sum(g[1] ** 2 for g in groups.values()))
    if soak is not None and np.isfinite(soak) and dur_total > deploy.SOAK_RAMP_S:
        flags.append("soak extrapolated")
    return {"E_J": total, "lo_J": lo, "hi_J": hi, "Wh": total / 3600.0, "duration_s": dur_total,
            "complete": complete, "flags": flags, "phases": phases}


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
    """Analytics base-model name of a run.py `--model` string: `yolo11n.pt` -> `yolo11n`, `torchvision:<name>` -> KEYS[name]."""
    if run_model.startswith("torchvision:"):
        name = run_model.split(":", 1)[1]
        keys = run_model_keys()
        if name not in keys:
            raise ValueError(f"torchvision model {name!r} has no short name in {FLOP_COUNT.name} KEYS")
        return keys[name]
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


def expand_profile(src_profile: dict, cpu_mhz, fan_mode: str, rig: str) -> dict:
    """Analytics profile of a run-time profile (host/missions/P*.json, src/mission_profile.py): repeats expanded, model strings
    mapped to analytics names, an infer phase given the imgsz of its model's latest load phase. Phase `i` is the index in
    the expanded list and `label` = `mission:<i>:<kind>`, the marker run.py writes into the trace for that phase."""
    items, imgsz = expand_repeats(src_profile["phases"]), {}
    for i, it in enumerate(items):
        it["i"], it["label"] = i, f"mission:{i}:{it['kind']}"
        if it["kind"] in ("load", "infer"):
            raw = it["model"]
            if it["kind"] == "load":
                imgsz[raw] = int(it["imgsz"])
            elif raw not in imgsz:
                raise ValueError(f"phase {i}: infer of {raw!r} before any load phase of it")
            it["run_model"], it["model"], it["imgsz"] = raw, short_model(raw), imgsz[raw]
    return {"name": src_profile.get("name"), "rig": rig, "cpu_mhz": cpu_mhz, "fan_mode": fan_mode, "phases": items}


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


def battery(E_board_J: float, battery_Wh: float | None = None, mAh: float | None = None, volts: float | None = None,
            conv_eff: float = 0.90, usable: float = 0.80) -> dict:
    """Energy drawn from the battery for a board energy: E_board / conv_eff, against usable * capacity. Capacity is
    `battery_Wh` or `mAh` * `volts` / 1000 (exactly one form, else ValueError). Returns battery_J, battery_Wh (drawn),
    usable_Wh, fraction_of_usable, missions_per_charge and the two assumptions."""
    by_mah = mAh is not None or volts is not None
    if (battery_Wh is not None) == by_mah:
        raise ValueError("give the capacity as battery_Wh, or as mAh and volts (exactly one form)")
    if by_mah:
        if mAh is None or volts is None:
            raise ValueError("mAh and volts go together")
        battery_Wh = mAh * volts / 1000.0
    drawn_J = E_board_J / conv_eff
    usable_Wh = battery_Wh * usable
    frac = drawn_J / 3600.0 / usable_Wh
    return {"battery_J": drawn_J, "battery_Wh": drawn_J / 3600.0, "usable_Wh": usable_Wh, "fraction_of_usable": frac,
            "missions_per_charge": 1.0 / frac if frac > 0 else float("inf"),
            "assumptions": [DCDC_ASSUMPTION.format(conv_eff), USABLE_ASSUMPTION.format(100 * usable)]}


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

    def predict(self, base_model: str, imgsz: int, precision: str, cpu_mhz, params: float | None = None) -> LoadPred:
        """LoadPred at the clock (`ondemand` is read at 2400 MHz). `params` overrides the fitted-model lookup (a model
        the fit never saw)."""
        if params is None:
            if (str(base_model), int(imgsz)) not in self.params:
                raise KeyError(f"no parameter count for {(base_model, imgsz)}; pass params=")
            params = self.params[(str(base_model), int(imgsz))]
        mhz = deploy.ONDEMAND_MHZ if str(cpu_mhz) == "ondemand" else float(cpu_mhz)
        x = _x([log_weight_bytes(params, precision)], [float(str(base_model).startswith("yolo"))], [mhz / 1000.0])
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
