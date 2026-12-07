"""R8 soak and long-idle model (D3 = A) with leave-one-long-run-out validation and D3 = B scope bound.

Missions longer than 30 min (SOAK_SCOPE_S = 1800 s) exhibited flat burst drift on M3B (~22 % infer duty) where a
global 100 %-duty soak factor over-corrected by +5.4 %. This module models thermal drift proportionally to active
infer/generate duty while allowing a long-idle correction, fitted via bounded least squares on log(truth / pred)
across long (>30 min) runs, and provides the mechanical D3 = B fallback scope reason when S-soak misses."""
from dataclasses import dataclass
import math

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

import deploy
import mission

SOAK_SCOPE_S: float = float(deploy.SOAK_RAMP_S)
SOAK_UNC: float = 0.02
SOAK_FLAG: str = "soak model (duty-weighted)"
D3B_REASON: str = "longer than 30 min (D3 = B)"

F_SOAK_BOUNDS: tuple[float, float] = (1.0, 1.2)
IDLE_RATIO_BOUNDS: tuple[float, float] = (0.9, 1.1)
SOAK_START: tuple[float, float] = (1.05, 1.0)
RUN_COLS: tuple[str, ...] = ("run_id", "truth_J", "pred_no_soak_J", "infer_duty", "idle_share")
NUM_COLS: tuple[str, ...] = ("truth_J", "pred_no_soak_J", "infer_duty", "idle_share")


@dataclass(frozen=True)
class SoakModel:
    """Duty-weighted soak factor (f_soak) and long-idle multiplier (idle_ratio)."""

    f_soak: float
    idle_ratio: float

    def predict(self, pred_no_soak_J: float, infer_duty: float, idle_share: float) -> float:
        """Predict total run energy (J) by scaling `pred_no_soak_J` by duty-weighted soak and idle ratio."""
        return float(pred_no_soak_J) * (1.0 + (self.f_soak - 1.0) * float(infer_duty)) * (
            1.0 - float(idle_share) + float(idle_share) * self.idle_ratio
        )

    def state(self) -> dict[str, float]:
        """Serialize model parameters to plain JSON-safe floats."""
        return {"f_soak": float(self.f_soak), "idle_ratio": float(self.idle_ratio)}

    @classmethod
    def from_state(cls, st: dict) -> "SoakModel":
        """Reconstruct a SoakModel from a state dict; raises ValueError if a parameter is missing."""
        need = ("f_soak", "idle_ratio")
        miss = [k for k in need if k not in st]
        if miss:
            raise ValueError(f"SoakModel.from_state: missing keys {miss}")
        return cls(f_soak=float(st["f_soak"]), idle_ratio=float(st["idle_ratio"]))


def _validate_runs(runs: pd.DataFrame) -> pd.DataFrame:
    """Validate required columns, absence of NaNs, finiteness, and positive energies."""
    miss = [c for c in RUN_COLS if c not in runs.columns]
    if miss:
        raise ValueError(f"runs missing required columns: {miss}")
    if runs.empty:
        raise ValueError("runs is empty")
    df = runs.reset_index(drop=True)
    for col in RUN_COLS:
        if df[col].isna().any():
            raise ValueError(f"runs column {col!r} contains NaN")
    for col in NUM_COLS:
        vals = df[col].to_numpy(dtype=float)
        if not np.all(np.isfinite(vals)):
            raise ValueError(f"runs column {col!r} contains non-finite values")
    for col in ("truth_J", "pred_no_soak_J"):
        if (df[col].to_numpy(dtype=float) <= 0.0).any():
            raise ValueError(f"runs column {col!r} must be strictly positive")
    return df


def fit_soak(runs: pd.DataFrame) -> SoakModel:
    """Fit `SoakModel` via bounded least squares of log(truth_J / pred_J) over long runs."""
    df = _validate_runs(runs)
    truth = df["truth_J"].to_numpy(dtype=float)
    pred0 = df["pred_no_soak_J"].to_numpy(dtype=float)
    duty = df["infer_duty"].to_numpy(dtype=float)
    idle_w = df["idle_share"].to_numpy(dtype=float)

    def _residuals(params: np.ndarray) -> np.ndarray:
        f_soak, idle_ratio = float(params[0]), float(params[1])
        pred = pred0 * (1.0 + (f_soak - 1.0) * duty) * (1.0 - idle_w + idle_w * idle_ratio)
        return np.log(truth / pred)

    bounds = ([F_SOAK_BOUNDS[0], IDLE_RATIO_BOUNDS[0]], [F_SOAK_BOUNDS[1], IDLE_RATIO_BOUNDS[1]])
    res = least_squares(_residuals, x0=np.array(SOAK_START, dtype=float), bounds=bounds,
                        ftol=1e-12, xtol=1e-12, gtol=1e-12)
    return SoakModel(f_soak=float(res.x[0]), idle_ratio=float(res.x[1]))


def loo_long_runs(runs: pd.DataFrame) -> pd.DataFrame:
    """Leave-one-long-run-out cross-validation; requires at least three runs."""
    df = _validate_runs(runs)
    if len(df) < 3:
        raise ValueError(f"loo_long_runs requires at least 3 runs, got {len(df)}")
    rows = []
    for i in range(len(df)):
        model = fit_soak(df.drop(index=i))
        row = df.iloc[i]
        pred = model.predict(float(row["pred_no_soak_J"]), float(row["infer_duty"]), float(row["idle_share"]))
        truth = float(row["truth_J"])
        signed_err = (pred - truth) / truth
        rows.append({"run_id": row["run_id"], "signed_err": signed_err, "ape": abs(signed_err)})
    return pd.DataFrame(rows, columns=["run_id", "signed_err", "ape"])


def soak_exit_stat(loo: pd.DataFrame) -> float:
    """S-soak exit statistic: maximum APE across held-out long runs in percent."""
    if "ape" not in loo.columns or loo.empty or loo["ape"].isna().any():
        raise ValueError("loo must be non-empty with a finite 'ape' column")
    return 100.0 * float(loo["ape"].to_numpy(dtype=float).max())


def scope_reason(duration_s: float, soak_enabled: bool) -> str | None:
    """Return the D3 = B refusal/tiering reason when soak is disabled and duration exceeds 30 min."""
    if soak_enabled or float(duration_s) <= SOAK_SCOPE_S:
        return None
    return D3B_REASON


def apply_soak(res: dict, model: SoakModel, soak_unc: float = SOAK_UNC) -> dict:
    """Apply a fitted SoakModel to a `mission.compose(..., soak=None)` result when duration > 1800 s."""
    dur = float(res["duration_s"])
    if dur <= SOAK_SCOPE_S:
        return res

    phases = res.get("phases", [])
    infer_time = sum(
        float(p["duration_s"])
        for p in phases
        if p.get("kind") in ("infer", "generate") and p.get("E_J") is not None and p.get("duration_s") is not None
    )
    infer_duty = infer_time / dur if dur > 0.0 else 0.0

    e_total = float(res["E_J"])
    idle_e = sum(float(p["E_J"]) for p in phases if p.get("kind") == "idle" and p.get("E_J") is not None)
    idle_share = idle_e / e_total if e_total > 0.0 else 0.0
    e_infer = sum(
        float(p["E_J"])
        for p in phases
        if p.get("kind") in ("infer", "generate") and p.get("E_J") is not None
    )

    k = model.predict(e_total, infer_duty, idle_share) / e_total if e_total > 0.0 else 1.0
    new_e = e_total * k
    lo_spread = max(0.0, e_total - float(res["lo_J"])) * k
    hi_spread = max(0.0, float(res["hi_J"]) - e_total) * k
    extra = float(soak_unc) * e_infer
    new_lo = new_e - math.hypot(lo_spread, extra)
    new_hi = new_e + math.hypot(hi_spread, extra)

    old_flags = list(res.get("flags", []))
    if mission.SOAK_NOT_MODELLED in old_flags:
        flags = [SOAK_FLAG if f == mission.SOAK_NOT_MODELLED else f for f in old_flags]
    elif SOAK_FLAG not in old_flags:
        flags = old_flags + [SOAK_FLAG]
    else:
        flags = old_flags

    out = {**res, "E_J": new_e, "lo_J": new_lo, "hi_J": new_hi, "flags": flags}
    if "Wh" in res:
        out["Wh"] = new_e / 3600.0
    return out
