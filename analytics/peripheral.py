"""Camera and radio phase power (R7, protocol P5): the table `mission.compose` prices camera and radio phases from.

Each record `r7p` camera or radio cell holds one mission phase of 60 s. Its steady power is the mean trace power over the
phase's samples, from `startup_s` after the phase's first sample (camera: `open_s + warm_s`, the sensor and ISP warm-up; radio:
0). The warm-up energy is kept apart as `startup_J`, because `compose` charges it as measured and prices only the rest of a
longer phase at the steady power. A unit (kind, fps or mode + mbps, cpu_mhz) has two repeats; the claim is reproducibility,
so the statistic is the relative range of the two steady powers, never a fit. Nothing here fits a model.

Also here: `wifi_assoc_delta_W`, the single definition of the Wi-Fi association delta (radio idle power minus the R6 idle
power at the same clock), and `duty_check`, an exploratory prediction of the six sequential duty cells against their measured
phase energies. Importing this module loads neither `mission`, `lockbox4`, `lockbox5` nor `r7`: `mission.compose` imports it
lazily and `r7` imports it, so a module-level import back would be a cycle. Functions import them in their bodies."""
from __future__ import annotations

import contextlib
from pathlib import Path

import numpy as np
import pandas as pd

import data

BAND = 0.03                     # P5: reproducibility bound and the minimum band half-width
UNIT_KEYS = ["kind", "fps", "mode", "mbps", "cpu_mhz"]
PERIPHERAL_COLUMNS = ["kind", "fps", "mode", "mbps", "cpu_mhz", "P_W", "lo_W", "hi_W", "startup_s", "startup_J"]
CELL_COLUMNS = ["cell_id", "kind", "fps", "mode", "mbps", "cpu_mhz", "repeat", "achieved_fps", "achieved_mbps", "fps_ok", "rate_ok",
                "egress_dev", "bound_dev", "wlan0_state", "radio_link_fault", "alignment_pass", "qc_primary", "passes", "why",
                "P_steady_W", "P_phase_W", "startup_s", "startup_J", "phase_s", "baseline_W"]
NAN = float("nan")


def _repeat(cell_id: str) -> int:
    return int(cell_id.rsplit("_r", 1)[1])


def _trace_power(path, ph: dict, startup_s: float) -> dict:
    """Steady power, whole-phase power, startup energy and phase length from the phase's trace samples. dt is the median
    sample interval; the steady window starts `startup_s` after the label's first sample."""
    tr = data.read_trace(path, ["t_s", "P_W", "phase"])
    t = tr["t_s"].to_numpy(float)
    dt = float(np.median(np.diff(t)))
    m = (tr["phase"] == ph["label"]).to_numpy()
    if not m.any():
        return dict(P_steady_W=NAN, P_phase_W=NAN, startup_s=startup_s, startup_J=NAN, phase_s=0.0)
    tt, pp = t[m], tr["P_W"].to_numpy(float)[m]
    steady = tt >= tt[0] + startup_s
    return dict(P_steady_W=float(pp[steady].mean()) if steady.any() else NAN, P_phase_W=float(pp.mean()),
                startup_s=startup_s, startup_J=float(pp[~steady].sum() * dt), phase_s=float(m.sum() * dt))


def _get(cell, name):
    """`name` of a catalogue row given as a mapping, a Series or a namedtuple."""
    return cell[name] if hasattr(cell, "keys") else getattr(cell, name)


def phase_passes(cell, phase_index: int, qc_primary: bool | None = None) -> tuple[bool, str]:
    """(passes, reason) of phase `phase_index` of a mission cell under the P5 pass filters: the cell's alignment, QC-primary, and
    for a camera phase `fps_ok`, for a radio phase `rate_ok`, no radio link fault, `wlan0_state` up and, for tx, the egress and bound
    device wlan0. `reason` joins the failed filters with "; " (empty on a pass); a phase that is not a camera or radio phase does
    not pass ("not a camera or radio phase"). `cell` needs cell_id and path (a catalogue row, a mapping or a namedtuple);
    `qc_primary` is the cell's flag, read from the committed reports/r7/qc_v7.csv when None. IndexError for a phase index the cell
    does not have. `cell_rows` applies it to phase 0 of the single-phase r7p cells; Phase 7 applies it to every phase of a mission."""
    path, cid = _get(cell, "path"), _get(cell, "cell_id")
    meta = data.read_meta(path)
    ph = meta["mission"]["phases"][phase_index]
    kind = ph["kind"]
    if kind not in ("camera", "radio"):
        return False, f"not a camera or radio phase ({kind})"
    if qc_primary is None:
        import r7                                      # lazy: r7 imports this module
        qc_primary = cid in r7.qc_primary_v7()
    al = bool((data.read_json_opt(path, "alignment.json") or {}).get("pass"))
    checks = [("alignment", al), ("not QC-primary", bool(qc_primary))]
    if kind == "camera":
        checks.append(("fps_ok", bool(ph.get("fps_ok"))))
    else:
        checks += [("rate_ok", bool(ph.get("rate_ok"))), ("radio_link_fault", not meta.get("radio_link_fault")),
                   ("wlan0_state", ph.get("wlan0_state") == "up")]
        if ph.get("mode") == "tx":
            checks += [("egress_dev", ph.get("egress_dev") == "wlan0"), ("bound_dev", ph.get("bound_dev") == "wlan0")]
    why = [n for n, ok in checks if not ok]
    return not why, "; ".join(why)


def cell_rows(cells: pd.DataFrame, qc: pd.DataFrame) -> pd.DataFrame:
    """One row per camera or radio cell of `cells` (needs cell_id, path; cpu_mhz from the catalogue when present): identity,
    the achieved-rate and link fields of the phase record, the P5 pass filters (`phase_passes`, phase 0) with the reason for each
    failure (`why`), and the powers. `qc` needs cell_id and primary (the v7 QC): a cell that is not QC-primary does not pass."""
    prim = dict(zip(qc["cell_id"], qc["primary"].astype(bool)))
    rows = []
    for c in cells.itertuples():
        meta = data.read_meta(c.path)
        ph = meta["mission"]["phases"][0]
        kind = ph["kind"]
        if kind not in ("camera", "radio"):
            continue
        al = bool((data.read_json_opt(c.path, "alignment.json") or {}).get("pass"))
        pri = bool(prim.get(c.cell_id, False))
        fault = meta.get("radio_link_fault")
        tx = kind == "radio" and ph.get("mode") == "tx"
        passes, why = phase_passes(c, 0, pri)
        startup = float(ph["open_s"]) + float(ph["warm_s"]) if kind == "camera" else 0.0
        cpu = getattr(c, "cpu_mhz", None)
        rows.append(dict(
            cell_id=c.cell_id, kind=kind, fps=float(ph["fps"]) if kind == "camera" else NAN, mode=ph.get("mode") if kind == "radio" else NAN,
            mbps=(float(ph.get("mbps") or 0.0) if tx else 0.0) if kind == "radio" else NAN,
            cpu_mhz=int(cpu if cpu is not None and pd.notna(cpu) else meta["cpu_mhz_pinned"]), repeat=_repeat(c.cell_id),
            achieved_fps=ph.get("achieved_fps", NAN), achieved_mbps=ph.get("achieved_mbps", NAN), fps_ok=ph.get("fps_ok"),
            rate_ok=ph.get("rate_ok"), egress_dev=ph.get("egress_dev"), bound_dev=ph.get("bound_dev"),
            wlan0_state=ph.get("wlan0_state"), radio_link_fault=bool(fault), alignment_pass=al, qc_primary=pri,
            passes=passes, why=why, baseline_W=float(meta.get("baseline_W", NAN)),
            **_trace_power(c.path, ph, startup)))
    return pd.DataFrame(rows, columns=CELL_COLUMNS).sort_values(["kind", "fps", "mode", "mbps", "cpu_mhz", "repeat"]).reset_index(drop=True)


def _rel_range(x) -> float:
    x = np.asarray(x, float)
    return float((x.max() - x.min()) / x.mean()) if len(x) >= 2 and x.mean() > 0 else NAN


def _units(rows: pd.DataFrame):
    return rows.groupby(UNIT_KEYS, dropna=False, sort=False)


def repro(rows: pd.DataFrame) -> pd.DataFrame:
    """Per unit (P5 Unit): `n_pass` passing repeats; `rel_range` = (max - min) / mean of their steady power (NaN with fewer than
    two); `rel_range_phase` the same on the whole-phase power; `rel_range_dynamic` on P - baseline_W (exploratory: a few tenths
    of a watt, so a large spread); `reproducible` = two passing repeats and `rel_range` <= 3 %."""
    out = []
    for key, g in _units(rows):
        ok = g[g["passes"].astype(bool)]
        rr = _rel_range(ok["P_steady_W"])
        out.append(dict(zip(UNIT_KEYS, key)) | dict(
            n_cells=len(g), n_pass=len(ok), rel_range=rr, rel_range_phase=_rel_range(ok["P_phase_W"]),
            rel_range_dynamic=_rel_range(ok["P_steady_W"] - ok["baseline_W"]), reproducible=bool(len(ok) == 2 and rr <= BAND)))
    return pd.DataFrame(out)


def build_table(rows: pd.DataFrame, rp: pd.DataFrame) -> pd.DataFrame:
    """The `mission.PERIPHERAL_CSV` table: one row per unit with a passing cell. P_W is the mean steady power of the passing
    repeats and lo_W / hi_W = P_W (1 -/+ h), h = 3 % for a single passing repeat (rel_range NaN), else max(3 %, rel_range).
    startup_s and startup_J are means over the passing repeats; the achieved fps and rate sit beside the nominal keys; radio
    idle has mbps 0. A unit that missed P5-a stays, with its widened band and reproducible False."""
    out = []
    for key, g in _units(rows):
        ok = g[g["passes"].astype(bool)]
        if ok.empty:
            continue
        u = rp[(rp[UNIT_KEYS].astype(object).fillna("__") == pd.Series(key, dtype=object).fillna("__").to_numpy()).all(axis=1)].iloc[0]
        rr = u["rel_range"]
        h = BAND if not np.isfinite(rr) else max(BAND, float(rr))
        p = float(ok["P_steady_W"].mean())
        out.append(dict(zip(UNIT_KEYS, key)) | dict(
            P_W=p, lo_W=p * (1 - h), hi_W=p * (1 + h), startup_s=float(ok["startup_s"].mean()), startup_J=float(ok["startup_J"].mean()),
            n_cells=len(ok), achieved_fps=float(ok["achieved_fps"].mean()) if ok["kind"].iloc[0] == "camera" else NAN,
            achieved_mbps=float(ok["achieved_mbps"].mean()) if ok["kind"].iloc[0] == "radio" else NAN, rel_range=rr,
            reproducible=bool(u["reproducible"]), cell_ids=";".join(ok["cell_id"])))
    t = pd.DataFrame(out)
    return t[PERIPHERAL_COLUMNS + [c for c in t.columns if c not in PERIPHERAL_COLUMNS]]


# ------------------------------------------------------------------ the Wi-Fi association delta

def wifi_assoc_delta_W(table: pd.DataFrame | None = None, cpu_mhz=2400, idle_W: float | None = None) -> float | None:
    """The single definition of the Wi-Fi association delta (Ruling S3): the radio idle power at `cpu_mhz` (associated, no
    traffic) minus the R6 frozen idle power for (nov2026, `cpu_mhz`, fan full), W. None when the table has no radio idle row
    at that clock. `table` defaults to `mission.load_peripheral()` and `idle_W` to the R6 bundle's idle table; naming both
    loads neither."""
    import mission
    table = mission.load_peripheral() if table is None else table
    row = mission.peripheral_row(table, {"kind": "radio", "mode": "idle"}, cpu_mhz)
    if row is None:
        return None
    if idle_W is None:
        import lockbox5
        idle_W = r6_idle_full_W(lockbox5.load_bundle()["idle"], cpu_mhz)
    return float(row["P_W"]) - float(idle_W)


def r6_idle_full_W(idle: pd.DataFrame, cpu_mhz) -> float:
    """The idle power (W) of the R6 frozen idle table `idle` for (nov2026, `cpu_mhz`, fan full): what `wifi_assoc_delta_W` subtracts.
    NaN when the table has no such row (`mission.compose` then reports that the delta is not computed)."""
    import lockbox4
    try:
        return float(lockbox4.idle_for(idle, {"rig": "nov2026", "cpu_mhz": cpu_mhz, "fan_mode": "full"}).P_W)
    except lockbox4.lb.LockboxError:
        return NAN


# ------------------------------------------------------------------ the exploratory duty check

DUTY_KINDS = ("idle", "load", "camera", "infer")


@contextlib.contextmanager
def _peripheral_table(table: pd.DataFrame | None):
    """`mission.compose` reads the default table through `mission.load_peripheral`; route that read to `table` (when given) while
    the R6 `predict_mission` runs, which has no argument for it."""
    import mission
    if table is None:
        yield
        return
    orig = mission.load_peripheral
    mission.load_peripheral = lambda path=None: table
    try:
        yield
    finally:
        mission.load_peripheral = orig


def duty_check(table: pd.DataFrame | None = None, cells: pd.DataFrame | None = None) -> pd.DataFrame:
    """Exploratory (Ruling 30: six sequential duty cycles, one repeat each; spent-holdout style, never gated). Each duty cell's
    run-time profile is priced with the `mission-predict` defaults (2400 MHz, fan full, nov2026, swap loads), the R6 bundle and
    `table` (default: the committed peripheral_power.csv), and compared with the measured energy of its `mission:*` trace
    labels: the whole mission (pred_J, truth_J, ape_pct) and per phase kind (pred_J_<kind>, truth_J_<kind>). A load phase is the
    `swap` the profile expands to."""
    import lockbox5
    import mission
    cells = data.catalogue() if cells is None else cells
    duty = cells[cells["cell_id"].str.startswith("r7p_duty_")].sort_values("cell_id")
    b = lockbox5.load_bundle()
    rows = []
    for c in duty.itertuples():
        meta = data.read_meta(c.path)
        prof = mission.as_analytics_profile(meta["mission"]["profile"], cpu_mhz=2400, fan_mode="full", rig="nov2026", load_kind="swap")
        with _peripheral_table(table):
            res = lockbox5.predict_mission(prof, b["ctx"], b["load_model"], b["swap_model"], b["idle_model"], b["idle"], b["offsets"],
                                           b["share"], train_precisions={b["man"]["fixed"]["precision"]})
        pe = mission.cell_phase_energy(c.path)
        pe = pe[pe["phase"].str.startswith("mission:")]
        tk = pe["phase"].str.split(":").str[2].replace({"swap": "load"})
        row = dict(cell_id=c.cell_id, complete=bool(res["complete"]), pred_J=float(res["E_J"]), lo_J=float(res["lo_J"]),
                   hi_J=float(res["hi_J"]), truth_J=float(pe["E_J"].sum()), flags="; ".join(res["flags"]))
        row["ape_pct"] = 100.0 * abs(row["pred_J"] / row["truth_J"] - 1.0)
        pk = pd.Series({p["i"]: ("load" if p["kind"] == "swap" else p["kind"]) for p in res["phases"]})
        for k in DUTY_KINDS:
            row[f"pred_J_{k}"] = float(sum(p["E_J"] or 0.0 for p in res["phases"] if pk[p["i"]] == k))
            row[f"truth_J_{k}"] = float(pe.loc[tk == k, "E_J"].sum())
            row[f"ape_pct_{k}"] = 100.0 * abs(row[f"pred_J_{k}"] / row[f"truth_J_{k}"] - 1.0) if row[f"truth_J_{k}"] > 0 else NAN
        row["label"] = "exploratory"
        rows.append(row)
    return pd.DataFrame(rows)
