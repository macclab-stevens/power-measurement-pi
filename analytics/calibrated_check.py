"""R7 calibrated tier checks: `calibrated-check` (how well does a bare Pi timing reproduce the R6 table's latency, how stable is a
repeated timing, how well does the clock transfer work; writes `reports/r7/timing_calibration.json`) and `calibrated-replay`
(measured latency x frozen predicted power on the spent lockboxes 3-5; exploratory).

Ratios use the MEAN latency per image of the timing file against the table's `latency_ms` (also a mean of per-frame durations); the
median ratio uses the timing median against the median of the table cells' own per-frame medians (cell `run_meta.json`), and is
skipped for a configuration whose cells cannot be reached. With two timing directories (two sessions) the per-configuration
timing is the mean of the two, and the cross-session spread is |t2 / t1 - 1| per configuration.

The calibration is affine, t = scale x timing mean + offset_ms: bare timing runs faster than `run.py` under measurement
conditions by a fixed per-frame cost (small models fall ~1 ms short) as well as a proportional one. Both are fitted by relative
least squares, minimising sum(((s t_i + a) / y_i - 1)^2). `rel` is the 90th percentile of the absolute LEAVE-ONE-MODEL-OUT
residual (every model's configurations predicted by a fit that never saw that model; the honest spread for a model that was never
re-timed), or the larger of that and the cross-session p90 spread. `transfer_rel` is the p90 of |error| of the clock-transfer
predictions (2400 timing moved to 1500 / 2000 with the bundle's ratio), null below 10 predictions. The configurations are R6
training configurations, not holdouts, so `exploratory` is false; the replay is on spent lockboxes and says so.

Phase 7 (P7-2): `--cross-day D1 D2` (repeatable) adds the cross-day spread |t2 / t1 - 1| of the configurations timed in both
directories (`cross_day.csv` beside `--calibration-out`); each pair's p90 joins the max that is `rel`, and the calibration records the
p90s and directories. `lm-calibrated-check` fits the same affine map per LM mode (timing frame time -> trace frame latency, relative
least squares) with the leave-one-LM-out residual p90 as `rel`; a mode with fewer than 10 configurations is null.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import settings

TABLE = settings.HERE / "reports" / "r6" / "mode_a_configs_r6.csv"
CALIBRATION_OUT = settings.HERE / "reports" / "r7" / "timing_calibration.json"
MIN_CALIBRATION_N = 10          # fewest matched configurations a calibration file may rest on
MIN_TRANSFER_N = 10             # fewest clock-transfer predictions a transfer_rel may rest on
MAX_OFFSET_MS = 50.0            # |offset_ms| at or above this is not a calibration
METHOD = "affine-lomo"
CLOCK_FROM = 2400
CLOCK_TO = (1500, 2000)
REPLAY_FILES = (("lockbox3", settings.HERE / "reports" / "r4" / "lockbox3_mode_a.csv", ("AUTO", "M4Physics")),
                ("lockbox4", settings.HERE / "reports" / "r5" / "lockbox4_mode_a.csv", ("AUTO", "M4Physics")),
                ("lockbox5", settings.HERE / "reports" / "r6" / "lockbox5_mode_a.csv", ("AUTO_R6", "M4Physics")))
REPLAY_LABEL = "exploratory: lockboxes 3-5 are spent; measured latency x frozen predicted power, not a held-out score"


def _cal():
    import calibrated                      # lazy: pulls in the lockbox stack, which `--help` need not
    return calibrated


def _cell_index(root=None) -> dict:
    import data
    return {p.name: p for p in data.cell_dirs(root)}


def _cell_median(cell_ids: str, index: dict) -> float | None:
    """Median of the cells' per-frame median latency (ms) / batch, or None when any cell or its run_meta is unreachable."""
    vals = []
    for cid in str(cell_ids).split(";"):
        p = index.get(cid)
        if p is None:
            return None
        try:
            m = json.loads((p / "run_meta.json").read_text())
            vals.append(float(m["latency_ms_per_frame"]["median"]) / float(m.get("batch", 1)))
        except (OSError, ValueError, KeyError, TypeError):
            return None
    return float(np.median(vals)) if vals else None


def _q(x, q) -> float:
    return float(np.percentile(np.asarray(x, float), q))


def fit_affine(t, y) -> tuple:
    """(scale, offset_ms) minimising sum(((s t_i + a) / y_i - 1)^2): relative least squares of y on t."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    sol = np.linalg.lstsq(np.column_stack([t / y, 1.0 / y]), np.ones(len(t)), rcond=None)[0]
    return float(sol[0]), float(sol[1])


def lomo_residuals(models, t, y) -> np.ndarray:
    """(s t + a) / y - 1 per configuration, with (s, a) refitted without that configuration's model. A single model has no
    held-out fit: its residual is the in-sample one."""
    models, t, y = np.asarray(models), np.asarray(t, float), np.asarray(y, float)
    out = np.empty(len(t))
    for m in np.unique(models):
        held = models == m
        s, a = fit_affine(t[~held], y[~held]) if (~held).any() else fit_affine(t, y)
        out[held] = (s * t[held] + a) / y[held] - 1
    return out


CROSS_DAY_COLUMNS = ["pair", "dir1", "dir2", "model", "imgsz", "quant", "clock_mhz", "t1_ms", "t2_ms", "spread"]


def cross_day_rows(pairs, warnings: list | None = None) -> pd.DataFrame:
    """One row per configuration (model, imgsz, quant, clock) timed in both directories of a `pairs` entry (d1, d2): the day-1 and
    day-2 timing means and spread = |t2 / t1 - 1| (P7-2 cross-day reproducibility; the pair index is `pair`). Records are read as
    `calibrated.load_timing_by_clock` does (the latest start per key, fp32 only, threads 4 / batch 1)."""
    cal = _cal()
    out = []
    for n, (d1, d2) in enumerate(pairs):
        a, b = cal.load_timing_by_clock(d1, warnings), cal.load_timing_by_clock(d2, warnings)
        for k in sorted(set(a) & set(b)):
            (m, s, q), c = k
            out.append({"pair": n, "dir1": str(d1), "dir2": str(d2), "model": m, "imgsz": s, "quant": q, "clock_mhz": c,
                        "t1_ms": a[k].t_mean_ms, "t2_ms": b[k].t_mean_ms, "spread": abs(b[k].t_mean_ms / a[k].t_mean_ms - 1)})
    return pd.DataFrame(out, columns=CROSS_DAY_COLUMNS)


def check(table: pd.DataFrame, timing_dirs: list, cell_index: dict | None = None, ratio_fn=None, warnings: list | None = None,
          cross_day: list | None = None) -> dict:
    """The calibrated check. `timing_dirs`: one or two timing paths (sessions); `cell_index`: {cell id: cell dir} for the median
    ratio (None: skipped); `ratio_fn(model, imgsz, f_from, f_to)`: the clock-transfer ratio t_hat(f_to) / t_hat(f_from) (None:
    the transfer check is skipped). `cross_day`: [(dir day 1, dir day 2), ...] (P7-2): each pair's spread p90 joins the max that
    makes `rel`, and summary["cross_day"] records {dirs, n, p90} per pair (p90 None with no common configuration); the per-
    configuration rows come back as "cross_day_rows". Without it nothing changes. Returns {"rows": DataFrame, "summary": dict}."""
    cal = _cal()
    warnings = [] if warnings is None else warnings
    sessions = [cal.load_timing_by_clock(d, warnings) for d in timing_dirs]
    t = table[(table["precision"] == "fp32") & (table["threads"] == 4) & (table["batch"] == 1)]
    rows = []
    for r in t.itertuples():
        k = ((str(r.base_model), int(r.imgsz), "fp32"), int(r.cpu_mhz))
        recs = [s[k] for s in sessions if k in s]
        if not recs:
            continue
        mean = float(np.mean([x.t_mean_ms for x in recs]))
        med = float(np.mean([x.t_median_ms for x in recs]))
        cm = None if cell_index is None else _cell_median(r.cell_ids, cell_index)
        row = {"config_key": r.config_key, "model": r.base_model, "imgsz": int(r.imgsz), "clock_mhz": int(r.cpu_mhz),
               "n_sessions": len(recs), "timing_mean_ms": mean, "timing_median_ms": med, "table_latency_ms": float(r.latency_ms),
               "ratio": mean / float(r.latency_ms), "cell_median_ms": cm,
               "ratio_median": None if cm is None else med / cm}
        if len(sessions) == 2 and k in sessions[0] and k in sessions[1]:
            row["session_spread"] = abs(sessions[1][k].t_mean_ms / sessions[0][k].t_mean_ms - 1)
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return {"rows": df, "summary": {"n": 0}}
    df["abs_dev"] = (df["ratio"] - 1).abs()
    if "session_spread" not in df:
        df["session_spread"] = np.nan
    # clock transfer: the 2400 timing moved to 1500 and 2000 with the bundle's ratio, against the measured timing there
    df["transfer_pred_ms"], df["transfer_err"] = np.nan, np.nan
    if ratio_fn is not None:
        by = {(r.model, r.imgsz, r.clock_mhz): r.Index for r in df.itertuples()}
        for (m, s, c), i in by.items():
            if c in CLOCK_TO and all((m, s, f) in by for f in (CLOCK_FROM, *CLOCK_TO)):
                pred = df.at[by[(m, s, CLOCK_FROM)], "timing_mean_ms"] * ratio_fn(m, s, CLOCK_FROM, c)
                df.at[i, "transfer_pred_ms"] = pred
                df.at[i, "transfer_err"] = pred / df.at[i, "timing_mean_ms"] - 1
    s = {"n": len(df), "median_abs_dev": float(df["abs_dev"].median()), "worst_abs_dev": float(df["abs_dev"].max()),
         "median_ratio": float(df["ratio"].median())}
    t_, y_ = df["timing_mean_ms"].to_numpy(), df["table_latency_ms"].to_numpy()
    s["scale"], s["offset_ms"] = fit_affine(t_, y_)
    df["lomo_resid"] = lomo_residuals(df["model"].to_numpy(), t_, y_)
    lo = df["lomo_resid"].abs()
    s.update(method=METHOD, lomo_median=float(lo.median()), lomo_p90=_q(lo, 90), lomo_max=float(lo.max()))
    mr = df["ratio_median"].dropna()
    if len(mr):
        s["n_median"] = len(mr)
        s["median_abs_dev_median_ratio"] = float((mr - 1).abs().median())
        s["worst_abs_dev_median_ratio"] = float((mr - 1).abs().max())
    sp = df["session_spread"].dropna()
    s["rel"] = s["lomo_p90"]
    if len(sp):
        s.update(n_spread=len(sp), spread_median=float(sp.median()), spread_p90=_q(sp, 90), spread_max=float(sp.max()))
        s["rel"] = max(s["lomo_p90"], s["spread_p90"])
    cdr = None
    if cross_day:
        cdr = cross_day_rows(cross_day, warnings)
        s["cross_day"] = []
        for n, (d1, d2) in enumerate(cross_day):
            sp = cdr.loc[cdr["pair"] == n, "spread"]
            s["cross_day"].append({"dirs": [str(d1), str(d2)], "n": len(sp), "p90": _q(sp, 90) if len(sp) else None})
        s["rel"] = max([s["rel"]] + [c["p90"] for c in s["cross_day"] if c["p90"] is not None])
    tr = df["transfer_err"].dropna().abs()
    if len(tr):
        s.update(n_transfer=len(tr), transfer_median_abs=float(tr.median()), transfer_max_abs=float(tr.max()),
                 transfer_p90=_q(tr, 90))
    s["transfer_rel"] = s["transfer_p90"] if len(tr) >= MIN_TRANSFER_N else None
    return {"rows": df, "summary": s} | ({} if cdr is None else {"cross_day_rows": cdr})


def format_summary(s: dict) -> str:
    if not s.get("n"):
        return "no timing record matches a table configuration"
    L = [f"matched configurations: {s['n']}",
         f"mean ratio (timing mean / table latency_ms): median {s['median_ratio']:.4f}; |ratio - 1| median {s['median_abs_dev']:.4f}, "
         f"worst {s['worst_abs_dev']:.4f}"]
    if "n_median" in s:
        L.append(f"median ratio ({s['n_median']} configs with reachable cells): |ratio - 1| median "
                 f"{s['median_abs_dev_median_ratio']:.4f}, worst {s['worst_abs_dev_median_ratio']:.4f}")
    if "n_spread" in s:
        L.append(f"cross-session spread ({s['n_spread']} configs): median {s['spread_median']:.4f}, p90 {s['spread_p90']:.4f}, "
                 f"max {s['spread_max']:.4f}")
    for c in s.get("cross_day", []):
        L.append(f"cross-day spread {c['dirs'][0]} vs {c['dirs'][1]} ({c['n']} configs): "
                 + ("p90 " + format(c["p90"], ".4f") if c["p90"] is not None else "no common configuration"))
    L.append(f"leave-one-model-out residual of the affine fit: |resid| median {s['lomo_median']:.4f}, p90 {s['lomo_p90']:.4f}, "
             f"max {s['lomo_max']:.4f}")
    if "n_transfer" in s:
        L.append(f"clock transfer from 2400 ({s['n_transfer']} predictions at 1500/2000): |error| median "
                 f"{s['transfer_median_abs']:.4f}, p90 {s['transfer_p90']:.4f}, max {s['transfer_max_abs']:.4f}"
                 + ("" if s["transfer_rel"] is not None else f" (fewer than {MIN_TRANSFER_N}: no transfer_rel)"))
    tr = s.get("transfer_rel")
    L.append(f"calibration ({s['method']}): scale {s['scale']:.4f}, offset_ms {s['offset_ms']:.4f}, rel {s['rel']:.4f}, "
             f"transfer_rel {'null' if tr is None else format(tr, '.4f')}")
    return "\n".join(L)


def validate_calibration(s: dict) -> str | None:
    """Why `s` (check summary) must not become the calibration file, or None: it feeds battery quotes."""
    import math
    if s.get("n", 0) < MIN_CALIBRATION_N:
        return f"only {s.get('n', 0)} matched configurations; a calibration needs at least {MIN_CALIBRATION_N}"
    if not (math.isfinite(s["scale"]) and s["scale"] > 0):
        return f"scale {s['scale']} is not a finite positive number"
    if not (math.isfinite(s["rel"]) and 0 <= s["rel"] < 1):
        return f"rel {s['rel']} is not finite in [0, 1)"
    off = s.get("offset_ms", 0.0)
    if not (math.isfinite(off) and abs(off) < MAX_OFFSET_MS):
        return f"offset_ms {off} is not finite with |offset_ms| < {MAX_OFFSET_MS:g}"
    tr = s.get("transfer_rel")
    if tr is not None and not (math.isfinite(tr) and 0 <= tr < 1):
        return f"transfer_rel {tr} is not null or finite in [0, 1)"
    return None


def calibration_doc(s: dict, timing_dirs, table_path) -> dict:
    doc = {"method": s["method"], "scale": s["scale"], "offset_ms": s["offset_ms"], "rel": s["rel"],
            "transfer_rel": s["transfer_rel"], "n": s["n"], "timing_dirs": [str(d) for d in timing_dirs],
            "table": {"path": str(table_path), "sha256": hashlib.sha256(Path(table_path).read_bytes()).hexdigest()},
            "computed_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "exploratory": False}
    if s.get("cross_day"):                                   # P7-2: the p90s and directories the rel rests on
        doc["cross_day"] = s["cross_day"]
    return doc


def replay_table(files=REPLAY_FILES) -> pd.DataFrame:
    """One row per (lockbox, candidate, configuration): energy_hat = truth latency_ms x predicted mean_P_W, APE against the truth
    energy_mJ. `files`: (name, csv path, candidates)."""
    out, dropped = [], 0
    for name, path, cands in files:
        d = pd.read_csv(path)
        for c in cands:
            x = d[d["candidate"] == c]
            lat = x[x["target"] == "latency_ms"].set_index("config_key")["truth"]
            pw = x[x["target"] == "mean_P_W"].set_index("config_key")["pred"]
            en = x[x["target"] == "energy_mJ"].set_index("config_key")
            for k in en.index:
                if k in lat.index and k in pw.index:
                    hat = float(lat[k] * pw[k])
                    truth = float(en.at[k, "truth"])
                    out.append({"lockbox": name, "candidate": c, "config_key": k, "model": en.at[k, "model"],
                                "imgsz": int(en.at[k, "imgsz"]), "truth_latency_ms": float(lat[k]), "pred_mean_P_W": float(pw[k]),
                                "energy_hat_mJ": hat, "truth_energy_mJ": truth, "ape": abs(hat - truth) / truth,
                                "exploratory": True})
                else:
                    dropped += 1
    df = pd.DataFrame(out)
    df.attrs["dropped"] = dropped
    return df


def replay_summary(df: pd.DataFrame) -> pd.DataFrame:
    """MdAPE and MaxAPE per candidate (pooled over lockboxes) and per (lockbox, candidate)."""
    g = df.groupby("candidate")["ape"].agg(n="size", mdape="median", maxape="max").reset_index()
    g.insert(0, "lockbox", "all")
    h = df.groupby(["lockbox", "candidate"])["ape"].agg(n="size", mdape="median", maxape="max").reset_index()
    fam = df.assign(candidate=df["candidate"].where(df["candidate"] == "M4Physics", "AUTO family"))
    f = fam.groupby("candidate")["ape"].agg(n="size", mdape="median", maxape="max").reset_index()
    f.insert(0, "lockbox", "all")
    return pd.concat([h, g, f[f["candidate"] == "AUTO family"]], ignore_index=True)


# ---------------------------------------------------------------- LM timing calibration (Phase 7 Task 8)

LM_MIN_N = 10                    # fewest configurations per mode for an LM timing calibration (fewer: null for that mode)


def lm_check(table: pd.DataFrame, timing_dirs, notes: list | None = None) -> dict:
    """The LM timing-vs-trace calibration. `table`: `reports/r7/lm_table.csv` (threads 4, GATED_QUANTS); per mode the timing frame
    mean (prefill: per-token x seq, which is the file's frame mean; decode: the per-token mean) against the trace's frame latency
    (prefill_ms_per_token x seq, decode_ms_per_token) of the configuration (model, quant, seq, clock), averaged over table rows
    that share it. Per mode the affine map is `fit_affine` (relative least squares); `rel` is the p90 of the |leave-one-LM-out|
    residual (`lomo_residuals` with the LM name as the group); fewer than `LM_MIN_N` matched configurations: the mode is None.
    Returns {"rows": DataFrame, "modes": {mode: dict or None}}."""
    import lm
    recs = lm.load_lm_timing(timing_dirs, notes)
    t = table[(table["threads"] == 4) & table["quant"].isin(lm.GATED_QUANTS)]
    per = t.groupby(["model", "quant", "seq", "cpu_mhz"])[["prefill_ms_per_token", "decode_ms_per_token"]].mean()
    rows = []
    for (model, seq, quant, clock), r in sorted(recs.items()):
        if (model, quant, seq, clock) not in per.index:
            continue
        y = per.loc[(model, quant, seq, clock)]
        for mode, x, trace in (("prefill", r.prefill_ms_per_token, y["prefill_ms_per_token"] * seq),
                               ("decode", r.decode_ms_per_token, y["decode_ms_per_token"])):
            if x is not None and np.isfinite(trace) and trace > 0:
                rows.append({"mode": mode, "model": model, "quant": quant, "seq": seq, "clock_mhz": clock,
                             "timing_frame_ms": x * seq if mode == "prefill" else x, "trace_frame_ms": float(trace)})
    df = pd.DataFrame(rows, columns=["mode", "model", "quant", "seq", "clock_mhz", "timing_frame_ms", "trace_frame_ms", "lolo_resid"])
    modes, parts = {}, []
    for mode in ("prefill", "decode"):
        d = df[df["mode"] == mode].copy()
        if len(d) < LM_MIN_N:
            modes[mode] = None
            continue
        tt, yy = d["timing_frame_ms"].to_numpy(), d["trace_frame_ms"].to_numpy()
        sc, off = fit_affine(tt, yy)
        d["lolo_resid"] = lomo_residuals(d["model"].to_numpy(), tt, yy)
        a = d["lolo_resid"].abs()
        modes[mode] = {"scale": sc, "offset_ms": off, "rel": _q(a, 90), "n": len(d), "lolo_median": float(a.median()),
                       "lolo_max": float(a.max())}
        parts.append(d)
    return {"rows": pd.concat(parts, ignore_index=True) if parts else df.iloc[0:0], "modes": modes}


def cmd_lm_calibrated_check(args) -> int:
    import lm
    try:
        table = pd.read_csv(args.lm_table)
        notes: list = []
        res = lm_check(table, args.timing, notes)
    except (OSError, ValueError, KeyError, _cal().lb.LockboxError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for w in notes:
        print(f"warning: {w}", file=sys.stderr)
    for mode, m in res["modes"].items():
        print(f"{mode}: " + (f"n {m['n']}, scale {m['scale']:.4f}, offset_ms {m['offset_ms']:.4f}, leave-one-LM-out |resid| median "
                             f"{m['lolo_median']:.4f}, p90 (rel) {m['rel']:.4f}, max {m['lolo_max']:.4f}" if m else
                             f"fewer than {LM_MIN_N} matched configurations: null"))
    if all(m is None for m in res["modes"].values()):
        print(f"error: calibration file not written: no mode has at least {LM_MIN_N} matched configurations", file=sys.stderr)
        return 1
    doc = {"schema": lm.LM_CAL_SCHEMA, "method": "affine-lolo",
           "modes": {k: None if m is None else {x: m[x] for x in ("scale", "offset_ms", "rel", "n", "lolo_median", "lolo_max")}
                     for k, m in res["modes"].items()},
           "timing_dirs": [str(d) for d in args.timing],
           "lm_table": {"path": str(args.lm_table), "sha256": hashlib.sha256(Path(args.lm_table).read_bytes()).hexdigest()},
           "computed_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "exploratory": False}
    try:
        lm_check_validate(doc)
    except ValueError as exc:
        print(f"error: calibration file not written: {exc}", file=sys.stderr)
        return 1
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2) + "\n")
    print(f"{len(res['rows'])} configuration-modes; calibration -> {out}")
    return 0


def lm_check_validate(doc: dict) -> None:
    """ValueError when a fitted mode is not a usable calibration (non-finite or non-positive scale, rel outside [0, 1))."""
    import math
    for mode, m in doc["modes"].items():
        if m is not None and not (math.isfinite(m["scale"]) and m["scale"] > 0 and math.isfinite(m["offset_ms"])
                                  and math.isfinite(m["rel"]) and 0 <= m["rel"] < 1):
            raise ValueError(f"{mode}: scale {m['scale']}, offset_ms {m['offset_ms']}, rel {m['rel']} is not a calibration")


# ---------------------------------------------------------------- CLI

def _ratio_fn():
    """Clock-transfer ratio from the frozen R6 bundle, or None (printed) when there is no bundle."""
    import lockbox5
    if not lockbox5.MANIFEST.is_file():
        print("note: no frozen R6 bundle: clock-transfer check skipped", file=sys.stderr)
        return None
    ctx = lockbox5.load_bundle()["ctx"]
    cal = _cal()
    return lambda m, s, f0, f1: cal.latency_clock_ratio(ctx, m, s, f0, f1)


def cmd_calibrated_check(args) -> int:
    try:
        table = pd.read_csv(args.table)
        warns: list = []
        res = check(table, args.timing, _cell_index(), _ratio_fn(), warns, [tuple(p) for p in args.cross_day or []] or None)
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for w in warns:
        print(f"warning: {w}", file=sys.stderr)
    print(format_summary(res["summary"]))
    if not res["summary"].get("n"):
        return 1
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    res["rows"].to_csv(args.out, index=False)
    out = Path(args.calibration_out)
    if "cross_day_rows" in res:
        out.parent.mkdir(parents=True, exist_ok=True)
        res["cross_day_rows"].to_csv(out.parent / "cross_day.csv", index=False)
    if (why := validate_calibration(res["summary"])) is not None:
        print(f"error: calibration file not written: {why}", file=sys.stderr)
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(calibration_doc(res["summary"], args.timing, args.table), indent=2) + "\n")
    print(f"{len(res['rows'])} configurations -> {args.out}; calibration -> {out}")
    return 0


def cmd_calibrated_replay(args) -> int:
    try:
        df = replay_table()
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(REPLAY_LABEL)
    s = replay_summary(df)
    print((s.assign(mdape=s["mdape"] * 100, maxape=s["maxape"] * 100)).round(2).to_string(index=False))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"{len(df)} rows -> {args.out}; {df.attrs.get('dropped', 0)} configurations dropped for lacking a latency or power row")
    return 0


def add_check_args(p) -> None:
    p.add_argument("--timing", action="append", required=True, metavar="DIR",
                   help="directory (or file) of r7-timing-1 files; repeat for a second session (cross-session spread)")
    p.add_argument("--out", required=True, help="per-configuration CSV")
    p.add_argument("--cross-day", action="append", nargs=2, metavar=("DIR1", "DIR2"),
                   help="two timing directories of the same configurations on two days (repeatable): their spread p90 joins the max "
                        "that is `rel`; per-configuration rows go to cross_day.csv beside --calibration-out (P7-2)")
    p.add_argument("--table", default=str(TABLE), help="R6 Mode A configuration table (default reports/r6/mode_a_configs_r6.csv)")
    p.add_argument("--calibration-out", default=str(CALIBRATION_OUT), help="timing calibration JSON (default reports/r7/timing_calibration.json)")


def add_lm_check_args(p) -> None:
    p.add_argument("--timing", action="append", required=True, metavar="DIR", help="directory (or file) of LM r7-timing-1 files")
    p.add_argument("--lm-table", required=True, help="the LM table (reports/r7/lm_table.csv)")
    p.add_argument("--out", required=True, help="LM timing calibration JSON")


def add_replay_args(p) -> None:
    p.add_argument("--out", required=True, help="per-configuration CSV (exploratory column set to true)")


COMMANDS = {
    "calibrated-check": ("timing vs the R6 table latency (mean and median ratio), cross-session spread, clock-transfer check; writes "
                         "the CSV and reports/r7/timing_calibration.json", cmd_calibrated_check, add_check_args),
    "lm-calibrated-check": ("LM timing frame time vs the trace's, affine per mode with a leave-one-LM-out residual; writes the LM timing "
                            "calibration JSON", cmd_lm_calibrated_check, add_lm_check_args),
    "calibrated-replay": ("exploratory: measured latency x frozen predicted power on lockboxes 3-5 -> CSV, MdAPE/MaxAPE per candidate",
                          cmd_calibrated_replay, add_replay_args),
}
