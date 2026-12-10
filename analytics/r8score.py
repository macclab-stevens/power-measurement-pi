"""R8 holdout-2 scoring helpers shared by `lockbox7.score` and `lmhold2.score` (P8-6).

What is R8-specific and not in `lockbox6` / `lmhold` (which stay untouched): the freeze-before-measure check against the manifest time (no sealed
cells exist in R8), the P7-2 24 h label of every timed row (`met` / `not met` / `not applicable`, computed at score time from the timing records
the freeze pinned and the first holdout-2 cell), the report header wording (the cells were measured after the freeze, never "sealed"), and an
atomic write whose last file is the report (its presence is the "scored" marker).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import pandas as pd

import data
import lm
import lockbox as lb
import r8
import r8freeze
import settings

NOT_APPLICABLE = "not applicable"
P7_2_MIN_H = 24
FREEZE_TAG = "r8-frozen"
EXPLORATORY_STAMP = "EXPLORATORY: the scoring code changed since the freeze ("
CONFIRMATORY = "confirmatory: frozen models, frozen predictions, unchanged code"
FORBIDDEN_REPORT = ("sealed", "ruling 82", "measured before the freeze")


def _utc(x) -> dt.datetime:
    """A UTC datetime from an ISO string, a datetime or integer nanoseconds since the epoch."""
    if isinstance(x, dt.datetime):
        return x if x.tzinfo else x.replace(tzinfo=dt.timezone.utc)
    if isinstance(x, (int, float)):
        return dt.datetime.fromtimestamp(float(x) / 1e9, tz=dt.timezone.utc)
    return lm.parse_utc(str(x).strip())


def p7_2_label(record_utc, first_cell) -> str:
    """P7-2: `met` when the timing record started at least 24 h before the first holdout-2 cell of the set, else `not met` (exactly 24 h is met)."""
    gap = _utc(first_cell) - _utc(record_utc)
    return "met" if gap >= dt.timedelta(hours=P7_2_MIN_H) else "not met"


def first_cell_utc(cells: pd.DataFrame) -> dt.datetime:
    """The start (`run_meta.t0_real_ns`) of the earliest cell of `cells`."""
    return _utc(min(int(data.read_meta(c.path)["t0_real_ns"]) for c in cells.itertuples()))


def check_started_after(cells: pd.DataFrame, frozen_at_ns: int) -> None:
    """Freeze-before-measure: LockboxError naming every cell that started at or before the freeze manifest time (`frozen_at_ns`)."""
    early = sorted(c.cell_id for c in cells.itertuples() if int(data.read_meta(c.path)["t0_real_ns"]) <= int(frozen_at_ns))
    if early:
        raise lb.LockboxError(f"{len(early)} holdout-2 cell(s) started before the freeze manifest time (frozen_at_ns {frozen_at_ns}): {early[:5]}")


def relabel(df: pd.DataFrame, record_utc_of, first_cell, key=("id", "request")) -> pd.DataFrame:
    """A copy of a frozen prediction frame whose `p7_2_status` is the score-time label: rows the freeze marked `pending` (a timed request that
    used a timing record) get `met` / `not met` from `record_utc_of(row dict)`, every other row `not applicable`."""
    out = df.copy()
    st = out["p7_2_status"].astype(object).where(out["p7_2_status"].notna(), "").astype(str)
    labels = []
    for row, s in zip(out.to_dict("records"), st):
        if s != "pending":
            labels.append(NOT_APPLICABLE)
            continue
        utc = record_utc_of(row)
        if not utc:
            raise lb.LockboxError(f"no timing record time for the timed row {'/'.join(str(row.get(k)) for k in key)}: cannot label P7-2")
        labels.append(p7_2_label(utc, first_cell))
    out["p7_2_status"] = labels
    return out


def freeze_commit(man: dict) -> str:
    """The commit of the `r8-frozen` tag when the tag exists, else the code commit the freeze manifest pinned."""
    try:
        r = subprocess.run(["git", "rev-parse", "--verify", "--quiet", f"{FREEZE_TAG}^{{commit}}"], cwd=settings.HERE, capture_output=True, text=True)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    except OSError:
        pass
    return str((man.get("code") or {}).get("commit") or "unknown")


def label_of(code: dict) -> tuple[str, bool]:
    """(label, exploratory) from `lockbox_checks.check_code`'s answer."""
    exploratory = bool(code["changed_files"]) or code["relation"] == "not an ancestor of HEAD"
    if exploratory:
        return EXPLORATORY_STAMP + ", ".join(code["changed_files"]) + ")", True
    return CONFIRMATORY, False


def header(label: str, title: str, man: dict, set_name: str) -> str:
    """The first lines of a score report: `r8.header_line`, the title and the measured-after-the-freeze statement (Ruling 111)."""
    when = pd.Timestamp(int(man["frozen_at_ns"]), unit="ns", tz="UTC").strftime("%Y-%m-%d %H:%M:%S UTC")
    return (r8.header_line("exploratory" if label.startswith("EXPLORATORY") else "") + "\n\n"
            f"# {title}, scored once\n\n**{label}.** {set_name}: holdout cells measured after the freeze (tag {FREEZE_TAG}, commit {freeze_commit(man)}); "
            f"predictions frozen at {when}. M = {man['margin']:g}.\n")


def check_report_wording(text: str, where: str) -> None:
    """LockboxError when a report carries wording that is false for R8 (sealed measurement, Ruling 82, measured before the freeze)."""
    low = text.lower()
    for w in FORBIDDEN_REPORT:
        if w in low:
            raise lb.LockboxError(f"forbidden wording {w!r} in {where}")
    r8freeze.check_no_forbidden_wording(text, where)


def publish(out, frames: dict, prefix: str, extras: dict, report_name: str, report: str) -> None:
    """Write `<out>/<prefix>_<name>.csv` for every frame, the `extras` ({file name: DataFrame or str}) and the report, through a temporary
    folder, the report moved last (a crash leaves nothing; its presence marks the set as scored). LockboxError when a target exists."""
    out = Path(out)
    names = [f"{prefix}_{k}.csv" for k in frames] + list(extras) + [report_name]
    if (have := [n for n in names if (out / n).exists()]):
        raise lb.LockboxError(f"{out / have[0]} exists: the score files are written once")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{out.name}.tmp-", dir=out.parent))
    try:
        for k, df in frames.items():
            df.to_csv(tmp / f"{prefix}_{k}.csv", index=False)
        for n, v in extras.items():
            if isinstance(v, pd.DataFrame):
                v.to_csv(tmp / n, index=False)
            else:
                (tmp / n).write_text(v)
        (tmp / report_name).write_text(report)
        out.mkdir(parents=True, exist_ok=True)
        for n in names:
            shutil.move(str(tmp / n), out / n)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def load_exclusions_checked(path, cat: pd.DataFrame, sources) -> tuple[dict, dict]:
    """(exclusions, record) of the optional `host/r8_exclusions.json`: `exclusions` is the "cells" mapping (as `lockbox6.load_exclusions`), `record` is
    {"sha256": the file's sha256 or "absent", "excluded": {cell id: reason}} for the score meta and the report. LockboxError when an entry has no
    non-empty reason or names a cell id that is not a holdout-2 cell (`r8data.HOLDOUT2_SOURCES`) of the catalogue `cat`. The file is shared by
    both scorers: only the entries of `sources` are returned and recorded; the other scorer's entries are validated and left to it."""
    p = Path(path)
    if not p.is_file():
        return {}, {"sha256": "absent", "excluded": {}}
    raw = p.read_bytes()
    cells = json.loads(raw).get("cells") or {}
    import r8data
    holdout = set(cat[cat["source"].isin(tuple(r8data.HOLDOUT2_SOURCES))]["cell_id"])     # the file is shared by both scorers
    own = set(cat[cat["source"].isin(tuple(sources))]["cell_id"])
    excluded = {}
    for cid, rec in sorted(cells.items()):
        reason = str(rec.get("reason") or "").strip() if isinstance(rec, dict) else ""
        if not reason:
            raise lb.LockboxError(f"{p}: the exclusion of {cid} has no reason")
        if cid not in holdout:
            raise lb.LockboxError(f"{p}: {cid} is not a holdout-2 cell of {', '.join(sorted(r8data.HOLDOUT2_SOURCES))}")
        if cid in own:
            excluded[cid] = reason
    return {c: cells[c] for c in excluded}, {"sha256": hashlib.sha256(raw).hexdigest(), "excluded": excluded}


def exclusions_line(record: dict) -> str:
    """One report line for an exclusions `record` (`load_exclusions_checked`): the file's sha256 or `absent` and the excluded ids with their reasons."""
    ex = "; ".join(f"{c} ({w})" for c, w in record["excluded"].items()) or "none"
    return f"Exclusions file sha256: {record['sha256']}. Excluded cells and reasons: {ex}.\n"


def meta_json(label: str, exploratory: bool, code: dict, exclusions: dict | None = None) -> str:
    d = {"exploratory": bool(exploratory), "label": label, "changed_files": code["changed_files"], "relation": code["relation"]}
    if exclusions is not None:
        d["exclusions"] = exclusions
    return json.dumps(d, indent=2) + "\n"
