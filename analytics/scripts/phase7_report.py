"""Generate the R7 Phase 7 markdown report from committed score and calibration files."""
from __future__ import annotations

import argparse
import ast
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Iterable

import pandas as pd

ANALYTICS_DIR = Path(__file__).resolve().parent.parent
DEFAULT_REPORTS = ANALYTICS_DIR / "reports" / "r7"
DEFAULT_OUT = DEFAULT_REPORTS / "phase7_report.md"
DEFAULT_HOST_EXPERIMENT = ANALYTICS_DIR.parent / "host" / "experiment.py"

PERCENT = 100.0
P90_QUANTILE = 0.9

L6_ENERGY_COLS = (
    "holdout", "id", "config_key", "model", "imgsz", "quant", "cpu_mhz",
    "family", "seen_family", "group", "request", "phase", "tier", "quote_tier",
    "role", "pred", "lo", "hi", "truth", "ape", "covered", "n_cells",
    "reason", "p7_2_status", "pred_unrestricted", "ape_unrestricted",
    "covered_unrestricted",
)
LM_ENERGY_COLS = (
    "holdout", "id", "config_key", "model", "quant", "seq", "gen", "cpu_mhz",
    "group", "request", "phase", "tier", "quote_tier", "role", "pred", "lo",
    "hi", "truth", "ape", "covered", "n_cells", "reason", "p7_2_status",
    "pred_unrestricted", "ape_unrestricted", "covered_unrestricted",
)
MISSION_COLS = (
    "holdout", "mission", "cell_id", "group", "request", "tier", "quote_tier",
    "role", "pred_J", "lo_J", "hi_J", "truth_J", "ape", "covered",
    "half_width_rel", "complete", "flags", "p7_2_status",
)
PEAK_COLS = (
    "holdout", "cell_id", "id", "group", "request", "tier", "role",
    "pred_peak_W", "meas_peak_W", "covered", "p7_2_status",
)
REFUSAL_COLS = (
    "kind", "holdout", "id", "cell_id", "request", "tier", "reason",
    "truth", "pred_unrestricted", "ape_unrestricted",
)
CROSS_DAY_COLS = (
    "pair", "dir1", "dir2", "model", "imgsz", "quant", "clock_mhz",
    "t1_ms", "t2_ms", "spread",
)

RAIL_CONST_RE = re.compile(r"^RAIL_3V3_MAX_A\s*=\s*([0-9.]+)", re.MULTILINE)
RAIL_LOG_RE = re.compile(
    r"^(\S+)\s+chain:\s+3V3_SYS\s+median\s+([0-9.]+)\s+A\s+\(([^)]+)\)\s*$"
)
CELL_FAIL_RE = re.compile(r"^\[cell\]\s+(\S+)\s+->\s+fail\b")
MATRIX_DONE_RE = re.compile(r"\[matrix\]\s+done:\s*(\{.*\})\s*$")
GROUP_DONE_RE = re.compile(r"^\S+\s+chain:\s+(\S+)\s+rc=(\d+)\b(.*)$")
GATE_LINE_RE = re.compile(r"^\s*(\S+)\s+(PASS|FAIL)\s+(.*?)\s+\[([A-Z0-9_]+)\]\s*$")
FLAG_LINE_RE = re.compile(r"^\s*(BATTERY_READY_[A-Z0-9_]+)\s*:\s*(\S+)\s*$")


class ReportError(RuntimeError):
    """Raised when a required input is missing, malformed, or lacks a column."""


def _read_text_required(path: Path) -> str:
    if not path.is_file():
        raise ReportError(f"missing required file: {path}")
    return path.read_text(encoding="utf-8")


def _read_json_required(path: Path, required_keys: Iterable[str]) -> dict[str, Any]:
    raw = _read_text_required(path)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ReportError(f"{path}: invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ReportError(f"{path}: expected JSON object")
    for key in required_keys:
        if key not in data:
            raise ReportError(f"{path}: missing required key '{key}'")
    return data


def _read_csv_required(path: Path, required_cols: Iterable[str]) -> pd.DataFrame:
    if not path.is_file():
        raise ReportError(f"missing required file: {path}")
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise ReportError(f"{path}: failed to read CSV: {exc}") from exc
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ReportError(f"{path}: missing required column(s): {', '.join(missing)}")
    return df


def _to_bool_series(series: pd.Series) -> pd.Series:
    def _conv(val: Any) -> Any:
        if pd.isna(val):
            return pd.NA
        if isinstance(val, bool):
            return val
        if isinstance(val, (int, float)):
            return bool(val)
        text = str(val).strip().lower()
        if text == "true":
            return True
        if text == "false":
            return False
        return pd.NA

    return series.map(_conv)


def _fmt_pct1(val: Any) -> str:
    if pd.isna(val):
        return ""
    num = float(val)
    return "" if math.isnan(num) else f"{num * PERCENT:.1f}"


def _fmt_pct2(val: Any) -> str:
    if pd.isna(val):
        return ""
    num = float(val)
    return "" if math.isnan(num) else f"{num * PERCENT:.2f}"


def _fmt_w(val: Any) -> str:
    if pd.isna(val):
        return ""
    num = float(val)
    return "" if math.isnan(num) else f"{num:.3f}"


def _fmt_sig4(val: Any) -> str:
    if pd.isna(val):
        return ""
    num = float(val)
    return "" if math.isnan(num) else f"{num:.4g}"


def _md_table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for row in rows:
        cells = [str(c).replace("|", "\\|") for c in row]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def parse_rail_threshold(text: str, source_name: str = "host/experiment.py") -> tuple[float, str]:
    """Extract RAIL_3V3_MAX_A from experiment.py source text."""
    match = RAIL_CONST_RE.search(text)
    if not match:
        raise ReportError(f"{source_name}: missing RAIL_3V3_MAX_A constant")
    return float(match.group(1)), match.group(1)


def parse_chain_log(
    text: str,
    rail_threshold: float,
    source_name: str = "chain_log.txt",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Parse rail checks, per-group cell outcomes, and ungrouped fail cell IDs from chain_log.txt."""
    rail_checks: list[dict[str, Any]] = []
    group_outcomes: list[dict[str, Any]] = []
    ungrouped_fails: list[str] = []
    pending_fails: list[str] = []
    in_group = False
    last_matrix_done: dict[str, Any] | None = None

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        rail_match = RAIL_LOG_RE.match(stripped)
        if rail_match:
            if pending_fails:
                ungrouped_fails.extend(pending_fails)
                pending_fails = []
            current_str = rail_match.group(2)
            current_val = float(current_str)
            rail_checks.append(
                {
                    "time": rail_match.group(1),
                    "label": rail_match.group(3),
                    "current_a_str": current_str,
                    "current_a": current_val,
                    "below_threshold": current_val < rail_threshold,
                }
            )
            in_group = True
            last_matrix_done = None
            continue

        fail_match = CELL_FAIL_RE.match(stripped)
        if fail_match:
            cell_id = fail_match.group(1)
            if in_group:
                pending_fails.append(cell_id)
            else:
                ungrouped_fails.append(cell_id)
            continue

        done_only = MATRIX_DONE_RE.match(stripped)
        if done_only:
            try:
                parsed = ast.literal_eval(done_only.group(1))
            except (SyntaxError, ValueError) as exc:
                raise ReportError(f"{source_name}: invalid [matrix] done dict: {exc}") from exc
            if isinstance(parsed, dict):
                last_matrix_done = parsed
            continue

        group_match = GROUP_DONE_RE.match(stripped)
        if group_match:
            group_name = group_match.group(1)
            tail = group_match.group(3)
            tail_done = MATRIX_DONE_RE.search(tail)
            done_dict = last_matrix_done
            if tail_done:
                try:
                    parsed = ast.literal_eval(tail_done.group(1))
                except (SyntaxError, ValueError) as exc:
                    raise ReportError(
                        f"{source_name}: invalid [matrix] done dict for {group_name}: {exc}"
                    ) from exc
                if isinstance(parsed, dict):
                    done_dict = parsed
            if not isinstance(done_dict, dict) or "cells" not in done_dict or "ok" not in done_dict:
                raise ReportError(f"{source_name}: missing [matrix] done dict for group '{group_name}'")
            group_outcomes.append(
                {
                    "group": group_name,
                    "cells": int(done_dict["cells"]),
                    "ok": int(done_dict["ok"]),
                    "failed": len(pending_fails),
                }
            )
            in_group = False
            pending_fails = []
            last_matrix_done = None

    if pending_fails:
        ungrouped_fails.extend(pending_fails)

    return rail_checks, group_outcomes, ungrouped_fails


def parse_battery_ready(text: str) -> list[dict[str, str]]:
    """Parse gate lines and flag summary lines from battery_ready.txt output."""
    rows: list[dict[str, str]] = []
    for line in text.splitlines():
        gate_match = GATE_LINE_RE.match(line)
        if gate_match:
            rows.append(
                {
                    "flag": gate_match.group(4),
                    "gate": gate_match.group(1),
                    "result": gate_match.group(2),
                    "value": gate_match.group(3).strip(),
                }
            )
            continue
        flag_match = FLAG_LINE_RE.match(line)
        if flag_match:
            rows.append(
                {
                    "flag": flag_match.group(1),
                    "gate": "flag",
                    "result": flag_match.group(2),
                    "value": "",
                }
            )
    return rows


def run_first_run_battery_ready(f_dir: Path) -> tuple[list[dict[str, str]] | None, str | None]:
    """Run cli.py battery-ready on the first-run directory F."""
    proc = subprocess.run(
        [sys.executable, "cli.py", "battery-ready", "--round", "r7", "--scores", str(f_dir.resolve())],
        cwd=str(ANALYTICS_DIR),
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
        return None, err
    return parse_battery_ready(proc.stdout), None


def render_header_section(header_line: str, lockbox6_label: str, lmhold_label: str) -> list[str]:
    """Render line 1, the report title, and the introductory paragraph."""
    return [
        header_line,
        "",
        "# R7 Phase 7 report: lockbox 6, mission holdout 3 and the LLM holdout",
        "",
        (
            "The confirmatory result is the re-measurement in `rerun/` "
            f'(lockbox 6: "{lockbox6_label}"; LLM holdout: "{lmhold_label}"). '
            "The first run is [FAULTY RIG](FAULTY_RIG.md) and appears below only as exploratory comparison."
        ),
    ]


def render_rules_section(
    rail_checks: list[dict[str, Any]],
    group_outcomes: list[dict[str, Any]],
    camcheck: dict[str, Any],
    rail_threshold_str: str,
    ungrouped_fails: Iterable[str] = (),
) -> list[str]:
    """Render Section 2: Rules outcome (Ruling 109)."""
    lines: list[str] = [
        "## Rules outcome (Ruling 109)",
        "",
        f"### Rail checks (threshold `< {rail_threshold_str}` A)",
        "",
    ]
    rail_rows = [
        [r["time"], r["label"], r["current_a_str"], "yes" if r["below_threshold"] else "no"]
        for r in rail_checks
    ]
    lines.extend(_md_table(["time", "label", "3V3_SYS (A)", "below fault threshold"], rail_rows))
    lines.extend(["", "### Group outcomes", ""])
    group_rows = [[g["group"], g["cells"], g["ok"], g["failed"]] for g in group_outcomes]
    lines.extend(_md_table(["group", "cells", "ok", "failed"], group_rows))
    ungrouped = list(ungrouped_fails)
    if ungrouped:
        lines.extend(["", f"Failed cells outside any group: {len(ungrouped)} ({', '.join(ungrouped)})"])

    lines.extend(["", "### Camcheck", ""])
    cam_rows: list[list[Any]] = []
    for role in ("new", "train"):
        for item in camcheck[role]:
            cam_rows.append(
                [
                    role,
                    item["cell_id"],
                    _fmt_w(item["P_phase_W"]),
                    str(bool(item["passes"])),
                    _fmt_w(item["achieved_fps"]),
                    _fmt_w(item["baseline_W"]),
                ]
            )
    lines.extend(
        _md_table(
            ["role", "cell_id", "P_phase_W", "passes", "achieved_fps", "baseline_W"],
            cam_rows,
        )
    )
    verdict = str(camcheck["verdict"])
    summary_line = (
        f"mean new {_fmt_w(camcheck['mean_new_W'])} W, "
        f"mean training {_fmt_w(camcheck['mean_train_W'])} W, "
        f"rel {_fmt_pct2(camcheck['rel'])} % "
        f"(threshold {_fmt_pct2(camcheck['threshold'])} %): {verdict}"
    )
    verdict_sentence = (
        "Because the camcheck verdict is `equivalent`, M3A is gated as frozen."
        if verdict == "equivalent"
        else f"Because the camcheck verdict is `{verdict}`, M3A rows are exploratory."
    )
    lines.extend(["", summary_line, "", str(camcheck["rule"]), "", verdict_sentence])
    return lines


def render_battery_ready_section(
    conf_rows: list[dict[str, str]],
    first_run_rows: list[dict[str, str]] | None,
    first_run_err: str | None,
) -> list[str]:
    """Render Section 3: Battery-ready flags (confirmatory and first-run)."""
    lines: list[str] = ["## Battery-ready flags (confirmatory)", ""]
    lines.extend(
        _md_table(
            ["flag", "gate", "result", "value"],
            [[r["flag"], r["gate"], r["result"], r["value"]] for r in conf_rows],
        )
    )
    lines.extend(["", "### First run (FAULTY RIG, not confirmatory)", ""])
    if first_run_err is not None or first_run_rows is None:
        msg = first_run_err if first_run_err is not None else "first-run battery-ready failed"
        lines.extend(["```", msg, "```"])
    else:
        lines.extend(
            _md_table(
                ["flag", "gate", "result", "value"],
                [[r["flag"], r["gate"], r["result"], r["value"]] for r in first_run_rows],
            )
        )
    return lines


def _join_distinct(series: pd.Series) -> str:
    """Return sorted distinct non-empty string values joined by ' / '."""
    vals = sorted({str(v) for v in series.dropna() if str(v) != ""})
    return " / ".join(vals)


def render_composition_section(
    l6_energy: pd.DataFrame,
    lm_energy: pd.DataFrame,
    missions: pd.DataFrame,
) -> list[str]:
    """Render Section 4: Composition actually measured."""
    lines: list[str] = ["## Composition actually measured", "", "### Lockbox 6", ""]

    l6_infer = l6_energy[l6_energy["phase"] == "infer"].copy()
    l6_rows: list[list[Any]] = []
    l6_dedup_records: list[dict[str, Any]] = []
    for cfg_id, g in l6_infer.groupby("id", sort=True):
        first = g.iloc[0]
        tiers = {str(req): _join_distinct(sub["tier"]) for req, sub in g.groupby("request", sort=False)}
        l6_dedup_records.append(
            {
                "id": cfg_id,
                "group": first["group"],
                "quant": first["quant"],
                "family": first["family"],
                "seen_family": first["seen_family"],
            }
        )
        l6_rows.append(
            [
                cfg_id,
                first["model"],
                first["imgsz"],
                first["quant"],
                first["cpu_mhz"],
                first["family"],
                first["seen_family"],
                first["group"],
                first["n_cells"],
                tiers.get("spec", ""),
                tiers.get("timed", ""),
            ]
        )
    lines.extend(
        _md_table(
            [
                "id", "model", "imgsz", "quant", "cpu_mhz", "family",
                "seen_family", "group", "n_cells", "spec tier", "timed tier",
            ],
            l6_rows,
        )
    )

    lines.extend(["", "### Lockbox 6 counts (group × quant)", ""])
    dedup_df = pd.DataFrame(l6_dedup_records)
    if dedup_df.empty:
        lines.append("_none_")
    else:
        quants = sorted(dedup_df["quant"].astype(str).unique())
        groups = sorted(dedup_df["group"].astype(str).unique())
        counts = dedup_df.groupby(["group", "quant"]).size().to_dict()
        cnt_rows = [
            [grp] + [int(counts.get((grp, q), 0)) for q in quants]
            for grp in groups
        ]
        lines.extend(_md_table(["group", *quants], cnt_rows))
        seen_bool = _to_bool_series(dedup_df["seen_family"])
        unseen_fams = sorted(dedup_df.loc[seen_bool == False, "family"].astype(str).unique())
        if unseen_fams:
            lines.extend(["", f"Unseen families (`seen_family == False`): {len(unseen_fams)} ({', '.join(unseen_fams)})."])
        else:
            lines.extend(["", "Unseen families (`seen_family == False`): 0."])

    lines.extend(["", "### LLM holdout", ""])
    req_phases = sorted(
        {(str(r["request"]), str(r["phase"])) for _, r in lm_energy.iterrows()},
        key=lambda x: (x[0], 0 if x[1] == "prefill" else 1 if x[1] == "decode" else 2, x[1]),
    )
    lm_rows: list[list[Any]] = []
    for cfg_id, g in lm_energy.groupby("id", sort=True):
        first = g.iloc[0]
        tiers = {
            (str(req), str(ph)): _join_distinct(sub["tier"])
            for (req, ph), sub in g.groupby(["request", "phase"], sort=False)
        }
        lm_rows.append(
            [
                cfg_id,
                first["model"],
                first["quant"],
                first["seq"],
                first["gen"],
                first["cpu_mhz"],
                first["n_cells"],
                *[tiers.get(rp, "") for rp in req_phases],
            ]
        )
    lines.extend(
        _md_table(
            ["id", "model", "quant", "seq", "gen", "cpu_mhz", "n_cells"]
            + [f"{req} {ph} tier" for req, ph in req_phases],
            lm_rows,
        )
    )

    lines.extend(["", "### Missions", ""])
    mis_reqs = sorted(missions["request"].astype(str).unique())
    mis_rows: list[list[Any]] = []
    for (holdout, mission), g in missions.groupby(["holdout", "mission"], sort=True):
        cells_n = int(g["cell_id"].dropna().astype(str).loc[lambda s: s != ""].nunique())
        tail: list[Any] = []
        for req in mis_reqs:
            sub = g[g["request"].astype(str) == req]
            tail.extend([_join_distinct(sub["tier"]), _join_distinct(sub["role"])] if not sub.empty else ["", ""])
        mis_rows.append([holdout, mission, cells_n, *tail])
    mis_headers = ["holdout", "mission", "cells"]
    for req in mis_reqs:
        mis_headers.extend([f"{req} tier", f"{req} role"])
    lines.extend(_md_table(mis_headers, mis_rows))
    return lines


def _energy_stats(df: pd.DataFrame) -> tuple[str, str, str]:
    ape = df["ape"].dropna()
    if ape.empty:
        return "", "", ""
    med_s = _fmt_pct1(ape.median())
    max_s = _fmt_pct1(ape.max())
    cov = _to_bool_series(df.loc[ape.index, "covered"]).dropna()
    cov_s = _fmt_pct1(cov.astype(float).mean()) if not cov.empty else ""
    return med_s, max_s, cov_s


def _tier_pair_stats(df: pd.DataFrame) -> list[Any]:
    if df.empty:
        return [0, "", ""]
    ape = df["ape"].dropna()
    med_s = _fmt_pct1(ape.median()) if not ape.empty else ""
    max_s = _fmt_pct1(ape.max()) if not ape.empty else ""
    return [len(df), med_s, max_s]


def render_energy_accuracy_section(
    l6_energy: pd.DataFrame,
    lm_energy: pd.DataFrame,
    missions: pd.DataFrame,
) -> list[str]:
    """Render Section 5: Energy accuracy (confirmatory)."""
    lines: list[str] = ["## Energy accuracy (confirmatory)", ""]

    for title, df in (("Lockbox 6", l6_energy), ("LLM holdout", lm_energy)):
        lines.extend([f"### {title}", ""])
        rows: list[list[Any]] = []
        for (req, tier, phase), g in df.groupby(["request", "tier", "phase"], sort=True):
            gated_n = int((g["role"] == "gated").sum())
            med_s, max_s, cov_s = _energy_stats(g)
            rows.append([req, tier, phase, len(g), gated_n, med_s, max_s, cov_s])
        lines.extend(
            _md_table(
                ["request", "tier", "phase", "rows", "gated", "median APE (%)", "max APE (%)", "coverage (%)"],
                rows,
            )
        )
        lines.append("")

    lines.extend(["### Calibrated vs blind per family (Lockbox 6)", ""])
    l6_fam_rows: list[list[Any]] = []
    for fam, g in l6_energy.groupby("family", sort=True):
        spec_blind = g[(g["request"] == "spec") & (g["tier"] == "blind-supported")]
        timed_cal = g[(g["request"] == "timed") & (g["tier"] == "calibrated")]
        l6_fam_rows.append([fam, *_tier_pair_stats(spec_blind), *_tier_pair_stats(timed_cal)])
    lines.extend(
        _md_table(
            [
                "family",
                "spec blind n", "spec blind median APE (%)", "spec blind max APE (%)",
                "timed cal n", "timed cal median APE (%)", "timed cal max APE (%)",
            ],
            l6_fam_rows,
        )
    )

    lines.extend(["", "### Calibrated vs blind per model and phase (LLM holdout)", ""])
    lm_mod_rows: list[list[Any]] = []
    for (model, phase), g in lm_energy.groupby(["model", "phase"], sort=True):
        spec_blind = g[(g["request"] == "spec") & (g["tier"] == "blind-supported")]
        timed_cal = g[(g["request"] == "timed") & (g["tier"] == "calibrated")]
        lm_mod_rows.append([model, phase, *_tier_pair_stats(spec_blind), *_tier_pair_stats(timed_cal)])
    lines.extend(
        _md_table(
            [
                "model", "phase",
                "spec blind n", "spec blind median APE (%)", "spec blind max APE (%)",
                "timed cal n", "timed cal median APE (%)", "timed cal max APE (%)",
            ],
            lm_mod_rows,
        )
    )

    lines.extend(["", "### Missions", ""])
    mis_rows: list[list[Any]] = []
    for (holdout, mission, req), g in missions.groupby(["holdout", "mission", "request"], sort=True):
        cells_n = int(g["cell_id"].dropna().astype(str).loc[lambda s: s != ""].nunique())
        med_s, max_s, cov_s = _energy_stats(g)
        hw = g["half_width_rel"].dropna()
        hw_s = _fmt_pct1(hw.median()) if not hw.empty else ""
        mis_rows.append([holdout, mission, req, _join_distinct(g["tier"]), _join_distinct(g["role"]), cells_n, med_s, max_s, cov_s, hw_s])
    lines.extend(
        _md_table(
            [
                "holdout", "mission", "request", "tier", "role", "cells",
                "median APE (%)", "max APE (%)", "coverage (%)", "median half-width (%)",
            ],
            mis_rows,
        )
    )
    return lines


def render_peaks_section(peaks: pd.DataFrame) -> list[str]:
    """Render Section 6: Peaks (confirmatory)."""
    lines: list[str] = ["## Peaks (confirmatory)", ""]
    summary_rows: list[list[Any]] = []
    for (holdout, group, req, tier), g in peaks.groupby(["holdout", "group", "request", "tier"], sort=True):
        gated = g[g["role"] == "gated"]
        gated_n = len(gated)
        if gated_n > 0:
            cov = _to_bool_series(gated["covered"]).dropna()
            cov_s = _fmt_pct1(cov.astype(float).mean()) if not cov.empty else ""
        else:
            cov_s = ""
        summary_rows.append([holdout, group, req, tier, len(g), gated_n, cov_s])
    lines.extend(
        _md_table(
            ["holdout", "group", "request", "tier", "rows", "gated", "gated coverage (%)"],
            summary_rows,
        )
    )

    lines.extend(["", "### Gated peak misses", ""])
    cov_bool = _to_bool_series(peaks["covered"])
    misses = peaks[(peaks["role"] == "gated") & (cov_bool == False)].copy()
    if misses.empty:
        lines.append("_none_")
    else:
        misses = misses.sort_values(["id", "cell_id", "request", "tier"], kind="mergesort")
        miss_rows: list[list[Any]] = []
        for _, r in misses.iterrows():
            pred_w = float(r["pred_peak_W"])
            meas_w = float(r["meas_peak_W"])
            over = (meas_w / pred_w - 1.0) if pred_w != 0 else float("nan")
            miss_rows.append(
                [
                    r["cell_id"],
                    r["id"],
                    r["request"],
                    r["tier"],
                    _fmt_w(pred_w),
                    _fmt_w(meas_w),
                    _fmt_pct2(over),
                ]
            )
        lines.extend(
            _md_table(
                ["cell_id", "id", "request", "tier", "pred_peak_W", "meas_peak_W", "over (%)"],
                miss_rows,
            )
        )
    return lines


def render_refusals_section(l6_refusals: pd.DataFrame, lm_refusals: pd.DataFrame) -> list[str]:
    """Render Section 7: Refusals and what they avoided (exploratory)."""
    lines: list[str] = ["## Refusals and what they avoided (exploratory)", ""]
    for title, df in (("Lockbox 6", l6_refusals), ("LLM holdout", lm_refusals)):
        lines.extend([f"### {title}", ""])
        if df.empty:
            lines.extend(["_none_", ""])
            continue
        sum_rows: list[list[Any]] = []
        for req, g in df.groupby("request", sort=True):
            ape = g["ape_unrestricted"].dropna()
            med_s = _fmt_pct1(ape.median()) if not ape.empty else ""
            max_s = _fmt_pct1(ape.max()) if not ape.empty else ""
            sum_rows.append([req, len(g), med_s, max_s])
        lines.extend(_md_table(["request", "refused", "median unrestricted APE (%)", "max unrestricted APE (%)"], sum_rows))
        lines.append("")

        ordered = df.sort_values(["id", "request"], kind="mergesort")
        detail_rows = [
            [
                r["id"],
                r["request"],
                r["reason"],
                _fmt_sig4(r["truth"]),
                _fmt_sig4(r["pred_unrestricted"]),
                _fmt_pct1(r["ape_unrestricted"]),
            ]
            for _, r in ordered.iterrows()
        ]
        lines.extend(
            _md_table(
                ["id", "request", "reason", "truth", "pred_unrestricted", "ape_unrestricted (%)"],
                detail_rows,
            )
        )
        lines.append("")
    if lines[-1] == "":
        lines.pop()
    return lines


def render_wide_band_section(l6_energy: pd.DataFrame, lm_energy: pd.DataFrame) -> list[str]:
    """Render Section 8: Wide-band coverage (exploratory)."""
    lines: list[str] = ["## Wide-band coverage (exploratory)", ""]
    rows: list[list[Any]] = []
    for name, df in (("lockbox6", l6_energy), ("lmhold", lm_energy)):
        wide = df[df["tier"] == "wide"]
        for req, g in wide.groupby("request", sort=True):
            cov = _to_bool_series(g["covered"]).dropna()
            n_eval = int(len(cov))
            n_true = int((cov == True).sum())
            cov_s = _fmt_pct1(n_true / n_eval) if n_eval > 0 else ""
            rows.append([name, req, len(g), f"{n_true}/{n_eval}", cov_s])
    if not rows:
        lines.append("_none_")
    else:
        lines.extend(_md_table(["holdout", "request", "rows", "covered", "coverage (%)"], rows))
    return lines


def render_cross_day_section(cross_day_df: pd.DataFrame, timing_cal: dict[str, Any]) -> list[str]:
    """Render Section 9: Cross-day timing spread."""
    lines: list[str] = ["## Cross-day timing spread", ""]
    cd_rows: list[list[Any]] = []
    for pair_id, g in cross_day_df.groupby("pair", sort=True):
        dir1_name = Path(str(g["dir1"].iloc[0])).name
        dir2_name = Path(str(g["dir2"].iloc[0])).name
        spread = g["spread"].dropna()
        med_s = _fmt_pct2(spread.median()) if not spread.empty else ""
        p90_s = _fmt_pct2(spread.quantile(P90_QUANTILE)) if not spread.empty else ""
        max_s = _fmt_pct2(spread.max()) if not spread.empty else ""
        cd_rows.append([pair_id, dir1_name, dir2_name, len(g), med_s, p90_s, max_s])
    lines.extend(
        _md_table(
            ["pair", "dir1", "dir2", "n", "median spread (%)", "p90 spread (%)", "max spread (%)"],
            cd_rows,
        )
    )

    lines.extend(["", "### P7 timing calibration", ""])
    tr_val = timing_cal["transfer_rel"]
    tr_str = "none" if tr_val is None else _fmt_pct2(tr_val)
    lines.extend(
        _md_table(
            ["method", "scale", "offset_ms", "rel (%)", "transfer_rel (%)", "n"],
            [
                [
                    timing_cal["method"],
                    _fmt_sig4(timing_cal["scale"]),
                    _fmt_sig4(timing_cal["offset_ms"]),
                    _fmt_pct2(timing_cal["rel"]),
                    tr_str,
                    timing_cal["n"],
                ]
            ],
        )
    )

    cal_cd = timing_cal.get("cross_day", [])
    lines.extend(["", "### Calibration cross-day summary", ""])
    if not cal_cd:
        lines.append("_none_")
    else:
        cal_cd_rows = [
            [", ".join(Path(str(d)).name for d in item["dirs"]), item["n"], _fmt_pct2(item["p90"])]
            for item in cal_cd
        ]
        lines.extend(_md_table(["dirs", "n", "p90 (%)"], cal_cd_rows))
    return lines


def render_lm_timing_section(lm_timing_cal: dict[str, Any]) -> list[str]:
    """Render Section 10: LM timing calibration."""
    lines: list[str] = [
        "## LM timing calibration",
        "",
        f"Method: `{lm_timing_cal['method']}`",
        "",
    ]
    modes = lm_timing_cal["modes"]
    ordered_modes = [m for m in ("prefill", "decode") if m in modes] + sorted(
        m for m in modes if m not in ("prefill", "decode")
    )
    rows: list[list[Any]] = []
    for mode in ordered_modes:
        d = modes[mode]
        if d is None:
            rows.append([mode, "", "", "", "", "", ""])
        else:
            rows.append(
                [
                    mode,
                    _fmt_sig4(d["scale"]),
                    _fmt_sig4(d["offset_ms"]),
                    _fmt_pct2(d["rel"]),
                    d["n"],
                    _fmt_pct2(d["lolo_median"]),
                    _fmt_pct2(d["lolo_max"]),
                ]
            )
    lines.extend(
        _md_table(
            ["mode", "scale", "offset_ms", "rel (%)", "n", "lolo_median (%)", "lolo_max (%)"],
            rows,
        )
    )
    return lines


def render_camera_fault_section(
    f_l6_energy: pd.DataFrame,
    c_l6_energy: pd.DataFrame,
    f_lm_energy: pd.DataFrame,
    c_lm_energy: pd.DataFrame,
    f_missions: pd.DataFrame,
    c_missions: pd.DataFrame,
    f_peaks: pd.DataFrame,
    c_peaks: pd.DataFrame,
) -> list[str]:
    """Render Section 11: The camera fault: first run vs re-measurement (exploratory)."""
    lines: list[str] = [
        "## The camera fault: first run vs re-measurement (exploratory)",
        "",
        "### Energy",
        "",
    ]

    truth_rows: list[list[Any]] = []
    gated_rows: list[list[Any]] = []
    for name, f_df, c_df in (("lockbox6", f_l6_energy, c_l6_energy), ("lmhold", f_lm_energy, c_lm_energy)):
        joined = pd.merge(c_df, f_df, on=["id", "request", "phase"], how="inner", suffixes=("_c", "_f"))
        distinct = joined.drop_duplicates(subset=["id", "phase"])
        valid_t = distinct[(distinct["truth_f"].notna()) & (distinct["truth_f"] != 0) & (distinct["truth_c"].notna())]
        if valid_t.empty:
            truth_rows.append([name, 0, "", "", ""])
        else:
            chg = valid_t["truth_c"] / valid_t["truth_f"] - 1.0
            truth_rows.append([name, len(valid_t), _fmt_pct2(chg.median()), _fmt_pct2(chg.min()), _fmt_pct2(chg.max())])

        gated_c = joined[joined["role_c"] == "gated"]
        for (req, tier, phase), g in gated_c.groupby(["request", "tier_c", "phase"], sort=True):
            ape_f = g["ape_f"].dropna()
            ape_c = g["ape_c"].dropna()
            med_f = _fmt_pct1(ape_f.median()) if not ape_f.empty else ""
            med_c = _fmt_pct1(ape_c.median()) if not ape_c.empty else ""
            max_f = _fmt_pct1(ape_f.max()) if not ape_f.empty else ""
            max_c = _fmt_pct1(ape_c.max()) if not ape_c.empty else ""
            cov_f_s = _to_bool_series(g.loc[ape_f.index, "covered_f"]).dropna() if not ape_f.empty else pd.Series(dtype=float)
            cov_c_s = _to_bool_series(g.loc[ape_c.index, "covered_c"]).dropna() if not ape_c.empty else pd.Series(dtype=float)
            cov_f = _fmt_pct1(cov_f_s.astype(float).mean()) if not cov_f_s.empty else ""
            cov_c = _fmt_pct1(cov_c_s.astype(float).mean()) if not cov_c_s.empty else ""
            gated_rows.append(
                [name, req, tier, phase, len(g), f"{med_f} → {med_c}", f"{max_f} → {max_c}", f"{cov_f} → {cov_c}"]
            )

    lines.extend(
        _md_table(
            ["holdout", "distinct (id, phase)", "median truth change (%)", "min truth change (%)", "max truth change (%)"],
            truth_rows,
        )
    )
    lines.append("")
    lines.extend(
        _md_table(
            ["holdout", "request", "tier", "phase", "gated in C", "median APE F → C (%)", "max APE F → C (%)", "coverage F → C (%)"],
            gated_rows,
        )
    )

    lines.extend(["", "### Missions", ""])
    c_mis = c_missions.copy()
    c_mis["f_cell_id"] = c_mis["cell_id"].fillna("").astype(str).str.replace("_m2_r", "_r", regex=False)
    f_mis_valid = f_missions[f_missions["cell_id"].notna() & (f_missions["cell_id"].astype(str).str.strip() != "")].copy()
    m_joined = pd.merge(
        c_mis,
        f_mis_valid,
        left_on=["f_cell_id", "request"],
        right_on=["cell_id", "request"],
        how="left",
        suffixes=("_c", "_f"),
    )
    mis_rows: list[list[Any]] = []
    for (holdout, mission, req), g in m_joined.groupby(["holdout_c", "mission_c", "request"], sort=True):
        valid_f = g[g["truth_J_f"].notna()]
        c_ape = g["ape_c"].dropna()
        c_med = _fmt_pct1(c_ape.median()) if not c_ape.empty else ""
        c_cov_b = _to_bool_series(g.loc[c_ape.index, "covered_c"]).dropna() if not c_ape.empty else pd.Series(dtype=float)
        c_cov = _fmt_pct1(c_cov_b.astype(float).mean()) if not c_cov_b.empty else ""
        if valid_f.empty:
            mis_rows.append([holdout, mission, req, "—", f"— → {c_med}", f"— → {c_cov}"])
        else:
            cells = valid_f.drop_duplicates(subset=["cell_id_c"])
            valid_t = cells[(cells["truth_J_f"] != 0) & (cells["truth_J_c"].notna())]
            tchg_s = _fmt_pct2((valid_t["truth_J_c"] / valid_t["truth_J_f"] - 1.0).median()) if not valid_t.empty else ""
            f_ape = valid_f["ape_f"].dropna()
            f_med = _fmt_pct1(f_ape.median()) if not f_ape.empty else ""
            f_cov_b = _to_bool_series(valid_f.loc[f_ape.index, "covered_f"]).dropna() if not f_ape.empty else pd.Series(dtype=float)
            f_cov = _fmt_pct1(f_cov_b.astype(float).mean()) if not f_cov_b.empty else ""
            vc_ape = valid_f["ape_c"].dropna()
            vc_med = _fmt_pct1(vc_ape.median()) if not vc_ape.empty else ""
            vc_cov_b = _to_bool_series(valid_f.loc[vc_ape.index, "covered_c"]).dropna() if not vc_ape.empty else pd.Series(dtype=float)
            vc_cov = _fmt_pct1(vc_cov_b.astype(float).mean()) if not vc_cov_b.empty else ""
            mis_rows.append([holdout, mission, req, tchg_s, f"{f_med} → {vc_med}", f"{f_cov} → {vc_cov}"])
    lines.extend(
        _md_table(
            ["holdout", "mission", "request", "truth change (%)", "APE median F → C (%)", "covered F → C (%)"],
            mis_rows,
        )
    )

    lines.extend(["", "### Peaks", ""])
    c_pk = c_peaks.copy()
    c_pk["f_cell_id"] = c_pk["cell_id"].fillna("").astype(str).str.replace("_m2_r", "_r", regex=False)
    f_pk_valid = f_peaks[f_peaks["cell_id"].notna() & (f_peaks["cell_id"].astype(str).str.strip() != "")].copy()
    pk_joined = pd.merge(
        c_pk,
        f_pk_valid,
        left_on=["f_cell_id", "request"],
        right_on=["cell_id", "request"],
        how="left",
        suffixes=("_c", "_f"),
    )
    pk_rows: list[list[Any]] = []
    for (holdout, req), g in pk_joined.groupby(["holdout_c", "request"], sort=True):
        gated = g[g["role_c"] == "gated"]
        gated_matched = gated[gated["cell_id_f"].notna()]
        if gated_matched.empty:
            misses_s = "—"
            med_s = min_s = max_s = "—"
        else:
            cov_f = _to_bool_series(gated_matched["covered_f"]).dropna()
            cov_c = _to_bool_series(gated_matched["covered_c"]).dropna()
            misses_f = int((cov_f == False).sum())
            misses_c = int((cov_c == False).sum())
            misses_s = f"{misses_f} → {misses_c}"
            cells = gated_matched.drop_duplicates(subset=["cell_id_c"])
            valid_p = cells[
                (cells["meas_peak_W_f"] != 0)
                & (cells["meas_peak_W_f"].notna())
                & (cells["meas_peak_W_c"].notna())
            ]
            if valid_p.empty:
                med_s = min_s = max_s = "—"
            else:
                chg = valid_p["meas_peak_W_c"] / valid_p["meas_peak_W_f"] - 1.0
                med_s = _fmt_pct2(chg.median())
                min_s = _fmt_pct2(chg.min())
                max_s = _fmt_pct2(chg.max())
        pk_rows.append([holdout, req, len(gated), len(gated_matched), misses_s, med_s, min_s, max_s])
    lines.extend(
        _md_table(
            [
                "holdout", "request", "gated rows (C)", "with a first-run match", "misses F → C (matched)",
                "median peak change (%, matched)", "min peak change (%, matched)", "max peak change (%, matched)",
            ],
            pk_rows,
        )
    )
    return lines


def render_open_items_section(open_items_text: str | None) -> list[str]:
    """Render Section 12: Open items."""
    body = open_items_text.rstrip() if open_items_text is not None else "_not written yet_"
    return ["## Open items", "", body]


def _validate_camcheck(data: dict[str, Any], path: Path) -> None:
    for role in ("new", "train"):
        items = data[role]
        if not isinstance(items, list):
            raise ReportError(f"{path}: '{role}' must be a list")
        for item in items:
            if not isinstance(item, dict):
                raise ReportError(f"{path}: '{role}' entries must be objects")
            for k in ("cell_id", "P_phase_W", "passes", "achieved_fps", "baseline_W"):
                if k not in item:
                    raise ReportError(f"{path}: '{role}' entry missing key '{k}'")


def _validate_calibrations(p7_cal: dict[str, Any], p7_path: Path, lm_cal: dict[str, Any], lm_path: Path) -> None:
    if not isinstance(p7_cal["cross_day"], list):
        raise ReportError(f"{p7_path}: 'cross_day' must be a list")
    for item in p7_cal["cross_day"]:
        if not isinstance(item, dict):
            raise ReportError(f"{p7_path}: 'cross_day' entries must be objects")
        for k in ("dirs", "n", "p90"):
            if k not in item:
                raise ReportError(f"{p7_path}: 'cross_day' entry missing key '{k}'")
    modes = lm_cal["modes"]
    if not isinstance(modes, dict):
        raise ReportError(f"{lm_path}: 'modes' must be an object")
    for mode, entry in modes.items():
        if entry is None:
            continue
        if not isinstance(entry, dict):
            raise ReportError(f"{lm_path}: mode '{mode}' must be an object")
        for k in ("scale", "offset_ms", "rel", "n", "lolo_median", "lolo_max"):
            if k not in entry:
                raise ReportError(f"{lm_path}: mode '{mode}' missing key '{k}'")


def generate_report(
    reports_dir: Path,
    out_path: Path,
    host_experiment: Path,
    first_run_fn: Callable[[Path], tuple[list[dict[str, str]] | None, str | None]] = run_first_run_battery_ready,
) -> str:
    """Read all inputs, validate, render all 12 sections, write to a temporary file in out_path's directory, and os.replace it onto out_path; on any failure, leave an existing out_path untouched and leave no temporary file behind."""
    r_dir = Path(reports_dir)
    c_dir = r_dir / "rerun"
    f_dir = r_dir

    exp_text = _read_text_required(Path(host_experiment))
    rail_threshold, rail_threshold_str = parse_rail_threshold(exp_text, str(host_experiment))

    l6_md_lines = _read_text_required(c_dir / "lockbox6.md").splitlines()
    if not l6_md_lines or not l6_md_lines[0].strip():
        raise ReportError(f"{c_dir / 'lockbox6.md'}: missing header line 1")
    header_line = l6_md_lines[0]

    l6_meta = _read_json_required(c_dir / "lockbox6_score_meta.json", ("label",))
    lm_meta = _read_json_required(c_dir / "lmhold_score_meta.json", ("label",))
    battery_text = _read_text_required(c_dir / "battery_ready.txt")
    camcheck_path = c_dir / "camcheck.json"
    camcheck = _read_json_required(
        camcheck_path,
        ("new", "train", "mean_new_W", "mean_train_W", "rel", "threshold", "verdict", "rule"),
    )
    _validate_camcheck(camcheck, camcheck_path)

    chain_path = c_dir / "chain_log.txt"
    chain_text = _read_text_required(chain_path)
    rail_checks, group_outcomes, ungrouped_fails = parse_chain_log(chain_text, rail_threshold, str(chain_path))

    c_l6_energy = _read_csv_required(c_dir / "lockbox6_energy.csv", L6_ENERGY_COLS)
    f_l6_energy = _read_csv_required(f_dir / "lockbox6_energy.csv", L6_ENERGY_COLS)
    c_lm_energy = _read_csv_required(c_dir / "lmhold_energy.csv", LM_ENERGY_COLS)
    f_lm_energy = _read_csv_required(f_dir / "lmhold_energy.csv", LM_ENERGY_COLS)

    c_l6_missions = _read_csv_required(c_dir / "lockbox6_missions.csv", MISSION_COLS)
    c_lm_missions = _read_csv_required(c_dir / "lmhold_missions.csv", MISSION_COLS)
    f_l6_missions = _read_csv_required(f_dir / "lockbox6_missions.csv", MISSION_COLS)
    f_lm_missions = _read_csv_required(f_dir / "lmhold_missions.csv", MISSION_COLS)

    c_l6_peaks = _read_csv_required(c_dir / "lockbox6_peaks.csv", PEAK_COLS)
    c_lm_peaks = _read_csv_required(c_dir / "lmhold_peaks.csv", PEAK_COLS)
    f_l6_peaks = _read_csv_required(f_dir / "lockbox6_peaks.csv", PEAK_COLS)
    f_lm_peaks = _read_csv_required(f_dir / "lmhold_peaks.csv", PEAK_COLS)

    c_l6_refusals = _read_csv_required(c_dir / "lockbox6_refusals.csv", REFUSAL_COLS)
    c_lm_refusals = _read_csv_required(c_dir / "lmhold_refusals.csv", REFUSAL_COLS)

    cross_day_df = _read_csv_required(r_dir / "p7" / "cross_day.csv", CROSS_DAY_COLS)
    p7_cal_path = r_dir / "p7" / "timing_calibration_p7.json"
    p7_cal = _read_json_required(
        p7_cal_path, ("method", "scale", "offset_ms", "rel", "transfer_rel", "n", "cross_day")
    )
    lm_cal_path = r_dir / "p7" / "lm_timing_calibration.json"
    lm_cal = _read_json_required(lm_cal_path, ("method", "modes"))
    _validate_calibrations(p7_cal, p7_cal_path, lm_cal, lm_cal_path)

    open_items_path = r_dir / "phase7_open_items.md"
    open_items_text = open_items_path.read_text(encoding="utf-8") if open_items_path.is_file() else None

    conf_battery = parse_battery_ready(battery_text)
    first_battery, first_err = first_run_fn(f_dir)

    c_missions = pd.concat([c_l6_missions, c_lm_missions], ignore_index=True)
    f_missions = pd.concat([f_l6_missions, f_lm_missions], ignore_index=True)
    c_peaks = pd.concat([c_l6_peaks, c_lm_peaks], ignore_index=True)
    f_peaks = pd.concat([f_l6_peaks, f_lm_peaks], ignore_index=True)

    sections = [
        render_header_section(header_line, str(l6_meta["label"]), str(lm_meta["label"])),
        render_rules_section(rail_checks, group_outcomes, camcheck, rail_threshold_str, ungrouped_fails),
        render_battery_ready_section(conf_battery, first_battery, first_err),
        render_composition_section(c_l6_energy, c_lm_energy, c_missions),
        render_energy_accuracy_section(c_l6_energy, c_lm_energy, c_missions),
        render_peaks_section(c_peaks),
        render_refusals_section(c_l6_refusals, c_lm_refusals),
        render_wide_band_section(c_l6_energy, c_lm_energy),
        render_cross_day_section(cross_day_df, p7_cal),
        render_lm_timing_section(lm_cal),
        render_camera_fault_section(
            f_l6_energy, c_l6_energy,
            f_lm_energy, c_lm_energy,
            f_missions, c_missions,
            f_peaks, c_peaks,
        ),
        render_open_items_section(open_items_text),
    ]

    report_text = "\n\n".join("\n".join(sec) for sec in sections) + "\n"
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(out.parent),
        prefix=f".{out.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        try:
            fh = os.fdopen(fd, "w", encoding="utf-8")
        except BaseException:
            os.close(fd)
            raise
        with fh:
            fh.write(report_text)
        os.replace(tmp_path, out)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return report_text


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--reports",
        default=None,
        help="Path to reports/r7 directory (default: analytics/reports/r7)",
    )
    ap.add_argument(
        "--out",
        default=None,
        help="Output markdown path (default: analytics/reports/r7/phase7_report.md)",
    )
    ap.add_argument(
        "--host-experiment",
        default=None,
        help="Path to host/experiment.py (default: ../host/experiment.py relative to analytics/)",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    reports_dir = Path(args.reports) if args.reports is not None else DEFAULT_REPORTS
    out_path = Path(args.out) if args.out is not None else DEFAULT_OUT
    host_exp = Path(args.host_experiment) if args.host_experiment is not None else DEFAULT_HOST_EXPERIMENT
    try:
        generate_report(reports_dir, out_path, host_exp)
        return 0
    except (ReportError, OSError, ValueError) as exc:
        msg = " ".join(str(exc).splitlines()).strip()
        print(f"error: {msg}", file=sys.stderr)
        return 1
    except Exception as exc:
        msg = " ".join(str(exc).splitlines()).strip()
        print(f"error: {type(exc).__name__}: {msg}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
