"""Tests for analytics/scripts/phase7_report.py (TDD: synthetic fixtures + read-only real files)."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

import settings

ANALYTICS_DIR = settings.HERE
SCRIPT_PATH = ANALYTICS_DIR / "scripts" / "phase7_report.py"
REAL_REPORTS = ANALYTICS_DIR / "reports" / "r7"
REAL_EXPERIMENT = ANALYTICS_DIR.parent / "host" / "experiment.py"


def load_phase7_report():
    """Import analytics/scripts/phase7_report.py directly via importlib."""
    spec = importlib.util.spec_from_file_location("phase7_report", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["phase7_report"] = mod
    spec.loader.exec_module(mod)
    return mod


L6_ENERGY_COLS = [
    "holdout", "id", "config_key", "model", "imgsz", "quant", "cpu_mhz",
    "family", "seen_family", "group", "request", "phase", "tier", "quote_tier",
    "role", "pred", "lo", "hi", "truth", "ape", "covered", "n_cells",
    "reason", "p7_2_status", "pred_unrestricted", "ape_unrestricted",
    "covered_unrestricted",
]
LM_ENERGY_COLS = [
    "holdout", "id", "config_key", "model", "quant", "seq", "gen", "cpu_mhz",
    "group", "request", "phase", "tier", "quote_tier", "role", "pred", "lo",
    "hi", "truth", "ape", "covered", "n_cells", "reason", "p7_2_status",
    "pred_unrestricted", "ape_unrestricted", "covered_unrestricted",
]
MISSION_COLS = [
    "holdout", "mission", "cell_id", "group", "request", "tier", "quote_tier",
    "role", "pred_J", "lo_J", "hi_J", "truth_J", "ape", "covered",
    "half_width_rel", "complete", "flags", "p7_2_status",
]
PEAK_COLS = [
    "holdout", "cell_id", "id", "group", "request", "tier", "role",
    "pred_peak_W", "meas_peak_W", "covered", "p7_2_status",
]
REFUSAL_COLS = [
    "kind", "holdout", "id", "cell_id", "request", "tier", "reason",
    "truth", "pred_unrestricted", "ape_unrestricted",
]
CROSS_DAY_COLS = [
    "pair", "dir1", "dir2", "model", "imgsz", "quant", "clock_mhz",
    "t1_ms", "t2_ms", "spread",
]


def _make_synth_env(
    tmp_path: Path,
    *,
    camcheck_verdict: str = "equivalent",
    empty_refusals: bool = False,
    with_open_items: bool = False,
) -> tuple[Path, Path]:
    """Create a complete minimal synthetic reports/r7 tree and host/experiment.py."""
    reports = tmp_path / "reports" / "r7"
    rerun = reports / "rerun"
    p7 = reports / "p7"
    rerun.mkdir(parents=True)
    p7.mkdir(parents=True)

    exp_py = tmp_path / "host" / "experiment.py"
    exp_py.parent.mkdir(parents=True)
    exp_py.write_text(
        "# synthetic experiment config\n"
        "RAIL_3V3_MAX_A = 0.25\n"
    )

    (rerun / "lockbox6.md").write_text(
        "prereg_commit abc123 plan docs/plan.md protocol_commit def456\n\n# Lockbox 6\n"
    )
    (rerun / "lockbox6_score_meta.json").write_text(
        json.dumps({"label": "confirmatory: lockbox6 label"})
    )
    (rerun / "lmhold_score_meta.json").write_text(
        json.dumps({"label": "confirmatory: lmhold label"})
    )

    (rerun / "battery_ready.txt").write_text(
        "Unrelated intro line\n"
        "G-cal    FAIL  worst 15.5 % vs <= 12.50 % (n 21); P7-2 status of the rows: nominal 33  [BATTERY_READY_CALIBRATED]\n"
        "G-band   PASS  coverage 100 % (>= 80 %), median half-width 2.6 % (<= 8.3 %) (n 9)  [BATTERY_READY_CALIBRATED]\n"
        "G-peak   FAIL  coverage 82 % (>= 90 %) (n 51)  [BATTERY_READY_CALIBRATED]\n"
        "BATTERY_READY_CALIBRATED: false\n"
        "G-blind  PASS  worst 22.4 % vs <= 25.00 % (n 6)  [BATTERY_READY_CORE]\n"
        "BATTERY_READY_CORE: true\n"
        "G-blind  FAIL  not evaluable: vit  [BATTERY_READY_VIT]\n"
        "BATTERY_READY_VIT: false\n"
        "G-blind  FAIL  not evaluable: llm  [BATTERY_READY_LLM]\n"
        "BATTERY_READY_LLM: false\n"
        "Trailing comment ignored\n"
    )

    (rerun / "camcheck.json").write_text(
        json.dumps(
            {
                "new": [
                    {"cell_id": "cam_m2_r00", "P_phase_W": 5.060, "passes": True, "achieved_fps": 15.003, "baseline_W": 4.860},
                    {"cell_id": "cam_m2_r01", "P_phase_W": 5.000, "passes": True, "achieved_fps": 15.002, "baseline_W": 4.790},
                ],
                "train": [
                    {"cell_id": "cam_r00", "P_phase_W": 4.960, "passes": True, "achieved_fps": 15.003, "baseline_W": 4.740},
                    {"cell_id": "cam_r01", "P_phase_W": 4.940, "passes": True, "achieved_fps": 15.002, "baseline_W": 4.710},
                ],
                "mean_new_W": 5.030,
                "mean_train_W": 4.950,
                "rel": 0.01616,
                "threshold": 0.03,
                "verdict": camcheck_verdict,
                "rule": "Ruling 109 rule 5: equivalent iff rel <= 3 %",
            }
        )
    )

    # 3 rail checks (including one == 0.25 at threshold), 2 groups, one -> fail line per group
    (rerun / "chain_log.txt").write_text(
        "2026-12-06T00:31:56-05:00 chain: 3V3_SYS median 0.15000000 A (before g1)\n"
        "[matrix] 2 cells pending in 1 rounds\n"
        "[cell] cell_a -> ok in 10.0 s\n"
        "[cell] cell_b -> fail stage=timeout\n"
        "2026-12-06T00:34:53-05:00 chain: g1 rc=1 2026-12-06 00:34:53,513 [matrix] done: {'cells': 2, 'ok': 1, 'aborted': None}\n"
        "2026-12-06T00:35:03-05:00 chain: 3V3_SYS median 0.25000000 A (before g2)\n"
        "[matrix] 2 cells pending in 1 rounds\n"
        "[cell] cell_c -> ok in 12.0 s\n"
        "[cell] cell_d -> fail stage=oom\n"
        "2026-12-06T00:36:00-05:00 chain: g2 rc=1 2026-12-06 00:36:00,100 [matrix] done: {'cells': 2, 'ok': 1, 'aborted': None}\n"
        "2026-12-06T00:37:00-05:00 chain: 3V3_SYS median 0.14500000 A (after the last group)\n"
        "2026-12-06T00:37:00-05:00 chain: all done\n"
    )

    # Energy CSVs: lockbox6 (C & F)
    # 3 rows in (spec, blind-supported, infer) to test hand-computed median, max, coverage + NaN ape row
    # Wait: let's put 3 rows for (spec, blind-supported, infer) with 1 NaN ape row, plus 1 refuse, 1 wide, and timed rows
    c_l6_rows = [
        # L01: spec blind-supported, ape 0.10, covered True
        ("lockbox6", "L01", "k1", "resnet101", 224, "fp32", 2000, "resnet", True, "core", "spec", "infer", "blind-supported", "blind-supported", "gated", 900.0, 800.0, 1100.0, 1000.0, 0.10, True, 2, "ok", "", 900.0, 0.10, True),
        # L02: spec blind-supported, ape 0.30, covered False
        ("lockbox6", "L02", "k2", "regnety16", 224, "fp32", 2400, "regnet", True, "core", "spec", "infer", "blind-supported", "blind-supported", "gated", 1300.0, 900.0, 1200.0, 1000.0, 0.30, False, 2, "ok", "", 1300.0, 0.30, False),
        # L03: spec blind-supported, ape NaN, covered False (ignored by coverage!)
        ("lockbox6", "L03", "k3", "effb3", 300, "fp32", 1500, "mobile", True, "core", "spec", "infer", "blind-supported", "blind-supported", "gated", float("nan"), float("nan"), float("nan"), 1000.0, float("nan"), False, 2, "ok", "", float("nan"), float("nan"), False),
        # L08: spec refuse
        ("lockbox6", "L08", "k8", "shuf", 224, "int8-static", 1500, "mobile", True, "core", "spec", "infer", "refuse", "refuse", "exploratory", float("nan"), float("nan"), float("nan"), 300.0, float("nan"), float("nan"), 2, "refuse", "", 330.0, 0.10, True),
        # L11: spec wide (unseen family)
        ("lockbox6", "L11", "k11", "vgg16", 224, "fp32", 1500, "vgg", False, "core", "spec", "infer", "wide", "wide", "exploratory", 1500.0, 1000.0, 2500.0, 2000.0, 0.25, True, 2, "unseen", "", 1500.0, 0.25, True),
        # timed calibrated rows
        ("lockbox6", "L01", "k1", "resnet101", 224, "fp32", 2000, "resnet", True, "core", "timed", "infer", "calibrated", "calibrated", "gated", 980.0, 900.0, 1100.0, 1000.0, 0.02, True, 2, "ok", "nominal", 980.0, 0.02, True),
        ("lockbox6", "L02", "k2", "regnety16", 224, "fp32", 2400, "regnet", True, "core", "timed", "infer", "calibrated", "calibrated", "gated", 1040.0, 950.0, 1150.0, 1000.0, 0.04, True, 2, "ok", "nominal", 1040.0, 0.04, True),
        ("lockbox6", "L03", "k3", "effb3", 300, "fp32", 1500, "mobile", True, "core", "timed", "infer", "calibrated", "calibrated", "gated", 990.0, 900.0, 1100.0, 1000.0, 0.01, True, 2, "ok", "nominal", 990.0, 0.01, True),
        ("lockbox6", "L08", "k8", "shuf", 224, "int8-static", 1500, "mobile", True, "core", "timed", "infer", "refuse", "refuse", "exploratory", float("nan"), float("nan"), float("nan"), 300.0, float("nan"), float("nan"), 2, "refuse", "", 315.0, 0.05, True),
        ("lockbox6", "L11", "k11", "vgg16", 224, "fp32", 1500, "vgg", False, "core", "timed", "infer", "calibrated", "calibrated", "gated", 2020.0, 1800.0, 2200.0, 2000.0, 0.01, True, 2, "ok", "nominal", 2020.0, 0.01, True),
    ]
    f_l6_rows = [
        tuple(list(r[:18]) + [r[18] * 1.1] + [0.20, False] + list(r[21:]))
        for r in c_l6_rows
    ]
    pd.DataFrame(c_l6_rows, columns=L6_ENERGY_COLS).to_csv(rerun / "lockbox6_energy.csv", index=False)
    pd.DataFrame(f_l6_rows, columns=L6_ENERGY_COLS).to_csv(reports / "lockbox6_energy.csv", index=False)

    c_lm_rows = [
        ("lmhold", "H01", "lk1", "danube3-500m", "fp32", 256, 32, 2400, "llm", "spec", "prefill", "blind-supported", "refuse", "exploratory", 150.0, 110.0, 190.0, 160.0, 0.0625, True, 2, "ok", "not applicable", 150.0, 0.0625, True),
        ("lmhold", "H01", "lk1", "danube3-500m", "fp32", 256, 32, 2400, "llm", "spec", "decode", "blind-supported", "refuse", "exploratory", 8000.0, 6000.0, 10000.0, 9000.0, 0.1111, True, 2, "ok", "not applicable", 8000.0, 0.1111, True),
        ("lmhold", "H01", "lk1", "danube3-500m", "fp32", 256, 32, 2400, "llm", "timed", "prefill", "calibrated", "calibrated", "gated", 155.0, 115.0, 195.0, 160.0, 0.03125, True, 2, "ok", "nominal", 155.0, 0.03125, True),
        ("lmhold", "H01", "lk1", "danube3-500m", "fp32", 256, 32, 2400, "llm", "timed", "decode", "calibrated", "calibrated", "gated", 8900.0, 7000.0, 11000.0, 9000.0, 0.01111, True, 2, "ok", "nominal", 8900.0, 0.01111, True),
    ]
    f_lm_rows = [
        tuple(list(r[:17]) + [r[17] * 1.1] + [0.15, True] + list(r[20:]))
        for r in c_lm_rows
    ]
    pd.DataFrame(c_lm_rows, columns=LM_ENERGY_COLS).to_csv(rerun / "lmhold_energy.csv", index=False)
    pd.DataFrame(f_lm_rows, columns=LM_ENERGY_COLS).to_csv(reports / "lmhold_energy.csv", index=False)

    # Missions: M3A (no F cells), M3B (F has _r00, C has _m2_r00)
    c_l6_mis = [
        ("mission3", "M3A", "mission3_M3A_2400_m2_r00", "core", "spec", "blind-supported", "blind-supported", "gated", 2700.0, 2500.0, 2900.0, 2700.0, 0.0, True, 0.05, True, "", ""),
        ("mission3", "M3B", "mission3_M3B_2000_m2_r00", "vit", "spec", "wide", "wide", "exploratory", 10000.0, 9000.0, 12000.0, 10200.0, 0.0196, True, 0.15, True, "", ""),
    ]
    f_l6_mis = [
        ("mission3", "M3A", "", "core", "spec", "blind-supported", "blind-supported", "gated", 2700.0, 2500.0, 2900.0, float("nan"), float("nan"), float("nan"), 0.05, True, "", ""),
        ("mission3", "M3B", "mission3_M3B_2000_r00", "vit", "spec", "wide", "wide", "exploratory", 10000.0, 9000.0, 12000.0, 12000.0, 0.1667, True, 0.15, True, "", ""),
    ]
    c_lm_mis = [
        ("lmgen", "G1", "lmgen_G1_2400_m2_r00", "llm", "timed", "calibrated", "calibrated", "gated", 2000.0, 1800.0, 2200.0, 2000.0, 0.0, True, 0.10, True, "", "nominal"),
    ]
    f_lm_mis = [
        ("lmgen", "G1", "lmgen_G1_2400_r00", "llm", "timed", "calibrated", "calibrated", "gated", 2000.0, 1800.0, 2200.0, 2200.0, 0.0909, False, 0.10, True, "", "nominal"),
    ]
    pd.DataFrame(c_l6_mis, columns=MISSION_COLS).to_csv(rerun / "lockbox6_missions.csv", index=False)
    pd.DataFrame(f_l6_mis, columns=MISSION_COLS).to_csv(reports / "lockbox6_missions.csv", index=False)
    pd.DataFrame(c_lm_mis, columns=MISSION_COLS).to_csv(rerun / "lmhold_missions.csv", index=False)
    pd.DataFrame(f_lm_mis, columns=MISSION_COLS).to_csv(reports / "lmhold_missions.csv", index=False)

    # Peaks: 1 gated uncovered, 1 exploratory uncovered (must NOT be listed), 1 gated covered
    c_l6_peaks = [
        ("lockbox6", "lockbox6_L02_2400_m2_r00", "L02", "core", "spec", "blind-supported", "gated", 10.000, 11.250, False, ""),
        ("lockbox6", "lockbox6_L11_1500_m2_r00", "L11", "core", "spec", "wide", "exploratory", 10.000, 12.000, False, ""),
        ("lockbox6", "lockbox6_L01_2000_m2_r00", "L01", "core", "timed", "calibrated", "gated", 13.000, 12.000, True, "nominal"),
    ]
    f_l6_peaks = [
        ("lockbox6", "lockbox6_L02_2400_r00", "L02", "core", "spec", "blind-supported", "gated", 10.000, 12.500, False, ""),
        ("lockbox6", "lockbox6_L11_1500_r00", "L11", "core", "spec", "wide", "exploratory", 10.000, 13.000, False, ""),
        ("lockbox6", "lockbox6_L01_2000_r00", "L01", "core", "timed", "calibrated", "gated", 13.000, 13.500, False, "nominal"),
    ]
    c_lm_peaks = [
        ("lmhold", "lmhold_H01_2400_m2_r00", "H01", "llm", "timed", "calibrated", "gated", 16.000, 15.000, True, "nominal"),
    ]
    f_lm_peaks = [
        ("lmhold", "lmhold_H01_2400_r00", "H01", "llm", "timed", "calibrated", "gated", 16.000, 16.500, False, "nominal"),
    ]
    pd.DataFrame(c_l6_peaks, columns=PEAK_COLS).to_csv(rerun / "lockbox6_peaks.csv", index=False)
    pd.DataFrame(f_l6_peaks, columns=PEAK_COLS).to_csv(reports / "lockbox6_peaks.csv", index=False)
    pd.DataFrame(c_lm_peaks, columns=PEAK_COLS).to_csv(rerun / "lmhold_peaks.csv", index=False)
    pd.DataFrame(f_lm_peaks, columns=PEAK_COLS).to_csv(reports / "lmhold_peaks.csv", index=False)

    # Refusals
    if empty_refusals:
        pd.DataFrame(columns=REFUSAL_COLS).to_csv(rerun / "lockbox6_refusals.csv", index=False)
    else:
        pd.DataFrame(
            [("energy", "lockbox6", "L08", "", "spec", "refuse", "int8-static", 300.0, 330.0, 0.10)],
            columns=REFUSAL_COLS,
        ).to_csv(rerun / "lockbox6_refusals.csv", index=False)
    pd.DataFrame(columns=REFUSAL_COLS).to_csv(rerun / "lmhold_refusals.csv", index=False)

    # Cross-day & timing calibration JSONs (with absolute paths to verify basename-only printing)
    pd.DataFrame(
        [
            (0, "/abs/path/day1_dir", "/abs/path/day2_dir", "convnextt", 224, "fp32", 2400, 100.0, 101.0, 0.01),
            (0, "/abs/path/day1_dir", "/abs/path/day2_dir", "effb0", 224, "fp32", 2400, 100.0, 102.0, 0.02),
        ],
        columns=CROSS_DAY_COLS,
    ).to_csv(p7 / "cross_day.csv", index=False)

    (p7 / "timing_calibration_p7.json").write_text(
        json.dumps(
            {
                "method": "affine-lomo",
                "scale": 1.01,
                "offset_ms": 0.90,
                "rel": 0.04,
                "transfer_rel": 0.06,
                "n": 88,
                "cross_day": [
                    {"dirs": ["/abs/path/day1_dir", "/abs/path/day2_dir"], "n": 2, "p90": 0.019}
                ],
            }
        )
    )
    (p7 / "lm_timing_calibration.json").write_text(
        json.dumps(
            {
                "method": "affine-lolo",
                "modes": {
                    "prefill": {"scale": 1.007, "offset_ms": 1.2, "rel": 0.011, "n": 30, "lolo_median": 0.004, "lolo_max": 0.018},
                    "decode": {"scale": 1.005, "offset_ms": 4.0, "rel": 0.017, "n": 30, "lolo_median": 0.007, "lolo_max": 0.028},
                },
            }
        )
    )

    if with_open_items:
        (reports / "phase7_open_items.md").write_text("- Open item alpha\n- Open item beta\n")

    return reports, exp_py


def _fake_first_run(_f_dir: Path):
    return [
        {"flag": "BATTERY_READY_CALIBRATED", "gate": "G-cal", "result": "FAIL", "value": "worst 18.9 % vs <= 12.50 % (n 21)"},
        {"flag": "BATTERY_READY_CALIBRATED", "gate": "flag", "result": "false", "value": ""},
    ], None


def test_section_order_header_and_no_abs_paths(tmp_path: Path):
    mod = load_phase7_report()
    reports, exp_py = _make_synth_env(tmp_path, with_open_items=True)
    out = tmp_path / "out.md"
    mod.generate_report(reports, out, exp_py, first_run_fn=_fake_first_run)
    text = out.read_text()
    lines = text.splitlines()
    assert lines[0] == "prereg_commit abc123 plan docs/plan.md protocol_commit def456"
    assert "/abs/path/" not in text
    assert "day1_dir" in text and "day2_dir" in text
    assert "- Open item alpha" in text

    expected_headings = [
        "# R7 Phase 7 report: lockbox 6, mission holdout 3 and the LLM holdout",
        "## Rules outcome (Ruling 109)",
        "## Battery-ready flags (confirmatory)",
        "## Composition actually measured",
        "## Energy accuracy (confirmatory)",
        "## Peaks (confirmatory)",
        "## Refusals and what they avoided (exploratory)",
        "## Wide-band coverage (exploratory)",
        "## Cross-day timing spread",
        "## LM timing calibration",
        "## The camera fault: first run vs re-measurement (exploratory)",
        "## Open items",
    ]
    positions = [text.index(h) for h in expected_headings]
    assert positions == sorted(positions)


def test_rail_table_and_group_outcomes(tmp_path: Path):
    mod = load_phase7_report()
    reports, exp_py = _make_synth_env(tmp_path)
    out = tmp_path / "out.md"
    mod.generate_report(reports, out, exp_py, first_run_fn=_fake_first_run)
    text = out.read_text()

    # Rail checks: 0.15 -> yes, 0.25 (at threshold!) -> no, 0.145 -> yes
    assert "| before g1 | 0.15000000 | yes |" in text
    assert "| before g2 | 0.25000000 | no |" in text
    assert "| after the last group | 0.14500000 | yes |" in text
    # Group outcomes: g1 has 2 cells, 1 ok, 1 failed; g2 has 2 cells, 1 ok, 1 failed
    assert "| g1 | 2 | 1 | 1 |" in text
    assert "| g2 | 2 | 1 | 1 |" in text
    assert "Failed cells outside any group" not in text


def test_camcheck_sentence_equivalent_and_non_equivalent(tmp_path: Path):
    mod = load_phase7_report()
    reports_eq, exp_eq = _make_synth_env(tmp_path / "eq", camcheck_verdict="equivalent")
    out_eq = tmp_path / "eq.md"
    mod.generate_report(reports_eq, out_eq, exp_eq, first_run_fn=_fake_first_run)
    eq_text = out_eq.read_text()
    assert "M3A is gated as frozen" in eq_text

    reports_no, exp_no = _make_synth_env(tmp_path / "no", camcheck_verdict="not equivalent")
    out_no = tmp_path / "no.md"
    mod.generate_report(reports_no, out_no, exp_no, first_run_fn=_fake_first_run)
    no_text = out_no.read_text()
    assert "M3A rows are exploratory" in no_text


def test_gate_parser_all_four_flags_and_ignores_unrelated():
    mod = load_phase7_report()
    sample = (
        "some random header\n"
        "G-cal    FAIL  worst 15.5 % vs <= 12.50 % (n 21)  [BATTERY_READY_CALIBRATED]\n"
        "BATTERY_READY_CALIBRATED: false\n"
        "G-blind  PASS  worst 22.4 % vs <= 25.00 % (n 6)  [BATTERY_READY_CORE]\n"
        "BATTERY_READY_CORE: true\n"
        "G-blind  FAIL  not evaluable: vit  [BATTERY_READY_VIT]\n"
        "BATTERY_READY_VIT: false\n"
        "G-blind  FAIL  not evaluable: llm  [BATTERY_READY_LLM]\n"
        "BATTERY_READY_LLM: false\n"
        "footer noise\n"
    )
    rows = mod.parse_battery_ready(sample)
    flags = {r["flag"] for r in rows}
    assert flags == {
        "BATTERY_READY_CALIBRATED",
        "BATTERY_READY_CORE",
        "BATTERY_READY_VIT",
        "BATTERY_READY_LLM",
    }
    assert len(rows) == 8
    assert rows[0]["gate"] == "G-cal" and rows[0]["result"] == "FAIL"
    assert rows[1]["gate"] == "flag" and rows[1]["result"] == "false"
    assert rows[2]["gate"] == "G-blind" and rows[2]["result"] == "PASS"


def test_energy_grouping_hand_computed_with_nan_ape(tmp_path: Path):
    mod = load_phase7_report()
    reports, exp_py = _make_synth_env(tmp_path)
    out = tmp_path / "out.md"
    mod.generate_report(reports, out, exp_py, first_run_fn=_fake_first_run)
    text = out.read_text()
    # (spec, blind-supported, infer): 3 rows, 3 gated; non-NaN apes are 0.10 and 0.30 -> median 20.0, max 30.0;
    # coverage ignores NaN-ape row (False) -> 1 True out of 2 = 50.0%
    assert "| spec | blind-supported | infer | 3 | 3 | 20.0 | 30.0 | 50.0 |" in text
    # (spec, refuse, infer): 1 row, 0 gated, all NaN ape -> empty cells
    assert "| spec | refuse | infer | 1 | 0 |  |  |  |" in text


def test_missions_fault_mapping_and_missing_first_run(tmp_path: Path):
    mod = load_phase7_report()
    reports, exp_py = _make_synth_env(tmp_path)
    out = tmp_path / "out.md"
    mod.generate_report(reports, out, exp_py, first_run_fn=_fake_first_run)
    text = out.read_text()
    # M3A has no F cells -> — for F
    assert "| mission3 | M3A | spec | — | — → 0.0 | — → 100.0 |" in text
    # M3B maps _m2_r00 -> _r00: truth 12000 -> 10200 (-15.00%), ape 16.7 -> 2.0, cov 100.0 -> 100.0
    assert "| mission3 | M3B | spec | -15.00 | 16.7 → 2.0 | 100.0 → 100.0 |" in text


def test_peak_misses_only_gated_uncovered_and_over_pct(tmp_path: Path):
    mod = load_phase7_report()
    reports, exp_py = _make_synth_env(tmp_path)
    out = tmp_path / "out.md"
    mod.generate_report(reports, out, exp_py, first_run_fn=_fake_first_run)
    text = out.read_text()
    misses_section = text.split("## Peaks (confirmatory)")[1].split("## Refusals")[0]
    # L02 is gated & uncovered: pred 10.000, meas 11.250 -> over % = +12.50 (12.50)
    assert "lockbox6_L02_2400_m2_r00" in misses_section
    assert "| 10.000 | 11.250 | 12.50 |" in misses_section
    # L11 is exploratory uncovered -> must NOT appear in misses table
    assert "lockbox6_L11_1500_m2_r00" not in misses_section


def test_empty_refusals_prints_none(tmp_path: Path):
    mod = load_phase7_report()
    reports, exp_py = _make_synth_env(tmp_path, empty_refusals=True)
    out = tmp_path / "out.md"
    mod.generate_report(reports, out, exp_py, first_run_fn=_fake_first_run)
    text = out.read_text()
    ref_sec = text.split("## Refusals and what they avoided (exploratory)")[1].split("## Wide-band")[0]
    assert "_none_" in ref_sec


def test_absent_open_items_says_not_written_yet(tmp_path: Path):
    mod = load_phase7_report()
    reports, exp_py = _make_synth_env(tmp_path, with_open_items=False)
    out = tmp_path / "out.md"
    mod.generate_report(reports, out, exp_py, first_run_fn=_fake_first_run)
    text = out.read_text()
    assert text.rstrip().endswith("_not written yet_")


def test_determinism_byte_identical(tmp_path: Path):
    mod = load_phase7_report()
    reports, exp_py = _make_synth_env(tmp_path)
    out1 = tmp_path / "r1.md"
    out2 = tmp_path / "r2.md"
    mod.generate_report(reports, out1, exp_py, first_run_fn=_fake_first_run)
    mod.generate_report(reports, out2, exp_py, first_run_fn=_fake_first_run)
    assert out1.read_bytes() == out2.read_bytes()


def test_missing_column_exits_1_with_error_and_no_output(tmp_path: Path):
    reports, exp_py = _make_synth_env(tmp_path)
    l6_path = reports / "rerun" / "lockbox6_energy.csv"
    df = pd.read_csv(l6_path).drop(columns=["ape"])
    df.to_csv(l6_path, index=False)

    out = tmp_path / "should_not_exist.md"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--reports",
            str(reports),
            "--out",
            str(out),
            "--host-experiment",
            str(exp_py),
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    combined = (proc.stderr + proc.stdout).strip()
    assert "error:" in combined
    assert "lockbox6_energy.csv" in combined
    assert "missing required column(s): ape" in combined
    assert not out.exists()


def test_missing_input_file_exits_1_with_error_and_no_output(tmp_path: Path):
    reports, exp_py = _make_synth_env(tmp_path)
    missing_path = reports / "rerun" / "camcheck.json"
    missing_path.unlink()

    out = tmp_path / "should_not_exist.md"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--reports",
            str(reports),
            "--out",
            str(out),
            "--host-experiment",
            str(exp_py),
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    combined = (proc.stderr + proc.stdout).strip()
    assert "error:" in combined
    assert "camcheck.json" in combined
    assert not out.exists()


def test_ungrouped_fail_lines_reported(tmp_path: Path):
    mod = load_phase7_report()
    reports, exp_py = _make_synth_env(tmp_path)
    (reports / "rerun" / "chain_log.txt").write_text(
        "[cell] orphan_before -> fail stage=boot\n"
        "2026-12-06T00:31:56-05:00 chain: 3V3_SYS median 0.15000000 A (before g1)\n"
        "[cell] cell_a -> ok in 10.0 s\n"
        "[cell] cell_b -> fail stage=timeout\n"
        "2026-12-06T00:34:53-05:00 chain: g1 rc=1 2026-12-06 00:34:53,513 [matrix] done: {'cells': 2, 'ok': 1, 'aborted': None}\n"
        "[cell] orphan_between -> fail stage=cleanup\n"
        "2026-12-06T00:35:03-05:00 chain: 3V3_SYS median 0.14500000 A (before g2)\n"
        "[cell] cell_c -> ok in 12.0 s\n"
        "2026-12-06T00:36:00-05:00 chain: g2 rc=0 2026-12-06 00:36:00,100 [matrix] done: {'cells': 1, 'ok': 1, 'aborted': None}\n"
        "2026-12-06T00:37:00-05:00 chain: all done\n"
    )
    out = tmp_path / "out.md"
    mod.generate_report(reports, out, exp_py, first_run_fn=_fake_first_run)
    text = out.read_text()
    rules_sec = text.split("### Group outcomes")[1].split("### Camcheck")[0]
    assert "| g1 | 2 | 1 | 1 |" in rules_sec
    assert "| g2 | 1 | 1 | 0 |" in rules_sec
    assert "Failed cells outside any group: 2 (orphan_before, orphan_between)" in rules_sec


def test_section_11a_lmhold_split_by_phase(tmp_path: Path):
    mod = load_phase7_report()
    reports, exp_py = _make_synth_env(tmp_path)
    out = tmp_path / "out.md"
    mod.generate_report(reports, out, exp_py, first_run_fn=_fake_first_run)
    text = out.read_text()
    sec11_energy = text.split("## The camera fault: first run vs re-measurement (exploratory)")[1].split("### Missions")[0]
    # lmhold timed/calibrated has separate decode and prefill rows (1 gated each)
    assert "| lmhold | timed | calibrated | decode | 1 | 15.0 → 1.1 | 15.0 → 1.1 | 100.0 → 100.0 |" in sec11_energy
    assert "| lmhold | timed | calibrated | prefill | 1 | 15.0 → 3.1 | 15.0 → 3.1 | 100.0 → 100.0 |" in sec11_energy


def test_section_11b_per_request_mission_fault_rows(tmp_path: Path):
    mod = load_phase7_report()
    reports, exp_py = _make_synth_env(tmp_path)
    c_lm_mis = [
        ("lmgen", "G1", "lmgen_G1_2400_m2_r00", "llm", "spec", "blind-supported", "refuse", "exploratory", 2100.0, 1800.0, 2400.0, 2000.0, 0.05, True, 0.12, True, "", "not applicable"),
        ("lmgen", "G1", "lmgen_G1_2400_m2_r00", "llm", "timed", "calibrated", "calibrated", "gated", 2000.0, 1800.0, 2200.0, 2000.0, 0.0, True, 0.10, True, "", "nominal"),
    ]
    f_lm_mis = [
        ("lmgen", "G1", "lmgen_G1_2400_r00", "llm", "spec", "blind-supported", "refuse", "exploratory", 2100.0, 1800.0, 2400.0, 2200.0, 0.04545, True, 0.12, True, "", "not applicable"),
        ("lmgen", "G1", "lmgen_G1_2400_r00", "llm", "timed", "calibrated", "calibrated", "gated", 2000.0, 1800.0, 2200.0, 2200.0, 0.0909, False, 0.10, True, "", "nominal"),
    ]
    pd.DataFrame(c_lm_mis, columns=MISSION_COLS).to_csv(reports / "rerun" / "lmhold_missions.csv", index=False)
    pd.DataFrame(f_lm_mis, columns=MISSION_COLS).to_csv(reports / "lmhold_missions.csv", index=False)

    out = tmp_path / "out.md"
    mod.generate_report(reports, out, exp_py, first_run_fn=_fake_first_run)
    text = out.read_text()
    mis11 = text.split("## The camera fault: first run vs re-measurement (exploratory)")[1].split("### Missions")[1].split("### Peaks")[0]
    # spec: F covered=True (100.0) -> C covered=True (100.0); timed: F covered=False (0.0) -> C covered=True (100.0)
    assert "| lmgen | G1 | spec | -9.09 | 4.5 → 5.0 | 100.0 → 100.0 |" in mis11
    assert "| lmgen | G1 | timed | -9.09 | 9.1 → 0.0 | 0.0 → 100.0 |" in mis11


def test_section_11c_peaks_fault_counts_and_unmatched_dash(tmp_path: Path):
    mod = load_phase7_report()
    reports, exp_py = _make_synth_env(tmp_path)
    c_l6_peaks = [
        # lockbox6 spec: 2 gated rows (1 matched with F miss -> C miss, 1 unmatched), plus 1 exploratory matched (+50.00%)
        ("lockbox6", "lockbox6_L02_2400_m2_r00", "L02", "core", "spec", "blind-supported", "gated", 10.000, 11.250, False, ""),
        ("lockbox6", "lockbox6_L03_1500_m2_r00", "L03", "core", "spec", "blind-supported", "gated", 9.000, 8.500, True, ""),
        ("lockbox6", "lockbox6_L11_1500_m2_r00", "L11", "core", "spec", "wide", "exploratory", 10.000, 15.000, False, ""),
        # mission3 spec: 1 unmatched gated row + 1 matched exploratory row -> 0 gated matched -> all F-dependent cells must print —
        ("mission3", "mission3_M3A_2400_m2_r00", "M3A", "core", "spec", "blind-supported", "gated", 9.000, 8.000, True, ""),
        ("mission3", "mission3_M3B_2000_m2_r00", "M3B", "vit", "spec", "wide", "exploratory", 10.000, 14.000, False, ""),
    ]
    f_l6_peaks = [
        # L02 matched: F=12.500 -> C=11.250 (-10.00%), F covered=False -> C covered=False (1 -> 1)
        ("lockbox6", "lockbox6_L02_2400_r00", "L02", "core", "spec", "blind-supported", "gated", 10.000, 12.500, False, ""),
        # L11 matched (exploratory): F=10.000 -> C=15.000 (+50.00%), excluded from gated-only stats
        ("lockbox6", "lockbox6_L11_1500_r00", "L11", "core", "spec", "wide", "exploratory", 10.000, 10.000, False, ""),
        # M3B matched (exploratory): F=10.000 -> C=14.000 (+40.00%), excluded when no gated rows match
        ("mission3", "mission3_M3B_2000_r00", "M3B", "vit", "spec", "wide", "exploratory", 10.000, 10.000, False, ""),
    ]
    c_lm_peaks = [
        # lmhold spec: 0 gated rows, 1 matched exploratory row -> all F-dependent cells must print —
        ("lmhold", "lmhold_H01_2400_m2_r00", "H01", "llm", "spec", "refuse", "exploratory", 16.000, 12.000, True, "not applicable"),
        ("lmhold", "lmhold_H01_2400_m2_r01", "H01", "llm", "timed", "calibrated", "gated", 16.000, 15.000, True, "nominal"),
    ]
    f_lm_peaks = [
        ("lmhold", "lmhold_H01_2400_r00", "H01", "llm", "spec", "refuse", "exploratory", 16.000, 10.000, False, "not applicable"),
        ("lmhold", "lmhold_H01_2400_r01", "H01", "llm", "timed", "calibrated", "gated", 16.000, 16.500, False, "nominal"),
    ]
    pd.DataFrame(c_l6_peaks, columns=PEAK_COLS).to_csv(reports / "rerun" / "lockbox6_peaks.csv", index=False)
    pd.DataFrame(f_l6_peaks, columns=PEAK_COLS).to_csv(reports / "lockbox6_peaks.csv", index=False)
    pd.DataFrame(c_lm_peaks, columns=PEAK_COLS).to_csv(reports / "rerun" / "lmhold_peaks.csv", index=False)
    pd.DataFrame(f_lm_peaks, columns=PEAK_COLS).to_csv(reports / "lmhold_peaks.csv", index=False)

    out = tmp_path / "out.md"
    mod.generate_report(reports, out, exp_py, first_run_fn=_fake_first_run)
    text = out.read_text()
    peaks11 = text.split("## The camera fault: first run vs re-measurement (exploratory)")[1].split("### Peaks")[1].split("## Open items")[0]
    assert "| holdout | request | gated rows (C) | with a first-run match | misses F → C (matched) | median peak change (%, matched) | min peak change (%, matched) | max peak change (%, matched) |" in peaks11
    assert "| lmhold | spec | 0 | 0 | — | — | — | — |" in peaks11
    assert "| lockbox6 | spec | 2 | 1 | 1 → 1 | -10.00 | -10.00 | -10.00 |" in peaks11
    assert "| mission3 | spec | 1 | 0 | — | — | — | — |" in peaks11


def test_non_empty_refusals_summary(tmp_path: Path):
    mod = load_phase7_report()
    reports, exp_py = _make_synth_env(tmp_path)
    pd.DataFrame(
        [
            ("energy", "lockbox6", "L07", "", "spec", "refuse", "int8-static", 400.0, 440.0, 0.10),
            ("energy", "lockbox6", "L08", "", "spec", "refuse", "int8-static", 300.0, 360.0, 0.20),
            ("energy", "lockbox6", "L10", "", "spec", "refuse", "int8-dynamic", 500.0, 700.0, 0.40),
            ("energy", "lockbox6", "L07", "", "timed", "refuse", "int8-static", 400.0, 420.0, 0.05),
            ("energy", "lockbox6", "L08", "", "timed", "refuse", "int8-static", 300.0, 345.0, 0.15),
        ],
        columns=REFUSAL_COLS,
    ).to_csv(reports / "rerun" / "lockbox6_refusals.csv", index=False)

    out = tmp_path / "out.md"
    mod.generate_report(reports, out, exp_py, first_run_fn=_fake_first_run)
    text = out.read_text()
    ref_sec = text.split("## Refusals and what they avoided (exploratory)")[1].split("## Wide-band")[0]
    # spec: [0.10, 0.20, 0.40] -> median 20.0, max 40.0; timed: [0.05, 0.15] -> median 10.0, max 15.0
    assert "| spec | 3 | 20.0 | 40.0 |" in ref_sec
    assert "| timed | 2 | 10.0 | 15.0 |" in ref_sec


def test_atomic_write_keeps_existing_out_and_leaves_no_temp_file(tmp_path: Path, monkeypatch):
    mod = load_phase7_report()
    reports, exp_py = _make_synth_env(tmp_path)
    out_dir = tmp_path / "out_dir"
    out_dir.mkdir()
    out = out_dir / "existing.md"
    out.write_text("prior report content\n", encoding="utf-8")

    # Failure 1: missing input column before write
    l6_path = reports / "rerun" / "lockbox6_energy.csv"
    pd.read_csv(l6_path).drop(columns=["ape"]).to_csv(l6_path, index=False)
    with pytest.raises(mod.ReportError):
        mod.generate_report(reports, out, exp_py, first_run_fn=_fake_first_run)
    assert out.read_text(encoding="utf-8") == "prior report content\n"
    assert [p.name for p in out_dir.iterdir()] == ["existing.md"]

    # Failure 2: os.replace fails mid-atomic-write -> existing out untouched and temp file cleaned up
    reports2, exp_py2 = _make_synth_env(tmp_path / "ok_case")
    def _boom_replace(_src, _dst):
        raise OSError("simulated replace failure")
    monkeypatch.setattr(os, "replace", _boom_replace)
    with pytest.raises(OSError, match="simulated replace failure"):
        mod.generate_report(reports2, out, exp_py2, first_run_fn=_fake_first_run)
    assert out.read_text(encoding="utf-8") == "prior report content\n"
    assert [p.name for p in out_dir.iterdir()] == ["existing.md"]


def test_main_unexpected_exception_prints_error_and_exits_1(tmp_path: Path, monkeypatch, capsys):
    mod = load_phase7_report()
    def _boom(*_args, **_kwargs):
        raise RuntimeError("unexpected boom")
    monkeypatch.setattr(mod, "generate_report", _boom)
    rc = mod.main(["--reports", str(tmp_path), "--out", str(tmp_path / "o.md"), "--host-experiment", str(tmp_path / "e.py")])
    assert rc == 1
    captured = capsys.readouterr()
    assert captured.err.strip() == "error: RuntimeError: unexpected boom"


def test_tier_and_role_uniqueness_sorted_slash_joined(tmp_path: Path):
    mod = load_phase7_report()
    reports, exp_py = _make_synth_env(tmp_path)
    # Add two rows for M3A spec with different tiers and roles (in unsorted order)
    c_l6_mis = [
        ("mission3", "M3A", "mission3_M3A_2400_m2_r00", "core", "spec", "wide", "wide", "gated", 2700.0, 2500.0, 2900.0, 2700.0, 0.0, True, 0.05, True, "", ""),
        ("mission3", "M3A", "mission3_M3A_2400_m2_r01", "core", "spec", "blind-supported", "blind-supported", "exploratory", 2700.0, 2500.0, 2900.0, 2700.0, 0.0, True, 0.05, True, "", ""),
    ]
    pd.DataFrame(c_l6_mis, columns=MISSION_COLS).to_csv(reports / "rerun" / "lockbox6_missions.csv", index=False)

    out = tmp_path / "out.md"
    mod.generate_report(reports, out, exp_py, first_run_fn=_fake_first_run)
    text = out.read_text()
    comp_mis = text.split("### Missions")[1].split("## Energy accuracy")[0]
    acc_mis = text.split("## Energy accuracy (confirmatory)")[1].split("### Missions")[1].split("## Peaks")[0]
    assert "| mission3 | M3A | 2 | blind-supported / wide | exploratory / gated |" in comp_mis
    assert "| mission3 | M3A | spec | blind-supported / wide | exploratory / gated | 2 |" in acc_mis


def test_real_files_read_only_to_tmp_path(tmp_path: Path):
    out = tmp_path / "phase7_report.md"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--reports",
            str(REAL_REPORTS),
            "--out",
            str(out),
            "--host-experiment",
            str(REAL_EXPERIMENT),
        ],
        cwd=str(ANALYTICS_DIR),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert out.exists()
    text = out.read_text()

    for flag in (
        "BATTERY_READY_CALIBRATED",
        "BATTERY_READY_CORE",
        "BATTERY_READY_VIT",
        "BATTERY_READY_LLM",
    ):
        assert flag in text

    camcheck = json.loads((REAL_REPORTS / "rerun" / "camcheck.json").read_text())
    assert camcheck["verdict"] in text

    mod = load_phase7_report()
    for row in mod.parse_battery_ready((REAL_REPORTS / "rerun" / "battery_ready.txt").read_text()):
        if row["value"]:
            assert row["value"] in text
