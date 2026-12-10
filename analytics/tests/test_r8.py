"""Tests for R8 runner (`r8.py`): pre-registration guard, nested-select, exit checks, rules, and CLI."""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import cli
import lm
import lm_r8
import peaks
import peaks_r8
import r7
import r8
import r8data
import soak_r8

REPO = Path(__file__).resolve().parents[2]
A = REPO / "analytics" / "reports" / "r7"


def test_bounds_in_the_code_equal_the_protocol_section():
    sec = r8.prereg_section(Path(r8.PLAN).read_text())
    for cid, b in r8.BOUNDS.items():
        row = next(l for l in sec.splitlines() if l.startswith(f"| {cid} |"))
        assert re.search(rf"(?<![\d.]){b:g}(\.0)? %", row), cid


def test_prereg_section_is_byte_identical_to_the_commit():
    at_commit = subprocess.run(
        ["git", "show", f"{r8.PREREG_COMMIT}:docs/superpowers/plans/2026-12-06-r8-implementation.md"],
        capture_output=True,
        text=True,
        cwd=REPO,
    )
    assert at_commit.returncode == 0, "the pre-registration commit is not in this clone: fetch it, do not skip"
    assert r8.prereg_section(at_commit.stdout) == r8.prereg_section(Path(r8.PLAN).read_text())


def test_header_line():
    assert r8.header_line().startswith(f"prereg_commit {r8.PREREG_COMMIT} plan docs/superpowers/plans/2026-12-06-r8-implementation.md")
    assert r8.header_line("exploratory").endswith(" exploratory")


def test_check_prereg_passes_on_real_plan():
    r8.check_prereg()


def test_check_prereg_raises_on_drift_missing_heading_and_unavailable_git(tmp_path, monkeypatch):
    real_text = Path(r8.PLAN).read_text()
    sec = r8.prereg_section(real_text)
    drifted_sec = sec[:-1] + ("X" if sec[-1] != "X" else "Y")
    drifted = tmp_path / "drifted.md"
    drifted.write_text(real_text.replace(sec, drifted_sec, 1))
    with pytest.raises(RuntimeError) as e_drift:
        r8.check_prereg(drifted)
    assert r8.PREREG_COMMIT in str(e_drift.value) and str(drifted) in str(e_drift.value)

    no_head = tmp_path / "no_heading.md"
    no_head.write_text(real_text.replace(r8.PREREG_HEADING, "## Removed heading", 1))
    with pytest.raises(RuntimeError) as e_head:
        r8.check_prereg(no_head)
    assert r8.PREREG_COMMIT in str(e_head.value) and str(no_head) in str(e_head.value)

    monkeypatch.setattr(r8, "PREREG_COMMIT", "0000000000000000000000000000000000000000")
    with pytest.raises(RuntimeError) as e_commit:
        r8.check_prereg()
    assert "0000000000000000000000000000000000000000" in str(e_commit.value)


def test_cli_nested_select_and_exit_checks_fail_closed_before_io(tmp_path, monkeypatch):
    real_text = Path(r8.PLAN).read_text()
    sec = r8.prereg_section(real_text)
    drifted_sec = sec.replace("94 %", "95 %", 1)
    assert drifted_sec != sec
    drifted = tmp_path / "drifted_plan.md"
    drifted.write_text(real_text.replace(sec, drifted_sec, 1))
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    monkeypatch.setattr(r8, "PLAN", drifted)

    ns_args = cli.build_parser().parse_args(["r8", "nested-select", "--r7-tables", "--out", str(out_dir)])
    with pytest.raises(RuntimeError):
        r8.run_cli(ns_args)
    assert list(out_dir.iterdir()) == []

    ec_args = cli.build_parser().parse_args(["r8", "exit-checks", "--in", str(out_dir)])
    with pytest.raises(RuntimeError):
        r8.run_cli(ec_args)
    assert list(out_dir.iterdir()) == []


def _res(**over):
    base = {
        "P3-b": 7.1415,
        "P3-a_cal": 7.0782,
        "P3-a": 15.2574,
        "P4-a": 5.6574,
        "P4-b": 2.9938,
        "P4-c": 3.0,
        "S-seen": 94.6237,
        "S-peak": 96.0,
        "S-soak": 1.2,
    }
    return {k: {"value": over.get(k, v), "n": 36} for k, v in base.items()}


def test_exit_statuses_on_the_evidence_numbers():
    d = r8.exit_checks(_res()).set_index("criterion_id")
    assert list(d.index) == list(r8.CRITERIA)
    assert d["status"].to_dict() == {
        "P3-b": "met",
        "P3-a_cal": "met",
        "P3-a": "not met",
        "P4-a": "met",
        "P4-b": "met",
        "P4-c": "met",
        "S-seen": "met",
        "S-peak": "met",
        "S-soak": "met",
    }


@pytest.mark.parametrize("cid,bound", [("P3-b", 8.0), ("P3-a_cal", 8.0), ("P4-a", 10.0), ("P4-b", 15.0), ("P4-c", 5.0), ("S-soak", 3.0)])
def test_upper_bounds_are_inclusive(cid, bound):
    assert r8.exit_checks(_res(**{cid: bound})).set_index("criterion_id").loc[cid, "status"] == "met"
    assert r8.exit_checks(_res(**{cid: bound + 1e-6})).set_index("criterion_id").loc[cid, "status"] == "not met"


@pytest.mark.parametrize("cid,bound", [("S-seen", 90.0), ("S-peak", 94.0)])
def test_lower_bounds_are_inclusive(cid, bound):
    assert r8.exit_checks(_res(**{cid: bound})).set_index("criterion_id").loc[cid, "status"] == "met"
    assert r8.exit_checks(_res(**{cid: bound - 1e-6})).set_index("criterion_id").loc[cid, "status"] == "not met"


def test_nan_and_few_rows_are_not_evaluable():
    r = _res()
    r["P3-b"] = {"value": float("nan"), "n": 28}
    r["P4-a"] = {"value": 5.0, "n": 2}
    d = r8.exit_checks(r).set_index("criterion_id")
    assert d.loc["P3-b", "status"] == "not evaluable" and d.loc["P4-a", "status"] == "not evaluable"


def test_absent_criterion_is_not_evaluable():
    r = _res()
    del r["S-soak"]
    d = r8.exit_checks(r).set_index("criterion_id")
    assert d.loc["S-soak", "status"] == "not evaluable"
    assert np.isnan(d.loc["S-soak", "value_pct"])
    assert int(d.loc["S-soak", "n"]) == 0


def test_rules_all_met_and_each_miss_flips_exactly_its_fields():
    ok = r8.freeze_rules(r8.exit_checks(_res(**{"P3-a": 5.0})))
    want_ok = {
        "int8_cal_enabled": True,
        "int8_blind_enabled": True,
        "vit_supported": True,
        "llm_blind_candidate": True,
        "llm_calibrated_enabled": True,
        "fp16_enabled": False,
        "seen_band": "conformal",
        "peak_q": 0.975,
        "soak_enabled": True,
        "train_precisions": ["fp32", "int8"],
        "capped_families": [],
        "margin": 0.25,
        "schema": "r8-rules-1",
    }
    assert {k: ok[k] for k in want_ok} == want_ok
    flips = {
        "P3-b": {"vit_supported": False, "capped_families": ["vit", "swin", "maxvit"]},
        "P3-a_cal": {"int8_cal_enabled": False},
        "P3-a": {"int8_blind_enabled": False, "train_precisions": ["fp32"]},
        "P4-a": {"llm_blind_candidate": False},
        "P4-b": {"llm_blind_candidate": False},
        "P4-c": {"llm_calibrated_enabled": False},
        "S-seen": {"seen_band": "max"},
        "S-peak": {"peak_q": 0.985},
        "S-soak": {"soak_enabled": False},
    }
    for cid, change in flips.items():
        miss = {
            "P3-b": 9.0,
            "P3-a_cal": 9.0,
            "P3-a": 11.0,
            "P4-a": 11.0,
            "P4-b": 16.0,
            "P4-c": 6.0,
            "S-seen": 80.0,
            "S-peak": 90.0,
            "S-soak": 4.0,
        }[cid]
        got = r8.freeze_rules(r8.exit_checks(_res(**{"P3-a": 5.0, cid: miss})))
        want = {**ok, **change}
        assert {k: v for k, v in got.items() if k != "statuses"} == {k: v for k, v in want.items() if k != "statuses"}, cid


def test_rules_refuse_a_missing_or_duplicated_criterion():
    df = r8.exit_checks(_res())
    with pytest.raises(ValueError, match="P4-c"):
        r8.freeze_rules(df[df["criterion_id"] != "P4-c"])
    with pytest.raises(ValueError, match="P3-b"):
        r8.freeze_rules(pd.concat([df, df[df["criterion_id"] == "P3-b"]]))


def test_not_evaluable_never_enables():
    r = _res()
    r["S-soak"] = {"value": float("nan"), "n": 0}
    assert r8.freeze_rules(r8.exit_checks(r))["soak_enabled"] is False


def test_nested_select_reproduces_the_evidence_on_the_r7_tables(tmp_path):
    T = pd.read_csv(A / "mode_a_configs_r7.csv")
    LT = pd.read_csv(A / "lm_table.csv")
    res = r8.nested_select(T, LT, out=tmp_path)
    assert res["P3-b"]["value"] == pytest.approx(7.1415, abs=0.01) and res["P3-a_cal"]["value"] == pytest.approx(7.0782, abs=0.01)
    assert res["P3-a"]["value"] == pytest.approx(15.2574, abs=0.02) and res["P4-a"]["value"] == pytest.approx(5.6574, abs=0.01)
    assert res["P4-b"]["value"] == pytest.approx(2.9938, abs=0.01) and res["S-seen"]["value"] == pytest.approx(94.6237, abs=0.02)
    assert (tmp_path / "lm_r8_model.json").is_file() and json.loads((tmp_path / "lm_r8_model.json").read_text())["combo"] == ["SepQ_const", "wbs", True]
    assert (tmp_path / "nested_select.csv").is_file()
    assert (tmp_path / "mode_a_configs_r8.csv").is_file() and (tmp_path / "lm_table_r8.csv").is_file()
    # With cat=None, peak and soak are not evaluable
    ex = r8.exit_checks(res).set_index("criterion_id")
    assert ex.loc["S-peak", "status"] == "not evaluable"
    assert ex.loc["S-soak", "status"] == "not evaluable"
    assert ex.loc["P4-c", "status"] == "not evaluable"


def test_p4c_pairs_rule_and_label(tmp_path):
    T = pd.read_csv(A / "mode_a_configs_r7.csv")
    LT = pd.read_csv(A / "lm_table.csv")
    # Build synthetic per-cell LM frame matching LT's gated configs with 2 repeats each (except one single-cell config).
    gated = LT[LT["quant"].isin(lm.GATED_QUANTS)].reset_index(drop=True)
    # Use known LOMO-style power from LT itself perturbed slightly so P4-c is well below 5%
    cell_rows = []
    for idx, row in gated.iterrows():
        n_rep = 1 if idx == 0 else 2
        for rep in range(n_rep):
            d = {c: row[c] for c in lm.DESCRIPTOR_COLUMNS}
            d["cell_id"] = f"c_{idx}_{rep}"
            d["repeat"] = rep
            for ph in ("decode", "prefill"):
                d[f"{ph}_ms_per_token"] = float(row[f"{ph}_ms_per_token"]) * (1.0 + (0.005 if rep == 0 else -0.005))
                d[f"{ph}_P_W"] = float(row[f"{ph}_P_W"])
                d[f"{ph}_mJ_per_token"] = d[f"{ph}_ms_per_token"] * d[f"{ph}_P_W"]
            cell_rows.append(d)
    lm_cells = pd.DataFrame(cell_rows)
    res = r8.nested_select(T, LT, lm_cells=lm_cells, out=tmp_path)
    assert res["P4-c"]["n"] == 2 * (len(gated) - 1)
    assert np.isfinite(res["P4-c"]["value"])
    ex = r8.exit_checks(res).set_index("criterion_id")
    assert list(r8.exit_checks(res).columns) == r7.EXIT_COLUMNS
    assert "repeat-latency surrogate" in ex.loc["P4-c", "criterion"]
    assert "repeat-latency surrogate" in ex.loc["P4-c", "note"]


def test_s_peak_fallback_refits_at_0985_and_records_both(tmp_path, monkeypatch):
    T = pd.read_csv(A / "mode_a_configs_r7.csv")
    LT = pd.read_csv(A / "lm_table.csv")
    cat = pd.DataFrame({"cell_id": ["c1", "c2", "c3", "c4"], "source": ["r8a"] * 4, "path": ["p"] * 4})
    monkeypatch.setattr(r8data, "peak_cell_ids", lambda c: list(c["cell_id"]))

    calls = []

    def fake_peak(c, ids, q=peaks_r8.PEAK_Q, out=None):
        calls.append(q)
        m = pd.DataFrame(
            [{"family": peaks.POOLED, "kind": "infer", "r_p99_10ms": 1.5, "r_max_1ms": 1.8 if q == peaks_r8.PEAK_Q else 2.2, "n_cells": 20}]
        )
        if out is not None:
            m.to_csv(out, index=False)
        return m, (0.91 if q == peaks_r8.PEAK_Q else 0.96)

    monkeypatch.setattr(peaks_r8, "build_r8_peak_model", fake_peak)
    res = r8.nested_select(T, LT, cat=cat, out=tmp_path)
    assert calls == [peaks_r8.PEAK_Q, peaks_r8.FALLBACK_Q]
    assert res["S-peak"]["value"] == pytest.approx(91.0)
    assert res["S-peak"]["fallback_value"] == pytest.approx(96.0)
    assert res["S-peak"]["n"] == 20
    ex = r8.exit_checks(res)
    assert ex.set_index("criterion_id").loc["S-peak", "status"] == "not met"
    assert r8.freeze_rules(ex)["peak_q"] == pytest.approx(peaks_r8.FALLBACK_Q)
    written = pd.read_csv(tmp_path / "peak_model_r8.csv")
    assert written.iloc[0]["r_max_1ms"] == pytest.approx(2.2)


@pytest.mark.parametrize("cov,n_cells", [(float("nan"), 20), (0.98, 2)])
def test_s_peak_not_evaluable_uses_fallback_q_and_agrees_with_rules(tmp_path, monkeypatch, cov, n_cells):
    T = pd.read_csv(A / "mode_a_configs_r7.csv")
    LT = pd.read_csv(A / "lm_table.csv")
    cat = pd.DataFrame({"cell_id": ["c1", "c2", "c3", "c4"], "source": ["r8a"] * 4, "path": ["p"] * 4})
    monkeypatch.setattr(r8data, "peak_cell_ids", lambda c: list(c["cell_id"]))

    calls = []

    def fake_peak(c, ids, q=peaks_r8.PEAK_Q, out=None):
        calls.append(q)
        m = pd.DataFrame(
            [{"family": peaks.POOLED, "kind": "infer", "r_p99_10ms": 1.5, "r_max_1ms": 1.8 if q == peaks_r8.PEAK_Q else 2.2, "n_cells": n_cells}]
        )
        if out is not None:
            m.to_csv(out, index=False)
        return m, cov

    monkeypatch.setattr(peaks_r8, "build_r8_peak_model", fake_peak)
    res = r8.nested_select(T, LT, cat=cat, out=tmp_path)
    assert calls == [peaks_r8.PEAK_Q, peaks_r8.FALLBACK_Q]
    assert res["peak_q"] == pytest.approx(peaks_r8.FALLBACK_Q)
    written = pd.read_csv(tmp_path / "peak_model_r8.csv")
    assert written.iloc[0]["r_max_1ms"] == pytest.approx(2.2)
    ex = r8.exit_checks(res)
    assert ex.set_index("criterion_id").loc["S-peak", "status"] == "not evaluable"
    assert r8.freeze_rules(ex)["peak_q"] == pytest.approx(res["peak_q"])


def test_s_peak_met_agrees_with_rules(tmp_path, monkeypatch):
    T = pd.read_csv(A / "mode_a_configs_r7.csv")
    LT = pd.read_csv(A / "lm_table.csv")
    cat = pd.DataFrame({"cell_id": ["c1", "c2", "c3", "c4"], "source": ["r8a"] * 4, "path": ["p"] * 4})
    monkeypatch.setattr(r8data, "peak_cell_ids", lambda c: list(c["cell_id"]))

    def fake_peak(c, ids, q=peaks_r8.PEAK_Q, out=None):
        m = pd.DataFrame(
            [{"family": peaks.POOLED, "kind": "infer", "r_p99_10ms": 1.5, "r_max_1ms": 1.8, "n_cells": 20}]
        )
        if out is not None:
            m.to_csv(out, index=False)
        return m, 0.96

    monkeypatch.setattr(peaks_r8, "build_r8_peak_model", fake_peak)
    res = r8.nested_select(T, LT, cat=cat, out=tmp_path)
    rules = r8.freeze_rules(r8.exit_checks(res))
    assert res["peak_q"] == pytest.approx(peaks_r8.PEAK_Q)
    assert res["peak_q"] == pytest.approx(rules["peak_q"])


def test_s_seen_n_counts_models_and_two_models_is_not_evaluable(tmp_path):
    T = pd.read_csv(A / "mode_a_configs_r7.csv")
    LT = pd.read_csv(A / "lm_table.csv")
    two = ["resnet18", "vitb16"]
    T2 = T[T["base_model"].isin(two)].reset_index(drop=True)
    fp_t4, _, multi = r8.r8seen.seen_pool(T2)
    assert multi == two and len(fp_t4) >= 3
    res = r8.nested_select(T2, LT, out=tmp_path)
    assert res["S-seen"]["n"] == 2
    ex = r8.exit_checks(res).set_index("criterion_id")
    assert ex.loc["S-seen", "status"] == "not evaluable"


def test_nested_select_forwards_der_to_peak_cell_ids(tmp_path, monkeypatch):
    T = pd.read_csv(A / "mode_a_configs_r7.csv")
    LT = pd.read_csv(A / "lm_table.csv")
    cat = pd.DataFrame({"cell_id": ["c1"], "source": ["r8a"], "path": ["p"]})
    der = pd.DataFrame({"cell_id": ["c1"], "mode": ["forward"]})
    seen_der = []

    def fake_peak_ids(c, *, der=None):
        seen_der.append(der)
        return []

    monkeypatch.setattr(r8data, "peak_cell_ids", fake_peak_ids)
    monkeypatch.setattr(
        peaks_r8,
        "build_r8_peak_model",
        lambda c, ids, q=peaks_r8.PEAK_Q, out=None: (pd.DataFrame(columns=peaks.PEAK_MODEL_COLS), float("nan")),
    )
    monkeypatch.setattr(r8, "_build_long_runs_with_pred", lambda c, d, t, npw, slm, nl: pd.DataFrame(columns=list(soak_r8.RUN_COLS)))
    r8.nested_select(T, LT, cat=cat, der=der, out=tmp_path)
    assert len(seen_der) == 1 and seen_der[0] is der


def test_s_soak_writes_model_and_evaluates_loo(tmp_path, monkeypatch):
    T = pd.read_csv(A / "mode_a_configs_r7.csv")
    LT = pd.read_csv(A / "lm_table.csv")
    cat = pd.DataFrame({"cell_id": ["r8soak_yolo11s_640_t4_2400_r00"], "source": ["r8soak"], "path": ["p"]})
    der = pd.DataFrame({"cell_id": ["r8soak_yolo11s_640_t4_2400_r00"], "mode": ["forward"]})
    monkeypatch.setattr(r8data, "peak_cell_ids", lambda c, *, der=None: [])
    monkeypatch.setattr(peaks_r8, "build_r8_peak_model", lambda c, ids, q=peaks_r8.PEAK_Q, out=None: (pd.DataFrame(columns=peaks.PEAK_MODEL_COLS), float("nan")))

    runs = pd.DataFrame(
        [
            {"run_id": "M3B", "source": "mission3", "duration_s": 2400.0, "truth_J": 10000.0 * 1.01, "pred_no_soak_J": 10000.0, "infer_duty": 0.22, "idle_share": 0.78},
            {"run_id": "r8soak_1", "source": "r8soak", "duration_s": 2100.0, "truth_J": 12000.0 * 1.057, "pred_no_soak_J": 12000.0, "infer_duty": 1.0, "idle_share": 0.0},
            {"run_id": "r8soak_2", "source": "r8soak", "duration_s": 2100.0, "truth_J": 14000.0 * 1.057, "pred_no_soak_J": 14000.0, "infer_duty": 1.0, "idle_share": 0.0},
        ]
    )
    monkeypatch.setattr(r8, "_build_long_runs_with_pred", lambda c, d, t, npw, slm, nl: runs)
    res = r8.nested_select(T, LT, cat=cat, der=der, out=tmp_path)
    assert res["S-soak"]["n"] == 3
    assert res["S-soak"]["value"] <= 3.0
    sm_doc = json.loads((tmp_path / "soak_model.json").read_text())
    loaded = soak_r8.SoakModel.from_state(sm_doc)
    assert loaded.f_soak == pytest.approx(1.057, abs=1e-2)
    ex = r8.exit_checks(res)
    assert ex.set_index("criterion_id").loc["S-soak", "status"] == "met"
    sr = pd.read_csv(tmp_path / "soak_runs.csv")
    assert list(sr.columns) == ["run_id", "source", "duration_s", "truth_J", "pred_no_soak_J", "infer_duty", "idle_share", "signed_err", "ape"]
    assert list(sr["run_id"]) == ["M3B", "r8soak_1", "r8soak_2"] and list(sr["source"]) == ["mission3", "r8soak", "r8soak"]
    loo = soak_r8.loo_long_runs(runs).set_index("run_id")
    assert sr.set_index("run_id")["ape"].to_dict() == pytest.approx(loo["ape"].to_dict())
    assert sr.set_index("run_id")["signed_err"].to_dict() == pytest.approx(loo["signed_err"].to_dict())
    assert (tmp_path / "soak_runs.csv").stat().st_mtime_ns <= (tmp_path / "nested_results.json").stat().st_mtime_ns


def test_cli_r8_subcommands_are_registered():
    a = cli.build_parser().parse_args(["r8", "nested-select", "--r7-tables", "--out", "/tmp/x"])
    assert a.fn is cli.cmd_r8 and a.r8_cmd == "nested-select" and a.r7_tables is True and a.out == "/tmp/x"
    assert cli.build_parser().parse_args(["r8", "exit-checks", "--in", "/tmp/x"]).r8_cmd == "exit-checks"


def test_cli_r8_nested_select_and_exit_checks_roundtrip(tmp_path):
    rc1 = cli.main(["r8", "nested-select", "--r7-tables", "--out", str(tmp_path)])
    assert rc1 == 0
    assert (tmp_path / "nested_select.csv").is_file()
    assert (tmp_path / "lm_r8_model.json").is_file()
    rc2 = cli.main(["r8", "exit-checks", "--in", str(tmp_path)])
    assert rc2 == 0
    ex = pd.read_csv(tmp_path / "exit_checks.csv")
    assert list(ex.columns) == r7.EXIT_COLUMNS
    assert list(ex["criterion_id"]) == list(r8.CRITERIA)
    assert set(ex["status"]) <= set(r7.EXIT_STATUSES)


# ---------------------------------------------------------------- fix round 1, items C and D

import lockbox as lb  # noqa: E402
import mission  # noqa: E402
import r8freeze  # noqa: E402


def _stub_peaks(monkeypatch):
    monkeypatch.setattr(r8data, "peak_cell_ids", lambda c, *, der=None: [])
    monkeypatch.setattr(peaks_r8, "build_r8_peak_model", lambda c, ids, q=peaks_r8.PEAK_Q, out=None: (pd.DataFrame(columns=peaks.PEAK_MODEL_COLS), float("nan")))


def test_soak_model_written_only_with_n_min_runs_else_null(tmp_path, monkeypatch):
    T = pd.read_csv(A / "mode_a_configs_r7.csv")
    LT = pd.read_csv(A / "lm_table.csv")
    cat = pd.DataFrame({"cell_id": ["c1"], "source": ["r8soak"], "path": ["p"]})
    der = pd.DataFrame({"cell_id": ["c1"], "mode": ["forward"]})
    _stub_peaks(monkeypatch)
    runs = pd.DataFrame([
        {"run_id": "M3B", "source": "mission3", "duration_s": 2400.0, "truth_J": 10100.0, "pred_no_soak_J": 10000.0, "infer_duty": 0.22, "idle_share": 0.78},
        {"run_id": "r8soak_1", "source": "r8soak", "duration_s": 2100.0, "truth_J": 12684.0, "pred_no_soak_J": 12000.0, "infer_duty": 1.0, "idle_share": 0.0},
    ])
    monkeypatch.setattr(r8, "_build_long_runs_with_pred", lambda c, d, t, npw, slm, nl: runs)
    (tmp_path / "soak_model.json").write_text("{}")                      # a stale file of an earlier run must not survive
    res = r8.nested_select(T, LT, cat=cat, der=der, out=tmp_path)
    assert not (tmp_path / "soak_model.json").exists()
    assert res["soak_model"] is None and res["S-soak"]["n"] == 2
    doc = json.loads((tmp_path / "nested_results.json").read_text())
    assert doc["soak_model"] is None and doc["mode"] == "real"
    sr = pd.read_csv(tmp_path / "soak_runs.csv")                          # the runs are listed; no leave-one-out below N_MIN
    assert list(sr["run_id"]) == ["M3B", "r8soak_1"] and sr["ape"].isna().all() and sr["signed_err"].isna().all()


def test_nested_results_is_written_last_and_atomically(tmp_path, monkeypatch):
    T = pd.read_csv(A / "mode_a_configs_r7.csv")
    LT = pd.read_csv(A / "lm_table.csv")

    def boom(*a, **k):
        raise RuntimeError("crash after the statistics")

    monkeypatch.setattr(lm_r8, "write_lm_r8_model", boom)
    (tmp_path).mkdir(exist_ok=True)
    (tmp_path / "nested_results.json").write_text("{\"stale\": 1}")
    with pytest.raises(RuntimeError):
        r8.nested_select(T, LT, out=tmp_path)
    assert not (tmp_path / "nested_results.json").exists()
    assert not list(tmp_path.glob("*.tmp"))


def test_nested_select_writes_power_and_lm_prediction_csvs(tmp_path):
    T = pd.read_csv(A / "mode_a_configs_r7.csv")
    LT = pd.read_csv(A / "lm_table.csv")
    res = r8.nested_select(T, LT, out=tmp_path)
    assert json.loads((tmp_path / "nested_results.json").read_text())["mode"] == "r7-tables"
    pw = pd.read_csv(tmp_path / "nested_power_pred.csv")
    assert len(pw) == len(T)
    assert {"config_key", "base_model", "precision", "imgsz", "cpu_mhz", "mean_P_W", "nested_pred_W", "ape_pct", "vit", "int8", "outer_pick"} <= set(pw.columns)
    assert np.allclose(pw["ape_pct"], np.abs(pw["nested_pred_W"] / pw["mean_P_W"] - 1.0) * 100.0)
    assert set(pw["vit"]) <= {0, 1} and set(pw["int8"]) <= {0, 1}
    lp = pd.read_csv(tmp_path / "nested_lm_pred.csv")
    gated = LT[LT["quant"].isin(lm.GATED_QUANTS)]
    assert len(lp) == len(gated)
    for col in ("decode_ms_per_token", "prefill_ms_per_token", "decode_mJ_per_token", "prefill_mJ_per_token"):
        assert {col, f"pred_{col}", f"ape_{col}_pct"} <= set(lp.columns)
    assert res["P4-a"]["value"] == pytest.approx(max(lp["ape_decode_ms_per_token_pct"].median(), lp["ape_decode_mJ_per_token_pct"].median()), abs=1e-6)


def test_exit_checks_requires_nested_results(tmp_path, monkeypatch):
    T = pd.read_csv(A / "mode_a_configs_r7.csv")
    LT = pd.read_csv(A / "lm_table.csv")
    T.to_csv(tmp_path / "mode_a_configs_r8.csv", index=False)
    LT.to_csv(tmp_path / "lm_table_r8.csv", index=False)
    with pytest.raises(FileNotFoundError, match="nested_results.json"):
        cli.main(["r8", "exit-checks", "--in", str(tmp_path)])
    (tmp_path / "nested_results.json").write_text(json.dumps({"mode": "unknown"}))
    with pytest.raises(ValueError, match="mode"):
        cli.main(["r8", "exit-checks", "--in", str(tmp_path)])


def _long_run_inputs(monkeypatch, runs):
    monkeypatch.setattr(r8data, "long_runs", lambda cat, der: runs)
    monkeypatch.setattr(r8data, "r8_qc_primary", lambda cat, der: set())
    monkeypatch.setattr(r8freeze, "fit_ctx_r8", lambda *a, **k: "CTX")
    monkeypatch.setattr(r8freeze, "composers_r8", lambda *a, **k: {"c": 1})
    cat = pd.DataFrame({"cell_id": ["s1"], "base_model": ["yolo11s"], "imgsz": [640], "precision": ["fp32"], "cpu_mhz": [2400], "source": ["r8soak"]})
    der = pd.DataFrame({"cell_id": ["s1"], "mode": ["forward"], "n_images": [1000.0]})
    return cat, der


def test_long_run_predictions_come_from_the_freeze_composition(monkeypatch):
    runs = pd.DataFrame([
        {"run_id": "M3B", "source": "mission3", "duration_s": 3000.0, "truth_J": 5000.0, "infer_duty": 0.2, "idle_share": 0.8},
        {"run_id": "s1", "source": "r8soak", "duration_s": 2100.0, "truth_J": 9000.0, "infer_duty": 1.0, "idle_share": 0.0},
    ])
    cat, der = _long_run_inputs(monkeypatch, runs)
    monkeypatch.setattr(r8freeze, "mission_energy_no_soak_r8", lambda prof, ctx, comp, *a, **k: 4800.0 if (ctx == "CTX" and comp == {"c": 1}) else -1.0)
    seen = {}

    def fake_blind(ctx, keys, mhz):
        seen["args"] = (ctx, list(keys), mhz)
        return {keys[0]: mission.PerImage(8000.0, 8000.0, 8000.0, 1.0, 1.0, 1.0)}, None

    monkeypatch.setattr(r8freeze, "blind_per_image_r8", fake_blind)
    out = r8._build_long_runs_with_pred(cat, der, pd.DataFrame(), None, None, None).set_index("run_id")
    assert out.loc["M3B", "pred_no_soak_J"] == 4800.0
    assert out.loc["M3B", "source"] == "mission3" and out.loc["s1", "duration_s"] == 2100.0
    assert out.loc["s1", "pred_no_soak_J"] == pytest.approx(1000.0 * 8000.0 / 1000.0)
    assert seen["args"] == ("CTX", [("yolo11s", 640, "fp32")], 2400)


def test_long_run_that_cannot_be_predicted_raises_with_its_run_id(monkeypatch):
    runs = pd.DataFrame([{"run_id": "M3B", "source": "mission3", "duration_s": 3000.0, "truth_J": 5000.0, "infer_duty": 0.2, "idle_share": 0.8}])
    cat, der = _long_run_inputs(monkeypatch, runs)

    def bad(*a, **k):
        raise ValueError("no idle row")

    monkeypatch.setattr(r8freeze, "mission_energy_no_soak_r8", bad)
    with pytest.raises(lb.LockboxError, match="M3B"):
        r8._build_long_runs_with_pred(cat, der, pd.DataFrame(), None, None, None)
    runs2 = pd.DataFrame([{"run_id": "ghost", "source": "r8soak", "duration_s": 2100.0, "truth_J": 9000.0, "infer_duty": 1.0, "idle_share": 0.0}])
    cat, der = _long_run_inputs(monkeypatch, runs2)
    with pytest.raises(lb.LockboxError, match="ghost"):
        r8._build_long_runs_with_pred(cat, der, pd.DataFrame(), None, None, None)
