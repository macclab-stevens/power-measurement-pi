"""Tests for the R8 report generator (`scripts/r8_report.py`)."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest

ANALYTICS = Path(__file__).resolve().parent.parent
for p in (ANALYTICS, ANALYTICS / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import lockbox as lb
import r8
import r8_report
import r8score

R8_DIR = ANALYTICS / "reports" / "r8"
CATALOGUE = pd.DataFrame({"source": ["r8a"] * 3 + ["r8p"] * 2 + ["lockbox7"], "cell_id": list("abcdef")})


def _build(tmp_path: Path, **kw) -> str:
    empty = tmp_path / "scores"
    empty.mkdir(exist_ok=True)
    return r8_report.build_report(score_dir=kw.pop("score_dir", empty), catalogue=CATALOGUE, exclusions=tmp_path / "none.json", **kw)


def _energy(holdout: str, group: str, request: str, tier: str, apes: list[float], family: str = "resnet") -> pd.DataFrame:
    return pd.DataFrame({"holdout": holdout, "id": [f"{group}{request}{i}" for i in range(len(apes))], "group": group, "family": family,
                         "request": request, "tier": tier, "role": "gated", "ape": apes, "p7_2_status": "not applicable"})


def _mission(holdout: str, group: str, request: str, tier: str, n: int = 3) -> pd.DataFrame:
    return pd.DataFrame({"holdout": holdout, "mission": [f"M{i}" for i in range(n)], "group": group, "request": request, "tier": tier,
                         "role": "gated", "covered": True, "half_width_rel": 0.05, "p7_2_status": "not applicable"})


def _peaks(holdout: str, group: str, request: str, tier: str, n: int = 3) -> pd.DataFrame:
    return pd.DataFrame({"holdout": holdout, "id": [f"P{i}" for i in range(n)], "group": group, "request": request, "tier": tier,
                         "role": "gated", "covered": True, "p7_2_status": "not applicable"})


def _write_scores(d: Path) -> None:
    """Minimal score files in the shapes `lockbox7.score` / `lmhold2.score` write (`<prefix>_{energy,missions,peaks,refusals}.csv` and the
    `<prefix>_score_meta.json` sidecar), with calibrated rows passing and one blind core row failing G-blind."""
    d.mkdir(parents=True, exist_ok=True)
    lb7 = {"energy": pd.concat([_energy("lockbox7", "core", "timed", "calibrated", [0.01, 0.02, 0.03]),
                                _energy("lockbox7", "core", "spec", "blind-supported", [0.1, 0.2, 0.4], "efficientnet"),
                                _energy("lockbox7", "vit", "spec", "blind-supported", [0.05, 0.06, 0.07], "vit")]),
           "missions": pd.concat([_mission("mission4", g, r, t) for g, r, t in
                                  (("core", "timed", "calibrated"), ("core", "spec", "blind-supported"), ("vit", "spec", "blind-supported"))]),
           "peaks": pd.concat([_peaks("lockbox7", g, r, t) for g, r, t in
                               (("core", "timed", "calibrated"), ("core", "spec", "blind-supported"), ("vit", "spec", "blind-supported"))])}
    lm2 = {"energy": _energy("lmhold2", "llm", "timed", "calibrated", [0.01, 0.02, 0.03], "qwen"),
           "missions": _mission("lmhold2", "llm", "timed", "calibrated"), "peaks": _peaks("lmhold2", "llm", "timed", "calibrated")}
    for prefix, fr in (("lockbox7", lb7), ("lmhold2", lm2)):
        for k, df in fr.items():
            df.to_csv(d / f"{prefix}_{k}.csv", index=False)
        (d / f"{prefix}_score_meta.json").write_text(json.dumps({"exploratory": False, "label": r8score.CONFIRMATORY}))
    pd.DataFrame([{"kind": "energy", "holdout": "lockbox7", "id": "x1", "cell_id": "", "request": "spec", "tier": "refuse", "reason": "int8 refused",
                   "truth": 1.0, "pred_unrestricted": 1.5, "ape_unrestricted": 0.5}]).to_csv(d / "lockbox7_refusals.csv", index=False)


def test_report_before_score_marks_score_sections_not_scored(tmp_path):
    text = _build(tmp_path)
    assert text.splitlines()[0] == r8.header_line("")
    for h in r8_report.SECTION_HEADINGS:
        assert h in text
    for h in r8_report.SCORE_SECTIONS:
        body = text.split(h, 1)[1].split("\n## ", 1)[0]
        assert r8_report.NOT_SCORED in body
    assert text.count(r8_report.NOT_SCORED) == len(r8_report.SCORE_SECTIONS)
    assert "D3 = B" in text and "D3 = A" not in text
    soak = json.loads((R8_DIR / "frozen" / "rules.json").read_text())["soak_enabled"]
    assert soak is False
    # composition comes from the catalogue handed in
    assert "| r8a | training | Block 1a (vision fill) | 3 |" in text


def test_report_with_score_files_fills_the_gate_table(tmp_path):
    scores = tmp_path / "scores"
    _write_scores(scores)
    text = _build(tmp_path, score_dir=scores)
    gates = text.split(r8_report.H_GATES, 1)[1].split("\n## ", 1)[0]
    assert r8_report.NOT_SCORED not in gates
    for flag in ("BATTERY_READY_CALIBRATED", "BATTERY_READY_CORE", "BATTERY_READY_VIT", "BATTERY_READY_LLM"):
        for gate in ("G-cal" if flag.endswith("CALIBRATED") else "G-blind", "G-band", "G-peak"):
            assert any(l.startswith(f"| {flag} | {gate} |") for l in gates.splitlines()), (flag, gate)
    rows = {tuple(l.split(" | ")[:3]): l for l in gates.splitlines() if l.startswith("| BATTERY_READY")}
    assert "| met |" in rows[("| BATTERY_READY_CALIBRATED", "G-cal", "met")] or any("G-cal | met" in l for l in rows.values())
    core_blind = next(l for l in gates.splitlines() if l.startswith("| BATTERY_READY_CORE | G-blind"))
    assert "| not met |" in core_blind and "worst 40.0 %" in core_blind and "25.00 %" in core_blind
    llm = [l for l in gates.splitlines() if l.startswith("| BATTERY_READY_LLM |")]
    assert any("not evaluable" in l for l in llm)             # no blind LLM rows
    assert "BATTERY_READY_CORE: **false**" in gates
    assert "ape" in text.split(r8_report.H_REFUSALS, 1)[1] and "int8 refused" in text
    fam = text.split(r8_report.H_FAMILY, 1)[1].split("\n## ", 1)[0]
    assert "efficientnet" in fam and "calibrated (timed)" in fam and "blind-supported (spec)" in fam


def test_missing_score_column_prints_na_not_a_crash(tmp_path):
    scores = tmp_path / "scores"
    _write_scores(scores)
    for p in scores.glob("lockbox7_energy.csv"):
        pd.read_csv(p).drop(columns=["family", "ape"]).to_csv(p, index=False)
    text = _build(tmp_path, score_dir=scores)
    fam = text.split(r8_report.H_FAMILY, 1)[1].split("\n## ", 1)[0]
    assert "n/a" in fam


def test_every_number_in_the_report_is_read_from_a_file(tmp_path):
    frozen = tmp_path / "frozen"
    shutil.copytree(R8_DIR / "frozen", frozen)
    base = _build(tmp_path, frozen_dir=frozen)
    man = json.loads((frozen / "lockbox7_frozen.json").read_text())
    man["margin"] = 0.3125
    (frozen / "lockbox7_frozen.json").write_text(json.dumps(man))
    changed = _build(tmp_path, frozen_dir=frozen)
    assert "M = 0.3125" in changed and "M = 0.3125" not in base and base != changed
    # the soak outcome follows the frozen rules, not a constant
    rules = json.loads((frozen / "rules.json").read_text())
    rules["soak_enabled"] = True
    (frozen / "rules.json").write_text(json.dumps(rules))
    assert "D3 = A" in _build(tmp_path, frozen_dir=frozen)
    # the seen band follows the manifest
    man["seen_r8"]["qcf_seen"] = 0.123456
    (frozen / "lockbox7_frozen.json").write_text(json.dumps(man))
    assert "0.1235" in _build(tmp_path, frozen_dir=frozen)


def test_report_passes_the_wording_check(tmp_path):
    text = _build(tmp_path)
    r8score.check_report_wording(text, "r8_report.md")
    scores = tmp_path / "s2"
    _write_scores(scores)
    r8score.check_report_wording(_build(tmp_path, score_dir=scores), "r8_report.md")
    with pytest.raises(lb.LockboxError):
        r8score.check_report_wording(text + " sealed", "x")
