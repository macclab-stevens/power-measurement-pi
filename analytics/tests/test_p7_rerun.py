"""Tests for analytics/scripts/p7_rerun.py (TDD, synthetic tmp_path fixtures only)."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

import runlog
import settings

ANALYTICS_DIR = settings.HERE
SCRIPT_PATH = ANALYTICS_DIR / "scripts" / "p7_rerun.py"


def load_p7_rerun():
    """Import analytics/scripts/p7_rerun.py directly via importlib."""
    spec = importlib.util.spec_from_file_location("p7_rerun", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_holdout_dir(path: Path, cell_ids: list[str]) -> Path:
    cells = path / "cells"
    cells.mkdir(parents=True, exist_ok=True)
    for cid in cell_ids:
        (cells / cid).mkdir(exist_ok=True)
    pd.DataFrame({"cell_id": cell_ids, "model_key": ["m"] * len(cell_ids)}).to_csv(
        path / "dataset_index.csv", index=False
    )
    return path


def _make_base_root(tmp_path: Path) -> Path:
    base = tmp_path / "base"
    (base / "v7" / "cells" / "v7_r00").mkdir(parents=True)
    (base / "v7" / "dataset_index.csv").write_text("cell_id,model_key\nv7_r00,m\n")
    (base / "derived").mkdir(parents=True)
    (base / "derived" / "derive.parquet").write_text("cached")
    (base / "r7" / "timing").mkdir(parents=True)
    _make_holdout_dir(base / "lockbox6", ["lb6_r00"])
    _make_holdout_dir(base / "mission3", ["m3_r00"])
    return base


# ------------------------------------------------------------------ mirror


def test_mirror_symlinks_skips_derived_and_replaces_holdouts(tmp_path):
    mod = load_p7_rerun()
    base = _make_base_root(tmp_path)
    new_lb = _make_holdout_dir(tmp_path / "new_lb", ["lb6_m2_r00"])
    new_lm = _make_holdout_dir(tmp_path / "new_lm", ["lm_m2_r00"])
    root = tmp_path / "mirror_root"

    mod.mirror(base, root, {"lockbox6": new_lb, "lmhold": new_lm}, id_marker="_m2_")

    assert root.is_dir()
    assert not (root / "derived").exists()
    for name, target in [
        ("v7", base / "v7"),
        ("r7", base / "r7"),
        ("mission3", base / "mission3"),
        ("lockbox6", new_lb),
        ("lmhold", new_lm),
    ]:
        link = root / name
        assert link.is_symlink()
        assert link.readlink().is_absolute()
        assert link.readlink() == target


def test_mirror_is_idempotent_and_allows_derived_dir(tmp_path):
    mod = load_p7_rerun()
    base = _make_base_root(tmp_path)
    new_lb = _make_holdout_dir(tmp_path / "new_lb", ["lb6_m2_r00"])
    root = tmp_path / "mirror_root"

    mod.mirror(base, root, {"lockbox6": new_lb}, id_marker="_m2_")
    (root / "derived").mkdir()
    (root / "derived" / "derive.parquet").write_text("new cache")

    mod.mirror(base, root, {"lockbox6": new_lb}, id_marker="_m2_")
    assert (root / "lockbox6").readlink() == new_lb
    assert (root / "derived" / "derive.parquet").read_text() == "new cache"


def test_mirror_refuses_foreign_content_and_changes_nothing(tmp_path):
    mod = load_p7_rerun()
    base = _make_base_root(tmp_path)
    new_lb = _make_holdout_dir(tmp_path / "new_lb", ["lb6_m2_r00"])

    # Case 1: existing directory with a regular file
    root1 = tmp_path / "root_file"
    root1.mkdir()
    (root1 / "stray.txt").write_text("keep me")
    with pytest.raises(mod.P7RerunError):
        mod.mirror(base, root1, {"lockbox6": new_lb})
    assert list(p.name for p in root1.iterdir()) == ["stray.txt"]

    # Case 2: existing mirror with a different symlink target
    root2 = tmp_path / "root_diff"
    mod.mirror(base, root2, {"lockbox6": new_lb})
    other_lb = _make_holdout_dir(tmp_path / "other_lb", ["lb6_m2_r01"])
    with pytest.raises(mod.P7RerunError):
        mod.mirror(base, root2, {"lockbox6": other_lb})
    assert (root2 / "lockbox6").readlink() == new_lb


def test_mirror_refuses_invalid_holdout_and_id_marker(tmp_path):
    mod = load_p7_rerun()
    base = _make_base_root(tmp_path)
    root = tmp_path / "root"

    no_cells = tmp_path / "no_cells"
    no_cells.mkdir()
    (no_cells / "dataset_index.csv").write_text("cell_id\nx\n")
    with pytest.raises(mod.P7RerunError):
        mod.mirror(base, root, {"lockbox6": no_cells})
    assert not root.exists()

    empty_cells = tmp_path / "empty_cells"
    (empty_cells / "cells").mkdir(parents=True)
    (empty_cells / "dataset_index.csv").write_text("cell_id\n")
    with pytest.raises(mod.P7RerunError):
        mod.mirror(base, root, {"lockbox6": empty_cells})
    assert not root.exists()

    no_idx = tmp_path / "no_idx"
    (no_idx / "cells" / "c_m2_r00").mkdir(parents=True)
    with pytest.raises(mod.P7RerunError):
        mod.mirror(base, root, {"lockbox6": no_idx})
    assert not root.exists()

    bad_marker = _make_holdout_dir(tmp_path / "bad_marker", ["lb6_m2_r00", "lb6_r01"])
    with pytest.raises(mod.P7RerunError):
        mod.mirror(base, root, {"lockbox6": bad_marker}, id_marker="_m2_")
    assert not root.exists()

    with pytest.raises(mod.P7RerunError):
        mod.mirror(base, root, {"v7": _make_holdout_dir(tmp_path / "v7h", ["c_r00"])})


# ------------------------------------------------------------------ score


def test_score_refuses_existing_reports_or_non_mirror(tmp_path):
    mod = load_p7_rerun()
    base = _make_base_root(tmp_path)
    new_lb = _make_holdout_dir(tmp_path / "new_lb", ["lb6_m2_r00"])
    root = tmp_path / "mirror_root"
    mod.mirror(base, root, {"lockbox6": new_lb})

    out1 = tmp_path / "out1"
    out1.mkdir()
    (out1 / "lockbox6.md").write_text("done")
    with pytest.raises(mod.P7RerunError, match="lockbox6.md"):
        mod.run_score(root, out1)

    out2 = tmp_path / "out2"
    out2.mkdir()
    (out2 / "lmhold.md").write_text("done")
    with pytest.raises(mod.P7RerunError, match="lmhold.md"):
        mod.run_score(root, out2)

    not_mirror = tmp_path / "not_mirror"
    (not_mirror / "lockbox6").mkdir(parents=True)
    with pytest.raises(mod.P7RerunError, match="mirror"):
        mod.run_score(not_mirror, tmp_path / "out3")


def test_score_injects_analytics_data_in_single_subprocess(tmp_path, capsys):
    mod = load_p7_rerun()
    base = _make_base_root(tmp_path)
    new_lb = _make_holdout_dir(tmp_path / "new_lb", ["lb6_m2_r00"])
    root = tmp_path / "mirror_root"
    mod.mirror(base, root, {"lockbox6": new_lb})
    out = tmp_path / "out"

    calls = []

    def fake_runner(cmd, *, env, cwd, capture_output, text):
        calls.append({"cmd": cmd, "env": env, "cwd": cwd})
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout="lockbox6: confirmatory\nlmhold: confirmatory\nBATTERY_READY_CALIBRATED: true\n",
            stderr="",
        )

    mod.run_score(root, out, runner=fake_runner)
    assert len(calls) == 1
    assert calls[0]["env"]["ANALYTICS_DATA"] == str(root.resolve())
    assert Path(calls[0]["cwd"]) == ANALYTICS_DIR
    script_arg = " ".join(calls[0]["cmd"])
    assert "allow_code_change=True" not in script_arg
    assert "BATTERY_READY_CALIBRATED: true" in capsys.readouterr().out


def test_score_nonzero_subprocess_preserves_outputs(tmp_path, capsys):
    mod = load_p7_rerun()
    base = _make_base_root(tmp_path)
    new_lb = _make_holdout_dir(tmp_path / "new_lb", ["lb6_m2_r00"])
    root = tmp_path / "mirror_root"
    mod.mirror(base, root, {"lockbox6": new_lb})
    out = tmp_path / "out"
    out.mkdir()
    (out / "lockbox6_energy.csv").write_text("a,b\n1,2\n")

    def failing_runner(cmd, *, env, cwd, capture_output, text):
        return subprocess.CompletedProcess(
            cmd, 1, stdout="lockbox6: confirmatory\n", stderr="error: lmhold.score failed: boom\n"
        )

    with pytest.raises(mod.P7RerunError, match="lmhold.score failed"):
        mod.run_score(root, out, runner=failing_runner)
    assert "lockbox6: confirmatory" in capsys.readouterr().out
    assert (out / "lockbox6_energy.csv").exists()


# ------------------------------------------------------------------ verify-first-run


def _write_verify_set(directory: Path, br_text: str = "BR: ok\n", override: dict[str, str] | None = None):
    mod = load_p7_rerun()
    directory.mkdir(parents=True, exist_ok=True)
    for name in mod.VERIFY_CSVS:
        content = (override or {}).get(name, "id,val\nr1,1.0\nr2,2.0\n")
        (directory / name).write_text(content)
    (directory / "battery_ready.txt").write_text(br_text)


def test_verify_compare_match_and_diff(tmp_path, capsys):
    mod = load_p7_rerun()
    out_dir = tmp_path / "out"
    comm_dir = tmp_path / "committed"
    _write_verify_set(out_dir, br_text="BATTERY_READY_CORE: true\n")
    _write_verify_set(comm_dir, br_text="BATTERY_READY_CORE: true\n")

    def fake_br(cmd, *, cwd, capture_output, text):
        return subprocess.CompletedProcess(cmd, 0, stdout="BATTERY_READY_CORE: true\n", stderr="")

    rc_match = mod.compare_score_dirs(out_dir, comm_dir, runner=fake_br)
    stdout_match = capsys.readouterr().out
    assert rc_match == 0
    assert "verify-first-run: PASS" in stdout_match
    assert "MATCH battery_ready.txt" in stdout_match
    for name in mod.VERIFY_CSVS:
        assert f"MATCH {name}" in stdout_match

    # Introduce a diff in one CSV
    (out_dir / "lockbox6_energy.csv").write_text("id,val\nr1,1.0\nr2,9.9\n")
    rc_diff = mod.compare_score_dirs(out_dir, comm_dir, runner=fake_br)
    stdout_diff = capsys.readouterr().out
    assert rc_diff == 1
    assert "DIFF lockbox6_energy.csv" in stdout_diff
    assert "val" in stdout_diff
    assert "verify-first-run: FAIL (1 files differ)" in stdout_diff


# ------------------------------------------------------------------ camcheck


@pytest.mark.parametrize(
    "new_powers,new_passes,train_powers,expected",
    [
        ([1.0, 1.0], [True, True], [1.0, 1.0], "equivalent"),
        ([1.03, 1.03], [True, True], [1.0, 1.0], "equivalent"),
        ([0.97, 0.97], [True, True], [1.0, 1.0], "equivalent"),
        ([1.031, 1.031], [True, True], [1.0, 1.0], "not_equivalent"),
        ([0.969, 0.969], [True, True], [1.0, 1.0], "not_equivalent"),
        ([1.0, 1.0], [True, False], [1.0, 1.0], "not_evaluable"),
        ([1.0, 1.0], [False, False], [1.0, 1.0], "not_evaluable"),
        ([1.0, float("nan")], [True, True], [1.0, 1.0], "not_evaluable"),
    ],
)
def test_camcheck_verdict_cases(new_powers, new_passes, train_powers, expected):
    mod = load_p7_rerun()
    new_rows = [
        {"cell_id": f"new_{i}", "P_phase_W": p, "passes": ok}
        for i, (p, ok) in enumerate(zip(new_powers, new_passes))
    ]
    train_rows = [
        {"cell_id": f"train_{i}", "P_phase_W": p, "passes": True}
        for i, p in enumerate(train_powers)
    ]
    res = mod.camcheck_verdict(new_rows, train_rows)
    assert res["verdict"] == expected
    assert res["threshold"] == 0.03


def test_camcheck_builds_tmp_mirror_and_writes_json(tmp_path):
    mod = load_p7_rerun()
    base = tmp_path / "base"
    for cid in mod.CAM_TRAIN_CELLS:
        (base / "v7" / "cells" / cid).mkdir(parents=True)
    pd.DataFrame(
        {
            "cell_id": [*mod.CAM_TRAIN_CELLS, "other_cell"],
            "model_key": ["cam", "cam", "other"],
            "task": ["mission", "mission", "image"],
            "cpu_mhz": [2400, 2400, 2400],
            "repeat": [0, 1, 0],
            "family": ["P5", "P5", "A"],
        }
    ).to_csv(base / "v7" / "dataset_index.csv", index=False)

    new_dir = tmp_path / "new_cam"
    new_ids = ["r7p_camera_fps15_2400_m2_r00", "r7p_camera_fps15_2400_m2_r01"]
    for cid in new_ids:
        (new_dir / "cells" / cid).mkdir(parents=True)
    pd.DataFrame(
        {
            "cell_id": new_ids,
            "model_key": ["cam", "cam"],
            "task": ["mission", "mission"],
            "cpu_mhz": [2400, 2400],
            "repeat": [0, 1],
            "family": ["P5", "P5"],
        }
    ).to_csv(new_dir / "dataset_index.csv", index=False)

    captured = {}

    def fake_runner(cmd, *, env, cwd, capture_output, text):
        tmp_root = Path(env["ANALYTICS_DATA"])
        captured["tmp_root"] = tmp_root
        captured["cells"] = sorted(p.name for p in (tmp_root / "v7" / "cells").iterdir())
        captured["index_ids"] = pd.read_csv(tmp_root / "v7" / "dataset_index.csv")["cell_id"].tolist()
        payload = {
            "new": [
                {"cell_id": new_ids[0], "P_phase_W": 1.50, "P_steady_W": 1.48, "passes": True, "why": "", "achieved_fps": 15.0, "baseline_W": 2.1},
                {"cell_id": new_ids[1], "P_phase_W": 1.52, "P_steady_W": 1.50, "passes": True, "why": "", "achieved_fps": 15.0, "baseline_W": 2.1},
            ],
            "train": [
                {"cell_id": mod.CAM_TRAIN_CELLS[0], "P_phase_W": 1.50, "P_steady_W": 1.49, "passes": True, "why": "", "achieved_fps": 15.0, "baseline_W": 2.1},
                {"cell_id": mod.CAM_TRAIN_CELLS[1], "P_phase_W": 1.50, "P_steady_W": 1.49, "passes": True, "why": "", "achieved_fps": 15.0, "baseline_W": 2.1},
            ],
        }
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")

    out_file = tmp_path / "out" / "camcheck.json"
    res = mod.camcheck(base, new_dir, out_file, runner=fake_runner)

    assert str(captured["tmp_root"]).startswith("/tmp")
    assert not captured["tmp_root"].exists()
    assert not (base / "derived").exists()
    assert sorted(captured["cells"]) == sorted([*mod.CAM_TRAIN_CELLS, *new_ids])
    assert sorted(captured["index_ids"]) == sorted([*mod.CAM_TRAIN_CELLS, *new_ids])
    assert res["verdict"] == "equivalent"
    written = json.loads(out_file.read_text())
    assert written["verdict"] == "equivalent"
    assert written["threshold"] == 0.03
    assert "Ruling 109 rule 5" in written["rule"]
    assert len(written["new"]) == 2 and len(written["train"]) == 2


# ------------------------------------------------------------------ m3a-exploratory


def test_m3a_exploratory_only_changes_m3a_roles_and_refuses_existing_out(tmp_path, capsys):
    mod = load_p7_rerun()
    scores = tmp_path / "scores"
    scores.mkdir()
    (scores / "lockbox6_energy.csv").write_text("id,role,val\ncfg1,gated,1.23000\n")
    (scores / "lockbox6_missions.csv").write_text(
        "holdout,mission,request,role,pred_J\n"
        "mission3,M3A,spec,gated,2696.068136324757\n"
        "mission3,M3A,timed,gated,2698.7670036359864\n"
        "mission3,M3B,spec,gated,1000.00000\n"
    )
    (scores / "lockbox6_peaks.csv").write_text(
        "holdout,cell_id,id,request,role,pred_peak_W\n"
        "mission3,,M3A,spec,gated,14.024687030067222\n"
        "mission3,,M3B,spec,gated,12.500000000000000\n"
    )
    (scores / "lockbox6_score_meta.json").write_text('{"exploratory": false, "label": "confirmatory"}\n')
    (scores / "lmhold_score_meta.json").write_text('{"exploratory": false, "label": "confirmatory"}\n')

    out2 = tmp_path / "scores_fallback"

    def fake_br(cmd, *, cwd, capture_output, text):
        return subprocess.CompletedProcess(cmd, 0, stdout="BATTERY_READY_CORE: false\n", stderr="")

    mod.m3a_exploratory(scores, out2, runner=fake_br)
    stdout = capsys.readouterr().out
    assert "lockbox6_missions.csv" in stdout and "2" in stdout
    assert "lockbox6_peaks.csv" in stdout and "1" in stdout
    assert (out2 / "lockbox6_energy.csv").read_bytes() == (scores / "lockbox6_energy.csv").read_bytes()
    assert (out2 / "lockbox6_score_meta.json").read_bytes() == (scores / "lockbox6_score_meta.json").read_bytes()
    assert (out2 / "lmhold_score_meta.json").read_bytes() == (scores / "lmhold_score_meta.json").read_bytes()
    assert (out2 / "battery_ready.txt").read_text() == "BATTERY_READY_CORE: false\n"

    missions_lines = (out2 / "lockbox6_missions.csv").read_text().splitlines()
    assert missions_lines[0] == "holdout,mission,request,role,pred_J"
    assert missions_lines[1] == "mission3,M3A,spec,exploratory,2696.068136324757"
    assert missions_lines[2] == "mission3,M3A,timed,exploratory,2698.7670036359864"
    assert missions_lines[3] == "mission3,M3B,spec,gated,1000.00000"

    peaks_lines = (out2 / "lockbox6_peaks.csv").read_text().splitlines()
    assert peaks_lines[0] == "holdout,cell_id,id,request,role,pred_peak_W"
    assert peaks_lines[1] == "mission3,,M3A,spec,exploratory,14.024687030067222"
    assert peaks_lines[2] == "mission3,,M3B,spec,gated,12.500000000000000"

    with pytest.raises(mod.P7RerunError, match="exists"):
        mod.m3a_exploratory(scores, out2, runner=fake_br)


def test_m3a_exploratory_refuses_missing_lockbox6_score_meta(tmp_path):
    mod = load_p7_rerun()
    scores = tmp_path / "scores_no_meta"
    scores.mkdir()
    (scores / "lockbox6_missions.csv").write_text("holdout,mission,request,role,pred_J\n")
    (scores / "lockbox6_peaks.csv").write_text("holdout,cell_id,id,request,role,pred_peak_W\n")
    out2 = tmp_path / "scores_out"

    with pytest.raises(mod.P7RerunError, match="lockbox6_score_meta.json"):
        mod.m3a_exploratory(scores, out2)
    assert not out2.exists()


# ------------------------------------------------------------------ code pin


def test_code_files_excludes_scripts_subdir():
    files = runlog.code_files()
    assert "analytics/scripts/p7_rerun.py" not in files
    assert all(k.startswith("analytics/") and "/" not in k[len("analytics/"):] for k in files)


# ------------------------------------------------------------------ CLI & orchestration


def test_verify_first_run_orchestrates_mirror_score_and_compare(tmp_path):
    mod = load_p7_rerun()
    base = _make_base_root(tmp_path)
    _make_holdout_dir(base / "lmhold", ["lm_r00"])
    comm = tmp_path / "committed"
    _write_verify_set(comm, br_text="BR: ok\n")
    work = tmp_path / "tmp"

    def fake_score_runner(cmd, *, env, cwd, capture_output, text):
        root = Path(env["ANALYTICS_DATA"])
        assert (root / "lockbox6").readlink() == base / "lockbox6"
        assert (root / "mission3").readlink() == base / "mission3"
        assert (root / "lmhold").readlink() == base / "lmhold"
        _write_verify_set(work / "out", br_text="BR: ok\n")
        return subprocess.CompletedProcess(cmd, 0, stdout="lockbox6: ok\nlmhold: ok\n", stderr="")

    def fake_br_runner(cmd, *, cwd, capture_output, text):
        return subprocess.CompletedProcess(cmd, 0, stdout="BR: ok\n", stderr="")

    rc = mod.verify_first_run(base, comm, work, score_runner=fake_score_runner, br_runner=fake_br_runner)
    assert rc == 0


def test_m3a_exploratory_runs_real_cli_battery_ready(tmp_path):
    mod = load_p7_rerun()
    scores = tmp_path / "scores"
    scores.mkdir()
    pd.DataFrame([{"holdout": "lockbox6", "request": "timed", "tier": "calibrated", "role": "gated", "ape": 0.05}]).to_csv(
        scores / "lockbox6_energy.csv", index=False
    )
    pd.DataFrame([{"holdout": "mission3", "mission": "M3A", "request": "timed", "tier": "calibrated", "role": "gated", "covered": True, "half_width_rel": 0.03}]).to_csv(
        scores / "lockbox6_missions.csv", index=False
    )
    pd.DataFrame([{"holdout": "mission3", "id": "M3A", "request": "timed", "tier": "calibrated", "role": "gated", "covered": True}]).to_csv(
        scores / "lockbox6_peaks.csv", index=False
    )
    pd.DataFrame([{"holdout": "lmhold", "request": "timed", "tier": "calibrated", "role": "gated", "ape": 0.05}]).to_csv(
        scores / "lmhold_energy.csv", index=False
    )
    pd.DataFrame([{"holdout": "lmhold", "mission": "LM1", "request": "timed", "tier": "calibrated", "role": "gated", "covered": True, "half_width_rel": 0.03}]).to_csv(
        scores / "lmhold_missions.csv", index=False
    )
    pd.DataFrame([{"holdout": "lmhold", "id": "LM1", "request": "timed", "tier": "calibrated", "role": "gated", "covered": True}]).to_csv(
        scores / "lmhold_peaks.csv", index=False
    )
    (scores / "lockbox6_score_meta.json").write_text(
        json.dumps({"exploratory": False, "label": "confirmatory"}) + "\n"
    )
    (scores / "lmhold_score_meta.json").write_text(
        json.dumps({"exploratory": False, "label": "confirmatory"}) + "\n"
    )
    out2 = tmp_path / "scores_m3a"
    counts = mod.m3a_exploratory(scores, out2)
    assert counts == {"lockbox6_missions.csv": 1, "lockbox6_peaks.csv": 1}
    br = (out2 / "battery_ready.txt").read_text()
    assert "BATTERY_READY_CALIBRATED" in br
    assert "[EXPLORATORY]" not in br


def test_cli_main_error_writes_one_line_stderr_and_exits_nonzero(tmp_path, capsys):
    mod = load_p7_rerun()
    rc = mod.main(["score", "--root", str(tmp_path / "missing"), "--out", str(tmp_path / "out")])
    err = capsys.readouterr().err
    assert rc == 1
    assert err.startswith("error: ")
    assert len(err.strip().splitlines()) == 1


def test_cli_script_help_runs_directly():
    res = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--help"],
        cwd=str(ANALYTICS_DIR),
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0
    for cmd in ("mirror", "score", "verify-first-run", "camcheck", "m3a-exploratory"):
        assert cmd in res.stdout

