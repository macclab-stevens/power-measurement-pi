"""verify_cell on mission cells (run_meta["mission"]): expected phases, step and derived handling."""
import json

import numpy as np
import pandas as pd
import pytest

from verify_cell import derived_metrics, expected_phases, phase_energy, verify

ITEMS = [  # (kind, extra, samples, step of the samples, P_W)
    ("idle", {"duration_s": 1.0}, 200, "", 4.0),
    ("load", {"model": "m", "imgsz": 224}, 100, "forward", 6.0),
    ("infer", {"model": "m", "n_images": 3, "gap_s": 0.0}, 300, "forward", 8.0),
    ("idle", {"duration_s": 0.01}, 0, "", 4.0),       # shorter than 0.05 s: may hold no sample
]


def _mission_meta():
    phases = [{"i": i, "label": f"mission:{i}:{k}", "kind": k, **extra} for i, (k, extra, *_r) in enumerate(ITEMS)]
    return {"schema_version": 4, "task": "image", "model": "m", "modes": [], "lifecycle_modes": ["forward"],
            "warmup_passes": 5, "serve_requests": 0, "bench_skipped": True, "cpu_mhz_pinned": 2400,
            "fan_full": True, "frames_done": {},
            "mission": {"name": "T", "profile": {"phases": []}, "phases": phases}}


def _cell(tmp_path, meta_over=None, drop=None, infer_step="forward"):
    d = tmp_path / "cell"
    d.mkdir(parents=True)
    meta = {**_mission_meta(), **(meta_over or {})}
    (d / "run_meta.json").write_text(json.dumps(meta))
    (d / "alignment.json").write_text(json.dumps({"pass": True, "slip_rate_hz": 5000.0, "max_residual_ms": 0.2}))
    rows = [(p, "", "", 5.0) for p in ["load_weights", "first:forward", "warmup", "sync:start", "baseline_A",
                                       "baseline_B", "sync:end"] for _ in range(100)]
    for i, (k, _e, n, step, p) in enumerate(ITEMS):
        label = f"mission:{i}:{k}"
        if label != drop:
            rows += [(label, "", infer_step if k == "infer" else step, p)] * n
    df = pd.DataFrame(rows, columns=["phase", "iter", "step", "P_W"])
    df["P_W"] = df["P_W"].astype(np.float32)
    df["t_s"] = np.arange(len(df)) / 5000.0
    df["ctx_read"] = False
    df.to_parquet(d / "power_trace.parquet")
    return d


def test_expected_phases_of_a_mission_cell():
    ph = expected_phases(_mission_meta())
    assert ph == ["load_weights", "first:forward", "sync:start", "baseline_A", "baseline_B", "sync:end", "warmup",
                  "mission:0:idle", "mission:1:load", "mission:2:infer"]   # the 0.01 s idle is not required
    m = _mission_meta()
    m["warmup_passes"] = 0
    assert "warmup" not in expected_phases(m)


def test_non_mission_expected_phases_unchanged():
    meta = {"modes": ["forward"], "warmup_passes": 3, "serve_requests": 5, "mission": None}
    assert expected_phases(meta) == ["load_weights", "first:forward", "sync:start", "baseline_A", "forward",
                                     "baseline_B", "sync:end", "warmup", "serve"]


def test_good_mission_cell_passes_and_reports_phase_energy(tmp_path):
    d = _cell(tmp_path)
    r = verify(d, 2400)
    assert r["ok"], r["errors"]
    assert "mode_steps" in r["skipped_checks"] and "mode_frames" in r["skipped_checks"]
    dv = r["derived"]
    assert dv["by_mode"] == {} and dv["n_frames"] is None and dv["energy_per_frame_mJ"] is None
    mp = dv["mission_phases"]
    assert set(mp) == {"mission:0:idle", "mission:1:load", "mission:2:infer"}    # the empty idle has no row
    assert mp["mission:0:idle"]["dur_s"] == pytest.approx(0.04) and mp["mission:0:idle"]["E_J"] == pytest.approx(4.0 * 0.04)
    assert mp["mission:2:infer"]["E_J"] == pytest.approx(8.0 * 300 * 0.0002)
    assert dv["mission_E_J"] == pytest.approx(sum(v["E_J"] for v in mp.values()))
    assert json.loads((d / "derived.json").read_text())["mission_E_J"] == pytest.approx(dv["mission_E_J"])


def test_mission_cell_missing_a_phase_fails(tmp_path):
    r = verify(_cell(tmp_path, drop="mission:1:load"))
    assert not r["ok"] and any("mission:1:load" in e for e in r["errors"])


def test_short_idle_without_samples_is_not_an_error(tmp_path):
    assert verify(_cell(tmp_path))["ok"]


def test_infer_item_without_forward_steps_fails(tmp_path):
    r = verify(_cell(tmp_path, infer_step=""))
    assert not r["ok"] and any("no forward step samples in mission:2:infer" in e for e in r["errors"])


def test_derived_metrics_on_a_mission_without_modes_does_not_raise():
    meta = _mission_meta()
    pe = phase_energy(pd.DataFrame({"phase": ["mission:0:idle"] * 10, "iter": [""] * 10, "step": [""] * 10,
                                    "P_W": np.full(10, 4.0, dtype=np.float32), "t_s": np.arange(10) / 5000.0,
                                    "ctx_read": [False] * 10}), 0.0002)
    out = derived_metrics(pe, meta, 5.0)
    assert out["mission_E_J"] == pytest.approx(4.0 * 10 * 0.0002) and out["by_mode"] == {}


def test_non_mission_derived_has_no_mission_keys():
    pe = phase_energy(pd.DataFrame({"phase": ["forward"] * 4, "iter": ["1"] * 4, "step": ["forward"] * 4,
                                    "P_W": np.full(4, 4.0, dtype=np.float32), "t_s": np.arange(4) / 5000.0,
                                    "ctx_read": [False] * 4}), 0.0002)
    assert "mission_E_J" not in derived_metrics(pe, {"modes": ["forward"]}, 1.0)


# ---- R7 Phase 7 Task 1: an LM generate-mission cell (labels run.py writes for --task lm --mission) ----------------
def _lm_cell(tmp_path):
    d = tmp_path / "lmcell"
    d.mkdir(parents=True)
    kinds = [("idle", {"duration_s": 1.0}, 4.0), ("generate", {"model": "hf-config:t", "prompt_tokens": 8, "new_tokens": 4,
                                                              "requests": 2, "gap_s": 0.5}, 7.0), ("idle", {"duration_s": 1.0}, 4.0)]
    phases = [{"i": i, "label": f"mission:{i}:{k}", "kind": k, **e} for i, (k, e, _p) in enumerate(kinds)]
    meta = {**_mission_meta(), "task": "lm", "model": "hf-config:t", "lifecycle_modes": ["prefill", "decode"],
            "mission": {"name": "G", "profile": {"phases": []}, "phases": phases}}
    (d / "run_meta.json").write_text(json.dumps(meta))
    (d / "alignment.json").write_text(json.dumps({"pass": True, "slip_rate_hz": 5000.0, "max_residual_ms": 0.2}))
    rows = [(p, "", "", 5.0) for p in ["load_weights", "first:prefill", "first:decode", "warmup", "sync:start", "baseline_A",
                                       "baseline_B", "sync:end", "done"] for _ in range(100)]
    for i, (k, _e, p) in enumerate(kinds):
        step = ["prefill"] * 40 + ["decode"] * 40 + ["idle_between_requests"] * 20 if k == "generate" else [""] * 100
        rows += [(f"mission:{i}:{k}", "", s, p) for s in step]
    df = pd.DataFrame(rows, columns=["phase", "iter", "step", "P_W"])
    df["P_W"] = df["P_W"].astype(np.float32)
    df["t_s"] = np.arange(len(df)) / 5000.0
    df["ctx_read"] = False
    df.to_parquet(d / "power_trace.parquet")
    return d


def test_lm_generate_mission_cell_passes_verify(tmp_path):
    r = verify(_lm_cell(tmp_path), 2400)
    assert r["ok"], r["errors"]
    assert expected_phases(json.loads((tmp_path / "lmcell" / "run_meta.json").read_text()))[:3] == [
        "load_weights", "first:prefill", "first:decode"]
    assert "mission:1:generate" in r["derived"]["mission_phases"]
