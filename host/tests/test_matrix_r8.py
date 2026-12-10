import csv
import json
import math
from pathlib import Path

import pytest

import matrix_r8 as r8
import matrix_v8 as m8

REPO = Path(__file__).resolve().parents[2]
EVID = REPO / "docs" / "review" / "r8-evidence"


def _fill():
    return [r for r in csv.DictReader(open(EVID / "rev1_block1a_fill.csv")) if r["already_in_r7"] == "False"]


def test_block1a_equals_the_evidence_csv():
    rows = _fill()
    assert len(rows) == 24 and len(r8.BLOCK1A) == 24
    want = sorted((r["model"], int(r["imgsz"]), int(r["cpu_mhz"]), {"fp32": "", "int8-dynamic": "int8d"}[r["quant"]]) for r in rows)
    assert sorted((s, i, f, v) for s, _m, i, f, v in r8.BLOCK1A) == want


def test_group_counts_and_ids():
    a, lm, so = (r8.cells(g) for g in r8.GROUPS)
    assert (len(a), len(lm), len(so)) == (48, 26, 2)
    assert all(c["cell_id"].startswith("r8a_") and c["family"] == "r8a" for c in a)
    assert "r8a_vitb16_int8d_224_t4_2000_r00" in {c["cell_id"] for c in a}
    assert "r8lm_qwen3-0.25b_fp32_s32_2400_r00" in {c["cell_id"] for c in lm}
    assert {c["cell_id"] for c in so} == {"r8soak_yolo11s_640_t4_2400_r00", "r8soak_resnet50_224_t4_2400_r00"}
    assert len({c["cell_id"] for c in a + lm + so}) == 76


def test_rounds_are_shuffled_per_group_and_deterministic():
    a = [c["cell_id"] for c in r8.cells("r8a")]
    assert a == [c["cell_id"] for c in r8.cells("r8a")]
    assert a[:24] != sorted(a[:24]) and {i[-3:] for i in a[:24]} == {"r00"} and {i[-3:] for i in a[24:]} == {"r01"}


def test_image_args_follow_args8_and_frames_rule():
    c = next(c for c in r8.cells("r8a") if c["cell_id"] == "r8a_swint_int8d_288_t4_1500_r00")
    a = c["args"]
    assert a[a.index("--quant") + 1] == "int8-dynamic" and a[a.index("--imgsz") + 1] == "288" and a[a.index("--cpu-mhz") + 1] == "1500"
    assert a[a.index("--frames") + 1] == str(m8.frames8(r8.EST_MS[("swint", 288)], 1500))
    assert m8.frames8(100, 2400) == 120 and m8.frames8(100, 1500) == 75      # the rule the cells inherit


def test_soak_cells():
    for c in r8.cells("r8soak"):
        a = c["args"]
        assert a[a.index("--soak-minutes") + 1] == "35" and "--serve" not in a and a[a.index("--cpu-mhz") + 1] == "2400"
        assert c["timeout_s"] == 3300 and c["est_s"] == pytest.approx(m8.TASK_OVERHEAD_S + 2160, abs=60.1)


def test_lm_cells_hot_class_and_stems():
    lm = r8.cells("r8lm")
    assert {c["cell_id"].split("_")[1] for c in lm} == {"qwen3-0.6b", "qwen3-0.25b"}
    hot = [c for c in lm if "_fp32_" in c["cell_id"] and "_2400_" in c["cell_id"]]
    assert hot and all("--frames-by-mode" in c["args"] and "--serve" in c["args"] and c["args"][c["args"].index("--serve") + 1] == "0" for c in hot)
    assert sorted(set((c["cell_id"].split("_")[1], c["cell_id"].split("_")[2], c["cell_id"].split("_")[3], c["cell_id"].split("_")[4]) for c in lm)) == sorted(
        (s, {"fp32": "fp32", "int8-dynamic": "int8d"}[q], f"s{n}", str(f)) for s, q, n, f in r8.R8LM)
    assert len(r8.R8LM) == 13


def test_no_overlap_with_holdout_configurations():
    held = {(r["model"], int(r["imgsz"]), int(r["cpu_mhz"]), r["quant"]) for r in csv.DictReader(open(EVID / "rev1_holdout2_vision.csv"))}
    mine = {(s, i, f, {"": "fp32", "int8d": "int8-dynamic"}[v]) for s, _m, i, f, v in r8.BLOCK1A}
    assert not (held & mine)
    assert {s for s, _q, _n, _f in r8.R8LM}.isdisjoint({"llama-250m", "qwen2-700m", "qwen3-430m", "gemma3-550m"})


def test_importing_matrix_r8_leaves_v7_v8_outputs_identical():
    import subprocess, sys
    prog = "import json,{pre}matrix_v7 as a,matrix_v8 as b;print(json.dumps([a.cells('r7lm'),b.cells('lmh')],sort_keys=True))"
    run = lambda pre: subprocess.run([sys.executable, "-c", prog.format(pre=pre)], capture_output=True, text=True, cwd=str(Path(r8.__file__).parent)).stdout
    assert run("") and run("") == run("matrix_r8,")


def test_block1d_peripheral_fill_cells():
    """Block 1d (controller ruling 2026-12-07): the camera and radio units the mission-4 / G6 profiles need at 1500 / 2000 MHz,
    measured with R7's own single-phase profiles; camera cells run Wi-Fi off, radio cells with --allow-wifi; source/family r8p."""
    cam, rad = r8.cells("r8p"), r8.cells("r8p-radio")
    assert sorted(c["cell_id"] for c in cam) == ["r8p_camera_fps5_2000_r00", "r8p_camera_fps5_2000_r01"]
    assert sorted(c["cell_id"] for c in rad) == ["r8p_radio_tx5_1500_r00", "r8p_radio_tx5_1500_r01",
                                                 "r8p_radio_tx5_2000_r00", "r8p_radio_tx5_2000_r01"]
    for c in cam + rad:
        a = c["args"]
        assert c["family"] == "r8p" and a[a.index("--cpu-mhz") + 1] == str(c["cpu_mhz"]) and a[a.index("--frames") + 1] == "1"
        name = "r7p_camera_fps5" if c in cam else "r7p_radio_tx5"
        assert a[a.index("--mission") + 1] == f"host/missions/{name}.json" and c["model_key"] == name
        assert ("--allow-wifi" in a) == (c in rad) and c["timeout_s"] >= 900
    v7 = Path(__file__).resolve().parents[1] / "missions"
    assert json.loads((v7 / "r7p_radio_tx5.json").read_text())["phases"][0]["mbps"] == 5


def test_block1d_radio_idle_cells():
    """Block 1d, second part (controller ruling 2026-12-07): radio idle (associated) at 2000 and 1500 MHz, so the P7-5 Wi-Fi association
    delta (radio idle minus the R6 idle at the mission clock) is defined for M4B, M4C, M4V and G6; its own group, so r8p-radio stays as run."""
    idle = r8.cells("r8p-idle")
    assert sorted(c["cell_id"] for c in idle) == ["r8p_radio_idle_1500_r00", "r8p_radio_idle_1500_r01",
                                                  "r8p_radio_idle_2000_r00", "r8p_radio_idle_2000_r01"]
    for c in idle:
        a = c["args"]
        assert c["family"] == "r8p" and c["model_key"] == "r7p_radio_idle" and "--allow-wifi" in a
        assert a[a.index("--mission") + 1] == "host/missions/r7p_radio_idle.json" and a[a.index("--cpu-mhz") + 1] == str(c["cpu_mhz"])
    assert [c["cell_id"] for c in r8.cells("r8p-radio")] == [json.loads(l)["cell_id"] for l in
            (Path(__file__).resolve().parents[1] / "manifests_r8b1d" / "r8p-radio.jsonl").read_text().splitlines()]
