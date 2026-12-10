import csv, json, math, subprocess, sys
from pathlib import Path
import pytest
import matrix_r8 as r8a
import matrix_r8h as h
import matrix_v5 as m5
import matrix_v7 as m7
import matrix_v8 as m8
import timing_runs as tr

REPO = Path(__file__).resolve().parents[2]
EVID = REPO / "docs" / "review" / "r8-evidence"
A = REPO / "analytics" / "reports" / "r7"
SINK = "10.155.36.63:9999"
QUANTIZATION_CLASSES = {"googlenet", "inception_v3", "mobilenet_v2", "mobilenet_v3_large", "resnet18", "resnet50", "resnext101_32x8d",
                        "resnext101_64x4d", "shufflenet_v2_x0_5", "shufflenet_v2_x1_0", "shufflenet_v2_x1_5", "shufflenet_v2_x2_0"}

@pytest.fixture(autouse=True)
def radio_target(monkeypatch):
    monkeypatch.setenv("R7_RADIO_TARGET", SINK)

def test_registry_equals_the_evidence_csv_and_p8_5():
    rows = list(csv.DictReader(open(EVID / "rev1_holdout2_vision.csv")))
    assert len(rows) == 20 and len(h.LOCKBOX7) == 24
    by = {r[0]: r for r in h.LOCKBOX7}
    for r in rows:
        u = by[r["id"]]
        assert (u[2], u[3], u[4], {"": "fp32", "int8s": "int8-static", "int8d": "int8-dynamic"}[u[5]], u[6]) == (
            r["model"], int(r["imgsz"]), int(r["cpu_mhz"]), r["quant"], r["group"])
        assert u[1].split(":", 1)[-1] == r["pi_artifact"].split(":", 1)[-1]
        assert h.SUBSTITUTES[r["id"]][1:4] == (r["fallback_model"], int(r["fallback_imgsz"]), int(r["fallback_mhz"]))
    assert [(u[0], u[2], u[3], u[4], u[5], u[6]) for u in h.LOCKBOX7[20:]] == [
        ("I01", "shufv2x15", 224, 2400, "int8s", "core"), ("I02", "resnet50", 288, 2000, "int8s", "core"),
        ("I03", "swins", 288, 2000, "int8d", "vit"), ("I04", "vitb32", 320, 2000, "int8d", "vit")]
    assert sum(u[6] == "core" for u in h.LOCKBOX7) == 12 and sum(u[6] == "vit" for u in h.LOCKBOX7) == 12

def test_int8_rules_static_only_for_quantization_classes_dynamic_only_for_vit():
    for uid, run, short, _s, _f, v, g in h.LOCKBOX7:
        if v == "int8s":
            assert run.split(":", 1)[1] in QUANTIZATION_CLASSES
        if v == "int8d":
            assert g == "vit"

def test_group_counts_ids_families():
    n = {g: h.cells(g) for g in h.GROUPS}
    assert {g: len(c) for g, c in n.items()} == {"l7": 48, "lmh2": 20, "m4-radio": 12, "m4l": 3, "lmgen2": 9}
    assert "lockbox7_shufv2x15_int8s_224_t4_2400_r00" in {c["cell_id"] for c in n["l7"]}
    assert "lmhold2_gemma3-550m_fp32_s256_2400_r00" in {c["cell_id"] for c in n["lmh2"]}
    assert {c["cell_id"] for c in n["m4l"]} == {f"mission4_M4L_2400_r0{i}" for i in range(3)}
    assert {c["cell_id"] for c in n["lmgen2"]} >= {"lmgen2_G6_2000_r02"}
    assert all(c["family"] == h.FAMILY[g] for g, cs in n.items() for c in cs)
    assert all("--allow-wifi" in c["args"] for g in ("m4-radio", "m4l", "lmgen2") for c in n[g])
    assert not any("--allow-wifi" in c["args"] for g in ("l7", "lmh2") for c in n[g])

def test_lm_holdout2_registry_and_hot_class():
    assert [(u[1], u[2], u[3], u[4]) for u in h.LM_HOLDOUT2] == [
        ("llama-250m", "fp32", 256, 2400), ("llama-250m", "int8-dynamic", 128, 2000), ("qwen2-700m", "fp32", 256, 2400),
        ("qwen2-700m", "int8-dynamic", 256, 1500), ("qwen2-700m", "fp32", 128, 2000), ("qwen3-430m", "fp32", 256, 2000),
        ("qwen3-430m", "int8-dynamic", 256, 2400), ("qwen3-430m", "fp32", 128, 1500), ("gemma3-550m", "fp32", 256, 2400),
        ("gemma3-550m", "int8-dynamic", 128, 2000)]
    hot = [c for c in h.cells("lmh2") if "_fp32_" in c["cell_id"] and "_2400_" in c["cell_id"]]
    assert len(hot) == 6 and all("--frames-by-mode" in c["args"] for c in hot)

def test_holdout2_disjoint_from_training_by_normalised_key():
    train = h.training_keys()
    assert len(train) > 190                       # R7 153 + R7f 6 + lockbox 6 20 + Block 1a 24 unique keys
    for uid, _run, short, imgsz, mhz, v, _g in h.LOCKBOX7:
        assert h.norm_key(short, imgsz, mhz, m8.QUANT_OF[v]) not in train, uid
    held_lm = {u[1] for u in h.LM_HOLDOUT2}
    assert held_lm.isdisjoint({"smollm2-135m", "smollm2-360m", "gemma-3-270m", "qwen2.5-0.5b", "tinyllama-1.1b", "danube3-500m", "llama-160m",
                               "qwen3-0.6b", "gemma-3-1b", "qwen3-0.25b"})
    assert h.norm_key("x", 1, 2, "int8") == h.norm_key("x", 1, 2, "int8-static") == h.norm_key("x", 1, 2, "int8-dynamic")
    assert h.norm_key("x", 1, 2, "int8") != h.norm_key("x", 1, 2, "fp32")

def test_regime_labels_match_training_models():
    models = {k[0] for k in h.training_keys()}
    for r in csv.DictReader(open(EVID / "rev1_holdout2_vision.csv")):
        assert (r["model"] in models) == (r["regime"] == "seen_config"), r["id"]

def test_profiles_validate_nominal_durations_and_kinds():
    nominal = {"M4A": 600, "M4B": 480, "M4V": 480, "M4C": 900, "M4L": 2160, "G4": 360, "G5": 420, "G6": 300}
    mhz = {"M4A": 2400, "M4B": 2000, "M4V": 2000, "M4C": 1500, "M4L": 2400, "G4": 2400, "G5": 2400, "G6": 2000}
    for n, s in nominal.items():
        p = h.profile_r8(n)
        m5.src_mission.validate(p)
        quant = {"G4": "int8-dynamic"}.get(n, "fp32")
        est = h.mission_est_r8h(m5.src_mission.expand(p), mhz[n], quant)
        assert est == pytest.approx(s, rel=0.05), n
        kinds = m5.src_mission.kinds_in(p["phases"])
        assert {"idle", "radio"} <= kinds and (("generate" in kinds) == n.startswith("G")), n
        assert SINK.split(":")[0] != "192.168.0.11" and "192.168.0.11" not in json.dumps(p)

def test_committed_profiles_match_the_generator():
    for n in ("M4A", "M4B", "M4C", "M4L", "M4V", "G4", "G5", "G6"):
        assert json.loads(m5.profile_path(n).read_text()) == h.profile_r8(n)

def test_generate_rows_pass_ruling_68a_and_carry_wifi():
    rows = h.lmgen2_rows()
    assert len(rows) == 9 and {r["cell_id"] for r in rows} == {f"lmgen2_{g}_{f}_r0{i}" for g, f in (("G4", 2400), ("G5", 2400), ("G6", 2000)) for i in range(3)}
    assert all("--allow-wifi" in r["args"] and "--mission" in r["args"] for r in rows)

def test_g6_is_lm_only_because_the_runtime_refuses_mixed_missions():
    assert "load" not in {p["kind"] for p in m5.src_mission.expand(h.profile_r8("G6"))}

def test_timing_specs_counts_and_frames():
    sets = tr.build_r8_specs()
    assert {k: len(v) for k, v in sets.items()} == {"images": 24, "images_subs": 24, "missions": 5, "lm_holdout2": 20, "lm_calib": 84}
    assert all(30 <= int(s["frames"]) <= 300 for s in sets["images"] + sets["missions"])
    d = [s for s in sets["lm_holdout2"] if s["seq"] == "256" and s["cpu_mhz"] == "2400" and s["quant"] == "fp32"]
    assert d and all(s["cooldown_s"] == "60" for s in d)
    assert tr.estimate_wall_r8(sets["images"]) > 0

def test_specs_r8_cli_writes_five_files(tmp_path, capsys):
    assert tr.main(["specs-r8", "--out-dir", str(tmp_path)]) == 0
    assert sorted(p.name for p in tmp_path.glob("r8_*.csv")) == [f"r8_{s}.csv" for s in sorted(tr.R8_SETS)]

def test_committed_specs_equal_the_generator(tmp_path):
    assert tr.main(["specs-r8", "--out-dir", str(tmp_path)]) == 0
    for s in tr.R8_SETS:
        assert (tmp_path / f"r8_{s}.csv").read_text() == (REPO / "host" / "timing_specs" / f"r8_{s}.csv").read_text()

def test_no_static_table_is_missing():
    assert h.missing_static() == []

def test_substitute_and_drop_are_recorded():
    notes = []
    rows = h.cells("l7", substitute=("C01",), drop=("T10",), notes=notes)
    assert len(rows) == 46 and any("substitute C01" in n for n in notes) and any("drop T10" in n for n in notes)
    assert any(r.get("p8_change") == "substitute C01" for r in rows)

def test_older_matrices_and_block1_untouched():
    prog = "import json,{pre}matrix_v8 as b,matrix_r8 as c;print(json.dumps([b.cells('l6'),b.cells('lmh'),c.cells('r8a')],sort_keys=True))"
    run = lambda pre: subprocess.run([sys.executable, "-c", prog.format(pre=pre)], capture_output=True, text=True, cwd=str(Path(h.__file__).parent)).stdout
    assert run("") and run("") == run("matrix_r8h,")
