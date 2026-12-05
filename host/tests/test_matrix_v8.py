"""v8 (R7 Phase 7) holdout manifests: registry = the P7-1 tables, counts and ids, helpers equal the v4 / v7 ones where those
cover the case, Ruling 68a (generate rows), timing-day sizing, substitutes / drops, profiles, and that importing matrix_v8
leaves the v4 / v6 / v7 outputs byte-identical."""
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

import matrix_v4 as m4
import matrix_v6 as m6
import matrix_v7 as m7
import matrix_v8 as m8

HOST = Path(__file__).resolve().parent.parent
SINK = "10.155.36.63:9999"


def _arg(a, flag):
    return a[a.index(flag) + 1]


@pytest.fixture(autouse=True)
def radio_target(monkeypatch):
    monkeypatch.setenv("R7_RADIO_TARGET", SINK)


# ---- registry = P7-1 (literal copies of the protocol tables) ---------------------------------------------------------------
L6 = [
    ("L01", "torchvision:resnet101", "resnet101", 224, 2000, "", "core"),
    ("L02", "torchvision:regnet_y_1_6gf", "regnety16", 224, 2400, "", "core"),
    ("L03", "torchvision:efficientnet_b3", "effb3", 300, 1500, "", "core"),
    ("L04", "torchvision:wide_resnet50_2", "wresnet50", 224, 2400, "", "core"),
    ("L05", "yolo12s.pt", "yolo12s", 512, 2400, "", "core"),
    ("L06", "torchvision:resnet50", "resnet50", 288, 2000, "", "core"),
    ("L07", "torchvision:resnext101_32x8d", "resnext101", 224, 2400, "int8s", "core"),
    ("L08", "torchvision:shufflenet_v2_x2_0", "shufv2x20", 224, 1500, "int8s", "core"),
    ("L09", "torchvision:alexnet", "alexnet", 224, 2400, "", "core"),
    ("L10", "torchvision:alexnet", "alexnet", 224, 2000, "int8d", "core"),
    ("L11", "torchvision:vgg16", "vgg16", 224, 1500, "", "core"),
    ("L12", "torchvision:vgg11", "vgg11", 224, 2400, "int8d", "core"),
    ("L13", "torchvision:inception_v3", "inceptionv3", 299, 2000, "", "core"),
    ("L14", "torchvision:inception_v3", "inceptionv3", 299, 2400, "int8s", "core"),
    ("L15", "torchvision:swin_v2_s", "swinv2s", 224, 2000, "", "vit"),
    ("L16", "torchvision:swin_b", "swinb", 224, 1500, "", "vit"),
    ("L17", "torchvision:vit_b_16", "vitb16", 320, 2400, "", "vit"),
    ("L18", "torchvision:maxvit_t", "maxvitt", 288, 2000, "", "vit"),
    ("L19", "torchvision:vit_b_32", "vitb32", 288, 2400, "int8d", "vit"),
    ("L20", "torchvision:swin_t", "swint", 256, 1500, "int8d", "vit"),
]
L6_EST = [425, 110, 230, 600, 245, 370, 400, 35, 50, 35, 900, 450, 300, 130, 650, 800, 1500, 760, 250, 200]
H = [  # id, stem, quant, seq, mhz
    ("H01", "danube3-500m", "fp32", 256, 2400), ("H02", "danube3-500m", "int8-dynamic", 256, 2400), ("H03", "danube3-500m", "fp32", 128, 2000),
    ("H04", "llama-160m", "fp32", 256, 2400), ("H05", "llama-160m", "int8-dynamic", 256, 2400), ("H06", "llama-160m", "int8-dynamic", 128, 2000),
    ("H07", "qwen3-0.6b", "fp32", 256, 2400), ("H08", "qwen3-0.6b", "int8-dynamic", 256, 2400), ("H09", "qwen3-0.6b", "int8-dynamic", 128, 2000),
    ("H10", "gemma-3-1b", "fp32", 256, 2400), ("H11", "gemma-3-1b", "int8-dynamic", 256, 2400), ("H12", "gemma-3-1b", "fp32", 128, 2000),
]


def test_registry_equals_p7_1():
    assert [tuple(x) for x in m8.LOCKBOX6] == L6
    assert [m8.EST_MS[x[0]] for x in m8.LOCKBOX6] == L6_EST
    assert [tuple(x) for x in m8.LM_HOLDOUT] == H
    assert m8.MISSION3 == [("M3A", 2400, True), ("M3B", 2000, False), ("M3C", 1500, False)]
    assert m8.LM_EST == {"danube3-500m": (2.1, 1.07), "llama-160m": (0.62, 0.32), "qwen3-0.6b": (2.65, 1.37), "gemma-3-1b": (4.5, 2.3)}
    assert m8.GENERATE == [("G1", 2400, "danube3-500m", "int8-dynamic", 256, 64), ("G2", 2000, "gemma-3-1b", "fp32", 128, 32),
                           ("G3", 2400, "llama-160m", "fp32", 256, 128)]
    assert m8.SEED == 20261204 and m8.REPEATS == {"l6": 2, "lmh": 2, "m3": 3, "m3-radio": 3, "lmgen": 1}
    assert m8.SUBSTITUTES == {"L07": ("torchvision:resnext101_64x4d", "resnext101x64", 224, 2400, "int8s"),
                              "L08": ("torchvision:shufflenet_v2_x1_5", "shufv2x15", 224, 1500, "int8s"),
                              "L18": ("torchvision:maxvit_t", "maxvitt", 256, 2000, ""),
                              "L20": ("torchvision:swin_t", "swint", 288, 1500, "int8d")}


# ---- groups ---------------------------------------------------------------------------------------------------------------
def test_group_counts_ids_and_families():
    counts = {g: len(m8.cells(g)) for g in ("l6", "m3", "m3-radio", "lmh")}
    assert counts == {"l6": 40, "m3": 6, "m3-radio": 3, "lmh": 24}
    ids = [r["cell_id"] for g in counts for r in m8.cells(g)]
    assert len(ids) == len(set(ids)) == 73
    assert {r["family"] for r in m8.cells("l6")} == {"lockbox6"}
    assert {r["family"] for r in m8.cells("m3") + m8.cells("m3-radio")} == {"mission3"}
    assert {r["family"] for r in m8.cells("lmh")} == {"lmhold"}


def test_id_formats():
    assert "lockbox6_alexnet_int8d_224_t4_2000_r01" in {r["cell_id"] for r in m8.cells("l6")}
    assert "lockbox6_yolo12s_512_t4_2400_r00" in {r["cell_id"] for r in m8.cells("l6")}
    assert {r["cell_id"] for r in m8.cells("m3-radio")} == {f"mission3_M3A_2400_r0{i}" for i in range(3)}
    assert {r["cell_id"] for r in m8.cells("m3")} == {f"mission3_{n}_{m}_r0{i}" for n, m in (("M3B", 2000), ("M3C", 1500)) for i in range(3)}
    assert "lmhold_danube3-500m_int8d_s256_2400_r01" in {r["cell_id"] for r in m8.cells("lmh")}
    assert "lmhold_gemma-3-1b_fp32_s128_2000_r00" in {r["cell_id"] for r in m8.cells("lmh")}


def test_rounds_are_shuffled_per_group_and_deterministic():
    a = m8.cells("l6")
    assert a == m8.cells("l6") and [r["repeat"] for r in a] == [0] * 20 + [1] * 20
    assert [r["cell_id"] for r in a[:20]] != [r["cell_id"].replace("r01", "r00") for r in a[20:]]
    assert m8.cells("l6", 1) != m8.cells("l6", 2)


def test_cell_id8_equals_v4_for_known_models_and_handles_new_ones():
    for cfg, v in [(m4.Cfg("tv:resnet18", 224, 2000), ""), (m4.Cfg("yolo11n", 640, 1500), ""), (m4.Cfg("tv:swin_t", 288, 2400), "int8d"),
                   (m4.Cfg("tv:mobilenet_v2", 224, 2400), "int8s"), (m4.Cfg("yolo11s", 640, 2400), "fp16")]:
        assert m8.cell_id8("lockbox6", m4.model_key(cfg.model), v, cfg.imgsz, cfg.mhz, 1) == m4.cell_id(m4.Cfg(cfg.model, cfg.imgsz, cfg.mhz, variant=v), 1, "lockbox6")
    assert m8.cell_id8("lockbox6", "vgg16", "", 224, 1500, 0) == "lockbox6_vgg16_224_t4_1500_r00"


def test_args8_equals_v4_args_for():
    for cfg in [m4.Cfg("tv:resnet18", 224, 2000), m4.Cfg("yolo11n", 640, 1500), m4.Cfg("tv:efficientnet_b0", 320, 2400), m4.Cfg("yolo11m", 960, 2400),
                m4.Cfg("tv:mobilenet_v3_small", 224, 2400, variant="fp16"), m4.Cfg("yolo11s", 640, 2400, variant="int8s")]:
        assert m8.args8(cfg, cfg.variant, m4.frames(cfg)) == m4.args_for(cfg)
    assert m8.args8(m4.Cfg("tv:vgg16", 224, 1500), "", 30)[:4] == ["--task", "image", "--model", "torchvision:vgg16"]


def test_args8_quant_variants_and_frame_rule():
    a = m8.args8(m4.Cfg("tv:alexnet", 224, 2000), "int8d", 40)
    assert a[-2:] == ["--quant", "int8-dynamic"] and "--quant-weights" not in a
    a = m8.args8(m4.Cfg("tv:resnext101_32x8d", 224, 2400), "int8s", 40)
    assert a[-2:] == ["--quant", "int8-static"] and "--quant-weights" not in a
    rows = {r["p7_id"]: r for r in m8.cells("l6")}
    assert _arg(rows["L05"]["args"], "--frames") == "49" and "--check-image" in rows["L05"]["args"]       # not 30 (v4 YOLO rule)
    assert _arg(rows["L05"]["args"], "--model") == "yolo12s.pt"
    assert _arg(rows["L17"]["args"], "--frames") == "30" and _arg(rows["L08"]["args"], "--frames") == str(math.ceil(12000 / (35 * 2400 / 1500)))
    assert _arg(rows["L11"]["args"], "--frames") == "30" and _arg(rows["L10"]["args"], "--quant") == "int8-dynamic"
    for r in rows.values():
        a = r["args"]
        assert _arg(a, "--threads") == "4" and _arg(a, "--layer-hooks") == "off" and _arg(a, "--warmup") == "10" and "--allow-wifi" not in a
        assert _arg(a, "--serve") == "10" and _arg(a, "--serve-gap-ms") == "200" and _arg(a, "--fan") == "full"
        assert 900 <= r["timeout_s"] and r["timeout_s"] == max(900, math.ceil(1.5 * r["est_s"]))


# ---- LM rows ---------------------------------------------------------------------------------------------------------------
def test_lm_row8_equals_v7_for_every_v7_stem_hot_and_normal():
    for stem in m7.LM_STEMS:
        for quant in ("fp32", "int8-dynamic"):
            for seq, mhz in ((128, 1500), (256, 2400), (512, 2400)):
                assert m8.lm_row8(stem, quant, seq, mhz, 1, "r7lm", "r7lm") == m7.lm_row(stem, quant, seq, mhz, 1)
        for seq in (32, 128, 512):
            assert m8.lm_row8(stem, "fp32", seq, 2400, 0, "r7lmhn", "r7lm", hot=True, serve=False) == m7.lm_row(stem, "fp32", seq, 2400, 0, "r7lmhn", "r7lm", hot=True, serve=False)
            assert m8.lm_row8(stem, "fp32", seq, 2400, 0, "r7lmh", "r7lm", hot=True) == m7.lm_row(stem, "fp32", seq, 2400, 0, "r7lmh", "r7lm", hot=True)
    with pytest.raises(ValueError):
        m8.lm_row8("llama-160m", "fp32", 128, 2000, 0, serve=False)


def test_lmh_rows_hot_class_and_args():
    rows = {r["p7_id"]: r for r in m8.cells("lmh") if r["repeat"] == 0}
    hot = {i for i, s, q, seq, mhz in H if q == "fp32" and mhz == 2400}
    assert hot == {"H01", "H04", "H07", "H10"}
    for i, stem, q, seq, mhz in H:
        a = rows[i]["args"]
        assert _arg(a, "--model") == f"hf-config:{stem}" and _arg(a, "--quant") == q and _arg(a, "--seq") == str(seq)
        assert _arg(a, "--gen") == "32" and _arg(a, "--cpu-mhz") == str(mhz) and _arg(a, "--threads") == "4" and "--allow-wifi" not in a
        if i in hot:
            assert "--frames-by-mode" in a and _arg(a, "--serve") == "0" and "--serve-gap-ms" not in a
        else:
            assert "--frames-by-mode" not in a and int(_arg(a, "--serve")) >= 1 and _arg(a, "--serve-gap-ms") == "200"
    assert _arg(rows["H01"]["args"], "--frames-by-mode") == "prefill=5,decode=12"      # p = 2.1 * 2 = 4.2 s, d = 1.07 s


# ---- missions --------------------------------------------------------------------------------------------------------------
def test_mission_est8_handles_yolo_and_generate_phases():
    items = m8.m5.src_mission.expand(m8.profile8("M3C"))
    est = m8.mission_est8(items, 1500)
    ms = m8.m6.YOLO_MS["yolo11s.pt"]
    expect = 60 + 90 + 3 * 30 + 8 * (15 * ms * 1.6 / 1000 + 20) + 150 * (m4.PROBED_MS[("resnet50", 224)] * 1.6 / 1000 + 0.3) \
        + 100 * m4.PROBED_MS[("efficientnet_b0", 224)] * 1.6 / 1000
    assert est == pytest.approx(expect)
    g3 = m8.mission_est8(m8.m5.src_mission.expand(m8.profile8("G3")), 2400, "fp32")
    p, d = m8.lm_times8("llama-160m", "fp32", 128, 2400)
    assert g3 == pytest.approx(30 + 60 + 3 * (256 * p / 128 + 128 * d) + 3 * 5.0)
    g1 = m8.mission_est8(m8.m5.src_mission.expand(m8.profile8("G1")), 2400, "int8-dynamic")
    p, d = m8.lm_times8("danube3-500m", "int8-dynamic", 128, 2400)
    assert g1 == pytest.approx(60 + 60 + 6 * (256 * p / 128 + 64 * d + 20))


def test_mission_estimates_match_the_protocol():
    est = {n: m8.mission_est8(m8.m5.src_mission.expand(m8.profile8(n)), mhz) for n, mhz, _ in m8.MISSION3}
    assert est["M3B"] > 1800 and 8 * 60 < est["M3A"] < 10 * 60 and 8 * 60 < est["M3C"] < 11 * 60


def test_m3_rows_and_radio_flags():
    a = m8.cells("m3-radio")
    assert all("--allow-wifi" in r["args"] and _arg(r["args"], "--mission") == "host/missions/M3A.json" for r in a)
    assert _arg(a[0]["args"], "--model") == "torchvision:mobilenet_v3_large" and _arg(a[0]["args"], "--frames") == "1"
    for r in m8.cells("m3"):
        assert "--allow-wifi" not in r["args"] and "--serve" not in r["args"] and "--serve-gap-ms" not in r["args"]
        assert r["timeout_s"] == max(900, math.ceil(1.5 * r["est_s"])) and r["est_s"] > 150
    c = next(r for r in m8.cells("m3") if r["cell_id"].startswith("mission3_M3C"))
    assert _arg(c["args"], "--model") == "yolo11s.pt" and _arg(c["args"], "--imgsz") == "640" and "--check-image" in c["args"]
    b = next(r for r in m8.cells("m3") if r["cell_id"].startswith("mission3_M3B"))
    assert _arg(b["args"], "--model") == "torchvision:swin_t" and b["est_s"] > 1800 + 150
    phases = lambda n: m8.m5.src_mission.kinds_in(m8.profile8(n)["phases"])
    assert "radio" in phases("M3A") and not any("radio" in phases(n) for n in ("M3B", "M3C", "G1", "G2", "G3"))


def test_radio_target_refuses_the_recorder(monkeypatch):
    monkeypatch.setenv("R7_RADIO_TARGET", "192.168.0.11:9999")
    with pytest.raises(ValueError):
        m8.profiles8()
    monkeypatch.delenv("R7_RADIO_TARGET")
    with pytest.raises(ValueError):
        m8.profiles8()


def test_profiles_validate_and_never_target_the_recorder():
    profs = m8.profiles8()
    assert set(profs) == {"M3A", "M3B", "M3C", "G1", "G2", "G3"}
    for n, p in profs.items():
        m8.m5.src_mission.validate(p)
        assert "192.168.0.11" not in json.dumps(p) and p["name"] == n
    tx = [ph for ph in profs["M3A"]["phases"][3]["phases"] if ph["kind"] == "radio"]
    assert tx == [{"kind": "radio", "duration_s": 30, "mode": "tx", "target": SINK, "mbps": 5}]
    assert profs["M3A"]["phases"][-2] == {"kind": "radio", "duration_s": 60, "mode": "idle"}


def test_committed_profiles_match_the_generator():
    for n, p in m8.profiles8().items():
        assert json.loads((HOST / "missions" / f"{n}.json").read_text()) == p, n


# ---- generate rows and Ruling 68 -------------------------------------------------------------------------------------------
def test_generate_args8_shape():
    a = m8.generate_args8(m8.GENERATE[1])
    assert a == ["--task", "lm", "--model", "hf-config:gemma-3-1b", "--quant", "fp32", "--seq", "128", "--gen", "32", "--cpu-mhz", "2000",
                 "--fan", "full", "--sampler", "monsoon", "--perf-counters", "on", "--holdout", "none", "--threads", "4", "--frames", "1",
                 "--warmup", "2", "--no-bench", "--layer-hooks", "off", "--sysfs-period-s", m8.m3.SYSFS_PERIOD_S,
                 "--mission", "host/missions/G2.json"]


def _gen_row(model="hf-config:llama-160m", seq=256, p=256, n=128):
    prof = {"name": "X", "phases": [{"kind": "generate", "model": model, "prompt_tokens": p, "new_tokens": n, "requests": 1}]}
    return {"cell_id": "x", "args": ["--model", "hf-config:llama-160m", "--seq", str(seq)]}, prof


def test_ruling_68a_mirrors_the_runtime():
    m8.check_generate_row(*_gen_row())                                       # P + N > --seq is fine: only P <= --seq and max positions count
    m8.check_generate_row(*_gen_row(p=1920, n=128, seq=2048))                # 2048 == max_position_embeddings of llama-160m
    with pytest.raises(ValueError, match="Ruling 68a.*model"):
        m8.check_generate_row(*_gen_row(model="hf-config:gemma-3-1b"))
    with pytest.raises(ValueError, match="Ruling 68a.*outside 1..--seq"):
        m8.check_generate_row(*_gen_row(seq=128))                            # P 256 > --seq 128
    row, prof = _gen_row()
    prof["phases"][0]["prompt_tokens"] = 0
    with pytest.raises(ValueError, match="Ruling 68a.*outside 1..--seq"):
        m8.check_generate_row(row, prof)
    prof["phases"][0].update(prompt_tokens=256, new_tokens=0)
    with pytest.raises(ValueError, match="Ruling 68a.*new_tokens"):
        m8.check_generate_row(row, prof)
    with pytest.raises(ValueError, match="Ruling 68a.*max_position_embeddings 2048"):
        m8.check_generate_row(*_gen_row(p=256, n=1793))
    row, prof = _gen_row()
    prof["phases"] = [{"kind": "repeat", "times": 2, "phases": prof["phases"] + [{"kind": "idle", "duration_s": 1}]}]
    m8.check_generate_row(row, prof)                                         # nested generate phases are checked too
    prof["phases"][0]["phases"][0]["new_tokens"] = 5000
    with pytest.raises(ValueError, match="Ruling 68a"):
        m8.check_generate_row(row, prof)


def test_lmgen_group_as_pre_registered():
    rows = m8.cells("lmgen")
    assert len(rows) == 3 and {r["family"] for r in rows} == {"lmhold"} and len({r["cell_id"] for r in rows}) == 3


def test_lmgen_profiles_are_the_protocol_ones():
    profs = m8.profiles8()
    g1 = profs["G1"]["phases"]
    assert g1[0] == {"kind": "idle", "duration_s": 60} and g1[2] == {"kind": "idle", "duration_s": 60}
    assert g1[1] == {"kind": "repeat", "times": 6, "phases": [
        {"kind": "generate", "model": "hf-config:danube3-500m", "prompt_tokens": 256, "new_tokens": 64, "requests": 1},
        {"kind": "idle", "duration_s": 20}]}
    assert profs["G2"]["phases"][1]["times"] == 3 and profs["G2"]["phases"][-1]["duration_s"] == 120
    assert profs["G3"]["phases"][1] == {"kind": "generate", "model": "hf-config:llama-160m", "prompt_tokens": 256, "new_tokens": 128,
                                        "requests": 3, "gap_s": 5}


def test_lmgen_rows_without_the_check():
    """The row builder itself (everything but the Ruling 68a verdict): ids, family, args, no --frames-by-mode (run.py rejects it with --mission)."""
    rows = m8.lmgen_rows(check=False)
    assert [r["cell_id"] for r in sorted(rows, key=lambda r: r["cell_id"])] == ["lmgen_G1_2400_r00", "lmgen_G2_2000_r00", "lmgen_G3_2400_r00"]
    for r in rows:
        assert r["family"] == "lmhold" and "--frames-by-mode" not in r["args"] and _arg(r["args"], "--frames") == "1"
        assert "--allow-wifi" not in r["args"] and r["timeout_s"] == max(900, math.ceil(1.5 * r["est_s"]))


# ---- timing day, substitutes, drops ---------------------------------------------------------------------------------------
def _timing(path, model, imgsz, quant, mhz, mean, refused=False, started="2026-12-06T10:00:00+00:00", **extra):
    path.write_text(json.dumps({"schema": "r7-timing-1", "model": model, "task": "image", "imgsz": imgsz, "quant": quant, "threads": 4, "batch": 1,
                                "cpu_mhz_requested": mhz, "arm_mhz_max": mhz, "refused": refused, "started_utc": started,
                                "latency_ms_per_image": {"mean": mean, "median": mean}, **extra}))


def test_timing_dir_sizes_frames_and_prints_the_rest(tmp_path):
    _timing(tmp_path / "a.json", "torchvision:vgg16", 224, "fp32", 1500, 100.0)          # 120 frames instead of 30 (est 1440 ms)
    _timing(tmp_path / "b.json", "yolo12s.pt", 512, "fp32", 2400, 500.0, refused=True)   # refused: ignored, estimate stays (49)
    notes = []
    rows = {r["p7_id"]: r for r in m8.cells("l6", timing_dir=tmp_path, notes=notes)}
    assert _arg(rows["L11"]["args"], "--frames") == "120" and _arg(rows["L05"]["args"], "--frames") == "49"
    assert any("L05" in n and "no timing file" in n for n in notes) and not any("L11" in n for n in notes)
    assert sum("no timing file" in n for n in notes) == 19


def test_timing_dir_lm_per_mode_counts(tmp_path):
    for mode, ms in (("prefill", 3000.0), ("decode", 500.0)):
        _timing(tmp_path / f"{mode}.json", "hf-config:danube3-500m", 224, "fp32", 2400, ms, task="lm", mode=mode, seq=256)
    notes = []
    rows = {r["p7_id"]: r for r in m8.cells("lmh", timing_dir=tmp_path, notes=notes)}
    assert _arg(rows["H01"]["args"], "--frames-by-mode") == f"prefill={m7.lm_hot_frames(3.0)},decode={m7.lm_hot_frames(0.5)}"
    assert _arg(rows["H04"]["args"], "--frames-by-mode") == f"prefill={m7.lm_hot_frames(1.24)},decode={m7.lm_hot_frames(0.32)}"   # no file: LM_EST
    assert any("H04" in n and "no timing file" in n for n in notes)


def test_substitute_and_drop_are_recorded_and_printed():
    notes = []
    rows = m8.cells("l6", substitute=("L07", "L20"), drop=("L11",), notes=notes)
    ids = {r["cell_id"] for r in rows}
    assert len(rows) == 38 and "lockbox6_resnext101x64_int8s_224_t4_2400_r00" in ids and "lockbox6_swint_int8d_288_t4_1500_r01" in ids
    assert not any("vgg16" in i for i in ids) and not any("lockbox6_resnext101_int8s" in i for i in ids)
    sub = next(r for r in rows if r["p7_id"] == "L07")
    assert sub["p7_change"] == "substitute L07" and _arg(sub["args"], "--model") == "torchvision:resnext101_64x4d" and _arg(sub["args"], "--quant") == "int8-static"
    assert all("p7_change" not in r for r in rows if r["p7_id"] not in ("L07", "L20"))
    assert any("substitute L07" in n for n in notes) and any("drop L11" in n for n in notes)
    with pytest.raises(ValueError):
        m8.cells("l6", substitute=("L01",))
    with pytest.raises(ValueError):
        m8.cells("l6", drop=("L99",))


# ---- the CLI ---------------------------------------------------------------------------------------------------------------
def test_main_writes_manifest_and_profiles(tmp_path, capsys, monkeypatch):
    out = tmp_path / "m" / "l6.jsonl"
    assert m8.main(["l6", "--out", str(out)]) == 0
    assert len(out.read_text().splitlines()) == 40 and "40 cells" in capsys.readouterr().out
    assert m8.main(["m3-radio", "--out", str(tmp_path / "r.jsonl")]) == 0
    assert m8.main(["lmgen", "--out", str(tmp_path / "g.jsonl")]) == 0
    capsys.readouterr()
    monkeypatch.setattr(m8, "GENERATE", [("G3", 2400, "llama-160m", "fp32", 128, 128)])     # P 256 > --seq 128: refused, nothing written
    assert m8.main(["lmgen", "--out", str(tmp_path / "bad.jsonl")]) == 2
    assert not (tmp_path / "bad.jsonl").exists() and "Ruling 68a" in capsys.readouterr().out


# ---- v4 / v6 / v7 are untouched --------------------------------------------------------------------------------------------
DUMP = """
import json, sys
import matrix_v4 as m4, matrix_v6 as m6, matrix_v7 as m7
if sys.argv[1] == "after":
    import matrix_v8
out = {"v4": [m4.cells(p) for p in ("deploy", "lockbox3")], "v6": [m6.cells(p) for p in ("train", "holdout")],
       "v7": {g: m7.cells(g) for g in m7.GROUPS}, "probed": sorted(map(str, m4.PROBED_MS.items())), "short": m4.SHORT, "lm_times": m7.LM_TIMES}
print(json.dumps(out, sort_keys=True))
"""


def test_v4_v6_v7_outputs_are_byte_identical_after_importing_v8(tmp_path):
    env = {**__import__("os").environ, "R7_RADIO_TARGET": SINK}
    run = lambda which: subprocess.run([sys.executable, "-c", DUMP, which], cwd=HOST, env=env, capture_output=True, text=True, check=True).stdout
    before, after = run("before"), run("after")
    assert before == after and len(before) > 100000


# ---- Ruling 71: write order, hf_config, radio target only when needed ---------------------------------------------------------
def _write_profiles_dir(tmp_path, monkeypatch):
    """Redirect host/missions to tmp_path/missions so a test never touches the committed profiles."""
    d = tmp_path / "missions"
    d.mkdir()
    monkeypatch.setattr(m8.m5, "profile_path", lambda n: d / f"{n}.json")
    return d


def test_main_write_profiles_normal_path(tmp_path, monkeypatch, capsys):
    d = _write_profiles_dir(tmp_path, monkeypatch)
    assert m8.main(["lmgen", "--out", str(tmp_path / "g.jsonl"), "--write-profiles"]) == 0
    assert sorted(p.name for p in d.iterdir()) == ["G1.json", "G2.json", "G3.json"]
    assert json.loads((d / "G2.json").read_text()) == m8.profile8("G2") and (tmp_path / "g.jsonl").exists()
    assert m8.main(["m3-radio", "--out", str(tmp_path / "r.jsonl"), "--write-profiles"]) == 0
    assert json.loads((d / "M3A.json").read_text()) == m8.profile8("M3A", SINK)


def test_main_write_profiles_refusal_writes_nothing(tmp_path, monkeypatch, capsys):
    d = _write_profiles_dir(tmp_path, monkeypatch)
    monkeypatch.setattr(m8, "GENERATE", [("G3", 2400, "llama-160m", "fp32", 128, 128)])     # P 256 > --seq 128: Ruling 68a refuses
    assert m8.main(["lmgen", "--out", str(tmp_path / "g.jsonl"), "--write-profiles"]) == 2
    assert "Ruling 68a" in capsys.readouterr().out
    assert list(d.iterdir()) == [] and not (tmp_path / "g.jsonl").exists()


def test_missing_hf_config_exits_2_with_a_message(tmp_path, monkeypatch, capsys):
    with pytest.raises(ValueError, match="no HF config .*nosuch-model.json"):
        m8.max_positions("nosuch-model")
    d = _write_profiles_dir(tmp_path, monkeypatch)
    monkeypatch.setattr(m8, "HF_CONFIG_DIR", tmp_path / "no_such_dir")                  # every stem is now missing
    assert m8.main(["lmgen", "--out", str(tmp_path / "g.jsonl"), "--write-profiles"]) == 2
    assert "no HF config" in capsys.readouterr().out and list(d.iterdir()) == []


def test_radio_target_needed_only_for_a_radio_profile(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("R7_RADIO_TARGET")
    d = _write_profiles_dir(tmp_path, monkeypatch)
    for g, names in (("m3", ["M3B", "M3C"]), ("lmgen", ["G1", "G2", "G3"])):
        assert m8.main([g, "--out", str(tmp_path / f"{g}.jsonl"), "--write-profiles"]) == 0, g
        assert all((d / f"{n}.json").exists() for n in names)
    assert not (d / "M3A.json").exists()
    assert m8.main(["m3-radio", "--out", str(tmp_path / "r.jsonl"), "--write-profiles"]) == 2     # M3A: refused, nothing written
    assert "R7_RADIO_TARGET" in capsys.readouterr().out and not (d / "M3A.json").exists() and not (tmp_path / "r.jsonl").exists()
    assert m8.main(["m3-radio", "--out", str(tmp_path / "r.jsonl")]) == 2
    assert set(m8.profiles8(["M3B", "G1"])) == {"M3B", "G1"}


# ---- LM timing key shapes: what src/timing.py writes is what both readers key on ---------------------------------------------
FIXTURES = HOST / "tests" / "fixtures" / "timing_lm"


def _timing_py_lm_keys() -> set:
    """Keys src/timing.py main() writes into an LM record: the `out = {...}` literal plus the `if a.task == "lm"` update (read with ast:
    timing.py imports torch)."""
    import ast
    main = next(n for n in ast.parse((HOST.parent / "src" / "timing.py").read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "main")
    keys = set()
    for n in ast.walk(main):
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "out" and isinstance(n.value, ast.Dict):
            keys |= {k.value for k in n.value.keys}
        if isinstance(n, ast.If) and "a.task" in ast.unparse(n.test) and "'lm'" in ast.unparse(n.test):
            keys |= {k.value for c in ast.walk(n) if isinstance(c, ast.Call) and ast.unparse(c.func) == "out.update" for k in c.args[0].keys}
    return keys


def test_lm_timing_fixture_has_exactly_the_keys_timing_py_writes():
    want = _timing_py_lm_keys()
    assert {"mode", "seq", "gen", "latency_ms_per_frame", "latency_ms_per_image", "cpu_mhz_requested", "model", "quant"} <= want
    for mode in ("prefill", "decode"):
        assert set(json.loads((FIXTURES / f"{mode}.json").read_text())) == want, mode


def test_matrix_v8_reads_the_timing_py_lm_record():
    img, lm = m8.load_timings(FIXTURES)
    assert img == {} and lm == {("hf-config:smollm2-135m", "fp32", 128, 2400, "prefill"): 0.6,
                                ("hf-config:smollm2-135m", "fp32", 128, 2400, "decode"): 0.31}


def test_analytics_load_lm_timing_reads_the_timing_py_lm_record():
    """analytics' reader in a subprocess in analytics/ (its modules share names with host's; no sys.path mixing)."""
    code = ("import json, sys, lm\n" "t = lm.load_lm_timing(sys.argv[1], [])\n"
            "print(json.dumps({'|'.join(map(str, k)): [v.prefill_ms_per_token, v.decode_ms_per_token] for k, v in t.items()}))")
    p = subprocess.run([sys.executable, "-c", code, str(FIXTURES)], cwd=HOST.parent / "analytics", capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    assert json.loads(p.stdout) == {"smollm2-135m|128|fp32|2400": [pytest.approx(600.0 / 128), 310.0]}
