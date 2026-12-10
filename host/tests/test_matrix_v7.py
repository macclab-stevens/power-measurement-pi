"""v7 (R7) cell plan: group counts, unique ids, run.py arguments of one cell per kind, valid profiles, the radio target."""
import json

import pytest

import matrix_v7 as m7


@pytest.fixture(autouse=True)
def radio_target(monkeypatch):
    monkeypatch.setenv("R7_RADIO_TARGET", "192.168.0.50:5005")


def _arg(a, flag):
    return a[a.index(flag) + 1]


def _row(group, prefix):
    return next(r for r in m7.cells(group) if r["cell_id"].startswith(prefix))


def test_group_counts_and_unique_ids():
    assert len(m7.cells("r7lm")) == 104 and len(m7.cells("r7lm-probe")) == 2 and len(m7.cells("r7p")) == 18 and len(m7.cells("r7p-radio")) == 8
    q = m7.cells("r7q")
    assert len(q) == 2 * (18 + len(m7.twins()) + 6 + 8 + 4 + 6)         # Ruling 37: 1500 MHz restored for the int8 and new-size units
    ids = [r["cell_id"] for g in m7.GROUPS for r in m7.cells(g)]
    assert len(ids) == len(set(ids))
    assert {r["family"] for g in m7.GROUPS for r in m7.cells(g)} == set(m7.GROUPS) - {"r7lm-hot"}   # r7lm-hot rows are family r7lm


def test_twins_are_unmeasured_fp32_cells():
    assert m7.twins() == m7.EXPECTED_TWINS
    for model, mhz in m7.twins():
        assert (model, 224, mhz) not in m7.measured_fp32()


def test_fp16_group_has_no_vit():
    fp16 = [r for r in m7.cells("r7q") if "--quant" in r["args"] and _arg(r["args"], "--quant") == "fp16"]
    assert len(fp16) == 8 and not any("vit" in r["model_key"] for r in fp16)


def test_torchvision_int8_static_args():
    a = _row("r7q", "r7q_resnet18_int8s_224_t4_2000")["args"]
    assert _arg(a, "--model") == "torchvision:resnet18" and _arg(a, "--quant") == "int8-static"
    assert "--quant-weights" not in a and _arg(a, "--cpu-mhz") == "2000" and _arg(a, "--layer-hooks") == "off"


def test_yolo_int8_static_and_sizes_and_dynamic():
    a = _row("r7q", "r7q_yolov8s_int8s_640")["args"]
    assert _arg(a, "--model") == "yolov8s.pt" and _arg(a, "--quant-weights") == "models/yolov8s_int8s.pt"
    a = _row("r7q", "r7q_vitb16_288")["args"]
    assert _arg(a, "--imgsz") == "288" and "--quant" not in a
    a = _row("r7q", "r7q_swins_int8d_224")["args"]
    assert _arg(a, "--quant") == "int8-dynamic" and _arg(a, "--cpu-mhz") == "2400"


def test_lm_args_and_bf16_and_probe():
    a = _row("r7lm", "r7lm_smollm2-135m_int8d_s128_1500")["args"]
    assert a[:4] == ["--task", "lm", "--model", "hf-config:smollm2-135m"] and _arg(a, "--seq") == "128"
    assert _arg(a, "--gen") == "32" and _arg(a, "--quant") == "int8-dynamic" and _arg(a, "--cpu-mhz") == "1500"
    assert sum("bf16" in r["cell_id"] for r in m7.cells("r7lm")) == 4
    probe = m7.cells("r7lm-probe")
    assert [(_arg(r["args"], "--model"), _arg(r["args"], "--quant"), _arg(r["args"], "--seq")) for r in probe] == [
        ("hf-config:tinyllama-1.1b", "fp32", "512"), ("hf-config:qwen2.5-0.5b", "int8-dynamic", "512")]


def test_lm_cells_are_bounded():
    for r in m7.cells("r7lm") + m7.cells("r7lm-probe"):
        f = int(_arg(r["args"], "--frames"))
        assert 5 <= f <= m7.LM_MAX_FRAMES and r["est_s"] < 3600 and r["timeout_s"] >= m7.TIMEOUT_FLOOR_S
        assert f == 5 or r["measured_window_s"] <= m7.LM_CELL_BUDGET_S      # M9: the window floor can exceed the 150 s target, never the budget


def test_peripheral_cells():
    a = _row("r7p", "r7p_camera_fps15_1500_r00")["args"]
    assert _arg(a, "--mission") == "host/missions/r7p_camera_fps15.json" and "--allow-wifi" not in a
    assert "--serve" not in a and _arg(a, "--frames") == "1" and _arg(a, "--cpu-mhz") == "1500"
    a = _row("r7p-radio", "r7p_radio_tx5_2400_r01")["args"]
    assert "--allow-wifi" in a and _arg(a, "--mission") == "host/missions/r7p_radio_tx5.json"
    assert sum("--allow-wifi" in r["args"] for r in m7.cells("r7p")) == 0
    assert all("--allow-wifi" in r["args"] for r in m7.cells("r7p-radio"))
    duty = [r for r in m7.cells("r7p") if "duty" in r["cell_id"]]
    assert len(duty) == 6 and not any("concurrent" in r["cell_id"] for r in duty)


def test_profiles_validate():
    profs = m7.profiles()
    assert len(m7.profiles(with_radio=False)) == 9 and len(profs) == 3 + 6 + 4
    for name, p in profs.items():
        m7.m5.src_mission.validate(p)
    kinds = set().union(*(m7.m5.src_mission.kinds_in(p["phases"]) for p in profs.values()))
    assert {"camera", "radio", "infer", "load", "repeat"} <= kinds
    txt = json.dumps(profs)
    assert "192.168.0.11" not in txt and "192.168.0.50:5005" in txt


def test_radio_target_required(monkeypatch):
    monkeypatch.delenv("R7_RADIO_TARGET")
    with pytest.raises(ValueError, match="R7_RADIO_TARGET"):
        m7.cells("r7p-radio")
    monkeypatch.setenv("R7_RADIO_TARGET", "192.168.0.11:5005")
    with pytest.raises(ValueError, match="recorder"):
        m7.cells("r7p-radio")
    monkeypatch.delenv("R7_RADIO_TARGET")
    assert len(m7.cells("r7q")) and len(m7.cells("r7lm")) and len(m7.cells("r7p")) == 18   # no target needed


def test_radio_group_is_contiguous_and_separate():
    rows = m7.cells("r7p-radio")
    assert all(r["family"] == "r7p-radio" and "radio" in r["cell_id"] for r in rows)
    assert not any("radio" in r["cell_id"] for r in m7.cells("r7p"))
    assert [r["round"] for r in rows] == [0] * 4 + [1] * 4


def test_manifest_needs_written_profiles(tmp_path, capsys, monkeypatch):
    with monkeypatch.context() as mp:      # a checkout without the radio profiles (they embed the operator's sink target)
        mp.setattr(m7.m5, "HERE", tmp_path / "host")
        assert m7.main(["r7p-radio", "--out", str(tmp_path / "x.jsonl")]) == 2
    assert "--write-profiles" in capsys.readouterr().out and not (tmp_path / "x.jsonl").exists()
    assert m7.main(["r7p", "--out", str(tmp_path / "y.jsonl")]) == 0


def test_import_does_not_mutate_matrix_v4():
    import matrix_v4 as m4
    assert ("vit_b_16", 288) not in m4.PROBED_MS and ("vit_b_16", 288) in m7.PROBED_MS


# NOTE: the reviewer verified every generated argument list against src/run.py (build_parser / parse_args): 192 of 200
# cells parse as generated; the 8 radio cells parse once their written profile files exist (--write-profiles).


def test_committed_profiles_match():
    for name, p in m7.profiles().items():
        f = m7.m5.profile_path(name)
        if not name.startswith("r7p_radio"):                   # radio profiles carry the operator's target: not committed
            assert json.loads(f.read_text()) == p, name


def test_deterministic_and_rounds():
    assert m7.cells("r7q", 1) == m7.cells("r7q", 1) and m7.cells("r7q", 1) != m7.cells("r7q", 2)


def test_r7q_has_1500_mhz_for_the_int8_and_new_size_units():
    """Ruling 37: a single clock leaves the int8 x clock power interaction unidentifiable."""
    q = m7.cells("r7q")

    def clocks(pred):
        return sorted({int(_arg(r["args"], "--cpu-mhz")) for r in q if pred(r)})
    tv_int8 = lambda r: "--quant" in r["args"] and _arg(r["args"], "--quant") == "int8-static" and _arg(r["args"], "--model").startswith("torchvision")
    assert clocks(tv_int8) == [1500, 2000, 2400]
    assert clocks(lambda r: "int8d" in r["cell_id"]) == [1500, 2400]
    assert clocks(lambda r: r["cell_id"].startswith(("r7q_vitb16_288", "r7q_vitb16_384", "r7q_swint_288"))) == [1500, 2400]
    assert clocks(lambda r: "yolo" in r["cell_id"] and "int8s" in r["cell_id"]) == [2000, 2400]     # YOLO unchanged
    assert clocks(lambda r: _arg(r["args"], "--quant") == "fp16" if "--quant" in r["args"] else "fp16" in r["cell_id"]) == [2400]
    assert any(mhz == 1500 for _, mhz in m7.twins())                                                  # fp32 twins at 1500 are added


def test_r7q_per_group_counts_are_pinned():
    q = m7.cells("r7q")
    by = {}
    for r in q:
        k = ("yolo_int8" if "yolo" in r["cell_id"] and "int8s" in r["cell_id"] else "int8d" if "int8d" in r["cell_id"] else
             "fp16" if "fp16" in r["cell_id"] else "tv_int8" if "int8s" in r["cell_id"] else
             "new_size" if r["cell_id"].startswith(("r7q_vitb16_288", "r7q_vitb16_384", "r7q_swint_288")) else "fp32_twin")
        by[k] = by.get(k, 0) + 1
    assert by == {"tv_int8": 36, "fp32_twin": 2 * len(m7.twins()), "yolo_int8": 12, "int8d": 16, "fp16": 8, "new_size": 12}


def test_lm_windows_and_warmup_meet_the_floors():
    """M9: warm-up >= 10 s and each mode's measured window >= 12 s, within the per-cell budget."""
    for r in m7.cells("r7lm") + m7.cells("r7lm-probe"):
        a = r["args"]
        stem, quant, seq = _arg(a, "--model").split(":")[1], _arg(a, "--quant"), int(_arg(a, "--seq"))
        p, d = m7.lm_times(stem, quant, seq, int(_arg(a, "--cpu-mhz")))
        f, w = int(_arg(a, "--frames")), int(_arg(a, "--warmup"))
        assert f * min(p, d) >= m7.LM_MODE_WINDOW_S - 1e-6 or f * (p + d) >= m7.LM_CELL_BUDGET_S - (p + d)   # floor, unless the budget binds
        assert w * (p + d) >= m7.LM_WARMUP_S - 1e-6 and w >= 2
        assert r["measured_window_s"] == pytest.approx(f * (p + d), abs=0.1) and r["measured_window_s"] <= m7.LM_CELL_BUDGET_S + (p + d)


def test_lm_estimate_counts_decode_and_the_oracle():
    p, d = m7.lm_times("tinyllama-1.1b", "fp32", 512, 2400)
    r = _row("r7lm-probe", "r7lmprobe_tinyllama-1.1b_fp32_s512")
    f, w = int(_arg(r["args"], "--frames")), int(_arg(r["args"], "--warmup"))
    assert int(_arg(r["args"], "--serve")) == 1 and r["lm_serve"] == 1
    expect = (m7.TASK_OVERHEAD_S + (f + w) * (p + d) + (p + m7.LM_GEN * d) + m7.LM_LOAD_S + 1 * (p + d + 0.2))
    assert r["est_s"] == pytest.approx(expect, abs=0.1) and r["timeout_s"] == max(m7.TIMEOUT_FLOOR_S, __import__('math').ceil(1.5 * expect))
    assert r["est_s"] > 450          # the oracle's uncropped generation (about 100 s) is in


def _lm_cell(stem, short, seq, mhz):
    return next(r for r in m7.cells("r7lm") if r["cell_id"].startswith(f"r7lm_{stem}_{short}_s{seq}_{mhz}_r"))


def test_lm_serve_block_is_sized_by_time_ruling_42():
    """Ruling 42: the serve block is at most LM_SERVE_BUDGET_S long (thermal tail), at least one request."""
    long_ = _lm_cell("tinyllama-1.1b", m7.QSHORT["fp32"], 512, 2400)
    short = _lm_cell("smollm2-135m", m7.QSHORT["int8-dynamic"], 32, 2400)
    assert int(_arg(long_["args"], "--serve")) == 1 and long_["lm_serve"] == 1
    assert int(_arg(short["args"], "--serve")) == 10 and short["lm_serve"] == 10
    for r in m7.cells("r7lm") + m7.cells("r7lm-probe"):
        a = r["args"]
        p, d = m7.lm_times(_arg(a, "--model").split(":")[1], _arg(a, "--quant"), int(_arg(a, "--seq")), int(_arg(a, "--cpu-mhz")))
        n = int(_arg(a, "--serve"))
        assert n == r["lm_serve"] and _arg(a, "--serve-gap-ms") == "200"
        assert n == 1 or n * (p + d) <= m7.LM_SERVE_BUDGET_S + 1e-6


def test_image_cells_keep_the_standard_serve_block():
    for r in m7.cells("r7q"):
        a = r["args"]
        i = a.index("--serve")
        assert tuple(a[i:i + 4]) == tuple(m7.m3.SERVE) and "lm_serve" not in r


# ---- Task 14c / Ruling 43: r7lm-hot (per-mode frames for the fp32 2400 MHz LM cells) ----------------------------------
def test_r7lm_and_probe_manifests_are_unchanged_by_task_14c():
    """The sha256 of the manifests as generated before Task 14c (hot=False must be byte-identical), plus the structure."""
    import hashlib
    for g, n, h in (("r7lm", 104, "ee383968839331ba"), ("r7lm-probe", 2, "fd702002acec65a0")):
        rows = m7.cells(g)
        assert len(rows) == n and hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()[:16] == h
        assert not any("--frames-by-mode" in r["args"] or "lm_frames_by_mode" in r for r in rows)


def _hot(stem, seq):
    return next(r for r in m7.cells("r7lm-hot") if r["cell_id"].startswith(f"r7lmh_{stem}_{m7.QSHORT['fp32']}_s{seq}_2400_r"))


def test_hot_expected_counts():
    a = _hot("smollm2-135m", 512)["args"]
    assert _arg(a, "--frames-by-mode") == "prefill=5,decode=39" and _arg(a, "--frames") == "39"
    r = _hot("tinyllama-1.1b", 512)
    assert _arg(r["args"], "--frames-by-mode") == "prefill=2,decode=5" and _arg(r["args"], "--frames") == "5"
    assert r["lm_frames_by_mode"] == {"prefill": 2, "decode": 5}


def test_hot_group_shape():
    rows = m7.cells("r7lm-hot")
    assert len(rows) == 30 and len({r["cell_id"] for r in rows}) == 30
    for r in rows:
        a = r["args"]
        assert r["cell_id"].startswith("r7lmh_") and r["family"] == "r7lm"
        assert _arg(a, "--quant") == "fp32" and _arg(a, "--cpu-mhz") == "2400" and int(_arg(a, "--seq")) in (32, 128, 512)
    assert sorted({r["cell_id"].split("_")[1] for r in rows}) == sorted(m7.LM_STEMS)
    assert [r["round"] for r in rows] == [0] * 15 + [1] * 15


def test_hot_windows_are_capped_and_meet_the_floor():
    for r in m7.cells("r7lm-hot"):
        a = r["args"]
        p, d = m7.lm_times(_arg(a, "--model").split(":")[1], "fp32", int(_arg(a, "--seq")), 2400)
        by = r["lm_frames_by_mode"]
        for mode, t in (("prefill", p), ("decode", d)):
            n = by[mode]
            assert n * t <= m7.LM_HOT_MODE_S + 1e-6 or n == m7.LM_HOT_MIN_FRAMES
            assert n * t >= m7.LM_MODE_WINDOW_S - 1e-6 or n * t > m7.LM_HOT_MODE_S - t   # n sits at the 30 s cap
        assert _arg(a, "--frames-by-mode") == f"prefill={by['prefill']},decode={by['decode']}"
        assert int(_arg(a, "--frames")) == max(by.values())
        assert r["measured_window_s"] == pytest.approx(by["prefill"] * p + by["decode"] * d, abs=0.1)
        w = int(_arg(a, "--warmup"))
        assert w * (p + d) >= m7.LM_WARMUP_S - 1e-6 and w >= 2
        n_serve = int(_arg(a, "--serve"))
        assert n_serve == r["lm_serve"] == max(1, min(m7.LM_SERVE, int(m7.LM_SERVE_BUDGET_S // (p + d))))
        expect = (m7.TASK_OVERHEAD_S + w * (p + d) + by["prefill"] * p + by["decode"] * d + (p + m7.LM_GEN * d)
                  + m7.LM_LOAD_S + n_serve * (p + d + 0.2))
        assert r["est_s"] == pytest.approx(expect, abs=0.1)


def test_hot_cli_writes_the_group(tmp_path, capsys):
    out = tmp_path / "hot.jsonl"
    assert m7.main(["r7lm-hot", "--out", str(out)]) == 0
    assert len(out.read_text().splitlines()) == 30 and "30 cells" in capsys.readouterr().out


# ---- Task 14e / Ruling 48: serve-less hot LM cells, group r7lm-hot-noserve ----------------------------------------------
def test_manifests_are_unchanged_by_task_14e():
    """sha256 of every pre-14e group (serve=True is the default and must stay byte-identical)."""
    import hashlib
    for g, n, h in (("r7lm", 104, "ee383968839331ba"), ("r7lm-probe", 2, "fd702002acec65a0"),
                    ("r7lm-hot", 30, "824fbe61775ef158"), ("r7q", 100, "4d53cbea7cbfebae")):
        rows = m7.cells(g)
        assert len(rows) == n and hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()[:16] == h


def test_serve_false_row_drops_the_serve_block_only():
    hot = m7.lm_row("qwen2.5-0.5b", "fp32", 512, 2400, 0, "r7lmhn", "r7lm", hot=True)
    ns = m7.lm_row("qwen2.5-0.5b", "fp32", 512, 2400, 0, "r7lmhn", "r7lm", hot=True, serve=False)
    a = ns["args"]
    assert _arg(a, "--serve") == "0" and "--serve-gap-ms" not in a and ns["lm_serve"] == 0
    p, d = m7.lm_times("qwen2.5-0.5b", "fp32", 512, 2400)
    n_serve = hot["lm_serve"]
    assert n_serve > 0 and ns["est_s"] == pytest.approx(hot["est_s"] - n_serve * (p + d + 0.2), abs=0.1)
    assert ns["timeout_s"] == max(m7.TIMEOUT_FLOOR_S, int(-(-1.5 * ns["est_s"] // 1)))
    for f in ("--frames", "--frames-by-mode", "--warmup"):
        assert _arg(a, f) == _arg(hot["args"], f)
    assert ns["lm_frames_by_mode"] == hot["lm_frames_by_mode"] and ns["measured_window_s"] == hot["measured_window_s"]
    assert ns["cell_id"] == "r7lmhn_qwen2.5-0.5b_fp32_s512_2400_r00"


def test_serve_false_requires_hot():
    with pytest.raises(ValueError):
        m7.lm_row("qwen2.5-0.5b", "fp32", 512, 2400, 0, serve=False)


def test_noserve_group_cells(tmp_path, capsys):
    out = tmp_path / "ns.jsonl"
    assert m7.main(["r7lm-hot-noserve", "--units", "qwen2.5-0.5b:512", "--out", str(out)]) == 0
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    assert sorted(r["cell_id"] for r in rows) == ["r7lmhn_qwen2.5-0.5b_fp32_s512_2400_r00", "r7lmhn_qwen2.5-0.5b_fp32_s512_2400_r01"]
    assert all(r["family"] == "r7lm" and r["lm_serve"] == 0 and _arg(r["args"], "--serve") == "0" for r in rows)
    assert "2 cells" in capsys.readouterr().out


def test_noserve_group_multiple_units_and_rows_equal_cells_api():
    rows = m7.noserve_cells([("qwen2.5-0.5b", 512), ("tinyllama-1.1b", 512)])
    assert len(rows) == 4 and [r["round"] for r in rows] == [0, 0, 1, 1]


@pytest.mark.parametrize("units", ["nope:512", "qwen2.5-0.5b:64", "", "qwen2.5-0.5b:512,qwen2.5-0.5b:512", "qwen2.5-0.5b", "qwen2.5-0.5b:x"])
def test_noserve_bad_units_exit_2(tmp_path, units, capsys):
    with pytest.raises(SystemExit) as e:
        m7.main(["r7lm-hot-noserve", "--units", units, "--out", str(tmp_path / "x.jsonl")])
    assert e.value.code == 2 and not (tmp_path / "x.jsonl").exists()


def test_noserve_missing_units_exit_2(tmp_path):
    with pytest.raises(SystemExit) as e:
        m7.main(["r7lm-hot-noserve", "--out", str(tmp_path / "x.jsonl")])
    assert e.value.code == 2 and not (tmp_path / "x.jsonl").exists()


def test_units_flag_only_for_noserve_group(tmp_path):
    with pytest.raises(SystemExit) as e:
        m7.main(["r7lm", "--units", "qwen2.5-0.5b:512", "--out", str(tmp_path / "x.jsonl")])
    assert e.value.code == 2
