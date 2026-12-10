# host/tests/test_timing_runs.py
import csv
import json
import shlex

import pytest

import timing_runs as tr

KEYS = {"resnet18": "resnet18", "convnext_tiny": "convnextt", "mobilenet_v3_small": "mbv3"}
HDR = "base_model,precision,imgsz,batch,threads,cpu_mhz\n"


def _table(tmp_path, rows):
    p = tmp_path / "t.csv"
    p.write_text(HDR + "".join(rows))
    return p


def test_inverse_keys_and_failures():
    assert tr.invert_keys(KEYS)["convnextt"] == "convnext_tiny"
    with pytest.raises(ValueError, match="one-to-one"):
        tr.invert_keys({"a": "x", "b": "x"})


def test_specs_from_table_mapping_and_filter(tmp_path):
    t = _table(tmp_path, ["yolo11n,fp32,640,1,4,2400\n", "convnextt,fp32,224,1,4,1500\n", "resnet18,fp32,224,1,4,2000\n",
                          "resnet18,int8,224,1,4,2000\n", "resnet18,fp32,224,8,4,2000\n", "resnet18,fp32,224,1,2,2000\n"])
    specs = tr.specs_from_table(t, KEYS)
    assert [(s["model"], s["imgsz"], s["cpu_mhz"]) for s in specs] == [
        ("yolo11n.pt", "640", "2400"), ("torchvision:convnext_tiny", "224", "1500"), ("torchvision:resnet18", "224", "2000")]
    assert specs[0]["frames"] == "50" and specs[0]["warmup"] == "10" and specs[0]["quant"] == "fp32"
    with pytest.raises(ValueError, match="nosuch"):
        tr.specs_from_table(_table(tmp_path, ["nosuch,fp32,224,1,4,2400\n"]), KEYS)


def test_write_and_read_specs_roundtrip(tmp_path):
    t = _table(tmp_path, ["yolo11n,fp32,640,1,4,2400\n"])
    out = tmp_path / "s.csv"
    tr.write_specs(tr.specs_from_table(t, KEYS), out)
    assert next(csv.reader(open(out))) == list(tr.SPEC_COLS)
    assert tr.read_specs(out)[0]["model"] == "yolo11n.pt"


SPEC = {"model": "torchvision:resnet18", "imgsz": "224", "cpu_mhz": "", "threads": "4", "quant": "fp32", "batch": "1",
        "frames": "50", "warmup": "10", "heat_soak_s": "", "fan": ""}


def test_spec_id():
    assert tr.spec_id(SPEC, KEYS) == "resnet18_224_ondemand_fp32_t4_b1"
    assert tr.spec_id({**SPEC, "model": "yolo11n.pt", "cpu_mhz": "2400"}, KEYS) == "yolo11n_224_cpu2400_fp32_t4_b1"


def test_command_quotes_and_flags():
    cmd = tr.ssh_command({**SPEC, "cpu_mhz": "2400", "fan": "full", "heat_soak_s": "30"}, "a_b", "~/Desktop/my repo")
    assert cmd.startswith("cd ~/'Desktop/my repo' && mkdir -p /tmp/r7timing && .venv/bin/python src/timing.py ")
    toks = shlex.split(cmd.split("&&", 2)[2])
    assert toks[toks.index("--model") + 1] == "torchvision:resnet18"
    assert toks[toks.index("--cpu-mhz") + 1] == "2400" and toks[toks.index("--fan") + 1] == "full"
    assert toks[toks.index("--heat-soak-s") + 1] == "30" and toks[-1] == "/tmp/r7timing/a_b.json"
    bare = shlex.split(tr.ssh_command(SPEC, "x", "/r").split("&&", 2)[2])
    assert "--cpu-mhz" not in bare and "--fan" not in bare and "--heat-soak-s" not in bare and "--check-image" not in bare
    hostile = tr.ssh_command({**SPEC, "model": "a b; rm -rf /"}, "x", "/r")
    assert "'a b; rm -rf /'" in hostile


class FakeRun:
    """Scripted runner: replies by command kind; records every call."""
    def __init__(self, busy=False, timing=None, scp=None, busy_seq=None):
        self.calls, self.busy, self.timing, self.scp = [], busy, list(timing or []), scp
        self.busy_seq = list(busy_seq or [])    # replies to pgrep calls, consumed first

    def __call__(self, cmd, timeout):
        self.calls.append(cmd)
        if cmd[0] == "scp":
            return self.scp(cmd) if self.scp else (0, "")
        if "pgrep" in cmd[-1]:
            if self.busy_seq:
                return self.busy_seq.pop(0)
            return (0, "123 python src/run.py") if self.busy else (1, "")
        return self.timing.pop(0) if self.timing else (0, "ok")


def _scp_writes(refused=False):
    def f(cmd):
        dest = cmd[-1]
        open(dest, "w").write(json.dumps({"refused": refused}))
        return 0, ""
    return f


def _run(tmp_path, specs, runner, sleeps=None):
    return tr.run_specs(specs, tmp_path, "L", host="h", repo="/r", runner=runner,
                        sleep=(sleeps.append if sleeps is not None else (lambda s: None)), keys=KEYS)


def test_busy_pi_aborts(tmp_path):
    r = FakeRun(busy=True)
    with pytest.raises(tr.PiBusy):
        _run(tmp_path, [SPEC], r)
    assert not any("timing.py" in c[-1] for c in r.calls)
    assert "pytho[n]" in r.calls[0][-1]
    assert "-o" in r.calls[0] and "BatchMode=yes" in r.calls[0]


def test_writes_jsonl_and_copies(tmp_path):
    r = FakeRun(scp=_scp_writes())
    _run(tmp_path, [SPEC], r)
    rows = [json.loads(l) for l in (tmp_path / "L" / "runs.jsonl").read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["rc"] == 0 and rows[0]["spec"]["model"] == SPEC["model"]
    assert rows[0]["id"] == "resnet18_224_ondemand_fp32_t4_b1" and "wall_s" in rows[0] and "stderr_tail" in rows[0]
    assert (tmp_path / "L" / "resnet18_224_ondemand_fp32_t4_b1.json").exists()
    assert [c for c in r.calls if "timing.py" in c[-1]][0][-1].startswith("cd /r &&")


def test_resume_skips_done_not_refused(tmp_path):
    d = tmp_path / "L"
    d.mkdir()
    (d / "resnet18_224_ondemand_fp32_t4_b1.json").write_text('{"refused": false}')
    r = FakeRun()
    _run(tmp_path, [SPEC], r)
    assert not any("timing.py" in c[-1] for c in r.calls)
    (d / "resnet18_224_ondemand_fp32_t4_b1.json").write_text('{"refused": true}')
    r = FakeRun(scp=_scp_writes())
    _run(tmp_path, [SPEC], r)
    assert any("timing.py" in c[-1] for c in r.calls)
    assert tr.is_done(d / "none.json") is False
    (d / "bad.json").write_text("{")
    assert tr.is_done(d / "bad.json") is False


def test_retry_once_after_30s(tmp_path):
    sleeps = []
    r = FakeRun(timing=[(255, "ssh: boom"), (255, "ssh: boom")], scp=_scp_writes())
    _run(tmp_path, [SPEC], r, sleeps)
    assert sum("timing.py" in c[-1] for c in r.calls) == 2 and sleeps == [30]
    row = json.loads((tmp_path / "L" / "runs.jsonl").read_text().splitlines()[-1])
    assert row["rc"] == 255 and "boom" in row["stderr_tail"] and row["attempts"] == 2


def test_retry_success_and_refused_not_retried(tmp_path):
    r = FakeRun(timing=[(255, "x"), (0, "ok")], scp=_scp_writes())
    _run(tmp_path, [SPEC], r)
    assert json.loads((tmp_path / "L" / "runs.jsonl").read_text())["rc"] == 0
    r = FakeRun(timing=[(3, "refused: throttled")], scp=_scp_writes(refused=True))
    _run(tmp_path / "x", [SPEC], r)
    assert sum("timing.py" in c[-1] for c in r.calls) == 1


def test_retry_waits_for_idle_pi(tmp_path):
    sleeps = []
    busy = (0, "9 python src/timing.py")
    # initial check idle; before attempt 1 idle; attempt 1 fails; the old timing.py still runs for two checks
    r = FakeRun(timing=[(124, "timeout"), (0, "ok")], scp=_scp_writes(),
                busy_seq=[(1, ""), (1, ""), busy, busy, (1, "")])
    _run(tmp_path, [SPEC], r, sleeps)
    calls = [("timing" if "timing.py" in c[-1] else "pgrep" if "pgrep" in c[-1] else c[0]) for c in r.calls]
    assert calls.index("timing") < len(calls) - 1 and calls.count("timing") == 2
    second = [i for i, c in enumerate(calls) if c == "timing"][1]
    assert calls[second - 1] == "pgrep"            # the idle check came right before the retry
    assert sleeps == [30, 30, 30]                  # retry back-off, then two busy waits


def test_never_idle_aborts_run(tmp_path):
    busy = (0, "9 python src/timing.py")
    r = FakeRun(timing=[(124, "timeout")], busy_seq=[(1, ""), (1, "")] + [busy] * 100)
    with pytest.raises(tr.PiBusy, match="never"):
        _run(tmp_path, [SPEC], r, [])
    assert sum("timing.py" in c[-1] for c in r.calls) == 1


def test_is_done_requires_object(tmp_path):
    for body in ("[]", "null", "3", '"x"', "[{\"refused\": false}]"):
        (tmp_path / "j.json").write_text(body)
        assert tr.is_done(tmp_path / "j.json") is False


def test_main_exit_code_and_summary(tmp_path, monkeypatch, capsys):
    specs = tmp_path / "s.csv"
    tr.write_specs([SPEC], specs)
    monkeypatch.setattr(tr, "load_keys", lambda: KEYS)
    for rows, code in (([{"rc": 0}], 0), ([{"rc": 0}, {"rc": 3}], 4), ([{"rc": 255}], 4)):
        monkeypatch.setattr(tr, "run_specs", lambda *a, _r=rows, **k: _r)
        assert tr.main(["run", "--specs", str(specs), "--out-dir", str(tmp_path)]) == code
    out = capsys.readouterr().out
    assert "done 1, refused 1, failed 0" in out and "done 0, refused 0, failed 1" in out


# ---- Task 7b: op_profile specs --------------------------------------------------------------------------------------
ID = "resnet18_224_ondemand_fp32_t4_b1"


def test_command_op_profile():
    toks = shlex.split(tr.ssh_command({**SPEC, "op_profile": "5"}, "a_b", "/r").split("&&", 2)[2])
    assert toks[toks.index("--op-profile") + 1] == "5"
    assert toks[toks.index("--op-out") + 1] == "/tmp/r7timing/a_b_ops.csv"
    for sp in (SPEC, {**SPEC, "op_profile": ""}, {**SPEC, "op_profile": "0"}):
        t = shlex.split(tr.ssh_command(sp, "a_b", "/r").split("&&", 2)[2])
        assert "--op-profile" not in t and "--op-out" not in t


def _scp_both(error=None):
    def f(cmd):
        dest = cmd[-1]
        if dest.endswith("_ops.csv"):
            open(dest, "w").write("op,ms\n")
        else:
            open(dest, "w").write(json.dumps({"refused": False, **({"op_profile_error": error} if error else {})}))
        return 0, ""
    return f


def test_op_profile_second_scp(tmp_path):
    r = FakeRun(scp=_scp_both())
    rows = _run(tmp_path, [{**SPEC, "op_profile": "5"}], r)
    scps = [c for c in r.calls if c[0] == "scp"]
    assert [c[-2] for c in scps] == [f"h:/tmp/r7timing/{ID}.json", f"h:/tmp/r7timing/{ID}_ops.csv"]
    assert (tmp_path / "L" / f"{ID}_ops.csv").exists() and rows[0]["rc"] == 0
    r = FakeRun(scp=_scp_writes())
    _run(tmp_path / "n", [SPEC], r)
    assert sum(c[0] == "scp" for c in r.calls) == 1


def test_op_profile_error_not_done_and_no_csv_scp(tmp_path):
    r = FakeRun(scp=_scp_both(error="boom"))
    rows = _run(tmp_path, [{**SPEC, "op_profile": "5"}], r)
    assert sum(c[0] == "scp" for c in r.calls) == 1 and sum("timing.py" in c[-1] for c in r.calls) == 1
    assert rows[0]["rc"] == tr.EXIT_OP_PROFILE and "boom" in rows[0]["stderr_tail"]
    assert not tr.is_done(tmp_path / "L" / f"{ID}.json", need_ops=True)


def test_resume_rule_op_profile(tmp_path):
    j = tmp_path / f"{ID}.json"
    j.write_text('{"refused": false}')
    assert tr.is_done(j) and not tr.is_done(j, need_ops=True)      # CSV missing
    (tmp_path / f"{ID}_ops.csv").write_text("op\n")
    assert tr.is_done(j, need_ops=True)
    j.write_text('{"refused": false, "op_profile_error": "x"}')
    assert not tr.is_done(j, need_ops=True) and tr.is_done(j)
    j.write_text('{"refused": true}')
    assert not tr.is_done(j, need_ops=True)
    # run_specs honours it: JSON done but CSV absent -> rerun; with the CSV -> skip
    d = tmp_path / "L"
    d.mkdir()
    (d / f"{ID}.json").write_text('{"refused": false}')
    r = FakeRun(scp=_scp_both())
    _run(tmp_path, [{**SPEC, "op_profile": "3"}], r)
    assert any("timing.py" in c[-1] for c in r.calls)
    r = FakeRun()
    _run(tmp_path, [{**SPEC, "op_profile": "3"}], r)
    assert not any("timing.py" in c[-1] for c in r.calls)


def test_specs_from_table_op_profile(tmp_path):
    t = _table(tmp_path, ["yolo11n,fp32,640,1,4,2400\n"])
    assert tr.specs_from_table(t, KEYS, op_profile=7)[0]["op_profile"] == "7"
    assert tr.specs_from_table(t, KEYS)[0]["op_profile"] == ""
    out = tmp_path / "s.csv"
    tr.write_specs(tr.specs_from_table(t, KEYS, op_profile=7), out)
    assert tr.read_specs(out)[0]["op_profile"] == "7"


def test_old_format_spec_csv(tmp_path):
    old = tmp_path / "old.csv"
    cols = [c for c in tr.SPEC_COLS if c not in ("op_profile", "quant_weights")]
    old.write_text(",".join(cols) + "\n" + ",".join(SPEC.get(c, "") for c in cols) + "\n")
    s = tr.read_specs(old)[0]
    assert s["op_profile"] == "" and "--op-profile" not in tr.ssh_command(s, "x", "/r")


def test_main_op_profile_flag(tmp_path, monkeypatch):
    t = _table(tmp_path, ["yolo11n,fp32,640,1,4,2400\n"])
    monkeypatch.setattr(tr, "load_keys", lambda: KEYS)
    out = tmp_path / "s.csv"
    assert tr.main(["specs-from-table", "--table", str(t), "--out", str(out), "--op-profile", "4"]) == 0
    assert tr.read_specs(out)[0]["op_profile"] == "4"


# ---- Task 9b: optional quant_weights column ---------------------------------------------------------------------------

def test_command_quant_weights():
    spec = {**SPEC, "model": "yolo12n.pt", "quant": "int8-static", "quant_weights": "models/yolo12n_int8s.pt"}
    toks = shlex.split(tr.ssh_command(spec, "a_b", "/r").split("&&", 2)[2])
    assert toks[toks.index("--quant-weights") + 1] == "models/yolo12n_int8s.pt"
    for sp in (SPEC, {**SPEC, "quant_weights": ""}):
        assert "--quant-weights" not in tr.ssh_command(sp, "a_b", "/r")


def test_quant_weights_column_roundtrip_and_old_csv(tmp_path):
    out = tmp_path / "s.csv"
    tr.write_specs([{**SPEC, "quant_weights": "w.pt"}], out)
    assert tr.read_specs(out)[0]["quant_weights"] == "w.pt"
    old = tmp_path / "old.csv"
    cols = [c for c in tr.SPEC_COLS if c != "quant_weights"]
    old.write_text(",".join(cols) + "\n" + ",".join(SPEC.get(c, "") for c in cols) + "\n")
    s = tr.read_specs(old)[0]
    assert s["quant_weights"] == "" and "--quant-weights" not in tr.ssh_command(s, "x", "/r")


def test_specs_from_table_leaves_quant_weights_empty(tmp_path):
    t = _table(tmp_path, ["resnet18,fp32,224,1,4,2400"])
    assert tr.specs_from_table(t, KEYS)[0]["quant_weights"] == ""


# ---- Phase 7 (Task 4): LM specs, cool-downs, specs-p7 ----------------------------------------------------------------------
import math
from pathlib import Path

import matrix_v7 as m7
import matrix_v8 as m8

LM = {**SPEC, "model": "hf-config:smollm2-135m", "imgsz": "0", "cpu_mhz": "2400", "fan": "full", "quant": "fp32", "frames": "5",
      "warmup": "1", "task": "lm", "seq": "128", "gen": "32", "mode": "prefill", "cooldown_s": "60"}


def test_old_spec_csv_still_reads_and_round_trips(tmp_path):
    old = tmp_path / "old.csv"
    old.write_text("model,imgsz,cpu_mhz,threads,quant,batch,frames,warmup,heat_soak_s,fan\n"
                   "torchvision:resnet18,224,,4,fp32,1,160,10,600,\n")
    (s,) = tr.read_specs(old)
    assert s["task"] == s["seq"] == s["gen"] == s["mode"] == s["cooldown_s"] == "" and s["op_profile"] == s["quant_weights"] == ""
    new = tmp_path / "new.csv"
    tr.write_specs([s, {**{c: LM.get(c, "") for c in tr.SPEC_COLS}}], new)
    assert tr.read_specs(new)[1]["mode"] == "prefill" and tr.read_specs(new)[0] == s
    assert tr.SPEC_COLS[-5:] == ("task", "seq", "gen", "mode", "cooldown_s")


def test_lm_spec_id_and_image_ids_unchanged():
    assert tr.spec_id(LM, KEYS) == "smollm2-135m_fp32_s128_cpu2400_prefill_t4_b1"
    assert tr.spec_id({**LM, "quant": "int8-dynamic", "cpu_mhz": "1500", "mode": "decode"}, KEYS) == \
        "smollm2-135m_int8-dynamic_s128_cpu1500_decode_t4_b1"
    assert tr.spec_id({**SPEC, "task": "image", "seq": "", "mode": ""}, KEYS) == "resnet18_224_ondemand_fp32_t4_b1"


def test_lm_command_flags():
    toks = shlex.split(tr.ssh_command(LM, "x", "/r").split("&&", 2)[2])
    get = lambda f: toks[toks.index(f) + 1]            # noqa: E731
    assert (get("--task"), get("--seq"), get("--gen"), get("--mode"), get("--imgsz"), get("--model")) == \
        ("lm", "128", "32", "prefill", "0", "hf-config:smollm2-135m")
    img = shlex.split(tr.ssh_command(SPEC, "x", "/r").split("&&", 2)[2])
    assert not {"--task", "--seq", "--gen", "--mode"} & set(img)


def test_cooldown_sleeps_before_the_spec_and_not_for_skipped(tmp_path):
    sleeps = []
    r = FakeRun(scp=_scp_writes())
    _run(tmp_path, [LM, {**LM, "mode": "decode", "cooldown_s": "10"}, {**LM, "mode": "decode", "seq": "256", "cooldown_s": ""}], r, sleeps)
    assert sleeps == [60.0, 10.0]
    (tmp_path / "L" / "smollm2-135m_fp32_s128_cpu2400_prefill_t4_b1.json").write_text('{"refused": false}')
    sleeps.clear()
    _run(tmp_path, [LM], FakeRun(), sleeps)
    assert sleeps == []                                   # done spec: no cool-down


# ---- specs-p7 (fixture copies of the two source spec files; no ~/pi-power-data) --------------------------------------------
REPRO_HDR = "model,imgsz,cpu_mhz,threads,quant,batch,frames,warmup,heat_soak_s,fan\n"
REPRO = [("torchvision:resnet18", 224, 160, 600), ("torchvision:efficientnet_b0", 224, 137, 60), ("torchvision:mobilenet_v3_large", 224, 211, 60),
         ("torchvision:vit_b_16", 224, 30, 60), ("torchvision:swin_t", 224, 54, 60), ("torchvision:convnext_tiny", 224, 69, 60),
         ("yolo11n.pt", 640, 45, 60), ("yolov8n.pt", 640, 49, 60), ("yolo11s.pt", 640, 30, 60), ("torchvision:maxvit_t", 224, 30, 60)]


@pytest.fixture(scope="module")
def p7(tmp_path_factory):
    d = tmp_path_factory.mktemp("p7")
    rep, r6 = d / "repro.csv", d / "r6.csv"
    rep.write_text(REPRO_HDR + "".join(f"{m},{z},,4,fp32,1,{f},10,{h},\n" for m, z, f, h in REPRO))
    # r6 rows: every repro model at 1500 / 2000 / 2400 plus an unrelated model; frames differ from the repro file's so a mixup shows
    r6.write_text(REPRO_HDR + "".join(f"{m},{z},{c},4,fp32,1,{f + c // 100},10,,full\n" for m, z, f, _ in REPRO for c in (1500, 2000, 2400))
                  + "torchvision:resnet50,224,2400,4,fp32,1,99,10,,full\n")
    return d, tr.build_p7_specs(rep, r6, keys=KEYS_ALL)


KEYS_ALL = tr.load_keys()


def test_set_sizes(p7):
    sets = p7[1]
    assert {k: len(v) for k, v in sets.items()} == {"images": 20, "missions": 6, "repro_ondemand_d2": 10, "repro_pinned_d2": 10,
                                                   "lm_calib": 60, "lm_holdout": 24}
    ids = [tr.spec_id(s, KEYS_ALL) for v in sets.values() for s in v if v is sets["images"] or v is sets["lm_calib"] or v is sets["lm_holdout"]]
    assert len(ids) == len(set(ids))                       # unique within the three sets that share nothing


def test_repro_sets(p7):
    rep, pin = p7[1]["repro_ondemand_d2"], p7[1]["repro_pinned_d2"]
    assert [(s["model"], int(s["imgsz"]), int(s["frames"]), int(s["heat_soak_s"])) for s in rep] == REPRO and all(s["cpu_mhz"] == "" for s in rep)
    assert [s["model"] for s in pin] == [m for m, *_ in REPRO]
    assert all(s["cpu_mhz"] == "2400" and s["fan"] == "full" and s["heat_soak_s"] == "" for s in pin)
    assert [int(s["frames"]) for s in pin] == [f + 24 for _, _, f, _ in REPRO]      # the r6 rows' own frames, not the repro file's
    with pytest.raises(ValueError, match="no 2400 MHz row"):
        tr.build_p7_specs(p7[0] / "repro.csv", p7[0] / "repro.csv", keys=KEYS_ALL)


def test_image_frames_and_warmup_follow_p7_2(p7):
    for s in p7[1]["images"]:
        assert s["warmup"] == "10" and s["fan"] == "full" and s["threads"] == "4" and s["batch"] == "1" and s["heat_soak_s"] == "" and not s["task"]
    by = {tr.spec_id(s, KEYS_ALL): s for s in p7[1]["images"]}
    for uid, model, short, imgsz, mhz, variant, _ in m8.LOCKBOX6:
        s = by[f"{short}_{imgsz}_cpu{mhz}_{m8.QUANT_OF[variant]}_t4_b1"]
        assert int(s["frames"]) == m8.frames8(m8.EST_MS[uid], mhz) and s["model"] == model and s["quant"] == m8.QUANT_OF[variant]
    assert [(s["model"], s["imgsz"], s["cpu_mhz"]) for s in p7[1]["missions"]] == [
        ("torchvision:mobilenet_v3_large", "224", "2400"), ("torchvision:swin_t", "224", "2000"), ("torchvision:vit_b_16", "224", "2000"),
        ("yolo11s.pt", "640", "1500"), ("torchvision:resnet50", "224", "1500"), ("torchvision:efficientnet_b0", "224", "1500")]
    for s in p7[1]["missions"]:
        est = m8._est_ms_2400(s["model"], int(s["imgsz"]))
        assert int(s["frames"]) == m8.frames8(est, int(s["cpu_mhz"])) and s["warmup"] == "10" and s["fan"] == "full"


def test_lm_frames_warmup_and_cooldowns_follow_p7_2(p7):
    for name in ("lm_calib", "lm_holdout"):
        for s in p7[1][name]:
            stem, mhz, seq = s["model"].split(":", 1)[1], int(s["cpu_mhz"]), int(s["seq"])
            p, d = m8.lm_times8(stem, s["quant"], seq, mhz)
            t = p if s["mode"] == "prefill" else d
            assert s["task"] == "lm" and s["gen"] == "32" and s["imgsz"] == "0" and s["threads"] == "4" and s["fan"] == "full"
            assert int(s["frames"]) == m7.lm_hot_frames(t) and int(s["warmup"]) == max(1, min(5, math.ceil(5 / t)))
            hot = s["quant"] == "fp32" and mhz == 2400
            assert s["cooldown_s"] == ("60" if hot else "10")
    assert sum(s["cooldown_s"] == "60" for s in p7[1]["lm_calib"]) == 10 and sum(s["cooldown_s"] == "60" for s in p7[1]["lm_holdout"]) == 8


def test_lm_calib_is_the_30_gated_training_configs(p7):
    cal = p7[1]["lm_calib"]
    cfgs = {(s["model"], s["quant"], s["seq"], s["cpu_mhz"]) for s in cal}
    assert len(cfgs) == 30 and {s["seq"] for s in cal} == {"128"} and {s["quant"] for s in cal} == {"fp32", "int8-dynamic"}
    assert {c[3] for c in cfgs} == {"1500", "2000", "2400"} and len({c[0] for c in cfgs}) == 5
    assert {(s["model"], s["quant"], s["seq"], s["cpu_mhz"], s["mode"]) for s in cal} and sum(s["mode"] == "prefill" for s in cal) == 30
    hold = {(s["model"], s["quant"], int(s["seq"]), int(s["cpu_mhz"])) for s in p7[1]["lm_holdout"]}
    assert hold == {(f"hf-config:{st}", q, sq, mh) for _, st, q, sq, mh in m8.LM_HOLDOUT}


def test_substitutes_and_cli(p7, tmp_path, capsys):
    subs = tr.substitute_specs()
    assert [(s["model"], s["imgsz"], s["cpu_mhz"], s["quant"]) for s in subs] == [
        ("torchvision:resnext101_64x4d", "224", "2400", "int8-static"), ("torchvision:shufflenet_v2_x1_5", "224", "1500", "int8-static"),
        ("torchvision:maxvit_t", "256", "2000", "fp32"), ("torchvision:swin_t", "288", "1500", "int8-dynamic")]
    out = tmp_path / "specs"
    args = ["specs-p7", "--out-dir", str(out), "--repro-specs", str(p7[0] / "repro.csv"), "--r6-specs", str(p7[0] / "r6.csv")]
    assert tr.main(args) == 0
    assert sorted(f.name for f in out.iterdir()) == sorted(f"p7_{n}.csv" for n in ("images", "missions", "repro_ondemand_d2", "repro_pinned_d2", "lm_calib", "lm_holdout"))
    assert tr.main([*args, "--include-substitutes"]) == 0 and len(tr.read_specs(out / "p7_images_subs.csv")) == 4
    assert [len(tr.read_specs(out / f"p7_{n}.csv")) for n in ("images", "missions", "lm_calib")] == [20, 6, 60]
    assert "wall" in capsys.readouterr().out


def test_wall_estimate_is_positive_and_includes_cooldowns(p7):
    sets = p7[1]
    w = {k: tr.estimate_wall_s(v, KEYS_ALL) for k, v in sets.items()}
    assert all(x > 0 for x in w.values())
    assert w["lm_calib"] > sum(float(s["cooldown_s"]) for s in sets["lm_calib"])
