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
