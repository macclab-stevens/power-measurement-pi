"""NUC-side driver for Pi timing runs (R7): runs src/timing.py on the Pi over ssh for a list of configurations and
collects the JSON files.

  timing_runs.py specs-from-table [--table T.csv] [--op-profile K] --out S.csv   spec CSV for the R6 mode-A table (fp32, batch 1, threads 4)
  timing_runs.py run --specs S.csv --out-dir DIR [--host H] [--repo R] [--label NAME]
  timing_runs.py specs-p7 --out-dir timing_specs [--include-substitutes] [--repro-specs F] [--r6-specs F]   the six P7-2 spec CSVs

Why a driver: the 104 R6 configurations and the reproducibility test are the same job, many specs one after the other
with the Pi never shared with run.py/timing.py (a second process would distort the latency). Decisions (ids, commands,
resume, mapping of table names back to run.py model strings) are pure functions; the runner and sleep are injected so
tests never touch the network. The host side has no torch: KEYS of tools/flop_count.py is read with `ast`.

Exit codes of timing.py: 0 written, 3 refused (file still written, "refused": true). Only other codes (ssh 255, a crash,
a failed scp) are retried, once after 30 s; a refused spec is not retried in the same invocation (the throttle that
refused it is still there) but is run again on the next invocation because resume only skips `refused == false`.
`stderr_tail` in runs.jsonl is the tail of ssh's merged stdout+stderr (the Shell wrapper merges them).
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import shlex
import sys
import time
from pathlib import Path

import experiment as ex

REPO = Path(__file__).resolve().parents[1]
FLOP_COUNT = REPO / "tools" / "flop_count.py"
TABLE = REPO / "analytics" / "reports" / "r6" / "mode_a_configs_r6.csv"
DEFAULT_REPO = "~/Desktop/power-measurement-pi"
PI_OUT = "/tmp/r7timing"
SPEC_COLS = ("model", "imgsz", "cpu_mhz", "threads", "quant", "batch", "frames", "warmup", "heat_soak_s", "fan", "op_profile",
             "quant_weights", "task", "seq", "gen", "mode", "cooldown_s")   # the last five: LM specs (R7 Phase 7); empty = image / no cool-down
RETRY_WAIT_S = 30
TAIL_CHARS = 600
# `pytho[n]`: the pattern must not match the ssh command line that carries it
BUSY_CMD = "pgrep -af 'pytho[n].*(run|timing)\\.py'"
IDLE_WAIT_S, IDLE_MAX_S = 30, 20 * 60      # wait for a leftover timing.py (after a local timeout) to finish
EXIT_OP_PROFILE = 5                         # run_specs row rc: timing JSON written but op profiling failed (no CSV)
EXIT_NOT_CLEAN = 4                          # main: some spec ended refused or failed
NO_TIMEOUT_S = 1800            # per spec on top of the heat soak: model load + warmup + frames of the slowest models


class PiBusy(RuntimeError):
    pass


def load_keys() -> dict:
    """KEYS of tools/flop_count.py ({torchvision name: base name}), read without importing it (it imports torch)."""
    for node in ast.parse(FLOP_COUNT.read_text()).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "KEYS" for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError(f"no KEYS dict in {FLOP_COUNT}")


def invert_keys(keys: dict) -> dict:
    inv = {v: k for k, v in keys.items()}
    if len(inv) != len(keys):
        raise ValueError("KEYS is not one-to-one: two torchvision names share a base name")
    return inv


def run_model(base: str, inv: dict) -> str:
    """run.py --model string of an analytics base name: yolo* -> `<name>.pt`, else `torchvision:<inverse KEYS>`."""
    if base.startswith("yolo"):
        return base + ".pt"
    if base not in inv:
        raise ValueError(f"base model {base!r} has no KEYS entry in {FLOP_COUNT.name}; cannot map it to a torchvision name")
    return f"torchvision:{inv[base]}"


def specs_from_table(table: Path, keys: dict | None = None, frames: int = 50, warmup: int = 10,
                     op_profile: int = 0) -> list[dict]:
    inv = invert_keys(load_keys() if keys is None else keys)
    out = []
    for r in csv.DictReader(open(table)):
        if r["precision"] != "fp32" or r["batch"] != "1" or r["threads"] != "4":
            continue
        out.append({"model": run_model(r["base_model"], inv), "imgsz": r["imgsz"], "cpu_mhz": r["cpu_mhz"], "threads": "4",
                    "quant": "fp32", "batch": "1", "frames": str(frames), "warmup": str(warmup), "heat_soak_s": "", "fan": "",
                    "op_profile": str(op_profile) if op_profile else "", "quant_weights": ""})
    return out


def write_specs(specs: list[dict], path) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SPEC_COLS)
        w.writeheader()
        w.writerows(specs)


def read_specs(path) -> list[dict]:
    return [{c: (r.get(c) or "") for c in SPEC_COLS} for r in csv.DictReader(open(path))]


def spec_id(spec: dict, keys: dict | None = None) -> str:
    """<model short>_<imgsz>_<cpu|ondemand>_<quant>_t<threads>_b<batch>; `cpu` carries the pinned MHz (cpu2400), which the
    brief's `cpu` alone would lose: the same model at 1500/2000/2400 must not share a file."""
    m = spec["model"]
    if m.startswith("torchvision:"):
        name = m.split(":", 1)[1]
        short = (load_keys() if keys is None else keys).get(name, name)
    else:
        short = m.removesuffix(".pt")
    clock = f"cpu{spec['cpu_mhz']}" if spec["cpu_mhz"] else "ondemand"
    if spec.get("task") == "lm":       # an LM has no imgsz; prefill and decode of one configuration are two files
        return f"{short.removeprefix('hf-config:')}_{spec['quant']}_s{spec['seq']}_{clock}_{spec['mode']}_t{spec['threads']}_b{spec['batch']}"
    return f"{short}_{spec['imgsz']}_{clock}_{spec['quant']}_t{spec['threads']}_b{spec['batch']}"


def _remote_dir(repo: str) -> str:
    """Quote a repo path but keep a leading ~/ expandable by the remote shell."""
    return "~/" + shlex.quote(repo[2:]) if repo.startswith("~/") else shlex.quote(repo)


def ssh_command(spec: dict, sid: str, repo: str) -> str:
    args = ["--model", spec["model"], *(["--task", "lm", "--seq", spec["seq"], "--gen", spec["gen"], "--mode", spec["mode"]]
                                        if spec.get("task") == "lm" else []), "--imgsz", spec["imgsz"], "--quant", spec["quant"], "--threads", spec["threads"],
            "--batch", spec["batch"], "--frames", spec["frames"], "--warmup", spec["warmup"]]
    for flag, col in (("--cpu-mhz", "cpu_mhz"), ("--fan", "fan"), ("--heat-soak-s", "heat_soak_s")):
        if spec[col]:
            args += [flag, spec[col]]
    if spec.get("quant_weights"):       # optional column (YOLO int8-static); older spec CSVs lack it
        args += ["--quant-weights", spec["quant_weights"]]
    if spec.get("op_profile") and int(spec["op_profile"]) > 0:
        args += ["--op-profile", str(int(spec["op_profile"])), "--op-out", f"{PI_OUT}/{sid}_ops.csv"]
    args += ["--out", f"{PI_OUT}/{sid}.json"]
    return (f"cd {_remote_dir(repo)} && mkdir -p {PI_OUT} && .venv/bin/python src/timing.py {shlex.join(args)}")


def ops_path(path: Path) -> Path:
    """Local per-op CSV beside a result JSON: <id>.json -> <id>_ops.csv."""
    return Path(path).with_name(Path(path).stem + "_ops.csv")


def wants_ops(spec: dict) -> bool:
    return bool(spec.get("op_profile")) and int(spec["op_profile"]) > 0


def is_done(path: Path, need_ops: bool = False) -> bool:
    """Resume rule: the JSON exists, parses and was not refused. With need_ops (spec has op_profile) it must also carry
    no op_profile_error and the _ops.csv must exist locally."""
    try:
        d = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return False
    if not (isinstance(d, dict) and d.get("refused") is False):
        return False
    return not need_ops or ("op_profile_error" not in d and ops_path(path).exists())


def ssh_cmd(host: str, remote: str) -> list[str]:
    return [*ex.SSH, host, remote]


def default_runner(cmd: list[str], timeout: float) -> tuple[int, str]:
    """ssh/scp with stdin closed (an ssh inheriting the terminal would swallow input and hang under nohup)."""
    import subprocess
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired as e:
        return 124, f"timeout after {timeout}s: {e}"
    return p.returncode, p.stdout + p.stderr


def wait_idle(host: str, runner, sleep) -> None:
    """Block until no run.py/timing.py runs on the Pi. After a local timeout or an ssh drop the remote timing.py may still
    be going, and a second one beside it would corrupt the latency being measured. Gives up after IDLE_MAX_S."""
    for _ in range(IDLE_MAX_S // IDLE_WAIT_S + 1):
        if runner(ssh_cmd(host, BUSY_CMD), 30)[0] == 1:
            return
        sleep(IDLE_WAIT_S)
    raise PiBusy(f"Pi never became idle within {IDLE_MAX_S} s; aborting the run")


def _fetch_ops(spec: dict, local: Path, host: str, sid: str, runner, out: str) -> tuple[int, str]:
    """Second scp: the per-op CSV. timing.py exits 0 with `op_profile_error` in the JSON (and no CSV) when profiling failed;
    that is not an ssh/transport fault, so it is not retried (EXIT_OP_PROFILE) and not copied, but it is reported as failed
    and the next invocation reruns it (is_done)."""
    try:
        err = json.loads(local.read_text()).get("op_profile_error")
    except (OSError, ValueError, AttributeError):
        err = None
    if err:
        return EXIT_OP_PROFILE, f"op_profile_error: {err}"
    rc, cp_out = runner(["scp", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
                         f"{host}:{PI_OUT}/{sid}_ops.csv", str(ops_path(local))], 120)
    return (0, out) if rc == 0 else (rc, f"scp of ops csv failed: {cp_out}")


def run_specs(specs: list[dict], out_dir, label: str, host: str = ex.PI, repo: str = DEFAULT_REPO,
              runner=default_runner, sleep=time.sleep, keys: dict | None = None) -> list[dict]:
    rc, out = runner(ssh_cmd(host, BUSY_CMD), 30)
    if rc == 0:
        raise PiBusy(f"Pi is busy, aborting: {out.strip()[:300]}")
    if rc != 1:
        raise PiBusy(f"cannot tell whether the Pi is busy (pgrep rc {rc}): {out.strip()[:300]}")
    d = Path(out_dir) / label
    d.mkdir(parents=True, exist_ok=True)
    keys = load_keys() if keys is None else keys
    rows = []
    for spec in specs:
        sid = spec_id(spec, keys)
        local = d / f"{sid}.json"
        if is_done(local, wants_ops(spec)):
            print(f"skip {sid} (done)", flush=True)
            continue
        if spec.get("cooldown_s"):         # P7-2: let the SoC cool after the previous (hot) spec; a done spec costs none
            sleep(float(spec["cooldown_s"]))
        timeout = NO_TIMEOUT_S + float(spec["heat_soak_s"] or 0)
        for attempt in (1, 2):
            wait_idle(host, runner, sleep)       # before every attempt: the retry must not overlap a leftover run
            t0 = time.time()
            rc, out = runner(ssh_cmd(host, ssh_command(spec, sid, repo)), timeout)
            if rc in (0, 3):
                src = f"{host}:{PI_OUT}/{sid}.json"
                cp_rc, cp_out = runner(["scp", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", src, str(local)], 120)
                if cp_rc != 0:
                    rc, out = cp_rc, f"scp failed: {cp_out}"
                elif rc == 0 and wants_ops(spec):
                    rc, out = _fetch_ops(spec, local, host, sid, runner, out)
            if rc in (0, 3, EXIT_OP_PROFILE) or attempt == 2:
                break
            sleep(RETRY_WAIT_S)
        row = {"id": sid, "spec": spec, "rc": rc, "attempts": attempt, "wall_s": round(time.time() - t0, 1),
               "stderr_tail": out[-TAIL_CHARS:], "time": ex._now()}
        ex.append_jsonl(d / "runs.jsonl", row)
        rows.append(row)
        print(f"{sid}: rc {rc} in {row['wall_s']} s", flush=True)
    return rows


# ---- the Phase 7 timing day (P7-2) ----------------------------------------------------------------------------------------
P7_SETS = ("images", "missions", "repro_ondemand_d2", "repro_pinned_d2", "lm_calib", "lm_holdout")
REPRO_SPECS = Path.home() / "pi-power-data" / "r7" / "timing" / "specs_repro_ondemand.csv"
R6_SPECS = Path.home() / "pi-power-data" / "r7" / "timing" / "specs_r6.csv"
# mission-3 models at the mission clock: (run model, imgsz, MHz)
P7_MISSIONS = (("torchvision:mobilenet_v3_large", 224, 2400), ("torchvision:swin_t", 224, 2000), ("torchvision:vit_b_16", 224, 2000),
               ("yolo11s.pt", 640, 1500), ("torchvision:resnet50", 224, 1500), ("torchvision:efficientnet_b0", 224, 1500))
LM_COOLDOWN_HOT_S, LM_COOLDOWN_S = 60, 10    # P7-2: before every fp32-2400 LM spec / every other LM spec
LOAD_S = 30.0                                  # model load + ssh + scp per spec, for the wall-time estimate only


def _image_spec(model: str, imgsz: int, mhz: int, quant: str, est_ms_2400: float) -> dict:
    import matrix_v8 as m8
    return {**{c: "" for c in SPEC_COLS}, "model": model, "imgsz": str(imgsz), "cpu_mhz": str(mhz), "threads": "4", "quant": quant,
            "batch": "1", "frames": str(m8.frames8(est_ms_2400, mhz)), "warmup": "10", "fan": "full"}


def _lm_spec(stem: str, quant: str, seq: int, mhz: int, mode: str) -> dict:
    """P7-2 LM spec: frames matrix_v7.lm_hot_frames(t), warm-up max(1, min(5, ceil(5 s / t))), t the estimated seconds of this mode."""
    import math
    import matrix_v7 as m7
    import matrix_v8 as m8
    p, d = m8.lm_times8(stem, quant, seq, mhz)
    t = p if mode == "prefill" else d
    cool = LM_COOLDOWN_HOT_S if m8.is_hot(quant, mhz) else LM_COOLDOWN_S
    return {**{c: "" for c in SPEC_COLS}, "model": f"hf-config:{stem}", "imgsz": "0", "cpu_mhz": str(mhz), "threads": "4", "quant": quant,
            "batch": "1", "frames": str(m7.lm_hot_frames(t)), "warmup": str(max(1, min(5, math.ceil(5.0 / t)))), "fan": "full",
            "task": "lm", "seq": str(seq), "gen": str(m7.LM_GEN), "mode": mode, "cooldown_s": str(cool)}


def substitute_specs() -> list[dict]:
    """The four pre-registered substitute image specs of matrix_v8 (L07, L08, L18, L20), sized from their sizing-only estimates."""
    import matrix_v8 as m8
    return [_image_spec(model, imgsz, mhz, m8.QUANT_OF[variant], m8.SUBSTITUTE_EST_MS[uid])
            for uid, (model, _short, imgsz, mhz, variant) in sorted(m8.SUBSTITUTES.items())]


def build_p7_specs(repro_specs=REPRO_SPECS, r6_specs=R6_SPECS, keys: dict | None = None) -> dict[str, list[dict]]:
    """{set: specs} of the six P7-2 sets. `images` / `missions`: the image frame rule on the estimated latency; the LM sets: the
    per-mode rule and cool-downs; `lm_calib` = matrix_v7._lm_units() at seq 128, fp32 / int8-dynamic; `repro_ondemand_d2` = the rows of
    `repro_specs` as they are; `repro_pinned_d2` = the same configurations at their 2400 MHz rows of `r6_specs`."""
    import matrix_v7 as m7
    import matrix_v8 as m8
    images = [_image_spec(model, imgsz, mhz, m8.QUANT_OF[variant], m8.EST_MS[uid]) for uid, model, _s, imgsz, mhz, variant, _g in m8.LOCKBOX6]
    missions = [_image_spec(model, imgsz, mhz, "fp32", m8._est_ms_2400(model, imgsz)) for model, imgsz, mhz in P7_MISSIONS]
    ondemand = read_specs(repro_specs)
    r6 = read_specs(r6_specs)
    pinned = []
    for s in ondemand:
        rows = [r for r in r6 if (r["model"], r["imgsz"], r["quant"]) == (s["model"], s["imgsz"], s["quant"]) and r["cpu_mhz"] == "2400"]
        if len(rows) != 1:
            raise ValueError(f"{r6_specs}: no 2400 MHz row (found {len(rows)}, need 1) for {s['model']} {s['imgsz']} {s['quant']}")
        pinned.append(rows[0])
    calib = [(stem, q, seq, mhz) for stem, q, seq, mhz, _r in m7._lm_units() if seq == 128 and q in ("fp32", "int8-dynamic")]
    hold = [(stem, q, seq, mhz) for _u, stem, q, seq, mhz in m8.LM_HOLDOUT]
    lm = lambda cfgs: [_lm_spec(*c, mode) for c in cfgs for mode in ("prefill", "decode")]    # noqa: E731
    return {"images": images, "missions": missions, "repro_ondemand_d2": ondemand, "repro_pinned_d2": pinned,
            "lm_calib": lm(calib), "lm_holdout": lm(hold)}


def _spec_t_s(spec: dict) -> float:
    """Estimated seconds of one frame of a spec (the matrix_v8 estimates; frames-based when the model is not in its tables)."""
    import matrix_v8 as m8
    mhz = int(spec["cpu_mhz"] or 2400)
    if spec.get("task") == "lm":
        p, d = m8.lm_times8(spec["model"].split(":", 1)[1], spec["quant"], int(spec["seq"]), mhz)
        return p if spec["mode"] == "prefill" else d
    try:
        return m8._est_ms_2400(spec["model"], int(spec["imgsz"])) * 2400.0 / mhz / 1000.0
    except (KeyError, IndexError, StopIteration):
        return 12.0 / max(1, int(spec["frames"]))


def estimate_wall_s(specs: list[dict], keys: dict | None = None) -> float:
    """Rough wall time of running `specs`: per spec the cool-down, a 30 s load / ssh overhead, the heat soak and (warm-up + frames) x t."""
    return sum(float(s["cooldown_s"] or 0) + LOAD_S + float(s["heat_soak_s"] or 0) + (int(s["warmup"]) + int(s["frames"])) * _spec_t_s(s)
               for s in specs)


# ---- R8 Holdout-2 + LM calibration timing specs --------------------------------------------------------------------------
R8_SETS = ("images", "images_subs", "missions", "lm_holdout2", "lm_calib")
R8_LM_CALIB_STEMS = ("smollm2-135m", "smollm2-360m", "gemma-3-270m", "qwen2.5-0.5b", "tinyllama-1.1b", "qwen3-0.6b", "qwen3-0.25b")
R8_MISSIONS = (("yolo11n.pt", 640, 2400), ("torchvision:convnext_tiny", 320, 2000), ("torchvision:swin_t", 288, 2000),
               ("torchvision:mobilenet_v3_large", 224, 1500), ("yolo11s.pt", 640, 2400))


def _lm_spec_r8(stem: str, quant: str, seq: int, mhz: int, mode: str) -> dict:
    """R8 LM timing spec using matrix_r8h.lm_times_r8h (same P7-2 frames, warmup and cool-down rules as _lm_spec)."""
    import math
    import matrix_r8h as r8h
    import matrix_v7 as m7
    import matrix_v8 as m8
    p, d = r8h.lm_times_r8h(stem, quant, seq, mhz)
    t = p if mode == "prefill" else d
    cool = LM_COOLDOWN_HOT_S if m8.is_hot(quant, mhz) else LM_COOLDOWN_S
    return {**{c: "" for c in SPEC_COLS}, "model": f"hf-config:{stem}", "imgsz": "0", "cpu_mhz": str(mhz), "threads": "4", "quant": quant,
            "batch": "1", "frames": str(m7.lm_hot_frames(t)), "warmup": str(max(1, min(5, math.ceil(5.0 / t)))), "fan": "full",
            "task": "lm", "seq": str(seq), "gen": str(m7.LM_GEN), "mode": mode, "cooldown_s": str(cool)}


def build_r8_specs(keys: dict | None = None) -> dict[str, list[dict]]:
    """{set: specs} of the five R8 timing-day sets: images (24), images_subs (24), missions (5), lm_holdout2 (20), lm_calib (84)."""
    import matrix_r8h as r8h
    import matrix_v8 as m8
    images = [_image_spec(model, imgsz, mhz, m8.QUANT_OF[variant], r8h.est_ms_r8h(model, imgsz))
              for _uid, model, _s, imgsz, mhz, variant, _g in r8h.LOCKBOX7]
    images_subs = [_image_spec(model, imgsz, mhz, m8.QUANT_OF[variant], r8h.est_ms_r8h(model, imgsz))
                   for uid, *_ in r8h.LOCKBOX7
                   for model, _s, imgsz, mhz, variant in (r8h.SUBSTITUTES[uid],)]
    missions = [_image_spec(model, imgsz, mhz, "fp32", r8h.est_ms_r8h(model, imgsz)) for model, imgsz, mhz in R8_MISSIONS]
    lm_hold = [(stem, q, seq, mhz) for _uid, stem, q, seq, mhz in r8h.LM_HOLDOUT2]
    lm_calib = [(stem, q, 128, mhz) for stem in R8_LM_CALIB_STEMS for q in ("fp32", "int8-dynamic") for mhz in (1500, 2000, 2400)]
    lm = lambda cfgs: [_lm_spec_r8(*c, mode) for c in cfgs for mode in ("prefill", "decode")]  # noqa: E731
    return {"images": images, "images_subs": images_subs, "missions": missions, "lm_holdout2": lm(lm_hold), "lm_calib": lm(lm_calib)}


def _spec_t_r8_s(spec: dict) -> float:
    import matrix_r8h as r8h
    mhz = int(spec["cpu_mhz"] or 2400)
    if spec.get("task") == "lm":
        p, d = r8h.lm_times_r8h(spec["model"].split(":", 1)[1], spec["quant"], int(spec["seq"]), mhz)
        return p if spec["mode"] == "prefill" else d
    try:
        return r8h.est_ms_r8h(spec["model"], int(spec["imgsz"])) * 2400.0 / mhz / 1000.0
    except (KeyError, IndexError, StopIteration):
        return 12.0 / max(1, int(spec["frames"]))


def estimate_wall_r8(specs: list[dict], keys: dict | None = None) -> float:
    """Rough wall time of running R8 `specs`: cool-down + LOAD_S + heat_soak + (warmup + frames) x t."""
    return sum(float(s["cooldown_s"] or 0) + LOAD_S + float(s["heat_soak_s"] or 0) + (int(s["warmup"]) + int(s["frames"])) * _spec_t_r8_s(s)
               for s in specs)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("specs-from-table")
    s.add_argument("--table", default=str(TABLE))
    s.add_argument("--out", required=True)
    s.add_argument("--frames", type=int, default=50)
    s.add_argument("--warmup", type=int, default=10)
    s.add_argument("--op-profile", type=int, default=0, help="K extra profiled frames per spec (0: none)")
    r = sub.add_parser("run")
    r.add_argument("--specs", required=True)
    r.add_argument("--out-dir", required=True)
    r.add_argument("--host", default=ex.PI)
    r.add_argument("--repo", default=DEFAULT_REPO)
    r.add_argument("--label", default=time.strftime("run_%Y%m%d_%H%M%S"))
    p = sub.add_parser("specs-p7", help="write the six P7-2 spec CSVs (p7_<set>.csv)")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--include-substitutes", action="store_true", help="also p7_images_subs.csv: the four substitute image specs")
    p.add_argument("--repro-specs", default=str(REPRO_SPECS))
    p.add_argument("--r6-specs", default=str(R6_SPECS))
    r8s = sub.add_parser("specs-r8", help="write the five R8 timing spec CSVs (r8_<set>.csv)")
    r8s.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "specs-r8":
        sets = build_r8_specs()
        Path(a.out_dir).mkdir(parents=True, exist_ok=True)
        total = 0.0
        for name, specs in sets.items():
            write_specs(specs, Path(a.out_dir) / f"r8_{name}.csv")
            w = estimate_wall_r8(specs)
            total += w if name != "images_subs" else 0.0
            print(f"r8_{name}.csv: {len(specs)} specs, est wall {w / 60:.0f} min")
        print(f"estimated wall time of the primary R8 timing sets: {total / 3600:.1f} h")
        return 0
    if a.cmd == "specs-p7":
        try:
            sets = build_p7_specs(a.repro_specs, a.r6_specs)
        except (OSError, ValueError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        if a.include_substitutes:
            sets["images_subs"] = substitute_specs()
        Path(a.out_dir).mkdir(parents=True, exist_ok=True)
        total = 0.0
        for name, specs in sets.items():
            write_specs(specs, Path(a.out_dir) / f"p7_{name}.csv")
            w = estimate_wall_s(specs)
            total += w if name != "images_subs" else 0.0
            print(f"p7_{name}.csv: {len(specs)} specs, est wall {w / 60:.0f} min")
        print(f"estimated wall time of the six sets: {total / 3600:.1f} h (+ 5 min per refused-file re-run)")
        return 0
    if a.cmd == "specs-from-table":
        specs = specs_from_table(Path(a.table), frames=a.frames, warmup=a.warmup, op_profile=a.op_profile)
        write_specs(specs, a.out)
        print(f"wrote {len(specs)} specs to {a.out}")
        return 0
    try:
        rows = run_specs(read_specs(a.specs), a.out_dir, a.label, a.host, a.repo)
    except PiBusy as e:
        print(e, file=sys.stderr)
        return 2
    refused = sum(x["rc"] == 3 for x in rows)
    failed = sum(x["rc"] not in (0, 3) for x in rows)
    print(f"summary: done {len(rows) - refused - failed}, refused {refused}, failed {failed} (skipped specs not counted)")
    return 0 if not (refused or failed) else EXIT_NOT_CLEAN


if __name__ == "__main__":
    sys.exit(main())
