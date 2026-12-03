"""NUC-side driver for Pi timing runs (R7): runs src/timing.py on the Pi over ssh for a list of configurations and
collects the JSON files.

  timing_runs.py specs-from-table [--table T.csv] [--op-profile K] --out S.csv   spec CSV for the R6 mode-A table (fp32, batch 1, threads 4)
  timing_runs.py run --specs S.csv --out-dir DIR [--host H] [--repo R] [--label NAME]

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
             "quant_weights")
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
    return f"{short}_{spec['imgsz']}_{clock}_{spec['quant']}_t{spec['threads']}_b{spec['batch']}"


def _remote_dir(repo: str) -> str:
    """Quote a repo path but keep a leading ~/ expandable by the remote shell."""
    return "~/" + shlex.quote(repo[2:]) if repo.startswith("~/") else shlex.quote(repo)


def ssh_command(spec: dict, sid: str, repo: str) -> str:
    args = ["--model", spec["model"], "--imgsz", spec["imgsz"], "--quant", spec["quant"], "--threads", spec["threads"],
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
    a = ap.parse_args(argv)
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
