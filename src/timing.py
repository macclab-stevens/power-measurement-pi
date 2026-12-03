"""Time a model on the Pi without the Monsoon: the latency half of the R7 calibrated quote.

The calibrated tier quotes energy = latency measured here x predicted power, so this tool uses
run.py's latency definition (wall time of one task.run_one(mode) per frame, divided by batch) and
nothing else: no layer hooks, no op profiler, no PMIC sampler, no recorder. A 1 Hz sysfs sampler
watches the arm clock, temperature and under-voltage alarm, and the throttle word is read before
and after, so a run that was throttled or off its pinned clock is written with "refused": true
(exit 3) and analytics ignores it. Prefer a refused file to a silently wrong latency.

  python src/timing.py --model torchvision:resnet18 --imgsz 224 --cpu-mhz 2400 --fan full --out t.json

--op-profile K --op-out ops.csv (R7 Phase 2 data) adds K profiled frames AFTER the timed ones, under
torch.profiler (CPU, record_shapes), so latency_ms_* stays unprofiled. The JSON gains
"op_profile": {"frames": K, "csv": path} and "profiled_latency_ms_per_frame" (same stats dict as
latency_ms_per_frame, from the profiled frames' own wall times, so the profiler's overhead is
measurable). One extra discarded frame runs under a throwaway profiler first (start-up cost). If profiling
raises, the timing JSON is still written with "op_profile_error": "<type>: <msg>" and no CSV, exit status
unchanged. The profiled frames run after the throttle/clock checks, so they never cause a refusal.

ops.csv has one row per (name, input_shapes, input_dtypes, concrete_inputs) over top-level aten ops
only (name starts with "aten::", no aten:: ancestor via cpu_parent: no lower-level kernels). Columns:
name, input_shapes, input_dtypes, concrete_inputs, calls_per_frame, cpu_time_ms_per_frame (inclusive),
self_cpu_time_ms_per_frame. The three string columns are json.dumps of the profiler's lists, with
None as null (so parseable by json.loads, no torch needed):
  input_shapes    [[1, 3, 64, 64], [16, 3, 3, 3], [], [], [], [], []]   (a [] is a non-tensor argument)
  input_dtypes    ["float", "float", "", "ScalarList", "ScalarList", "ScalarList", "Scalar"]  (the whole column is "" if absent)
  concrete_inputs [null, null, null, [2, 2], [1, 1], [1, 1], 1]          (conv2d: stride, padding, dilation, groups)
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
import platform
import subprocess
import sys
import time
from types import SimpleNamespace

import pinning
from powersampler import _get_throttled
from run import apply_threads, latency_stats
from sysfs_sampler import SysfsSampler
from tasks import make_task

SCHEMA = "r7-timing-1"
CLOCK = time.perf_counter            # module attribute so tests can inject a fake clock
CLOCK_TOL_MHZ = 25                   # same tolerance as pinning.clock_errors
EXIT_OK, EXIT_USAGE, EXIT_REFUSED = 0, 2, 3
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read_throttled() -> int | None:
    """vcgencmd get_throttled (the source run.py's snapshot_env uses), or None if unreadable."""
    try:
        return _get_throttled()
    except Exception:   # noqa: BLE001 - a missing vcgencmd must not kill the timing run
        return None


def read_governor() -> str | None:
    try:
        with open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor") as f:
            return f.read().strip()
    except OSError:
        return None


def git_commit() -> str | None:
    try:
        p = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, timeout=10)
        return p.stdout.strip() or None if p.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def make_opts(task: str, imgsz: int, batch: int, quant: str, check_image: str | None = None,
              seq: int = 64, gen: int = 32, quant_weights: str | None = None) -> SimpleNamespace:
    """The run.py arguments make_task reads, as tools/static_features.py _opts builds them, plus
    batch, quant and check_image (run.py passes it the same way); seq and gen are the LM context length and oracle generation length (--task lm); quant_weights is the YOLO int8-static artifact (--quant-weights, run.py's meaning). Camera, check image and stream frames only affect the input tensor."""
    return SimpleNamespace(imgsz=imgsz, conf=0.25, check_image=check_image, live_camera=False, batch=batch,
                           input_image=None, frames_source="repeat", quant=quant, prune=None,
                           quant_weights=quant_weights, seq=seq, gen=gen)


def default_check_image(task: str, model: str) -> str | None:
    """What the training cells feed: bus.jpg for ultralytics models (the image changes NMS work and
    so latency), nothing for torchvision models (fixed synthetic frame). See host/matrix_v4.py args_for."""
    if task == "image" and not model.startswith(("torchvision:", "tv:")):
        return os.path.join(REPO, "bus.jpg")
    return None


def percentile(xs: list[float], q: float) -> float:
    """Linear interpolation, as run.latency_stats does for p95."""
    xs = sorted(xs)
    pos = q * (len(xs) - 1)
    lo = int(pos)
    return xs[lo] + (xs[min(lo + 1, len(xs) - 1)] - xs[lo]) * (pos - lo)


def stats(ms: list[float]) -> dict:
    s = latency_stats(ms)
    s["p90"] = round(percentile(ms, 0.90), 3)
    return {k: s[k] for k in ("mean", "median", "p90", "p95", "n")}


def per_image(s: dict, batch: int) -> dict:
    return {k: (v if k == "n" else round(v / batch, 3)) for k, v in s.items()}


def run_frames(task, mode: str, warmup: int, heat_soak_s: float, frames: int, clock=None, on_timing=None):
    """Warm-up, untimed heat soak, then `frames` timed frames. Returns per-frame ms (timed only)."""
    clock = clock or CLOCK
    for _ in range(warmup):
        task.run_one(mode)
    if heat_soak_s > 0:
        t0 = clock()
        while clock() - t0 < heat_soak_s:
            task.run_one(mode)
    if on_timing:
        on_timing()
    ms = []
    for _ in range(frames):
        t = clock()
        task.run_one(mode)
        ms.append((clock() - t) * 1000.0)
    return ms


OP_COLUMNS = ["name", "input_shapes", "input_dtypes", "concrete_inputs", "calls_per_frame",
              "cpu_time_ms_per_frame", "self_cpu_time_ms_per_frame"]


def is_top_level_aten(evt) -> bool:
    if not evt.name.startswith("aten::"):
        return False
    p = evt.cpu_parent
    while p is not None:
        if p.name.startswith("aten::"):
            return False
        p = p.cpu_parent
    return True


def _jstr(v) -> str:
    """Deterministic string of a profiler list (None -> null); "" when the profiler gave nothing."""
    return json.dumps(list(v), default=str) if v else ""


def _subtree_flops(e) -> int:
    """The profiler attaches flops to the op it has a formula for (aten::addmm under aten::linear), not to the
    top-level wrapper, so a top-level row sums its own and its aten descendants' (0 when absent)."""
    return (getattr(e, "flops", 0) or 0) + sum(_subtree_flops(c) for c in getattr(e, "cpu_children", None) or ())


def aggregate_ops(events, k: int, with_flops: bool = False) -> list[dict]:
    """Top-level aten events grouped by (name, shapes, dtypes, concrete inputs), per-frame averages (us -> ms).
    with_flops (tools/op_graph.py, profiler run with with_flops=True) adds flops_per_frame; the timing CSV omits it."""
    agg: dict[tuple, list[float]] = {}
    for e in events:
        if not is_top_level_aten(e):
            continue
        key = (e.name, _jstr(getattr(e, "input_shapes", None)), _jstr(getattr(e, "input_dtypes", None)),
               _jstr(getattr(e, "concrete_inputs", None)))
        a = agg.setdefault(key, [0, 0.0, 0.0, 0])
        a[0] += 1
        a[1] += e.cpu_time_total
        a[2] += e.self_cpu_time_total
        if with_flops:
            a[3] += _subtree_flops(e)
    rows = []
    for key, (n, t, st, fl) in sorted(agg.items()):
        r = dict(zip(OP_COLUMNS, (*key, n / k, round(t / 1000.0 / k, 6), round(st / 1000.0 / k, 6))))
        if with_flops:
            r["flops_per_frame"] = fl / k
        rows.append(r)
    return rows


def profile_ops(task, mode: str, k: int, clock=None) -> tuple[list[dict], list[float]]:
    """k frames under torch.profiler: (op rows, per-frame wall ms with the profiler on)."""
    from torch.profiler import ProfilerActivity, profile
    clock = clock or CLOCK
    ms = []
    with profile(activities=[ProfilerActivity.CPU], record_shapes=True):
        task.run_one(mode)              # discarded: profiler start-up cost stays out of times and counts
    with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as prof:
        for _ in range(k):
            t = clock()
            task.run_one(mode)
            ms.append((clock() - t) * 1000.0)
    return aggregate_ops(prof.events(), k), ms


def write_op_csv(path: str, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=OP_COLUMNS)
        w.writeheader()
        w.writerows(rows)


def clock_range(rows: list[dict]) -> tuple[int | None, int | None]:
    mhz = [r[f"cpu{i}_kHz"] / 1000.0 for r in rows for i in range(4) if r.get(f"cpu{i}_kHz") is not None]
    return (round(min(mhz)), round(max(mhz))) if mhz else (None, None)


def refusal(thr0, thr1, timed_rows: list[dict], cpu_mhz: int | None) -> list[str]:
    """Why this run cannot be used: throttling / under-voltage during timing, or an off-pin clock."""
    why = []
    mask, sticky = pinning.CURRENT_THROTTLE_MASK, pinning.STICKY_UNDERVOLT
    for tag, thr in (("start", thr0), ("end", thr1)):
        if thr is not None and thr & mask:
            why.append(f"throttled at {tag} (get_throttled 0x{thr:x})")
    if pinning.new_undervoltage(thr0, thr1):
        why.append("under-voltage occurred during timing (sticky bit newly set)")
    elif thr0 is not None and thr1 is not None and (thr1 & ~thr0) & ~mask:
        why.append(f"throttling occurred during timing (new bits 0x{thr1 & ~thr0:x})")
    if any(r.get("uv_alarm") == 1 for r in timed_rows):
        why.append("live under-voltage alarm during timing")
    if cpu_mhz is not None:
        lo, hi = clock_range(timed_rows)
        if lo is None:
            why.append("no arm clock readings during timing")
        elif lo < cpu_mhz - CLOCK_TOL_MHZ or hi > cpu_mhz + CLOCK_TOL_MHZ:
            why.append(f"arm clock {lo}..{hi} MHz left {cpu_mhz} +/- {CLOCK_TOL_MHZ} MHz")
    return why


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="yolo11n.pt | torchvision:resnet18")
    ap.add_argument("--imgsz", type=int, required=True)
    ap.add_argument("--task", default="image")
    ap.add_argument("--quant", default="fp32")
    ap.add_argument("--quant-weights", default=None, metavar="PATH",
                    help="YOLO int8-static artifact (models/<stem>_int8s.pt); required for YOLO --quant int8-static, "
                         "rejected otherwise (as run.py)")
    ap.add_argument("--seq", type=int, default=64, help="LM context length (--task lm); decode steps run at this KV length")
    ap.add_argument("--gen", type=int, default=32, help="LM oracle generation length (--task lm)")
    ap.add_argument("--mode", default=None,
                    help="the mode to time (default: the task's first; an LM has prefill and decode)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--cpu-mhz", type=int, default=None, choices=[1500, 2000, 2400],
                    help="pin the clock (needs the sudo helper); omitted: do not pin, record the governor")
    ap.add_argument("--fan", default=None, choices=["full", "auto"], help="fan mode; with --cpu-mhz only")
    ap.add_argument("--check-image", default=None,
                    help="input image; default bus.jpg (repo root) for ultralytics models, none for torchvision")
    ap.add_argument("--frames", type=int, default=50, help="timed frames")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--heat-soak-s", type=float, default=0.0, help="untimed frames for this many seconds")
    ap.add_argument("--op-profile", type=int, default=0, metavar="K",
                    help="after timing, profile K more frames per op (torch.profiler); needs --op-out")
    ap.add_argument("--op-out", default=None, help="per-op CSV written by --op-profile")
    ap.add_argument("--out", required=True, help="output JSON")
    return ap


def main(argv=None) -> int:
    ap = build_parser()
    a = ap.parse_args(argv)
    if a.frames < 1 or a.warmup < 0 or a.batch < 1 or a.threads < 1 or a.heat_soak_s < 0:
        ap.error("--frames/--batch/--threads must be >= 1, --warmup and --heat-soak-s >= 0")
    if a.op_profile < 0 or (a.op_profile > 0) != bool(a.op_out):
        ap.error("--op-profile K (K >= 1) and --op-out go together")
    if a.fan and a.cpu_mhz is None:
        ap.error("--fan needs --cpu-mhz")

    is_tv = a.model.startswith(("torchvision:", "tv:"))   # torchvision int8-static calibrates itself
    if a.quant == "int8-static" and not a.quant_weights and not is_tv and a.task == "image":
        ap.error("--quant int8-static needs --quant-weights PATH")
    if a.quant_weights and a.quant != "int8-static":
        ap.error("--quant-weights is only used with --quant int8-static")
    if a.quant_weights and (is_tv or a.task != "image"):
        ap.error("--quant-weights is only used for YOLO models (torchvision int8-static needs none)")

    check_image = a.check_image or default_check_image(a.task, a.model)
    if check_image and not os.path.isfile(check_image):
        ap.error(f"check image {check_image} not found")

    started = datetime.datetime.now(datetime.timezone.utc)
    t_wall = time.time()
    apply_threads(a.threads)
    if a.cpu_mhz is not None:
        governor, fan = "pinned", a.fan or "none"
        pinning.apply_mode(a.cpu_mhz, fan, governor)
    else:
        governor, fan = read_governor(), None
    task = make_task(a.task, a.model, make_opts(a.task, a.imgsz, a.batch, a.quant, check_image,
                                                       seq=a.seq, gen=a.gen, quant_weights=a.quant_weights))
    mode = a.mode or task.modes()[0]
    if mode not in task.modes():
        ap.error(f"--mode {mode!r}: this task's modes are {task.modes()}")

    sysfs = SysfsSampler(period_s=1.0)
    thr0 = read_throttled()
    sysfs.start()
    timed_from = []
    try:
        ms = run_frames(task, mode, a.warmup, a.heat_soak_s, a.frames,
                        on_timing=lambda: (sysfs.read_once(), timed_from.append(len(sysfs.rows()) - 1)))
        sysfs.read_once()               # a reading at the end of timing, even for a sub-second run
    finally:
        sysfs.stop()
    thr1 = read_throttled()
    rows = sysfs.rows()
    timed_rows = rows[timed_from[0]:]
    lo, hi = clock_range(rows)
    temps = [r["temp_C"] for r in rows if r.get("temp_C") is not None]
    why = refusal(thr0, thr1, timed_rows, a.cpu_mhz)
    op_rows = op_ms = op_err = None
    if a.op_profile:                    # after the throttle checks: profiled frames are not part of the verdict
        try:
            op_rows, op_ms = profile_ops(task, mode, a.op_profile)
        except Exception as e:          # noqa: BLE001 - a profiling failure must not lose the timing result
            op_err = f"{type(e).__name__}: {e}"

    import torch
    try:
        import torchvision
        tv = torchvision.__version__
    except ImportError:
        tv = None
    s = stats(ms)
    out = {"schema": SCHEMA, "model": a.model, "task": a.task, "imgsz": a.imgsz, "quant": a.quant,
           "check_image": check_image,
           "threads": a.threads, "batch": a.batch, "cpu_mhz_requested": a.cpu_mhz, "governor": governor,
           "fan": fan, "arm_mhz_min": lo, "arm_mhz_max": hi,
           "temp_c_start": temps[0] if temps else None, "temp_c_max": max(temps) if temps else None,
           "throttled_start": thr0, "throttled_end": thr1, "refused": bool(why),
           "refused_reason": "; ".join(why) or None, "frames": a.frames, "warmup": a.warmup,
           "heat_soak_s": a.heat_soak_s, "latency_ms_per_frame": s,
           "latency_ms_per_image": per_image(s, a.batch), "started_utc": started.isoformat(),
           "wall_s": round(time.time() - t_wall, 3), "hostname": platform.node(), "kernel": platform.release(),
           "torch": torch.__version__, "torchvision": tv, "git_commit": git_commit()}
    if op_rows is not None:
        try:
            write_op_csv(a.op_out, op_rows)      # inside the guard: an unwritable --op-out must not lose the timing JSON
        except OSError as e:
            op_err = f"{type(e).__name__}: {e}"
    variant = getattr(task, "variant", None) or {}
    if a.quant != "fp32":               # which int8 artifact was timed (sha256 of the file) and how much of it is quantized
        out.update({k: variant[k] for k in ("quant_weights_sha256", "quantized_modules", "dynamic_skipped") if k in variant})
    if a.task == "lm":
        out.update({"mode": mode, "seq": a.seq, "gen": a.gen})
    if op_err:
        out["op_profile_error"] = op_err
    elif op_rows is not None:
        out["op_profile"] = {"frames": a.op_profile, "csv": a.op_out}
        out["profiled_latency_ms_per_frame"] = stats(op_ms)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"{a.model} @ {a.imgsz} b{a.batch} t{a.threads}: {s['median']} ms/frame median "
          f"(n={s['n']}){' REFUSED: ' + out['refused_reason'] if why else ''} -> {a.out}")
    return EXIT_REFUSED if why else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
