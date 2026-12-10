"""Static op graph on the NUC: the top-level aten ops of one profiled frame, in the Pi's op-CSV schema (R7 Task 7).

`src/timing.py --op-profile` measures these rows on the Pi; a model never run there gets the same rows from one frame
profiled here (record_shapes, with_flops), so the analytics per-op model can predict its latency blind. The shared
columns are src/timing.py OP_COLUMNS (times are the NUC's, not usable on the Pi), followed by
  flops_per_frame      profiler FLOPs (2 per MAC) of the row's op and its aten descendants (aten::linear's flops sit on
                       its addmm child); 0 for ops the profiler has no formula for (elementwise, pooling, fused SDPA)
  bytes_in_per_frame   sum over tensor inputs of numel x element size, from input_shapes / input_dtypes (a TensorList
                       input, e.g. cat's, has no shape in the profile and counts 0)
  bytes_out_per_frame  empty: the profiler reports no output shapes
Built like flop_count.py (same spec, KEYS rule, warm call) and profiled under no_grad, as the Pi runs it.

  cd tools && .venv/bin/python op_graph.py --out-dir DIR yolo11n:640 tv:resnet18:224 ...   # DIR/<base_model>_<imgsz>.csv

The dtype table and shape parser below are mirrored (no torch there) by analytics/opdata.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import torch  # noqa: E402
from torch.profiler import ProfilerActivity, profile  # noqa: E402

import timing  # noqa: E402
from flop_count import build  # noqa: E402

COLUMNS = timing.OP_COLUMNS + ["flops_per_frame", "bytes_in_per_frame", "bytes_out_per_frame"]

# the profiler's c++ dtype names (checked on this torch); non-tensor args carry "Scalar" / "ScalarList" / "" instead
DTYPE_BYTES = {"float": 4, "double": 8, "c10::Half": 2, "c10::BFloat16": 2, "long int": 8, "int": 4, "short": 2,
               "signed char": 1, "unsigned char": 1, "bool": 1, "c10::complex<float>": 8,
               "c10::complex<double>": 16, "c10::qint8": 1, "c10::quint8": 1, "c10::qint32": 4}
# TensorList (aten::cat / stack inputs) arrives with an empty shape, so its bytes are unknowable here: counted as 0
NON_TENSOR = {"Scalar", "ScalarList", "TensorList", ""}


def tensor_bytes(shape: list, dtype: str, unknown: set | None = None) -> int:
    """numel x element size; 0 for a non-tensor arg. An empty shape with a real dtype is a 0-dim tensor (1 element).
    A dtype missing from the table counts 0 and is added to `unknown` (the caller warns), so one new torch dtype
    cannot abort a multi-model run."""
    if dtype in NON_TENSOR:
        return 0
    if dtype not in DTYPE_BYTES:
        if unknown is not None:
            unknown.add(dtype)
        return 0
    n = 1
    for d in shape:
        n *= d
    return n * DTYPE_BYTES[dtype]


def bytes_in(shapes_json: str, dtypes_json: str, unknown: set | None = None) -> int:
    if not shapes_json or not dtypes_json:
        return 0
    return sum(tensor_bytes(s, d, unknown) for s, d in zip(json.loads(shapes_json), json.loads(dtypes_json)))


def finish_rows(rows: list[dict], spec: str, unknown: set) -> list[dict]:
    """Add the byte columns; one stderr warning per (op, unknown dtype) naming the spec."""
    warned = set()
    for r in rows:
        here: set = set()
        r["bytes_in_per_frame"] = r["calls_per_frame"] * bytes_in(r["input_shapes"], r["input_dtypes"], here)
        r["bytes_out_per_frame"] = ""
        for d in sorted(here - {d for (o, d) in warned if o == r["name"]}):
            print(f"warning: {spec}: {r['name']} has an input of unknown dtype {d!r}, counted as 0 bytes", file=sys.stderr)
            warned.add((r["name"], d))
        unknown |= here
    return rows


def op_rows(spec: str, unknown: set) -> tuple[str, int, list[dict]]:
    key, imgsz, mod, x = build(spec)
    with torch.no_grad(), profile(activities=[ProfilerActivity.CPU], record_shapes=True, with_flops=True):
        mod(x)                          # discarded: profiler start-up cost (as in timing.profile_ops)
    with torch.no_grad(), profile(activities=[ProfilerActivity.CPU], record_shapes=True, with_flops=True) as prof:
        mod(x)
    return key, imgsz, finish_rows(timing.aggregate_ops(prof.events(), 1, with_flops=True), spec, unknown)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("specs", nargs="+")
    a = ap.parse_args(argv)
    torch.set_num_threads(4)             # as the Pi runs (4 cores); FLOPs and bytes do not depend on it
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    unknown: set = set()
    failed = []
    for s in a.specs:                    # one bad spec must not lose the others
        try:
            key, imgsz, rows = op_rows(s, unknown)
            path = out / f"{key}_{imgsz}.csv"
            with open(path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
        except Exception as e:           # noqa: BLE001
            failed.append(s)
            print(f"error: {s}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            continue
        print(f"{s}: {len(rows)} rows, {sum(r['flops_per_frame'] for r in rows) / 1e9:.3f} GFLOPs -> {path}", flush=True)
    if unknown:
        print(f"warning: unknown profiler dtypes counted as 0 bytes: {sorted(unknown)}", file=sys.stderr)
    if failed:
        print(f"error: {len(failed)} spec(s) failed: {failed}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
