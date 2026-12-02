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


def tensor_bytes(shape: list, dtype: str) -> int:
    """numel x element size; 0 for a non-tensor arg. An empty shape with a real dtype is a 0-dim tensor (1 element)."""
    if dtype in NON_TENSOR:
        return 0
    n = 1
    for d in shape:
        n *= d
    return n * DTYPE_BYTES[dtype]       # an unknown dtype raises: a silent 0 would hide a missing table entry


def bytes_in(shapes_json: str, dtypes_json: str) -> int:
    if not shapes_json or not dtypes_json:
        return 0
    return sum(tensor_bytes(s, d) for s, d in zip(json.loads(shapes_json), json.loads(dtypes_json)))


def op_rows(spec: str) -> tuple[str, int, list[dict]]:
    key, imgsz, mod, x = build(spec)
    with torch.no_grad(), profile(activities=[ProfilerActivity.CPU], record_shapes=True, with_flops=True):
        mod(x)                          # discarded: profiler start-up cost (as in timing.profile_ops)
    with torch.no_grad(), profile(activities=[ProfilerActivity.CPU], record_shapes=True, with_flops=True) as prof:
        mod(x)
    rows = timing.aggregate_ops(prof.events(), 1, with_flops=True)
    for r in rows:
        r["bytes_in_per_frame"] = r["calls_per_frame"] * bytes_in(r["input_shapes"], r["input_dtypes"])
        r["bytes_out_per_frame"] = ""
    return key, imgsz, rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("specs", nargs="+")
    a = ap.parse_args(argv)
    torch.set_num_threads(4)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for s in a.specs:
        key, imgsz, rows = op_rows(s)
        path = out / f"{key}_{imgsz}.csv"
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        print(f"{s}: {len(rows)} rows, {sum(r['flops_per_frame'] for r in rows) / 1e9:.3f} GFLOPs -> {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
