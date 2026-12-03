"""Per-op data for the R7 per-operator latency model (Task 8a): op classes, analytic features, normalization, loaders.

The Pi profiles (`src/timing.py --op-profile`, stored by host/timing_runs.py as DIR/<label>/<id>.json + <id>_ops.csv) and the
NUC op graphs (`tools/op_graph.py`, DIR/<base_model>_<imgsz>.csv) are CSVs of the top-level aten ops of one frame with the same
shape columns (input_shapes / input_dtypes / concrete_inputs are JSON strings). ONE function, `op_features`, turns those
columns into FLOPs, bytes and calls for BOTH sources, so training rows (Pi) and prediction rows (NUC graph of an unseen model)
carry identical features by construction. The NUC CSV's profiler `flops_per_frame` is read only as `profiler_flops` for the
`flops_cross_check`; it is never a feature (the profiler has no formula for fused SDPA, counts 1 FLOP per element for a few
scalar ops, ...). Where shapes are missing (TensorList inputs such as cat's or einsum's carry none) the feature is 0.

Normalization (`normalize_ops`): the profiler inflates every op, so each op's `cpu_time_ms_per_frame` is scaled by
unprofiled / profiled latency (the per-model `overhead` = profiled / unprofiled); what the scaled ops leave of the unprofiled
frame latency, when positive, is booked to a `dispatch` pseudo-row. Ops + dispatch therefore sum to the unprofiled latency.

analytics has no torch: the dtype table mirrors tools/op_graph.py DTYPE_BYTES (a test keeps them in step).
"""
from __future__ import annotations

import csv
import json
import math
import warnings
from pathlib import Path

import pandas as pd

import calibrated
import mission

SCHEMA = "r7-timing-1"

# mirrors tools/op_graph.py DTYPE_BYTES (the profiler's c++ dtype names)
DTYPE_BYTES = {"float": 4, "double": 8, "c10::Half": 2, "c10::BFloat16": 2, "long int": 8, "int": 4, "short": 2,
               "signed char": 1, "unsigned char": 1, "bool": 1, "c10::complex<float>": 8,
               "c10::complex<double>": 16, "c10::qint8": 1, "c10::quint8": 1, "c10::qint32": 4}
NON_TENSOR = {"Scalar", "ScalarList", "TensorList", ""}

CLASSES = ("conv_dw", "conv_1x1", "conv_kxk", "matmul", "attention", "norm", "act", "pool", "elementwise", "memory", "other")
MATMUL = {"linear", "addmm", "matmul", "mm", "bmm", "einsum"}
NORM = {"batch_norm", "layer_norm", "group_norm", "instance_norm", "native_layer_norm"}
ACT = {"relu", "relu6", "silu", "gelu", "hardswish", "hardsigmoid", "hardtanh", "sigmoid", "tanh", "leaky_relu", "elu",
       "softmax", "log_softmax"}
POOL = {"max_pool2d", "avg_pool2d", "adaptive_avg_pool2d", "adaptive_max_pool2d"}
ELEMENTWISE = {"add", "mul", "div", "sub", "neg", "rsub", "pow", "sqrt", "rsqrt", "exp", "clamp", "masked_fill", "eq", "ne",
               "lt", "gt", "where", "abs", "maximum", "minimum"}
MEMORY = {"cat", "stack", "copy", "contiguous", "clone", "permute", "reshape", "view", "flatten", "slice", "index", "pad",
          "roll", "chunk", "split", "split_with_sizes", "transpose", "swapaxes", "unsqueeze", "squeeze", "select", "expand",
          "expand_as", "alias", "narrow", "unflatten", "new_zeros", "fill", "zeros", "zeros_like", "lift_fresh", "dropout", "t"}


def parse_json(s) -> list:
    """A JSON-list cell as a list; [] for an empty / NaN / unparseable cell (a malformed row must not abort a load)."""
    if isinstance(s, (list, tuple)):
        return list(s)
    if not isinstance(s, str) or not s.strip():
        return []
    try:
        v = json.loads(s)
    except json.JSONDecodeError:
        return []
    return v if isinstance(v, list) else []


def _base(name: str) -> str:
    n = name.removeprefix("aten::")
    return n.rstrip("_") if n.rstrip("_") else n


def _tensor_shapes(shapes: list, dtypes: list) -> list[list[int]]:
    """Shapes of the tensor args in order, None for a non-tensor slot (Scalar / ScalarList / TensorList)."""
    return [s if i < len(dtypes) and dtypes[i] not in NON_TENSOR else None for i, s in enumerate(shapes)] \
        if dtypes else [s if s else None for s in shapes]


def _conv_geometry(shapes: list):
    """(C_in, C_out, C_in_per_group, kh, kw) of a conv2d from its input and weight shapes; None when they are not 4-D."""
    if len(shapes) < 2 or not (isinstance(shapes[0], list) and isinstance(shapes[1], list)):
        return None
    x, w = shapes[0], shapes[1]
    if len(x) != 4 or len(w) != 4:
        return None
    return x[1], w[0], w[1], w[2], w[3]


def op_class(name: str, input_shapes=None, concrete_inputs=None) -> str:
    """Class of an aten op. conv2d splits on the shapes: depthwise when groups (= C_in / weight[1]) equals C_in > 1, then 1x1,
    else kxk. A conv with no usable shapes is conv_kxk. `input_shapes` is the JSON string or the parsed list."""
    b = _base(name)
    if b == "conv2d":
        g = _conv_geometry(parse_json(input_shapes))
        if g is None:
            return "conv_kxk"
        cin, _, cg, kh, kw = g
        if cg > 0 and cin > 1 and cin // cg == cin:
            return "conv_dw"
        return "conv_1x1" if kh == 1 and kw == 1 else "conv_kxk"
    if b in MATMUL:
        return "matmul"
    if "attention" in b:
        return "attention"
    for cls, names in (("norm", NORM), ("act", ACT), ("pool", POOL), ("elementwise", ELEMENTWISE), ("memory", MEMORY)):
        if b in names:
            return cls
    return "other"


def _numel(shape) -> int:
    return int(math.prod(shape)) if shape is not None else 0


def bytes_of(shapes: list, dtypes: list, calls: float) -> float:
    """Sum over tensor inputs of numel x element size, per frame (x calls). Unknown dtype: 0 with a warning, as op_graph.py."""
    total = 0
    for s, d in zip(shapes, dtypes):
        if d in NON_TENSOR:
            continue
        if d not in DTYPE_BYTES:
            warnings.warn(f"unknown profiler dtype {d!r} counted as 0 bytes")
            continue
        total += _numel(s) * DTYPE_BYTES[d]       # an empty shape with a real dtype is a 0-dim tensor: 1 element
    return float(total * calls)


def _pair(v, default=None):
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return [int(v), int(v)]
    if isinstance(v, list) and v and all(isinstance(e, (int, float)) for e in v):
        return [int(v[0]), int(v[-1])]
    return default


def _conv_flops(shapes: list, conc: list) -> int:
    """2 x N x C_out x H_out x W_out x (C_in/groups) x kH x kW; H_out from stride / padding / dilation in concrete_inputs
    ([input, weight, bias, stride, padding, dilation, groups]); 0 when those cannot be recovered."""
    g = _conv_geometry(shapes)
    if g is None or len(conc) < 6:
        return 0
    _, cout, cg, kh, kw = g
    n, h, w = shapes[0][0], shapes[0][2], shapes[0][3]
    stride, dil = _pair(conc[3]), _pair(conc[5])
    pad = conc[4]
    if stride is None or dil is None:
        return 0
    out = []
    for i, (size, k) in enumerate(((h, kh), (w, kw))):
        s, d = stride[i], dil[i]
        if isinstance(pad, str):
            if pad == "same":
                out.append(-(-size // s))
                continue
            p = 0                                # "valid"
        else:
            pp = _pair(pad)
            if pp is None:
                return 0
            p = pp[i]
        out.append(max((size + 2 * p - d * (k - 1) - 1) // s + 1, 0))
    return 2 * n * cout * out[0] * out[1] * cg * kh * kw


def _matmul_flops(a: list, b: list) -> int:
    """2 x batch x M x N x K of a @ b with torch.matmul rules (1-D operands promoted, leading dims broadcast)."""
    if not a or not b:
        return 0
    a2 = [1] + a if len(a) == 1 else a
    b2 = b + [1] if len(b) == 1 else b
    m, k, n = a2[-2], a2[-1], b2[-1]
    if b2[-2] != k:
        return 0
    la, lb = a2[:-2], b2[:-2]
    ndim = max(len(la), len(lb))
    la, lb = [1] * (ndim - len(la)) + la, [1] * (ndim - len(lb)) + lb
    batch = math.prod(max(x, y) for x, y in zip(la, lb))
    return 2 * batch * m * n * k


def _flops(b: str, shapes: list, tensors: list, conc: list) -> int:
    t = [s for s in tensors if s is not None]
    if b == "conv2d":
        return _conv_flops(shapes, conc)
    if b == "linear" and len(t) >= 2 and t[0] and len(t[1]) == 2:
        return 2 * _numel(t[0][:-1]) * t[1][0] * t[1][1]
    if b == "addmm" and len(t) >= 3:
        return _matmul_flops(t[1], t[2])
    if b in ("matmul", "mm", "bmm") and len(t) >= 2:
        return _matmul_flops(t[0], t[1])
    if b == "scaled_dot_product_attention" and len(t) >= 3 and all(len(x) >= 3 for x in t[:3]):
        q, k, v = t[:3]
        lead, L, S = _numel(q[:-2]), q[-2], k[-2]
        return 2 * (lead * L * S * q[-1] + lead * L * S * v[-1])
    if b == "_native_multi_head_attention" and len(shapes) >= 8 and len(shapes[0]) == 3 and len(shapes[1]) == 3:
        q, k = shapes[0], shapes[1]
        qkv, outp = shapes[5], shapes[7]
        if len(qkv) == 2 and len(outp) == 2:    # qkv projection + q@k^T and attn@v + output projection
            return 2 * q[0] * q[1] * q[2] * qkv[0] + 4 * q[0] * q[1] * k[1] * q[2] + 2 * q[0] * q[1] * q[2] * outp[0]
    return 0


def op_features(name: str, input_shapes, input_dtypes, concrete_inputs, calls) -> tuple[float, float, float]:
    """(flops, bytes, calls) per frame of one op row, from the JSON shape columns; the single feature function of ruling 21."""
    shapes, dtypes, conc = parse_json(input_shapes), parse_json(input_dtypes), parse_json(concrete_inputs)
    calls = float(calls)
    tensors = _tensor_shapes(shapes, dtypes)
    f = _flops(_base(name), shapes, tensors, conc)
    return float(f * calls), bytes_of(shapes, dtypes, calls), calls


def normalize_ops(ops: pd.DataFrame, unprofiled_ms: float, profiled_ms: float) -> tuple[pd.DataFrame, float, float]:
    """(ops with `time_ms`, overhead, dispatch_ms). `ops` needs `cpu_time_ms` (per-frame total of each row's op).
    time_ms = cpu_time_ms x unprofiled/profiled; overhead = profiled/unprofiled; dispatch_ms = max(0, unprofiled - sum(time_ms))."""
    if not (math.isfinite(unprofiled_ms) and unprofiled_ms > 0 and math.isfinite(profiled_ms) and profiled_ms > 0):
        raise ValueError(f"latencies must be positive: unprofiled {unprofiled_ms!r}, profiled {profiled_ms!r}")
    out = ops.copy()
    out["time_ms"] = out["cpu_time_ms"] * (unprofiled_ms / profiled_ms)
    return out, profiled_ms / unprofiled_ms, max(0.0, unprofiled_ms - float(out["time_ms"].sum()))


def _read_ops_csv(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _feature_rows(rows: list[dict]) -> pd.DataFrame:
    recs = []
    for r in rows:
        calls = float(r["calls_per_frame"])
        fl, by, ca = op_features(r["name"], r["input_shapes"], r["input_dtypes"], r["concrete_inputs"], calls)
        recs.append({"name": r["name"], "input_shapes": r["input_shapes"], "op_class": op_class(r["name"], r["input_shapes"]),
                     "calls": ca, "flops": fl, "bytes": by, "cpu_time_ms": float(r["cpu_time_ms_per_frame"]),
                     "profiler_flops": float(r["flops_per_frame"]) if r.get("flops_per_frame") not in (None, "") else float("nan")})
    return pd.DataFrame(recs, columns=["name", "input_shapes", "op_class", "calls", "flops", "bytes", "cpu_time_ms", "profiler_flops"])


FRAME_COLUMNS = ["profile_id", "base_model", "imgsz", "clock_mhz", "threads", "quant", "latency_ms", "profiled_ms", "overhead",
                 "name", "input_shapes", "op_class", "calls", "flops", "bytes", "total_calls", "raw_time_ms", "time_ms", "started_utc"]


def _profile_frame(p: Path, d: dict, csvp: Path) -> pd.DataFrame:
    unprof = float(d["latency_ms_per_frame"]["mean"])
    prof = float(d["profiled_latency_ms_per_frame"]["mean"])
    ops = _feature_rows(_read_ops_csv(csvp))
    if ops.empty:
        raise ValueError("empty op CSV")
    ops, overhead, dispatch = normalize_ops(ops, unprof, prof)
    total_calls = float(ops["calls"].sum())
    disp = pd.DataFrame([{"name": "dispatch", "input_shapes": "", "op_class": "dispatch", "calls": 0.0, "flops": 0.0,
                          "bytes": 0.0, "cpu_time_ms": 0.0, "time_ms": dispatch}])
    fr = pd.concat([ops.drop(columns=["profiler_flops"]), disp], ignore_index=True)
    fr = fr.rename(columns={"cpu_time_ms": "raw_time_ms"})
    meta = {"profile_id": p.stem, "base_model": mission.short_model(d["model"]), "imgsz": int(d["imgsz"]),
            "clock_mhz": calibrated.record_clock(d), "threads": int(d["threads"]), "quant": str(d["quant"]),
            "latency_ms": unprof, "profiled_ms": prof, "overhead": overhead, "total_calls": total_calls,
            "started_utc": str(d["started_utc"])}
    for k, v in meta.items():
        fr[k] = v
    return fr[FRAME_COLUMNS]


def load_profiles(root, warnings_out: list | None = None) -> pd.DataFrame:
    """Training frame of every Pi profile under `root` (a directory searched recursively for r7-timing-1 *.json, each beside its
    <id>_ops.csv): one row per op plus one `dispatch` pseudo-row per profile (op_class "dispatch", calls 0), columns FRAME_COLUMNS.
    `time_ms` is the normalized per-frame time (ops + dispatch sum to `latency_ms`); `raw_time_ms` the profiler's. A refused run,
    one with op_profile_error, without its CSV, foreign or unreadable is skipped with a line appended to `warnings_out`. Per
    (base_model, imgsz, clock, threads, quant) the latest `started_utc` wins."""
    warns = [] if warnings_out is None else warnings_out
    best: dict = {}
    for p in sorted(Path(root).rglob("*.json")):
        try:
            d = json.loads(p.read_bytes())
            if not isinstance(d, dict) or d.get("schema") != SCHEMA:
                raise ValueError(f"not a {SCHEMA} file")
            if d.get("refused"):
                raise ValueError(f"refused run ({d.get('refused_reason')})")
            if d.get("op_profile_error"):
                raise ValueError(f"op profile failed ({d['op_profile_error']})")
            csvp = p.with_name(p.stem + "_ops.csv")
            if not csvp.is_file():
                raise ValueError("no _ops.csv beside it")
            fr = _profile_frame(p, d, csvp)
            started = str(d["started_utc"])
        except (ValueError, KeyError, TypeError, OSError, json.JSONDecodeError) as exc:
            warns.append(f"skipped profile {p}: {exc}")
            continue
        h = fr.iloc[0]
        k = (h["base_model"], h["imgsz"], h["clock_mhz"], h["threads"], h["quant"])
        if k not in best or started > best[k][0]:
            best[k] = (started, fr)
    if not best:
        return pd.DataFrame(columns=FRAME_COLUMNS)
    return pd.concat([fr for _, fr in (best[k] for k in sorted(best))], ignore_index=True)


def load_op_graph(path) -> pd.DataFrame:
    """Rows of one NUC op-graph CSV (tools/op_graph.py) with the same analytic features as the Pi rows; `profiler_flops` is the
    profiler's flops_per_frame, for `flops_cross_check` only. Columns: name, input_shapes, op_class, calls, flops, bytes,
    cpu_time_ms (the NUC's, not usable on the Pi), profiler_flops."""
    return _feature_rows(_read_ops_csv(Path(path)))


def flops_cross_check(graph: pd.DataFrame) -> float:
    """sum(analytic flops) / sum(profiler flops) of a NUC op graph (~1 for conv / linear models); nan without profiler flops."""
    pf = float(graph["profiler_flops"].sum())
    return float(graph["flops"].sum()) / pf if pf > 0 else float("nan")


OP_COLUMNS = ["name", "input_shapes", "op_class", "calls", "flops", "bytes"]

# ---- Task 8c: refined classes for M6OpSum's `refine` option and the GEMM reduction length for its `out_term` ------------------
# The 8c diagnosis (reports/r7/opsum_diagnosis.md) found classes that mix different cost mechanisms: `memory` holds metadata-only
# views (~5-15 us a call), real copies (cost per byte) and cat/stack (a TensorList input: 0 bytes known, ~0.8 ms a call), so one
# per-call coefficient over-charges every view; `pool` holds windowed pools (k x k work per output) and the SE blocks' global
# pools; a featureless einsum (0 flops, 0 bytes) drives matmul's per-call cost; `attention` exists in three models only and is
# GEMM work. op_class stays as it is (8a/8b and the store use it); refine_ops maps a frame's rows to the refined classes.
FLOP_CLASSES = ("conv_dw", "conv_1x1", "conv_kxk", "matmul", "attention")
VIEWS = {"view", "permute", "transpose", "swapaxes", "t", "select", "slice", "narrow", "unsqueeze", "squeeze", "expand",
         "expand_as", "alias", "flatten", "unflatten", "chunk", "split", "split_with_sizes", "dropout", "lift_fresh"}
CATS = {"cat", "stack"}
GLOBAL_POOLS = {"adaptive_avg_pool2d", "adaptive_max_pool2d"}


def refined_class(name: str, op_class: str, flops: float, nbytes: float) -> str:
    """Refined class of one op row: memory -> memory_view / memory_cat / memory_copy, pool -> pool_window / pool_global,
    attention -> matmul, and a flop-class row with neither flops nor bytes (unrecoverable shapes) -> <class>_opaque."""
    b = _base(name)
    if op_class == "memory":
        return "memory_view" if b in VIEWS else "memory_cat" if b in CATS else "memory_copy"
    if op_class == "pool":
        return "pool_global" if b in GLOBAL_POOLS else "pool_window"
    if op_class in FLOP_CLASSES:
        cls = "matmul" if op_class == "attention" else op_class
        return f"{cls}_opaque" if flops == 0 and nbytes == 0 else cls
    return op_class


def refine_ops(ops: pd.DataFrame) -> pd.DataFrame:
    """A copy of ONE frame's op rows (one profile or one op graph: name, op_class, calls, flops, bytes) with refined op_class,
    and the unknown bytes of memory_cat rows imputed as calls x the frame's mean input bytes per call of its `act` ops (the
    activations being concatenated are of that size), else of all its ops with bytes; 0 when the frame has none. Pi and NUC
    rows go through this same function, so both carry identical refined features."""
    out = ops.copy()
    out["op_class"] = [refined_class(n, c, f, b) for n, c, f, b in zip(out["name"], out["op_class"], out["flops"], out["bytes"])]
    cat = (out["op_class"] == "memory_cat") & (out["bytes"] == 0)
    if cat.any():
        has = out["bytes"] > 0
        ref = out[has & (out["op_class"] == "act")]
        ref = ref if ref["calls"].sum() > 0 else out[has & ~cat]
        per_call = float(ref["bytes"].sum() / ref["calls"].sum()) if ref["calls"].sum() > 0 else 0.0
        out.loc[cat, "bytes"] = out.loc[cat, "calls"] * per_call
    return out


def gemm_k(name: str, input_shapes) -> float:
    """Reduction length K of the GEMM an op performs, from its input shapes: conv2d C_in/groups x kh x kw (= weight[1:] of the
    weight), linear in_features, matmul / mm / bmm / addmm the inner dimension, multi-head attention the embedding dim, SDPA the
    head dim; 0 when unknown. flops / (2K) is then the op's output elements (M6OpSum `out_term`)."""
    b, s = _base(name), parse_json(input_shapes)
    t = [x for x in s if isinstance(x, list) and x]
    if b == "conv2d":
        g = _conv_geometry(s)
        return float(g[2] * g[3] * g[4]) if g else 0.0
    if b == "linear" and len(t) >= 2 and len(t[1]) == 2:
        return float(t[1][1])
    if b == "addmm" and len(t) >= 3:
        return float(t[1][-1])
    if b in ("matmul", "mm", "bmm") and len(t) >= 2:
        return float(t[0][-1])
    if b in ("_native_multi_head_attention", "scaled_dot_product_attention") and t and len(t[0]) >= 3:
        return float(t[0][-1])
    return 0.0


class OpGraphStore:
    """(base_model, imgsz, quant) -> op rows (OP_COLUMNS; no times, no dispatch row). A Pi profile is preferred over a NUC graph,
    the same analytic features either way; NUC graphs are fp32 only (quant "fp32"). Of several Pi profiles of one key (other clocks,
    reruns) the one with the latest `started_utc` is served, ties broken by profile_id, so the answer does not depend on file
    order. `profiles` is a `load_profiles` frame, `graph_dir` a tools/op_graph.py output directory (<base_model>_<imgsz>.csv)."""

    def __init__(self, profiles: pd.DataFrame | None = None, graph_dir=None):
        self._pi: dict = {}
        self._nuc: dict = {}
        if profiles is not None and len(profiles):
            ops = profiles[profiles["op_class"] != "dispatch"]
            best: dict = {}
            for (m, s, q, pid, started), g in ops.groupby(["base_model", "imgsz", "quant", "profile_id", "started_utc"], sort=True):
                k = (m, int(s), q)
                if k not in best or (started, pid) > best[k][0]:
                    best[k] = ((started, pid), g[OP_COLUMNS].reset_index(drop=True))
            self._pi = {k: v[1] for k, v in best.items()}
        if graph_dir is not None:
            for p in sorted(Path(graph_dir).glob("*.csv")):
                m, _, s = p.stem.rpartition("_")
                if m and s.isdigit():
                    self._nuc[(m, int(s), "fp32")] = p

    def source(self, base_model: str, imgsz: int, quant: str = "fp32") -> str | None:
        k = (base_model, int(imgsz), quant)
        return "pi" if k in self._pi else "nuc" if k in self._nuc else None

    def has(self, base_model: str, imgsz: int, quant: str = "fp32") -> bool:
        return self.source(base_model, imgsz, quant) is not None

    def get(self, base_model: str, imgsz: int, quant: str = "fp32") -> pd.DataFrame:
        k = (base_model, int(imgsz), quant)
        if k in self._pi:
            return self._pi[k].copy()
        if k in self._nuc:
            return load_op_graph(self._nuc[k])[OP_COLUMNS]
        raise KeyError(f"no op graph or profile for {base_model} at {imgsz} ({quant})")
