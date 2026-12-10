"""Per-op data (R7 Task 8a): op classes, analytic FLOPs/bytes from the real shape strings, normalization, loaders, the store."""
import json
import math

import pandas as pd
import pytest

import opdata
from opdata import op_class

DW = "[[1, 192, 28, 28], [192, 1, 7, 7], [192], [], [], [], []]"
CONV_C = "[null, null, null, [1, 1], [3, 3], [1, 1], 192]"
F32 = '["float", "float", "float", "ScalarList", "ScalarList", "ScalarList", "Scalar"]'


def test_op_class_conv_variants():
    assert op_class("aten::conv2d", DW) == "conv_dw"
    assert op_class("aten::conv2d", "[[1, 64, 56, 56], [128, 64, 1, 1], [], [], [], [], []]") == "conv_1x1"
    assert op_class("aten::conv2d", "[[1, 3, 224, 224], [96, 3, 4, 4], [96], [], [], [], []]") == "conv_kxk"
    # grouped but not depthwise (groups 2 of 8 channels): a plain kxk conv
    assert op_class("aten::conv2d", [[1, 8, 9, 9], [8, 4, 3, 3]]) == "conv_kxk"
    # a 1-channel input with groups 1 is not "depthwise"
    assert op_class("aten::conv2d", [[1, 1, 9, 9], [4, 1, 3, 3]]) == "conv_kxk"
    assert op_class("aten::conv2d", "") == "conv_kxk"          # shapes missing: the name alone decides


@pytest.mark.parametrize("name,cls", [
    ("aten::linear", "matmul"), ("aten::addmm", "matmul"), ("aten::matmul", "matmul"), ("aten::einsum", "matmul"),
    ("aten::bmm", "matmul"), ("aten::scaled_dot_product_attention", "attention"),
    ("aten::_native_multi_head_attention", "attention"), ("aten::batch_norm", "norm"), ("aten::layer_norm", "norm"),
    ("aten::silu_", "act"), ("aten::relu", "act"), ("aten::hardswish_", "act"), ("aten::gelu", "act"),
    ("aten::sigmoid", "act"), ("aten::adaptive_avg_pool2d", "pool"), ("aten::max_pool2d", "pool"),
    ("aten::add_", "elementwise"), ("aten::mul", "elementwise"), ("aten::div", "elementwise"),
    ("aten::cat", "memory"), ("aten::copy_", "memory"), ("aten::view", "memory"), ("aten::permute", "memory"),
    ("aten::roll", "memory"), ("aten::chunk", "memory"), ("aten::pad", "memory"), ("aten::index", "memory"),
    ("aten::upsample_nearest2d", "other"), ("aten::mean", "other"),
])
def test_op_class_names(name, cls):
    assert op_class(name, "[]") == cls


def test_parse_shapes_robust():
    assert opdata.parse_json("") == []
    assert opdata.parse_json(float("nan")) == []
    assert opdata.parse_json("not json") == []
    assert opdata.parse_json("[[1, 2], []]") == [[1, 2], []]


def test_conv_flops_depthwise_and_strided():
    f, b, c = opdata.op_features("aten::conv2d", DW, F32, CONV_C, 3.0)
    assert f == 3 * 2 * 1 * 192 * 28 * 28 * 1 * 49 and c == 3.0
    # stride 2, pad 0, k 4, C 3 -> 96, 224 -> 56
    s = "[[1, 3, 224, 224], [96, 3, 4, 4], [96], [], [], [], []]"
    f, b, _ = opdata.op_features("aten::conv2d", s, F32, "[null, null, null, [4, 4], [0, 0], [1, 1], 1]", 1.0)
    assert f == 2 * 96 * 56 * 56 * 3 * 16
    assert b == 4 * (3 * 224 * 224 + 96 * 3 * 16 + 96)


def test_conv_flops_padding_forms_and_dilation():
    s = "[[1, 8, 10, 10], [4, 8, 3, 3], [4], [], [], [], []]"
    # padding as a single-element list, dilation 2: out = (10 + 2 - 2*2 - 1)/1 + 1 = 8
    f, _, _ = opdata.op_features("aten::conv2d", s, F32, "[null, null, null, [1], [1], [2, 2], 1]", 1.0)
    assert f == 2 * 4 * 8 * 8 * 8 * 9
    # "same" padding keeps the spatial size at stride 1
    f, _, _ = opdata.op_features("aten::conv2d", s, F32, '[null, null, null, [1, 1], "same", [1, 1], 1]', 1.0)
    assert f == 2 * 4 * 10 * 10 * 8 * 9
    # unrecoverable concrete inputs -> 0 FLOPs, not a crash
    assert opdata.op_features("aten::conv2d", s, F32, "", 1.0)[0] == 0


def test_matmul_family_flops():
    ls = '["float", "float", "float"]'
    assert opdata.op_features("aten::linear", "[[1, 1024], [1000, 1024], [1000]]", ls, "[null,null,null]", 1.0)[0] == 2 * 1024 * 1000
    assert opdata.op_features("aten::linear", "[[1, 50, 64], [32, 64], [32]]", ls, "[null,null,null]", 2.0)[0] == 2 * 2 * 50 * 64 * 32
    assert opdata.op_features("aten::addmm", "[[32], [50, 64], [64, 32]]", ls, "[null,null,null]", 1.0)[0] == 2 * 50 * 64 * 32
    assert opdata.op_features("aten::mm", "[[5, 6], [6, 7]]", '["float","float"]', "[null,null]", 1.0)[0] == 2 * 5 * 6 * 7
    assert opdata.op_features("aten::bmm", "[[3, 5, 6], [3, 6, 7]]", '["float","float"]', "[null,null]", 1.0)[0] == 2 * 3 * 5 * 6 * 7
    # batched matmul, as in yolo's attention: [1,2,400,32] @ [1,2,32,400]
    f, b, _ = opdata.op_features("aten::matmul", "[[1, 2, 400, 32], [1, 2, 32, 400]]", '["float","float"]', "[null,null]", 30.0)
    assert f == 30 * 2 * 2 * 400 * 32 * 400 and b == 30 * 4 * (2 * 400 * 32) * 2
    # a 3-D by 2-D matmul broadcasts the 2-D operand
    assert opdata.op_features("aten::matmul", "[[4, 5, 6], [6, 7]]", '["float","float"]', "[null,null]", 1.0)[0] == 2 * 4 * 5 * 6 * 7
    # a TensorList einsum has no shapes: 0 FLOPs, 0 bytes
    assert opdata.op_features("aten::einsum", "[[], [], []]", '["Scalar","TensorList","Scalar"]', "[null,null,null]", 1.0)[:2] == (0, 0)


def test_attention_flops():
    s = "[[1, 8, 49, 32], [1, 8, 49, 32], [1, 8, 49, 32]]"
    f, _, _ = opdata.op_features("aten::scaled_dot_product_attention", s, '["float","float","float"]', "[]", 2.0)
    assert f == 2 * 2 * (1 * 8 * 49 * 49 * 32 + 1 * 8 * 49 * 49 * 32)
    mha = ("[[1, 50, 1024], [1, 50, 1024], [1, 50, 1024], [], [], [3072, 1024], [3072], [1024, 1024], [1024], [], [], []]")
    dt = '["float","float","float","Scalar","Scalar","float","float","float","float","Scalar","Scalar","Scalar"]'
    f, _, _ = opdata.op_features("aten::_native_multi_head_attention", mha, dt, "[]", 1.0)
    assert f == 2 * 50 * 1024 * 3072 + 4 * 50 * 50 * 1024 + 2 * 50 * 1024 * 1024


def test_other_ops_zero_flops_bytes_counted_and_unknown_dtype_warns(recwarn):
    f, b, c = opdata.op_features("aten::add_", "[[1, 4, 2, 2], [1, 4, 2, 2], []]", '["float","float","Scalar"]', "[null,null,1]", 2.0)
    assert (f, b, c) == (0, 2 * 2 * 16 * 4, 2.0)
    f, b, _ = opdata.op_features("aten::contiguous", "[[3, 4, 4], []]", '["unsigned char", "Scalar"]', "[null, 0]", 1.0)
    assert b == 48
    assert opdata.op_features("aten::mul", "[[2, 2], []]", '["c10::weird", "Scalar"]', "[null,null]", 1.0)[1] == 0
    assert any("c10::weird" in str(w.message) for w in recwarn)
    # a 0-dim tensor with a real dtype is one element
    assert opdata.op_features("aten::sub", "[[]]", '["long int"]', "[null]", 1.0)[1] == 8


def test_dtype_table_mirrors_op_graph():
    src = (opdata.Path(__file__).resolve().parents[2] / "tools" / "op_graph.py").read_text()
    for k, v in opdata.DTYPE_BYTES.items():
        assert f'"{k}": {v}' in src


def ops_frame(rows):
    return pd.DataFrame(rows, columns=["name", "calls", "cpu_time_ms", "flops", "bytes"])


def test_normalize_booking_and_dispatch():
    ops = ops_frame([("a", 1, 6.0, 0, 0), ("b", 2, 4.0, 0, 0)])
    out, over, disp = opdata.normalize_ops(ops, unprofiled_ms=8.0, profiled_ms=10.0)
    assert over == pytest.approx(1.25)
    assert list(out["time_ms"]) == pytest.approx([4.8, 3.2])            # 10 * 0.8 = 8 booked: remainder 0
    assert disp == pytest.approx(0.0)
    # ops cover less of the profiled frame: the gap becomes dispatch
    out, over, disp = opdata.normalize_ops(ops, unprofiled_ms=20.0, profiled_ms=25.0)
    assert out["time_ms"].sum() == pytest.approx(10.0 * 20 / 25)
    assert disp == pytest.approx(20.0 - 8.0)
    # the sum can exceed the unprofiled latency only if ops_sum > profiled; never a negative dispatch
    _, _, disp = opdata.normalize_ops(ops_frame([("a", 1, 12.0, 0, 0)]), 8.0, 10.0)
    assert disp == 0.0


def test_normalize_rejects_bad_latency():
    with pytest.raises(ValueError):
        opdata.normalize_ops(ops_frame([("a", 1, 1.0, 0, 0)]), 0.0, 10.0)


def write_pair(d, sid, model="torchvision:resnet18", imgsz=224, mhz=2400, unprof=10.0, prof=12.5, **over):
    j = {"schema": "r7-timing-1", "model": model, "imgsz": imgsz, "quant": "fp32", "threads": 4, "batch": 1,
         "cpu_mhz_requested": mhz, "arm_mhz_max": mhz, "refused": False, "started_utc": "2026-12-02T10:00:00+00:00",
         "latency_ms_per_frame": {"mean": unprof}, "latency_ms_per_image": {"mean": unprof},
         "profiled_latency_ms_per_frame": {"mean": prof}}
    j.update(over)
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{sid}.json").write_text(json.dumps(j))
    if over.get("_no_csv"):
        return
    (d / f"{sid}_ops.csv").write_text(OPS_CSV)


OPS_CSV = (
    "name,input_shapes,input_dtypes,concrete_inputs,calls_per_frame,cpu_time_ms_per_frame,self_cpu_time_ms_per_frame\n"
    f'aten::conv2d,"{DW}","{F32.replace(chr(34), chr(34) * 2)}","[null, null, null, [1, 1], [3, 3], [1, 1], 192]",3.0,5.0,0.1\n'
    'aten::relu_,"[[1, 4, 2, 2]]","[""float""]","[null]",2.0,1.0,1.0\n'
)


def test_load_profiles_pairs_and_filters(tmp_path):
    write_pair(tmp_path / "lab", "ok")
    write_pair(tmp_path / "lab", "refused", refused=True)
    write_pair(tmp_path / "lab", "operr", op_profile_error="boom")
    write_pair(tmp_path / "lab", "nocsv", _no_csv=True)
    (tmp_path / "lab" / "foreign.json").write_text('{"schema": "x"}')
    w: list = []
    fr = opdata.load_profiles(tmp_path, warnings_out=w)
    assert set(fr["profile_id"]) == {"ok"}
    assert len(w) >= 3
    ok = fr[fr["op_class"] != "dispatch"]
    assert set(ok["base_model"]) == {"resnet18"}
    assert set(ok["imgsz"]) == {224} and set(ok["clock_mhz"]) == {2400} and set(ok["threads"]) == {4}
    assert set(ok["op_class"]) == {"conv_dw", "act"}
    assert set(fr["latency_ms"]) == {10.0} and set(fr["profiled_ms"]) == {12.5}
    assert fr["overhead"].iloc[0] == pytest.approx(1.25)
    disp = fr[fr["op_class"] == "dispatch"]
    assert len(disp) == 1
    assert disp["time_ms"].iloc[0] == pytest.approx(10.0 - 6.0 * 10.0 / 12.5)
    assert fr["time_ms"].sum() == pytest.approx(10.0)             # ops + dispatch = the unprofiled latency
    conv = ok[ok["op_class"] == "conv_dw"].iloc[0]
    assert conv["flops"] == 3 * 2 * 192 * 28 * 28 * 49 and conv["calls"] == 3.0
    assert (fr["total_calls"] == 5.0).all()


def test_load_profiles_latest_per_key_and_clock(tmp_path):
    write_pair(tmp_path, "old", unprof=10.0, prof=12.0)
    write_pair(tmp_path, "new", unprof=20.0, prof=24.0, started_utc="2026-12-03T10:00:00+00:00")
    write_pair(tmp_path, "slow", mhz=1500, unprof=30.0, prof=36.0)
    fr = opdata.load_profiles(tmp_path)
    assert sorted(fr.groupby("clock_mhz")["latency_ms"].first().tolist()) == [20.0, 30.0]


def test_op_graph_store_prefers_pi(tmp_path):
    g = tmp_path / "graphs"
    g.mkdir()
    (g / "resnet18_224.csv").write_text(
        OPS_CSV.splitlines()[0] + ",flops_per_frame,bytes_in_per_frame,bytes_out_per_frame\n"
        + OPS_CSV.splitlines()[1] + ",123.0,456.0,\n" + OPS_CSV.splitlines()[2] + ",0.0,64.0,\n")
    (g / "mbv2_224.csv").write_text((g / "resnet18_224.csv").read_text())
    gr = opdata.load_op_graph(g / "resnet18_224.csv")
    assert list(gr["profiler_flops"]) == [123.0, 0.0]               # kept for the cross-check only
    assert gr["flops"].iloc[0] == 3 * 2 * 192 * 28 * 28 * 49        # the feature is analytic
    assert opdata.flops_cross_check(gr) == pytest.approx(gr["flops"].sum() / 123.0)
    write_pair(tmp_path / "prof", "p")
    store = opdata.OpGraphStore(profiles=opdata.load_profiles(tmp_path / "prof"), graph_dir=g)
    assert store.source("resnet18", 224) == "pi" and store.source("mbv2", 224) == "nuc"
    assert store.source("nothing", 224) is None
    for key in (("resnet18", 224), ("mbv2", 224)):
        ops = store.get(*key)
        assert list(ops.columns) == opdata.OP_COLUMNS
        assert "time_ms" not in ops.columns and (ops["op_class"] != "dispatch").all()
        assert ops["flops"].iloc[0] == 3 * 2 * 192 * 28 * 28 * 49
    with pytest.raises(KeyError):
        store.get("nothing", 224)
    assert store.has("mbv2", 224) and not store.has("mbv2", 320)


def test_store_keys_on_quant_and_picks_latest_profile(tmp_path):
    """8a review fix: an int8 profile is not served for an fp32 lookup; of several profiles of one key the latest started_utc wins
    (not the lexicographic profile_id, not the iteration order)."""
    two_ops = OPS_CSV.splitlines()
    write_pair(tmp_path, "aa_old", mhz=2400, started_utc="2026-12-01T10:00:00+00:00")
    write_pair(tmp_path, "zz_new", mhz=1500, started_utc="2026-12-05T10:00:00+00:00")
    write_pair(tmp_path, "q8", quant="int8", imgsz=320)
    (tmp_path / "zz_new_ops.csv").write_text("\n".join(two_ops[:2]) + "\n")        # the latest profile has one op only
    store = opdata.OpGraphStore(profiles=opdata.load_profiles(tmp_path))
    assert len(store.get("resnet18", 224)) == 1                                       # zz_new, though aa_old sorts after it
    assert store.has("resnet18", 320, "int8") and not store.has("resnet18", 320)      # default quant is fp32
    assert store.source("resnet18", 320, "int8") == "pi" and store.source("resnet18", 320) is None
    with pytest.raises(KeyError):
        store.get("resnet18", 320)


# ---- Task 8c: refined op classes (M6OpSum `refine`) and the GEMM reduction length (`out_term`) ----------------------------
def _frame(rows):
    return pd.DataFrame(rows, columns=["name", "input_shapes", "op_class", "calls", "flops", "bytes"])


@pytest.mark.parametrize("name,cls,new", [
    ("aten::view", "memory", "memory_view"), ("aten::permute", "memory", "memory_view"), ("aten::transpose", "memory", "memory_view"),
    ("aten::select", "memory", "memory_view"), ("aten::slice", "memory", "memory_view"), ("aten::unsqueeze", "memory", "memory_view"),
    ("aten::flatten", "memory", "memory_view"), ("aten::chunk", "memory", "memory_view"), ("aten::dropout", "memory", "memory_view"),
    ("aten::split_with_sizes", "memory", "memory_view"), ("aten::lift_fresh", "memory", "memory_view"),
    ("aten::contiguous", "memory", "memory_copy"), ("aten::reshape", "memory", "memory_copy"), ("aten::copy_", "memory", "memory_copy"),
    ("aten::index", "memory", "memory_copy"), ("aten::roll", "memory", "memory_copy"), ("aten::pad", "memory", "memory_copy"),
    ("aten::fill_", "memory", "memory_copy"), ("aten::cat", "memory", "memory_cat"), ("aten::stack", "memory", "memory_cat"),
    ("aten::max_pool2d", "pool", "pool_window"), ("aten::avg_pool2d", "pool", "pool_window"),
    ("aten::adaptive_avg_pool2d", "pool", "pool_global"), ("aten::adaptive_max_pool2d", "pool", "pool_global"),
    ("aten::_native_multi_head_attention", "attention", "matmul"), ("aten::scaled_dot_product_attention", "attention", "matmul"),
    ("aten::conv2d", "conv_kxk", "conv_kxk"), ("aten::silu_", "act", "act"), ("aten::add", "elementwise", "elementwise"),
])
def test_refined_class_by_name(name, cls, new):
    assert opdata.refined_class(name, cls, 1.0, 1.0) == new


def test_refined_class_featureless_flop_op_is_opaque():
    """A flop-class op whose shapes were unrecoverable (einsum with a TensorList input: 0 flops, 0 bytes) gets its own class, so
    the per-call cost it needs is not charged to every linear call."""
    assert opdata.refined_class("aten::einsum", "matmul", 0.0, 0.0) == "matmul_opaque"
    assert opdata.refined_class("aten::einsum", "matmul", 0.0, 8.0) == "matmul"          # bytes known: an ordinary matmul row
    assert opdata.refined_class("aten::linear", "matmul", 10.0, 8.0) == "matmul"
    assert opdata.refined_class("aten::conv2d", "conv_dw", 0.0, 0.0) == "conv_dw_opaque"


def test_refine_ops_imputes_cat_bytes_from_the_frames_act_ops_and_leaves_the_input_alone():
    f = _frame([("aten::silu_", "", "act", 2.0, 0.0, 800.0), ("aten::relu", "", "act", 2.0, 0.0, 400.0),   # 300 bytes per call
                ("aten::cat", "[[], []]", "memory", 3.0, 0.0, 0.0), ("aten::view", "", "memory", 1.0, 0.0, 50.0),
                ("aten::conv2d", "", "conv_kxk", 1.0, 99.0, 9000.0)])
    before = f.copy(deep=True)
    r = opdata.refine_ops(f)
    pd.testing.assert_frame_equal(f, before)                                      # a copy is returned
    assert list(r["op_class"]) == ["act", "act", "memory_cat", "memory_view", "conv_kxk"]
    assert r["bytes"].tolist() == [800.0, 400.0, 3 * 300.0, 50.0, 9000.0]         # cat: calls x mean act bytes per call
    assert list(r.columns) == list(f.columns) and r.index.equals(f.index)


def test_refine_ops_cat_fallbacks():
    no_act = _frame([("aten::cat", "", "memory", 2.0, 0.0, 0.0), ("aten::conv2d", "", "conv_kxk", 4.0, 1.0, 1000.0),
                     ("aten::add", "", "elementwise", 1.0, 0.0, 500.0)])
    assert opdata.refine_ops(no_act)["bytes"].iloc[0] == 2 * 1500.0 / 5.0          # no act op: mean over every op with bytes
    nothing = _frame([("aten::cat", "", "memory", 2.0, 0.0, 0.0)])
    assert opdata.refine_ops(nothing)["bytes"].iloc[0] == 0.0                     # nothing to impute from: stays 0
    known = _frame([("aten::cat", "", "memory", 2.0, 0.0, 64.0), ("aten::relu", "", "act", 1.0, 0.0, 10.0)])
    assert opdata.refine_ops(known)["bytes"].iloc[0] == 64.0                      # known bytes are kept


def test_gemm_k_from_the_shapes():
    assert opdata.gemm_k("aten::conv2d", "[[1, 64, 56, 56], [128, 64, 3, 3], [128], [], [], [], []]") == 64 * 9
    assert opdata.gemm_k("aten::conv2d", DW) == 49                                  # depthwise: weight [C, 1, 7, 7]
    assert opdata.gemm_k("aten::conv2d", [[1, 8, 9, 9], [8, 4, 3, 3]]) == 36       # grouped: C_in / groups = weight[1]
    assert opdata.gemm_k("aten::linear", "[[1, 50, 64], [32, 64], [32]]") == 64
    assert opdata.gemm_k("aten::addmm", "[[32], [50, 64], [64, 32]]") == 64
    assert opdata.gemm_k("aten::matmul", "[[1, 2, 400, 32], [1, 2, 32, 400]]") == 32
    assert opdata.gemm_k("aten::bmm", "[[3, 5, 6], [3, 6, 7]]") == 6
    assert opdata.gemm_k("aten::_native_multi_head_attention", "[[1, 50, 1024], [1, 50, 1024], [1, 50, 1024]]") == 1024
    assert opdata.gemm_k("aten::scaled_dot_product_attention", "[[1, 8, 49, 32], [1, 8, 49, 32], [1, 8, 49, 32]]") == 32
    for name, s in (("aten::einsum", "[[], [], []]"), ("aten::conv2d", ""), ("aten::relu", "[[1, 4]]"), ("aten::linear", "[[1, 4]]")):
        assert opdata.gemm_k(name, s) == 0                                          # unknown: 0 (the caller books no output term)
    # output elements = flops / (2K): a conv's N x C_out x H_out x W_out
    s = "[[1, 64, 56, 56], [128, 64, 3, 3], [128], [], [], [], []]"
    f, _, _ = opdata.op_features("aten::conv2d", s, F32, "[null, null, null, [2, 2], [1, 1], [1, 1], 1]", 1.0)
    assert f / (2 * opdata.gemm_k("aten::conv2d", s)) == 128 * 28 * 28


PARITY_OPS = [   # name, input_shapes, input_dtypes, concrete_inputs, calls
    ("aten::conv2d", DW, F32, "[null, null, null, [1, 1], [3, 3], [1, 1], 192]", 3.0),
    ("aten::conv2d", "[[1, 16, 20, 20], [32, 16, 3, 3], [32], [], [], [], []]", F32, "[null, null, null, [1, 1], [1, 1], [1, 1], 1]", 2.0),
    ("aten::silu_", "[[1, 32, 20, 20]]", '["float"]', "[null]", 4.0),
    ("aten::cat", "[[], []]", '["TensorList", "Scalar"]', "[null, 1]", 2.0),
    ("aten::view", "[[1, 32, 20, 20], []]", '["float", "ScalarList"]', "[null, [1, 32, 400]]", 1.0),
    ("aten::max_pool2d", "[[1, 32, 20, 20], [], [], [], [], []]", '["float","ScalarList","ScalarList","ScalarList","ScalarList","Scalar"]',
     "[null, [5, 5], [1, 1], [2, 2], [1, 1], false]", 3.0),
    ("aten::adaptive_avg_pool2d", "[[1, 32, 20, 20], []]", '["float", "ScalarList"]', "[null, [1, 1]]", 1.0),
    ("aten::linear", "[[1, 1280], [1000, 1280], [1000]]", '["float", "float", "float"]', "[null, null, null]", 1.0),
    ("aten::einsum", "[[], [], []]", '["Scalar", "TensorList", "Scalar"]', "[null, null, null]", 2.0),
]


def test_pi_and_nuc_frames_of_the_same_ops_prepare_identically(tmp_path):
    """Ruling 21 parity through M6OpSum._prepare: a Pi profile (load_profiles frame) and a NUC graph (store.get) of identical ops
    give identical refined classes, AI bins, bytes (cat imputation included) and output elements."""
    import mode_a_models as mm
    from test_mode_a_models import synth_profiles
    q = lambda s: '"' + s.replace('"', '""') + '"'                                   # noqa: E731
    rows = [f"{n},{q(s)},{q(d)},{q(c)},{k},1.0,1.0" for n, s, d, c, k in PARITY_OPS]
    head = "name,input_shapes,input_dtypes,concrete_inputs,calls_per_frame,cpu_time_ms_per_frame,self_cpu_time_ms_per_frame"
    write_pair(tmp_path / "pi", "p")
    (tmp_path / "pi" / "p_ops.csv").write_text("\n".join([head] + rows) + "\n")
    (tmp_path / "nuc").mkdir()
    (tmp_path / "nuc" / "resnet18_224.csv").write_text(
        "\n".join([head + ",flops_per_frame,bytes_in_per_frame,bytes_out_per_frame"] + [r + ",0.0,0.0," for r in rows]) + "\n")
    prof = opdata.load_profiles(tmp_path / "pi")
    pi = prof[prof["op_class"] != "dispatch"]                                       # what M6OpSum.fit prepares, per profile
    nuc = opdata.OpGraphStore(graph_dir=tmp_path / "nuc").get("resnet18", 224)
    m = mm.M6OpSum().fit(synth_profiles(), "latency_ms", {"refine": True, "ai_split": 32.0, "out_term": True})
    cols = ["name", "input_shapes", "op_class", "calls", "flops", "bytes", "out"]
    a = m._prepare(pi)[cols].sort_values(["name", "input_shapes"]).reset_index(drop=True)
    b = m._prepare(nuc)[cols].sort_values(["name", "input_shapes"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)
    assert {"memory_cat", "memory_view", "pool_window", "pool_global", "matmul_opaque", "act"} <= set(a["op_class"])
    assert (a.loc[a["name"] == "aten::cat", "bytes"] > 0).all() and (a.loc[a["name"] == "aten::conv2d", "out"] > 0).all()
