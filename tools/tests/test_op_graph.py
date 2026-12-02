"""tools/op_graph.py: the Pi op-CSV schema from one profiled frame on the NUC, plus flops and bytes."""
import csv
import json

import op_graph as og

SHARED = ["name", "input_shapes", "input_dtypes", "concrete_inputs", "calls_per_frame", "cpu_time_ms_per_frame",
          "self_cpu_time_ms_per_frame"]


def _rows(tmp_path):
    assert og.main(["--out-dir", str(tmp_path), "tv:resnet18:32"]) == 0
    return list(csv.DictReader(open(tmp_path / "resnet18_32.csv", newline="")))


def test_dtype_bytes_and_shape_parser():
    assert og.tensor_bytes([1, 3, 4, 4], "float") == 192
    assert og.tensor_bytes([2, 3], "c10::Half") == 12 and og.tensor_bytes([5], "long int") == 40
    assert og.tensor_bytes([5], "bool") == 5 and og.tensor_bytes([2], "c10::BFloat16") == 4
    assert og.tensor_bytes([4], "c10::qint8") == 4 and og.tensor_bytes([4], "double") == 32
    assert og.tensor_bytes([], "float") == 4                       # 0-dim tensor: one element
    assert og.tensor_bytes([], "Scalar") == og.tensor_bytes([], "ScalarList") == og.tensor_bytes([], "") == 0
    assert og.tensor_bytes([], "TensorList") == 0
    assert og.bytes_in(json.dumps([[2, 3], [], []]), json.dumps(["float", "Scalar", ""])) == 24
    assert og.bytes_in("", "") == 0


def test_resnet18_rows_are_top_level_with_flops_and_bytes(tmp_path):
    rows = _rows(tmp_path)
    assert list(rows[0]) == SHARED + ["flops_per_frame", "bytes_in_per_frame", "bytes_out_per_frame"]
    names = {r["name"] for r in rows}
    assert "aten::conv2d" in names and not names & {"aten::convolution", "aten::_convolution", "aten::addmm"}
    convs = [r for r in rows if r["name"] == "aten::conv2d"]
    assert all(float(r["flops_per_frame"]) > 0 for r in convs)
    assert float(next(r for r in rows if r["name"] == "aten::linear")["flops_per_frame"]) > 0   # from the addmm child


def test_conv_bytes_by_hand(tmp_path):
    c = next(r for r in _rows(tmp_path) if r["name"] == "aten::conv2d" and json.loads(r["input_shapes"])[0] == [1, 3, 32, 32])
    # input 1x3x32x32 + weight 64x3x7x7 floats (resnet18 stem, no bias); stride/pad/dilation lists are not tensors
    assert json.loads(c["input_shapes"])[:2] == [[1, 3, 32, 32], [64, 3, 7, 7]]
    assert float(c["bytes_in_per_frame"]) == 4 * (3 * 32 * 32 + 64 * 3 * 7 * 7)
    assert c["bytes_out_per_frame"] == ""                          # the profiler does not report outputs


def test_output_file_name_uses_the_keys_rule(tmp_path):
    assert og.main(["--out-dir", str(tmp_path), "tv:alexnet:64"]) == 0
    assert (tmp_path / "alexnet_64.csv").is_file()


def test_unknown_dtype_counts_zero_and_is_collected():
    unknown = set()
    assert og.tensor_bytes([2, 3], "c10::Float8", unknown) == 0 and unknown == {"c10::Float8"}
    assert og.bytes_in(json.dumps([[2, 3], [4]]), json.dumps(["c10::Float8", "float"]), unknown) == 16


def test_unknown_dtype_warns_once_per_op_and_dtype(monkeypatch, capsys):
    import types
    ev = lambda: types.SimpleNamespace(name="aten::foo", cpu_parent=None, input_shapes=[[2]], input_dtypes=["weird"],
                                       concrete_inputs=[None], cpu_time_total=1.0, self_cpu_time_total=1.0, flops=0)
    unknown = set()
    rows = og.finish_rows(og.timing.aggregate_ops([ev(), ev()], 1, with_flops=True), "tv:x:1", unknown)
    err = capsys.readouterr().err
    assert rows[0]["bytes_in_per_frame"] == 0 and err.count("weird") == 1
    assert "tv:x:1" in err and "aten::foo" in err and unknown == {"weird"}


def test_a_failing_spec_does_not_stop_the_next_and_exits_1(tmp_path, capsys):
    assert og.main(["--out-dir", str(tmp_path), "tv:no_such_model_xyz:32", "tv:resnet18:32"]) == 1
    assert (tmp_path / "resnet18_32.csv").is_file()
    assert "tv:no_such_model_xyz:32" in capsys.readouterr().err
