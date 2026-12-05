"""Static model features: synthetic layer tables and the real Mode A cells."""
import math
from pathlib import Path

import pandas as pd
import pytest

import data
import static


def _row(path, cls, leaf, params, macs, bm, count):
    return {"path": path, "class": cls, "leaf": leaf, "params": params, "macs": macs,
            "bytes_moved": bm, "count": count}


def _lt():
    return pd.DataFrame([
        _row("0", "Conv", False, 100, None, 9999, 2),           # non-leaf container: ignored
        _row("0.conv", "Conv2d", True, 10, 1000, 4 * 10 + 500, 2),
        _row("0.bn", "BatchNorm2d", True, 4, 80, 4 * 4 + 100, 2),
        _row("0.act", "SiLU", True, 0, 50, 200, 2),
        _row("1.pool", "MaxPool2d", True, 0, 30, 90, 6),         # called 3x per frame
        _row("2.up", "Upsample", True, 0, None, 40, 2),          # NaN macs, class in "other"
        _row("3.fc", "Linear", "True", 20, 400, 4 * 20 + 60, 2), # leaf as a string
        _row("3.fc", "Linear", "True", 20, 800, 4 * 20 + 120, 2),  # 2nd signature, same path
    ])


def test_groups_cover_spec():
    assert static.GROUPS == ["conv", "linear", "norm", "act", "pool", "other"]
    assert static.CLASS_GROUPS["ConvTranspose2d"] == "conv"
    assert static.CLASS_GROUPS["GroupNorm"] == "norm"
    assert static.CLASS_GROUPS["Hardswish"] == "act"
    assert static.CLASS_GROUPS["AdaptiveAvgPool2d"] == "pool"
    assert "Upsample" not in static.CLASS_GROUPS


def test_multiplicity_nan_and_group_fractions():
    f = static.features_from_layer_table(_lt())
    # multiplicity: MaxPool counts 6 vs min 2 -> x3
    assert f["macs"] == 1000 + 80 + 50 + 30 * 3 + 0 + 400 + 800
    assert f["params"] == 10 + 4 + 20          # unique leaf paths, 3.fc once
    assert f["weight_bytes"] == 4 * 34
    # act_bytes: bytes_moved - 4*params_row, x mult
    assert f["act_bytes"] == 500 + 100 + 200 + 90 * 3 + 40 + 60 + 120
    assert f["depth"] == 2
    assert f["n_leaf"] == 6
    assert (f["n_conv"], f["n_norm"], f["n_act"], f["n_pool"], f["n_linear"], f["n_other"]) \
        == (1, 1, 1, 1, 1, 1)
    assert f["frac_macs_conv"] == pytest.approx(1000 / f["macs"])
    assert f["frac_macs_linear"] == pytest.approx(1200 / f["macs"])
    assert f["frac_macs_other"] == 0.0
    assert sum(f[f"frac_macs_{g}"] for g in static.GROUPS) == pytest.approx(1.0)


def test_batch_divides_macs_and_act_bytes_only():
    f1 = static.features_from_layer_table(_lt())
    f2 = static.features_from_layer_table(_lt(), batch=2)
    assert f2["macs"] == f1["macs"] / 2
    assert f2["act_bytes"] == f1["act_bytes"] / 2
    assert f2["params"] == f1["params"]
    assert f2["frac_macs_conv"] == pytest.approx(f1["frac_macs_conv"])


def test_act_bytes_clipped_at_zero():
    lt = pd.DataFrame([_row("a", "Conv2d", True, 100, 10, 50, 1)])   # bytes < 4*params
    assert static.features_from_layer_table(lt)["act_bytes"] == 0


def test_leaf_false_string_is_not_leaf():
    lt = pd.DataFrame([_row("a", "Conv", "False", 5, None, 10, 1),
                       _row("a.b", "Conv2d", "True", 5, 7, 30, 1)])
    f = static.features_from_layer_table(lt)
    assert f["n_leaf"] == 1 and f["macs"] == 7


def _fake_layer_table(scale=1.0):
    return _lt().assign(macs=lambda d: d["macs"] * scale)


def _cat(rows):
    return pd.DataFrame(rows)


def _write(tmp_path, cid, scale=1.0):
    d = tmp_path / cid
    d.mkdir()
    _fake_layer_table(scale).to_csv(d / "layer_table.csv", index=False)
    return str(d)


def _crow(cid, path, model="yolo11n", imgsz=640, **kw):
    r = {"cell_id": cid, "path": path, "base_model": model, "imgsz": imgsz, "batch": 1,
         "precision": "fp32", "mode_a_eligible": True}
    r.update(kw)
    return r


def test_static_table_selection_and_first_by_cell_id(tmp_path):
    cat = _cat([
        _crow("b", _write(tmp_path, "b", 1.0005)),
        _crow("a", _write(tmp_path, "a")),
        _crow("c8", _write(tmp_path, "c8", 5.0), precision="int8"),       # ignored
        _crow("cb", _write(tmp_path, "cb", 5.0), batch=2),                # ignored
        _crow("ce", _write(tmp_path, "ce", 5.0), mode_a_eligible=False),  # ignored
        _crow("m", _write(tmp_path, "m"), model="effb0", imgsz=224),
    ])
    st = static.static_table(cat)
    assert list(st.index) == [("effb0", 224), ("yolo11n", 640)]
    assert st.index.names == ["base_model", "imgsz"]
    assert st.loc[("yolo11n", 640), "macs"] == 1000 + 80 + 50 + 90 + 400 + 800
    assert st.loc[("yolo11n", 640), "cell_id"] == "a"


def test_static_table_disagreement_raises(tmp_path):
    cat = _cat([_crow("a", _write(tmp_path, "a")), _crow("b", _write(tmp_path, "b", 1.5))])
    with pytest.raises(ValueError, match="disagree"):
        static.static_table(cat)


def test_static_table_skips_cells_without_layer_table(tmp_path):
    d = tmp_path / "x"
    d.mkdir()
    cat = _cat([_crow("x", str(d)), _crow("a", _write(tmp_path, "a"))])
    assert list(static.static_table(cat)["cell_id"]) == ["a"]


def test_model_descriptor_prefers_640(tmp_path):
    cat = _cat([_crow("a", _write(tmp_path, "a"), imgsz=320),
                _crow("b", _write(tmp_path, "b", 2.0), imgsz=640),
                _crow("c", _write(tmp_path, "c"), model="effb0", imgsz=224)])
    md = static.model_descriptor(static.static_table(cat))
    assert list(md.index) == ["effb0", "yolo11n"]
    assert md.index.name == "base_model"
    st = static.static_table(cat)
    assert md.loc["yolo11n", "log_macs_per_px"] == pytest.approx(
        math.log(st.loc[("yolo11n", 640), "macs"] / 640 ** 2))
    assert md.loc["effb0", "log_macs_per_px"] == pytest.approx(
        math.log(st.loc[("effb0", 224), "macs"] / 224 ** 2))
    assert md.loc["yolo11n", "log_params"] == pytest.approx(math.log(34))
    assert {"depth", *[f"frac_macs_{g}" for g in static.GROUPS]} <= set(md.columns)


def test_real_static_table_covers_mode_a(real_data):
    cat = data.catalogue(real_data)
    st = static.static_table(cat)
    want = [(m, s) for m in ("yolo11n", "yolo11s", "yolo11m") for s in (320, 480, 640, 960)]
    want += [(m, 640) for m in ("yolov8n", "yolov8s", "yolov8m")]
    want += [(m, 224) for m in ("effb0", "mbv3", "resnet18")]
    missing = [w for w in want if w not in st.index]
    assert not missing
    assert 2.5e9 < st.loc[("yolo11n", 640), "macs"] < 4.5e9
    md = static.model_descriptor(st)
    assert set(data.VISION_MODELS[:9]) <= set(md.index)      # the v1/v2 models; v3 ones appear once v3 is present


def test_n_module_calls_counts_containers_and_leaves_with_multiplicity():
    # counts per row: container 2 (x1), conv 2, bn 2, act 2, pool 6 (x3), up 2, fc 2, fc 2  -> 1+1+1+1+3+1+1+1
    f = static.features_from_layer_table(_lt())
    assert f["n_module_calls"] == 10
    assert static.features_from_layer_table(_lt(), batch=2)["n_module_calls"] == 5


def test_n_module_calls_unit_is_the_smallest_positive_leaf_count():
    lt = pd.DataFrame([_row("0", "Seq", False, 0, None, 0, 8),         # container: 2 calls a frame
                       _row("0.a", "Conv2d", True, 1, 5, 10, 4),         # leaf unit = 4 (smallest positive leaf count)
                       _row("0.b", "ReLU", True, 0, 1, 10, 8),
                       _row("0.c", "ReLU", True, 0, 1, 10, 0)])         # never called: not counted
    assert static.n_module_calls(lt) == 2 + 1 + 2 + 0
    assert static.n_module_calls(lt.iloc[0:0]) == 0.0


def test_n_module_calls_reads_the_lockbox_static_csv_through_the_same_path():
    import pathlib
    p = pathlib.Path(static.__file__).parent / "lockbox_static" / "mbv3_224.csv"
    f = static.features_from_layer_table(pd.read_csv(p))
    assert f["n_module_calls"] == 208      # 208 hooked modules, each called once per image


def test_static_layer_tables_reads_model_imgsz_csvs(tmp_path):
    import pandas as pd
    pd.DataFrame({"path": ["a"], "leaf": [True], "params": [1], "macs": [2], "bytes_moved": [8], "class": ["Conv2d"],
                  "count": [1]}).to_csv(tmp_path / "swint_224.csv", index=False)
    out = static.static_layer_tables(tmp_path)
    assert list(out) == [("swint", 224)]
    assert static.static_layer_tables(tmp_path / "missing") == {}


# ------------------------------------------------------------------ R7: whole-model MACs from two files, the int8 share on them

def test_quantized_mac_share_on_whole_model_macs():
    f = {"frac_macs_conv": 0.0, "frac_macs_linear": 0.99, "macs": 1.13e10}
    assert static.quantized_mac_share(f, "int8-dynamic", 1.76e10) == pytest.approx(0.99 * 1.13e10 / 1.76e10)
    g = {"frac_macs_conv": 0.7, "frac_macs_linear": 0.2, "macs": 8e9}
    assert static.quantized_mac_share(g, "int8-static", 1e10) == pytest.approx(0.9 * 0.8)
    assert static.quantized_mac_share(g, "int8-static", 4e9) == 1.0                  # clipped at 1
    assert static.quantized_mac_share(g, "fp32", 1e10) == 0.0 and static.quantized_mac_share(g, "fp16", 1e10) == 0.0
    assert static.quantized_mac_share(g, "int8-static") == pytest.approx(0.9)        # no macs_total: unchanged
    for bad in (float("nan"), float("inf"), 0.0, "x"):
        with pytest.raises(ValueError, match="macs_total"):
            static.quantized_mac_share(g, "int8-static", bad)


def _flops_st():
    return pd.DataFrame({"macs": [1e9, 2e9]}, index=pd.MultiIndex.from_tuples([("a", 224), ("b", 288)],
                                                                              names=["base_model", "imgsz"]))


def test_add_flops_merges_extra_paths_and_rejects_a_duplicate_key(tmp_path):
    p1, p2, p3 = tmp_path / "one.csv", tmp_path / "two.csv", tmp_path / "dup.csv"
    p1.write_text("base_model,imgsz,macs_total\na,224,3e9\n")
    p2.write_text("base_model,imgsz,macs_total\nb,288,5e9\n")
    p3.write_text("base_model,imgsz,macs_total\na,224,4e9\n")
    out = static.add_flops(_flops_st(), p1, extra_paths=(p2,))
    assert out["macs_total"].tolist() == [3e9, 5e9] and out["macs_attn"].tolist() == [2e9, 3e9]
    with pytest.raises(ValueError, match="both"):
        static.add_flops(_flops_st(), p1, extra_paths=(p2, p3))
    with pytest.raises(ValueError, match="no whole-model"):
        static.add_flops(_flops_st(), p1)                    # b missing from the base file alone


def test_default_loader_ignores_the_r7_flops_file(tmp_path, monkeypatch):
    base = pd.read_csv(static.FLOPS_CSV)
    k = base.iloc[0]
    st = pd.DataFrame({"macs": [1e9]}, index=pd.MultiIndex.from_tuples([(k["base_model"], int(k["imgsz"]))],
                                                                       names=["base_model", "imgsz"]))
    before = static.add_flops(st)
    bad = tmp_path / "r7.csv"
    bad.write_text(f"base_model,imgsz,macs_total\n{k['base_model']},{int(k['imgsz'])},1\n")
    monkeypatch.setattr(static, "FLOPS_R7_CSV", bad)
    pd.testing.assert_frame_equal(static.add_flops(st), before)
    assert before["macs_total"].iloc[0] == k["macs_total"]


def test_static_flops_csv_is_the_frozen_one():
    import json
    import runlog
    frozen = json.loads((Path(__file__).resolve().parents[1] / "reports" / "r6" / "lockbox5_frozen.json").read_text())
    assert runlog.file_hash(static.FLOPS_CSV) == frozen["static_flops_sha256"]


def test_r7_static_files_and_ratios():
    here = Path(static.__file__).parent
    for n in ("vitb16_288", "vitb16_384", "swint_288"):
        assert (here / "v7_static" / f"{n}.csv").is_file()
    r7f = pd.read_csv(static.FLOPS_R7_CSV).set_index(["base_model", "imgsz"])["macs_total"]
    base = pd.read_csv(static.FLOPS_CSV).set_index(["base_model", "imgsz"])["macs_total"]
    assert set(r7f.index) == {("vitb16", 288), ("vitb16", 384), ("swint", 288)} and not set(r7f.index) & set(base.index)
    for (m, s), lo, hi, ref in [(("vitb16", 288), 1.5, 2.0, ("vitb16", 224)), (("vitb16", 384), 2.8, 3.8, ("vitb16", 224)),
                                (("swint", 288), 1.5, 2.0, ("swint", 224))]:
        assert lo < r7f[(m, s)] / base[ref] < hi
        lt = static.features_from_layer_table(pd.read_csv(here / "v7_static" / f"{m}_{s}.csv"))
        assert r7f[(m, s)] > lt["macs"]


def test_real_r6_static_features_are_unchanged_by_r7(real_data):
    import r6
    st = r6.static_features(data.catalogue())
    for k in [("vitb16", 288), ("vitb16", 384), ("swint", 288)]:
        assert k not in st.index
    base = pd.read_csv(static.FLOPS_CSV).set_index(["base_model", "imgsz"])["macs_total"]
    assert all(st.loc[k, "macs_total"] == base[k] for k in st.index)


def test_add_params_total_replaces_params_and_weight_bytes_and_raises_when_missing(tmp_path):
    st = pd.DataFrame({"params": [10.0, 20.0], "weight_bytes": [40.0, 80.0]},
                      index=pd.MultiIndex.from_tuples([("a", 224), ("b", 288)], names=["base_model", "imgsz"]))
    p = tmp_path / "p.csv"
    p.write_text("base_model,imgsz,params_total\na,224,15\nb,288,30\n")
    out = static.add_params_total(st, p)
    assert out["params"].tolist() == [15, 30] and out["weight_bytes"].tolist() == [60, 120]
    assert out["params_layer"].tolist() == [10, 20] and out["params_total"].tolist() == [15, 30]
    assert st["params"].tolist() == [10, 20]                               # the input is not modified
    p.write_text("base_model,imgsz,params_total\na,224,15\n")
    with pytest.raises(ValueError, match="no whole-model parameter count"):
        static.add_params_total(st, p)


def test_add_params_total_reads_extra_paths_and_rejects_a_key_in_two_files(tmp_path):
    st = pd.DataFrame({"params": [10.0, 20.0], "weight_bytes": [40.0, 80.0]},
                      index=pd.MultiIndex.from_tuples([("a", 224), ("b", 288)], names=["base_model", "imgsz"]))
    p1, p2, p3 = tmp_path / "p1.csv", tmp_path / "p2.csv", tmp_path / "p3.csv"
    p1.write_text("base_model,imgsz,params_total\na,224,15\n")
    p2.write_text("base_model,imgsz,params_total\nb,288,30\n")
    p3.write_text("base_model,imgsz,params_total\na,224,16\n")
    out = static.add_params_total(st, p1, extra_paths=(p2,))
    assert out["params"].tolist() == [15, 30] and out["weight_bytes"].tolist() == [60, 120]
    with pytest.raises(ValueError, match="in both"):
        static.add_params_total(st, p1, extra_paths=(p2, p3))
    with pytest.raises(ValueError, match="no whole-model parameter count"):
        static.add_params_total(st, p1)                                  # the default (no extras) is unchanged


def test_static_table_params_extra_is_passed_to_add_params_total(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(static, "add_params_total", lambda st, path=None, extra_paths=(): seen.update(extra=tuple(extra_paths)) or st)
    cat = pd.DataFrame(columns=["cell_id", "mode_a_eligible", "precision", "batch", "source"])
    monkeypatch.setattr(data, "training_cells", lambda c: c)
    monkeypatch.setattr(static, "add_flops", lambda s, **k: s)
    lt = pd.DataFrame({"path": ["m"], "class": ["Linear"], "leaf": [True], "count": [1], "macs": [4], "params": [4], "bytes_moved": [32]})
    static.static_table(cat, {("a", 224): lt}, params_basis="total", params_extra=("x.csv",))
    assert seen["extra"] == ("x.csv",)


def test_real_r6_static_features_have_layer_params(real_data):
    import r6
    st = r6.static_features(data.catalogue())
    assert "params_total" not in st.columns and "params_layer" not in st.columns      # default basis: R6 unchanged


def test_real_params_file_covers_every_r7_config_and_vit_counts():
    pt = pd.read_csv(static.PARAMS_R7_CSV).set_index(["base_model", "imgsz"])["params_total"]
    t = pd.read_csv(Path(static.__file__).parent / "reports" / "r7" / "mode_a_configs_r7.csv")
    assert set(zip(t["base_model"], t["imgsz"])) <= set(pt.index)
    assert pt[("vitb16", 224)] == 86_567_656 and pt[("vitb16", 384)] > pt[("vitb16", 288)] > pt[("vitb16", 224)]


# Ruling 55 (whole-model count, fix 1) values; Ruling 55c (parameters the forward reads) moves googlenet only
FIX1_PARAMS = {
    ("convnexts", 224): 50223688, ("convnextt", 224): 28589128, ("convnextt", 320): 28589128,
    ("densenet121", 224): 7978856, ("effb0", 224): 5288548, ("effb0", 320): 5288548, ("effb1", 224): 7794184,
    ("effb2", 224): 9109994, ("maxvitt", 224): 30919624, ("mbv2", 224): 3504872, ("mbv3", 224): 2542856,
    ("mbv3", 320): 2542856, ("mbv3l", 224): 5483032, ("mnasnet10", 224): 4383312, ("regnetx400", 224): 5495976,
    ("regnety800", 224): 6432512, ("resnet18", 224): 11689512, ("resnet18", 320): 11689512, ("resnet34", 224): 21797672,
    ("resnet50", 224): 25557032, ("shufv2", 224): 2278604, ("shufv2x05", 224): 1366792, ("shufv2x15", 224): 3503624,
    ("squeezenet11", 224): 1235496, ("swins", 224): 49606258, ("swint", 224): 28288354, ("swint", 288): 28288354,
    ("vitb16", 224): 86567656, ("vitb16", 288): 86665960, ("vitb16", 384): 86859496, ("vitb32", 224): 88224232,
    ("vitl32", 224): 306535400, ("yolo11m", 320): 20114688, ("yolo11m", 480): 20114688, ("yolo11m", 640): 20114688,
    ("yolo11m", 960): 20114688, ("yolo11n", 320): 2624080, ("yolo11n", 480): 2624080, ("yolo11n", 640): 2624080,
    ("yolo11n", 960): 2624080, ("yolo11s", 320): 9458752, ("yolo11s", 480): 9458752, ("yolo11s", 640): 9458752,
    ("yolo11s", 960): 9458752, ("yolo12m", 640): 20201216, ("yolo12n", 320): 2603056, ("yolo12n", 640): 2603056,
    ("yolo12s", 640): 9285632, ("yolov8m", 640): 25902640, ("yolov8n", 320): 3157200, ("yolov8n", 480): 3157200,
    ("yolov8n", 640): 3157200, ("yolov8n", 960): 3157200, ("yolov8s", 640): 11166560,
}


def test_params_total_googlenet_vit_and_every_other_base_equal_fix_1():
    pt = pd.read_csv(static.PARAMS_R7_CSV).set_index(["base_model", "imgsz"])["params_total"]
    assert pt[("googlenet", 224)] == 6_624_904          # aux1 / aux2 (6,379,984) are never read in eval
    assert pt[("vitb16", 224)] == 86_567_656
    assert len(pt) == 55 and len(FIX1_PARAMS) == 54
    assert {k: int(v) for k, v in pt.items() if k[0] != "googlenet"} == FIX1_PARAMS
