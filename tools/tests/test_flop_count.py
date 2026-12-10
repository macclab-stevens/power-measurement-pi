"""tools/flop_count.py: a torchvision model without a KEYS entry keys by its own name, and --out merges into the file
(R7 Phase 0: a new model must not need a code edit, and a run must not drop the other models' rows)."""
import csv

import flop_count as fc


def _rows(path):
    return {(r["base_model"], int(r["imgsz"])): float(r["macs_total"]) for r in csv.DictReader(open(path, newline=""))}


def test_a_torchvision_model_without_a_short_name_keys_by_its_own_name():
    r = fc.count("tv:alexnet:64")
    assert r["base_model"] == "alexnet" and r["imgsz"] == 64 and r["macs_total"] > 0


def test_a_listed_model_still_takes_its_short_name():
    assert fc.count("tv:resnet18:32")["base_model"] == "resnet18"


def test_out_merges_new_rows_and_replaces_a_recounted_one(tmp_path):
    out = tmp_path / "static_flops.csv"
    out.write_text("base_model,imgsz,macs_total\nkeepme,224,123.0\nresnet18,32,1.0\n")
    assert fc.main(["--out", str(out), "tv:resnet18:32", "tv:alexnet:64"]) == 0
    got = _rows(out)
    assert got[("keepme", 224)] == 123.0                       # a model not recounted keeps its row
    assert got[("resnet18", 32)] > 1.0                         # a recounted model replaces its old row, once
    assert ("alexnet", 64) in got and len(got) == 3
    # existing rows keep their place, new ones are appended, LF endings as in analytics/static_flops.csv, so a merge changes
    # only what it recounts (the lockbox freezes record that file's sha256)
    assert [r["base_model"] for r in csv.DictReader(open(out, newline=""))] == ["keepme", "resnet18", "alexnet"]
    assert out.read_text().splitlines()[1] == "keepme,224,123.0" and b"\r" not in out.read_bytes()


# R7 Phase 7 Task 2: lockbox-6 short names. OLD is the dict at the plan commit 2852555; every entry must survive.
OLD_KEYS = {"mobilenet_v3_small": "mbv3", "efficientnet_b0": "effb0", "resnet18": "resnet18", "swin_t": "swint",
            "vit_b_16": "vitb16", "convnext_tiny": "convnextt", "maxvit_t": "maxvitt", "resnet34": "resnet34",
            "mobilenet_v3_large": "mbv3l", "efficientnet_b1": "effb1", "swin_s": "swins", "mobilenet_v2": "mbv2",
            "shufflenet_v2_x1_0": "shufv2", "resnet50": "resnet50", "efficientnet_b2": "effb2", "vit_b_32": "vitb32",
            "convnext_small": "convnexts", "shufflenet_v2_x0_5": "shufv2x05", "regnet_x_400mf": "regnetx400",
            "mnasnet1_0": "mnasnet10", "shufflenet_v2_x1_5": "shufv2x15", "regnet_y_800mf": "regnety800",
            "vit_l_32": "vitl32", "densenet121": "densenet121", "googlenet": "googlenet",
            "squeezenet1_1": "squeezenet11", "mnasnet0_5": "mnasnet05", "squeezenet1_0": "squeezenet10",
            "resnext50_32x4d": "resnext50", "efficientnet_v2_s": "effv2s", "swin_v2_t": "swinv2t"}
NEW_KEYS = {"resnet101": "resnet101", "regnet_y_1_6gf": "regnety16", "efficientnet_b3": "effb3",
            "wide_resnet50_2": "wresnet50", "resnext101_32x8d": "resnext101", "resnext101_64x4d": "resnext101x64",
            "shufflenet_v2_x2_0": "shufv2x20", "alexnet": "alexnet", "vgg16": "vgg16", "vgg11": "vgg11",
            "inception_v3": "inceptionv3", "swin_v2_s": "swinv2s", "swin_b": "swinb"}


def test_keys_keep_every_old_entry_and_map_every_lockbox6_name():
    assert all(fc.KEYS[k] == v for k, v in OLD_KEYS.items())
    assert all(fc.KEYS[k] == v for k, v in NEW_KEYS.items())
    assert len(fc.KEYS) >= len(OLD_KEYS) + len(NEW_KEYS)  # R8 adds 6 lockbox-7 entries (tested in test_flop_count_keys_r8.py)


def test_llm_holdout_configs_are_json_with_a_model_type():
    import json
    from pathlib import Path
    d = Path(__file__).resolve().parents[2] / "data" / "hf_configs"
    for stem in ("danube3-500m", "llama-160m", "qwen3-0.6b", "gemma-3-1b"):
        assert "model_type" in json.loads((d / f"{stem}.json").read_text())
