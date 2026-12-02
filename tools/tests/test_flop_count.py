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
