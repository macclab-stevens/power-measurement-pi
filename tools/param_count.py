"""Whole-model parameter count (sum of p.numel() over module.parameters()) per (model, imgsz), on the NUC (R7, Ruling 55).

The layer table sums params over leaf modules, so parameters held outside leaf modules are missing from it:
nn.MultiheadAttention's in_proj / out_proj weights (torchvision ViT: 58 M against 86.6 M), class tokens, position
embeddings, relative-position tables. `params_total` counts every parameter of the FP32 module run.py measures, before
any quantization. The module comes from `flop_count.build` (the same `src/tasks.py` loader as flop_count.py and
static_features.py; nothing is duplicated), at the same imgsz, so a ViT's position embedding has the measured size.

  cd tools && .venv/bin/python param_count.py --out ../analytics/static_params_r7.csv yolo11n:640 tv:resnet18:224 ...
Specs are flop_count's `<name>:<imgsz>`. The output is keyed by the analytics base-model name (flop_count.KEYS); an
existing --out file is merged into, as flop_count.py does.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import flop_count


def count(spec: str) -> dict:
    key, imgsz, mod, _ = flop_count.build(spec)
    return {"base_model": key, "imgsz": imgsz, "params_total": sum(p.numel() for p in mod.parameters())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("specs", nargs="+")
    a = ap.parse_args(argv)
    out = Path(a.out)
    rows = {}
    if out.is_file():
        for r in csv.DictReader(open(out, newline="")):
            rows[(r["base_model"], int(r["imgsz"]))] = {"base_model": r["base_model"], "imgsz": int(r["imgsz"]),
                                                        "params_total": int(r["params_total"])}
    for s in a.specs:
        r = count(s)
        rows[(r["base_model"], r["imgsz"])] = r
        print(f"{s}: {r['params_total']:,} params", flush=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["base_model", "imgsz", "params_total"], lineterminator="\n")
        w.writeheader()
        w.writerows(rows.values())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
