"""Parameters read by one inference forward pass, per (model, imgsz), on the NUC (R7, Rulings 55, 55b, 55c).

The layer table sums params over leaf modules, so parameters held outside leaf modules are missing from it:
nn.MultiheadAttention's in_proj / out_proj weights (torchvision ViT: 58 M against 86.6 M), class tokens, position
embeddings, relative-position tables. Counting every parameter of the module would overcount branches eval never runs
(torchvision googlenet(weights=None) carries aux1 / aux2, 6.38 M parameters), and counting modules whose forward runs would
miss weights read functionally (Swin's qkv / proj, MHA's out_proj). `params_total` is therefore measured by reading: every
parameter of the FP32 module run.py measures (before any quantization) gets requires_grad, one eval forward runs on a zeros
(1, 3, imgsz, imgsz) input, the sum of every floating output tensor is back-propagated, and the numel of the parameters
whose .grad is not None is summed. The module is built by `flop_count.build` (the same src/tasks.py loader as flop_count.py
and static_features.py; nothing is duplicated). A forward or backward that raises fails the row loudly.

  cd tools && .venv/bin/python param_count.py --out ../analytics/static_params_r7.csv yolo11n:640 tv:resnet18:224 ...
Specs are flop_count's `<name>:<imgsz>`. The output is keyed by the analytics base-model name (flop_count.KEYS); an
existing --out file is merged into, as flop_count.py does.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch

import flop_count


def _float_tensors(o):
    """Every floating tensor in a (nested) tuple / list / dict output."""
    if isinstance(o, torch.Tensor):
        return [o] if o.is_floating_point() else []
    if isinstance(o, dict):
        o = list(o.values())
    if isinstance(o, (tuple, list)):
        return [t for v in o for t in _float_tensors(v)]
    return []


def read_params(mod, x) -> int:
    """numel of the parameters the eval forward on `x` reads (those that get a gradient from the summed floating outputs)."""
    mod.eval()
    params = list(mod.parameters())
    for p in params:
        p.requires_grad_(True)
        p.grad = None
    with torch.enable_grad():
        outs = _float_tensors(mod(x))
        if not outs:
            raise ValueError("param_count: the forward returned no floating tensor")
        sum(o.sum() for o in outs).backward()
    return sum(p.numel() for p in params if p.grad is not None)


def count(spec: str) -> dict:
    key, imgsz, mod, x = flop_count.build(spec)
    return {"base_model": key, "imgsz": imgsz, "params_total": read_params(mod, x)}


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
