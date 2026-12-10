#!/usr/bin/env python3
"""Check that the four calibrated int8 holdout-2 configurations (plan 2026-12-06-r8-implementation.md, Task 2) are disjoint from every
R8 training row: the R7 table, the frozen R7 table (lockbox 5), lockbox 6, Block 1a, and from the 20 fp32 holdout-2 vision configs.
Reads committed CSVs only (no data root). Key = (model, imgsz, cpu_mhz, quant)."""
import csv
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
A = REPO / "analytics" / "reports" / "r7"
E = REPO / "docs" / "review" / "r8-evidence"
INT8_HOLDOUT2 = [("I01", "shufv2x15", 224, 2400, "int8-static"), ("I02", "resnet50", 288, 2000, "int8-static"),
                 ("I03", "swins", 288, 2000, "int8-dynamic"), ("I04", "vitb32", 320, 2000, "int8-dynamic")]
QUANTS_STATIC = {"shufv2x15", "resnet50"}          # members of torchvision.models.quantization


def keys_of(path, model, imgsz, mhz, quant):
    return {(r[model], int(r[imgsz]), int(float(r[mhz])), r[quant]) for r in csv.DictReader(open(path))}


def main() -> int:
    train = keys_of(A / "mode_a_configs_r7.csv", "base_model", "imgsz", "cpu_mhz", "quant")
    train |= keys_of(A / "frozen" / "mode_a_configs_r7f.csv", "base_model", "imgsz", "cpu_mhz", "quant")
    train |= keys_of(A / "rerun" / "lockbox6_energy.csv", "model", "imgsz", "cpu_mhz", "quant")
    fill = {(r["model"], int(r["imgsz"]), int(r["cpu_mhz"]), {"fp32": "fp32", "int8-dynamic": "int8-dynamic"}[r["quant"]])
            for r in csv.DictReader(open(E / "rev1_block1a_fill.csv"))}
    h2 = {(r["model"], int(r["imgsz"]), int(r["cpu_mhz"]), r["quant"]) for r in csv.DictReader(open(E / "rev1_holdout2_vision.csv"))}
    bad = 0
    for uid, m, s, f, q in INT8_HOLDOUT2:
        k = (m, s, f, q)
        hit = [n for n, pool in (("R7/R7f/lockbox6", train), ("block1a", fill), ("holdout2 fp32", h2)) if k in pool]
        stat = "OK" if not hit else f"OVERLAP {hit}"
        bad += bool(hit)
        print(f"{uid} {m} {s} {f} {q}: {stat}")
    print("quantization-class models:", sorted(QUANTS_STATIC))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
