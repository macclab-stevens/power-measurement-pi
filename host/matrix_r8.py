#!/usr/bin/env python3
"""Pre-registered manifests of the R8 Block 1 training fill: 1a vision fill, 1b qwen3, 1c soak.

Purpose: TRAINING data for R8 models. Nothing here is a holdout.

Groups, each its own manifest (experiment.py run --manifest ...); rounds hold one repeat of every unit,
shuffled per round with random.Random(f"{seed}:{group}"):
  r8a     Block 1a vision fill, 24 configurations x 2 repeats = 48 cells (~2.0 h), family r8a,
          ids r8a_<short>[_int8d]_<imgsz>_t4_<mhz>_r<rr>
  r8lm    Block 1b qwen3 fill (qwen3-0.6b 5 + qwen3-0.25b 8) x 2 repeats = 26 cells (~1.5 h), family r8lm,
          ids r8lm_<stem>_<fp32|int8d>_s<seq>_<mhz>_r<rr>; fp32 at 2400 MHz is the hot class (serve=False)
  r8soak  Block 1c continuous 35-min fp32 soak at 2400 MHz (yolo11s 640, resnet50 224), 1 repeat = 2 cells (~1.3 h),
          family r8soak, ids r8soak_<short>_<imgsz>_t4_2400_r00

matrix_r8 only imports matrix_v5, matrix_v7 and matrix_v8 and never mutates their tables.

Usage (from host/):
  ../analytics/.venv/bin/python matrix_r8.py {r8a,r8lm,r8soak} --out manifests_r8/<group>.jsonl
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path
import json

import matrix_v5 as m5
import matrix_v7 as m7
import matrix_v8 as m8

SEED = 20261206
GROUPS = ("r8a", "r8lm", "r8soak")
REPEATS = {"r8a": 2, "r8lm": 2, "r8soak": 1}
FAMILY = {g: g for g in GROUPS}
SOAK_MIN = 35

# ---- Block 1d: peripheral fill (controller ruling 2026-12-07, before the freeze) ---------------------------------------
# mission4 M4B / M4V and G6 run camera fps 5 and radio tx 5 Mbit/s at 2000 MHz, M4C radio tx 5 at 1500 MHz; R7's peripheral
# table has camera at 1500 / 2400 and radio at 2400 only, and `mission.compose` matches the clock exactly. Same single-phase
# 60 s profiles as R7 (host/missions/r7p_*.json); camera cells Wi-Fi off, radio cells --allow-wifi; source / family r8p.
# r8p-idle (second part): radio idle (associated) at 2000 / 1500 MHz, which the P7-5 Wi-Fi association delta of those missions needs.
PERIPHERAL_GROUPS = ("r8p", "r8p-radio", "r8p-idle")
R8P_UNITS = {"r8p": [("r7p_camera_fps5", "camera", 2000)],
             "r8p-radio": [("r7p_radio_tx5", "radio", 2000), ("r7p_radio_tx5", "radio", 1500)],
             "r8p-idle": [("r7p_radio_idle", "radio", 2000), ("r7p_radio_idle", "radio", 1500)]}

# ---- Block 1a: 24 vision fill configurations (rev1_block1a_fill.csv with already_in_r7 == False) ----------------------
# (short, run model string, imgsz, MHz, variant "" | "int8d")
BLOCK1A: list[tuple[str, str, int, int, str]] = [
    ("vitb16", "torchvision:vit_b_16", 224, 2000, "int8d"),
    ("vitb16", "torchvision:vit_b_16", 288, 1500, "int8d"),
    ("vitb16", "torchvision:vit_b_16", 288, 2400, "int8d"),
    ("vitb16", "torchvision:vit_b_16", 384, 2000, ""),
    ("vitb32", "torchvision:vit_b_32", 224, 2000, "int8d"),
    ("vitb32", "torchvision:vit_b_32", 288, 1500, ""),
    ("swint", "torchvision:swin_t", 224, 2000, "int8d"),
    ("swint", "torchvision:swin_t", 288, 2000, ""),
    ("swint", "torchvision:swin_t", 288, 1500, "int8d"),
    ("swint", "torchvision:swin_t", 288, 2400, "int8d"),
    ("swins", "torchvision:swin_s", 224, 1500, ""),
    ("swins", "torchvision:swin_s", 224, 2000, ""),
    ("swins", "torchvision:swin_s", 224, 2000, "int8d"),
    ("maxvitt", "torchvision:maxvit_t", 288, 1500, ""),
    ("maxvitt", "torchvision:maxvit_t", 288, 2400, ""),
    ("maxvitt", "torchvision:maxvit_t", 224, 2400, "int8d"),
    ("maxvitt", "torchvision:maxvit_t", 224, 1500, "int8d"),
    ("convnextt", "torchvision:convnext_tiny", 320, 1500, ""),
    ("convnexts", "torchvision:convnext_small", 224, 2000, ""),
    ("regnetx400", "torchvision:regnet_x_400mf", 224, 2000, ""),
    ("regnety800", "torchvision:regnet_y_800mf", 224, 2000, ""),
    ("regnety800", "torchvision:regnet_y_800mf", 224, 2400, ""),
    ("squeezenet11", "torchvision:squeezenet1_1", 224, 2000, ""),
    ("squeezenet11", "torchvision:squeezenet1_1", 224, 2400, ""),
]

# Sizing-only 2400 MHz fp32 latencies (ms): nearest probed matrix_v4.PROBED_MS / matrix_v7.NEW_SIZE_MS /
# matrix_v8.EST_MS scaled by MACs ratio; frames use m8.frames8(EST_MS[(short, imgsz)], mhz) for all variants.
EST_MS: dict[tuple[str, int], float] = {
    ("vitb16", 224): 636.0,
    ("vitb16", 288): 1100.0,
    ("vitb16", 384): 2300.0,
    ("vitb32", 224): 249.0,
    ("vitb32", 288): 411.0,
    ("swint", 224): 215.0,
    ("swint", 288): 355.0,
    ("swins", 224): 372.0,
    ("maxvitt", 224): 458.0,
    ("maxvitt", 288): 760.0,
    ("convnextt", 320): 292.0,
    ("convnexts", 224): 313.0,
    ("regnetx400", 224): 48.2,
    ("regnety800", 224): 77.8,
    ("squeezenet11", 224): 33.0,
}

# ---- Block 1b: 13 qwen3 configurations ---------------------------------------------------------------------------------
# (stem, quant, seq, MHz); gen 32, threads 4
R8LM: list[tuple[str, str, int, int]] = [
    ("qwen3-0.6b", "fp32", 32, 2400),
    ("qwen3-0.6b", "fp32", 128, 2400),
    ("qwen3-0.6b", "fp32", 128, 1500),
    ("qwen3-0.6b", "int8-dynamic", 128, 1500),
    ("qwen3-0.6b", "int8-dynamic", 512, 2400),
    ("qwen3-0.25b", "fp32", 32, 2400),
    ("qwen3-0.25b", "fp32", 128, 1500),
    ("qwen3-0.25b", "fp32", 128, 2400),
    ("qwen3-0.25b", "fp32", 512, 2400),
    ("qwen3-0.25b", "int8-dynamic", 32, 2400),
    ("qwen3-0.25b", "int8-dynamic", 128, 1500),
    ("qwen3-0.25b", "int8-dynamic", 128, 2400),
    ("qwen3-0.25b", "int8-dynamic", 512, 2400),
]

# Local timing estimates (prefill_s at seq 128, decode_s per token at 2400 MHz fp32); never mutate matrix_v8.LM_TIMES8
LM_EST_R8: dict[str, tuple[float, float]] = {
    "qwen3-0.6b": (2.65, 1.37),
    "qwen3-0.25b": (1.05, 0.55),
}

# ---- Block 1c: 2 continuous 35-min soak cells --------------------------------------------------------------------------
R8SOAK: list[tuple[str, str, int]] = [
    ("yolo11s.pt", "yolo11s", 640),
    ("torchvision:resnet50", "resnet50", 224),
]


def lm_times_r8(stem: str, quant: str, seq: int, mhz: int) -> tuple[float, float]:
    """matrix_v8.lm_times8 over {**m8.LM_TIMES8, **LM_EST_R8} without mutating matrix_v8."""
    table = {**m8.LM_TIMES8, **LM_EST_R8}
    p, d = table[stem]
    fp, fd = m7.LM_QUANT[quant]
    k = 2400.0 / mhz
    return p * seq / 128.0 * fp * k, d * fd * k


def a_row(short: str, model: str, imgsz: int, mhz: int, variant: str, r: int, p8_id: str | None = None) -> dict:
    """One Block 1a vision fill manifest row."""
    est_ms = EST_MS[(short, imgsz)]
    n = m8.frames8(est_ms, mhz)
    # int8-dynamic ViT runs ~0.6x fp32 latency (used for rig-time estimate only; frame count uses fp32 EST_MS)
    t = est_ms * (0.6 if variant == "int8d" else 1.0) * 2400.0 / mhz
    est = m8.TASK_OVERHEAD_S + (n + 10) * t / 1000.0 + 10 * (0.2 + t / 1000.0)
    cid = m8.cell_id8("r8a", short, variant, imgsz, mhz, r)
    args = m8.args8(m8._cfg_of(model, imgsz, mhz), variant, n)
    return {
        **m5._row(cid, FAMILY["r8a"], short, mhz, r, args),
        "est_s": round(est, 1),
        "timeout_s": m8._timeout(est),
        "p8_id": p8_id or cid,
    }


def soak_row(model: str, short: str, imgsz: int, p8_id: str | None = None) -> dict:
    """One Block 1c 35-min continuous soak manifest row at 2400 MHz fp32."""
    args = m8.args8(m8._cfg_of(model, imgsz, 2400), "", 30)
    for flag in ("--serve", "--serve-gap-ms"):
        i = args.index(flag)
        del args[i:i + 2]
    args += ["--soak-minutes", str(SOAK_MIN)]
    cid = m8.cell_id8("r8soak", short, "", imgsz, 2400, 0)
    est = m8.TASK_OVERHEAD_S + SOAK_MIN * 60 + 60
    timeout_s = SOAK_MIN * 60 + 20 * 60
    return {
        **m5._row(cid, FAMILY["r8soak"], short, 2400, 0, args),
        "est_s": round(est, 1),
        "timeout_s": timeout_s,
        "p8_id": p8_id or cid,
    }


def p_row(profile: str, kind: str, mhz: int, r: int) -> dict:
    """One Block 1d cell: matrix_v7's r7p row for the committed profile at `mhz`, renamed r8p_<kind...>_<mhz>_rNN, family r8p."""
    prof = json.loads((Path(__file__).resolve().parent / "missions" / f"{profile}.json").read_text())
    row = m7._p_row(profile, kind, mhz, r, {profile: prof})
    return {**row, "cell_id": f"r8p_{profile.removeprefix('r7p_')}_{mhz}_r{r:02d}", "family": "r8p"}


def cells(group: str, seed: int = SEED, notes: list | None = None) -> list[dict]:
    """Manifest rows of one Block 1 group (rounds of one repeat each, shuffled per round)."""
    if group in PERIPHERAL_GROUPS:
        rng = random.Random(f"{seed}:{group}")
        rows = []
        for r in range(m7.REPEATS):
            order = list(R8P_UNITS[group])
            rng.shuffle(order)
            rows += [p_row(*u, r) for u in order]
        return rows
    if group not in GROUPS:
        raise ValueError(f"unknown group {group!r}; valid: {list(GROUPS)}")
    if notes is not None:
        pass
    units = []
    if group == "r8a":
        for idx, (short, model, imgsz, mhz, variant) in enumerate(BLOCK1A, 1):
            uid = f"B1A-{idx:02d}"
            units.append(lambda r, a=(short, model, imgsz, mhz, variant, uid): a_row(*a[:5], r, p8_id=a[5]))
    elif group == "r8lm":
        for idx, (stem, quant, seq, mhz) in enumerate(R8LM, 1):
            uid = f"B1B-{idx:02d}"
            hot = m8.is_hot(quant, mhz)
            times = lm_times_r8(stem, quant, seq, mhz)
            units.append(
                lambda r, a=(stem, quant, seq, mhz), hot=hot, times=times, uid=uid: {
                    **m8.lm_row8(*a, r, prefix="r8lm", family=FAMILY["r8lm"], hot=hot, serve=not hot, times=times),
                    "p8_id": uid,
                }
            )
    else:
        for idx, (model, short, imgsz) in enumerate(R8SOAK, 1):
            uid = f"B1C-{idx:02d}"
            units.append(lambda _r, a=(model, short, imgsz, uid): soak_row(*a[:3], p8_id=a[3]))

    rng = random.Random(f"{seed}:{group}")
    rows = []
    for r in range(REPEATS[group]):
        order = list(units)
        rng.shuffle(order)
        rows += [fn(r) for fn in order]
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("group", choices=GROUPS + PERIPHERAL_GROUPS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args(argv)
    try:
        rows = cells(a.group, a.seed)
    except ValueError as e:
        print(f"error: {e}")
        return 2
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(rows)} cells, est {sum(r['est_s'] for r in rows) / 3600:.1f} h -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
