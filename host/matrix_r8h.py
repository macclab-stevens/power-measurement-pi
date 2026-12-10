#!/usr/bin/env python3
"""Pre-registered manifests of the R8 Holdout 2 (protocol P8-5): lockbox 7, LLM holdout 2, mission 4 and generate 4-6.

Everything here is HOLDOUT: nothing is fitted on, and no cell runs before the `r8-frozen` tag.

Groups, each its own manifest (experiment.py run --manifest ...); rounds hold one repeat of every unit,
shuffled per round with random.Random(f"{seed}:{group}"):
  l7        lockbox 7, 24 configurations (10 Core + 10 ViT fp32 + 4 timed-only int8) x 2 repeats = 48 cells,
            family lockbox7, ids lockbox7_<short>[_int8s|_int8d]_<imgsz>_t4_<mhz>_r<rr>
  lmh2      LLM holdout 2, 10 configurations (4 unseen stems) x 2 repeats = 20 cells, family lmhold2,
            ids lmhold2_<stem>_<fp32|int8d>_s<seq>_<mhz>_r<rr>; fp32 at 2400 MHz is the hot class (serve=False)
  m4-radio  mission 4 camera + radio (M4A, M4B, M4C, M4V), 3 repeats = 12 cells, family mission4, --allow-wifi
  m4l       mission 4 36-min patrol M4L (> 1800 s), 3 repeats = 3 cells, family mission4, --allow-wifi
  lmgen2    generate missions G4-G6, 3 repeats = 9 cells, family lmhold2, --allow-wifi (G6 is LM-only:
            run.py --mission refuses image phases with --task lm and generate phases with --task image)

matrix_r8h never mutates matrix_v3 .. matrix_v8 or matrix_r8 tables.

Usage (from host/):
  ../analytics/.venv/bin/python matrix_r8h.py {l7,lmh2,m4-radio,m4l,lmgen2} --out manifests_r8h/<group>.jsonl
      [--timing-dir D] [--substitute ID]... [--drop ID]... [--write-profiles]
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import random
from pathlib import Path

import matrix_r8 as r8
import matrix_v4 as m4
import matrix_v5 as m5
import matrix_v7 as m7
import matrix_v8 as m8

REPO = Path(__file__).resolve().parent.parent
FLOP_COUNT = REPO / "tools" / "flop_count.py"
R7_REPORTS = REPO / "analytics" / "reports" / "r7"
ANALYTICS_DIR = REPO / "analytics"

SEED = 20261207
GROUPS = ("l7", "lmh2", "m4-radio", "m4l", "lmgen2")
REPEATS = {"l7": 2, "lmh2": 2, "m4-radio": 3, "m4l": 3, "lmgen2": 3}
FAMILY = {"l7": "lockbox7", "lmh2": "lmhold2", "m4-radio": "mission4", "m4l": "mission4", "lmgen2": "lmhold2"}

# ---- lockbox 7 (P8-5): 24 vision configurations = 48 cells --------------------------------------------------------------
# (id, run model string, short, imgsz, MHz, variant "" | "int8s" | "int8d", group "core" | "vit")
LOCKBOX7: list[tuple[str, str, str, int, int, str, str]] = [
    ("C01", "torchvision:resnet152", "resnet152", 224, 2400, "", "core"),
    ("C02", "torchvision:wide_resnet101_2", "wresnet101", 224, 2000, "", "core"),
    ("C03", "torchvision:resnext101_64x4d", "resnext101x64", 224, 2000, "", "core"),
    ("C04", "torchvision:mnasnet1_3", "mnasnet13", 224, 2400, "", "core"),
    ("C05", "torchvision:vgg19", "vgg19", 224, 2000, "", "core"),
    ("C06", "yolo11n-seg.pt", "yolo11n-seg", 640, 2400, "", "core"),
    ("C07", "torchvision:efficientnet_b3", "effb3", 300, 2400, "", "core"),
    ("C08", "torchvision:regnet_y_1_6gf", "regnety16", 224, 1500, "", "core"),
    ("C09", "torchvision:convnext_small", "convnexts", 224, 1500, "", "core"),
    ("C10", "yolo12s.pt", "yolo12s", 512, 1500, "", "core"),
    ("T01", "torchvision:swin_v2_b", "swinv2b", 224, 2400, "", "vit"),
    ("T02", "torchvision:swin_v2_b", "swinv2b", 224, 1500, "", "vit"),
    ("T03", "torchvision:swin_v2_b", "swinv2b", 256, 2000, "", "vit"),
    ("T04", "torchvision:vit_l_16", "vitl16", 224, 2400, "", "vit"),
    ("T05", "torchvision:vit_l_16", "vitl16", 224, 1500, "", "vit"),
    ("T06", "torchvision:swin_v2_s", "swinv2s", 224, 2400, "", "vit"),
    ("T07", "torchvision:swin_v2_s", "swinv2s", 256, 2000, "", "vit"),
    ("T08", "torchvision:swin_v2_t", "swinv2t", 224, 2400, "", "vit"),
    ("T09", "torchvision:maxvit_t", "maxvitt", 256, 2000, "", "vit"),
    ("T10", "torchvision:vit_b_16", "vitb16", 320, 1500, "", "vit"),
    ("I01", "torchvision:shufflenet_v2_x1_5", "shufv2x15", 224, 2400, "int8s", "core"),
    ("I02", "torchvision:resnet50", "resnet50", 288, 2000, "int8s", "core"),
    ("I03", "torchvision:swin_s", "swins", 288, 2000, "int8d", "vit"),
    ("I04", "torchvision:vit_b_32", "vitb32", 320, 2000, "int8d", "vit"),
]

# Pre-registered fallbacks (used only when the Pi cannot build or run the primary, recorded in r8_holdout2_changes.md)
# id -> (run model, short, imgsz, MHz, variant)
SUBSTITUTES: dict[str, tuple[str, str, int, int, str]] = {
    "C01": ("torchvision:resnet101", "resnet101", 224, 1500, ""),
    "C02": ("torchvision:wide_resnet50_2", "wresnet50", 224, 1500, ""),
    "C03": ("torchvision:resnext101_32x8d", "resnext101", 224, 1500, ""),
    "C04": ("torchvision:mnasnet1_0", "mnasnet10", 224, 1500, ""),
    "C05": ("torchvision:vgg13", "vgg13", 224, 2000, ""),
    "C06": ("yolov8m.pt", "yolov8m", 512, 2000, ""),
    "C07": ("torchvision:efficientnet_b2", "effb2", 320, 2400, ""),
    "C08": ("torchvision:regnet_x_400mf", "regnetx400", 288, 2400, ""),
    "C09": ("torchvision:convnext_tiny", "convnextt", 288, 2000, ""),
    "C10": ("yolo11s.pt", "yolo11s", 512, 2400, ""),
    "T01": ("torchvision:swin_b", "swinb", 224, 2400, ""),
    "T02": ("torchvision:swin_b", "swinb", 224, 2000, ""),
    "T03": ("torchvision:swin_b", "swinb", 256, 2000, ""),
    "T04": ("torchvision:vit_l_32", "vitl32", 224, 1500, ""),
    "T05": ("torchvision:vit_l_32", "vitl32", 224, 2000, ""),
    "T06": ("torchvision:swin_s", "swins", 256, 2400, ""),
    "T07": ("torchvision:swin_s", "swins", 256, 1500, ""),
    "T08": ("torchvision:swin_t", "swint", 256, 2400, ""),
    "T09": ("torchvision:maxvit_t", "maxvitt", 320, 2400, ""),
    "T10": ("torchvision:vit_b_32", "vitb32", 320, 2400, ""),
    "I01": ("torchvision:shufflenet_v2_x0_5", "shufv2x05", 224, 2400, "int8s"),
    "I02": ("torchvision:resnet18", "resnet18", 288, 2000, "int8s"),
    "I03": ("torchvision:swin_t", "swint", 320, 2000, "int8d"),
    "I04": ("torchvision:vit_b_32", "vitb32", 256, 2000, "int8d"),
}

# Sizing-only 2400 MHz fp32 latencies (ms): nearest m8.EST_MS / m4.PROBED_MS / m6.YOLO_MS scaled by MACs or pixel ratio;
# covers all new lockbox7 primaries, all substitutes, and all five mission models.
EST_MS_R8H: dict[tuple[str, int], float] = {
    # New Lockbox 7 primaries
    ("torchvision:resnet152", 224): 631.0,
    ("torchvision:wide_resnet101_2", 224): 1200.0,
    ("torchvision:resnext101_64x4d", 224): 600.0,
    ("torchvision:mnasnet1_3", 224): 98.0,
    ("torchvision:vgg19", 224): 1140.0,
    ("yolo11n-seg.pt", 640): 240.0,
    ("yolo12s.pt", 512): 245.0,
    ("torchvision:swin_v2_b", 224): 1040.0,
    ("torchvision:swin_v2_b", 256): 1360.0,
    ("torchvision:vit_l_16", 224): 2226.0,
    ("torchvision:swin_v2_s", 256): 850.0,
    ("torchvision:maxvit_t", 256): 600.0,
    ("torchvision:swin_s", 288): 615.0,
    ("torchvision:vit_b_32", 320): 508.0,
    # Substitutes not in m8._est_ms_2400
    ("torchvision:resnext101_32x8d", 224): 635.0,
    ("torchvision:vgg13", 224): 660.0,
    ("yolov8m.pt", 512): 576.0,
    ("yolo11s.pt", 512): 224.0,
    ("torchvision:efficientnet_b2", 320): 257.0,
    ("torchvision:regnet_x_400mf", 288): 80.0,
    ("torchvision:convnext_tiny", 288): 284.0,
    ("torchvision:swin_b", 256): 1045.0,
    ("torchvision:swin_s", 256): 486.0,
    ("torchvision:swin_t", 256): 281.0,
    ("torchvision:maxvit_t", 320): 938.0,
    ("torchvision:resnet18", 288): 131.0,
    ("torchvision:swin_t", 320): 438.0,
    ("torchvision:vit_b_32", 256): 325.0,
    # Five Mission-4 models
    ("yolo11n.pt", 640): 150.0,
    ("torchvision:convnext_tiny", 320): 292.0,
    ("torchvision:swin_t", 288): 355.0,
    ("torchvision:mobilenet_v3_large", 224): 54.0,
    ("yolo11s.pt", 640): 350.0,
}

# ---- LLM Holdout 2 (P8-5): 10 configurations = 20 cells ------------------------------------------------------------------
# (id, stem, quant, seq, MHz); gen 32, threads 4
LM_HOLDOUT2: list[tuple[str, str, str, int, int]] = [
    ("H21", "llama-250m", "fp32", 256, 2400),
    ("H22", "llama-250m", "int8-dynamic", 128, 2000),
    ("H23", "qwen2-700m", "fp32", 256, 2400),
    ("H24", "qwen2-700m", "int8-dynamic", 256, 1500),
    ("H25", "qwen2-700m", "fp32", 128, 2000),
    ("H26", "qwen3-430m", "fp32", 256, 2000),
    ("H27", "qwen3-430m", "int8-dynamic", 256, 2400),
    ("H28", "qwen3-430m", "fp32", 128, 1500),
    ("H29", "gemma3-550m", "fp32", 256, 2400),
    ("H30", "gemma3-550m", "int8-dynamic", 128, 2000),
]

# Sizing-only (prefill_s at seq 128, decode_s per token at 2400 MHz fp32), scaled by parameters from smollm2-135m
LM_EST_R8H: dict[str, tuple[float, float]] = {
    "llama-250m": (1.12, 0.58),
    "qwen2-700m": (3.16, 1.63),
    "qwen3-430m": (1.93, 1.0),
    "gemma3-550m": (2.44, 1.26),
    "qwen3-0.6b": (2.65, 1.37),
    "qwen3-0.25b": (1.0, 0.52),
}

# ---- Mission 4 (P8-5): 5 image missions + 3 generate missions ------------------------------------------------------------
# (profile, MHz, cell model run string, group, imgsz)
MISSIONS4: list[tuple[str, int, str, str, int]] = [
    ("M4A", 2400, "yolo11n.pt", "m4-radio", 640),
    ("M4B", 2000, "torchvision:convnext_tiny", "m4-radio", 320),
    ("M4C", 1500, "torchvision:mobilenet_v3_large", "m4-radio", 224),
    ("M4V", 2000, "torchvision:swin_t", "m4-radio", 288),
    ("M4L", 2400, "yolo11s.pt", "m4l", 640),
]

# (profile, MHz, stem, quant, cell --seq, cell --gen)
GENERATE4: list[tuple[str, int, str, str, int, int]] = [
    ("G4", 2400, "qwen3-430m", "int8-dynamic", 256, 64),
    ("G5", 2400, "gemma3-550m", "fp32", 256, 96),
    ("G6", 2000, "qwen2-700m", "fp32", 128, 64),
]

PROFILES = ("M4A", "M4B", "M4C", "M4V", "M4L", "G4", "G5", "G6")


def lm_times_r8h(stem: str, quant: str, seq: int, mhz: int) -> tuple[float, float]:
    """matrix_v8.lm_times8 over {**m8.LM_TIMES8, **LM_EST_R8H} without mutating matrix_v8."""
    table = {**m8.LM_TIMES8, **LM_EST_R8H}
    p, d = table[stem]
    fp, fd = m7.LM_QUANT[quant]
    k = 2400.0 / mhz
    return p * seq / 128.0 * fp * k, d * fd * k


def est_ms_r8h(model: str, imgsz: int) -> float:
    """2400 MHz fp32 latency estimate (ms): matrix_v8._est_ms_2400 where known, else literal EST_MS_R8H."""
    try:
        return m8._est_ms_2400(model, imgsz)
    except (KeyError, IndexError, StopIteration):
        return EST_MS_R8H[(model, imgsz)]


def mission_est_r8h(items: list[dict], mhz: int, quant: str = "fp32") -> float:
    """Phase time of an expanded profile in s over est_ms_r8h and lm_times_r8h (same rules as matrix_v8.mission_est8)."""
    total, imgsz = 0.0, {}
    for it in items:
        k = it["kind"]
        if k in ("idle", "camera", "radio"):
            total += it["duration_s"]
        elif k == "load":
            imgsz[it["model"]] = int(it["imgsz"])
            total += 30.0
        elif k == "infer":
            total += it["n_images"] * (est_ms_r8h(it["model"], imgsz[it["model"]]) * 2400.0 / mhz / 1000.0 + it.get("gap_s", 0.0))
        else:
            p, d = lm_times_r8h(it["model"].split(":", 1)[1], quant, 128, mhz)
            r = int(it.get("requests", 1))
            total += r * (it["prompt_tokens"] * p / 128.0 + it["new_tokens"] * d) + r * it.get("gap_s", 0.0)
    return total


# ---- mission profiles ----------------------------------------------------------------------------------------------------
def _idle(s: float) -> dict:
    return {"kind": "idle", "duration_s": s}


def _load(model: str, imgsz: int) -> dict:
    return {"kind": "load", "model": model, "imgsz": imgsz}


def _infer(model: str, n: int, gap: float = 0.0) -> dict:
    return {"kind": "infer", "model": model, "n_images": n, "gap_s": gap}


def _camera(s: float, fps: int = 5) -> dict:
    return {"kind": "camera", "duration_s": s, "fps": fps}


def _radio_tx(s: float, target: str, mbps: int = 5) -> dict:
    return {"kind": "radio", "duration_s": s, "mode": "tx", "target": target, "mbps": mbps}


def _gen(stem: str, p: int, n: int, requests: int = 1, gap: float | None = None) -> dict:
    return {
        "kind": "generate",
        "model": f"hf-config:{stem}",
        "prompt_tokens": p,
        "new_tokens": n,
        "requests": requests,
        **({"gap_s": gap} if gap is not None else {}),
    }


def _rep(times: int, *phases: dict) -> dict:
    return {"kind": "repeat", "times": times, "phases": list(phases)}


def profile_r8(name: str, target: str = m8.SINK) -> dict:
    """Run-time profile `name` (P8-5). Every profile carries radio tx phases (Wi-Fi session).

    Tuned (K, n, idle) for ~nominal duration:
      M4A (600 s @ 2400): K=8, n=140, idle=(60, 62) -> 600.0 s
      M4B (480 s @ 2000): K=5, n=120, idle=(32, 33) -> 480.2 s
      M4V (480 s @ 2000): K=5, n=100, idle=(31, 31) -> 480.0 s
      M4C (900 s @ 1500): K=4, n=400, idle=(296, 296) -> 900.2 s (65.8% idle)
      M4L (2160 s @ 2400): K=22, n=100, idle=(295, 295) -> 2160.0 s
      G4  (360 s @ 2400): idle 62, rep 6 x gen(256, 64, gap=25), radio 30 -> 359.6 s
      G5  (420 s @ 2400): idle 22, rep 3 x gen(256, 96), radio 20 -> 419.5 s
      G6  (300 s @ 2000): LM-only (src/run.py refuses image+generate): idle 45, cam 65 (fps 5), gen(128, 64) x 1, radio 60 -> 299.0 s
    """
    tv = lambda m: f"torchvision:{m}"  # noqa: E731
    phases = {
        "M4A": [_idle(60), _load("yolo11n.pt", 640), _rep(8, _infer("yolo11n.pt", 140), _radio_tx(20, target, 5), _camera(15, 5)), _idle(62)],
        "M4B": [_idle(32), _load(tv("convnext_tiny"), 320), _rep(5, _infer(tv("convnext_tiny"), 120), _radio_tx(20, target, 5), _camera(15, 5)), _idle(33)],
        "M4V": [_idle(31), _load(tv("swin_t"), 288), _rep(5, _infer(tv("swin_t"), 100), _radio_tx(20, target, 5), _camera(15, 5)), _idle(31)],
        "M4C": [_idle(296), _load(tv("mobilenet_v3_large"), 224), _rep(4, _infer(tv("mobilenet_v3_large"), 400), _radio_tx(20, target, 5), _camera(15, 5)), _idle(296)],
        "M4L": [_idle(295), _load("yolo11s.pt", 640), _rep(22, _infer("yolo11s.pt", 100), _radio_tx(20, target, 5), _camera(15, 5)), _idle(295)],
        "G4": [_idle(62), _rep(6, _gen("qwen3-430m", 256, 64, requests=1, gap=25)), _radio_tx(30, target, 5)],
        "G5": [_idle(22), _rep(3, _gen("gemma3-550m", 256, 96)), _radio_tx(20, target, 5)],
        "G6": [_idle(45), _camera(65, 5), _gen("qwen2-700m", 128, 64, requests=1), _radio_tx(60, target, 5)],
    }[name]
    return {"name": name, "phases": phases}


def profiles_r8(names=PROFILES) -> dict[str, dict]:
    """Build profiles `names`; radio target comes from R7_RADIO_TARGET (validated against the recorder host)."""
    t = m7.radio_target()
    return {n: profile_r8(n, t) for n in names}


# ---- manifest row builders -----------------------------------------------------------------------------------------------
def l7_row(uid: str, model: str, short: str, imgsz: int, mhz: int, variant: str, est_ms: float, r: int,
           timed_ms: float | None = None, change: str | None = None) -> dict:
    """One Lockbox 7 vision manifest row (same args/frames convention as matrix_v8.l6_row)."""
    n = m8.frames8(est_ms, mhz, timed_ms)
    if timed_ms is not None:
        t = timed_ms
    else:
        scale = 0.6 if variant == "int8d" else 1.0
        t = est_ms * scale * 2400.0 / mhz
    est = m8.TASK_OVERHEAD_S + (n + 10) * t / 1000.0 + 10 * (0.2 + t / 1000.0)
    cid = m8.cell_id8("lockbox7", short, variant, imgsz, mhz, r)
    args = m8.args8(m8._cfg_of(model, imgsz, mhz), variant, n)
    row = {
        **m5._row(cid, FAMILY["l7"], short, mhz, r, args),
        "est_s": round(est, 1),
        "timeout_s": m8._timeout(est),
        "p8_id": uid,
    }
    return {**row, "p8_change": change} if change else row


def mission_row4(name: str, mhz: int, r: int) -> dict:
    """One Mission 4 image-task manifest row (`mission4_<name>_<mhz>_r<rr>`, --allow-wifi)."""
    prof = profile_r8(name)
    items = m5.src_mission.expand(prof)
    load = next(it for it in items if it["kind"] == "load")
    args = m8.args8(m8._cfg_of(load["model"], int(load["imgsz"]), mhz), "", 1)
    for flag in ("--serve", "--serve-gap-ms"):
        i = args.index(flag)
        del args[i:i + 2]
    args += ["--mission", f"{m8.MOUNT}/{name}.json", "--allow-wifi"]
    est = m8.TASK_OVERHEAD_S + mission_est_r8h(items, mhz)
    return {
        **m5._row(f"mission4_{name}_{mhz}_r{r:02d}", FAMILY["m4-radio"], f"mission_{name}", mhz, r, args),
        "est_s": round(est, 1),
        "timeout_s": m8._timeout(est),
    }


def lmgen2_rows(check: bool = True) -> list[dict]:
    """All 9 generate mission rows (G4-G6 x 3 repeats, --allow-wifi, Ruling 68a checked)."""
    rows = []
    for r in range(REPEATS["lmgen2"]):
        for g in GENERATE4:
            name, mhz, stem, quant, seq, gen = g
            prof = profile_r8(name)
            est = m8.TASK_OVERHEAD_S + m7.LM_LOAD_S + mission_est_r8h(m5.src_mission.expand(prof), mhz, quant)
            args = m8.generate_args8(g) + ["--allow-wifi"]
            row = {
                **m5._row(f"lmgen2_{name}_{mhz}_r{r:02d}", FAMILY["lmgen2"], f"mission_{name}", mhz, r, args),
                "est_s": round(est, 1),
                "timeout_s": m8._timeout(est),
            }
            if check:
                m8.check_generate_row(row, prof)
            rows.append(row)
    return rows


def cells(group: str, seed: int = SEED, timing_dir=None, substitute=(), drop=(), notes: list | None = None) -> list[dict]:
    """Manifest rows of one Holdout-2 group (rounds of one repeat each, shuffled per round)."""
    notes = [] if notes is None else notes
    if group not in GROUPS:
        raise ValueError(f"unknown group {group!r}; valid: {list(GROUPS)}")
    bad = [i for i in substitute if i not in SUBSTITUTES]
    if bad:
        raise ValueError(f"no pre-registered substitute for {bad}; valid: {sorted(SUBSTITUTES)}")
    known = {c[0] for c in LOCKBOX7} | {u[0] for u in LM_HOLDOUT2}
    if set(drop) - known:
        raise ValueError(f"unknown configuration id(s) to drop: {sorted(set(drop) - known)}")
    img, lm = m8.load_timings(timing_dir) if timing_dir else ({}, {})
    for kind, ids in (("substitute", substitute), ("drop", drop)):
        notes += [f"{kind} {i}" + (f": {SUBSTITUTES[i]}" if kind == "substitute" else "") for i in ids]

    if group == "lmgen2":
        return lmgen2_rows()

    units = []
    if group == "l7":
        for uid, model, short, imgsz, mhz, variant, _ in LOCKBOX7:
            if uid in drop:
                continue
            change = None
            if uid in substitute:
                (model, short, imgsz, mhz, variant), change = SUBSTITUTES[uid], f"substitute {uid}"
            est = est_ms_r8h(model, imgsz)
            t = img.get((model, imgsz, m8.QUANT_OF[variant], mhz))
            if timing_dir and t is None:
                notes.append(f"no timing file for {uid} {short} {imgsz} @{mhz} ({m8.QUANT_OF[variant]}): estimate {est * 2400.0 / mhz:.0f} ms")
            units.append(lambda r, a=(uid, model, short, imgsz, mhz, variant, est, t, change): l7_row(*a[:7], r, *a[7:]))
    elif group == "lmh2":
        for uid, stem, quant, seq, mhz in LM_HOLDOUT2:
            if uid in drop:
                continue
            tp, td = (lm.get((f"hf-config:{stem}", quant, seq, mhz, m)) for m in ("prefill", "decode"))
            times = (tp, td) if tp and td else lm_times_r8h(stem, quant, seq, mhz)
            if timing_dir and not (tp and td):
                notes.append(f"no timing file for {uid} {stem} {quant} s{seq} @{mhz}: estimate prefill {times[0]:.2f} s, decode {times[1]:.3f} s")
            hot = m8.is_hot(quant, mhz)
            units.append(
                lambda r, a=(stem, quant, seq, mhz), hot=hot, times=times, uid=uid: {
                    **m8.lm_row8(*a, r, prefix="lmhold2", family=FAMILY["lmh2"], hot=hot, serve=not hot, times=times),
                    "p8_id": uid,
                }
            )
    else:
        for name, mhz, _model, grp, _imgsz in MISSIONS4:
            if grp == group:
                units.append(lambda r, a=(name, mhz): mission_row4(*a, r))

    rng = random.Random(f"{seed}:{group}")
    rows = []
    for r in range(REPEATS[group]):
        order = list(units)
        rng.shuffle(order)
        rows += [fn(r) for fn in order]
    return rows


# ---- disjointness & static-table checks ----------------------------------------------------------------------------------
def _load_keys() -> dict[str, str]:
    """KEYS of tools/flop_count.py read via ast (no torch import)."""
    for node in ast.parse(FLOP_COUNT.read_text()).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "KEYS" for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError(f"no KEYS dict in {FLOP_COUNT}")


def norm_key(short: str, imgsz: int, mhz: int, quant: str) -> tuple[str, int, int, str]:
    """Normalised configuration key (short, imgsz, mhz, quant) collapsing int8 spellings and model aliases."""
    s = str(short).strip()
    if s.startswith("torchvision:"):
        s = s.split(":", 1)[1]
    elif s.endswith(".pt"):
        s = s[:-3]
    keys = _load_keys()
    alias = {**m4.SHORT, **keys}
    s = alias.get(s, s)
    q = str(quant).strip().lower()
    if q in ("int8", "int8-static", "int8-dynamic", "int8s", "int8d"):
        q = "int8"
    return (s, int(imgsz), int(float(mhz)), q)


def training_keys() -> set[tuple[str, int, int, str]]:
    """Every normalised vision (short, imgsz, mhz, quant) key in R8 training (R7 + R7f + lockbox 6 + Block 1a + Block 1c)."""
    keys: set[tuple[str, int, int, str]] = set()
    for p in (R7_REPORTS / "mode_a_configs_r7.csv", R7_REPORTS / "frozen" / "mode_a_configs_r7f.csv"):
        for r in csv.DictReader(open(p)):
            keys.add(norm_key(r["base_model"], int(r["imgsz"]), int(float(r["cpu_mhz"])), r["quant"]))
    for r in csv.DictReader(open(R7_REPORTS / "rerun" / "lockbox6_energy.csv")):
        keys.add(norm_key(r["model"], int(r["imgsz"]), int(float(r["cpu_mhz"])), r["quant"]))
    for short, _model, imgsz, mhz, variant in r8.BLOCK1A:
        keys.add(norm_key(short, imgsz, mhz, m8.QUANT_OF[variant]))
    for _model, short, imgsz in r8.R8SOAK:
        keys.add(norm_key(short, imgsz, 2400, "fp32"))
    return keys


def _short_of(run_model: str, keys: dict[str, str]) -> str:
    if run_model.startswith("torchvision:"):
        tv = run_model.split(":", 1)[1]
        return keys.get(tv, tv)
    return run_model.removesuffix(".pt")


def missing_static() -> list[tuple[str, str, int]]:
    """Return (short, run_model, imgsz) in LOCKBOX7 + SUBSTITUTES + MISSIONS4 lacking a layer table, flops row, or params row."""
    keys = _load_keys()
    candidates: list[tuple[str, str, int]] = []
    seen: set[tuple[str, int]] = set()
    items = (
        [(short, run, imgsz) for _uid, run, short, imgsz, _mhz, _v, _g in LOCKBOX7]
        + [(short, run, imgsz) for run, short, imgsz, _mhz, _v in SUBSTITUTES.values()]
        + [(_short_of(run, keys), run, imgsz) for _name, _mhz, run, _grp, imgsz in MISSIONS4]
    )
    for short, run, imgsz in items:
        if (short, imgsz) not in seen:
            seen.add((short, imgsz))
            candidates.append((short, run, imgsz))

    # Layer tables: analytics/*_static/*.csv, analytics/static_v3/*.csv, plus measured R7 table pairs
    have_layers: set[tuple[str, int]] = set()
    for folder in list(ANALYTICS_DIR.glob("*_static")) + [ANALYTICS_DIR / "static_v3"]:
        if not folder.is_dir():
            continue
        for f in folder.glob("*.csv"):
            stem = f.stem
            base, _, sz = stem.rpartition("_")
            if base and sz.isdigit():
                have_layers.add((base, int(sz)))
    for r in csv.DictReader(open(R7_REPORTS / "mode_a_configs_r7.csv")):
        have_layers.add((r["base_model"], int(r["imgsz"])))

    have_flops: set[tuple[str, int]] = set()
    for f in ANALYTICS_DIR.glob("static_flops*.csv"):
        for r in csv.DictReader(open(f)):
            have_flops.add((r["base_model"], int(r["imgsz"])))

    have_params: set[tuple[str, int]] = set()
    for f in ANALYTICS_DIR.glob("static_params*.csv"):
        for r in csv.DictReader(open(f)):
            have_params.add((r["base_model"], int(r["imgsz"])))

    missing = []
    for short, run, imgsz in candidates:
        k = (short, imgsz)
        if k not in have_layers or k not in have_flops or k not in have_params:
            missing.append((short, run, imgsz))
    return missing


# ---- CLI -----------------------------------------------------------------------------------------------------------------
def _group_profiles(group: str) -> list[str]:
    if group == "m4-radio":
        return [n for n, _mhz, _m, g, _sz in MISSIONS4 if g == "m4-radio"]
    if group == "m4l":
        return ["M4L"]
    if group == "lmgen2":
        return [g[0] for g in GENERATE4]
    return []


def _profile_current(name: str) -> bool:
    path = m5.profile_path(name)
    if not path.exists():
        return False
    have = json.loads(path.read_text())
    tx = [ph["target"] for ph in m5.src_mission.expand(have) if ph["kind"] == "radio" and ph["mode"] == "tx"]
    return have == profile_r8(name, tx[0] if tx else m8.SINK)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("group", choices=GROUPS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--timing-dir", help="directory of r7-timing-1 files: frames and LM per-mode counts from their means")
    ap.add_argument("--substitute", action="append", default=[], metavar="ID", help="l7: swap in the pre-registered substitute of ID")
    ap.add_argument("--drop", action="append", default=[], metavar="ID", help="l7 / lmh2: drop configuration ID")
    ap.add_argument("--write-profiles", action="store_true", help="write this group's mission profiles to host/missions/ first")
    a = ap.parse_args(argv)
    try:
        names = _group_profiles(a.group)
        if names:
            m7.radio_target()
        notes: list = []
        rows = cells(a.group, a.seed, a.timing_dir, a.substitute, a.drop, notes)
        profs = profiles_r8(names) if a.write_profiles and names else {}
        for p in profs.values():
            m5.src_mission.validate(p)
        for n, p in profs.items():
            m5.profile_path(n).write_text(json.dumps(p, indent=1) + "\n")
    except ValueError as e:
        print(f"error: {e}")
        return 2
    for n in notes:
        print(n)
    stale = [n for n in names if not _profile_current(n)]
    if stale:
        print(f"missing or stale mission profiles {stale}: run with --write-profiles (and commit/sync them to the Pi)")
        return 2
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(rows)} cells, est {sum(r['est_s'] for r in rows) / 3600:.2f} h -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
