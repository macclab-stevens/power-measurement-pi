#!/usr/bin/env python3
"""Pre-registered manifests of the R7 Phase 7 holdouts (protocol P7-1 of the Phase 7 plan): lockbox 6, mission 3, the LLM
holdout and the generate missions. Everything here is HOLDOUT: nothing is fitted on, and no cell runs before the freeze.

Groups, each its own manifest (experiment.py run --manifest ...); rounds hold one repeat of every unit, shuffled per round with
random.Random(f"{seed}:{group}"):
  l6        lockbox 6, 20 configurations x 2 repeats = 40 cells, family lockbox6, ids lockbox6_<short>[_int8s|_int8d]_<imgsz>_t4_<mhz>_r<rr>
  m3        mission 3 soak M3B (2000 MHz) and CNN + YOLO duty M3C (1500 MHz), 3 repeats = 6 cells, family mission3, Wi-Fi off
  m3-radio  mission 3 camera + radio M3A (2400 MHz), 3 repeats, family mission3, --allow-wifi (its own session with Wi-Fi on)
  lmh       LLM holdout, 12 configurations x 2 repeats = 24 cells, family lmhold, ids lmhold_<stem>_<fp32|int8d>_s<seq>_<mhz>_r<rr>;
            fp32 at 2400 MHz is the hot class (Ruling 43 per-mode frames, no serve block, Ruling 48), the rest use the r7lm sizing
  lmgen     generate missions G1-G3, one repeat, family lmhold, ids lmgen_<G>_<mhz>_r00 (run.py --task lm --mission, no measured loop)

matrix_v8 has its own helpers (cell_id8, args8, lm_row8, mission_est8, mission_args8, generate_args8): the v4 / v7 ones key on
tables that do not know the Phase 7 models (model_key raises KeyError on alexnet, mission_est_s raises IndexError on yolo11s.pt).
Where v4 / v7 cover a case, tests pin the helpers to their output. matrix_v3 .. v7 are only read, never modified.

Sizing. Image frames clip(ceil(12 s / t), 30, 300), t = the estimate of P7-1 at 2400 MHz x 2400 / MHz, or with --timing-dir the mean
latency of the r7-timing-1 file of that configuration (refused files are ignored; a configuration without one keeps the estimate and
is printed). LM per-mode counts and r7lm sizing use the file's prefill / decode means the same way. A mission's estimate is its
phases plus 30 s per load and a generate phase R x (P x prefill_s / seq + N x decode_s) + R x gap from LM_EST (scaled as v7.lm_times).

Pre-registered substitutes (`--substitute ID`, only for a configuration that cannot be built or runs out of memory on the Pi; the
plan's holdout_changes.md records it) and drops (`--drop ID`) are printed and recorded in each row (`p7_change`).

Ruling 68a: every generate phase is checked as the runtime does (model == the row's --model, 1 <= prompt_tokens <= --seq, new_tokens >= 1,
prompt + new <= max_position_embeddings of data/hf_configs/<stem>.json), here so a bad row never reaches the rig (the Pi checks only after load, sync and baselines).

Usage (from host/): ../analytics/.venv/bin/python matrix_v8.py {l6,m3,m3-radio,lmh,lmgen} --out manifests_p7/<group>.jsonl
       [--timing-dir D] [--substitute ID]... [--drop ID]... [--write-profiles]   (m3-radio needs R7_RADIO_TARGET, also with --write-profiles; m3 / lmgen do not)
"""
import argparse
import json
import math
import random
from pathlib import Path

import matrix_v3 as m3
import matrix_v4 as m4
import matrix_v5 as m5
import matrix_v6 as m6
import matrix_v7 as m7

SEED = 20261204
GROUPS = ("l6", "m3", "m3-radio", "lmh", "lmgen")
REPEATS = {"l6": 2, "lmh": 2, "m3": 3, "m3-radio": 3, "lmgen": 1}
FAMILY = {"l6": "lockbox6", "m3": "mission3", "m3-radio": "mission3", "lmh": "lmhold", "lmgen": "lmhold"}
TASK_OVERHEAD_S = m7.TASK_OVERHEAD_S
TIMEOUT_FLOOR_S = 900
MOUNT = m7.MOUNT
SINK = "10.155.36.63:9999"      # the NUC sink, reachable only through the access point (never the EliteBook 192.168.0.11)
Cfg = m4.Cfg

# ---- lockbox 6 (P7-1) ----------------------------------------------------------------------------------------------------
# (id, run model string, short, imgsz, MHz, variant "" | int8s | int8d, group)
LOCKBOX6 = [
    ("L01", "torchvision:resnet101", "resnet101", 224, 2000, "", "core"),
    ("L02", "torchvision:regnet_y_1_6gf", "regnety16", 224, 2400, "", "core"),
    ("L03", "torchvision:efficientnet_b3", "effb3", 300, 1500, "", "core"),
    ("L04", "torchvision:wide_resnet50_2", "wresnet50", 224, 2400, "", "core"),
    ("L05", "yolo12s.pt", "yolo12s", 512, 2400, "", "core"),
    ("L06", "torchvision:resnet50", "resnet50", 288, 2000, "", "core"),
    ("L07", "torchvision:resnext101_32x8d", "resnext101", 224, 2400, "int8s", "core"),
    ("L08", "torchvision:shufflenet_v2_x2_0", "shufv2x20", 224, 1500, "int8s", "core"),
    ("L09", "torchvision:alexnet", "alexnet", 224, 2400, "", "core"),
    ("L10", "torchvision:alexnet", "alexnet", 224, 2000, "int8d", "core"),
    ("L11", "torchvision:vgg16", "vgg16", 224, 1500, "", "core"),
    ("L12", "torchvision:vgg11", "vgg11", 224, 2400, "int8d", "core"),
    ("L13", "torchvision:inception_v3", "inceptionv3", 299, 2000, "", "core"),
    ("L14", "torchvision:inception_v3", "inceptionv3", 299, 2400, "int8s", "core"),
    ("L15", "torchvision:swin_v2_s", "swinv2s", 224, 2000, "", "vit"),
    ("L16", "torchvision:swin_b", "swinb", 224, 1500, "", "vit"),
    ("L17", "torchvision:vit_b_16", "vitb16", 320, 2400, "", "vit"),
    ("L18", "torchvision:maxvit_t", "maxvitt", 288, 2000, "", "vit"),
    ("L19", "torchvision:vit_b_32", "vitb32", 288, 2400, "int8d", "vit"),
    ("L20", "torchvision:swin_t", "swint", 256, 1500, "int8d", "vit"),
]
# pre-registered substitutes: (run model, short, imgsz, MHz, variant); the id keeps its slot (and its group)
SUBSTITUTES = {"L07": ("torchvision:resnext101_64x4d", "resnext101x64", 224, 2400, "int8s"),
               "L08": ("torchvision:shufflenet_v2_x1_5", "shufv2x15", 224, 1500, "int8s"),
               "L18": ("torchvision:maxvit_t", "maxvitt", 256, 2000, ""),
               "L20": ("torchvision:swin_t", "swint", 288, 1500, "int8d")}
# estimated 2400 MHz latency (ms) of each configuration at its precision (P7-1 "est ms @2400"); sizes the frames before a timing file
EST_MS = dict(zip((c[0] for c in LOCKBOX6), (425, 110, 230, 600, 245, 370, 400, 35, 50, 35, 900, 450, 300, 130, 650, 800, 1500, 760, 250, 200)))
# sizing-only estimates of the substitutes (not in the protocol): the replaced estimate scaled by MACs (resnext 64x4d 15.5 vs 32x8d
# 16.4 G, shufflenet x1.5 vs x2.0 ~0.55, maxvit 256 vs 288 and swin_t 288 vs 256 by pixels); a timing file replaces them
SUBSTITUTE_EST_MS = {"L07": 380, "L08": 20, "L18": 600, "L20": 253}
QUANT_OF = {"": "fp32", "int8s": "int8-static", "int8d": "int8-dynamic", "fp16": "fp16"}

# ---- mission 3 (P7-1) ----------------------------------------------------------------------------------------------------
MISSION3 = [("M3A", 2400, True), ("M3B", 2000, False), ("M3C", 1500, False)]     # (profile, MHz, radio)

# ---- LLM holdout (P7-1) --------------------------------------------------------------------------------------------------
LM_HOLDOUT = [   # id, stem, quant, seq, MHz; gen 32, threads 4
    ("H01", "danube3-500m", "fp32", 256, 2400), ("H02", "danube3-500m", "int8-dynamic", 256, 2400), ("H03", "danube3-500m", "fp32", 128, 2000),
    ("H04", "llama-160m", "fp32", 256, 2400), ("H05", "llama-160m", "int8-dynamic", 256, 2400), ("H06", "llama-160m", "int8-dynamic", 128, 2000),
    ("H07", "qwen3-0.6b", "fp32", 256, 2400), ("H08", "qwen3-0.6b", "int8-dynamic", 256, 2400), ("H09", "qwen3-0.6b", "int8-dynamic", 128, 2000),
    ("H10", "gemma-3-1b", "fp32", 256, 2400), ("H11", "gemma-3-1b", "int8-dynamic", 256, 2400), ("H12", "gemma-3-1b", "fp32", 128, 2000),
]
# Pi 5 (prefill_s at seq 128, decode_s per token), 2400 MHz fp32; scaled like matrix_v7.lm_times
LM_EST = {"danube3-500m": (2.1, 1.07), "llama-160m": (0.62, 0.32), "qwen3-0.6b": (2.65, 1.37), "gemma-3-1b": (4.5, 2.3)}
GENERATE = [("G1", 2400, "danube3-500m", "int8-dynamic", 256, 64), ("G2", 2000, "gemma-3-1b", "fp32", 128, 32),
            ("G3", 2400, "llama-160m", "fp32", 256, 128)]      # (profile, MHz, stem, quant, cell --seq, cell --gen)


def is_hot(quant: str, mhz: int) -> bool:
    """Ruling 43: fp32 at 2400 MHz (T2); such rows have per-mode frames and, Ruling 48, no serve block."""
    return quant == "fp32" and mhz == 2400


# ---- image cells ---------------------------------------------------------------------------------------------------------
def cell_id8(prefix: str, short: str, variant: str, imgsz: int, mhz: int, repeat: int) -> str:
    """P7-1 id from the registry's short name (matrix_v4.cell_id's format at threads 4, batch 1, without its model_key table)."""
    return "_".join(p for p in (prefix, short, variant, str(imgsz), "t4", str(mhz), f"r{repeat:02d}") if p)


def frames8(est_ms_2400: float, mhz: int, timed_ms: float | None = None) -> int:
    """clip(ceil(12 s / t), 30, 300), t the timing day's mean latency, else the 2400 MHz estimate x 2400 / MHz."""
    t = timed_ms if timed_ms is not None else est_ms_2400 * 2400.0 / mhz
    return max(30, min(300, math.ceil(12000.0 / t)))


def args8(c: Cfg, variant: str, frames: int) -> list[str]:
    """matrix_v4.args_for with an explicit frame count. torchvision int8: --quant only (self-calibrating / dynamic, no weights file);
    YOLO int8-static keeps v4's models/<model>_int8s.pt."""
    tv = m3.is_tv(c.model)
    a = ["--task", "image", "--model", f"torchvision:{c.model[3:]}" if tv else f"{c.model}.pt"]
    if not tv:
        a += ["--check-image", "bus.jpg"]
    a += ["--sampler", "monsoon", "--perf-counters", "on", "--holdout", "none", "--threads", str(c.threads), "--imgsz", str(c.imgsz),
          "--cpu-mhz", str(c.mhz), "--fan", "full"]
    if c.batch > 1:
        a += ["--batch", str(c.batch)]
    a += ["--frames", str(frames), "--warmup", "10", "--no-bench", *m4.SERVE, "--layer-hooks", "off", "--sysfs-period-s", m4.SYSFS_PERIOD_S]
    if variant == "int8s":
        a += ["--quant", "int8-static"] + ([] if tv else ["--quant-weights", f"models/{c.model}_int8s.pt"])
    elif variant == "int8d":
        a += ["--quant", "int8-dynamic"]
    elif variant == "fp16":
        a += ["--quant", "fp16"]
    return a


def _timeout(est: float) -> int:
    return max(TIMEOUT_FLOOR_S, math.ceil(1.5 * est))


def _cfg_of(model: str, imgsz: int, mhz: int) -> Cfg:
    return Cfg(f"tv:{model.split(':', 1)[1]}", imgsz, mhz) if model.startswith("torchvision:") else Cfg(model.removesuffix(".pt"), imgsz, mhz)


def l6_row(uid: str, model: str, short: str, imgsz: int, mhz: int, variant: str, est_ms: float, r: int, timed_ms: float | None = None,
           change: str | None = None) -> dict:
    n = frames8(est_ms, mhz, timed_ms)
    t = timed_ms if timed_ms is not None else est_ms * 2400.0 / mhz
    est = TASK_OVERHEAD_S + (n + 10) * t / 1000.0 + 10 * (0.2 + t / 1000.0)           # baselines etc., windows, warm-up, 10 serve requests
    row = {**m5._row(cell_id8("lockbox6", short, variant, imgsz, mhz, r), "lockbox6", short, mhz, r, args8(_cfg_of(model, imgsz, mhz), variant, n)),
           "est_s": round(est, 1), "timeout_s": _timeout(est), "p7_id": uid}
    return {**row, "p7_change": change} if change else row


# ---- timing day ----------------------------------------------------------------------------------------------------------
def load_timings(timing_dir) -> tuple[dict, dict]:
    """(image, lm) means from the r7-timing-1 files under `timing_dir` (searched recursively; refused, foreign, threads != 4 or batch != 1
    files ignored, the latest started_utc per key). image: (model, imgsz, quant, mhz) -> ms per image; lm: (model, quant, seq, mhz, mode) -> s."""
    img, lm, when = {}, {}, {}
    for p in sorted(Path(timing_dir).rglob("*.json")):
        try:
            d = json.loads(p.read_text())
            if d.get("schema") != "r7-timing-1" or d.get("refused") or d.get("threads") != 4 or d.get("batch") != 1:
                continue
            ms = float(d["latency_ms_per_image"]["mean"])
            mhz = int(d["cpu_mhz_requested"] if d.get("cpu_mhz_requested") is not None else d["arm_mhz_max"])
            if not math.isfinite(ms) or ms <= 0:
                continue
            if d.get("task", "image") == "lm":
                key, val, tbl = (d["model"], d["quant"], int(d["seq"]), mhz, d["mode"]), ms / 1000.0, lm
            else:
                key, val, tbl = (d["model"], int(d["imgsz"]), d["quant"], mhz), ms, img
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if key not in tbl or str(d.get("started_utc")) > when[key]:
            tbl[key], when[key] = val, str(d.get("started_utc"))
    return img, lm


# ---- LM cells ------------------------------------------------------------------------------------------------------------
LM_TIMES8 = {**m7.LM_TIMES, **LM_EST}


def lm_times8(stem: str, quant: str, seq: int, mhz: int) -> tuple[float, float]:
    """matrix_v7.lm_times with the Phase 7 stems: estimated (prefill_s for `seq` tokens, decode_s per token)."""
    p, d = LM_TIMES8[stem]
    fp, fd = m7.LM_QUANT[quant]
    k = 2400.0 / mhz
    return p * seq / 128.0 * fp * k, d * fd * k


def lm_row8(stem: str, quant: str, seq: int, mhz: int, r: int, prefix: str = "lmhold", family: str = "lmhold", hot: bool = False,
            serve: bool = True, times: tuple[float, float] | None = None) -> dict:
    """matrix_v7.lm_row with LM_EST stems; `times` = (prefill_s, decode_s) measured on the timing day replaces the estimate."""
    if not serve and not hot:
        raise ValueError("serve=False is defined for hot cells only (hot=True)")
    p, d = times if times is not None else lm_times8(stem, quant, seq, mhz)
    frames = max(5, int(m7.LM_WINDOW_S // (p + d)), math.ceil(m7.LM_MODE_WINDOW_S / min(p, d)))
    frames = max(5, min(m7.LM_MAX_FRAMES, frames, int(m7.LM_CELL_BUDGET_S // (p + d))))
    warmup = max(2, math.ceil(m7.LM_WARMUP_S / (p + d)))
    n_serve = max(1, min(m7.LM_SERVE, int(m7.LM_SERVE_BUDGET_S // (p + d)))) if serve else 0
    est = TASK_OVERHEAD_S + (frames + warmup) * (p + d) + (p + m7.LM_GEN * d) + m7.LM_LOAD_S + n_serve * (p + d + 0.2)
    window, extra, by_mode = frames * (p + d), {}, []
    if hot:
        n_p, n_d = m7.lm_hot_frames(p), m7.lm_hot_frames(d)
        frames, window = max(n_p, n_d), n_p * p + n_d * d
        est = TASK_OVERHEAD_S + warmup * (p + d) + window + (p + m7.LM_GEN * d) + m7.LM_LOAD_S + n_serve * (p + d + 0.2)
        by_mode, extra = ["--frames-by-mode", f"prefill={n_p},decode={n_d}"], {"lm_frames_by_mode": {"prefill": n_p, "decode": n_d}}
    a = ["--task", "lm", "--model", f"hf-config:{stem}", "--sampler", "monsoon", "--perf-counters", "on", "--holdout", "none", "--threads", "4",
         "--seq", str(seq), "--gen", str(m7.LM_GEN), "--quant", quant, "--cpu-mhz", str(mhz), "--fan", "full", "--frames", str(frames), *by_mode,
         "--warmup", str(warmup), "--no-bench", "--serve", str(n_serve), *(["--serve-gap-ms", "200"] if serve else []), "--layer-hooks", "off",
         "--sysfs-period-s", m3.SYSFS_PERIOD_S]
    return {**m5._row(f"{prefix}_{stem}_{m7.QSHORT[quant]}_s{seq}_{mhz}_r{r:02d}", family, f"lm_{stem}", mhz, r, a),
            "est_s": round(est, 1), "measured_window_s": round(window, 1), "lm_serve": n_serve, **extra, "timeout_s": _timeout(est)}


# ---- mission profiles ----------------------------------------------------------------------------------------------------
def _idle(s):
    return {"kind": "idle", "duration_s": s}


def _load(model, imgsz):
    return {"kind": "load", "model": model, "imgsz": imgsz}


def _infer(model, n, gap=0.0):
    return {"kind": "infer", "model": model, "n_images": n, "gap_s": gap}


def _gen(stem, p, n, requests=1, gap=None):
    return {"kind": "generate", "model": f"hf-config:{stem}", "prompt_tokens": p, "new_tokens": n, "requests": requests,
            **({"gap_s": gap} if gap is not None else {})}


def _rep(times, *phases):
    return {"kind": "repeat", "times": times, "phases": list(phases)}


def profile8(name: str, target: str = SINK) -> dict:
    """The run-time profile `name` (P7-1). Only M3A carries `target`, its radio tx sink."""
    tv = lambda m: f"torchvision:{m}"       # noqa: E731
    phases = {
        "M3A": [_idle(60), {"kind": "camera", "duration_s": 60, "fps": 15}, _load(tv("mobilenet_v3_large"), 224),
                _rep(4, _infer(tv("mobilenet_v3_large"), 50, 0.2), {"kind": "radio", "duration_s": 30, "mode": "tx", "target": target, "mbps": 5},
                     {"kind": "camera", "duration_s": 30, "fps": 5}),
                {"kind": "radio", "duration_s": 60, "mode": "idle"}, _idle(60)],
        "M3B": [_idle(120), _load(tv("swin_t"), 224), _rep(10, _infer(tv("swin_t"), 60), _idle(120)), _load(tv("vit_b_16"), 224),
                _rep(6, _infer(tv("vit_b_16"), 20, 0.5), _idle(60)), _idle(120)],
        "M3C": [_idle(60), _load("yolo11s.pt", 640), _rep(8, _infer("yolo11s.pt", 15), _idle(20)), _load(tv("resnet50"), 224),
                _infer(tv("resnet50"), 150, 0.3), _load(tv("efficientnet_b0"), 224), _infer(tv("efficientnet_b0"), 100), _idle(90)],
        "G1": [_idle(60), _rep(6, _gen("danube3-500m", 256, 64), _idle(20)), _idle(60)],
        "G2": [_idle(30), _rep(3, _gen("gemma-3-1b", 128, 32), _idle(30)), _idle(120)],
        "G3": [_idle(30), _gen("llama-160m", 256, 128, requests=3, gap=5), _idle(60)],
    }[name]
    return {"name": name, "phases": phases}


PROFILES = ("M3A", "M3B", "M3C", "G1", "G2", "G3")


def profiles8(names=PROFILES) -> dict[str, dict]:
    """The profiles `names` (default all six); M3A's radio target is R7_RADIO_TARGET (never the recorder host, as
    matrix_v7.radio_target), read only when M3A is among them (Ruling 71: m3 and lmgen need no target)."""
    t = m7.radio_target() if "M3A" in names else SINK
    return {n: profile8(n, t) for n in names}


def _items(name: str) -> list[dict]:
    return m5.src_mission.expand(profile8(name))


def _est_ms_2400(model: str, imgsz: int) -> float:
    """2400 MHz latency (ms) of a mission model: YOLO from matrix_v6.YOLO_MS, torchvision from the probed tables, then the P7-1 estimates."""
    if model.endswith(".pt"):
        return m6.YOLO_MS[model]
    key = (model.split(":", 1)[1], imgsz)
    if key in m4.PROBED_MS:
        return m4.PROBED_MS[key]
    return next(EST_MS[u] for u, mod, _, sz, _, v, _ in LOCKBOX6 if mod == model and sz == imgsz and not v)


def mission_est8(items: list[dict], mhz: int, quant: str = "fp32") -> float:
    """Phase time of an expanded profile in s: idle / camera / radio durations, 30 s per load, infer phases at the 2400 MHz latency x
    2400 / mhz plus gaps, generate phases R x (P x prefill_s per token + N x decode_s) + R x gap from LM_EST at the cell's `quant`."""
    total, imgsz = 0.0, {}
    for it in items:
        k = it["kind"]
        if k in ("idle", "camera", "radio"):
            total += it["duration_s"]
        elif k == "load":
            imgsz[it["model"]] = int(it["imgsz"])
            total += 30.0
        elif k == "infer":
            total += it["n_images"] * (_est_ms_2400(it["model"], imgsz[it["model"]]) * 2400.0 / mhz / 1000.0 + it.get("gap_s", 0.0))
        else:
            p, d = lm_times8(it["model"].split(":", 1)[1], quant, 128, mhz)
            R = int(it.get("requests", 1))
            total += R * (it["prompt_tokens"] * p / 128.0 + it["new_tokens"] * d) + R * it.get("gap_s", 0.0)
    return total


def mission_args8(name: str, mhz: int, radio: bool) -> list[str]:
    """The first loaded model of the profile as --model (YOLO or torchvision, as matrix_v5._primary), one frame, no serve block."""
    items = _items(name)
    load = next(it for it in items if it["kind"] == "load")
    a = args8(_cfg_of(load["model"], int(load["imgsz"]), mhz), "", 1)
    for flag in ("--serve", "--serve-gap-ms"):
        i = a.index(flag)
        del a[i:i + 2]
    return a + ["--mission", f"{MOUNT}/{name}.json"] + (["--allow-wifi"] if radio else [])


def generate_args8(g: tuple) -> list[str]:
    """run.py arguments of generate mission `g` = (profile, MHz, stem, quant, seq, gen): the LM is the cell's primary task, no measured loop."""
    name, mhz, stem, quant, seq, gen = g
    return ["--task", "lm", "--model", f"hf-config:{stem}", "--quant", quant, "--seq", str(seq), "--gen", str(gen), "--cpu-mhz", str(mhz),
            "--fan", "full", "--sampler", "monsoon", "--perf-counters", "on", "--holdout", "none", "--threads", "4", "--frames", "1",
            "--warmup", "2", "--no-bench", "--layer-hooks", "off", "--sysfs-period-s", m3.SYSFS_PERIOD_S, "--mission", f"{MOUNT}/{name}.json"]


HF_CONFIG_DIR = m5.HERE.parent / "data" / "hf_configs"


def max_positions(stem: str) -> int | None:
    """max_position_embeddings of data/hf_configs/<stem>.json (the runtime's limit on prompt + new tokens), or None when the config has none.
    A missing file is a ValueError (main exits 2 with this message, Ruling 71)."""
    path = HF_CONFIG_DIR / f"{stem}.json"
    if not path.is_file():
        raise ValueError(f"no HF config {path} (every generate model is a file stem in data/hf_configs)")
    cfg = json.loads(path.read_text())
    return cfg.get("max_position_embeddings")


def check_generate_row(row: dict, profile: dict) -> None:
    """Ruling 68a: the checks the runtime makes of every generate phase of `profile` (repeats included): model == the row's --model
    (mission_profile._generate_phase), 1 <= prompt_tokens <= --seq, new_tokens >= 1 and prompt_tokens + new_tokens <=
    max_position_embeddings (TokenLMTask.generate_request). prompt + new <= --seq is NOT a runtime rule (each request has its own cache)."""
    a = row["args"]
    model, seq = a[a.index("--model") + 1], int(a[a.index("--seq") + 1])
    for it in m5.src_mission.expand(profile):
        if it["kind"] != "generate":
            continue
        P, N, where = it["prompt_tokens"], it["new_tokens"], f"Ruling 68a: {row['cell_id']}: generate phase {it['label']}"
        if it["model"] != model:
            raise ValueError(f"{where} model {it['model']!r} is not the row's --model {model!r}")
        if not 1 <= P <= seq:
            raise ValueError(f"{where} prompt_tokens {P} is outside 1..--seq ({seq})")
        if N < 1:
            raise ValueError(f"{where} new_tokens {N} must be >= 1")
        maxpos = max_positions(model.split(":", 1)[1])
        if maxpos and P + N > maxpos:
            raise ValueError(f"{where} prompt_tokens {P} + new_tokens {N} exceeds max_position_embeddings {maxpos}")


def mission_row(name: str, mhz: int, radio: bool, r: int) -> dict:
    est = TASK_OVERHEAD_S + mission_est8(_items(name), mhz)
    return {**m5._row(f"mission3_{name}_{mhz}_r{r:02d}", "mission3", f"mission_{name}", mhz, r, mission_args8(name, mhz, radio)),
            "est_s": round(est, 1), "timeout_s": _timeout(est)}


def lmgen_rows(check: bool = True) -> list[dict]:
    rows = []
    for g in GENERATE:
        name, mhz, stem, quant, seq, gen = g
        est = TASK_OVERHEAD_S + m7.LM_LOAD_S + mission_est8(_items(name), mhz, quant)
        row = {**m5._row(f"lmgen_{name}_{mhz}_r00", "lmhold", f"mission_{name}", mhz, 0, generate_args8(g)), "est_s": round(est, 1),
               "timeout_s": _timeout(est)}
        if check:
            check_generate_row(row, profile8(name))
        rows.append(row)
    return rows


# ---- assembly ------------------------------------------------------------------------------------------------------------
def cells(group: str, seed: int = SEED, timing_dir=None, substitute=(), drop=(), notes: list | None = None) -> list[dict]:
    """Manifest rows of one group (rounds of one repeat each, shuffled per round). `notes` collects the lines main() prints."""
    notes = [] if notes is None else notes
    if group not in GROUPS:
        raise ValueError(f"unknown group {group!r}; valid: {list(GROUPS)}")
    bad = [i for i in substitute if i not in SUBSTITUTES]
    if bad:
        raise ValueError(f"no pre-registered substitute for {bad}; valid: {sorted(SUBSTITUTES)}")
    known = {c[0] for c in LOCKBOX6} | {h[0] for h in LM_HOLDOUT}
    if set(drop) - known:
        raise ValueError(f"unknown configuration id(s) to drop: {sorted(set(drop) - known)}")
    img, lm = load_timings(timing_dir) if timing_dir else ({}, {})
    for kind, ids in (("substitute", substitute), ("drop", drop)):
        notes += [f"{kind} {i}" + (f": {SUBSTITUTES[i]}" if kind == "substitute" else "") for i in ids]
    units = []                                    # (builder(r) -> row, repeats)
    if group == "l6":
        for uid, model, short, imgsz, mhz, variant, _ in LOCKBOX6:
            if uid in drop:
                continue
            est, change = EST_MS[uid], None
            if uid in substitute:
                (model, short, imgsz, mhz, variant), est, change = SUBSTITUTES[uid], SUBSTITUTE_EST_MS[uid], f"substitute {uid}"
            t = img.get((model, imgsz, QUANT_OF[variant], mhz))
            if timing_dir and t is None:
                notes.append(f"no timing file for {uid} {short} {imgsz} @{mhz} ({QUANT_OF[variant]}): estimate {est * 2400.0 / mhz:.0f} ms")
            units.append((lambda r, a=(uid, model, short, imgsz, mhz, variant, est, t, change): l6_row(*a[:7], r, *a[7:]), REPEATS[group]))
    elif group == "lmh":
        for uid, stem, quant, seq, mhz in LM_HOLDOUT:
            if uid in drop:
                continue
            tp, td = (lm.get((f"hf-config:{stem}", quant, seq, mhz, m)) for m in ("prefill", "decode"))
            times = (tp, td) if tp and td else None
            if timing_dir and times is None:
                notes.append(f"no timing file for {uid} {stem} {quant} s{seq} @{mhz}: estimate prefill {lm_times8(stem, quant, seq, mhz)[0]:.2f} s, "
                             f"decode {lm_times8(stem, quant, seq, mhz)[1]:.3f} s")
            hot = is_hot(quant, mhz)
            units.append((lambda r, a=(stem, quant, seq, mhz), hot=hot, times=times, uid=uid:
                          {**lm_row8(*a, r, hot=hot, serve=not hot, times=times), "p7_id": uid}, REPEATS[group]))
    elif group in ("m3", "m3-radio"):
        units = [(lambda r, a=(n, mhz, radio): mission_row(*a, r), REPEATS[group]) for n, mhz, radio in MISSION3 if radio == (group == "m3-radio")]
    else:
        return lmgen_rows()
    rng = random.Random(f"{seed}:{group}")
    rows = []
    for r in range(REPEATS[group]):
        order = list(units)
        rng.shuffle(order)
        rows += [fn(r) for fn, _ in order]
    return rows


def _group_profiles(group: str) -> list[str]:
    return {"m3": ["M3B", "M3C"], "m3-radio": ["M3A"], "lmgen": [g[0] for g in GENERATE]}.get(group, [])


def _profile_current(name: str) -> bool:
    """host/missions/<name>.json exists and equals profile8 (M3A with the radio target it carries)."""
    path = m5.profile_path(name)
    if not path.exists():
        return False
    have = json.loads(path.read_text())
    tx = [ph["target"] for ph in m5.src_mission.expand(have) if ph["kind"] == "radio" and ph["mode"] == "tx"]
    return have == profile8(name, tx[0] if tx else SINK)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("group", choices=GROUPS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--timing-dir", help="directory of r7-timing-1 files (the timing day): frames and LM per-mode counts from their means")
    ap.add_argument("--substitute", action="append", default=[], metavar="ID", help="l6: swap in the pre-registered substitute of ID (repeatable)")
    ap.add_argument("--drop", action="append", default=[], metavar="ID", help="l6 / lmh: drop configuration ID (repeatable)")
    ap.add_argument("--write-profiles", action="store_true", help="write this group's mission profiles to host/missions/ first")
    a = ap.parse_args(argv)
    try:
        names = _group_profiles(a.group)
        if a.group == "m3-radio":
            m7.radio_target()                           # the M3A cells send to it: a missing / recorder target refuses before anything is written
        notes: list = []
        rows = cells(a.group, a.seed, a.timing_dir, a.substitute, a.drop, notes)      # every validation (Ruling 68a ...) before any write
        profs = profiles8(names) if a.write_profiles else {}
        for p in profs.values():
            m5.src_mission.validate(p)
        for n, p in profs.items():
            m5.profile_path(n).write_text(json.dumps(p, indent=1) + "\n")
    except ValueError as e:
        print(f"error: {e}")
        return 2
    for n in notes:
        print(n)
    stale = [n for n in _group_profiles(a.group) if not _profile_current(n)]
    if stale:
        print(f"missing or stale mission profiles {stale}: run with --write-profiles (and commit/sync them to the Pi)")
        return 2
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(rows)} cells, est {sum(r['est_s'] for r in rows) / 3600:.1f} h -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
