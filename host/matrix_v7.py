#!/usr/bin/env python3
"""Pre-registered cell plan of the R7 collection (docs/review/ R7 plan of record): quantization, LLMs, peripherals.

Purpose: TRAINING data for the R7 models (int8 / fp16 / bf16 variants, causal LMs, camera and Wi-Fi radio phase power).
Everything here is fitted on; nothing here is a holdout. Lockbox 6 is NOT defined in this module (it is pre-registered
separately, before any R7 model is frozen).

Groups, each its own manifest (experiment.py run --manifest ...); rounds hold one repeat of every configuration, shuffled
per round with a fixed seed:
  r7q        torchvision int8-static (resnet18, resnet50, mobilenet_v2, mobilenet_v3_large, googlenet, shufflenet_v2_x1_0)
             at 1500 / 2000 / 2400 MHz (Ruling 37: the 1500 MHz units restore the spec's Phase 3 counts; one clock leaves the
             int8 x clock power interaction unidentifiable); the fp32 twins of those (model, clock) pairs that no earlier matrix
             measured hooks-off at 224 px (computed in twins(), checked against EXPECTED_TWINS); YOLO int8-static (yolov8n,
             yolov8s, yolo12n) at 2000 / 2400; int8-dynamic for vit_b_16, vit_b_32, swin_t, swin_s at 1500 / 2400; fp16 for
             resnet18, mobilenet_v2, yolo11n, efficientnet_b0 (2400); new sizes vit_b_16 at 288 / 384 and swin_t at 288 at
             1500 / 2400. 2 repeats.
  r7lm       SmolLM2-135M, SmolLM2-360M, gemma-3-270m, Qwen2.5-0.5B, TinyLlama-1.1B (hf-config:<stem>, random weights):
             fp32 and int8-dynamic at seq 32 / 128 / 512 at 2400 MHz and seq 128 at 1500 / 2000; 2 repeats; plus 4 bf16 probe
             cells (SmolLM2-135M and Qwen2.5-0.5B, seq 128, 2400, 2 repeats).
  r7lm-probe two cells to run FIRST (TinyLlama fp32 seq 512 and Qwen int8-dynamic seq 512 at 2400): they size the largest
             cells before the full group is committed to the rig.
  r7lm-hot   the 15 hot LM units (fp32, 2400 MHz: 5 models x seq 32 / 128 / 512) x 2 repeats = 30 cells, ids r7lmh_*, family r7lm,
             with per-mode frame counts (Ruling 43, below).
  r7p        camera at 5 / 15 / 30 fps x 1500 / 2400 MHz x 2 repeats (12 cells) and 6 duty-cycle camera+infer missions (18
             cells); Wi-Fi stays OFF (README 4.8). Needs no radio target. All are run.py --mission cells (profiles(),
             phases of src/mission_profile.py).
  r7p-radio  Wi-Fi radio idle-associated and tx at 1 / 5 / 20 Mbit/s at 2400 x 2 repeats (8 cells, --allow-wifi). Ruling 31:
             its own group, contiguous and shuffled only within itself, so the operator runs it as ONE session with Wi-Fi
             on and the 18 r7p cells never see wlan0 power; only this group needs R7_RADIO_TARGET.

Rulings applied (controller, 2026-12-02):
  * Ruling 28: vit_b_16 is NOT in the fp16 group (eager fp16 ViT-B/16 on the Pi 5 takes ~100 s per frame, 200x fp32); fp16
    is kept for resnet18, mobilenet_v2, yolo11n and efficientnet_b0 (4 models x 2 repeats = 8 cells at 2400).
  * Ruling 30: the runtime executes mission phases sequentially, so "capture while infer" is expressed as DUTY-CYCLE
    profiles: repeat [camera burst, infer N images]. Truly concurrent camera + inference is not measured here (a known gap
    of the pre-registration); the cells are named r7p_duty_*, never "concurrent".
  * LM model ids are hf-config:<stem> with lowercase stems; torchvision int8-static needs no --quant-weights (YOLO only:
    models/<model>_int8s.pt from tools/quantize_yolo.py, which must exist on the Pi for yolov8n, yolov8s and yolo12n).
  * Radio tx target (Ruling 35): never the EliteBook (192.168.0.11, the Monsoon recorder), and never anything on the Ethernet
    lab LAN: a sink there is routed over eth0 whether or not Wi-Fi is associated, and the cell would record Ethernet transmit.
    The sink must be reachable ONLY through the access point (for example a host on the AP's own subnet). The operator sets
    R7_RADIO_TARGET=host:port of it; src/mission_profile.py binds the socket to wlan0 and records wlan0 state, SSID, egress
    device and the per-interface tx byte deltas (run_meta radio_links / radio_link_fault); generating r7p without it (or with the recorder address) raises.
    The radio profiles embed that target, so they are written by `matrix_v7.py r7p --write-profiles` and committed/synced
    like src/ only if the operator chooses (the committed profiles are the camera and duty ones).
  * "Not in the R6 table" = not measured as fp32, hooks off, 224 px at that clock by matrix_v3 .. matrix_v6.

Cell durations. Image cells: frames as matrix_v4 (ceil(12 s / latency) in [30, 300]; new sizes use estimated latencies).
LM cells: a frame is one prefill AND one decode step (both modes are measured, `frames` each). Rule: frames =
clip(floor(LM_WINDOW_S / (prefill_s + decode_s)), 5, 50) from the 2400 MHz Pi timings below scaled by seq/128, by clock and by
quantization, so the measured window is <= 150 s (5 frames at least; TinyLlama fp32 seq 512 hits that floor); M9 then raises it
until the shorter mode (decode, usually) measures >= 12 s, bounded by LM_CELL_BUDGET_S, and --warmup is the pass count that covers
>= 10 s (never below 2). The LM serve block is n_serve = max(1, min(LM_SERVE, floor(LM_SERVE_BUDGET_S / (prefill_s + decode_s)))) back-to-back requests
(LM_SERVE_BUDGET_S = 30 s, 200 ms gap; controller Ruling 42): ten ~17 s TinyLlama fp32 seq-512 requests ran 3 minutes, heated the SoC to
80-85 C and tripped the soft-temperature throttle (0xe0008) plus arm-clock dips, failing the cell's acceptance; the serve phase is not
used by analytics/lm.py, so a short block loses nothing. Hot cells (Ruling 43; group r7lm-hot): fp32 GEMM prefill at 2400 MHz heats the Pi 5
past the 80 C firmware soft limit (get_throttled 0xe0008) and to the 85 C abort inside the 38-132 s prefill windows one shared count gives
(r7lm smollm2-135m / 360m fp32 s512 2400 aborted at 85.35 C; decode cools the SoC), so each mode gets its own count through run.py
--frames-by-mode: n = max(2, min(floor(30 s / t), max(5, ceil(12 s / t)))) for t = prefill_s or decode_s, i.e. the M9 12 s floor with at
least 5 frames, capped at LM_HOT_MODE_S = 30 s, never under 2 frames. Warm-up and the serve block are unchanged. For these 15 units the r7lmh
cells are the measurement of record; r7lm cells of the same units are exploratory whether they passed or not (the class was chosen before
seeing their outcome). Other quantizations and clocks (int8-dynamic at 2400 stayed <= 72 C, fp32 at 2000 peaked at 63 C) keep r7lm sizing. Serve-less hot cells (Ruling 48; group r7lm-hot-noserve, ids r7lmhn_*, family r7lm, --units stem:seq,... required, fp32 at 2400 MHz, 2 repeats
each): r7lmh_qwen2.5-0.5b_fp32_s512_2400_r00 failed acceptance twice in its Ruling 42 serve block (one arm clock reading at 2366 MHz; throttle bits
0xf0008) after clean prefill and decode windows, and acceptance checks every context row. The serve block adds thermal risk to the hottest units and
no data, so these cells run --serve 0 (no serve gap, lm_serve 0, est_s without the serve term) with every other argument equal to the hot row. For
the listed units the r7lmhn cells are the measurement of record. Serve-less LM cells carry no serve phase, and nothing in the analytics uses it
(analytics/lm.py fits prefill and decode from the mode windows). est_s counts serve requests as prefill + decode and the oracle's uncropped generation (M11). Rig time assumes TASK_OVERHEAD_S = 150 s per cell (pinning, fan wait,
baselines A/B, sync pulses, model load, cool-down; matrix_v6 budgets 90 s in-run on top of the phases).

Usage: uv run python matrix_v7.py {r7q,r7lm,r7lm-probe,r7lm-hot,r7p,r7p-radio} --out ../runs/v7/<group>.jsonl [--write-profiles]
       uv run python matrix_v7.py r7lm-hot-noserve --units qwen2.5-0.5b:512[,stem:seq...] --out ../runs/v7/<file>.jsonl
"""
import argparse
import json
import math
import os
import random
from pathlib import Path

import matrix_v3 as m3
import matrix_v4 as m4
import matrix_v5 as m5
import matrix_v6 as m6

SEED = 20261203
REPEATS = 2
GROUPS = ("r7q", "r7lm", "r7lm-probe", "r7lm-hot", "r7p", "r7p-radio")
NOSERVE_GROUP = "r7lm-hot-noserve"    # Ruling 48: CLI-only (needs --units), so it is not in GROUPS / cells()
TASK_OVERHEAD_S = 150.0
TIMEOUT_FLOOR_S = 900
Cfg = m4.Cfg
MOUNT = "host/missions"
RECORDER_HOST = "192.168.0.11"      # the EliteBook running the Monsoon recorder: never a radio target
RADIO_TARGET_ENV = "R7_RADIO_TARGET"

# ---- r7q -------------------------------------------------------------------------------------------------------------
# estimated 2400 MHz latencies (ms) of the new ViT / Swin sizes, scaled from the probed 224 px values by token count
# (attention grows faster than linear, hence the larger 384 factor); only the frame count depends on them
NEW_SIZE_MS = {("vit_b_16", 288): 1100.0, ("vit_b_16", 384): 2300.0, ("swin_t", 288): 355.0}
PROBED_MS = {**m4.PROBED_MS, **NEW_SIZE_MS}      # local merge: matrix_v4's tables are not mutated by this module
TV_INT8S = ("resnet18", "resnet50", "mobilenet_v2", "mobilenet_v3_large", "googlenet", "shufflenet_v2_x1_0")
YOLO_INT8S = ("yolov8n", "yolov8s", "yolo12n")
INT8D = ("vit_b_16", "vit_b_32", "swin_t", "swin_s")
FP16_TV = ("resnet18", "mobilenet_v2", "efficientnet_b0")      # + yolo11n; vit_b_16 dropped (ruling 28)
NEW_SIZES = (("vit_b_16", 288), ("vit_b_16", 384), ("swin_t", 288))
Q_CLOCKS = (2000, 2400)           # YOLO int8-static
TV_Q_CLOCKS = (1500, 2000, 2400)  # torchvision int8-static and their fp32 twins (Ruling 37: one clock cannot identify int8 x clock)
VIT_Q_CLOCKS = (1500, 2400)       # int8-dynamic ViT / Swin and the new ViT sizes
# the fp32 224 px (model, mhz) cells still missing after v3..v6 (pinned by a test, so a change in the older matrices shows up)
EXPECTED_TWINS = [("googlenet", 1500), ("googlenet", 2400), ("mobilenet_v2", 1500), ("mobilenet_v2", 2000),
                  ("mobilenet_v3_large", 1500), ("mobilenet_v3_large", 2000), ("resnet50", 2000), ("resnet50", 2400)]


def measured_fp32() -> set:
    """(torchvision name, imgsz, mhz) of every fp32 hooks-off torchvision configuration of matrix_v3 .. matrix_v6."""
    out = set()
    for c in m3.CALIBRATION + m3.ADDITIONS + m3.LOCKBOX2:
        if m3.is_tv(c.model) and c.hooks == "off":
            out.add((c.model[3:], c.imgsz, c.mhz))
    for c in m4.DEPLOY + m4.LOCKBOX3 + m5.TRAIN + m5.LOCKBOX4 + m6.LOCKBOX5:
        if m3.is_tv(c.model) and not c.variant:
            out.add((c.model[3:], c.imgsz, c.mhz))
    return out


def twins() -> list[tuple[str, int]]:
    have = measured_fp32()
    return sorted(((m, mhz) for m in TV_INT8S for mhz in TV_Q_CLOCKS if (m, 224, mhz) not in have), key=lambda t: (t[0], t[1]))


def _frames(c: Cfg) -> int:
    """matrix_v4.frames with the estimated latencies of the new sizes."""
    if m3.is_tv(c.model):
        return max(30, min(300, math.ceil(12000.0 / PROBED_MS[(c.model[3:], c.imgsz)])))
    return m4.frames(c)


def _args(c: Cfg, variant: str) -> list[str]:
    """matrix_v4.args_for; for a size m4 has no latency for, built at 224 px and patched to the size and frame count."""
    key = (c.model[3:], c.imgsz)
    if not m3.is_tv(c.model) or key in m4.PROBED_MS:
        return list(m4.args_for(Cfg(c.model, c.imgsz, c.mhz, variant=variant)))
    a = list(m4.args_for(Cfg(c.model, 224, c.mhz, variant=variant)))
    a[a.index("--imgsz") + 1] = str(c.imgsz)
    a[a.index("--frames") + 1] = str(_frames(c))
    return a


def _tv_est_s(c: Cfg) -> float:
    ms = PROBED_MS[(c.model[3:], c.imgsz)] if m3.is_tv(c.model) else 150.0 * (2.0 if c.model.endswith("s") else 1.0)
    n = _frames(c)
    return TASK_OVERHEAD_S + (n + 10) * ms * 2400.0 / c.mhz / 1000.0 + 10 * 0.2 + 10 * ms / 1000.0


def _q_row(c: Cfg, variant: str, r: int) -> dict:
    """One r7q row. `variant` is the cell-id tag ("", "int8s", "int8d", "fp16"); the run.py arguments come from matrix_v4
    (YOLO int8s and any fp16 through its own variants, torchvision int8 by an explicit --quant)."""
    tv = m3.is_tv(c.model)
    native = variant == "fp16" or (variant == "int8s" and not tv)
    a = _args(c, variant if native else "")
    if variant == "int8s" and tv:
        a += ["--quant", "int8-static"]          # torchvision self-calibrates: no --quant-weights
    elif variant == "int8d":
        a += ["--quant", "int8-dynamic"]
    return {**m5._row(m4.cell_id(Cfg(c.model, c.imgsz, c.mhz, variant=variant), r, "r7q"), "r7q", m4.model_key(c.model),
                      c.mhz, r, a), "est_s": round(_tv_est_s(c), 1)}


def _q_units() -> list:
    u = []
    for m in TV_INT8S:
        for mhz in TV_Q_CLOCKS:
            u.append((Cfg(f"tv:{m}", 224, mhz), "int8s"))
    u += [(Cfg(f"tv:{m}", 224, mhz), "") for m, mhz in twins()]
    u += [(Cfg(m, 640, mhz), "int8s") for m in YOLO_INT8S for mhz in Q_CLOCKS]
    u += [(Cfg(f"tv:{m}", 224, mhz), "int8d") for m in INT8D for mhz in VIT_Q_CLOCKS]
    u += [(Cfg(f"tv:{m}", 224), "fp16") for m in FP16_TV] + [(Cfg("yolo11n", 640), "fp16")]
    u += [(Cfg(f"tv:{m}", s, mhz), "") for m, s in NEW_SIZES for mhz in VIT_Q_CLOCKS]
    return u


# ---- r7lm ------------------------------------------------------------------------------------------------------------
LM_STEMS = ("smollm2-135m", "smollm2-360m", "gemma-3-270m", "qwen2.5-0.5b", "tinyllama-1.1b")
# Pi 5 timings at 2400 MHz, seq 128, fp32 (s): smollm2-135m and gemma-3-270m measured 2026-12-02; the others scaled by
# parameter count from smollm2-135m (360 M, 494 M, 1100 M vs 135 M)
LM_TIMES = {"smollm2-135m": (0.6, 0.31), "gemma-3-270m": (1.06, 0.57), "smollm2-360m": (1.6, 0.83),
            "qwen2.5-0.5b": (2.2, 1.13), "tinyllama-1.1b": (4.9, 2.5)}
# (prefill, decode) factors vs fp32: decode measured on smollm2-135m (0.084 / 0.31, 0.059 / 0.31); the prefill factor of
# int8-dynamic is an assumption (0.6), bf16 prefill is taken as fp32 (conservative)
LM_QUANT = {"fp32": (1.0, 1.0), "int8-dynamic": (0.6, 0.27), "bf16": (1.0, 0.19)}
QSHORT = {"fp32": "fp32", "int8-dynamic": "int8d", "bf16": "bf16"}
LM_WINDOW_S = 150.0
LM_MODE_WINDOW_S = 12.0      # M9: every mode's measured window is at least this long (as the image cells' 12 s)
LM_WARMUP_S = 10.0           # M9: warm-up of at least this long (run.py --warmup counts passes, so passes = ceil(10 s / (prefill + decode)))
LM_CELL_BUDGET_S = 400.0     # M9: bound on the measured window (frames x (prefill + decode)) of one cell
LM_MAX_FRAMES = 250
LM_GEN = 32
LM_LOAD_S = 30.0       # model build + first calls, s (rig-time estimate only)
LM_SERVE = 10
LM_SERVE_BUDGET_S = 30.0   # Ruling 42: the serve block is at most this long (back-to-back requests heat the SoC)
# Ruling 43: a hot cell (fp32 at 2400 MHz) gives each mode its own frame count (run.py --frames-by-mode) because fp32 GEMM prefill
# at 2400 MHz heats the SoC past the 80 C soft limit inside the 38-132 s windows the shared count gives, while decode cools it.
LM_HOT_MODE_S = 30.0         # per-mode measured-window cap of a hot cell
LM_HOT_MIN_FRAMES = 2
LM_CLOCKS_SEQ = ((2400, 32), (2400, 128), (2400, 512), (1500, 128), (2000, 128))
BF16_STEMS = ("smollm2-135m", "qwen2.5-0.5b")


def lm_times(stem: str, quant: str, seq: int, mhz: int) -> tuple[float, float]:
    """Estimated (prefill_s, decode_s per token) at this seq, quantization and clock."""
    p, d = LM_TIMES[stem]
    fp, fd = LM_QUANT[quant]
    k = 2400.0 / mhz
    return p * seq / 128.0 * fp * k, d * fd * k


def lm_hot_frames(t: float) -> int:
    """Ruling 43: frames of one mode (t s per frame) in a hot cell: the M9 12 s floor with >= 5 frames, capped at 30 s, never < 2."""
    return max(LM_HOT_MIN_FRAMES, min(int(LM_HOT_MODE_S // t), max(5, math.ceil(LM_MODE_WINDOW_S / t))))


def lm_row(stem: str, quant: str, seq: int, mhz: int, r: int, prefix: str = "r7lm", family: str = "r7lm",
           hot: bool = False, serve: bool = True) -> dict:
    if not serve and not hot:                                                                  # Ruling 48: only the hot class drops it
        raise ValueError("serve=False is defined for hot cells only (hot=True)")
    p, d = lm_times(stem, quant, seq, mhz)
    frames = max(5, int(LM_WINDOW_S // (p + d)), math.ceil(LM_MODE_WINDOW_S / min(p, d)))     # M9: the shorter mode's window >= 12 s
    frames = max(5, min(LM_MAX_FRAMES, frames, int(LM_CELL_BUDGET_S // (p + d))))            # ... within the per-cell budget
    warmup = max(2, math.ceil(LM_WARMUP_S / (p + d)))                                          # M9: >= 10 s of warm-up
    # M11: serve requests are prefill + decode; the oracle runs a real uncropped generation (prompt prefill + --gen decode steps)
    n_serve = max(1, min(LM_SERVE, int(LM_SERVE_BUDGET_S // (p + d)))) if serve else 0        # Ruling 42: sized by time; 48: none
    est = (TASK_OVERHEAD_S + (frames + warmup) * (p + d) + (p + LM_GEN * d) + LM_LOAD_S + n_serve * (p + d + 0.2))
    window, extra, by_mode = frames * (p + d), {}, []
    if hot:                                                                                    # Ruling 43: per-mode counts
        n_p, n_d = lm_hot_frames(p), lm_hot_frames(d)
        frames, window = max(n_p, n_d), n_p * p + n_d * d                                      # --frames is only the nominal count
        est = (TASK_OVERHEAD_S + warmup * (p + d) + window + (p + LM_GEN * d) + LM_LOAD_S + n_serve * (p + d + 0.2))
        by_mode, extra = ["--frames-by-mode", f"prefill={n_p},decode={n_d}"], {"lm_frames_by_mode": {"prefill": n_p, "decode": n_d}}
    a = ["--task", "lm", "--model", f"hf-config:{stem}", "--sampler", "monsoon", "--perf-counters", "on",
         "--holdout", "none", "--threads", "4", "--seq", str(seq), "--gen", str(LM_GEN), "--quant", quant,
         "--cpu-mhz", str(mhz), "--fan", "full", "--frames", str(frames), *by_mode, "--warmup", str(warmup), "--no-bench",
         "--serve", str(n_serve), *(["--serve-gap-ms", "200"] if serve else []), "--layer-hooks", "off", "--sysfs-period-s", m3.SYSFS_PERIOD_S]
    return {**m5._row(f"{prefix}_{stem}_{QSHORT[quant]}_s{seq}_{mhz}_r{r:02d}", family, f"lm_{stem}", mhz, r, a),
            "est_s": round(est, 1), "measured_window_s": round(window, 1), "lm_serve": n_serve, **extra,
            "timeout_s": max(TIMEOUT_FLOOR_S, math.ceil(1.5 * est))}


def noserve_cells(units: list, seed: int = SEED) -> list[dict]:
    """Ruling 48: r7lmhn_* rows, (stem, seq) units x REPEATS, fp32 at 2400 MHz, hot sizing, no serve block; rounds shuffled like cells()."""
    rng = random.Random(f"{seed}:r7lm-hot-noserve")
    rows = []
    for r in range(REPEATS):
        order = list(units)
        rng.shuffle(order)
        rows += [lm_row(s, "fp32", seq, 2400, r, "r7lmhn", "r7lm", hot=True, serve=False) for s, seq in order]
    return rows


def parse_noserve_units(text: str) -> list:
    """'stem:seq[,stem:seq...]' -> [(stem, seq)]; ValueError (the CLI exits 2) on an empty list, unknown stem / seq or a duplicate."""
    seqs = sorted({seq for _, seq in LM_CLOCKS_SEQ})
    out = []
    for tok in text.split(","):
        stem, _, sq = tok.strip().partition(":")
        if stem not in LM_STEMS:
            raise ValueError(f"unknown LM stem {stem!r} in {tok!r}; valid: {list(LM_STEMS)}" if tok.strip() else "empty unit in --units")
        if not sq.isdigit() or int(sq) not in seqs:
            raise ValueError(f"unknown seq {sq!r} in {tok!r}; valid: {seqs}")
        if (stem, int(sq)) in out:
            raise ValueError(f"duplicate unit {tok!r}")
        out.append((stem, int(sq)))
    return out


def _lm_units() -> list:
    u = [(s, q, seq, mhz, REPEATS) for s in LM_STEMS for q in ("fp32", "int8-dynamic") for mhz, seq in LM_CLOCKS_SEQ]
    return u + [(s, "bf16", 128, 2400, REPEATS) for s in BF16_STEMS]


# ---- r7p -------------------------------------------------------------------------------------------------------------
CAMERA_FPS = (5, 15, 30)
CAMERA_CLOCKS = (1500, 2400)
CAMERA_S = 60
RADIO_S = 60
RADIO_MBPS = (1, 5, 20)
DUTY_MODELS = ("mobilenet_v3_small", "resnet18")
DUTY_BURST_S, DUTY_IMAGES, DUTY_TIMES = 10, 20, 6
PRIMARY = Cfg("tv:mobilenet_v3_small", 224)      # the cell's own --model when a profile loads none (lifecycle only)


def radio_target() -> str:
    t = os.environ.get(RADIO_TARGET_ENV, "")
    if not t:
        raise ValueError(f"set {RADIO_TARGET_ENV}=host:port of a UDP sink on the lab LAN before generating radio cells "
                         "(the generator will not guess a target)")
    if t.rpartition(":")[0] == RECORDER_HOST:
        raise ValueError(f"{RADIO_TARGET_ENV} is the Monsoon recorder host {RECORDER_HOST}: do not send traffic to it")
    m5.src_mission._split_target(t, RADIO_TARGET_ENV)
    return t


def profiles(with_radio: bool = True) -> dict[str, dict]:
    """name -> mission profile of every r7p cell kind (radio ones need R7_RADIO_TARGET)."""
    out = {}
    for f in CAMERA_FPS:
        out[f"r7p_camera_fps{f}"] = {"name": f"r7p_camera_fps{f}", "phases": [{"kind": "camera", "duration_s": CAMERA_S, "fps": f}]}
    for m in DUTY_MODELS:
        for f in CAMERA_FPS:
            n = f"r7p_duty_{m4.SHORT.get(m, m)}_fps{f}"
            out[n] = {"name": n, "phases": [
                {"kind": "idle", "duration_s": 10}, {"kind": "load", "model": f"torchvision:{m}", "imgsz": 224},
                {"kind": "repeat", "times": DUTY_TIMES, "phases": [
                    {"kind": "camera", "duration_s": DUTY_BURST_S, "fps": f},
                    {"kind": "infer", "model": f"torchvision:{m}", "n_images": DUTY_IMAGES, "gap_s": 0.0}]}]}
    if with_radio:
        t = radio_target()
        out["r7p_radio_idle"] = {"name": "r7p_radio_idle", "phases": [{"kind": "radio", "duration_s": RADIO_S, "mode": "idle"}]}
        for r in RADIO_MBPS:
            out[f"r7p_radio_tx{r}"] = {"name": f"r7p_radio_tx{r}", "phases": [
                {"kind": "radio", "duration_s": RADIO_S, "mode": "tx", "target": t, "mbps": r}]}
    return out


def mission_est_s(items: list[dict], mhz: int) -> float:
    """Phase time of an expanded profile: durations + gaps + inference (2400 MHz latency scaled) + 30 s per load."""
    total, imgsz = 0.0, {}
    for it in items:
        if it["kind"] in ("idle", "camera", "radio"):
            total += it["duration_s"]
        elif it["kind"] == "load":
            imgsz[it["model"]] = int(it["imgsz"])
            total += 30.0
        else:
            name = it["model"].split(":", 1)[1]
            total += it["n_images"] * (m4.PROBED_MS[(name, imgsz[it["model"]])] * 2400.0 / mhz / 1000.0 + it.get("gap_s", 0.0))
    return total


def mission_args(items: list[dict], name: str, mhz: int, radio: bool) -> list[str]:
    """v4 arguments of the profile's first loaded model (else PRIMARY), one frame, no serve block, --mission (+ --allow-wifi)."""
    load = next((it for it in items if it["kind"] == "load"), None)
    cfg = Cfg(f"tv:{load['model'].split(':', 1)[1]}", int(load["imgsz"]), mhz) if load else Cfg(PRIMARY.model, 224, mhz)
    a = list(m4.args_for(cfg))
    for flag in ("--serve", "--serve-gap-ms"):
        i = a.index(flag)
        del a[i:i + 2]
    a[a.index("--frames") + 1] = "1"
    return a + ["--mission", f"{MOUNT}/{name}.json"] + (["--allow-wifi"] if radio else [])


def _p_row(name: str, kind: str, mhz: int, r: int, profs: dict) -> dict:
    items = m5.src_mission.expand(profs[name])
    est = TASK_OVERHEAD_S + mission_est_s(items, mhz)
    radio = kind == "radio"
    cid = f"{name}_{mhz}_r{r:02d}"
    return {**m5._row(cid, "r7p-radio" if radio else "r7p", name, mhz, r, mission_args(items, name, mhz, radio)), "est_s": round(est, 1),
            "timeout_s": max(TIMEOUT_FLOOR_S, math.ceil(1.5 * est))}


# ---- assembly --------------------------------------------------------------------------------------------------------
def cells(group: str, seed: int = SEED) -> list[dict]:
    """Manifest rows of one group: rounds of one repeat each, shuffled per round with `seed` (r7lm-probe: fixed order)."""
    if group == "r7lm-probe":
        return [lm_row("tinyllama-1.1b", "fp32", 512, 2400, 0, "r7lmprobe", "r7lm-probe"),
                lm_row("qwen2.5-0.5b", "int8-dynamic", 512, 2400, 0, "r7lmprobe", "r7lm-probe")]
    if group == "r7q":
        units = [(lambda r, c=c, v=v: _q_row(c, v, r), REPEATS) for c, v in _q_units()]
    elif group == "r7lm":
        units = [(lambda r, u=u: lm_row(*u[:4], r), u[4]) for u in _lm_units()]
    elif group == "r7lm-hot":
        units = [(lambda r, u=u: lm_row(*u[:4], r, "r7lmh", "r7lm", hot=True), u[4]) for u in _lm_units()
                 if u[1] == "fp32" and u[3] == 2400]
    elif group == "r7p":
        profs = profiles(with_radio=False)
        units = [(lambda r, f=f, m=m: _p_row(f"r7p_camera_fps{f}", "camera", m, r, profs), REPEATS)
                 for f in CAMERA_FPS for m in CAMERA_CLOCKS]
        units += [(lambda r, n=n: _p_row(n, "duty", 2400, r, profs), 1)
                  for n in profs if n.startswith("r7p_duty_")]
    elif group == "r7p-radio":
        profs = profiles()
        units = [(lambda r, n=n: _p_row(n, "radio", 2400, r, profs), REPEATS)
                 for n in profs if n.startswith("r7p_radio_")]
    else:
        raise ValueError(f"unknown group {group!r}; valid: {list(GROUPS)}")
    rng = random.Random(f"{seed}:{group}")
    rows = []
    for r in range(REPEATS):
        order = [u for u in units if u[1] > r]
        rng.shuffle(order)
        rows += [fn(r) for fn, _ in order]
    return rows


def _mission_file(row: dict) -> str:
    a = row["args"]
    return a[a.index("--mission") + 1]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("group", choices=GROUPS + (NOSERVE_GROUP,))
    ap.add_argument("--units", help=f"{NOSERVE_GROUP} only (required there): stem:seq[,stem:seq...], fp32 at 2400 MHz, e.g. qwen2.5-0.5b:512")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--write-profiles", action="store_true", help="r7p: write the mission profiles to host/missions/ first")
    a = ap.parse_args(argv)
    if (a.group == NOSERVE_GROUP) != (a.units is not None):
        ap.error(f"--units is required by {NOSERVE_GROUP} and used by no other group (the unit list is an operational choice, no default)")
    if a.group == NOSERVE_GROUP:
        try:
            noserve = parse_noserve_units(a.units)
        except ValueError as e:
            ap.error(str(e))
    if a.write_profiles:
        for n, p in profiles(with_radio=a.group == "r7p-radio").items():
            m5.profile_path(n).write_text(json.dumps(p, indent=1) + "\n")
    rows = noserve_cells(noserve, a.seed) if a.group == NOSERVE_GROUP else cells(a.group, a.seed)
    missing = sorted({_mission_file(r) for r in rows if "--mission" in r["args"]} - {None})
    missing = [m for m in missing if not (m5.HERE.parent / m).exists()]
    if missing:
        print(f"missing mission profiles {missing}: run with --write-profiles (and commit/sync them to the Pi)")
        return 2
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(rows)} cells, est {sum(r['est_s'] for r in rows) / 3600:.1f} h -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
