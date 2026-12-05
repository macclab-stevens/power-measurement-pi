"""Mission profiles (run.py --mission PATH): a scripted list of phases measured between the usual baselines.

Profile (JSON; the analytics composer, analytics/mission.py, reads the same phases):
  {"name": "P1", "phases": [
     {"kind": "idle", "duration_s": 60},
     {"kind": "load", "model": "yolo11n.pt", "imgsz": 640},
     {"kind": "repeat", "times": 10, "phases": [
         {"kind": "infer", "model": "yolo11n.pt", "n_images": 20, "gap_s": 0.0},
         {"kind": "idle", "duration_s": 10}]}]}
kinds: idle{duration_s}, load{model, imgsz} (model as run.py's --model), infer{model, n_images, gap_s=0} (the model
must have been loaded by an earlier load phase) and repeat{times, phases} (nesting allowed). `expand` flattens the
repeats into items with an index `i` and the phase label `mission:<i>:<kind>` that run.py writes as the marker.

R7 peripheral phases (the analytics composer prices them from a measured phase-power table, not from a model):
  camera{duration_s, fps}: Picamera2 640x480 (src/cam.py), one capture every 1/fps s. The marker comes first and the whole
      cost of a camera phase is inside its window: open, the 2 s warm-up with AE/AWB lock, capture, stop. The window
      lasts duration_s in total (capture fills what the warm-up leaves; a warm-up longer than duration_s fails the
      phase). The record carries open_s, warm_s and capture_s, offsets from the marker, so the trace can be split into a
      startup part and a steady-capture part, and fps_ok (achieved within 5 % of fps). A camera that cannot be imported
      or opened fails the phase with a clear error.
  radio{duration_s, mode: idle|tx, target: "host:port", mbps}: `idle` sleeps with Wi-Fi associated; `tx` sends UDP
      datagrams of UDP_PAYLOAD (1200) bytes at `mbps` Mbit/s (paced by a fixed schedule) and records bytes_sent,
      achieved_mbps, pacing_err_pct and rate_ok (|error| <= 5 %; a miss is recorded, not fatal). The code never touches the Wi-Fi state: the operator enables it for radio cells (README 4.8 wants
      it off otherwise), and run.py refuses a radio phase without --allow-wifi. Ruling 35: the traffic must leave over wlan0. The
      tx socket is bound to wlan0 (SO_BINDTODEVICE; if that fails the phase fails unless the route to the target already leaves
      over wlan0), and the record carries wlan0_state, ssid, egress_dev, bound_dev and the wlan0 / eth0 tx_bytes deltas; rate_ok
      also needs wlan0 up and a wlan0 delta >= bytes_sent (an idle phase needs wlan0 up). shortfalls() lists the faults.

R7 Phase 7 LM phase (run.py --task lm --mission: the cell's own LM, loaded before the mission as the primary task):
  generate{model: "hf-config:<stem>", prompt_tokens P, new_tokens N, requests R=1, gap_s g=0}: R x (prefill over the first P
      fixed prompt ids, then N greedy KV-cache decode steps; TokenLMTask.generate_request), with an idle_between_requests step
      of g s after each request when g > 0. `model` must be the cell's --model and P <= --seq (RuntimeError naming the label
      otherwise); a `quant` key is refused (the runtime runs the cell's --quant). analytics/mission.py `_generate` prices it
      from the same fields. The record carries requests, prompt_tokens, new_tokens, gap_s, prefill_ms and
      decode_ms_per_token (one entry per request) and wall_s. `load` and `infer` phases are image phases (run.py refuses
      them with --task lm, and `generate` with --task image).

No torch import at module level: host/ tests and the matrix validate profiles with this file.
"""
from __future__ import annotations

import copy
import functools
import gc
import json
import math
import re
import socket
import subprocess
import time

KINDS = ("idle", "load", "infer", "repeat", "camera", "radio", "generate")
RADIO_MODES = ("idle", "tx")
RATE_TOL_PCT = 5.0       # achieved camera fps / radio Mbit/s must be within this of the asked rate (rate_ok / fps_ok)
UDP_PAYLOAD = 1200      # bytes per tx datagram: under any path MTU, so no fragmentation changes the energy per byte
CHUNK_S = 1.0           # idle sleeps in chunks this long, so the thermal watchdog is read between them


def _number(ph: dict, key: str, where: str, *, default=None, minimum: float = 0.0, integer: bool = False) -> float:
    v = ph.get(key, default)
    if v is None:
        raise ValueError(f"{where}: missing {key}")
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError(f"{where}: {key} must be a number, got {v!r}")
    if v < minimum:
        raise ValueError(f"{where}: {key} must be >= {minimum:g}, got {v!r}")
    if integer and v != int(v):
        raise ValueError(f"{where}: {key} must be an integer, got {v!r}")
    return v


def _split_target(target, where: str) -> tuple[str, int]:
    """("host", port) of a radio tx target "host:port"; ValueError naming the phase when it is missing or malformed."""
    if not isinstance(target, str) or not target:
        raise ValueError(f"{where}: radio tx needs a target (host:port)")
    host, _, port = target.rpartition(":")
    if not host or not port.isdigit() or not 0 < int(port) < 65536:
        raise ValueError(f"{where}: radio target must be host:port with a port in 1..65535, got {target!r}")
    return host, int(port)


def kinds_in(phases: list) -> set:
    """Every phase kind used in a (validated) phase list, repeats included (and `repeat` itself)."""
    out = set()
    for ph in phases:
        out.add(ph["kind"])
        if ph["kind"] == "repeat":
            out |= kinds_in(ph["phases"])
    return out


def _check(phases, where: str, loaded: set) -> None:
    """Validate a phase list in execution order; `loaded` collects the models loaded so far."""
    if not isinstance(phases, list) or not phases:
        raise ValueError(f"{where}: empty phase list")
    for n, ph in enumerate(phases):
        here = f"{where}[{n}]"
        if not isinstance(ph, dict) or ph.get("kind") not in KINDS:
            raise ValueError(f"{here}: unknown kind {ph.get('kind') if isinstance(ph, dict) else ph!r} "
                             f"(valid: {list(KINDS)})")
        kind = ph["kind"]
        if kind == "idle":
            _number(ph, "duration_s", here)
        elif kind == "load":
            if not isinstance(ph.get("model"), str) or not ph["model"]:
                raise ValueError(f"{here}: load needs a model")
            _number(ph, "imgsz", here, minimum=1, integer=True)
            if "quant" in ph:     # analytics honours it, the runtime does not (it loads at the cell's --quant): refuse, not mis-score
                raise ValueError(f"{here}: per-phase quant is not supported by the Pi runtime; use the cell's --quant")
            loaded.add(ph["model"])
        elif kind == "infer":
            if ph.get("model") not in loaded:
                raise ValueError(f"{here}: infer of {ph.get('model')!r}, which no earlier load phase loaded")
            _number(ph, "n_images", here, minimum=1, integer=True)
            _number(ph, "gap_s", here, default=0.0)
        elif kind == "generate":
            if not isinstance(ph.get("model"), str) or not ph["model"]:
                raise ValueError(f"{here}: generate needs a model")
            for key in ("prompt_tokens", "new_tokens"):
                _number(ph, key, here, minimum=1, integer=True)
            _number(ph, "requests", here, default=1, minimum=1, integer=True)
            _number(ph, "gap_s", here, default=0.0)
            if "quant" in ph:     # analytics honours it, the runtime runs the cell's --quant: refuse, not mis-score
                raise ValueError(f"{here}: per-phase quant is not supported by the Pi runtime; use the cell's --quant")
        elif kind == "camera":
            _number(ph, "duration_s", here)
            _number(ph, "fps", here, minimum=1e-9)
        elif kind == "radio":
            _number(ph, "duration_s", here)
            if ph.get("mode") not in RADIO_MODES:
                raise ValueError(f"{here}: radio mode must be one of {list(RADIO_MODES)}, got {ph.get('mode')!r}")
            if ph["mode"] == "tx":
                _split_target(ph.get("target"), here)
                _number(ph, "mbps", here, minimum=1e-9)
        else:
            _number(ph, "times", here, minimum=1, integer=True)
            _check(ph.get("phases"), f"{here}.phases", loaded)


def validate(profile: dict) -> None:
    """ValueError for an unknown kind, a negative or non-numeric value, an infer of a model not loaded before it, or an
    empty phase list (top level or inside a repeat)."""
    if not isinstance(profile, dict):
        raise ValueError("profile must be a dict")
    _check(profile.get("phases"), "phases", set())


def load_profile(path) -> dict:
    """Read and validate a profile file."""
    with open(path) as f:
        profile = json.load(f)
    validate(profile)
    return profile


def _flatten(phases: list[dict]):
    for ph in phases:
        if ph["kind"] == "repeat":
            for _ in range(int(ph["times"])):
                yield from _flatten(ph["phases"])
        else:
            yield copy.deepcopy(ph)


def expand(profile: dict) -> list[dict]:
    """Flat list of idle / load / infer items in execution order; each gets `i` (its index) and
    `label` = f"mission:{i}:{kind}"."""
    items = list(_flatten(profile["phases"]))
    for i, it in enumerate(items):
        it["i"] = i
        it["label"] = f"mission:{i}:{it['kind']}"
    return items


def _default_camera(fps=None):
    """src/cam.py Camera at 640x480 (video configuration at `fps` when given: Ruling 38); picamera2 is imported lazily (the NUC and non-camera runs do not have it)."""
    try:
        from cam import Camera
    except ImportError as e:
        raise RuntimeError(f"camera phase: Picamera2 cannot be imported ({e})") from e
    return Camera(size=(640, 480), fps=fps)


def _default_socket():
    return socket.socket(socket.AF_INET, socket.SOCK_DGRAM)


# ---- radio link probes (Ruling 35). Each is a module-level seam the tests monkeypatch; every one tolerates the tool or file missing.
RADIO_DEV, OTHER_DEV = "wlan0", "eth0"


def _sysfs(path: str):
    """Stripped text of a sysfs file, or None."""
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def _cmd(argv: list):
    """stdout of a short helper command, or None when it is missing, fails or hangs."""
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout if r.returncode == 0 else None


def _tx_bytes(dev: str):
    v = _sysfs(f"/sys/class/net/{dev}/statistics/tx_bytes")
    return int(v) if v is not None and v.isdigit() else None


def _ssid():
    m = re.search(r"SSID:\s*(.+)", _cmd(["iw", "dev", RADIO_DEV, "link"]) or "")
    return m.group(1).strip() if m else None


def _egress_dev(host: str):
    """The device `ip route get <host>` sends to, or None (tool missing, unroutable)."""
    m = re.search(r"\bdev\s+(\S+)", _cmd(["ip", "route", "get", host]) or "")
    return m.group(1) if m else None


def _camera_phase(factory, it, rec, check_thermal, sleep, clock, t0) -> None:
    """Open + warm up the camera inside the window, then capture one frame every 1/fps s until t0 + duration_s (a frame slower
    than the period just goes back to back), then stop. Offsets from the marker go in the record: open_s (constructed),
    warm_s (started and AE/AWB locked), capture_s (last frame). Warm-up past duration_s fails the phase."""
    label, dur = it["label"], float(it["duration_s"])
    cam = None
    try:
        try:
            cam = factory()
            rec["open_s"] = round(clock() - t0, 4)
            meta = cam.start() or {}
        except Exception as e:  # noqa: BLE001 - any open failure names the phase
            raise RuntimeError(f"{label}: cannot open the camera ({e})") from e
        rec["warm_s"] = round(clock() - t0, 4)
        rec.update({k: meta.get(k) for k in ("frame_duration_ms", "exposure_ms", "analogue_gain") if k in meta})
        if rec["warm_s"] > dur:
            raise RuntimeError(f"{label}: camera warm-up took {rec['warm_s']:.2f} s, longer than the phase "
                               f"(duration_s {it['duration_s']:g}): raise duration_s")
        period, start, frames, gen = 1.0 / float(it["fps"]), clock(), 0, cam.frames()
        end = t0 + dur
        while clock() < end:
            check_thermal()
            next(gen)
            frames += 1
            if (wait := min(start + frames * period, end) - clock()) > 0:
                sleep(wait)
        rec["capture_s"] = round(clock() - t0, 4)
        fps = frames / max(clock() - start, 1e-9)
        rec.update(fps=it["fps"], frames=frames, achieved_fps=round(fps, 3),
                   fps_ok=abs(fps - float(it["fps"])) / float(it["fps"]) * 100.0 <= RATE_TOL_PCT)
    finally:
        if cam is not None and hasattr(cam, "stop"):
            try:
                cam.stop()
            except Exception:  # noqa: BLE001 - a failed stop must not hide the phase's own error
                pass


def _radio_phase(sock_factory, it, rec, check_thermal, sleep, clock) -> None:
    """idle: sleep in chunks. tx: UDP_PAYLOAD (1200) byte datagram k is due at t0 + k * UDP_PAYLOAD * 8 / (mbps * 1e6); sleep
    until then (a late one goes out at once, so the average rate holds when the host can keep up). The socket is created
    here, after the marker. check_thermal runs at most once a second of clock() time (not per datagram). A socket error
    fails the phase naming the target; a rate off by more than RATE_TOL_PCT is recorded (pacing_err_pct, rate_ok)."""
    t0, end, mode = clock(), clock() + float(it["duration_s"]), it["mode"]
    sock, last_check = None, t0
    sent = n = 0
    state = _sysfs(f"/sys/class/net/{RADIO_DEV}/operstate")      # the link state before the window's traffic
    ssid, egress, bound = _ssid(), None, None
    tx0 = {d: _tx_bytes(d) for d in (RADIO_DEV, OTHER_DEV)}
    if mode == "tx":
        host, port = _split_target(it["target"], it["label"])
        egress = _egress_dev(host)
        sock = sock_factory()
        try:       # Ruling 35: the traffic must leave over the radio, not the lab Ethernet
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_BINDTODEVICE, RADIO_DEV.encode())
            bound = RADIO_DEV
        except (OSError, AttributeError) as e:
            if egress != RADIO_DEV:
                sock.close()
                raise RuntimeError(f"{it['label']}: cannot bind the UDP socket to {RADIO_DEV} ({e}) and the route to "
                                   f"{host} leaves over {egress or 'an unknown device'}: the sink must be reachable only "
                                   f"through the access point") from e
        gap, data = UDP_PAYLOAD * 8.0 / (float(it["mbps"]) * 1e6), bytes(UDP_PAYLOAD)
        try:
            while (t := clock()) < end:
                if t - last_check >= CHUNK_S:
                    check_thermal()
                    last_check = t
                if (due := t0 + n * gap) > t:
                    sleep(min(due, end) - t)
                    continue
                try:
                    sent += sock.sendto(data, (host, port))
                except OSError as e:
                    raise RuntimeError(f"{it['label']}: UDP send to {it['target']} failed after {n} datagrams "
                                       f"({sent} bytes): {e}") from e
                n += 1
        finally:
            sock.close()
    else:
        while (left := end - clock()) > 0:
            sleep(min(CHUNK_S, left))
            check_thermal()
    wall = max(clock() - t0, 1e-9)
    tx1 = {d: _tx_bytes(d) for d in (RADIO_DEV, OTHER_DEV)}
    delta = {d: (None if tx0[d] is None or tx1[d] is None else tx1[d] - tx0[d]) for d in tx0}
    rec.update(mode=mode, target=it.get("target"), mbps=it.get("mbps"), bytes_sent=sent, datagrams=n,
               achieved_mbps=round(sent * 8 / wall / 1e6, 4), wlan0_state=state, ssid=ssid, egress_dev=egress, bound_dev=bound,
               wlan0_tx_bytes=delta[RADIO_DEV], eth0_tx_bytes=delta[OTHER_DEV])
    up = state == "up"
    if mode == "tx":
        err = (sent * 8 / wall / 1e6 - float(it["mbps"])) / float(it["mbps"]) * 100.0
        on_air = delta[RADIO_DEV] is not None and delta[RADIO_DEV] >= sent       # the counter proves the bytes left over wlan0
        rec.update(pacing_err_pct=round(err, 2), rate_ok=abs(err) <= RATE_TOL_PCT and up and on_air)
        if not up:
            rec["reason"] = f"{RADIO_DEV} operstate is {state!r}, not up"
        elif not on_air:
            rec["reason"] = f"{RADIO_DEV} tx counter moved {delta[RADIO_DEV]} bytes for {sent} sent (egress {egress})"
    else:
        rec["rate_ok"] = up
        if not up:
            rec["reason"] = f"{RADIO_DEV} operstate is {state!r}, not up (Wi-Fi is not associated)"


def _generate_phase(held, it, rec, args, check_thermal, sleep, clock) -> None:
    """R requests of the cell's LM: task.generate_request(P, N), then an idle_between_requests step of gap_s (if > 0); the thermal
    watchdog is read before every request. Fails (RuntimeError naming the label) for another model than the cell's or a prompt
    longer than --seq (the task holds --seq fixed prompt ids)."""
    label, P, N = it["label"], int(it["prompt_tokens"]), int(it["new_tokens"])
    R, gap = int(it.get("requests") or 1), float(it.get("gap_s") or 0.0)
    if it["model"] != args.model or it["model"] not in held:
        raise RuntimeError(f"{label}: generate model {it['model']!r} is not the cell's model {args.model!r}")
    if P > int(args.seq):
        raise RuntimeError(f"{label}: prompt_tokens {P} exceeds the cell's --seq {args.seq}")
    task, prefill, decode = held[it["model"]], [], []
    for _ in range(R):
        check_thermal()
        pre_ms, dec_ms = task.generate_request(P, N)
        prefill.append(round(pre_ms, 3))
        decode.append(round(dec_ms, 4))
        if gap > 0:
            with task.step("idle_between_requests"):
                sleep(gap)
    rec.update(requests=R, prompt_tokens=P, new_tokens=N, gap_s=gap, prefill_ms=prefill, decode_ms_per_token=decode)


def shortfalls(records: list[dict]) -> dict:
    """run_meta lists: labels of tx phases off their rate (radio_rate_shortfall) and camera phases off their fps."""
    radio = [r for r in records if r.get("kind") == "radio"]
    keys = ("label", "wlan0_state", "ssid", "egress_dev", "bound_dev", "wlan0_tx_bytes", "eth0_tx_bytes")
    return {"radio_rate_shortfall": [r["label"] for r in records if r.get("rate_ok") is False],
            "camera_fps_shortfall": [r["label"] for r in records if r.get("fps_ok") is False],
            # Ruling 35: a radio phase whose wlan0 was not up, or whose egress device is known and is not wlan0 (QC flags these)
            "radio_link_fault": [r["label"] for r in radio if r.get("wlan0_state") != "up"
                                 or (r.get("egress_dev") not in (None, RADIO_DEV) and r.get("bound_dev") != RADIO_DEV)],
            "radio_links": [{k: r.get(k) for k in keys} for r in radio]}


def run_mission(items, args, sampler, task_factory, held, check_thermal, phase, logger, prof=None,
                sleep=time.sleep, clock=time.monotonic, camera_factory=None, socket_factory=None) -> list[dict]:
    """Run the expanded items one after the other and return one record per item.

    Per item: `sampler.marker(label)`, `phase["name"] = label`, then
      idle   sleep duration_s in chunks of <= 1 s with check_thermal() between them;
      load   drop the held task of that model (del + gc.collect(), so the load is a real reload), build a new one with
             task_factory(model, args copy with the phase's imgsz), attach the step sink and make the cold first call
             (one image) inside the phase;
      infer  n_images x (check_thermal(), run_one("forward")), then, if gap_s > 0, an idle_between_requests step.
    `held` maps model -> task and is updated in place (the caller seeds it with the primary task and must not keep
    another reference to it). `prof` (optional) gets the label as its mode and the image number as its frame, so
    events.csv labels each image. R7: `generate` (the cell's LM, see the module docstring), `camera` (camera_factory() -> object with start/frames/stop; default src/cam.py; built, warmed up and
    stopped inside the window) and `radio` (socket_factory() -> UDP socket, tx only) phases, see the module docstring."""
    imgsz = {m: args.imgsz for m in held}
    records = []
    for it in items:
        task = None   # the previous item's reference must not keep a model that a load phase drops
        label, kind = it["label"], it["kind"]
        rec = {"i": it["i"], "label": label, "kind": kind, "model": it.get("model"), "imgsz": None,
               "n_images": it.get("n_images"), "gap_s": it.get("gap_s"), "duration_s": it.get("duration_s")}
        phase["name"] = label
        check_thermal()
        sampler.marker(label)
        if prof is not None:
            prof.set_mode(label)
            prof.set_frame(0)
        t0 = clock()
        if kind == "idle":
            end = t0 + float(it["duration_s"])
            while (left := end - clock()) > 0:
                sleep(min(CHUNK_S, left))
                check_thermal()
        elif kind == "camera":
            _camera_phase(camera_factory or functools.partial(_default_camera, float(it["fps"])), it, rec, check_thermal, sleep, clock, t0)
        elif kind == "radio":
            _radio_phase(socket_factory or _default_socket, it, rec, check_thermal, sleep, clock)
        elif kind == "generate":
            _generate_phase(held, it, rec, args, check_thermal, sleep, clock)
        elif kind == "load":
            model = it["model"]
            if model in held:
                del held[model]
                gc.collect()
            opt = copy.copy(args)
            opt.imgsz = int(it["imgsz"])
            t_load = clock()
            task = task_factory(model, opt)
            rec["load_s"] = round(clock() - t_load, 4)
            task.step = sampler.events.step
            held[model], imgsz[model] = task, opt.imgsz
            rec["imgsz"] = opt.imgsz
            t_first = clock()
            task.run_one("forward")
            rec["first_call_ms"] = round((clock() - t_first) * 1000.0, 3)
        else:
            task = held[it["model"]]
            rec["imgsz"] = imgsz[it["model"]]
            gap = float(it.get("gap_s") or 0.0)
            for k in range(int(it["n_images"])):
                check_thermal()
                if prof is not None:
                    prof.set_frame(k)
                task.run_one("forward")
                if gap > 0:
                    with task.step("idle_between_requests"):
                        sleep(gap)
        rec["wall_s"] = round(clock() - t0, 4)
        records.append(rec)
        logger.info(f"mission {label}: {rec['wall_s']:.2f} s")
    return records
