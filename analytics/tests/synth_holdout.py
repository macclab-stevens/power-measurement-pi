"""Synthetic holdout cells for the Phase 7 scorers (Ruling 82: no real lockbox6 / mission3 / lmhold cell exists on the NUC): image cells (a
phase_energy.csv with forward frames and a 1 kHz trace whose `forward` label carries a spike), mission cells (a run-time profile in run_meta
and a trace labelled `mission:<i>:<kind>`) and LM cells, all written under `root/<source>/cells` with a dataset_index.csv by `conftest.make_cell`."""
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from conftest import make_cell
from test_derive import _row

HZ = 1000.0
T0 = 1_000_000_000


def write_trace(cell, segs, hz=HZ, spikes=None, t0=T0):
    """A trace at `hz` from `segs` = [(label, seconds, watts)]; `spikes` = {label: watts} sets the first sample after the first 100 ms of that
    label to that power. Columns t_pi_ns, t_s, P_W, V_V (5), I_A, phase, ctx_read (one ctx_read sample in `forward`-like labels is not written)."""
    labels, power = [], []
    for lab, secs, w in segs:
        n = int(round(secs * hz))
        labels += [lab] * n
        p = np.full(n, float(w))
        if spikes and lab in spikes and n > 150:
            p[int(0.1 * hz)] = spikes[lab]
        power.append(p)
    p = np.concatenate(power)
    n = len(p)
    pq.write_table(pa.table({"t_pi_ns": t0 + (np.arange(n) * (1e9 / hz)).astype(np.int64), "t_s": np.arange(n) / hz, "P_W": p,
                             "V_V": np.full(n, 5.0), "I_A": p / 5.0, "phase": pa.array(labels).dictionary_encode(),
                             "ctx_read": np.zeros(n, bool)}), cell / "power_trace.parquet")


def _meta(extra, mhz, t0):
    return {"achieved_sample_hz": HZ, "throttled_start": 0, "throttled_end": 0, "max_temp_C": 60.0, "cpu_mhz_pinned": mhz, "t0_real_ns": t0,
            "layer_hooks": "off", "threads": 4, "batch": 1, **extra}


def image_cell(root, source, cid, model, imgsz=224, quant="fp32", mhz=2400, e_mJ=100.0, repeat=1, w=7.0, spike=12.0, t0=T0 + 10**12, passes=True,
               throttled=False):
    """A QC-clean image cell whose `forward` frames each take e_mJ over 20 ms (energy_mJ_per_image = e_mJ) and whose trace peaks at `spike` W."""
    rows = [_row("baseline_A", "", "", 40.0, 10.0, 5.0, "v2", P=4.0), _row("baseline_B", "", "", 60.0, 10.0, 50.0, "v2", P=6.0)]
    rows += [_row("forward", str(i), "forward", e_mJ, 20.0, 10.0 * i, "v2") for i in (1, 2, 3)]
    meta = _meta({"modes": ["forward"], "variant": model, "quant": quant, "imgsz": imgsz, "throttled_start": int(throttled)}, mhz, t0)
    cell = make_cell(root, source, cid, meta, phase_rows=rows, alignment={"pass": passes, "slips": [], "slip_rate_hz": HZ, "max_residual_ms": 0.1},
                     index={"cpu_mhz": mhz, "family": "lockbox", "repeat": repeat})
    write_trace(cell, [("idle", 1.0, 4.0), ("forward", 2.0, w)], spikes={"forward": spike} if spike else None)
    return cell


def mission_cell(root, source, cid, name, phases, segs, mhz=2400, repeat=1, t0=T0 + 10**12, passes=True, files=None, meta=None):
    """A mission cell: run_meta.mission = {name, phases} (the cell's expanded run-time phases, with the per-phase P5 records of camera / radio
    phases), a trace from `segs` (labels `mission:<i>:<kind>`, sync markers), no phase_energy.csv (derive returns nothing for a mission cell)."""
    m = _meta({"model": "x", "variant": "x", "imgsz": 224, "mission": {"name": name, "phases": phases}, **(meta or {})}, mhz, t0)
    cell = make_cell(root, source, cid, m, alignment={"pass": passes, "slips": [], "slip_rate_hz": HZ, "max_residual_ms": 0.1},
                     index={"cpu_mhz": mhz, "family": "mission", "repeat": repeat}, files=files)
    write_trace(cell, segs, spikes={s[0]: 15.0 for s in segs if s[0].startswith("mission:")})
    return cell


def lm_cell(root, source, cid, stem, quant="fp32", seq=256, gen=32, mhz=2400, repeat=1, pre=(2560.0, 512.0), dec=(40.0, 25.0), t0=T0 + 10**12,
            passes=True, throttled=False, pre_W=7.0, dec_W=6.0, spikes=(11.0, 9.0), n_dec=3):
    """A QC-clean LM cell of `stem` (`hf-config:<stem>`): `pre` = (mJ, ms) per prefill frame, `dec` = (mJ, ms) per decode frame, the per-mode latency
    in run_meta (mean ms per frame), a trace whose `prefill` and `decode` labels peak at `spikes` W. Energy per token = mJ / seq (prefill), mJ (decode)."""
    rows = [_row("baseline_A", "", "", 40.0, 10.0, 5.0, "v2", P=4.0), _row("baseline_B", "", "", 60.0, 10.0, 50.0, "v2", P=6.0)]
    for mode, (e, d), t in (("prefill", pre, 10.0), ("decode", dec, 100.0)):
        rows += [_row(mode, str(i), "forward", e, d, t + 10.0 * i, "v2") for i in range(1, 4)]
    meta = _meta({"task": "lm", "model": f"hf-config:{stem}", "variant": f"hf-config:{stem}", "modes": ["prefill", "decode"], "seq_len": seq,
                  "gen_tokens": gen, "quant": quant, "imgsz": None, "executed_dtype": "float32", "throttled_start": int(throttled),
                  "latency_ms_per_mode": {"prefill": {"mean": pre[1], "median": pre[1], "p95": pre[1], "n": 3},
                                          "decode": {"mean": dec[1], "median": dec[1], "p95": dec[1], "n": n_dec}}}, mhz, t0)
    cell = make_cell(root, source, cid, meta, phase_rows=rows, alignment={"pass": passes, "slips": [], "slip_rate_hz": HZ, "max_residual_ms": 0.1},
                     index={"cpu_mhz": mhz, "family": "lm", "repeat": repeat, "model_key": stem})
    write_trace(cell, [("idle", 1.0, 4.0), ("prefill", 2.0, pre_W), ("decode", 2.0, dec_W)], spikes={"prefill": spikes[0], "decode": spikes[1]})
    return cell
