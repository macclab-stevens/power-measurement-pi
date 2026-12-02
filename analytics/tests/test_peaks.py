"""peaks.py (R7 Phase 0): per-phase peak power and current over sliding windows, from a 5 kHz trace, with the context-read
samples (vcgencmd spikes) left out. Hand-computed on a synthetic trace."""
import numpy as np
import pandas as pd
import pytest

import peaks

DT = 0.0002                         # 5 kHz


def _trace():
    """idle 1 s at 5 W / 1 A, with a 40 ms context read at 100 W / 20 A in its middle; forward 1 s at 10 W / 2 A with a 2 ms
    spike to 20 W / 4 A starting at 0.5 s into forward."""
    n = 5000
    idle = pd.DataFrame({"P_W": 5.0, "I_A": 1.0, "phase": "idle", "ctx_read": False}, index=range(n))
    idle.loc[2400:2599, ["P_W", "I_A", "ctx_read"]] = [100.0, 20.0, True]
    fwd = pd.DataFrame({"P_W": 10.0, "I_A": 2.0, "phase": "forward", "ctx_read": False}, index=range(n))
    fwd.loc[2500:2509, ["P_W", "I_A"]] = [20.0, 4.0]                          # 10 samples = 2 ms
    t = pd.concat([idle, fwd], ignore_index=True)
    t["t_s"] = np.arange(len(t)) * DT
    return t


def test_forward_peaks_per_window_are_hand_computed():
    r = peaks.phase_peaks(_trace()).set_index("phase").loc["forward"]
    assert r["P_W_max_sample"] == pytest.approx(20.0)
    assert r["P_W_max_1ms"] == pytest.approx(20.0)                            # a 1 ms window fits inside the 2 ms spike
    assert r["P_W_max_10ms"] == pytest.approx((10 * 20.0 + 40 * 10.0) / 50)   # 12 W
    assert r["P_W_max_100ms"] == pytest.approx((10 * 20.0 + 490 * 10.0) / 500)   # 10.2 W
    assert r["I_A_max_10ms"] == pytest.approx(2.4)
    assert r["P_W_p99_100ms"] <= r["P_W_max_100ms"] and r["P_W_p99_sample"] == pytest.approx(10.0)
    assert r["mean_P_W"] == pytest.approx((10 * 20.0 + 4990 * 10.0) / 5000) and r["dur_s"] == pytest.approx(1.0)


def test_context_read_samples_are_left_out_unless_asked():
    clean = peaks.phase_peaks(_trace()).set_index("phase").loc["idle"]
    assert clean["P_W_max_sample"] == pytest.approx(5.0) and clean["P_W_max_100ms"] == pytest.approx(5.0)
    assert clean["mean_P_W"] == pytest.approx(5.0) and clean["n_ctx_read"] == 200
    raw = peaks.phase_peaks(_trace(), drop_ctx_read=False).set_index("phase").loc["idle"]
    assert raw["P_W_max_sample"] == pytest.approx(100.0)


def test_windows_do_not_cross_a_phase_boundary():
    """The last idle windows must not see forward's 10 W, nor forward's first windows idle's 5 W."""
    r = peaks.phase_peaks(_trace()).set_index("phase")
    assert r.loc["idle", "P_W_max_100ms"] == pytest.approx(5.0)
    assert r.loc["forward", "P_W_p99_100ms"] >= 10.0 and r.loc["forward", "P_W_max_100ms"] < 10.3
    # a phase that recurs (two forward segments) pools its windows without bridging the gap between them
    t = _trace()
    t2 = pd.concat([t, t.assign(t_s=t["t_s"] + 2.0)], ignore_index=True)
    r2 = peaks.phase_peaks(t2).set_index("phase")
    assert r2.loc["forward", "P_W_max_100ms"] == pytest.approx(r.loc["forward", "P_W_max_100ms"])
    assert r2.loc["forward", "dur_s"] == pytest.approx(2.0)


def test_a_phase_shorter_than_a_window_has_no_value_for_it():
    t = _trace().iloc[:5000 + 100]                    # forward is only 20 ms long
    r = peaks.phase_peaks(t).set_index("phase").loc["forward"]
    assert np.isfinite(r["P_W_max_10ms"]) and np.isnan(r["P_W_max_100ms"])


# ------------------------------------------------------------------ peak model (R7 Phase 6)

def _ptable():
    """Synthetic peaks_table: two cells of yolo11n (family yolo) and one of resnet18 (family resnet); phases of every kind
    plus ignored labels. Ratios p99/mean and max/mean are set by hand."""
    def row(cell, base, phase, mean, p99, mx):
        return {"cell_id": cell, "base_model": base, "phase": phase, "mean_P_W": mean, "P_W_p99_10ms": p99, "P_W_max_1ms": mx}
    return pd.DataFrame([
        row("a", "yolo11n", "forward", 10.0, 11.0, 12.0), row("a", "yolo11n", "load_weights", 5.0, 6.0, 8.0),
        row("a", "yolo11n", "baseline_A", 4.0, 4.0, 5.0), row("a", "yolo11n", "sync:start", 6.0, 60.0, 60.0),
        row("b", "yolo11n", "serve", 10.0, 12.0, 15.0), row("b", "yolo11n", "idle", 4.0, 4.4, 4.8),
        row("c", "resnet18", "mission:3:infer", 8.0, 10.0, 16.0), row("c", "resnet18", "mission:0:load", 4.0, 5.0, 6.0),
        row("c", "resnet18", "mission:1:idle", 4.0, 4.0, 4.0)])


def test_kind_mapping():
    k = {p: peaks.kind_of(p) for p in ["forward", "serve", "warmup", "first:forward", "mission:7:infer", "load_weights",
                                       "mission:2:load", "idle", "baseline_A", "baseline_B", "mission:4:idle",
                                       "sync:start", "mission:1:swap", "x"]}
    assert [k[p] for p in ["forward", "serve", "warmup", "first:forward", "mission:7:infer"]] == ["infer"] * 5
    assert k["load_weights"] == k["mission:2:load"] == "load"
    assert k["idle"] == k["baseline_A"] == k["baseline_B"] == k["mission:4:idle"] == "idle"
    assert k["sync:start"] is None and k["mission:1:swap"] is None and k["x"] is None


def test_peak_model_quantile_family_rows_and_pooled_fallback():
    m = peaks.peak_model(_ptable()).set_index(["family", "kind"])
    assert ("*", "infer") in m.index and "sync:start" not in str(m.index)
    # yolo infer: cells a (1.1, 1.2) and b (1.2, 1.5): 0.90 quantile by linear interpolation
    y = m.loc[("yolo", "infer")]
    assert y["n_cells"] == 2
    assert y["r_p99_10ms"] == pytest.approx(np.quantile([1.1, 1.2], 0.9))
    assert y["r_max_1ms"] == pytest.approx(np.quantile([1.2, 1.5], 0.9))
    # pooled over the three cells
    p = m.loc[("*", "infer")]
    assert p["n_cells"] == 3 and p["r_max_1ms"] == pytest.approx(np.quantile([1.2, 1.5, 2.0], 0.9))
    assert m.loc[("*", "load")]["n_cells"] == 2 and m.loc[("*", "idle")]["n_cells"] == 3


def test_peak_model_lookup_falls_back_to_pooled():
    m = peaks.peak_model(_ptable())
    fam = m[(m["kind"] == "infer") & (m["family"] != "*")]["family"].iloc[0]
    assert peaks.peak_ratios(m, "yolo11n", "infer")["family"] == peaks.mode_a_models.family_of("yolo11n")
    assert peaks.peak_ratios(m, "never_seen_model", "infer")["family"] == "*"
    assert peaks.peak_ratios(m, "yolo11n", "nokind") is None and fam
