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

def _row(cell, base, phase, mean, p99, mx, n=1000):
    return {"cell_id": cell, "base_model": base, "phase": phase, "n_samples": n, "mean_P_W": mean,
            "P_W_p99_10ms": p99, "P_W_max_1ms": mx}


def _ptable():
    """Synthetic peaks_table: two cells of yolo11n (family yolo) and one of resnet18 (family resnet); phases of every kind
    plus ignored labels. Ratios p99/mean and max/mean are set by hand."""
    return pd.DataFrame([
        _row("a", "yolo11n", "forward", 10.0, 11.0, 12.0), _row("a", "yolo11n", "load_weights", 5.0, 6.0, 8.0),
        _row("a", "yolo11n", "baseline_A", 4.0, 4.0, 5.0), _row("a", "yolo11n", "sync:start", 6.0, 60.0, 60.0),
        _row("b", "yolo11n", "warmup", 10.0, 12.0, 15.0), _row("b", "yolo11n", "idle", 4.0, 4.4, 4.8),
        _row("c", "resnet18", "mission:3:infer", 8.0, 10.0, 16.0), _row("c", "resnet18", "mission:0:load", 4.0, 5.0, 6.0),
        _row("c", "resnet18", "mission:1:idle", 4.0, 4.0, 4.0)])


def test_kind_mapping():
    k = {p: peaks.kind_of(p) for p in ["forward", "serve", "warmup", "first:forward", "mission:7:infer", "load_weights",
                                       "mission:2:load", "idle", "baseline_A", "baseline_B", "mission:4:idle",
                                       "sync:start", "mission:1:swap", "x"]}
    assert [k[p] for p in ["forward", "warmup", "first:forward", "mission:7:infer"]] == ["infer"] * 4
    assert k["serve"] is None                      # gaps dilute its mean: max / mean is inflated (Controller C1)
    assert k["load_weights"] == k["mission:2:load"] == "load"
    assert k["idle"] == k["baseline_A"] == k["baseline_B"] == k["mission:4:idle"] == "idle"
    assert k["sync:start"] is None and k["mission:1:swap"] is None and k["x"] is None


def test_peak_model_quantile_family_rows_and_pooled_fallback():
    m = peaks.peak_model(_ptable()).set_index(["family", "kind"])
    assert ("*", "infer") in m.index and "sync:start" not in str(m.index)
    y = m.loc[("yolo", "infer")]                  # cells a (1.1, 1.2) and b (1.2, 1.5): 0.90 quantile, linear interpolation
    assert y["n_cells"] == 2
    assert y["r_p99_10ms"] == pytest.approx(np.quantile([1.1, 1.2], 0.9))
    assert y["r_max_1ms"] == pytest.approx(np.quantile([1.2, 1.5], 0.9))
    p = m.loc[("*", "infer")]
    assert p["n_cells"] == 3 and p["r_max_1ms"] == pytest.approx(np.quantile([1.2, 1.5, 2.0], 0.9))
    assert m.loc[("*", "load")]["n_cells"] == 2 and m.loc[("*", "idle")]["n_cells"] == 3


def test_cell_value_is_the_largest_per_phase_ratio_not_pooled_peak_over_pooled_mean():
    """Two infer phases of one cell: warmup (mean 10, max 12: ratio 1.2) and forward (mean 5, max 10: ratio 2.0). Pooling
    would give 12 / mean(5,10) = 1.6 (or 1.37 weighted); the per-phase maximum is 2.0 (Fix R1)."""
    df = pd.DataFrame([_row("a", "yolo11n", "warmup", 10.0, 11.0, 12.0, n=100), _row("a", "yolo11n", "forward", 5.0, 6.0, 10.0, n=900)])
    m = peaks.peak_model(df).set_index(["family", "kind"])
    assert m.loc[("yolo", "infer")]["r_max_1ms"] == pytest.approx(2.0)
    assert m.loc[("yolo", "infer")]["r_p99_10ms"] == pytest.approx(1.2)        # max(11/10, 6/5)
    assert m.loc[("yolo", "infer")]["n_cells"] == 1


def test_peak_ratios_family_pooled_fallback_and_small_family_floor():
    rows = [{"family": "*", "kind": "infer", "r_p99_10ms": 1.4, "r_max_1ms": 1.8, "n_cells": 100},
            {"family": "big", "kind": "infer", "r_p99_10ms": 1.2, "r_max_1ms": 1.5, "n_cells": 9},
            {"family": "tiny", "kind": "infer", "r_p99_10ms": 1.1, "r_max_1ms": 2.2, "n_cells": 3}]
    m = pd.DataFrame(rows)
    fam = peaks.mode_a_models.family_of
    assert peaks.peak_ratios(m, "never_seen_model", "infer")["family"] == "*"
    assert peaks.peak_ratios(m, "yolo11n", "nokind") is None
    big = pd.concat([m, m.iloc[[1]].assign(family=fam("yolo11n"))])           # a family with >= 5 cells keeps its own ratios
    r = peaks.peak_ratios(big, "yolo11n", "infer")
    assert r["family"] == fam("yolo11n") and r["r_max_1ms"] == 1.5 and r["r_p99_10ms"] == 1.2
    small = pd.concat([m, m.iloc[[2]].assign(family=fam("yolo11n"))])         # < 5 cells: max(family, pooled), per ratio (C4)
    r = peaks.peak_ratios(small, "yolo11n", "infer")
    assert r["r_max_1ms"] == 2.2 and r["r_p99_10ms"] == 1.4 and r["n_cells"] == 3


def test_load_peak_model_explicit_missing_or_malformed_raises(tmp_path):
    assert peaks.load_peak_model(None) is None or isinstance(peaks.load_peak_model(None), pd.DataFrame)   # implicit default
    with pytest.raises(ValueError, match="nope.csv"):
        peaks.load_peak_model(tmp_path / "nope.csv", explicit=True)
    bad = tmp_path / "bad.csv"
    bad.write_text("family,kind\n*,infer\n")
    with pytest.raises(ValueError, match="bad.csv"):
        peaks.load_peak_model(bad, explicit=True)
    ok = tmp_path / "ok.csv"
    pd.DataFrame([{"family": "*", "kind": "infer", "r_p99_10ms": 1.0, "r_max_1ms": 1.0, "n_cells": 1}]).to_csv(ok, index=False)
    assert len(peaks.load_peak_model(ok, explicit=True)) == 1


def test_train_cell_ids_keeps_only_the_fixed_configuration(tmp_path):
    c = tmp_path / "c.csv"
    pd.DataFrame({"threads": [4, 2, 4, 4], "batch": [1, 1, 8, 1], "cell_ids": ["a;b", "c", "d", "e"]}).to_csv(c, index=False)
    assert peaks.train_cell_ids(c, threads=4, batch=1) == ["a", "b", "e"]
    assert peaks.train_cell_ids(c) == ["a", "b", "c", "d", "e"]


# ------------------------------------------------------------------ R7 Phase 7 Task 7: LM, camera and radio peaks

R7_NEW_KINDS = ("prefill", "decode", "camera", "radio", "generate")


def test_r7_kind_and_family_mapping():
    for lab, k in [("prefill", "prefill"), ("decode", "decode"), ("mission:3:camera", "camera"),
                   ("mission:0:radio", "radio"), ("mission:2:generate", "generate")]:
        assert peaks.kind_of(lab) == k
    # not peak kinds: the first (cache-filling) prefill / decode, serve gaps, an unknown mission kind
    assert all(peaks.kind_of(x) is None for x in ["first:prefill", "first:decode", "serve", "mission:1:duty"])
    assert set(R7_NEW_KINDS) <= set(peaks.PEAK_KINDS) and {"infer", "load", "idle"} <= set(peaks.PEAK_KINDS)
    assert peaks.peak_family("lm_gemma-3-270m", "prefill") == "llm"
    assert peaks.peak_family("hf-config:qwen3-0.6b", "decode") == "llm"
    assert peaks.peak_family("gemma-3-270m", "generate") == "llm"          # a generate phase names the bare stem
    assert peaks.peak_family("r7p_camera_fps15", "camera") == "peripheral"
    assert peaks.peak_family(None, "radio") == "peripheral"
    assert peaks.peak_family("yolo11n", "infer") == peaks.mode_a_models.family_of("yolo11n")


def _r7table():
    rows = [_row("a", "yolo11n", "forward", 10.0, 11.0, 12.0), _row("a", "yolo11n", "baseline_A", 4.0, 4.0, 5.0)]
    for i in range(3):
        rows += [_row(f"l{i}", "lm_x", "prefill", 10.0, 12.0, 14.0 + i), _row(f"l{i}", "lm_x", "decode", 8.0, 9.0, 10.0),
                 _row(f"c{i}", "r7p_camera_fps15", "mission:0:camera", 4.0, 4.4, 5.0 + i),
                 _row(f"r{i}", "r7p_radio_idle", "mission:0:radio", 5.0, 5.5, 9.0)]
    return pd.DataFrame(rows)


def test_peak_model_gets_llm_and_peripheral_rows_and_leaves_image_rows_alone():
    base = peaks.peak_model(_r7table().iloc[:2]).set_index(["family", "kind"])
    m = peaks.peak_model(_r7table()).set_index(["family", "kind"])
    assert m.loc[("llm", "prefill"), "n_cells"] == 3 and m.loc[("llm", "decode"), "r_max_1ms"] == pytest.approx(1.25)
    assert m.loc[("peripheral", "camera"), "r_max_1ms"] == pytest.approx(np.quantile([1.25, 1.5, 1.75], 0.9))
    assert m.loc[("peripheral", "radio"), "r_max_1ms"] == pytest.approx(1.8)
    assert m.loc[("*", "radio"), "n_cells"] == 3
    for idx in base.index:                                  # the image rows (own family and pooled) are untouched
        assert m.loc[idx].to_dict() == base.loc[idx].to_dict()


def test_peak_ratios_resolve_llm_and_peripheral_families():
    m = peaks.peak_model(_r7table())
    big = m.assign(n_cells=50)
    assert peaks.peak_ratios(big, "gemma-3-270m", "decode")["family"] == "llm"
    assert peaks.peak_ratios(big, None, "camera")["family"] == "peripheral"
    assert peaks.peak_ratios(big, None, "radio")["family"] == "peripheral"
    assert peaks.peak_ratios(big, None, "prefill") ["family"] == "llm"


def test_r7_train_cells_sources_and_counts(real_v7):
    import data
    import r7
    cat = data.catalogue()
    cfg = r7.OUT / "mode_a_configs_r7.csv"
    ids = peaks.r7_train_cells(cat, cfg)
    assert ids == sorted(set(ids))
    src = cat.set_index("cell_id")["source"]
    got = src.reindex(ids)
    assert got.notna().all()
    # Ruling 80: post-fix data only (v3 onward): never v1, v2 or lockbox 1 (source `lockbox`)
    assert not set(got) & {"v1", "v2", "lockbox"}
    assert not set(got) & {"lockbox6", "mission3", "lmhold"}
    v = cat[cat["cell_id"].isin(ids) & (cat["source"] == "v7")]
    led = pd.read_csv(r7.OUT / "v7_ledger.csv").set_index("cell_id")
    non_img = v[~v["cell_id"].str.startswith("r7q_")]
    assert not any("bf16" in c for c in ids)                    # Ruling 89: bf16 is exploratory under P4
    grp = non_img["cell_id"].map(r7.group_of)
    n_lm, n_cam, n_rad = grp.str.startswith("r7lm").sum(), non_img["cell_id"].str.startswith("r7p_camera").sum(), non_img["cell_id"].str.startswith("r7p_radio").sum()
    assert (n_lm, n_cam, n_rad) == (100, 12, 8)
    assert len(non_img) and (led.loc[non_img["cell_id"], "status"] == "record").all()      # exploratory and excluded never enter
    assert set(led.loc[non_img["cell_id"], "group"]) <= {"r7lm", "r7lmh", "r7lmhn", "r7p"}
    assert not any(c.startswith(("r7p_duty", "r7lmprobe")) for c in non_img["cell_id"])
    qc = pd.read_csv(r7.OUT / "qc_v7.csv").set_index("cell_id")["primary"].astype(bool)
    assert qc.reindex(non_img["cell_id"]).all()


def test_r7_train_cells_rejects_a_prefix_cell(tmp_path, real_v7):
    import data
    cat = data.catalogue()
    v1 = cat[cat["source"] == "v1"]["cell_id"].iloc[0]
    cfg = tmp_path / "c.csv"
    pd.DataFrame({"threads": [4], "batch": [1], "cell_ids": [v1]}).to_csv(cfg, index=False)
    with pytest.raises(ValueError, match="post-fix"):
        peaks.r7_train_cells(cat, cfg)


def test_build_r7_peak_model_is_peak_model_of_peaks_table_and_writes(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(peaks, "r7_train_cells", lambda cat, cfg: ["a", "l0", "c0"])
    cat = pd.DataFrame({"cell_id": ["a", "l0", "c0", "zz"], "path": ["p"] * 4})

    def fake(c, drop_ctx_read=True):
        seen["ids"] = list(c["cell_id"])
        return _r7table()
    monkeypatch.setattr(peaks, "peaks_table", fake)
    out = tmp_path / "sub" / "pm.csv"
    df = peaks.build_r7_peak_model(cat, "cfg.csv", out)
    assert seen["ids"] == ["a", "l0", "c0"] and out.is_file()
    pd.testing.assert_frame_equal(pd.read_csv(out), df.reset_index(drop=True), check_dtype=False)
    assert {"llm", "peripheral"} <= set(df["family"])


def test_build_r7_peak_model_keeps_only_the_new_kinds_of_the_v7_cells(monkeypatch):
    """An LM or r7p cell also has load_weights / warmup / baseline phases: they must not feed the image kinds' rows."""
    t = _r7table()
    extra = pd.DataFrame([_row("l0", "lm_x", "warmup", 10.0, 30.0, 90.0), _row("c0", "r7p_camera_fps15", "baseline_A", 4.0, 40.0, 90.0)])
    monkeypatch.setattr(peaks, "r7_train_cells", lambda cat, cfg: ["a", "l0", "c0"])
    monkeypatch.setattr(peaks, "peaks_table", lambda c, drop_ctx_read=True: pd.concat([t, extra], ignore_index=True))
    cat = pd.DataFrame({"cell_id": ["a", "l0", "c0"], "path": ["p"] * 3})
    m = peaks.build_r7_peak_model(cat, "cfg").set_index(["family", "kind"])
    assert ("llm", "infer") not in m.index and ("peripheral", "idle") not in m.index
    assert m.loc[("*", "infer"), "r_max_1ms"] == pytest.approx(1.2)


def test_real_cell_peaks_of_an_lm_and_a_camera_cell_have_the_new_kinds(real_v7):
    import data
    cat = data.catalogue()
    for pre, kinds in [("r7lmh_", {"prefill", "decode"}), ("r7p_camera", {"camera"})]:
        c = cat[cat["cell_id"].str.startswith(pre)].iloc[0]
        d = peaks.cell_peaks(c["path"])
        d = d.assign(kind=d["phase"].map(peaks.kind_of))
        for k in kinds:
            r = d[d["kind"] == k]
            assert len(r) == 1 and np.isfinite(r[["mean_P_W", "P_W_p99_10ms", "P_W_max_1ms"]].to_numpy()).all()


def test_cli_peak_model_round_r7_calls_the_one_builder(tmp_path, monkeypatch, capsys):
    import cli
    import data
    calls = {}
    monkeypatch.setattr(data, "catalogue", lambda: pd.DataFrame({"cell_id": ["a"]}))

    def build(cat, cfg, out=None):
        calls.update(cfg=str(cfg), out=str(out))
        return peaks.peak_model(_r7table())
    monkeypatch.setattr(peaks, "build_r7_peak_model", build)
    out = tmp_path / "pm.csv"
    assert cli.main(["peak-model", "--round", "r7", "--configs", "frozen.csv", "--out", str(out)]) == 0
    assert calls == {"cfg": "frozen.csv", "out": str(out)}
    # the R7 round never writes the committed default (reports/r7/peak_model.csv is pinned)
    assert cli.main(["peak-model", "--round", "r7", "--configs", "frozen.csv"]) == 1
    assert "--out" in capsys.readouterr().err
