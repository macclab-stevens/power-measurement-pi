"""Tests for peaks_r8.py (R8 Task 7): 0.975 quantile, 15-cell family rule, per-cell ratios, coverage, and builder."""
import numpy as np
import pandas as pd
import pytest

import peaks
import peaks_r8 as pk8


def _cells(n, model="regnetx400", hi=lambda k: 1 + k / 20.0, p99=lambda k: 1 + k / 40.0, start=0):
    k = np.arange(1, n + 1)
    return pd.DataFrame({
        "cell_id": [f"{model}_{start + i}" for i in range(n)],
        "base_model": model,
        "phase": "forward",
        "mean_P_W": 5.0,
        "P_W_p99_10ms": 5.0 * p99(k),
        "P_W_max_1ms": 5.0 * hi(k),
    })


def test_constants():
    assert (pk8.PEAK_Q, pk8.FALLBACK_Q, pk8.MIN_FAMILY_CELLS) == (0.975, 0.985, 15)


def test_quantile_is_the_linear_one_and_exact():
    m = pk8.peak_model_r8(_cells(40))
    r = m[(m["family"] == "regnet") & (m["kind"] == "infer")].iloc[0]
    assert r["r_max_1ms"] == pytest.approx(2.95125, abs=1e-9)
    assert r["r_p99_10ms"] == pytest.approx(1.975625, abs=1e-9)
    assert r["n_cells"] == 40


def test_parity_with_peaks_at_the_old_quantile():
    df = pd.concat([_cells(30), _cells(12, "convnextt", start=100), _cells(7, "vitb16", start=200)])
    pd.testing.assert_frame_equal(pk8.peak_model_r8(df, q=0.90), peaks.peak_model(df))


def test_cell_ratio_is_the_max_over_the_cells_phases():
    df = pd.DataFrame({
        "cell_id": ["a", "a"],
        "base_model": "resnet50",
        "phase": ["forward", "warmup"],
        "mean_P_W": 5.0,
        "P_W_p99_10ms": [7.0, 8.0],
        "P_W_max_1ms": [7.5, 9.5],
    })
    c = pk8.cell_ratios(df)
    assert len(c) == 1
    assert c.iloc[0]["r_max_1ms"] == pytest.approx(1.9)
    assert c.iloc[0]["r_p99_10ms"] == pytest.approx(1.6)
    assert c.iloc[0]["kind"] == "infer"


@pytest.mark.parametrize("n_own, expect", [(14, 2.0), (15, 1.2)])
def test_family_rule_boundary_at_15_cells(n_own, expect):
    df = pd.concat([_cells(n_own, "regnetx400", hi=lambda k: 1.2), _cells(60, "mbv2", hi=lambda k: 2.0, start=500)])
    m = pk8.peak_model_r8(df)
    assert pk8.peak_ratios_r8(m, "regnetx400", "infer")["r_max_1ms"] == pytest.approx(expect)
    assert peaks.peak_ratios(m, "regnetx400", "infer")["r_max_1ms"] == pytest.approx(1.2 if n_own >= 5 else 2.0)  # the R7 rule is untouched


def test_coverage_of_the_model_on_its_own_cells():
    df = _cells(40)
    assert pk8.peak_coverage(pk8.cell_ratios(df), pk8.peak_model_r8(df)) == pytest.approx(0.975)
    assert pk8.peak_coverage(pk8.cell_ratios(df), pk8.peak_model_r8(df, q=pk8.FALLBACK_Q)) >= 0.975
    assert pk8.peak_coverage(pk8.cell_ratios(df), pk8.peak_model_r8(df, q=1.0)) == pytest.approx(1.0)


def test_pooled_row_and_missing_family():
    m = pk8.peak_model_r8(_cells(20))
    assert pk8.peak_ratios_r8(m, "unknownnet", "infer") is not None
    assert pk8.peak_ratios_r8(m, "regnetx400", "decode") is None


def test_build_r8_peak_model_filters_r7_kinds_writes_csv_and_returns_coverage(tmp_path, monkeypatch):
    seen = {}
    img = _cells(20, "regnetx400", hi=lambda k: 1.2)
    lm_prefill = pd.DataFrame({
        "cell_id": [f"lm_{i}" for i in range(4)],
        "base_model": "lm_gemma-3-270m",
        "phase": "prefill",
        "mean_P_W": 5.0,
        "P_W_p99_10ms": 6.0,
        "P_W_max_1ms": [7.0, 8.0, 9.0, 10.0],
    })
    lm_warmup = pd.DataFrame({
        "cell_id": ["lm_0"],
        "base_model": "lm_gemma-3-270m",
        "phase": "warmup",
        "mean_P_W": 5.0,
        "P_W_p99_10ms": 50.0,
        "P_W_max_1ms": 100.0,
    })
    cam_base = pd.DataFrame({
        "cell_id": ["c_0"],
        "base_model": "r7p_camera_fps15",
        "phase": "baseline_A",
        "mean_P_W": 4.0,
        "P_W_p99_10ms": 40.0,
        "P_W_max_1ms": 80.0,
    })
    cam_ok = pd.DataFrame({
        "cell_id": ["c_0"],
        "base_model": "r7p_camera_fps15",
        "phase": "mission:0:camera",
        "mean_P_W": 4.0,
        "P_W_p99_10ms": 4.8,
        "P_W_max_1ms": 6.0,
    })

    def fake_peaks_table(sub, drop_ctx_read=True):
        seen["ids"] = list(sub["cell_id"])
        return pd.concat([img, lm_prefill, lm_warmup, cam_base, cam_ok], ignore_index=True)

    monkeypatch.setattr(peaks, "peaks_table", fake_peaks_table)
    cat = pd.DataFrame({"cell_id": [*img["cell_id"], *lm_prefill["cell_id"], "c_0", "ignored_cell"], "path": ["p"] * 26})
    out = tmp_path / "r8" / "peak_model_r8.csv"
    model, cov = pk8.build_r8_peak_model(cat, [*img["cell_id"], *lm_prefill["cell_id"], "c_0"], out=out)
    assert "ignored_cell" not in seen["ids"]
    assert out.is_file()
    pd.testing.assert_frame_equal(pd.read_csv(out), model, check_dtype=False)
    idx = model.set_index(["family", "kind"])
    assert ("llm", "infer") not in idx.index
    assert ("peripheral", "idle") not in idx.index
    assert idx.loc[("regnet", "infer"), "r_max_1ms"] == pytest.approx(1.2)
    assert idx.loc[("peripheral", "camera"), "r_max_1ms"] == pytest.approx(1.5)
    assert 0.9 <= cov <= 1.0


def test_build_r8_peak_model_empty_returns_empty_and_nan():
    cat = pd.DataFrame({"cell_id": ["a"], "path": ["p"]})
    model, cov = pk8.build_r8_peak_model(cat, [])
    assert model.empty and list(model.columns) == peaks.PEAK_MODEL_COLS
    assert np.isnan(cov)
