"""Tests for R8 data layer (`r8data.py`) and additive source / family registrations."""
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import data
import derive
import mode_a_models as mm
import r7freeze
import r8data
import settings
from conftest import make_cell

REPO = Path(__file__).resolve().parents[2]

OLD_SOURCES = ("v1", "v2", "v3", "v4", "lockbox", "lockbox2", "lockbox3", "v5", "lockbox4", "mission", "v6", "lockbox5", "mission2", "v7",
               "lockbox6", "mission3", "lmhold")
OLD_HOLDOUTS = ("lockbox", "lockbox2", "lockbox3", "lockbox4", "mission", "lockbox5", "mission2", "lockbox6", "mission3", "lmhold")


@pytest.fixture
def real_r8():
    """Real Block 1 R8 dataset; skipped until ~/pi-power-data/r8a/cells exists."""
    root = settings.data_root()
    if not (root / "r8a" / "cells").is_dir():
        pytest.skip("real r8a dataset not present")
    return root


def test_r7_defaults_unchanged():
    assert data.SOURCES[:17] == OLD_SOURCES and data.HOLDOUT_SOURCES[:10] == OLD_HOLDOUTS
    assert data.SOURCES[17:] == ("r8a", "r8lm", "r8soak", "r8p", "lockbox7", "mission4", "lmhold2")
    assert data.HOLDOUT_SOURCES[10:] == ("lockbox7", "mission4", "lmhold2")
    assert r7freeze.FROZEN_HOLDOUTS == ("lockbox", "lockbox6", "mission3", "lmhold") and r7freeze.PREFIX_SOURCES == ("v1", "v2", "lockbox")
    assert [mm.family_of(m) for m in ("resnet50", "swint", "yolo11n", "vgg16", "alexnet", "maxvitt", "vitl32")] == [
        "resnet", "swin", "yolo", "vgg", "alexnet", "maxvit", "vit"]


def test_families_of_the_holdout2_models():
    assert {m: mm.family_of(m) for m in ("resnet152", "wresnet101", "mnasnet13", "vgg19", "swinv2b", "vitl16", "yolo11n-seg")} == {
        "resnet152": "resnet", "wresnet101": "resnet", "mnasnet13": "mobile", "vgg19": "vgg", "swinv2b": "swin", "vitl16": "vit", "yolo11n-seg": "yolo"}


def test_sources_and_static_dirs():
    assert r8data.R8_TRAIN_SOURCES == r7freeze.FROZEN_SOURCES + ("lockbox6", "mission3", "lmhold", "r8a", "r8lm", "r8soak")
    assert set(r8data.R8_TRAIN_SOURCES).isdisjoint(r8data.HOLDOUT2_SOURCES)
    assert "lockbox7_static" not in r8data.R8_STATIC_DIRS and "lockbox6_static" in r8data.R8_STATIC_DIRS
    assert {"alexnet", "vgg16", "inceptionv3", "swinv2s", "swinb", "maxvitt", "shufv2x20"} <= set(r8data.models_r8())


def test_models_r8_includes_block1a_and_soak():
    with open(REPO / "docs" / "review" / "r8-evidence" / "rev1_block1a_fill.csv", newline="") as fh:
        b1a = {r["model"] for r in csv.DictReader(fh) if r["already_in_r7"] == "False"}
    assert set(r8data.BLOCK1A_MODELS) == b1a
    m = set(r8data.models_r8())
    assert b1a <= m
    assert {"yolo11s", "resnet50"} <= m
    assert tuple(sorted(m)) == r8data.models_r8()


def _cat():
    return pd.DataFrame({"cell_id": ["a", "b", "c", "d", "e"], "source": ["v7", "lockbox6", "r8a", "lockbox7", "v2"]})


def test_r8_table_refuses_a_holdout2_cell():
    t = pd.DataFrame({"cell_ids": ["a;b", "c", "d"]})
    with pytest.raises(ValueError, match="d"):
        r8data.check_r8_table(t, _cat())


def test_r8_table_refuses_pre_fix_and_unknown_cells():
    with pytest.raises(ValueError, match="e"):
        r8data.check_r8_table(pd.DataFrame({"cell_ids": ["a;e"]}), _cat())
    with pytest.raises(ValueError, match="zz"):
        r8data.check_r8_table(pd.DataFrame({"cell_ids": ["a;zz"]}), _cat())
    r8data.check_r8_table(pd.DataFrame({"cell_ids": ["a;b;c"]}), _cat())          # lockbox 6 is training now


def test_r8_table_refuses_mission2_cell():
    cat = pd.DataFrame({"cell_id": ["a", "m2"], "source": ["r8a", "mission2"]})
    with pytest.raises(ValueError, match="m2"):
        r8data.check_r8_table(pd.DataFrame({"cell_ids": ["a;m2"]}), cat)


def test_disjointness_guard():
    r8data.check_disjoint({"a", "b", "c"}, _cat())
    with pytest.raises(ValueError, match="d"):
        r8data.check_disjoint({"a", "d"}, _cat())


def _write_trace(cell_dir: Path, phases: list[tuple[str, float, float]]):
    """Write a minimal 5 kHz power_trace.parquet for (phase, dur_s, P_W) segments."""
    dt = 0.001
    t_s, p_w, v_v, i_a, ph = [], [], [], [], []
    t = 0.0
    for name, dur, pw in phases:
        n = max(2, round(dur / dt))
        for _ in range(n):
            t_s.append(t)
            p_w.append(pw)
            v_v.append(5.4)
            i_a.append(pw / 5.4)
            ph.append(name)
            t += dt
    n_tot = len(t_s)
    tbl = pa.table({
        "t_s": pa.array(t_s, type=pa.float64()),
        "t_pi_ns": pa.array([1_000_000_000 + int(x * 1e9) for x in t_s], type=pa.int64()),
        "P_W": pa.array(p_w, type=pa.float64()),
        "V_V": pa.array(v_v, type=pa.float64()),
        "I_A": pa.array(i_a, type=pa.float64()),
        "phase": pa.array(ph, type=pa.string()),
        "ctx_read": pa.array([False] * n_tot, type=pa.bool_()),
    })
    pq.write_table(tbl, cell_dir / "power_trace.parquet")


def _synth_image_cell(root: Path, source: str, cid: str, short: str, imgsz: int, mhz: int,
                      quant: str = "fp32", soak: float | None = None, batch: int = 1, threads: int = 4,
                      layer_hooks: str = "off", meta_extra: dict | None = None,
                      alignment: dict | None = None):
    phase_rows = [
        {"phase": "baseline_A", "iter": "", "step": "", "t_start_s": 0.0, "t_end_s": 0.1, "dur_ms": 100.0, "E_mJ": 250.0, "mean_P_W": 2.5, "ctx_read_frac": 0.0},
        {"phase": "forward", "iter": 1, "step": "infer", "t_start_s": 0.1, "t_end_s": 0.3, "dur_ms": 200.0, "E_mJ": 1200.0, "mean_P_W": 6.0, "ctx_read_frac": 0.0},
        {"phase": "forward", "iter": 2, "step": "infer", "t_start_s": 0.3, "t_end_s": 0.5, "dur_ms": 200.0, "E_mJ": 1200.0, "mean_P_W": 6.0, "ctx_read_frac": 0.0},
    ]
    meta = {"model": f"torchvision:{short}", "variant": short, "quant": quant, "imgsz": imgsz,
            "batch": batch, "threads": threads, "cpu_mhz_pinned": mhz, "layer_hooks": layer_hooks,
            "soak_minutes": soak, "achieved_sample_hz": 1000.0, "throttled_start": 0, "throttled_end": 0,
            "executed_dtype": "int8" if quant.startswith("int8") else "float32"}
    if meta_extra:
        meta.update(meta_extra)
    cell = make_cell(
        root, source, cid,
        meta=meta,
        phase_rows=phase_rows,
        alignment=alignment or {"pass": True, "max_residual_ms": 0.1, "slips": [], "slip_rate_hz": 1000.0, "slip_samples_total": 0},
        index={"model_key": short, "cpu_mhz": mhz, "family": source},
    )
    _write_trace(cell, [("baseline_A", 0.1, 2.5), ("forward", 0.4, 6.0)])
    return cell


def _synth_lm_cell(root: Path, source: str, cid: str, stem: str, quant: str, seq: int, mhz: int,
                   mission_meta: dict | None = None):
    phase_rows = [
        {"phase": "baseline_A", "iter": "", "step": "", "t_start_s": 0.0, "t_end_s": 0.1, "dur_ms": 100.0, "E_mJ": 250.0, "mean_P_W": 2.5, "ctx_read_frac": 0.0},
        {"phase": "prefill", "iter": 1, "step": "prefill", "t_start_s": 0.1, "t_end_s": 0.2, "dur_ms": 100.0, "E_mJ": 700.0, "mean_P_W": 7.0, "ctx_read_frac": 0.0},
        {"phase": "decode", "iter": 1, "step": "decode", "t_start_s": 0.2, "t_end_s": 0.3, "dur_ms": 100.0, "E_mJ": 600.0, "mean_P_W": 6.0, "ctx_read_frac": 0.0},
    ]
    meta = {
        "task": "lm", "model": f"hf-config:{stem}", "modes": ["prefill", "decode"],
        "quant": quant, "seq_len": seq, "gen_tokens": 32, "cpu_mhz_pinned": mhz,
        "layer_hooks": "off", "executed_dtype": "bfloat16" if quant == "bf16" else "float32",
        "achieved_sample_hz": 1000.0, "throttled_start": 0, "throttled_end": 0,
        "latency_ms_per_mode": None if mission_meta else {"prefill": {"mean": 100.0}, "decode": {"mean": 100.0}},
    }
    if mission_meta is not None:
        meta["mission"] = mission_meta
    cell = make_cell(
        root, source, cid, meta=meta, phase_rows=phase_rows,
        alignment={"pass": True, "max_residual_ms": 0.1, "slips": [], "slip_rate_hz": 1000.0, "slip_samples_total": 0},
        index={"model_key": f"mission_{mission_meta['name']}" if mission_meta else f"lm_{stem}",
               "task": "lm", "cpu_mhz": mhz, "family": source},
    )
    _write_trace(cell, [("baseline_A", 0.1, 2.5), ("prefill", 0.1, 7.0), ("decode", 0.1, 6.0)])
    return cell


def test_build_r8_table_synthetic(tmp_path, monkeypatch):
    monkeypatch.setenv("ANALYTICS_DATA", str(tmp_path))
    _synth_image_cell(tmp_path, "lockbox6", "l6_vgg16", "vgg16", 224, 1500)
    _synth_image_cell(tmp_path, "r8a", "r8a_swins", "swins", 224, 2000, quant="int8-dynamic")
    _synth_image_cell(tmp_path, "r8soak", "r8soak_yolo11s", "yolo11s", 640, 2400, soak=35.0)
    _synth_image_cell(tmp_path, "lockbox7", "l7_resnet152", "resnet152", 224, 2400)
    _synth_image_cell(tmp_path, "v2", "v2_resnet50", "resnet50", 224, 2400)

    cat = data.catalogue(tmp_path)
    der = derive.derive_all(cat, cache=False)
    t, desc = r8data.build_r8_table((cat, der))

    used = set(";".join(t["cell_ids"]).split(";"))
    assert used == {"l6_vgg16", "r8a_swins"}
    assert set(t["base_model"]) == {"vgg16", "swins"}
    assert "quant_mac_share" in t.columns
    assert float(t.loc[t["base_model"] == "swins", "quant_mac_share"].iloc[0]) > 0.0
    assert {"log_params", "log_macs_per_px", "depth"} <= set(desc.columns)


def test_build_r8_lm_synthetic(tmp_path, monkeypatch):
    monkeypatch.setenv("ANALYTICS_DATA", str(tmp_path))
    _synth_lm_cell(tmp_path, "lmhold", "lmh_danube", "danube3-500m", "fp32", 256, 2400)
    _synth_lm_cell(tmp_path, "lmhold", "lmgen_G1", "danube3-500m", "int8-dynamic", 256, 2400, mission_meta={"name": "G1"})
    _synth_lm_cell(tmp_path, "r8lm", "r8lm_qwen3", "qwen3-0.25b", "int8-dynamic", 128, 1500)
    _synth_lm_cell(tmp_path, "r8lm", "r8lm_bf16", "qwen3-0.25b", "bf16", 128, 1500)
    _synth_lm_cell(tmp_path, "lmhold2", "lmh2_qwen2", "qwen3-0.25b", "fp32", 256, 2400)

    cat = data.catalogue(tmp_path)
    der = derive.derive_all(cat, cache=False)
    cells, table = r8data.build_r8_lm((cat, der))

    assert set(cells["cell_id"]) == {"lmh_danube", "r8lm_qwen3", "r8lm_bf16"}
    assert set(table["role"]) == {"p4", "p4-bf16"}
    assert table.loc[table["quant"] == "bf16", "role"].iloc[0] == "p4-bf16"
    assert (table.loc[table["quant"] != "bf16", "role"] == "p4").all()


def test_peak_cell_ids_excludes_soak_prefix_and_holdout2(tmp_path, monkeypatch):
    monkeypatch.setenv("ANALYTICS_DATA", str(tmp_path))
    _synth_image_cell(tmp_path, "lockbox6", "l6_vgg16", "vgg16", 224, 1500)
    _synth_image_cell(tmp_path, "r8a", "r8a_swins", "swins", 224, 2000)
    _synth_lm_cell(tmp_path, "lmhold", "lmh_danube", "danube3-500m", "fp32", 256, 2400)
    _synth_lm_cell(tmp_path, "lmhold", "lmgen_G1", "danube3-500m", "int8-dynamic", 256, 2400, mission_meta={"name": "G1"})
    _synth_lm_cell(tmp_path, "r8lm", "r8lm_qwen3", "qwen3-0.25b", "int8-dynamic", 128, 1500)
    _synth_image_cell(tmp_path, "r8soak", "r8soak_yolo11s", "yolo11s", 640, 2400, soak=35.0)
    _synth_image_cell(tmp_path, "lockbox7", "l7_resnet152", "resnet152", 224, 2400)
    _synth_image_cell(tmp_path, "v2", "v2_resnet50", "resnet50", 224, 2400)

    cat = data.catalogue(tmp_path)
    ids = r8data.peak_cell_ids(cat)
    assert set(ids) == {"l6_vgg16", "r8a_swins", "lmh_danube", "r8lm_qwen3"}


def test_peak_cell_ids_gates_qc_batch_threads_and_hooks(tmp_path, monkeypatch):
    monkeypatch.setenv("ANALYTICS_DATA", str(tmp_path))
    _synth_image_cell(tmp_path, "r8a", "r8a_ok", "swins", 224, 2000)
    _synth_image_cell(tmp_path, "r8a", "r8a_q4_nonprimary", "swins", 224, 2000, meta_extra={"throttled_end": 1})
    _synth_image_cell(tmp_path, "r8a", "r8a_q2_nonprimary", "swins", 224, 2000,
                      alignment={"pass": False, "max_residual_ms": 999.0, "slips": [], "slip_rate_hz": 1000.0, "slip_samples_total": 0})
    _synth_image_cell(tmp_path, "r8a", "r8a_batch8", "swins", 224, 2000, batch=8)
    _synth_image_cell(tmp_path, "r8a", "r8a_threads2", "swins", 224, 2000, threads=2)
    _synth_image_cell(tmp_path, "r8a", "r8a_hooks_on", "swins", 224, 2000, layer_hooks="on")

    cat = data.catalogue(tmp_path)
    assert r8data.peak_cell_ids(cat) == ["r8a_ok"]
    der = derive.derive_all(cat, cache=False)
    assert r8data.peak_cell_ids(cat, der=der) == ["r8a_ok"]


def test_is_mission_cell_reads_run_meta_when_base_model_not_mission(tmp_path, monkeypatch):
    monkeypatch.setenv("ANALYTICS_DATA", str(tmp_path))
    _synth_lm_cell(tmp_path, "lmhold", "lmh_ok", "danube3-500m", "fp32", 256, 2400)
    mcell = make_cell(
        tmp_path, "lmhold", "lmh_hidden_mission",
        meta={"task": "lm", "model": "hf-config:danube3-500m", "modes": ["prefill", "decode"],
              "quant": "int8-dynamic", "seq_len": 256, "gen_tokens": 32, "cpu_mhz_pinned": 2400,
              "layer_hooks": "off", "executed_dtype": "float32", "achieved_sample_hz": 1000.0,
              "throttled_start": 0, "throttled_end": 0, "mission": {"name": "G1"},
              "latency_ms_per_mode": {"prefill": {"mean": 100.0}, "decode": {"mean": 100.0}}},
        phase_rows=[
            {"phase": "baseline_A", "iter": "", "step": "", "t_start_s": 0.0, "t_end_s": 0.1, "dur_ms": 100.0, "E_mJ": 250.0, "mean_P_W": 2.5, "ctx_read_frac": 0.0},
            {"phase": "prefill", "iter": 1, "step": "prefill", "t_start_s": 0.1, "t_end_s": 0.2, "dur_ms": 100.0, "E_mJ": 700.0, "mean_P_W": 7.0, "ctx_read_frac": 0.0},
            {"phase": "decode", "iter": 1, "step": "decode", "t_start_s": 0.2, "t_end_s": 0.3, "dur_ms": 100.0, "E_mJ": 600.0, "mean_P_W": 6.0, "ctx_read_frac": 0.0},
        ],
        alignment={"pass": True, "max_residual_ms": 0.1, "slips": [], "slip_rate_hz": 1000.0, "slip_samples_total": 0},
        index={"model_key": "lm_danube3-500m", "task": "lm", "cpu_mhz": 2400, "family": "lmhold"},
    )
    _write_trace(mcell, [("baseline_A", 0.1, 2.5), ("prefill", 0.1, 7.0), ("decode", 0.1, 6.0)])

    cat = data.catalogue(tmp_path)
    der = derive.derive_all(cat, cache=False)
    row = cat[cat["cell_id"] == "lmh_hidden_mission"].iloc[0]
    assert row["base_model"] == "lm_danube3-500m"
    assert r8data._is_mission_cell(row) is True
    assert r8data.peak_cell_ids(cat, der=der) == ["lmh_ok"]
    cells, _ = r8data.build_r8_lm((cat, der))
    assert list(cells["cell_id"]) == ["lmh_ok"]

    # Also verify long_runs detects mission3 M3B from run_meta.json when base_model != "mission_M3B"
    m3b_cell = make_cell(
        tmp_path, "mission3", "m3b_meta_only",
        meta={"model": "torchvision:swin_t", "variant": "swint", "imgsz": 224, "cpu_mhz_pinned": 2000,
              "layer_hooks": "off", "achieved_sample_hz": 1000.0, "throttled_start": 0, "throttled_end": 0,
              "mission": {"name": "M3B", "phases": []}},
        alignment={"pass": True, "max_residual_ms": 0.1, "slips": [], "slip_rate_hz": 1000.0, "slip_samples_total": 0},
        index={"model_key": "swint", "cpu_mhz": 2000, "family": "mission3"},
    )
    _write_trace(m3b_cell, [("mission:0:idle", 0.5, 3.0), ("mission:1:infer", 0.5, 7.0)])
    cat2 = data.catalogue(tmp_path)
    der2 = derive.derive_all(cat2, cache=False)
    runs = r8data.long_runs(cat2, der2)
    assert list(runs["run_id"]) == ["M3B"]
    assert runs.iloc[0]["duration_s"] == pytest.approx(1.0, abs=0.02)


def test_refuse_and_builders_refuse_prefix_and_mission2(tmp_path, monkeypatch):
    monkeypatch.setenv("ANALYTICS_DATA", str(tmp_path))
    cat = pd.DataFrame({
        "cell_id": ["ok", "p1", "p2", "pl", "m2", "h2"],
        "source": ["r8a", "v1", "v2", "lockbox", "mission2", "lockbox7"],
    })
    r8data._refuse(["ok"], cat)
    for bad in ("p1", "p2", "pl", "m2", "h2", "unknown"):
        with pytest.raises(ValueError, match=bad):
            r8data._refuse(["ok", bad], cat)

    # Every builder refuses pre-fix / mission2 IDs
    _synth_image_cell(tmp_path, "v2", "v2_c", "vgg16", 224, 1500)
    _synth_image_cell(tmp_path, "mission2", "m2_c", "vgg16", 224, 1500)
    _synth_image_cell(tmp_path, "r8a", "r8a_c", "swins", 224, 2000)
    _synth_lm_cell(tmp_path, "r8lm", "r8lm_c", "qwen3-0.25b", "fp32", 128, 1500)
    bcat = data.catalogue(tmp_path)
    bder = derive.derive_all(bcat, cache=False)

    # 1. build_r8_table
    with monkeypatch.context() as mp:
        mp.setattr(r8data, "r8_qc_primary", lambda c, d: {"v2_c"})
        mp.setattr(r8data.r7, "deploy_cells", lambda c, **kw: c[c["cell_id"] == "v2_c"].assign(mode_a_eligible=True))
        with pytest.raises(ValueError, match="v2_c"):
            r8data.build_r8_table((bcat, bder))

    # 2. build_r8_lm
    with monkeypatch.context() as mp:
        fake_lm = pd.DataFrame([{"cell_id": "m2_c", "model": "qwen3-0.25b", "quant": "fp32", "seq": 128, "gen": 32,
                                "cpu_mhz": 1500, "threads": 4, "role": "p4"}])
        mp.setattr(r8data.r7, "lm_record_table", lambda inputs: (fake_lm, fake_lm))
        v7_dir = tmp_path / "v7"
        v7_dir.mkdir(exist_ok=True)
        (v7_dir / "dataset_index.csv").write_text("cell_id,model_key,task,cpu_mhz,repeat,family\n")
        bcat_v7 = pd.concat([bcat, pd.DataFrame([{"cell_id": "v7_dummy", "source": "v7", "path": "", "task": "lm"}])], ignore_index=True)
        with pytest.raises(ValueError, match="m2_c"):
            r8data.build_r8_lm((bcat_v7, bder))

    # 3. peak_cell_ids
    with monkeypatch.context() as mp:
        mp.setattr(r8data.peaks, "train_cell_ids", lambda *a, **kw: ["v2_c"])
        with pytest.raises(ValueError, match="v2_c"):
            r8data.peak_cell_ids(bcat, der=bder)

    # 4. long_runs (duplicate cell_id mapped to mission2 in tail of cat)
    _synth_image_cell(tmp_path, "r8soak", "sk_c", "resnet50", 224, 2400, soak=35.0)
    scat = data.catalogue(tmp_path)
    sder = derive.derive_all(scat, cache=False)
    scat_bad = pd.concat([scat, pd.DataFrame([{"cell_id": "sk_c", "source": "mission2"}])], ignore_index=True)
    with pytest.raises(ValueError, match="sk_c"):
        r8data.long_runs(scat_bad, sder)


def test_merge_csv_col_allows_identical_duplicates_and_rejects_conflicts(tmp_path):
    a = tmp_path / "a.csv"
    b = tmp_path / "b.csv"
    c = tmp_path / "c.csv"
    pd.DataFrame([{"base_model": "swint", "imgsz": 288, "macs_total": 100.0},
                  {"base_model": "resnet18", "imgsz": 224, "macs_total": 200.0}]).to_csv(a, index=False)
    pd.DataFrame([{"base_model": "swint", "imgsz": 288, "macs_total": 100.0},
                  {"base_model": "alexnet", "imgsz": 224, "macs_total": 300.0}]).to_csv(b, index=False)
    pd.DataFrame([{"base_model": "swint", "imgsz": 288, "macs_total": 101.0}]).to_csv(c, index=False)

    s = r8data._merge_csv_col([a, b, tmp_path / "missing.csv"], "macs_total")
    assert s.loc[("swint", 288)] == pytest.approx(100.0)
    assert s.loc[("resnet18", 224)] == pytest.approx(200.0)
    assert s.loc[("alexnet", 224)] == pytest.approx(300.0)

    with pytest.raises(ValueError, match=r"swint.*288.*c\.csv"):
        r8data._merge_csv_col([a, c], "macs_total")


def test_long_runs_synthetic(tmp_path, monkeypatch):
    monkeypatch.setenv("ANALYTICS_DATA", str(tmp_path))
    # M3B mission cell
    m3b_cell = make_cell(
        tmp_path, "mission3", "mission3_M3B_2000_m2_r00",
        meta={"model": "torchvision:swin_t", "variant": "swint", "imgsz": 224, "cpu_mhz_pinned": 2000,
              "layer_hooks": "off", "achieved_sample_hz": 1000.0, "throttled_start": 0, "throttled_end": 0,
              "mission": {"name": "M3B", "phases": []}},
        alignment={"pass": True, "max_residual_ms": 0.1, "slips": [], "slip_rate_hz": 1000.0, "slip_samples_total": 0},
        index={"model_key": "mission_M3B", "cpu_mhz": 2000, "family": "mission3"},
    )
    _write_trace(m3b_cell, [("mission:0:idle", 0.8, 3.0), ("mission:1:infer", 0.2, 8.0)])
    # Two r8soak cells
    _synth_image_cell(tmp_path, "r8soak", "r8soak_yolo11s_640_t4_2400_r00", "yolo11s", 640, 2400, soak=35.0)
    _synth_image_cell(tmp_path, "r8soak", "r8soak_resnet50_224_t4_2400_r00", "resnet50", 224, 2400, soak=35.0)
    # A holdout-2 cell must never enter
    _synth_image_cell(tmp_path, "mission4", "mission4_M4L_2400_r00", "yolo11s", 640, 2400)

    cat = data.catalogue(tmp_path)
    der = derive.derive_all(cat, cache=False)
    runs = r8data.long_runs(cat, der)
    assert list(runs.columns) == ["run_id", "source", "duration_s", "truth_J", "infer_duty", "idle_share"]
    assert set(runs["run_id"]) == {"M3B", "r8soak_yolo11s_640_t4_2400_r00", "r8soak_resnet50_224_t4_2400_r00"}
    m3b = runs.loc[runs["run_id"] == "M3B"].iloc[0]
    assert m3b["source"] == "mission3"
    assert m3b["duration_s"] == pytest.approx(1.0, abs=0.02)
    assert m3b["infer_duty"] == pytest.approx(0.2, abs=0.02)
    assert m3b["idle_share"] == pytest.approx(2.4 / 4.0, abs=0.02)
    s0 = runs.loc[runs["run_id"] == "r8soak_yolo11s_640_t4_2400_r00"].iloc[0]
    assert s0["source"] == "r8soak" and s0["infer_duty"] == pytest.approx(1.0) and s0["idle_share"] == pytest.approx(0.0)


def test_real_r8_tables(real_r8):
    cat = data.catalogue()
    der = derive.derive_all(cat, cache=True)
    t, _ = r8data.build_r8_table((cat, der))
    cells, lt = r8data.build_r8_lm((cat, der))
    runs = r8data.long_runs(cat, der)
    assert len(t) > 159 and len(lt) > 52 and len(cells) > 104
    assert len(runs) == 3
