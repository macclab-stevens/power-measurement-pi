"""data-sufficiency (R7 exploratory): no leakage into a training subset, stratified subset sizes, seed reproducibility, parity of
k = all-others with opsum_lomo.run, the power-law fit and the support / noise / bootstrap tables."""
import numpy as np
import pandas as pd
import pytest

import data_sufficiency as ds
import mode_a_models as mm
import opsum_lomo
from test_mode_a_models import synth_profiles
from test_opsum_lomo import GRAPH

@pytest.fixture(autouse=True)
def _yolo_names(monkeypatch):
    """synth_profiles derives a model's op graph from its index (m<i>); give the detection test models indices too."""
    import test_mode_a_models as t
    idx = {"yolo_a": 10, "yolo_b": 11, "yolo_c": 12}
    monkeypatch.setattr(t, "opdata_index", lambda m: idx[m] if m in idx else int(m.lstrip("m")))


MODELS = [f"m{i}" for i in range(6)] + ["yolo_a", "yolo_b", "yolo_c"]


def test_stratified_subset_sizes_and_exclusion():
    for k in (2, 4, 5, 7):
        sub = ds.stratified_subset("m0", MODELS, k, seed=1)
        assert len(sub) == len(set(sub)) == k and "m0" not in sub and set(sub) <= set(MODELS)
        det = [m for m in sub if m.startswith("yolo")]
        others = [m for m in MODELS if m != "m0"]
        want = k * 3 / len(others)                                   # 3 of the 8 other models are detection
        assert abs(len(det) - want) < 1 and len(det) >= 1 and len(sub) - len(det) >= 1   # proportional, each stratum present


def test_stratified_subset_held_detection_and_full_k():
    sub = ds.stratified_subset("yolo_a", MODELS, 4, seed=3)
    assert "yolo_a" not in sub and len(sub) == 4
    assert sorted(ds.stratified_subset("m0", MODELS, 8, seed=3)) == sorted(set(MODELS) - {"m0"})   # k = all others: no randomness
    with pytest.raises(ValueError):
        ds.stratified_subset("m0", MODELS, 9, seed=0)


def test_stratified_subset_seed_reproducible_and_seed_dependent():
    a = ds.stratified_subset("m1", MODELS, 4, seed=7)
    assert a == ds.stratified_subset("m1", MODELS, 4, seed=7)
    draws = {tuple(ds.stratified_subset("m1", MODELS, 4, seed=s)) for s in range(12)}
    assert len(draws) > 1


def _table(models):
    rows = []
    for i, m in enumerate(models):
        for mhz in (1500, 2400):
            rows.append({"base_model": m, "imgsz": 224, "threads": 4, "cpu_mhz": mhz, "cpu_ghz": mhz / 1000, "quant": "fp32",
                         "batch": 1, "layer_hooks": "off", "latency_ms": 10.0 + len(m) + mhz / 1000 + i,
                         "mean_P_W": 8.0 + i / 10, "energy_mJ": 100.0 + i, "family_set": "v4", "macs": 1e9 * (i + 1),
                         "params": 1e6 * (i + 1), "latency_cv": 0.01, "energy_cv": 0.02})
    return pd.DataFrame(rows)


class SpyM4:
    fits: list = []

    def fit(self, train, target, params=None):
        self.target = target
        SpyM4.fits.append((target, set(train["base_model"])))
        return self

    def predict(self, test):
        col = {"latency_ms": "latency_ms", "mean_P_W": "mean_P_W", "energy_mJ": "energy_mJ"}[self.target]
        return test[col].to_numpy(float) * 1.1


M4P = {"latency_ms": {"beta": 0.5}, "mean_P_W": {"alpha": 0.1}, "energy_mJ": {"latency": {"beta": 0.5}, "power": {"alpha": 0.1}}}


def _graphs(tmp_path, names):
    for m in names:
        (tmp_path / f"{m}_224.csv").write_text(GRAPH)


def test_leakage_spy_held_out_never_in_subset(tmp_path, monkeypatch):
    SpyM4.fits = []
    monkeypatch.setattr(mm, "M4Physics", SpyM4)
    m6 = []
    real_fit = mm.M6OpSum.fit

    def spy(self, train, target, params=None):
        m6.append(set(train["base_model"]))
        return real_fit(self, train, target, params)

    monkeypatch.setattr(mm.M6OpSum, "fit", spy)
    names = ["m0", "m1", "m2", "m3", "yolo_a", "yolo_b"]
    _graphs(tmp_path, names)
    data = ds.make_data(synth_profiles(tuple(names)), _table(names), tmp_path, M4P)
    rows = ds.learning_curve_unit(data, k=3, seed=2)
    assert set(rows["base_model"]) == set(names) and (rows["k"] == 3).all() and (rows["seed"] == 2).all()
    assert m6 and all(len(s) == 3 for s in m6)                                  # M6OpSum sees exactly k profiled models per fit
    assert all(len(s) == 3 for _, s in SpyM4.fits)                              # and M4Physics exactly k table models
    # each fold's fits exclude the held-out model: the 6 folds are the 6 distinct complements
    for held in names:
        assert any(held not in s for s in m6)
    for t, s in SpyM4.fits:
        assert len(set(names) - s) >= 3                                         # at least the held-out one and 2 more are out
    assert {t for t, _ in SpyM4.fits} == {"latency_ms", "mean_P_W", "energy_mJ"}


def test_unit_seed_reproducible_and_seeds_differ(tmp_path, monkeypatch):
    monkeypatch.setattr(mm, "M4Physics", SpyM4)
    names = ["m0", "m1", "m2", "m3", "m4", "yolo_a", "yolo_b"]
    _graphs(tmp_path, names)
    data = ds.make_data(synth_profiles(tuple(names)), _table(names), tmp_path, M4P)
    a, b = ds.learning_curve_unit(data, 3, 5), ds.learning_curve_unit(data, 3, 5)
    pd.testing.assert_frame_equal(a, b)
    c = ds.learning_curve_unit(data, 3, 6)
    assert not np.allclose(a["v7d_pred"], c["v7d_pred"])


def test_all_others_matches_opsum_lomo_run(tmp_path, monkeypatch):
    monkeypatch.setattr(mm, "M4Physics", SpyM4)
    names = ["m0", "m1", "m2", "yolo_a", "yolo_b"]
    _graphs(tmp_path, names)
    prof, table = synth_profiles(tuple(names)), _table(names)
    from opsum_lomo import run
    ref, _ = run(prof, table, tmp_path, M4P["latency_ms"])
    data = ds.make_data(prof, table, tmp_path, M4P)
    got = ds.learning_curve_unit(data, k=len(names) - 1, seed=0)
    key = ["base_model", "imgsz", "threads", "cpu_mhz"]
    ref, got = ref.sort_values(key).reset_index(drop=True), got.sort_values(key).reset_index(drop=True)
    np.testing.assert_allclose(got["v7d_pred"], ref["m6_pred_ms"])
    np.testing.assert_allclose(got["m4lat_pred"], ref["m4_pred_ms"])


def test_curve_stats():
    ape = np.array([0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.5])
    s = ds.curve_stats(ape)
    assert s["median"] == pytest.approx(0.055) and s["max"] == 0.5
    assert s["p90"] == pytest.approx(np.quantile(ape, 0.9)) and s["top5"] == pytest.approx(np.mean([0.5, 0.09, 0.08, 0.07, 0.06]))


def test_power_law_fit_recovers_and_flags_ill_posed():
    ks = np.array([9.0, 17.0, 26.0, 34.0])
    y = 0.05 + 0.8 * ks ** -0.7
    f = ds.fit_power_law(ks, y)
    assert f["ok"] and f["a"] == pytest.approx(0.05, abs=1e-3) and f["c"] == pytest.approx(0.7, abs=1e-2)
    assert f["predict"](140.0) == pytest.approx(0.05 + 0.8 * 140 ** -0.7, abs=1e-3)
    assert not ds.fit_power_law(ks[:3], y[:3])["ok"]                           # fewer than 4 points: ill-posed, no extrapolation
    flat = ds.fit_power_law(ks, np.full(4, 0.2))
    assert flat["ok"] is False or flat["b"] == pytest.approx(0.0, abs=1e-6)


def test_bootstrap_ci_over_models_is_seeded_and_brackets():
    rows = pd.DataFrame({"base_model": np.repeat([f"m{i}" for i in range(10)], 3), "ape": np.linspace(0.01, 0.3, 30)})
    a, b = ds.bootstrap_models(rows, "ape", B=50, seed=1), ds.bootstrap_models(rows, "ape", B=50, seed=1)
    assert a == b
    assert a["median"][0] <= rows["ape"].median() <= a["median"][1] and a["max"][1] <= 0.3 + 1e-12


def test_support_measures():
    t = _table(["m0", "m1", "m2", "m3"])
    t.loc[t["base_model"] == "m3", "family_set"] = "lockbox2"
    t.loc[(t["base_model"] == "m2") & (t["cpu_mhz"] == 1500), "threads"] = 1
    sup = ds.support_table(t, t[t["quant"] == "fp32"], None)
    r3 = sup[sup["base_model"] == "m3"].iloc[0]
    assert r3["n_family_train"] == 0 and r3["imgsz_outside_family"]            # sole member of its family: no support at all
    r0 = sup[sup["base_model"] == "m0"].iloc[0]
    assert r0["n_family_train"] == 2 and not r0["imgsz_outside_family"]
    assert sup[sup["threads"] == 1]["threads_not4"].all() and (sup["nn_dist"] >= 0).all()


def test_support_rare_class_shares_count_classes_seen_in_fewer_than_three_other_models():
    from test_mode_a_models import FakeStore, _op_rows
    prof = synth_profiles(("m0", "m1", "m2", "m3"))                              # classes: conv_kxk and act in all four models
    g = _op_rows(0)
    odd = pd.concat([g, pd.DataFrame([{"name": "aten::weird", "input_shapes": "", "op_class": "matmul", "calls": 10.0,
                                       "flops": 1e9, "bytes": 1e6}])], ignore_index=True)      # matmul: in no profile at all
    store = FakeStore({("m0", 224, "fp32"): odd, ("m1", 224, "fp32"): _op_rows(1)})
    t = _table(["m0", "m1", "m2", "m3"])
    sup = ds.support_table(t, t[t["base_model"].isin(["m0", "m1"])], (prof, store))
    r0, r1 = sup[sup["base_model"] == "m0"].iloc[0], sup[sup["base_model"] == "m1"].iloc[0]
    assert r0["rare_flops_share"] == pytest.approx(1e9 / (1e9 + g["flops"].sum()))
    assert r0["rare_calls_share"] == pytest.approx(10.0 / (10.0 + g["calls"].sum()))
    assert r1["rare_flops_share"] == 0.0 and r1["rare_calls_share"] == 0.0
