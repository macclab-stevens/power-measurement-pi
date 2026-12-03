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
    idx = {f"yolo_{c}": 10 + i for i, c in enumerate("abcdef")}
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
        self.models = set(train["base_model"])
        SpyM4.fits.append((target, self.models))
        return self

    def predict(self, test):
        assert set(test["base_model"]).isdisjoint(self.models), "M4Physics predicts a model it was fitted on"
        col = {"latency_ms": "latency_ms", "mean_P_W": "mean_P_W", "energy_mJ": "energy_mJ"}[self.target]
        return test[col].to_numpy(float) * 1.1


M4P = {"latency_ms": {"beta": 0.5}, "mean_P_W": {"alpha": 0.1}, "energy_mJ": {"latency": {"beta": 0.5}, "power": {"alpha": 0.1}}}


def _graphs(tmp_path, names):
    for m in names:
        (tmp_path / f"{m}_224.csv").write_text(GRAPH)


def _spy_all(monkeypatch):
    """Spies on every place a fold reads training data, bound to the fold's held-out model through `box` (set by the fold wrapper):
    M6OpSum.fit records the models it is fitted on and its predict refuses a row of any of them as the held-out model (the final prediction
    and the scale); `opsum_lomo.pick_beta` refuses the held-out model in its training profiles or its scoring rows (the beta pick);
    `opsum_lomo.fold_scale` refuses it in the profiles the task scale is computed over. M4Physics' own spy checks fit vs predict."""
    seen, box = [], {"held": None}
    real_fit, real_predict = mm.M6OpSum.fit, mm.M6OpSum.predict
    real_pick, real_scale = opsum_lomo.pick_beta, opsum_lomo.fold_scale

    def fit(self, train, target, params=None):
        self._spy_models = set(train["base_model"])
        seen.append(self._spy_models)
        return real_fit(self, train, target, params)

    def predict(self, test):
        if box["held"] in set(test["base_model"]) & getattr(self, "_spy_models", set()):
            raise AssertionError(f"M6OpSum predicts {box['held']}, which it was fitted on")
        return real_predict(self, test)

    def pick(train_profiles, train_rows, store, params=None):
        assert box["held"] not in set(train_profiles["base_model"]) | set(train_rows["base_model"]), "held-out model in the beta pick"
        return real_pick(train_profiles, train_rows, store, params)

    def scale(m6, train_p, mapper, mode, held):
        assert held not in set(train_p["base_model"]), "held-out model in the task scale"
        return real_scale(m6, train_p, mapper, mode, held)

    monkeypatch.setattr(mm.M6OpSum, "fit", fit)
    monkeypatch.setattr(mm.M6OpSum, "predict", predict)
    monkeypatch.setattr(opsum_lomo, "pick_beta", pick)
    monkeypatch.setattr(opsum_lomo, "fold_scale", scale)
    return seen, box


def _run_spied(tmp_path, monkeypatch, leak=False):
    """k = 3 over 6 models; the table has threads-1 rows for the YOLO models, so `pick_beta` really scores rows (the profiles are all
    threads 4). With leak the fold trains on the held-out model in place of one training model (same size k): the spy must fail it."""
    SpyM4.fits = []
    monkeypatch.setattr(mm, "M4Physics", SpyM4)
    seen, box = _spy_all(monkeypatch)
    names = ["m0", "m1", "m2", "m3", "yolo_a", "yolo_b"]
    _graphs(tmp_path, names)
    table = _table(names)
    table = pd.concat([table, table[table["base_model"].str.startswith("yolo")].assign(threads=1)], ignore_index=True)
    data = ds.make_data(synth_profiles(tuple(names)), table, tmp_path, M4P)
    real = ds.fold_predict

    def fold(d, held, sub):
        box["held"] = held
        return real(d, held, sub[:-1] + [held] if leak else sub)

    monkeypatch.setattr(ds, "fold_predict", fold)
    return names, seen, ds.learning_curve_unit(data, k=3, seed=2)


def test_leakage_spy_held_out_never_in_subset(tmp_path, monkeypatch):
    names, m6, rows = _run_spied(tmp_path, monkeypatch)
    assert set(rows["base_model"]) == set(names) and (rows["k"] == 3).all() and (rows["seed"] == 2).all()
    assert m6 and all(len(s) == 3 for s in m6) and all(len(s) == 3 for _, s in SpyM4.fits)
    assert {t for t, _ in SpyM4.fits} == {"latency_ms", "mean_P_W", "energy_mJ"}
    assert (rows["threads"] == 1).any()                              # threads-1 rows are scored, so the beta pick can score rows


def test_leakage_spy_catches_a_leaky_fold(tmp_path, monkeypatch):
    """The mutant of the review: same size k, but the held-out model replaces one training model. The spy must fail it."""
    with pytest.raises(AssertionError):
        _run_spied(tmp_path, monkeypatch, leak=True)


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
    # No M4 half: the real M4Physics needs the full feature table and a spy would make 1.1 x y in both paths (vacuous). M4 parity is
    # established on the real data by check_reproduces (k = 34 gives 11.11 % / 77.97 %). Latent difference: fold_predict trains M4 on
    # PROFILED models only, opsum_lomo.run on every other table model; identical while every table model is profiled (35 = 35).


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


# ---- M5: the units behind the report's labels and guards --------------------------------------------------------------------
NOFLAG = {"threads_not4": False, "imgsz_outside_family": False, "rare": False, "far": False}


def test_explain_row_labels_order_and_boundaries():
    e = ds.explain_row
    assert e(0.20, 0.10001, NOFLAG, 0.0) == "H-form" and e(0.20, 0.0999, NOFLAG, 0.0) != "H-form"      # in-sample > 10 % and >= half
    assert e(0.30, 0.15, NOFLAG, 0.0) == "H-form" and e(0.30, 0.1499, {**NOFLAG, "far": True}, 0.0) == "H-cov"   # half boundary
    assert e(0.04, 0.0, NOFLAG, 0.01) == "H-noise" and e(0.04, 0.0, NOFLAG, 0.0099) != "H-noise"             # cv >= a quarter of the APE
    for f in ("threads_not4", "imgsz_outside_family", "rare", "far"):
        assert e(0.20, 0.0, {**NOFLAG, f: True}, 0.0) == "H-cov"
    assert e(0.20, 0.19, {**NOFLAG, "far": True}, 0.0) == "H-form"          # first match wins: form before coverage
    assert e(0.20, 0.0, NOFLAG, 0.0) == "H-data"                            # a real gap and nothing else
    assert e(0.06, 0.055, NOFLAG, 0.0) == "no-gap"                          # LOMO within 1 point of in-sample: nothing to explain
    assert e(0.06, 0.0499, NOFLAG, 0.0) == "H-data" and e(0.0599, 0.0501, NOFLAG, 0.0) == "no-gap"


def test_check_reproduces_raises_on_a_drift_and_passes_on_the_committed():
    ok = pd.DataFrame({"k": 34, "v7d_ape": [0.0531, 0.0531, 0.2630], "m4lat_ape": [0.1111, 0.1111, 0.7797]})
    ds.check_reproduces(ok)
    bad = ok.assign(v7d_ape=[0.0531, 0.0531, 0.30])
    with pytest.raises(RuntimeError, match="v7d"):
        ds.check_reproduces(bad)
    with pytest.raises(RuntimeError, match="m4lat"):
        ds.check_reproduces(ok.assign(m4lat_ape=[0.12, 0.12, 0.7797]))


def test_fit_power_law_flags_a_at_zero_as_ill_posed():
    ks = np.array([9.0, 17.0, 26.0, 34.0])
    f = ds.fit_power_law(ks, 0.9 * ks ** -0.5)                                  # plateau exactly 0
    assert not f["ok"] and "a at" in f["why"]


def test_extrapolate_reports_ok_refits_and_targets():
    recs = [{"model": "X", "k": k, "seed": str(s), "p90": 0.2 + 0.8 * k ** -0.7 + 0.002 * (s - 2)} for k in (9, 17, 26) for s in range(5)]
    recs.append({"model": "X", "k": 34, "seed": "0", "p90": 0.2 + 0.8 * 34 ** -0.7})
    e = ds.extrapolate(pd.DataFrame(recs), "X", "p90", B=60, seed=0)
    assert e["fit"]["ok"] and e["fit"]["a"] == pytest.approx(0.2, abs=0.02) and 0 < e["n_ok"] <= 60
    assert e["targets"][140][0] < e["targets"][70][0] < 0.2 + 0.8 * 34 ** -0.7


def test_in_sample_scores_all_models_and_noise_floor_summarises(tmp_path, monkeypatch):
    class InSampleM4(SpyM4):                                                    # in-sample: predicting the fitted rows is the point
        def predict(self, test):
            return test[{"latency_ms": "latency_ms", "mean_P_W": "mean_P_W", "energy_mJ": "energy_mJ"}[self.target]].to_numpy(float) * 1.1

    monkeypatch.setattr(mm, "M4Physics", InSampleM4)
    names = ["m0", "m1", "m2", "yolo_a", "yolo_b"]
    _graphs(tmp_path, names)
    prof, table = synth_profiles(tuple(names)).assign(started_utc="2026-01-01"), _table(names)
    data = ds.make_data(prof, table, tmp_path, M4P)
    ins = ds.in_sample(data)
    assert len(ins) == 10 and set(ins["base_model"]) == set(names)             # every scored row, fitted on all models
    np.testing.assert_allclose(ins["m4lat_is_ape"], 0.1)                        # the spy's 1.1 x y
    assert (ins["v7d_is_ape"] >= 0).all() and np.isfinite(ins["v7d_is_ape"]).all()
    full = ds.learning_curve_unit(data, k=4, seed=0)
    rt = ds.row_table(data, full, tmp_path, prof)
    assert len(rt) == 10 and rt["exploratory"].all() and set(rt["explains_v7d"]) <= {"H-form", "H-noise", "H-cov", "H-data", "no-gap"}
    nf = ds.noise_floor(data, prof, tmp_path, rt)
    assert nf["latency_cv"]["max"] == pytest.approx(0.01) and np.isfinite(nf["ratio_sd_log"])


def test_beta_confounded_seeds_matches_fold_predicts_real_beta_fallback(tmp_path, monkeypatch):
    """Not a copy of the function's expression: run the real `fold_predict` for the thread-varied models and record whether `pick_beta`
    could score anything (its `scored` flag). A seed is flagged exactly when some such fold could not, i.e. beta fell back to 1.0."""
    monkeypatch.setattr(mm, "M4Physics", SpyM4)
    names = [f"m{i}" for i in range(6)] + [f"yolo_{c}" for c in "abcdef"]       # 5 other detection models: the draw can miss the other varied one
    varied = ("yolo_a", "yolo_b")
    _graphs(tmp_path, names)
    table = _table(names)
    table = pd.concat([table, table[table["base_model"].isin(varied)].assign(threads=1)], ignore_index=True)   # only they have threads != 4
    data = ds.make_data(synth_profiles(tuple(names)), table, tmp_path, M4P)
    scored = []
    real = opsum_lomo.pick_beta

    def spy(*a, **k):
        r = real(*a, **k)
        scored.append(r[1])
        return r

    monkeypatch.setattr(opsum_lomo, "pick_beta", spy)
    flags = ds.beta_confounded_seeds(names, 3, range(12), varied)
    for seed, flag in zip(range(12), flags):
        fell_back = False
        for h in varied:
            scored.clear()
            ds.fold_predict(data, h, ds.stratified_subset(h, names, 3, seed))
            fell_back |= not scored[0]                              # the first pick_beta call of the fold is the fold's
        assert flag == fell_back
    assert any(flags) and not all(flags)                            # both kinds of seed occur at k = 3
    assert not any(ds.beta_confounded_seeds(names, 11, range(5), varied))     # k = all others keeps the other varied model
