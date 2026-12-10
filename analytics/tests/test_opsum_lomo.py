"""opsum-lomo (R7 Task 8b): fold isolation, rows scored, skips counted, exploratory=false."""
import json

import numpy as np
import pandas as pd
import pytest

import mode_a_models as mm
import opsum_lomo
from test_mode_a_models import synth_profiles

GRAPH = ("name,input_shapes,input_dtypes,concrete_inputs,calls_per_frame,cpu_time_ms_per_frame,self_cpu_time_ms_per_frame,"
         "flops_per_frame\n" 'aten::relu_,"[[1, 4, 2, 2]]","[""float""]","[null]",3.0,1.0,1.0,0.0\n')


def table_for(models):
    rows = []
    for m in models:
        for mhz in (1500, 2400):
            rows.append({"base_model": m, "imgsz": 224, "threads": 4, "cpu_mhz": mhz, "cpu_ghz": mhz / 1000, "quant": "fp32",
                         "batch": 1, "layer_hooks": "off", "latency_ms": 10.0 + len(m) + mhz / 1000})
    rows.append({"base_model": "m0", "imgsz": 224, "threads": 4, "cpu_mhz": 2400, "cpu_ghz": 2.4, "quant": "int8-static",
                 "batch": 1, "layer_hooks": "off", "latency_ms": 5.0})            # not an fp32 frame: out of scope, not "skipped"
    return pd.DataFrame(rows)


class SpyM4:
    def fit(self, train, target, params=None):
        self.models = set(train["base_model"])
        assert params == {"beta": 0.5}                                              # the frozen manifest params are passed through
        return self

    def predict(self, test):
        return test["latency_ms"].to_numpy(float) * 1.1


def test_lomo_fold_isolation_skips_and_labels(tmp_path, monkeypatch):
    fits = []
    real_fit = mm.M6OpSum.fit

    def spy_fit(self, train, target, params=None):
        fits.append(set(train["base_model"]))
        return real_fit(self, train, target, params)

    monkeypatch.setattr(mm.M6OpSum, "fit", spy_fit)
    m4s = []

    class M4(SpyM4):
        def fit(self, train, target, params=None):
            m4s.append(set(train["base_model"]))
            return super().fit(train, target, params)

    monkeypatch.setattr(mm, "M4Physics", M4)
    for m in ("m0", "m1", "m2"):                                                  # m3 has a profile but no graph below
        (tmp_path / f"{m}_224.csv").write_text(GRAPH)
    prof = synth_profiles(("m0", "m1", "m2", "m3"))
    table = table_for(["m0", "m1", "m2", "m3", "m9"])
    rows, s = opsum_lomo.run(prof, table, tmp_path, {"beta": 0.5})
    assert fits and all(len(f) >= 1 for f in fits)
    held_of = lambda f: ({"m0", "m1", "m2", "m3"} - f)                              # noqa: E731
    assert all(len(held_of(f)) == 1 for f in fits)                                  # every fit leaves exactly its held-out model out
    assert {next(iter(held_of(f))) for f in fits} == {"m0", "m1", "m2", "m3"}
    assert all(("m9" not in f) for f in fits)                                       # a table-only model never enters M6 profiles
    assert all(len(f) == 4 and "m9" in f and len({"m0", "m1", "m2", "m3"} - f) == 1 for f in m4s)   # M4 sees every other table model
    assert set(rows["base_model"]) == {"m0", "m1", "m2"} and len(rows) == 6        # m3: no graph -> 2 rows skipped
    assert s["n_skipped"] == 2 and s["n_rows"] == 6 and s["n_models"] == 3 and s["exploratory"] is False
    assert (rows["exploratory"] == False).all()                                     # noqa: E712
    np.testing.assert_allclose(rows["m4_ape"], 0.1)
    assert s["m4_mdape"] == pytest.approx(0.1) and np.isfinite(s["m6_maxape"])
    assert s["train_models_m4_median"] == 4 and s["train_models_m6_median"] == 3     # M4 sees m9 too
    assert s["betas"].keys() == {"m0", "m1", "m2"} and s["criterion_met"] in (True, False)


def test_lomo_needs_other_models_and_handles_no_rows(tmp_path):
    rows, s = opsum_lomo.run(synth_profiles(("m0",)), table_for(["m0"]), tmp_path, {})
    assert rows.empty and s["n_rows"] == 0 and s["criterion_met"] is False


def test_lomo_unseen_classes_column_count_and_second_summary(tmp_path, monkeypatch):
    monkeypatch.setattr(mm, "M4Physics", SpyM4)
    odd = GRAPH + 'aten::weird_op,"[[1, 4, 2, 2]]","[""float""]","[null]",2.0,1.0,1.0,0.0\n'
    (tmp_path / "m0_224.csv").write_text(odd)                                       # class `other` is absent from the profiles
    for m in ("m1", "m2"):
        (tmp_path / f"{m}_224.csv").write_text(GRAPH)
    rows, s = opsum_lomo.run(synth_profiles(("m0", "m1", "m2")), table_for(["m0", "m1", "m2"]), tmp_path, {"beta": 0.5})
    assert "unseen_classes" in rows.columns
    assert set(rows.loc[rows["base_model"] == "m0", "unseen_classes"]) == {"other"}
    assert set(rows.loc[rows["base_model"] != "m0", "unseen_classes"]) == {""}
    assert s["n_unseen_rows"] == 2 and s["unseen_models"] == ["m0"] and s["n_rows"] == 6
    assert s["n_rows_clean"] == 4 and np.isfinite(s["m6_mdape_clean"]) and np.isfinite(s["m4_mdape_clean"])
    assert s["m4_mdape"] == pytest.approx(0.1)                                      # headline stays over ALL rows


def test_pick_beta_scores_only_rows_at_unprofiled_thread_counts():
    from test_mode_a_models import FakeStore, _op_rows
    store = FakeStore({("m7", 224, "fp32"): _op_rows(7)})                          # a graph with flops, so beta matters
    prof = synth_profiles(("m0", "m1", "m2"), beta=0.5, threads=1)                  # profiled at 1 thread only
    mk = lambda th, y: pd.DataFrame({"base_model": "m7", "imgsz": 224, "threads": th, "cpu_ghz": 2.4, "latency_ms": y})  # noqa: E731
    rows4 = mk([1, 1], [1e9, 1e9])                                                  # threads == profiled: ignored by the score
    assert opsum_lomo.pick_beta(prof, rows4, store) == (1.0, False)                 # nothing to score: default, flagged
    p = {b: mm.M6OpSum(store).fit(prof, "latency_ms", {"beta": b}).predict(mk([4], [1.0])) for b in (0.5, 0.75, 1.0)}
    target = float(p[0.75][0])                                                      # measured latency that beta 0.75 reproduces
    rows = pd.concat([rows4, mk([4], [target])], ignore_index=True)
    assert opsum_lomo.pick_beta(prof, rows, store) == (0.75, True)                  # picked on the threads-4 row alone


# ---- Task 8c: the declared variants, their params in every fit, the variant table and the pick rule --------------------------
def test_variants_are_the_declared_ladder():
    V = opsum_lomo.VARIANTS
    assert list(V) == ["baseline", "V1", "V2", "V3", "V4", "V5", "V6", "V7a", "V7b", "V7c", "V7d"]
    assert V["baseline"] == {} and V["V1"] == {"weight": "model"}
    assert V["V2"] == {**V["V1"], "clock_free": True}
    assert V["V3"] == {**V["V2"], "refine": True}
    assert V["V4"] == {**V["V3"], "ai_split": 32.0}
    assert V["V5"] == {**V["V3"], "roofline": True}
    assert V["V6"] == {**V["V3"], "out_term": True}
    assert V["V7a"] == {**V["V6"], "table_map": True} and V["V7b"] == {**V["V6"], "fold_scale": "all"}
    assert V["V7c"] == {**V["V6"], "table_map": True, "fold_scale": "all"} and V["V7d"] == {**V["V6"], "fold_scale": "task"}
    assert all("beta" not in p for p in V.values())                                 # beta is picked per fold, never fixed here
    assert opsum_lomo.PICK in V


def _spy_fits(monkeypatch):
    seen = []
    real_fit = mm.M6OpSum.fit

    def spy_fit(self, train, target, params=None):
        seen.append(dict(params or {}))
        return real_fit(self, train, target, params)

    monkeypatch.setattr(mm.M6OpSum, "fit", spy_fit)
    return seen


def test_run_fits_every_fold_and_every_beta_candidate_with_the_variant_params(tmp_path, monkeypatch):
    monkeypatch.setattr(mm, "M4Physics", SpyM4)
    for m in ("m0", "m1", "m2"):
        (tmp_path / f"{m}_224.csv").write_text(GRAPH)
    table = table_for(["m0", "m1", "m2"])
    table = pd.concat([table, table[table["base_model"] == "m1"].assign(threads=1)], ignore_index=True)  # beta is scored
    seen = _spy_fits(monkeypatch)
    rows, s = opsum_lomo.run(synth_profiles(("m0", "m1", "m2")), table, tmp_path, {"beta": 0.5}, m6_params={"weight": "model"})
    assert seen and all(p.get("weight") == "model" and "beta" in p for p in seen)
    assert {p["beta"] for p in seen} == {0.5, 0.75, 1.0}
    assert s["m6_params"] == {"weight": "model"} and len(rows) == 8
    seen.clear()
    _, s = opsum_lomo.run(synth_profiles(("m0", "m1", "m2")), table, tmp_path, {"beta": 0.5})
    want = opsum_lomo.VARIANTS[opsum_lomo.PICK]
    opts = {k: v for k, v in want.items() if k not in opsum_lomo.CAL_KEYS}          # the calibration keys are not M6OpSum options
    assert s["m6_params"] == want and all({k: p[k] for k in opts} == opts for p in seen)   # default: the picked variant


def test_pick_variant_lowest_mdape_then_maxape_on_a_tie():
    t = pd.DataFrame({"variant": ["a", "b", "c", "d"], "m6_mdape": [0.0904, 0.0896, 0.0951, 0.0912],
                      "m6_maxape": [0.50, 0.60, 0.10, 0.40]})
    assert opsum_lomo.pick_variant(t) == "a"                                        # 9.0 vs 9.0 %: tie, a has the lower MaxAPE
    assert opsum_lomo.pick_variant(t.iloc[1:]) == "b"
    assert opsum_lomo.pick_variant(t.iloc[2:]) == "d"


def test_run_variants_scores_every_variant_on_the_same_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(mm, "M4Physics", SpyM4)
    for m in ("m0", "m1", "m2"):
        (tmp_path / f"{m}_224.csv").write_text(GRAPH)
    variants = {"a": {}, "b": {"weight": "model"}, "c": {"weight": "model", "clock_free": True}}
    out = opsum_lomo.run_variants(synth_profiles(("m0", "m1", "m2")), table_for(["m0", "m1", "m2"]), tmp_path, {"beta": 0.5},
                                  variants)
    assert list(out["variant"]) == ["a", "b", "c"]
    assert set(out["n_rows"]) == {6} and set(out["n_models"]) == {3}
    np.testing.assert_allclose(out["m4_mdape"], 0.1)                               # M4Physics on the same rows for every variant
    assert [json.loads(p) for p in out["params"]] == list(variants.values())
    assert out["picked"].sum() == 1 and out.loc[out["picked"], "variant"].item() == opsum_lomo.pick_variant(out)
    assert (out["exploratory"] == False).all() and out["criterion_met"].dtype == bool   # noqa: E712
    for c in ("m6_mdape", "m6_maxape", "m6_p90", "m4_maxape", "worst_model", "worst_ape"):
        assert c in out.columns


def test_cli_refuses_an_undeclared_variant_before_loading_anything(tmp_path, capsys):
    import argparse
    import cli
    args = argparse.Namespace(profiles=str(tmp_path / "absent"), out=str(tmp_path / "o.csv"), graphs=None, table=None,
                              variant="V9", variants_out=None)
    assert cli.cmd_opsum_lomo(args) == 2
    assert "unknown --variant 'V9'" in capsys.readouterr().out and not (tmp_path / "o.csv").exists()


# ---- Task 8c fix round 1 ------------------------------------------------------------------------------------------------------
def test_pick_variant_tie_is_within_a_tenth_of_a_point_of_the_minimum():
    t = pd.DataFrame({"variant": ["x", "y", "z"], "m6_mdape": [0.0904, 0.0906, 0.0915], "m6_maxape": [0.5, 0.3, 0.1]})
    assert opsum_lomo.pick_variant(t) == "y"        # 9.06 is within 0.1 of 9.04 (rounding would split them 9.0 / 9.1); 9.15 is not


def test_pick_is_the_rule_applied_to_the_committed_variants_table():
    from pathlib import Path
    t = pd.read_csv(Path(opsum_lomo.__file__).parent / "reports" / "r7" / "opsum_variants.csv")
    assert list(t["variant"]) == list(opsum_lomo.VARIANTS)
    assert [json.loads(p) for p in t["params"]] == list(opsum_lomo.VARIANTS.values())
    assert opsum_lomo.pick_variant(t) == opsum_lomo.PICK
    assert t.loc[t["picked"], "variant"].tolist() == [opsum_lomo.PICK]


def test_bias_decomposition_separates_target_offset_graph_and_fit(tmp_path):
    """One row per profile: its own latency (training target), the matching R6 latency (scored target), their ratio, and the
    in-sample prediction of its configuration from the NUC graph and from its own Pi graph."""
    import opdata
    for m in ("m0", "m1"):
        (tmp_path / f"{m}_224.csv").write_text(GRAPH)
    prof = synth_profiles(("m0", "m1", "m2")).assign(started_utc="2026-12-02T10:00:00+00:00")   # as load_profiles has it
    heads = prof.groupby("profile_id").first().reset_index()
    table = pd.DataFrame({"base_model": heads["base_model"], "imgsz": 224, "threads": 4, "cpu_mhz": heads["clock_mhz"],
                          "cpu_ghz": heads["clock_mhz"] / 1000, "quant": "fp32", "batch": 1, "layer_hooks": "off",
                          "latency_ms": heads["latency_ms"] * 1.02})
    table = table[~((table["base_model"] == "m2") & (table["cpu_mhz"] == 1500))]        # one profile without an R6 row
    out = opsum_lomo.bias_decomposition(prof, table, tmp_path, {"weight": "model"})
    assert len(out) == 6 and set(out["base_model"]) == {"m0", "m1", "m2"}
    full = out.dropna(subset=["r6_ms"])
    assert len(full) == 5 and np.allclose(full["ratio"], 1 / 1.02)
    assert np.isnan(out.loc[(out["base_model"] == "m2") & (out["clock_mhz"] == 1500), "ratio"]).all()
    assert out.loc[out["base_model"] == "m2", "pred_nuc"].isna().all()                   # m2 has no NUC graph: NaN, not a guess
    beta = out["beta"].iloc[0]
    m = mm.M6OpSum(opdata.OpGraphStore(profiles=prof)).fit(prof, "latency_ms", {"weight": "model", "beta": beta})
    cfg = pd.DataFrame({"base_model": out["base_model"], "imgsz": out["imgsz"], "threads": out["threads"],
                        "cpu_ghz": out["clock_mhz"] / 1000})
    np.testing.assert_allclose(out["pred_pi"], m.predict(cfg), rtol=1e-12)
    m.store = opdata.OpGraphStore(graph_dir=tmp_path)
    np.testing.assert_allclose(out["pred_nuc"], m.predict(cfg), rtol=1e-12)
    np.testing.assert_allclose(out["prof_ms"], heads.set_index("profile_id").loc[out["profile_id"], "latency_ms"])


# ---- Task 8d: declared calibration variants V7a-V7d ---------------------------------------------------------------------------
def _cal_setup(tmp_path, monkeypatch, models, rename=None):
    """Profiles of `models` (renamed by `rename`), graphs and table for them; M4Physics spied; M6OpSum.predict returns 10 ms for
    every row (so a scale is visible as pred / 10); returns (profiles, table)."""
    monkeypatch.setattr(mm, "M4Physics", SpyM4)

    def fake_predict(self, test):
        self.unseen_classes_ = [[] for _ in range(len(test))]
        return np.full(len(test), 10.0)

    monkeypatch.setattr(mm.M6OpSum, "predict", fake_predict)
    prof = synth_profiles(models)
    prof["latency_ms"] = prof["latency_ms"] * 0 + prof["profile_id"].map(lambda p: 7.0 + 3.0 * (sum(map(ord, p)) % 5))
    if rename:
        for old, new in rename.items():
            prof["base_model"] = prof["base_model"].replace(old, new)
    names = sorted(set(prof["base_model"]))
    for m in names:
        (tmp_path / f"{m}_224.csv").write_text(GRAPH)
    return prof, table_for(names)


def _lat(prof, models):
    return prof[prof["base_model"].isin(models)].groupby("profile_id")["latency_ms"].first().to_numpy(float)


def test_fold_scale_is_the_median_over_the_folds_training_profiles_only(tmp_path, monkeypatch):
    prof, table = _cal_setup(tmp_path, monkeypatch, ("m0", "m1", "m2"))
    seen = []
    real = opsum_lomo.profile_ratios

    def spy(m6, train_p, mapper):
        seen.append(set(train_p["base_model"]))
        return real(m6, train_p, mapper)

    monkeypatch.setattr(opsum_lomo, "profile_ratios", spy)
    rows, s = opsum_lomo.run(prof, table, tmp_path, {"beta": 0.5}, {"fold_scale": "all"})
    assert len(seen) == 3 and all(len(x) == 2 for x in seen)                    # every fold: the two other models only
    for m in ("m0", "m1", "m2"):
        want = 10.0 * np.median(_lat(prof, {"m0", "m1", "m2"} - {m}) / 10.0)
        np.testing.assert_allclose(rows.loc[rows["base_model"] == m, "m6_pred_ms"], want)
    assert s["m6_params"] == {"fold_scale": "all"}


def test_v7a_applies_the_calibration_files_constants_and_never_refits(tmp_path, monkeypatch):
    prof, table = _cal_setup(tmp_path, monkeypatch, ("m0", "m1", "m2"))
    cal = json.loads(opsum_lomo.TIMING_CAL.read_text())
    assert opsum_lomo.timing_map() == (cal["scale"], cal["offset_ms"])         # the committed file, as is
    f = tmp_path / "cal.json"
    f.write_text(json.dumps({"scale": 2.0, "offset_ms": 1.5}))
    monkeypatch.setattr(opsum_lomo, "TIMING_CAL", f)
    rows, _ = opsum_lomo.run(prof, table, tmp_path, {"beta": 0.5}, {"table_map": True})
    np.testing.assert_allclose(rows["m6_pred_ms"], 2.0 * 10.0 + 1.5)


def test_v7c_scale_is_computed_against_the_table_mapped_latencies(tmp_path, monkeypatch):
    prof, table = _cal_setup(tmp_path, monkeypatch, ("m0", "m1", "m2"))
    f = tmp_path / "cal.json"
    f.write_text(json.dumps({"scale": 2.0, "offset_ms": 1.5}))
    monkeypatch.setattr(opsum_lomo, "TIMING_CAL", f)
    rows, _ = opsum_lomo.run(prof, table, tmp_path, {"beta": 0.5}, {"table_map": True, "fold_scale": "all"})
    for m in ("m0", "m1", "m2"):
        t = _lat(prof, {"m0", "m1", "m2"} - {m})
        want = np.median((2.0 * t + 1.5) / 21.5) * 21.5                         # s = median(map(prof) / map(pred)), pred = s x map(pred)
        np.testing.assert_allclose(rows.loc[rows["base_model"] == m, "m6_pred_ms"], want)


def test_v7d_uses_the_task_split_yolo_against_classification(tmp_path, monkeypatch):
    prof, table = _cal_setup(tmp_path, monkeypatch, ("m0", "m1", "m2", "m3", "m4"), {"m3": "yolo3", "m4": "yolo4"})
    rows, _ = opsum_lomo.run(prof, table, tmp_path, {"beta": 0.5}, {"fold_scale": "task"})
    cls, det = {"m0", "m1", "m2"}, {"yolo3", "yolo4"}
    for m in sorted(cls | det):
        group = (det if m in det else cls) - {m}                                # the held-out model's own task, training models only
        want = 10.0 * np.median(_lat(prof, group) / 10.0)
        np.testing.assert_allclose(rows.loc[rows["base_model"] == m, "m6_pred_ms"], want)
    with pytest.raises(ValueError, match="fold_scale"):
        opsum_lomo.run(prof, table, tmp_path, {"beta": 0.5}, {"fold_scale": "bogus"})


def test_threads_subset_summary_scores_the_same_rows_by_thread_count():
    """M7: the threads-4 subset (the only thread count the Pi profiles and every quote use) beside the full set."""
    import pandas as pd
    rows = pd.DataFrame({"threads": [4, 4, 4, 1], "m6_ape": [0.02, 0.04, 0.10, 0.26], "m4_ape": [0.05, 0.07, 0.30, 0.50]})
    s = opsum_lomo.subset_summary(rows, threads=4)
    assert s["n_rows"] == 3 and s["m6_mdape"] == pytest.approx(0.04) and s["m6_maxape"] == pytest.approx(0.10)
    assert s["m4_mdape"] == pytest.approx(0.07) and s["m4_maxape"] == pytest.approx(0.30)
    assert opsum_lomo.subset_summary(rows, threads=2)["n_rows"] == 0
