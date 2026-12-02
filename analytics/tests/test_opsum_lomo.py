"""opsum-lomo (R7 Task 8b): fold isolation, rows scored, skips counted, exploratory=false."""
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
