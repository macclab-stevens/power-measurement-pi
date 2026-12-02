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
        self.params = params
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
    assert s["betas"].keys() == {"m0", "m1", "m2"} and s["criterion_met"] in (True, False)


def test_lomo_needs_other_models_and_handles_no_rows(tmp_path):
    rows, s = opsum_lomo.run(synth_profiles(("m0",)), table_for(["m0"]), tmp_path, {})
    assert rows.empty and s["n_rows"] == 0 and s["criterion_met"] is False
