"""Mode A candidates and the novelty distance, on synthetic frames."""
import itertools
import json

import numpy as np
import pandas as pd
import pytest

import mode_a_models as mm
import settings
import tables

DESC_COLS = ["log_params", "log_macs_per_px", "depth", "frac_macs_conv", "frac_macs_linear",
             "frac_macs_norm", "frac_macs_act", "frac_macs_pool", "frac_macs_other"]


def make_desc(n=6, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame(rng.normal(size=(n, len(DESC_COLS))), columns=DESC_COLS,
                     index=pd.Index([f"m{i}" for i in range(n)], name="base_model"))
    return d


def make_frame(n_models=5, seed=1, clocks=(1500, 2000, 2400), precisions=("fp32", "int8"), threads=(1, 4),
               batches=(1,), imgsz=(640,), rig="oct2026"):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_models):
        info = {k: float(rng.uniform(1, 3)) for k in ("log_weight_bytes", "log_act_bytes", "depth")}
        fr = rng.dirichlet(np.ones(6))
        macs0 = float(np.exp(rng.uniform(18, 21)))
        for prec, th, mhz, b, sz in itertools.product(precisions, threads, clocks, batches, imgsz):
            macs = macs0 * (sz / 640) ** 2
            r = {"config_key": f"k{len(rows)}", "base_model": f"m{i}", "variant": prec, "precision": prec,
                 "imgsz": sz, "batch": b, "threads": th, "cpu_mhz": mhz, "rig": rig,
                 "n_quantized_modules": 0 if prec == "fp32" else 50, "macs": macs,
                 "log_macs": np.log(macs), "log_params": np.log(macs0) - 3 + 0.1 * i, "cpu_ghz": mhz / 1000,
                 "is_int8": int(prec == "int8"), "is_fp16": int(prec == "fp16"), **info,
                 "act_bytes": float(np.exp(info["log_act_bytes"])), "n_module_calls": 50.0 + 10 * i,
                 "log_n_calls": float(np.log(50.0 + 10 * i)),
                 "v2f": float(tables.vcore_v(mhz) ** 2 * mhz / 1000)}
            r.update({f"frac_macs_{g}": f for g, f in zip(["conv", "linear", "norm", "act", "pool", "other"], fr)})
            rows.append(r)
    df = pd.DataFrame(rows)
    # noiseless log-linear truth
    z = (0.9 * df["log_macs"] + 0.2 * df["log_params"] - 0.3 * df["cpu_ghz"] - 0.1 * df["threads"]
         + 0.05 * df["batch"] - 0.4 * df["is_int8"] + 0.1 * df["is_fp16"])
    df["energy_mJ"] = np.exp(z - 10)
    df["latency_ms"] = np.exp(0.8 * df["log_macs"] - 0.5 * df["cpu_ghz"] - 0.2 * df["threads"] - 8)
    df["mean_P_W"] = df["energy_mJ"] / df["latency_ms"]
    return df


# ---- novelty ----------------------------------------------------------------------------------
def test_novelty_zero_for_training_model_and_grows_with_distance():
    d = make_desc()
    train = ["m0", "m1", "m2"]
    assert mm.novelty_distance(d, "m1", train) == 0.0
    far = d.copy()
    far.loc["m5"] = far.loc["m0"] + 0.5
    far.loc["m4"] = far.loc["m0"] + 5.0
    near_d = mm.novelty_distance(far, "m5", train)
    far_d = mm.novelty_distance(far, "m4", train)
    assert 0 < near_d < far_d


def test_novelty_standardises_over_training_models_only():
    d = pd.DataFrame({"a": [0.0, 1.0, 100.0], "b": [0.0, 2.0, 0.0]}, index=["x", "y", "z"])
    got = mm.novelty_distance(d, "z", ["x", "y"])      # mean/SD from x, y only (population SD)
    mu, sd = np.array([0.5, 1.0]), np.array([0.5, 1.0])
    exp = min(np.linalg.norm((np.array(d.loc[m]) - np.array(d.loc["z"])) / sd) for m in ["x", "y"])
    assert got == pytest.approx(exp)
    assert mu is not None


def test_novelty_sd_floor_for_constant_column():
    d = pd.DataFrame({"a": [1.0, 1.0, 1.0], "b": [0.0, 1.0, 5.0]}, index=["x", "y", "z"])
    v = mm.novelty_distance(d, "z", ["x", "y"])
    assert np.isfinite(v)


# ---- baselines --------------------------------------------------------------------------------
def test_b0_median():
    df = make_frame()
    m = mm.B0Median().fit(df, "energy_mJ", {})
    assert np.all(m.predict(df) == np.median(df["energy_mJ"]))


@pytest.mark.parametrize("target", ["energy_mJ", "latency_ms"])
def test_b1_exact_when_proportional_to_macs(target):
    df = make_frame()
    c = {1500: 3e-9, 2000: 2e-9, 2400: 1.5e-9}
    df[target] = df["cpu_mhz"].map(c) * df["macs"]
    m = mm.B1MacsProportional().fit(df, target, {})
    np.testing.assert_allclose(m.predict(df), df[target], rtol=1e-12)


def test_b1_nearest_clock_and_tie_lower():
    df = make_frame(clocks=(1000, 2000))
    df["energy_mJ"] = df["cpu_mhz"].map({1000: 1e-9, 2000: 5e-9}) * df["macs"]
    m = mm.B1MacsProportional().fit(df, "energy_mJ", {})
    t = df.iloc[:3].copy()
    t["cpu_mhz"] = [1400, 1500, 1600]                     # 1500 is a tie -> lower clock (1000)
    np.testing.assert_allclose(m.predict(t), np.array([1e-9, 1e-9, 5e-9]) * t["macs"])


def test_b1_power_is_per_clock_median_without_macs():
    df = make_frame()
    m = mm.B1MacsProportional().fit(df, "mean_P_W", {})
    med = df.groupby("cpu_mhz")["mean_P_W"].median()
    np.testing.assert_allclose(m.predict(df), df["cpu_mhz"].map(med))
    t = df.copy()
    t["macs"] = t["macs"] * 10
    np.testing.assert_allclose(m.predict(t), m.predict(df))


def test_b3_recovers_loglinear_coefficients():
    df = make_frame(precisions=("fp32", "int8", "fp16"), batches=(1, 4))
    m = mm.B3LogLinear().fit(df, "energy_mJ", {})
    np.testing.assert_allclose(m.coef_, [0.9, 0.2, -0.3, -0.1, 0.05, -0.4, 0.1], atol=1e-6)
    np.testing.assert_allclose(m.predict(df), df["energy_mJ"], rtol=1e-6)


@pytest.mark.parametrize("cls,params", [(mm.M1Ridge, {"alpha": 0.1}), (mm.M2Trees, {"max_depth": 3})])
@pytest.mark.parametrize("target", ["energy_mJ", "latency_ms", "mean_P_W"])
def test_learned_fit_predict_positive(cls, params, target):
    df = make_frame()
    p = cls().fit(df, target, params).predict(df)
    assert p.shape == (len(df),) and np.all(p > 0) and np.all(np.isfinite(p))


def test_m1_fits_scaler_on_training_rows_only():
    df = make_frame()
    m = mm.M1Ridge().fit(df, "energy_mJ", {"alpha": 1.0})
    sc = m.model_.named_steps["scale"]
    np.testing.assert_allclose(sc.mean_[mm.ALL_FEATURES.index("log_macs")], df["log_macs"].mean())


def test_rig_nov_is_derived_from_rig():
    df = make_frame()
    df2 = df.copy()
    df2["rig"] = "nov2026"
    X = mm.feature_matrix(df2, mm.ALL_FEATURES)
    assert np.all(X[:, -1] == 1) and np.all(mm.feature_matrix(df, mm.ALL_FEATURES)[:, -1] == 0)


def test_m2_default_seed_and_override():
    df = make_frame()
    m = mm.M2Trees().fit(df, "energy_mJ", {})
    assert m.model_.random_state == settings.seed()
    m = mm.M2Trees().fit(df, "energy_mJ", {"random_state": 7})
    assert m.model_.random_state == 7


def test_m3_is_product_of_parts():
    df = make_frame()
    spec = {"latency": {"name": "M1Ridge", "params": {"alpha": 0.1}},
            "power": {"name": "M2Trees", "params": {"max_depth": 2, "max_iter": 50}}}
    m = mm.M3Factored().fit(df, "energy_mJ", spec)
    lat = mm.M1Ridge().fit(df, "latency_ms", {"alpha": 0.1}).predict(df)
    pw = mm.M2Trees().fit(df, "mean_P_W", {"max_depth": 2, "max_iter": 50}).predict(df)
    np.testing.assert_allclose(m.predict(df), lat * pw)


def test_m3_only_energy_and_needs_parts():
    df = make_frame()
    spec = {"latency": {"name": "M1Ridge", "params": {}}, "power": {"name": "M1Ridge", "params": {}}}
    with pytest.raises(ValueError):
        mm.M3Factored().fit(df, "latency_ms", spec)
    with pytest.raises(ValueError):
        mm.M3Factored().fit(df, "energy_mJ", {"latency": spec["latency"]})
    assert mm.GRIDS["M3Factored"] is None


# ---- B2 ---------------------------------------------------------------------------------------
def b2_frame():
    """Two training models; m0 is the nearest to the test model m2 in descriptor space."""
    rows = []
    for mdl, base in (("m0", 10.0), ("m1", 1000.0)):
        for prec, th, b, mhz in itertools.product(["fp32", "int8"], [1, 4], [1, 4], [1500, 2000]):
            e = base + 100 * (prec == "int8") + 10 * th + 3 * b + mhz / 100
            rows.append({"base_model": mdl, "imgsz": 640, "batch": b, "threads": th, "cpu_mhz": mhz,
                         "precision": prec, "macs": 1e9 if mdl == "m0" else 4e9, "energy_mJ": e,
                         "latency_ms": e * 2, "mean_P_W": 5.0 + (mdl == "m1") + mhz / 1000})
    return pd.DataFrame(rows)


B2_DESC = pd.DataFrame({"a": [0.0, 10.0, 1.0], "b": [0.0, 10.0, 1.0]}, index=pd.Index(["m0", "m1", "m2"], name="base_model"))


def b2_test_row(**kw):
    r = {"base_model": "m2", "imgsz": 640, "batch": 1, "threads": 4, "cpu_mhz": 2000, "precision": "int8", "macs": 2e9}
    r.update(kw)
    return pd.DataFrame([r])


def b2_expected(train, mdl, macs_test=2e9, **match):
    q = train[train["base_model"] == mdl]
    for k, v in match.items():
        q = q[q[k] == v]
    assert len(q) == 1
    return q["energy_mJ"].iloc[0] * macs_test / q["macs"].iloc[0]


def test_b2_exact_match_nearest_model_and_mac_ratio():
    tr = b2_frame()
    m = mm.B2NearestModel(B2_DESC).fit(tr, "energy_mJ", {})
    got = m.predict(b2_test_row())[0]
    assert got == pytest.approx(b2_expected(tr, "m0", batch=1, threads=4, cpu_mhz=2000, precision="int8"))


def test_b2_power_unscaled_and_latency_scaled():
    tr = b2_frame()
    p = mm.B2NearestModel(B2_DESC).fit(tr, "mean_P_W", {}).predict(b2_test_row())[0]
    assert p == pytest.approx(5.0 + 2.0)       # m0, 2000 MHz, no MAC scaling
    lat = mm.B2NearestModel(B2_DESC).fit(tr, "latency_ms", {}).predict(b2_test_row())[0]
    row = tr[(tr.base_model == "m0") & (tr.batch == 1) & (tr.threads == 4) & (tr.cpu_mhz == 2000) & (tr.precision == "int8")]
    assert lat == pytest.approx(row["latency_ms"].iloc[0] * 2.0)


def test_b2_relaxation_order_threads_then_batch_then_precision_then_clock():
    tr = b2_frame()
    m = mm.B2NearestModel(B2_DESC)
    # drop threads: threads 4 absent; batch/precision/clock match
    t1 = tr[tr["threads"] != 4]
    got = m.fit(t1, "energy_mJ", {}).predict(b2_test_row())[0]
    assert got == pytest.approx(b2_expected(t1, "m0", batch=1, threads=1, cpu_mhz=2000, precision="int8"))
    # then batch: no row has batch 1 with int8 at 2000 and threads 4 -> drop batch (threads dropped too)
    t2 = tr[(tr["threads"] != 4) & (tr["batch"] != 1)]
    got = m.fit(t2, "energy_mJ", {}).predict(b2_test_row())[0]
    assert got == pytest.approx(b2_expected(t2, "m0", batch=4, threads=1, cpu_mhz=2000, precision="int8"))
    # then precision: only fp32 left
    t3 = t2[t2["precision"] == "fp32"]
    got = m.fit(t3, "energy_mJ", {}).predict(b2_test_row())[0]
    assert got == pytest.approx(b2_expected(t3, "m0", batch=4, threads=1, cpu_mhz=2000, precision="fp32"))
    # then nearest clock: only 1500 left; the test row asks for 2400 -> nearest is 2000 (absent) -> 1500
    t4 = t3[t3["cpu_mhz"] == 1500]
    got = m.fit(t4, "energy_mJ", {}).predict(b2_test_row(cpu_mhz=2400))[0]
    assert got == pytest.approx(b2_expected(t4, "m0", batch=4, threads=1, cpu_mhz=1500, precision="fp32"))


def test_b2_relaxation_keeps_batch_before_precision():
    tr = b2_frame()
    # remove int8 at batch 1/threads 4; int8 exists at batch 4 and fp32 exists at batch 1
    t = tr[~((tr["precision"] == "int8") & (tr["batch"] == 1))]
    t = t[t["threads"] != 4]
    got = mm.B2NearestModel(B2_DESC).fit(t, "energy_mJ", {}).predict(b2_test_row())[0]
    # threads dropped, then batch dropped (precision int8 kept): picks the int8 batch-4 row
    assert got == pytest.approx(b2_expected(t, "m0", batch=4, threads=1, cpu_mhz=2000, precision="int8"))


def test_b2_nearest_clock_tie_goes_to_lower():
    tr = b2_frame()
    tr = tr[(tr["batch"] == 1) & (tr["threads"] == 1) & (tr["precision"] == "fp32")]
    got = mm.B2NearestModel(B2_DESC).fit(tr, "energy_mJ", {}).predict(b2_test_row(cpu_mhz=1750))[0]
    assert got == pytest.approx(b2_expected(tr, "m0", cpu_mhz=1500))


def test_b2_standardisation_uses_training_models_only():
    # m2 is far from m0 in raw units but the training-model scale decides the nearest model
    d = pd.DataFrame({"a": [0.0, 1.0, 0.4], "b": [0.0, 100.0, 50.0]}, index=pd.Index(["m0", "m1", "m2"], name="base_model"))
    tr = b2_frame()
    got = mm.B2NearestModel(d).fit(tr, "energy_mJ", {}).predict(b2_test_row())[0]
    # standardised over {m0, m1}: m0 at (-1,-1), m1 at (1,1), m2 at (-0.2, 0): m0 (1.28) nearer than m1 (1.56)
    assert got == pytest.approx(b2_expected(tr, "m0", batch=1, threads=4, cpu_mhz=2000, precision="int8"))
    d2 = d.copy()
    d2.loc["m2"] = [0.9, 60.0]
    got = mm.B2NearestModel(d2).fit(tr, "energy_mJ", {}).predict(b2_test_row())[0]
    assert got == pytest.approx(b2_expected(tr, "m1", batch=1, threads=4, cpu_mhz=2000, precision="int8"))


def test_b2_nearest_model_only_among_candidate_rows():
    tr = b2_frame()
    tr = tr[~((tr["base_model"] == "m0") & (tr["precision"] == "int8"))]   # m0 has no int8 rows
    got = mm.B2NearestModel(B2_DESC).fit(tr, "energy_mJ", {}).predict(b2_test_row())[0]
    assert got == pytest.approx(b2_expected(tr, "m1", batch=1, threads=4, cpu_mhz=2000, precision="int8"))


def test_b2_no_training_row_at_imgsz_falls_back_to_nearest_clock():
    tr = b2_frame()
    got = mm.B2NearestModel(B2_DESC).fit(tr, "energy_mJ", {}).predict(b2_test_row(imgsz=224))
    assert np.all(np.isfinite(got)) and np.all(got > 0)


# ---- contract ---------------------------------------------------------------------------------
def build(name, desc):
    return mm.B2NearestModel(desc) if name == "B2NearestModel" else mm.CANDIDATES[name]()


M3_SPEC = {"latency": {"name": "M1Ridge", "params": {"alpha": 1.0}},
           "power": {"name": "M2Trees", "params": {"max_iter": 30}}}


def all_runs():
    for name in mm.CANDIDATES:
        if name == "M6OpSum":      # latency only, fits per-op profile frames and needs an op-graph store: tested on its own below
            continue
        yield name, (M3_SPEC if name == "M3Factored" else {})


@pytest.mark.parametrize("name,params", list(all_runs()))
def test_predict_before_fit_raises(name, params):
    df = make_frame(n_models=3)
    with pytest.raises(ValueError):
        build(name, make_desc()).predict(df)


@pytest.mark.parametrize("name,params", list(all_runs()))
def test_fit_does_not_mutate_input_and_returns_self(name, params):
    df = make_frame(n_models=4)
    before = df.copy(deep=True)
    m = build(name, make_desc())
    assert m.fit(df, "energy_mJ", params) is m
    pd.testing.assert_frame_equal(df, before)


@pytest.mark.parametrize("name,params", list(all_runs()))
@pytest.mark.parametrize("target", mm.TARGETS)
def test_no_candidate_reads_columns_outside_allowed_set(name, params, target):
    """Frames carry exactly FEATURES (rig_nov derived from rig) + CONFIG_COLS + target + macs;
    everything else (other measures, dyn energy, CVs, cell ids, family, ...) is dropped."""
    if name == "M3Factored" and target != "energy_mJ":
        pytest.skip("M3 is energy only")
    df = make_frame(n_models=4)
    df["dyn_energy_mJ"] = 1.0
    df["energy_cv"] = 0.01
    allowed = set(mm.FEATURES) | set(mm.FEATURES_R2) | set(tables.CONFIG_COLS) | {"macs", "act_bytes", "n_module_calls"}
    factored = name in ("M3Factored", "M4Physics", "M5Pooled") and target == "energy_mJ"
    extra = {"latency_ms", "mean_P_W"} if factored else {target}   # M3 and M4 fit their two parts
    train = df[sorted(allowed | extra)]
    test = df[sorted(allowed)]
    desc = make_desc()
    m = build(name, desc).fit(train, target, params)
    p = m.predict(test)
    assert len(p) == len(test) and np.all(p > 0)
    # predictions are unchanged when the unreadable columns hold garbage
    junk = df.copy()
    for c in set(df.columns) - allowed - extra:
        if df[c].dtype != object:
            junk[c] = np.random.default_rng(0).normal(size=len(df))
    if factored:
        junk["energy_mJ"] = -1.0
    p2 = build(name, desc).fit(junk, target, params).predict(junk)
    np.testing.assert_allclose(p, p2)


def test_registry_and_grids():
    assert set(mm.CANDIDATES) == set(mm.GRIDS)
    for n in ("B0Median", "B1MacsProportional", "B2NearestModel", "B3LogLinear"):
        assert mm.GRIDS[n] == [{}]
    np.testing.assert_allclose([g["alpha"] for g in mm.GRIDS["M1Ridge"]], np.logspace(-2, 4, 7))
    g = mm.GRIDS["M2Trees"]
    assert len(g) == 24 and {x["max_depth"] for x in g} == {2, 3, 4}
    assert {x["min_samples_leaf"] for x in g} == {3, 5} and {x["max_iter"] for x in g} == {100, 300}
    assert {x["learning_rate"] for x in g} == {0.05, 0.1}


def test_nonpositive_target_rejected():
    df = make_frame(n_models=3)
    df.loc[0, "energy_mJ"] = 0.0
    with pytest.raises(ValueError):
        mm.M1Ridge().fit(df, "energy_mJ", {})
    with pytest.raises(ValueError):
        mm.M1Ridge().fit(df, "bogus", {})


def test_real_table_smoke():
    import pathlib
    p = pathlib.Path(__file__).resolve().parents[1] / "reports" / "mode_a_configs.csv"
    df = pd.read_csv(p)
    for name, params in all_runs():
        desc = make_desc_from_table(df)
        p_ = build(name, desc).fit(df, "energy_mJ", params).predict(df)
        assert np.all(p_ > 0)


def make_desc_from_table(df):
    g = df.groupby("base_model").first()
    out = pd.DataFrame({"log_params": g["log_params"], "log_macs_per_px": np.log(g["macs"] / g["imgsz"] ** 2),
                        "depth": g["depth"], **{c: g[c] for c in g.columns if c.startswith("frac_macs_")}})
    return out


# ---- R2: features and M4Physics -----------------------------------------------------------------
def test_features_r2_drops_two_adds_two_and_models_use_it():
    assert set(mm.FEATURES) - set(mm.FEATURES_R2) == {"log_weight_bytes", "frac_macs_other"}
    assert set(mm.FEATURES_R2) - set(mm.FEATURES) == {"v2f", "log_n_calls"}
    assert mm.ALL_FEATURES == mm.FEATURES_R2 + ["rig_nov"]


def m4_frame(n_models=5, seed=2):
    """Latency exactly additive in the M4 cost terms (beta 0.75), power affine in the M4 design."""
    df = make_frame(n_models=n_models, seed=seed, precisions=("fp32", "int8", "fp16"))
    u = 1.0 / df["cpu_ghz"].to_numpy()
    s = df["threads"].to_numpy(float) ** 0.75
    q = df["macs"].to_numpy() * u / s
    df["latency_ms"] = (2e-9 * q * (1 - df["is_int8"] - df["is_fp16"]) + 1e-9 * q * df["is_int8"]
                        + 3e-9 * q * df["is_fp16"] + 5e-8 * df["act_bytes"] * u / s + 0.01 * df["n_module_calls"] * u + 4.0)
    df["mean_P_W"] = 2.0 + 1.5 * df["v2f"] + 0.1 * df["v2f"] * df["threads"]
    df["energy_mJ"] = df["latency_ms"] * df["mean_P_W"]
    return df


@pytest.mark.parametrize("target", mm.TARGETS)
def test_m4_fit_predict_shapes_and_positive(target):
    df = make_frame(n_models=4)
    m = mm.M4Physics().fit(df, target, {})
    p = m.predict(df.iloc[:7])
    assert p.shape == (7,) and np.all(np.isfinite(p)) and np.all(p > 0)


def test_m4_nnls_coefficients_are_non_negative_even_when_the_truth_wants_a_negative_term():
    df = m4_frame()
    df["latency_ms"] = df["latency_ms"] - 3.9 * 1.0   # a negative intercept is not representable
    df["latency_ms"] = df["latency_ms"].clip(lower=0.2)
    for beta in (0.5, 0.75, 1.0):
        m = mm.M4Physics().fit(df, "latency_ms", {"beta": beta})
        assert m.lat_coef_.shape == (6,) and np.all(m.lat_coef_ >= 0) and m.beta_ == beta
        assert np.all(m.predict(df) > 0)


def test_m4_recovers_an_exactly_additive_latency_and_affine_power():
    df = m4_frame(n_models=6)
    lat = mm.M4Physics().fit(df, "latency_ms", {"beta": 0.75}).predict(df)
    np.testing.assert_allclose(lat, df["latency_ms"], rtol=1e-4)
    pw = mm.M4Physics().fit(df, "mean_P_W", {"alpha": 1e-6})
    np.testing.assert_allclose(pw.predict(df), df["mean_P_W"], rtol=1e-3)


def test_m4_energy_is_latency_times_power_of_the_chosen_parts():
    df = m4_frame()
    spec = {"latency": {"beta": 0.5}, "power": {"alpha": 10.0}}
    e = mm.M4Physics().fit(df, "energy_mJ", spec).predict(df)
    lat = mm.M4Physics().fit(df, "latency_ms", {"beta": 0.5}).predict(df)
    pw = mm.M4Physics().fit(df, "mean_P_W", {"alpha": 10.0}).predict(df)
    np.testing.assert_allclose(e, lat * pw)


def test_m4_rows_are_balanced_per_base_model():
    """A base model with 10x the rows must not outweigh a small one: the weights give each model equal total weight."""
    df = m4_frame(n_models=3)
    big = pd.concat([df[df["base_model"] == "m0"]] * 4 + [df[df["base_model"] != "m0"]], ignore_index=True)
    w = mm._row_weights(big, big["latency_ms"].to_numpy(float))
    tot = pd.Series(w ** 2 * big["latency_ms"].to_numpy(float) ** 2).groupby(big["base_model"].to_numpy()).sum()
    np.testing.assert_allclose(tot.to_numpy(), 1.0)   # (w*y)^2 = 1/n_model per row


def test_m4_does_not_mutate_input_and_has_per_target_grids():
    df = m4_frame()
    before = df.copy(deep=True)
    mm.M4Physics().fit(df, "energy_mJ", {})
    pd.testing.assert_frame_equal(df, before)
    assert [g["beta"] for g in mm.GRIDS["M4Physics"]["latency_ms"]] == [0.5, 0.75, 1.0]
    assert [g["alpha"] for g in mm.GRIDS["M4Physics"]["mean_P_W"]] == [0.01, 0.1, 1, 10, 100]
    assert mm.grid_for(mm.GRIDS, "M1Ridge", "energy_mJ") == mm.GRIDS["M1Ridge"]
    assert mm.grid_for(mm.GRIDS, "M4Physics", "mean_P_W") == mm.GRIDS["M4Physics"]["mean_P_W"]
    with pytest.raises(ValueError):
        mm.grid_for(mm.GRIDS, "M4Physics", "energy_mJ")


def test_model_without_features_attribute_predicts_on_the_r1_feature_list():
    """A model pickled before R2 has no `features_`; it must keep using the columns it was fitted on."""
    df = make_frame(n_models=4)
    m = mm.M1Ridge().fit(df, "energy_mJ", {"alpha": 1.0})
    assert m.features_ == mm.ALL_FEATURES
    old = mm.M1Ridge()
    old.model_ = Pipeline_fit(df, mm.R1_ALL_FEATURES, np.log(df["energy_mJ"]))
    old._fitted = True
    np.testing.assert_allclose(old.predict(df), np.exp(old.model_.predict(mm.feature_matrix(df, mm.R1_ALL_FEATURES))))


def Pipeline_fit(df, cols, y):
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    return Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=1.0))]).fit(mm.feature_matrix(df, cols), y)


def test_hook_features_enter_only_when_hooks_vary():
    import pandas as pd
    t = pd.DataFrame({"hooks_on": [1, 1, 1]})
    assert not mm.hooks_vary(t) and mm.features_for(t) == mm.ALL_FEATURES
    t2 = pd.DataFrame({"hooks_on": [1, 0, 1]})
    assert mm.hooks_vary(t2) and mm.features_for(t2) == mm.ALL_FEATURES + mm.HOOK_FEATURES


def test_m4_hook_term_only_with_hooks():
    import pandas as pd
    df = pd.DataFrame({"cpu_ghz": [2.4, 2.4], "threads": [4, 4], "macs": [1e9, 2e9], "act_bytes": [1e6, 2e6],
                       "is_int8": [0, 0], "is_fp16": [0, 0], "n_module_calls": [100, 200], "hooks_on": [1, 0]})
    a, b = mm.M4Physics.latency_design(df, 1.0), mm.M4Physics.latency_design(df, 1.0, hooks=True)
    assert a.shape == (2, 6) and b.shape == (2, 7)
    assert b[0, 5] == b[0, 4] and b[1, 5] == 0.0          # the hook term is the call term on hooks-on rows only


def test_attention_term_only_with_attention_models():
    import pandas as pd
    df = pd.DataFrame({"cpu_ghz": [2.4], "threads": [4], "macs": [1e9], "act_bytes": [1e6], "is_int8": [0], "is_fp16": [0],
                       "n_module_calls": [100], "macs_attn": [5e8]})
    assert mm.M4Physics.latency_design(df, 1.0, attn=True).shape == (1, 7)
    assert not mm.attn_present(pd.DataFrame({"frac_attn": [0.0, 0.01]}))
    t = pd.DataFrame({"frac_attn": [0.0, 0.3], "hooks_on": [1, 1]})
    assert mm.attn_present(t) and mm.features_for(t)[-1] == "frac_attn"


# ---- R4: M5Pooled (M4Physics + architecture-family offsets) -----------------------------------------
def _biased(models_bias: dict, seed=2):
    """One block of rows per model name; latency x exp(bl), power x exp(bp)."""
    base = m4_frame(n_models=len(models_bias), seed=seed)
    old = sorted(set(base["base_model"]), key=lambda m: int(m[1:]))
    out = []
    for o, (name, (bl, bp)) in zip(old, models_bias.items()):
        g = base[base["base_model"] == o].copy()
        g["base_model"] = name
        g["latency_ms"] = g["latency_ms"] * np.exp(bl)
        g["mean_P_W"] = g["mean_P_W"] * np.exp(bp)
        g["energy_mJ"] = g["latency_ms"] * g["mean_P_W"]
        g["config_key"] = [f"{name}|{i}" for i in range(len(g))]
        out.append(g)
    return pd.concat(out, ignore_index=True)


def test_family_of_and_table():
    assert mm.family_of("yolo11s") == "yolo" and mm.family_of("effb0") == "mobile" and mm.family_of("mbv3") == "mobile"
    assert mm.family_of("maxvitt") == "maxvit" and mm.family_of("swins") == "swin"
    assert mm.family_of("never_seen") == "never_seen"
    r8_holdout2 = {"resnet152", "wresnet101", "mnasnet13", "vgg19", "swinv2b", "vitl16", "yolo11n-seg"}                     # R8 Task 3 adds the holdout-2 labels
    fam = {k: v for k, v in mm.FAMILY.items() if k not in r8_holdout2}
    assert sum(f == "yolo" for f in fam.values()) == 10 and sum(f == "mobile" for f in fam.values()) == 14
    assert mm.family_of("regnety800") == "regnet" and mm.family_of("vitl32") == "vit"
    assert mm.family_of("densenet121") == "densenet121"     # lockbox 4 unseen family: its own
    assert mm.family_of("squeezenet10") == mm.family_of("squeezenet11") == "squeezenet"
    assert set(mm.FAMILY.values()) == {"yolo", "mobile", "resnet", "convnext", "vit", "swin", "maxvit", "regnet", "squeezenet",
                                    "vgg", "inception", "alexnet"}      # the last three: lockbox 6 unseen families (Phase 7 P7-1)


def test_family_offsets_are_shrunken_sums_of_per_model_means():
    train = pd.DataFrame({"base_model": ["resnet18"] * 4 + ["resnet34"] * 1 + ["vitb16"] * 2 + ["solo"] * 2})
    y, yhat = np.ones(len(train)), np.exp(-np.array([.1, .1, .1, .1, .3, .2, .2, .5, .5]))   # log y - log yhat = those values
    b = mm.family_offsets(train, y, yhat, lam=1.0)
    assert b["resnet"] == pytest.approx((0.1 + 0.3) / (2 + 1.0))      # each model once, whatever its rows (4 vs 1)
    assert b["vit"] == pytest.approx(0.2 / 2.0) and b["solo"] == pytest.approx(0.5 / 2.0)
    assert mm.family_offsets(train, y, yhat, lam=0.0)["resnet"] == pytest.approx(0.2)
    assert mm.family_offsets(train, y, yhat, lam=1e9)["resnet"] == pytest.approx(0.0, abs=1e-8)


def test_m5_equals_m4_without_offsets_and_with_zero_residuals():
    df = m4_frame(n_models=4)
    df["base_model"] = df["base_model"].map(dict(zip(sorted(set(df["base_model"])), ["resnet18", "resnet34", "vitb16", "swint"])))
    for t, p in (("latency_ms", {"beta": 0.75, "lam": 1.0}), ("mean_P_W", {"alpha": 1e-6, "lam": 1.0})):
        m5 = mm.M5Pooled().fit(df, t, p).predict(df)
        m4 = mm.M4Physics().fit(df, t, {k: v for k, v in p.items() if k != "lam"}).predict(df)
        np.testing.assert_allclose(m5, m4, rtol=1e-3)   # M4 is (near) exact here: offsets ~ 0


def test_m5_sibling_gets_shrunken_offset_and_family_without_sibling_gets_plain_m4():
    # resnet18 / resnet34 / resnet50 biased +20 % latency, vit models none; resnet50 is held out
    bias = {"resnet18": (0.2, 0.0), "resnet34": (0.2, 0.0), "vitb16": (0.0, 0.0), "vitb32": (0.0, 0.0),
            "resnet50": (0.2, 0.0), "convnextt": (0.2, 0.0)}
    df = _biased(bias)
    held = df[df["base_model"].isin(["resnet50", "convnextt"])]
    train = df[~df["base_model"].isin(["resnet50", "convnextt"])]
    m4 = mm.M4Physics().fit(train, "latency_ms", {"beta": 0.75})
    rho = {m: float(np.mean(np.log(g["latency_ms"]) - np.log(m4.predict(g)))) for m, g in train.groupby("base_model")}
    b_res = (rho["resnet18"] + rho["resnet34"]) / (2 + 1.0)
    m5 = mm.M5Pooled().fit(train, "latency_ms", {"beta": 0.75, "lam": 1.0})
    assert m5.lat_offset_["resnet"] == pytest.approx(b_res) and "convnext" not in m5.lat_offset_
    p5, p4 = m5.predict(held), m4.predict(held)
    is_res = (held["base_model"] == "resnet50").to_numpy()
    np.testing.assert_allclose(p5[is_res], p4[is_res] * np.exp(b_res))          # sibling offset applied
    np.testing.assert_allclose(p5[~is_res], p4[~is_res])                        # no training sibling: plain M4Physics
    assert 0 < b_res < (rho["resnet18"] + rho["resnet34"]) / 2                   # shrunken towards 0, same sign as the bias
    # the offset moves the prediction towards the truth for the sibling
    y = held["latency_ms"].to_numpy()
    assert abs(np.log(p5[is_res] / y[is_res])).mean() < abs(np.log(p4[is_res] / y[is_res])).mean()


def test_m5_lambda_shrinks_and_power_has_its_own_offsets():
    bias = {"resnet18": (0.0, 0.3), "resnet34": (0.0, 0.3), "vitb16": (0.0, 0.0), "vitb32": (0.0, 0.0)}
    df = _biased(bias)
    offs = [mm.M5Pooled().fit(df, "mean_P_W", {"alpha": 1e-6, "lam": lam}).pwr_offset_["resnet"] for lam in (0.0, 1.0, 4.0, 1e9)]
    assert offs[0] > offs[1] > offs[2] > offs[3] and offs[3] == pytest.approx(0.0, abs=1e-6)
    m4 = mm.M4Physics().fit(df, "mean_P_W", {"alpha": 1e-6})
    rho = [float(np.mean(np.log(g["mean_P_W"]) - np.log(m4.predict(g)))) for _, g in df[df["base_model"].str.startswith("resnet")].groupby("base_model")]
    assert offs[0] == pytest.approx(np.mean(rho)) and offs[0] > 0     # lam = 0: the mean residual of the family
    m = mm.M5Pooled().fit(df, "energy_mJ", {"latency": {"beta": 0.75, "lam": 1.0}, "power": {"alpha": 1e-6, "lam": 0.0}})
    assert abs(m.lat_offset_["resnet"]) < 0.01 and m.pwr_offset_["resnet"] == pytest.approx(offs[0])   # separate lam, separate offsets
    np.testing.assert_allclose(m.predict(df), m.predict_latency(df) * m.predict_power(df))


def test_m5_is_deterministic_and_registered():
    df = _biased({"resnet18": (0.1, 0.1), "resnet34": (0.1, 0.1), "vitb16": (0, 0)})
    a = mm.M5Pooled().fit(df, "energy_mJ", {}).predict(df)
    b = mm.M5Pooled().fit(df, "energy_mJ", {}).predict(df)
    np.testing.assert_array_equal(a, b)
    assert mm.CANDIDATES["M5Pooled"] is mm.M5Pooled
    assert [(g["beta"], g["lam"]) for g in mm.GRIDS["M5Pooled"]["latency_ms"]] == list(
        itertools.product((0.5, 0.75, 1.0), (0.5, 1.0, 2.0, 4.0)))
    assert [(g["alpha"], g["lam"]) for g in mm.GRIDS["M5Pooled"]["mean_P_W"]] == list(
        itertools.product((0.01, 0.1, 1.0, 10.0, 100.0), (0.5, 1.0, 2.0, 4.0)))
    with pytest.raises(ValueError):
        mm.grid_for(mm.GRIDS, "M5Pooled", "energy_mJ")
    with pytest.raises(ValueError):
        mm.M5Pooled().fit(df, "latency_ms", {"lam": -1.0})


# ---- M6OpSum (R7 Task 8b): latency as a sum of per-op costs ---------------------------------------
import opdata  # noqa: E402

TRUE = {"conv_kxk": (2.0e-9, 3.0e-10, 4.0e-4), "act": (0.0, 5.0e-10, 1.0e-4)}   # (a flops, b bytes, c calls), per ms at 1 GHz
DISPATCH = 2.0e-4                                                               # ms per call at 1 GHz


def _op_rows(i):
    """Op rows of synthetic model i: shapes of (flops, bytes, calls) differ across ops and models so the NNLS is identified."""
    rows = []
    for j in range(6):
        cls = "conv_kxk" if j % 2 == 0 else "act"
        rows.append({"name": f"aten::{cls}{j}", "input_shapes": "", "op_class": cls, "calls": float(1 + (i + j) % 5),
                     "flops": 0.0 if cls == "act" else 1e8 * (1 + j * 1.7 + i * 0.9) ** 1.3,
                     "bytes": 1e6 * (1 + (j * 3 + i * 7) % 11), "flops_": 0})
    return pd.DataFrame(rows).drop(columns="flops_")


def _op_time(r, ghz, threads, beta):
    a, b, c = TRUE[r["op_class"]]
    return (a * r["flops"] / threads ** beta + b * r["bytes"] + c * r["calls"]) / ghz


def synth_profiles(models=("m0", "m1", "m2"), beta=1.0, clocks=(1500, 2400), threads=4):
    frames = []
    for i, m in enumerate(models):
        ops = _op_rows(opdata_index(m))
        for mhz in clocks:
            g = mhz / 1000.0
            f = ops.copy()
            f["time_ms"] = [_op_time(r, g, threads, beta) for _, r in f.iterrows()]
            tc = float(f["calls"].sum())
            f = pd.concat([f, pd.DataFrame([{"name": "dispatch", "input_shapes": "", "op_class": "dispatch", "calls": 0.0,
                                             "flops": 0.0, "bytes": 0.0, "time_ms": DISPATCH * tc / g}])], ignore_index=True)
            f["profile_id"] = f"{m}_{mhz}"
            f["base_model"], f["imgsz"], f["clock_mhz"], f["threads"], f["quant"] = m, 224, mhz, threads, "fp32"
            f["total_calls"] = tc
            f["latency_ms"] = f["time_ms"].sum()
            frames.append(f)
    return pd.concat(frames, ignore_index=True)


def opdata_index(m):
    return int(m.lstrip("m"))


class FakeStore:
    """The OpGraphStore interface over {(base_model, imgsz, quant): op rows}."""

    def __init__(self, graphs):
        self.graphs = graphs

    def has(self, m, s, q="fp32"):
        return (m, int(s), q) in self.graphs

    def get(self, m, s, q="fp32"):
        return self.graphs[(m, int(s), q)].copy()


def true_latency(i, ghz, threads, beta):
    ops = _op_rows(i)
    return sum(_op_time(r, ghz, threads, beta) for _, r in ops.iterrows()) + DISPATCH * ops["calls"].sum() / ghz


def test_m6_nnls_recovers_known_costs_and_predicts_an_unseen_graph():
    train = synth_profiles(("m0", "m1", "m2"))
    m = mm.M6OpSum().fit(train, "latency_ms", {"beta": 1.0})
    for cls, (a, b, c) in TRUE.items():
        np.testing.assert_allclose(m.coef_[cls], [a, b, c], rtol=1e-6, atol=1e-12)
    assert m.dispatch_coef_ == pytest.approx(DISPATCH, rel=1e-6)
    store = FakeStore({("m7", 224, "fp32"): _op_rows(7)})
    test = pd.DataFrame({"base_model": ["m7", "m7", "m7", "nogr"], "imgsz": [224] * 4, "threads": [4, 4, 4, 4],
                         "cpu_ghz": [1.5, 2.4, 2.0, 2.4]})
    p = mm.M6OpSum(store).fit(train, "latency_ms", {"beta": 1.0}).predict(test)
    np.testing.assert_allclose(p[:3], [true_latency(7, g, 4, 1.0) for g in (1.5, 2.4, 2.0)], rtol=1e-6)
    assert np.isnan(p[3])                                   # no op graph for that (model, imgsz): NaN, not a guess


def test_m6_threads_enter_flops_term_as_threads_to_minus_beta():
    train = synth_profiles(("m0", "m1", "m2"), beta=0.5, threads=1)           # fitted at one thread, so beta is exact at threads 1
    store = FakeStore({("m7", 224, "fp32"): _op_rows(7)})
    test = pd.DataFrame({"base_model": ["m7"], "imgsz": [224], "threads": [4], "cpu_ghz": [2.4]})
    p = mm.M6OpSum(store).fit(train, "latency_ms", {"beta": 0.5}).predict(test)
    assert p[0] == pytest.approx(true_latency(7, 2.4, 4, 0.5), rel=1e-6)
    q = mm.M6OpSum(store).fit(train, "latency_ms", {"beta": 1.0}).predict(test)
    assert q[0] < p[0]                                                          # a larger beta speeds up more threads


def test_m6_quant_selects_the_graph_and_unknown_quant_is_nan():
    store = FakeStore({("m7", 224, "fp32"): _op_rows(7)})
    test = pd.DataFrame({"base_model": ["m7", "m7"], "imgsz": [224, 224], "threads": [4, 4], "cpu_ghz": [2.4, 2.4],
                         "quant": ["fp32", "int8-static"]})
    p = mm.M6OpSum(store).fit(synth_profiles(), "latency_ms", {}).predict(test)
    assert np.isfinite(p[0]) and np.isnan(p[1])


def test_m6_contract_latency_only_fit_first_store_needed_no_mutation():
    train = synth_profiles()
    before = train.copy(deep=True)
    test = pd.DataFrame({"base_model": ["m7"], "imgsz": [224], "threads": [4], "cpu_ghz": [2.4]})
    with pytest.raises(ValueError):
        mm.M6OpSum(FakeStore({})).predict(test)                                  # before fit
    for target in ("energy_mJ", "mean_P_W"):
        with pytest.raises(ValueError):
            mm.M6OpSum(FakeStore({})).fit(train, target, {})
    m = mm.M6OpSum().fit(train, "latency_ms", {})
    assert m.fit(train, "latency_ms", {}) is m
    pd.testing.assert_frame_equal(train, before)
    with pytest.raises(ValueError):
        m.predict(test)                                                          # no op-graph store injected
    with pytest.raises(ValueError):
        mm.M6OpSum().fit(train.iloc[0:0], "latency_ms", {})


def test_m6_registered_without_joining_any_selection():
    import mode_a
    assert mm.CANDIDATES["M6OpSum"] is mm.M6OpSum and set(mm.CANDIDATES) == set(mm.GRIDS)
    assert [g["beta"] for g in mm.GRIDS["M6OpSum"]["latency_ms"]] == [0.5, 0.75, 1.0]
    for names in mode_a.CANDIDATES_BY_TARGET.values():
        assert "M6OpSum" not in names                                            # AUTO / AUTO_R6 selections are untouched
    with pytest.raises(ValueError):
        mm.grid_for(mm.GRIDS, "M6OpSum", "energy_mJ")


def test_m6_reports_op_classes_without_a_fitted_coefficient():
    """Fix 1: a class absent from training still costs 0 (numeric prediction), but is reported per row and by a helper."""
    odd = pd.concat([_op_rows(7), pd.DataFrame([{"name": "aten::weird", "input_shapes": "", "op_class": "other", "calls": 5.0,
                                                 "flops": 1e9, "bytes": 1e6}]),
                     pd.DataFrame([{"name": "aten::z", "input_shapes": "", "op_class": "pool", "calls": 0.0, "flops": 0.0,
                                    "bytes": 0.0}])], ignore_index=True)     # an all-zero row of an unseen class is no use
    store = FakeStore({("m7", 224, "fp32"): _op_rows(7), ("m8", 224, "fp32"): odd})
    m = mm.M6OpSum(store).fit(synth_profiles(), "latency_ms", {})
    assert m.unseen_classes(odd) == ["other"] and m.unseen_classes(_op_rows(7)) == []
    test = pd.DataFrame({"base_model": ["m7", "m8", "nogr"], "imgsz": [224] * 3, "threads": [4] * 3, "cpu_ghz": [2.4] * 3})
    p = m.predict(test)
    assert m.unseen_classes_ == [[], ["other"], []] and np.isfinite(p[:2]).all() and np.isnan(p[2])
    assert p[1] - p[0] == pytest.approx(m.dispatch_coef_ * 5.0 / 2.4)    # the unseen class itself adds 0 (only its calls' dispatch)


def test_m6_warns_once_about_training_rows_with_a_non_finite_clock():
    tr = synth_profiles()
    tr.loc[tr.index[:3], "clock_mhz"] = np.nan
    with pytest.warns(UserWarning, match="3 training rows"):
        m = mm.M6OpSum().fit(tr, "latency_ms", {})
    assert m.n_dropped_ == 3
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mm.M6OpSum().fit(synth_profiles(), "latency_ms", {})             # a clean frame does not warn


# ---- M6OpSum options (R7 Task 8c): weight, clock_free, refine, ai_split, roofline, out_term ---------------------------------
def _frames(graphs, clocks, time_fn, disp_fn=lambda calls, g: 0.0, threads=4):
    """Profile frames (the load_profiles columns M6OpSum reads) of synthetic op graphs {model: rows}: time_fn(ops, ghz, threads)
    -> per-op times, disp_fn(total_calls, ghz) -> the dispatch row's time."""
    frames = []
    for m, ops in graphs.items():
        for mhz in clocks:
            g = mhz / 1000.0
            f = ops.copy()
            f["time_ms"] = np.asarray(time_fn(f, g, threads), float)
            tc = float(f["calls"].sum())
            f = pd.concat([f, pd.DataFrame([{"name": "dispatch", "input_shapes": "", "op_class": "dispatch", "calls": 0.0,
                                             "flops": 0.0, "bytes": 0.0, "time_ms": disp_fn(tc, g)}])], ignore_index=True)
            f["profile_id"], f["base_model"], f["imgsz"], f["clock_mhz"], f["threads"], f["quant"] = f"{m}_{mhz}", m, 224, mhz, threads, "fp32"
            f["total_calls"], f["latency_ms"] = tc, f["time_ms"].sum()
            frames.append(f)
    return pd.concat(frames, ignore_index=True)


def _cfg(model, ghz, threads=4):
    return pd.DataFrame({"base_model": [model], "imgsz": [224], "threads": [threads], "cpu_ghz": [ghz]})


def test_m6_model_weighting_is_relative_and_gives_every_model_the_same_weight():
    """weight "model": each row (ops and dispatch) weighs 1 / (latency of its profile x sqrt(profiles of its model)), so a big
    model no longer sets every coefficient; the NNLS then has the weighted closed form on a one-column class."""
    act = lambda b: pd.DataFrame([{"name": "aten::relu", "input_shapes": "", "op_class": "act", "calls": 0.0, "flops": 0.0,  # noqa: E731
                                   "bytes": b}])
    per_byte = {"m0": 2e-6, "m1": 1e-6}                                      # conflicting costs: the fit must compromise
    tr = pd.concat([_frames({m: act(b)}, (1000, 2000), lambda o, g, T, m=m: o["bytes"] * per_byte[m] / g)
                    for m, b in (("m0", 1e6), ("m1", 1e3))], ignore_index=True)
    w = mm.M6OpSum.row_weights(tr)
    n_prof = tr.groupby("base_model")["profile_id"].transform("nunique")
    np.testing.assert_allclose(w, 1.0 / (tr["latency_ms"] * np.sqrt(n_prof)))
    ops = tr[tr["op_class"] == "act"]
    x, y, wo = ops["bytes"] / (ops["clock_mhz"] / 1000), ops["time_ms"], w[ops.index]
    m = mm.M6OpSum().fit(tr, "latency_ms", {"weight": "model"})
    assert m.coef_["act"][1] == pytest.approx(float((wo**2 * x * y).sum() / (wo**2 * x * x).sum()), rel=1e-9)
    u = mm.M6OpSum().fit(tr, "latency_ms", {})
    assert u.coef_["act"][1] == pytest.approx(float((x * y).sum() / (x * x).sum()), rel=1e-9)
    assert u.coef_["act"][1] == pytest.approx(2e-6, rel=1e-3)                # unweighted: the big model's cost
    # relative errors, each model once: min (c/2e-6 - 1)^2 + (c/1e-6 - 1)^2 -> c = (1/2e-6 + 1/1e-6) / (1/2e-6^2 + 1/1e-6^2)
    assert m.coef_["act"][1] == pytest.approx(1.2e-6, rel=1e-6)
    with pytest.raises(ValueError):
        mm.M6OpSum().fit(tr, "latency_ms", {"weight": "rows"})
    with pytest.raises(ValueError):
        mm.M6OpSum().fit(tr, "latency_ms", {"wieght": "model"})              # an unknown option is an error, not a no-op


TRUE_FREE = {"conv_kxk": (1.0e-9, 1.0e-10, 1.0e-4), "act": (0.0, 2.0e-10, 5.0e-5)}   # clock-free part, ms per unit
DISPATCH_FREE = 1.0e-4


def _clock_time(o, g, T, beta=1.0):
    t = []
    for _, r in o.iterrows():
        a, b, c = TRUE[r["op_class"]]
        a0, b0, c0 = TRUE_FREE[r["op_class"]]
        t.append((a * r["flops"] / T ** beta + b * r["bytes"] + c * r["calls"]) / g
                 + a0 * r["flops"] / T ** beta + b0 * r["bytes"] + c0 * r["calls"])
    return t


def test_m6_clock_free_twins_fit_a_latency_that_does_not_scale_as_one_over_ghz():
    graphs = {f"m{i}": _op_rows(i) for i in range(4)}
    disp = lambda calls, g: DISPATCH * calls / g + DISPATCH_FREE * calls   # noqa: E731
    tr = _frames(graphs, (1500, 2000, 2400), _clock_time, disp)
    store = FakeStore({("m7", 224, "fp32"): _op_rows(7)})
    m7 = _op_rows(7)
    truth = lambda g: float(np.sum(_clock_time(m7, g, 4))) + disp(m7["calls"].sum(), g)   # noqa: E731
    m = mm.M6OpSum(store).fit(tr, "latency_ms", {"clock_free": True})
    for g in (1.2, 1.8, 2.4):
        assert m.predict(_cfg("m7", g))[0] == pytest.approx(truth(g), rel=1e-6)
    assert m.dispatch_coef_ == pytest.approx(DISPATCH, rel=1e-6) and m.dispatch_coef_free_ == pytest.approx(DISPATCH_FREE, rel=1e-6)
    assert len(m.coef_["conv_kxk"]) == 6                                       # three 1/GHz columns and their clock-free twins
    base = mm.M6OpSum(store).fit(tr, "latency_ms", {})
    assert abs(base.predict(_cfg("m7", 1.2))[0] / truth(1.2) - 1) > 0.02       # all-1/GHz cannot fit it


def _refine_graph(i):
    """Ops of every refined class with sizes that vary by model i (shapes do not matter, the name decides)."""
    r = [("aten::silu_", "act", 2 + i % 3, 0.0, 4e5 * (1 + i)), ("aten::view", "memory", 10 + i, 0.0, 3e5 * (2 + i % 2)),
         ("aten::cat", "memory", 3 + i % 2, 0.0, 0.0), ("aten::contiguous", "memory", 2.0, 0.0, 2e5 * (1 + (i * 3) % 4)),
         ("aten::max_pool2d", "pool", 1.0 + i % 2, 0.0, 5e5 * (1 + i)), ("aten::adaptive_avg_pool2d", "pool", 4.0 + i, 0.0, 1e4 * (1 + i % 3)),
         ("aten::_native_multi_head_attention", "attention", 1.0, 3e8 * (1 + i), 2e6 * (1 + i % 2)),
         ("aten::linear", "matmul", 3.0, 1e8 * (2 + i % 3), 1e6 * (1 + i)), ("aten::einsum", "matmul", 2.0 + i % 2, 0.0, 0.0)]
    return pd.DataFrame([{"name": n, "input_shapes": "", "op_class": c, "calls": float(k), "flops": float(f), "bytes": float(b)}
                         for n, c, k, f, b in r])


REFINED_TRUE = {"act": (0, 1e-9, 0), "memory_view": (0, 0, 5e-3), "memory_cat": (0, 4e-9, 0), "memory_copy": (0, 3e-9, 1e-3),
                "pool_window": (0, 2e-9, 2e-2), "pool_global": (0, 1e-9, 1e-3), "matmul": (2e-8, 1e-9, 1e-3), "matmul_opaque": (0, 0, 0.5)}


def _refined_time(o, g, T):
    r = opdata.refine_ops(o)
    return [(REFINED_TRUE[c][0] * f / T + REFINED_TRUE[c][1] * b + REFINED_TRUE[c][2] * k) / g
            for c, f, b, k in zip(r["op_class"], r["flops"], r["bytes"], r["calls"])]


def test_m6_refine_fits_and_predicts_on_the_refined_classes():
    graphs = {f"m{i}": _refine_graph(i) for i in range(5)}
    tr = _frames(graphs, (1500, 2400), _refined_time)
    store = FakeStore({("m7", 224, "fp32"): _refine_graph(7), ("m8", 224, "fp32"): _refine_graph(8).iloc[:-1]})
    m = mm.M6OpSum(store).fit(tr, "latency_ms", {"refine": True})
    assert set(m.coef_) == set(REFINED_TRUE)                                  # no memory / pool / attention class is left
    for model in ("m7", "m8"):
        truth = float(np.sum(_refined_time(store.get(model, 224), 2.0, 4)))
        assert m.predict(_cfg(model, 2.0))[0] == pytest.approx(truth, rel=1e-6)
    base = mm.M6OpSum(store).fit(tr, "latency_ms", {})
    truth7 = float(np.sum(_refined_time(_refine_graph(7), 2.0, 4)))
    assert abs(base.predict(_cfg("m7", 2.0))[0] / truth7 - 1) > 1e-3        # the unrefined classes cannot reproduce it
    no_einsum = _frames({k: g.iloc[:-1] for k, g in graphs.items()}, (1500, 2400), _refined_time)
    m2 = mm.M6OpSum(store).fit(no_einsum, "latency_ms", {"refine": True})
    assert m2.unseen_classes(_refine_graph(7)) == ["matmul_opaque"]           # unseen_classes sees the refined classes
    m2.predict(_cfg("m7", 2.0))
    assert m2.unseen_classes_ == [["matmul_opaque"]]


def _mm_graph(i):
    """matmul ops on both sides of AI 32 (flops / bytes), sizes varying by model."""
    rows = []
    for j in range(4):
        b = 1e6 * (1 + (i + j) % 3)
        ai = (4.0, 16.0, 64.0, 256.0)[j] * (1 + 0.1 * i)
        rows.append({"name": "aten::linear", "input_shapes": "", "op_class": "matmul", "calls": 1.0 + j % 2, "flops": ai * b, "bytes": b})
    return pd.DataFrame(rows)


def test_m6_ai_split_gives_each_intensity_bin_its_own_coefficients():
    cost = {True: (5e-8, 1e-9, 0.0), False: (1e-8, 0.0, 1e-3)}                  # (a, b, c) for AI < 32 and AI >= 32
    tm = lambda o, g, T: [(cost[f / b < 32][0] * f / T + cost[f / b < 32][1] * b + cost[f / b < 32][2] * k) / g  # noqa: E731
                          for f, b, k in zip(o["flops"], o["bytes"], o["calls"])]
    tr = _frames({f"m{i}": _mm_graph(i) for i in range(4)}, (1500, 2400), tm)
    store = FakeStore({("m7", 224, "fp32"): _mm_graph(7)})
    m = mm.M6OpSum(store).fit(tr, "latency_ms", {"ai_split": 32.0})
    assert set(m.coef_) == {"matmul_lo", "matmul_hi"}
    np.testing.assert_allclose(m.coef_["matmul_lo"], cost[True], rtol=1e-6, atol=1e-12)
    np.testing.assert_allclose(m.coef_["matmul_hi"], cost[False], rtol=1e-6, atol=1e-12)
    assert m.predict(_cfg("m7", 2.0))[0] == pytest.approx(float(np.sum(tm(_mm_graph(7), 2.0, 4))), rel=1e-6)
    assert m.unseen_classes(_mm_graph(7)) == []
    with pytest.raises(ValueError):
        mm.M6OpSum().fit(tr, "latency_ms", {"ai_split": -1.0})


def _roof(f, b, g, T, beta=1.0):
    return np.maximum(f / (mm.M6OpSum.PEAK_FLOP_PER_CYCLE * 1e6 * g * T ** beta), b / (mm.M6OpSum.DRAM_BYTES_PER_S / 1e3))


def test_m6_roofline_column_is_evaluated_per_op_then_summed():
    k = 2.5
    tm = lambda o, g, T: k * _roof(o["flops"].to_numpy(float), o["bytes"].to_numpy(float), g, T)   # noqa: E731
    tr = _frames({f"m{i}": _mm_graph(i) for i in range(4)}, (1500, 2400), tm)
    m = mm.M6OpSum().fit(tr, "latency_ms", {"roofline": True})
    assert len(m.coef_["matmul"]) == 4 and m.coef_["matmul"][3] == pytest.approx(k, rel=1e-6)
    # one compute-bound and one memory-bound op: the sum of their roofline times, not the roofline of the summed features
    two = pd.DataFrame([{"name": "aten::linear", "input_shapes": "", "op_class": "matmul", "calls": 1.0, "flops": 1e10, "bytes": 1e3},
                        {"name": "aten::linear", "input_shapes": "", "op_class": "matmul", "calls": 1.0, "flops": 1e3, "bytes": 1e9}])
    m.store = FakeStore({("m9", 224, "fp32"): two})
    want = k * float(_roof(two["flops"].to_numpy(float), two["bytes"].to_numpy(float), 2.0, 4).sum())
    assert m.predict(_cfg("m9", 2.0))[0] == pytest.approx(want, rel=1e-6)
    assert want > k * float(_roof(two["flops"].sum(), two["bytes"].sum(), 2.0, 4)) * 1.5


def _conv_graph(i):
    """conv2d rows with real shapes, so gemm_k reads K = C_in x kh x kw from the weight."""
    rows = []
    for j, (cin, kk) in enumerate(((3, 3), (16, 1), (64, 3), (256, 1))):
        cout, hw = 16 * (1 + (i + j) % 4), 8 * (1 + (i + 2 * j) % 3)
        s = json.dumps([[1, cin, hw, hw], [cout, cin, kk, kk], [cout], [], [], [], []])
        flops = 2.0 * cout * hw * hw * cin * kk * kk
        rows.append({"name": "aten::conv2d", "input_shapes": s, "op_class": "conv_1x1" if kk == 1 else "conv_kxk", "calls": 1.0,
                     "flops": flops, "bytes": 4.0 * (cin * hw * hw + cout * cin * kk * kk)})
    return pd.DataFrame(rows)


def test_m6_out_term_charges_output_elements_flops_over_2k():
    a, e, e0 = 1e-8, 3e-5, 1e-5                                               # per flop, per output element (/GHz and clock-free)
    def tm(o, g, T):
        out = np.array([f / (2 * opdata.gemm_k(n, s)) for n, s, f in zip(o["name"], o["input_shapes"], o["flops"])])
        return a * o["flops"].to_numpy(float) / (g * T) + e * out / g + e0 * out
    tr = _frames({f"m{i}": _conv_graph(i) for i in range(5)}, (1500, 2000, 2400), tm)
    store = FakeStore({("m7", 224, "fp32"): _conv_graph(7)})
    m = mm.M6OpSum(store).fit(tr, "latency_ms", {"out_term": True, "clock_free": True})
    assert len(m.coef_["conv_kxk"]) == 8                                      # (flops, bytes, calls, out) x (1/GHz, clock-free)
    assert m.predict(_cfg("m7", 1.8))[0] == pytest.approx(float(tm(_conv_graph(7), 1.8, 4).sum()), rel=1e-6)
    only = mm.M6OpSum(store).fit(tr, "latency_ms", {"clock_free": True})
    assert abs(only.predict(_cfg("m7", 1.8))[0] / float(tm(_conv_graph(7), 1.8, 4).sum()) - 1) > 1e-3   # not exact without it


def test_m6_without_the_new_attributes_predicts_as_before():
    """A pickle of the Task 8b M6OpSum has none of the 8c attributes; predict must treat them as off."""
    store = FakeStore({("m7", 224, "fp32"): _op_rows(7)})
    m = mm.M6OpSum(store).fit(synth_profiles(), "latency_ms", {"beta": 1.0})
    want = m.predict(_cfg("m7", 2.0))
    for a in ("weight_", "clock_free_", "refine_", "ai_split_", "roofline_", "out_term_", "dispatch_coef_free_"):
        assert hasattr(m, a)
        delattr(m, a)
    np.testing.assert_allclose(m.predict(_cfg("m7", 2.0)), want, rtol=1e-12)
    assert m.unseen_classes(_op_rows(7)) == []


def test_m6_a_failed_refit_leaves_the_model_unfitted():
    m = mm.M6OpSum(FakeStore({("m7", 224, "fp32"): _op_rows(7)})).fit(synth_profiles(), "latency_ms", {})
    with pytest.raises(ValueError):
        m.fit(synth_profiles().iloc[0:0], "latency_ms", {"refine": True})
    with pytest.raises(ValueError):
        m.predict(_cfg("m7", 2.0))                                              # not new options over the old coefficients


def test_m6_predict_prepares_each_graph_once(monkeypatch):
    """Fix round 1: predict prepares a graph once per (model, imgsz, quant) and unseen_classes reuses that prepared frame."""
    tr = _frames({f"m{i}": _refine_graph(i) for i in range(3)}, (1500, 2400), _refined_time)
    m = mm.M6OpSum(FakeStore({("m7", 224, "fp32"): _refine_graph(7)})).fit(tr, "latency_ms", {"refine": True, "out_term": True})
    calls = []
    real = mm.M6OpSum._prepare
    monkeypatch.setattr(mm.M6OpSum, "_prepare", lambda self, ops: calls.append(len(ops)) or real(self, ops))
    p = m.predict(pd.concat([_cfg("m7", g) for g in (1.5, 2.0, 2.4)], ignore_index=True))
    assert calls == [len(_refine_graph(7))] and np.isfinite(p).all()
    assert m.unseen_classes_ == [[], [], []]
