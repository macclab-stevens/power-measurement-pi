"""R6 (r6.py): Mode A table with lockbox 4 as training data, mission cells never rows; AUTO_R6 (size-extrapolation guard)."""
import pickle

import numpy as np
import pandas as pd
import pytest

import data
import mode_a
import mode_a_models as mm
import r5
import r6
from test_mode_a import MODELS, SMALL_GRIDS, lomo, make_dataset

PRED_COLS = ["y_pred", "lo90", "hi90", "lo90_cf", "hi90_cf"]


def test_sources_and_holdouts_cover_the_r6_sources():
    assert data.SOURCES[10:14] == ("v6", "lockbox5", "mission2", "v7")
    assert {"lockbox5", "mission2"} <= set(data.HOLDOUT_SOURCES) and "v6" not in data.HOLDOUT_SOURCES
    assert set(r6.HOLDOUTS) == {"lockbox", "lockbox5", "mission2"} and "lockbox4" in r6.TRAIN_SOURCES
    assert r6.TRAIN_SOURCES == r5.TRAIN_SOURCES + ("lockbox4",)
    assert r6.MODELS == r5.MODELS + r6.LOCKBOX4_MODELS and r6.STATIC_DIRS[-1] == "lockbox4_static"
    assert r6.QC_EXTRA[-1] == "lockbox4"


def test_deploy_cells_filter_on_a_synthetic_catalogue():
    srcs = [("v3", "off"), ("lockbox4", "off"), ("lockbox4", "on"), ("lockbox", "off"), ("lockbox5", "off"),
            ("mission", "off"), ("v6", "off"), ("mission2", "off"), ("v5", "off")]
    rows = []
    for i, (src, hooks) in enumerate(srcs):
        rows.append({"cell_id": f"c{i}", "source": src, "task": "image", "base_model": "resnet50", "serve_fps": None,
                     "soak_minutes": None, "concurrent_mode": None, "governor": "pinned", "fan_mode": "full",
                     "layer_hooks": hooks})
    for src in ("mission", "v6", "mission2"):   # a mission cell: image task, hooks off, but its model_key is not a model
        rows.append({**rows[0], "cell_id": f"m_{src}", "source": src, "base_model": "mission_P1"})
    out = r6.deploy_cells(pd.DataFrame(rows))
    assert list(out["cell_id"]) == ["c0", "c1", "c8"]


def test_deploy_cells_real_catalogue(real_data):
    d = r6.deploy_cells(data.catalogue())
    lb4 = d[d["source"] == "lockbox4"]
    assert len(lb4) == 18 and set(lb4["base_model"]) == set(r6.LOCKBOX4_MODELS)
    assert (lb4["layer_hooks"].astype(str) == "off").all()
    assert not set(d["source"]) & {"lockbox", "lockbox5", "mission", "mission2", "v6"}
    assert (d["layer_hooks"].astype(str) == "off").all() and set(d["source"]) <= set(r6.TRAIN_SOURCES)


def test_build_table_real_data(real_data):
    t, _ = r6.build_table()
    assert set(r6.LOCKBOX4_MODELS) <= set(t["base_model"])
    assert t["base_model"].nunique() == 35 and len(t) == 104 and int(t["n_cells"].sum()) == 239   # R5 (98 / 221) + lockbox 4 (6 / 18)
    assert not t["base_model"].str.startswith("mission").any()


# ---- AUTO_R6 in the runner --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def run():
    t, desc = make_dataset(MODELS)
    t.loc[t["base_model"] == "m5", ["macs", "log_macs"]] = [t.loc[t["base_model"] == "m5", "macs"].max() * 1e3,
                                                             np.log(t["macs"].max() * 1e3)]   # far above every other model
    return t, desc, mode_a.run_split(t, lomo(t), "energy_mJ", 7, desc, grids=SMALL_GRIDS)


def _by(res, cand):
    return res[res["candidate"] == cand].sort_values(["fold", "config_key"]).reset_index(drop=True)


def test_auto_r6_takes_m4physics_outside_the_training_macs_range_and_auto_inside(run):
    t, _, res = run
    assert mode_a.OUT_COLS[-1] == "extrapolated" and list(res.columns) == mode_a.OUT_COLS
    a, p, g = _by(res, "AUTO"), _by(res, "M4Physics"), _by(res, "AUTO_R6")
    assert len(a) == len(p) == len(g) == len(t)
    macs = t.set_index("config_key")["macs"]
    ex = []
    for fold, rows in g.groupby("fold"):
        lo, hi = t.loc[t["base_model"] != fold, "macs"].agg(["min", "max"])
        m = macs.loc[rows["config_key"]].to_numpy()
        expect = (m < lo) | (m > hi)
        np.testing.assert_array_equal(rows["extrapolated"].to_numpy(), expect)
        ex.append(expect.any())
        for col in PRED_COLS:
            for sel, ref in ((expect, p), (~expect, a)):
                want = ref[ref["fold"] == fold][col].to_numpy()[sel]
                np.testing.assert_array_equal(rows[col].to_numpy()[sel], want)
    # the alien model (m5) is extrapolated, and inside models exist too
    m5 = g[g["fold"] == "m5"]
    assert m5["extrapolated"].all()
    pd.testing.assert_frame_equal(m5[PRED_COLS], p[p["fold"] == "m5"][PRED_COLS], check_exact=True)
    inside = g[~g["extrapolated"]]
    assert len(inside) > 0 and any(ex) and not all(ex)
    pd.testing.assert_frame_equal(inside[PRED_COLS], a.loc[inside.index, PRED_COLS], check_exact=True)
    assert (inside["params"] == a.loc[inside.index, "params"]).all()


def test_extrapolated_is_the_same_on_every_candidate_and_flagged_is_unchanged(run):
    _, _, res = run
    key = res.groupby(["fold", "config_key"])["extrapolated"].nunique()
    assert (key == 1).all()
    a, g = _by(res, "AUTO"), _by(res, "AUTO_R6")
    for col in ("flagged", "novelty", "threshold"):
        np.testing.assert_array_equal(a[col].to_numpy(), g[col].to_numpy())
    r4 = _by(res, "AUTO_R4")   # AUTO_R4 untouched by the guard: still its own selection
    assert "AUTO_R6" in set(res["candidate"]) and r4["extrapolated"].dtype == bool


# ---- ExtrapolationGuard ------------------------------------------------------------------------------
class _Const:
    def __init__(self, v):
        self.v = v

    def predict(self, test):
        return np.full(len(test), self.v)


def test_guard_picks_per_row_and_treats_nan_as_outside():
    g = mm.ExtrapolationGuard(_Const(1.0), _Const(2.0), 10.0, 20.0)
    f = pd.DataFrame({"macs": [5.0, 10.0, 15.0, 20.0, 21.0, np.nan]})
    np.testing.assert_array_equal(g.predict(f), [2.0, 1.0, 1.0, 1.0, 2.0, 2.0])
    np.testing.assert_array_equal(g.extrapolated(f), [True, False, False, False, True, True])
    assert g.predict(f.iloc[:0]).shape == (0,)


def test_guard_pickles_and_unpickles_with_fitted_models():
    t, _ = make_dataset(MODELS[:3])
    inner = mm.M1Ridge().fit(t, "energy_mJ", {"alpha": 1.0})
    phys = mm.M4Physics().fit(t, "energy_mJ", mm.GRIDS["M4Physics"][0] if isinstance(mm.GRIDS["M4Physics"], list) else {})
    g = mm.ExtrapolationGuard(inner, phys, t["macs"].min(), t["macs"].max())
    h = pickle.loads(pickle.dumps(g))
    big = t.copy()
    big.loc[big.index[:5], "macs"] *= 1e4
    np.testing.assert_allclose(h.predict(big), g.predict(big))
    np.testing.assert_allclose(g.predict(big)[:5], phys.predict(big)[:5])
    np.testing.assert_allclose(g.predict(big)[5:], inner.predict(big)[5:])
    assert (h.macs_lo, h.macs_hi) == (g.macs_lo, g.macs_hi)


@pytest.mark.parametrize("target", mm.TARGETS)
def test_fit_candidates_has_an_auto_r6_entry_only_with_r4(target):
    t, desc = make_dataset(MODELS[:4])
    plain = mode_a.fit_candidates(t, target, 7, desc, "new-model", grids=SMALL_GRIDS)
    assert "AUTO_R6" not in plain
    out = mode_a.fit_candidates(t, target, 7, desc, "new-model", grids=SMALL_GRIDS, r4=True)
    e, a, p = out["AUTO_R6"], out["AUTO"], out["M4Physics"]
    assert isinstance(e["model"], mm.ExtrapolationGuard) and e["chosen"] == a["chosen"]
    assert e["qcf"] == a["qcf"] and e["qcf_physics"] == p["qcf"]
    assert e["macs_range"] == (t["macs"].min(), t["macs"].max())
    assert e["model"].inner is a["model"] and e["model"].physics is p["model"]
    big = t.iloc[:6].copy()
    big["macs"] = t["macs"].max() * 10
    big.iloc[3:, big.columns.get_loc("macs")] = t["macs"].median()
    ex = e["model"].extrapolated(big)
    assert ex[:3].all() and not ex[3:].any()
    # inside the range, the guard is AUTO exactly
    np.testing.assert_array_equal(e["model"].predict(t), a["model"].predict(t))
    pickle.loads(pickle.dumps(e["model"]))
