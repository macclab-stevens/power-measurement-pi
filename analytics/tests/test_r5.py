"""R5 (r5.py): Mode A table with lockbox 3 as training data; the new data sources."""
import pandas as pd

import data
import r4
import r5


def test_sources_and_holdouts_cover_the_r5_sources():
    assert {"v5", "lockbox4", "mission"} <= set(data.SOURCES)
    assert {"lockbox", "lockbox2", "lockbox3", "lockbox4", "mission", "lockbox5", "mission2", "lockbox6", "mission3",
            "lmhold"} == set(data.HOLDOUT_SOURCES[:10])
    assert set(r5.HOLDOUTS) == {"lockbox", "lockbox4", "mission"} and "lockbox3" in r5.TRAIN_SOURCES
    assert r5.MODELS == r4.MODELS + r5.LOCKBOX3_MODELS + r5.V5_MODELS


def test_deploy_cells_filter_on_a_synthetic_catalogue():
    rows = []
    for i, (src, hooks) in enumerate([("v3", "off"), ("lockbox3", "off"), ("lockbox3", "on"), ("lockbox", "off"),
                                      ("lockbox4", "off"), ("mission", "off"), ("v5", "off")]):
        rows.append({"cell_id": f"c{i}", "source": src, "task": "image", "base_model": "resnet50", "serve_fps": None,
                     "soak_minutes": None, "concurrent_mode": None, "governor": "pinned", "fan_mode": "full",
                     "layer_hooks": hooks})
    out = r5.deploy_cells(pd.DataFrame(rows))
    assert list(out["cell_id"]) == ["c0", "c1", "c6"]


def test_deploy_cells_real_catalogue(real_data):
    cat = data.catalogue()
    d = r5.deploy_cells(cat)
    lb3 = d[d["source"] == "lockbox3"]
    assert len(lb3) == 18 and set(lb3["base_model"]) == set(r5.LOCKBOX3_MODELS)
    assert not set(d["source"]) & {"lockbox", "lockbox4", "mission"}
    assert (d["layer_hooks"].astype(str) == "off").all()
    assert set(d["source"]) <= set(r5.TRAIN_SOURCES)


def test_build_table_real_data(real_data):
    t, _ = r5.build_table()
    assert set(r5.LOCKBOX3_MODELS) <= set(t["base_model"])
    assert t["base_model"].nunique() == len(r4.MODELS) + len(r5.LOCKBOX3_MODELS) + len(r5.V5_MODELS) == 29
    assert len(t) == 98 and int(t["n_cells"].sum()) == 221   # R4 (83 / 185) + lockbox 3 (6 / 18) + v5 train (9 / 18)
