import matrix_v6 as m6


def test_counts_ids_and_flags():
    train, hold = m6.cells("train"), m6.cells("holdout")
    assert len(train) == 6 and {r["cpu_mhz"] for r in train} == {1500, 2000, 2400}
    assert sum(r["family"] == "lockbox5" for r in hold) == 18 and sum(r["family"] == "mission2" for r in hold) == 9
    ids = [r["cell_id"] for r in train + hold]
    assert len(ids) == len(set(ids))
    for r in train + hold:
        a = r["args"]
        assert a[a.index("--layer-hooks") + 1] == "off" and a[a.index("--cpu-mhz") + 1] == str(r["cpu_mhz"])
        if r["family"] in ("v6", "mission2"):
            assert "--mission" in a and "--serve" not in a and r["timeout_s"] >= m6.TIMEOUT_FLOOR_S


def test_lockbox5_models_are_new():
    import matrix_v3 as m3, matrix_v4 as m4, matrix_v5 as m5
    keys = {m4.model_key(c.model) for c in m6.LOCKBOX5}
    trained = set(m3.SHORT.values()) | {m4.model_key(c.model) for c in m4.DEPLOY + m4.LOCKBOX3 + m5.TRAIN + m5.LOCKBOX4}
    assert keys == {"yolov8l", "mnasnet05", "squeezenet10", "resnext50", "effv2s", "swinv2t"} and not keys & trained


def test_profiles_validate_and_q3_clock():
    for n in ("T1", "Q1", "Q2", "Q3"):
        assert m6._items(n)
    q3 = [r for r in m6.cells("holdout") if r["cell_id"].startswith("mission2_Q3")]
    assert {r["cpu_mhz"] for r in q3} == {2000}
