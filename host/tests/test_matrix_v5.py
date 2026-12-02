"""v5 cell plan: counts, unique ids, lockbox 4 never seen, missions valid and wired to run.py --mission."""
import matrix_v3 as m3
import matrix_v4 as m4
import matrix_v5 as m5


def _arg(a, flag):
    return a[a.index(flag) + 1]


def test_part_sizes_and_unique_ids():
    assert len(m5.cells("train")) == 18
    hold = m5.cells("holdout")
    assert len(hold) == 27
    assert sum(r["family"] == "lockbox4" for r in hold) == 18 and sum(r["family"] == "mission" for r in hold) == 9
    ids = [r["cell_id"] for p in m5.PARTS for r in m5.cells(p)]
    assert len(ids) == len(set(ids))
    assert {r["cell_id"] for r in hold if r["family"] == "mission"} == {
        f"mission_P{k}_2400_r{r:02d}" for k in (1, 2, 3) for r in range(3)}


def test_rounds_hold_every_configuration_once():
    for part in m5.PARTS:
        rows = m5.cells(part)
        for r in range(m5.REPEATS[part]):
            rnd = [x["cell_id"].rsplit("_r", 1)[0] for x in rows if x["round"] == r]
            assert len(rnd) == len(set(rnd)) == len(rows) // m5.REPEATS[part]


def test_deterministic():
    assert m5.cells("holdout") == m5.cells("holdout") and m5.cells("train") == m5.cells("train")


def _training_keys():
    keys = {r["model_key"] for p in m3.PARTS for r in m3.cells(p)}              # v3 (incl. lockbox 2)
    keys |= {r["model_key"] for p in m4.PARTS for r in m4.cells(p)}             # v4 (incl. lockbox 3)
    keys |= {r["model_key"] for r in m5.cells("train")}
    return keys


def test_lockbox4_models_never_in_training():
    lb = {r["model_key"] for r in m5.cells("holdout") if r["family"] == "lockbox4"}
    assert lb == {"shufv2x15", "regnety800", "vitl32", "densenet121", "googlenet", "squeezenet11"}
    assert not lb & _training_keys()


def test_train_configurations():
    cfgs = {(r["model_key"], r["cpu_mhz"]) for r in m5.cells("train")}
    assert cfgs == {("shufv2x05", 1500), ("shufv2x05", 2400), ("regnetx400", 1500), ("regnetx400", 2400),
                    ("mnasnet10", 2000), ("shufv2", 1500), ("shufv2", 2400), ("vitb32", 1500), ("vitb32", 2400)}
    assert {r["repeat"] for r in m5.cells("train")} == {0, 1}


def test_hooks_off_everywhere_and_probed_frames():
    for part in m5.PARTS:
        for r in m5.cells(part):
            a = r["args"]
            assert r["layer_hooks"] == "off" and _arg(a, "--layer-hooks") == "off" and "--no-bench" in a
            assert _arg(a, "--sampler") == "monsoon" and _arg(a, "--fan") == "full"
    rows = {r["cell_id"]: r["args"] for r in m5.cells("holdout")}
    assert _arg(rows["lockbox4_vitl32_224_t4_2400_r00"], "--frames") == "30"
    assert _arg(rows["lockbox4_densenet121_224_t4_2400_r00"], "--frames") == "66"     # ceil(12 s / 184.6 ms)


def test_squeezenet_frames_clip():
    rows = {r["cell_id"]: r["args"] for r in m5.cells("holdout")}
    assert _arg(rows["lockbox4_squeezenet11_224_t4_1500_r00"], "--frames") == "300"   # 12 s / 33 ms, clipped


def test_mission_profiles_load_and_validate():
    for name in m5.MISSIONS:
        p = m5.src_mission.load_profile(m5.profile_path(name))
        assert p["name"] == name
        m5.src_mission.validate(p)
    n = {name: len(m5.src_mission.expand(m5.src_mission.load_profile(m5.profile_path(name)))) for name in m5.MISSIONS}
    assert n == {"P1": 1 + 1 + 20 + 1, "P2": 2, "P3": 5}


def test_mission_cells():
    rows = {r["cell_id"]: r for r in m5.cells("holdout") if r["family"] == "mission"}
    p1 = rows["mission_P1_2400_r00"]["args"]
    assert _arg(p1, "--mission") == "host/missions/P1.json" and _arg(p1, "--model") == "yolo11n.pt"
    assert _arg(p1, "--check-image") == "bus.jpg" and _arg(p1, "--imgsz") == "640"
    p2 = rows["mission_P2_2400_r01"]["args"]
    assert _arg(p2, "--model") == "torchvision:mobilenet_v3_small" and _arg(p2, "--imgsz") == "224"
    assert "--check-image" not in p2
    p3 = rows["mission_P3_2400_r02"]["args"]
    assert _arg(p3, "--model") == "torchvision:resnet50"
    for r in rows.values():
        a = r["args"]
        assert _arg(a, "--layer-hooks") == "off" and _arg(a, "--frames") == "1" and _arg(a, "--warmup") == "10"
        assert "--serve" not in a and "--serve-gap-ms" not in a and _arg(a, "--sampler") == "monsoon"
        assert _arg(a, "--cpu-mhz") == "2400" and _arg(a, "--fan") == "full" and r["cpu_mhz"] == 2400


def test_mission_args_parse_with_run_py_flags():
    """Every mission cell's arguments name flags run.py's parser knows (a typo would only show on the Pi)."""
    import re
    flags = set(re.findall(r'"(--[a-z0-9-]+)"', (m5.HERE.parent / "src" / "run.py").read_text()))
    for r in m5.cells("holdout"):
        assert {a for a in r["args"] if a.startswith("--")} <= flags


def test_mission_timeouts():
    t = {r["cell_id"]: r["timeout_s"] for r in m5.cells("holdout") if r["family"] == "mission" and r["repeat"] == 0}
    # P1: idle 190 s + 200 x 0.15 s = 220 s; P2: 300 x (0.5 + 0.0217) s = 156.5 s; P3: 50 x 0.2235 + 50 x 0.0848 + 60 s idle
    assert t["mission_P1_2400_r00"] == 600            # 1.5 * (220 + 60) = 420, floored at 600 s
    assert t["mission_P2_2400_r00"] == 600            # ceil(1.5 * (156.51 + 60)) = 325, floored
    assert t["mission_P3_2400_r00"] == 600            # 204, floored
    assert m5.mission_timeout_s([{"kind": "idle", "duration_s": 1000}]) == 1590
    assert all(x < 40 * 60 for x in t.values())
    assert all("timeout_s" not in r for r in m5.cells("train"))
