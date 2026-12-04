# tests/test_matrix_v8_parse.py -- every Phase 7 holdout cell must parse with run.py's own parser (the Pi suite: run.py needs torch).
# The lmgen rows are built without the Ruling 68 verdict here: this test is about flags, not about the P7-1 sizes.
import os
import sys

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, os.path.join(HERE, "..", "host"))
import pytest

import matrix_v8
import run


@pytest.fixture(autouse=True)
def _cwd_repo_root(monkeypatch):
    monkeypatch.chdir(os.path.join(HERE, ".."))     # --mission host/missions/<name>.json is read relative to the repo root, as on the Pi


@pytest.mark.parametrize("group", matrix_v8.GROUPS)
def test_every_cell_parses_with_run_parse_args(group):
    rows = matrix_v8.lmgen_rows(check=False) if group == "lmgen" else matrix_v8.cells(group)
    assert rows
    for r in rows:
        a = run.parse_args(r["args"])
        assert a.cpu_mhz == r["cpu_mhz"] and a.threads == 4 and a.holdout == "none" and a.fan == "full" and a.layer_hooks == "off"
        assert a.allow_wifi == (group == "m3-radio")
        if group in ("m3", "m3-radio", "lmgen"):
            assert a.mission and a.frames == 1 and not a.serve
        if group == "lmh":
            assert a.task == "lm" and a.gen == 32 and (a.frames_by_mode is not None) == (a.quant == "fp32" and a.cpu_mhz == 2400)
