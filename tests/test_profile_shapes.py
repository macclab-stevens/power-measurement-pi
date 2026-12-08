"""A structural regression: identical operators at different shapes stay distinct."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import torch
from run import _op_rows


def test_export_retains_each_matrix_geometry():
    a, b = torch.ones(2, 3), torch.ones(3, 4)
    c, d = torch.ones(5, 3), torch.ones(3, 6)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True) as p:
        torch.mm(a, b)
        torch.mm(c, d)
        torch.mm(a, b)
    rows = [r for r in _op_rows(p, 'forward') if r['op'] == 'aten::mm']
    assert len(rows) == 2
    counts = {tuple(tuple(x) for x in json.loads(r['input_shapes'])): r['count'] for r in rows}
    assert counts == {((2, 3), (3, 4)): 2, ((5, 3), (3, 6)): 1}
    assert all(r['mode'] == 'forward' and r['self_total_us'] >= 0 for r in rows)
