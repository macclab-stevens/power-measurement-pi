import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location('r11_restore_inputs', Path(__file__).resolve().parents[1] / 'scripts/r11_restore_inputs.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def archive(tmp_path):
    root = tmp_path / 'archive'
    root.mkdir()
    entries = []
    for name, raw in [('a.json', b'{"sample": 1}\n'), ('b.csv', b'latency_ms\n2\n')]:
        (root / name).write_bytes(raw)
        entries.append(dict(archive_path=name, data_relative_path='r11/' + name,
                            sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw)))
    (root / 'manifest.json').write_text(json.dumps(dict(schema='r11-archived-inputs-1', entries=entries)))
    return root


def test_restore_preserves_exact_bytes_and_is_idempotent(tmp_path):
    root = archive(tmp_path)
    dest = tmp_path / 'data'
    assert module.restore(root, dest) == (2, 2)
    assert (dest / 'r11/a.json').read_bytes() == (root / 'a.json').read_bytes()
    assert module.restore(root, dest) == (0, 2)


def test_conflict_fails_before_any_new_files_are_written(tmp_path):
    root = archive(tmp_path)
    dest = tmp_path / 'data'
    (dest / 'r11').mkdir(parents=True)
    (dest / 'r11/b.csv').write_bytes(b'other measurement')
    with pytest.raises(FileExistsError):
        module.restore(root, dest)
    assert not (dest / 'r11/a.json').exists()
    assert (dest / 'r11/b.csv').read_bytes() == b'other measurement'


def test_tampered_archive_fails_before_any_files_are_written(tmp_path):
    root = archive(tmp_path)
    (root / 'b.csv').write_bytes(b'changed')
    dest = tmp_path / 'data'
    with pytest.raises(ValueError, match='checksum'):
        module.restore(root, dest)
    assert not dest.exists()
