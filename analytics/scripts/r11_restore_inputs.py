"""Restore committed R11 measurement inputs without replacing different data."""
import argparse
import hashlib
import json
from pathlib import Path

ARCHIVE = Path(__file__).resolve().parents[1] / 'reports/r11/inputs'


def restore(archive, data_root):
    archive, data_root = Path(archive), Path(data_root)
    manifest = json.loads((archive / 'manifest.json').read_text())
    if manifest['schema'] != 'r11-archived-inputs-1':
        raise ValueError('Unknown input archive schema')
    planned = []
    for row in manifest['entries']:
        source_rel, target_rel = Path(row['archive_path']), Path(row['data_relative_path'])
        if any(p.is_absolute() or '..' in p.parts for p in [source_rel, target_rel]):
            raise ValueError('Input paths must stay within the archive/data root')
        raw = (archive / source_rel).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row['sha256'] or len(raw) != row['bytes']:
            raise ValueError(f'Archive checksum mismatch: {source_rel}')
        target = data_root / target_rel
        if target.exists():
            if hashlib.sha256(target.read_bytes()).hexdigest() != row['sha256']:
                raise FileExistsError(f'Refusing to replace different existing data: {target}')
        else:
            planned.append((target, raw))
    # Validate the entire archive and existing destinations before writing any file.
    for target, raw in planned:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as out:
            out.write(raw)
    return len(planned), len(manifest['entries'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-root', type=Path, default=Path.home() / 'pi-power-data')
    args = ap.parse_args()
    created, checked = restore(ARCHIVE, args.data_root)
    print(f'Verified {checked} archived inputs; restored {created} files under {args.data_root}')
