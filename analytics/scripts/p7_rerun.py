"""R7 Phase 7 re-score driver (Ruling 109): mirror, score, verify-first-run, camcheck, m3a-exploratory."""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import Callable, Mapping

import pandas as pd

ANALYTICS_DIR = Path(__file__).resolve().parent.parent
if str(ANALYTICS_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYTICS_DIR))


class P7RerunError(RuntimeError):
    """Raised when pre-flight validation or a driver step fails."""


ALLOWED_HOLDOUT_SOURCES = ("lockbox6", "mission3", "lmhold")
VERIFY_CSVS = (
    "lockbox6_energy.csv",
    "lockbox6_missions.csv",
    "lockbox6_peaks.csv",
    "lockbox6_refusals.csv",
    "lockbox6_exploratory.csv",
    "mission3_phase_scores.csv",
    "lmhold_energy.csv",
    "lmhold_missions.csv",
    "lmhold_peaks.csv",
    "lmhold_refusals.csv",
)
CAM_TRAIN_CELLS = ("r7p_camera_fps15_2400_r00", "r7p_camera_fps15_2400_r01")
CAM_THRESHOLD = 0.03
CAM_RULE = (
    "Ruling 109 rule 5: equivalent iff both new cells pass the P5 filters "
    "and |mean P_phase_W new / mean training - 1| <= 3 %"
)

_SCORE_SCRIPT = textwrap.dedent(
    """
    import subprocess
    import sys
    from pathlib import Path

    out = Path(sys.argv[1])
    import lockbox6
    import lmhold
    import settings

    try:
        r1 = lockbox6.score(settings.seed(), out=out)
    except Exception as exc:
        print(f"error: lockbox6.score failed: {exc}", file=sys.stderr)
        sys.exit(1)
    print(f"lockbox6: {r1['label']}", flush=True)

    try:
        r2 = lmhold.score(out=out)
    except Exception as exc:
        print(f"error: lmhold.score failed: {exc}", file=sys.stderr)
        sys.exit(1)
    print(f"lmhold: {r2['label']}", flush=True)

    proc = subprocess.run(
        [sys.executable, "cli.py", "battery-ready", "--round", "r7", "--scores", str(out)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
        print(f"error: battery-ready failed: {msg}", file=sys.stderr)
        sys.exit(proc.returncode or 1)
    (out / "battery_ready.txt").write_text(proc.stdout)
    if proc.stdout:
        sys.stdout.write(proc.stdout)
    """
).lstrip()

_CAMCHECK_SCRIPT = textwrap.dedent(
    """
    import json
    import math
    import sys

    import data
    import derive
    import lockbox6
    import peripheral

    train_ids = json.loads(sys.argv[1])
    new_ids = json.loads(sys.argv[2])
    cells = data.catalogue()
    der = derive.derive_all(cells)
    qc_df = lockbox6.holdout_qc(cells, der)
    rows = peripheral.cell_rows(cells, qc_df)
    prim = dict(zip(qc_df["cell_id"], qc_df["primary"].astype(bool)))

    def _clean_num(val):
        f = float(val)
        return f if math.isfinite(f) else None

    def _to_dict(row):
        return {
            "cell_id": str(row.cell_id),
            "primary": bool(prim.get(row.cell_id, False)),
            "P_phase_W": _clean_num(row.P_phase_W),
            "P_steady_W": _clean_num(row.P_steady_W),
            "passes": bool(row.passes),
            "why": "" if row.why is None or (isinstance(row.why, float) and math.isnan(row.why)) else str(row.why),
            "achieved_fps": _clean_num(row.achieved_fps),
            "baseline_W": _clean_num(row.baseline_W),
        }

    by_id = {row.cell_id: _to_dict(row) for row in rows.itertuples()}
    payload = {
        "new": [by_id[cid] for cid in new_ids if cid in by_id],
        "train": [by_id[cid] for cid in train_ids if cid in by_id],
    }
    print(json.dumps(payload))
    """
).lstrip()


def _abs_path(p: Path | str) -> Path:
    return Path(os.path.abspath(os.path.expanduser(str(p))))


def _parse_holdouts(items: list[str]) -> dict[str, Path]:
    """Parse --holdout SOURCE=DIR arguments into a validated mapping."""
    out: dict[str, Path] = {}
    for item in items:
        if "=" not in item:
            raise P7RerunError(f"invalid --holdout {item!r}: expected SOURCE=DIR")
        source, raw_dir = item.split("=", 1)
        if source not in ALLOWED_HOLDOUT_SOURCES:
            raise P7RerunError(
                f"invalid holdout source {source!r}: expected one of {', '.join(ALLOWED_HOLDOUT_SOURCES)}"
            )
        if source in out:
            raise P7RerunError(f"duplicate --holdout for {source}")
        out[source] = _abs_path(raw_dir)
    return out


def _validate_holdout_dir(source: str, dir_path: Path, id_marker: str | None) -> None:
    """Ensure a holdout folder has cells/, dataset_index.csv, and optional id_marker."""
    if not dir_path.is_dir():
        raise P7RerunError(f"holdout {source} directory does not exist: {dir_path}")
    cells_dir = dir_path / "cells"
    if not cells_dir.is_dir():
        raise P7RerunError(f"holdout {source} is missing cells/: {dir_path}")
    cell_dirs = sorted(p for p in cells_dir.iterdir() if p.is_dir())
    if not cell_dirs:
        raise P7RerunError(f"holdout {source} has no cell folders under {cells_dir}")
    if not (dir_path / "dataset_index.csv").is_file():
        raise P7RerunError(f"holdout {source} is missing dataset_index.csv: {dir_path}")
    if id_marker:
        bad = [p.name for p in cell_dirs if id_marker not in p.name]
        if bad:
            raise P7RerunError(
                f"holdout {source} has cell(s) without id marker {id_marker!r}: {', '.join(bad[:3])}"
            )


def mirror(
    base: Path | str,
    root: Path | str,
    holdouts: Mapping[str, Path | str],
    id_marker: str | None = None,
) -> Path:
    """Build an idempotent symlink mirror of `base` at `root`, replacing `holdouts` and skipping `derived`."""
    base_path = _abs_path(base)
    root_path = _abs_path(root)
    if not base_path.is_dir():
        raise P7RerunError(f"base data root does not exist: {base_path}")
    if not holdouts:
        raise P7RerunError("at least one --holdout SOURCE=DIR is required")

    resolved_holdouts: dict[str, Path] = {}
    for source, raw_dir in holdouts.items():
        if source not in ALLOWED_HOLDOUT_SOURCES:
            raise P7RerunError(
                f"invalid holdout source {source!r}: expected one of {', '.join(ALLOWED_HOLDOUT_SOURCES)}"
            )
        dir_path = _abs_path(raw_dir)
        _validate_holdout_dir(source, dir_path, id_marker)
        resolved_holdouts[source] = dir_path

    desired: dict[str, Path] = {}
    for entry in sorted(base_path.iterdir()):
        if entry.name == "derived" or entry.name in resolved_holdouts:
            continue
        desired[entry.name] = _abs_path(entry)
    for source, dir_path in resolved_holdouts.items():
        desired[source] = dir_path

    if root_path.exists() or root_path.is_symlink():
        if root_path.is_symlink() or not root_path.is_dir():
            raise P7RerunError(f"mirror root {root_path} exists and is not a directory")
        existing = {p.name: p for p in root_path.iterdir() if p.name != "derived"}
        matches = (
            set(existing.keys()) == set(desired.keys())
            and all(
                p.is_symlink() and Path(os.readlink(p)) == desired[name]
                for name, p in existing.items()
            )
        )
        if not matches:
            raise P7RerunError(f"mirror root {root_path} already exists with different content")
        print(f"mirror: {root_path} already matches ({len(desired)} symlinks)")
        return root_path

    root_path.mkdir(parents=True, exist_ok=True)
    for name, target in sorted(desired.items()):
        (root_path / name).symlink_to(target)
    print(f"mirror: {root_path} ({len(desired)} symlinks; holdouts={','.join(sorted(resolved_holdouts))})")
    return root_path


def build_score_command(out_path: Path) -> list[str]:
    """Build the single-subprocess command for lockbox6.score, lmhold.score, and battery-ready."""
    return [sys.executable, "-c", _SCORE_SCRIPT, str(out_path)]


def run_score(
    root: Path | str,
    out: Path | str,
    *,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> subprocess.CompletedProcess:
    """Run lockbox6.score, lmhold.score, and battery-ready in one subprocess with ANALYTICS_DATA=root."""
    root_path = _abs_path(root)
    out_path = _abs_path(out)
    if not (root_path / "lockbox6").is_symlink():
        raise P7RerunError(f"{root_path} is not a mirror (missing symlink {root_path / 'lockbox6'})")
    for marker in ("lockbox6.md", "lmhold.md"):
        if (out_path / marker).exists():
            raise P7RerunError(f"{out_path / marker} already exists")

    cmd = build_score_command(out_path)
    env = {**os.environ, "ANALYTICS_DATA": str(root_path)}
    res = runner(cmd, env=env, cwd=str(ANALYTICS_DIR), capture_output=True, text=True)
    if res.stdout:
        sys.stdout.write(res.stdout)
        if not res.stdout.endswith("\n"):
            sys.stdout.write("\n")
    if res.returncode != 0:
        detail = (res.stderr or res.stdout or f"score subprocess failed with exit {res.returncode}").strip()
        if detail.startswith("error: "):
            detail = detail[len("error: "):]
        raise P7RerunError(detail)
    return res


def _summarize_csv_diff(new_path: Path, old_path: Path) -> None:
    """Print shape, differing columns, and up to 5 differing rows for two CSV files."""
    try:
        df_new = pd.read_csv(new_path, dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError:
        df_new = pd.DataFrame()
    try:
        df_old = pd.read_csv(old_path, dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError:
        df_old = pd.DataFrame()

    print(f"  shape: new {df_new.shape} vs committed {df_old.shape}")
    cols_new, cols_old = list(df_new.columns), list(df_old.columns)
    if cols_new != cols_old:
        print(f"  columns differ: new={cols_new} vs committed={cols_old}")

    common = [c for c in cols_new if c in set(cols_old)]
    n_common = min(len(df_new), len(df_old))
    diff_cols = [
        c for c in common if not df_new[c].iloc[:n_common].equals(df_old[c].iloc[:n_common])
    ]
    print(f"  differing columns: {', '.join(diff_cols) if diff_cols else '(bytes/row count only)'}")

    shown = 0
    if diff_cols and n_common:
        changed_mask = pd.Series(False, index=range(n_common))
        for c in diff_cols:
            changed_mask = changed_mask | (
                df_new[c].iloc[:n_common].reset_index(drop=True)
                != df_old[c].iloc[:n_common].reset_index(drop=True)
            )
        for idx in changed_mask[changed_mask].index[:5]:
            parts = []
            for c in diff_cols:
                v_new = df_new[c].iloc[idx]
                v_old = df_old[c].iloc[idx]
                if v_new != v_old:
                    parts.append(f"{c}: {v_new!r} vs {v_old!r}")
            print(f"  row {idx}: {'; '.join(parts)}")
            shown += 1

    if len(df_new) != len(df_old) and shown < 5:
        for idx in range(n_common, max(len(df_new), len(df_old))):
            if shown >= 5:
                break
            side = "new only" if idx < len(df_new) else "committed only"
            row_vals = (df_new if idx < len(df_new) else df_old).iloc[idx].to_dict()
            print(f"  row {idx} ({side}): {row_vals}")
            shown += 1


def _summarize_text_diff(new_text: str, old_text: str) -> None:
    """Print up to 5 differing lines between two text outputs."""
    new_lines = new_text.splitlines()
    old_lines = old_text.splitlines()
    shown = 0
    for idx in range(max(len(new_lines), len(old_lines))):
        a = new_lines[idx] if idx < len(new_lines) else "<EOF>"
        b = old_lines[idx] if idx < len(old_lines) else "<EOF>"
        if a != b:
            print(f"  line {idx + 1}: {a!r} vs {b!r}")
            shown += 1
            if shown >= 5:
                break


def compare_score_dirs(
    out_dir: Path | str,
    committed_dir: Path | str,
    *,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> int:
    """Compare score CSVs byte-for-byte and battery_ready.txt against committed scores."""
    out_path = _abs_path(out_dir)
    comm_path = _abs_path(committed_dir)
    diffs = 0

    for name in VERIFY_CSVS:
        new_p = out_path / name
        old_p = comm_path / name
        if not new_p.is_file() or not old_p.is_file():
            print(f"DIFF {name}")
            missing = [lbl for lbl, p in (("new", new_p), ("committed", old_p)) if not p.is_file()]
            print(f"  missing in: {', '.join(missing)}")
            diffs += 1
        elif new_p.read_bytes() == old_p.read_bytes():
            print(f"MATCH {name}")
        else:
            print(f"DIFF {name}")
            _summarize_csv_diff(new_p, old_p)
            diffs += 1

    proc = runner(
        [sys.executable, "cli.py", "battery-ready", "--round", "r7", "--scores", str(comm_path)],
        cwd=str(ANALYTICS_DIR),
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
        raise P7RerunError(f"cli.py battery-ready on committed scores failed: {detail}")

    br_path = out_path / "battery_ready.txt"
    if not br_path.is_file():
        print("DIFF battery_ready.txt")
        print(f"  missing in: {br_path}")
        diffs += 1
    else:
        br_text = br_path.read_text()
        if br_text == proc.stdout:
            print("MATCH battery_ready.txt")
        else:
            print("DIFF battery_ready.txt")
            _summarize_text_diff(br_text, proc.stdout)
            diffs += 1

    if diffs == 0:
        print("verify-first-run: PASS")
        return 0
    print(f"verify-first-run: FAIL ({diffs} files differ)")
    return 1


def verify_first_run(
    base: Path | str,
    committed: Path | str,
    tmp: Path | str,
    *,
    score_runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    br_runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> int:
    """Mirror base holdouts into `tmp/root`, run score into `tmp/out`, and compare against `committed`."""
    base_path = _abs_path(base)
    comm_path = _abs_path(committed)
    tmp_path = _abs_path(tmp)
    if not comm_path.is_dir():
        raise P7RerunError(f"committed score directory does not exist: {comm_path}")

    mirror(
        base_path,
        tmp_path / "root",
        {
            "lockbox6": base_path / "lockbox6",
            "mission3": base_path / "mission3",
            "lmhold": base_path / "lmhold",
        },
        id_marker=None,
    )
    run_score(tmp_path / "root", tmp_path / "out", runner=score_runner)
    return compare_score_dirs(tmp_path / "out", comm_path, runner=br_runner)


def camcheck_verdict(
    new_rows: list[dict],
    train_rows: list[dict],
    threshold: float = CAM_THRESHOLD,
) -> dict:
    """Compute Ruling 109 rule 5 camera-equivalence verdict from per-cell rows."""
    def _mean_power(rows: list[dict]) -> float | None:
        if not rows:
            return None
        vals: list[float] = []
        for row in rows:
            raw = row.get("P_phase_W")
            if raw is None:
                return None
            val = float(raw)
            if not math.isfinite(val):
                return None
            vals.append(val)
        return sum(vals) / len(vals)

    mean_new = _mean_power(new_rows)
    mean_train = _mean_power(train_rows)
    rel = (
        mean_new / mean_train - 1.0
        if mean_new is not None and mean_train is not None and mean_train > 0
        else None
    )
    new_ok = len(new_rows) == 2 and all(bool(r.get("passes")) for r in new_rows)
    train_ok = len(train_rows) == 2 and all(bool(r.get("passes", True)) for r in train_rows)

    if not (new_ok and train_ok and rel is not None and math.isfinite(rel)):
        verdict = "not_evaluable"
    elif abs(rel) <= threshold + 1e-12:
        verdict = "equivalent"
    else:
        verdict = "not_equivalent"

    return {
        "mean_new_W": mean_new,
        "mean_train_W": mean_train,
        "rel": rel,
        "threshold": threshold,
        "verdict": verdict,
        "rule": CAM_RULE,
    }


def camcheck(
    base: Path | str,
    cells_dir: Path | str,
    out_file: Path | str,
    *,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> dict:
    """Run Ruling 109 rule 5 camera equivalence check in an isolated /tmp mirror and write JSON."""
    base_path = _abs_path(base)
    new_dir = _abs_path(cells_dir)
    out_path = _abs_path(out_file)

    train_cells_root = base_path / "v7" / "cells"
    train_index_path = base_path / "v7" / "dataset_index.csv"
    if not train_index_path.is_file():
        raise P7RerunError(f"missing training dataset_index.csv: {train_index_path}")
    for cid in CAM_TRAIN_CELLS:
        if not (train_cells_root / cid).is_dir():
            raise P7RerunError(f"missing training camera cell: {train_cells_root / cid}")

    new_cells_root = new_dir / "cells"
    new_index_path = new_dir / "dataset_index.csv"
    if not new_cells_root.is_dir():
        raise P7RerunError(f"missing new camera cells/: {new_cells_root}")
    if not new_index_path.is_file():
        raise P7RerunError(f"missing new camera dataset_index.csv: {new_index_path}")
    new_cell_dirs = sorted(p for p in new_cells_root.iterdir() if p.is_dir())
    if len(new_cell_dirs) != 2:
        raise P7RerunError(f"expected 2 camera cell folders under {new_cells_root}, found {len(new_cell_dirs)}")
    new_ids = [p.name for p in new_cell_dirs]

    train_idx = pd.read_csv(train_index_path, dtype=str, keep_default_na=False)
    train_rows_df = train_idx[train_idx["cell_id"].isin(CAM_TRAIN_CELLS)]
    if set(train_rows_df["cell_id"]) != set(CAM_TRAIN_CELLS):
        raise P7RerunError(f"training cells missing from {train_index_path}")

    new_idx = pd.read_csv(new_index_path, dtype=str, keep_default_na=False)
    new_rows_df = new_idx[new_idx["cell_id"].isin(new_ids)]
    if set(new_rows_df["cell_id"]) != set(new_ids):
        raise P7RerunError(f"new camera cells missing from {new_index_path}")

    tmp_root = Path(tempfile.mkdtemp(prefix="p7_camcheck_", dir="/tmp"))
    try:
        v7_cells = tmp_root / "v7" / "cells"
        v7_cells.mkdir(parents=True, exist_ok=True)
        for cid in CAM_TRAIN_CELLS:
            (v7_cells / cid).symlink_to(_abs_path(train_cells_root / cid))
        for p in new_cell_dirs:
            (v7_cells / p.name).symlink_to(_abs_path(p))

        merged_idx = pd.concat([train_rows_df, new_rows_df], ignore_index=True)
        merged_idx.to_csv(tmp_root / "v7" / "dataset_index.csv", index=False)

        cmd = [sys.executable, "-c", _CAMCHECK_SCRIPT, json.dumps(list(CAM_TRAIN_CELLS)), json.dumps(new_ids)]
        env = {**os.environ, "ANALYTICS_DATA": str(tmp_root)}
        res = runner(cmd, env=env, cwd=str(ANALYTICS_DIR), capture_output=True, text=True)
        if res.returncode != 0:
            detail = (res.stderr or res.stdout or f"exit {res.returncode}").strip()
            raise P7RerunError(f"camcheck subprocess failed: {detail}")
        parsed = json.loads(res.stdout)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    verdict_info = camcheck_verdict(parsed["new"], parsed["train"])
    result = {
        "new": parsed["new"],
        "train": parsed["train"],
        **verdict_info,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n")

    rel_str = f"{result['rel']:+.2%}" if result["rel"] is not None else "n/a"
    mean_new_str = f"{result['mean_new_W']:.4f} W" if result["mean_new_W"] is not None else "n/a"
    mean_train_str = f"{result['mean_train_W']:.4f} W" if result["mean_train_W"] is not None else "n/a"
    print(f"camcheck: {result['verdict']} (new={mean_new_str}, train={mean_train_str}, rel={rel_str}) -> {out_path}")
    return result


def m3a_exploratory(
    scores: Path | str,
    out: Path | str,
    *,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> dict[str, int]:
    """Copy score CSVs and sidecars to `out`, mark M3A rows exploratory, and re-run battery-ready."""
    scores_path = _abs_path(scores)
    out_path = _abs_path(out)
    if not scores_path.is_dir():
        raise P7RerunError(f"scores directory does not exist: {scores_path}")
    if out_path.exists():
        raise P7RerunError(f"output directory already exists: {out_path}")

    csv_files = sorted(p for p in scores_path.glob("*.csv") if p.is_file())
    if not csv_files:
        raise P7RerunError(f"no CSV files found under {scores_path}")
    for req in ("lockbox6_missions.csv", "lockbox6_peaks.csv", "lockbox6_score_meta.json"):
        if not (scores_path / req).is_file():
            raise P7RerunError(f"missing {req} under {scores_path}")
    meta_files = sorted(p for p in scores_path.glob("*_score_meta.json") if p.is_file())

    out_path.mkdir(parents=True, exist_ok=False)
    changed_counts: dict[str, int] = {}
    targets = {"lockbox6_missions.csv": "mission", "lockbox6_peaks.csv": "id"}

    for src in csv_files:
        dst = out_path / src.name
        key_col = targets.get(src.name)
        if key_col is None:
            shutil.copy2(src, dst)
            continue
        df = pd.read_csv(src, dtype=str, keep_default_na=False)
        mask = df[key_col] == "M3A"
        changed = int((mask & (df["role"] != "exploratory")).sum())
        df.loc[mask, "role"] = "exploratory"
        df.to_csv(dst, index=False)
        changed_counts[src.name] = changed

    for src in meta_files:
        shutil.copy2(src, out_path / src.name)

    proc = runner(
        [sys.executable, "cli.py", "battery-ready", "--round", "r7", "--scores", str(out_path)],
        cwd=str(ANALYTICS_DIR),
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
        raise P7RerunError(f"cli.py battery-ready failed: {detail}")
    (out_path / "battery_ready.txt").write_text(proc.stdout)

    summary = ", ".join(f"{name}={n}" for name, n in changed_counts.items())
    print(f"m3a-exploratory: changed rows ({summary}) -> {out_path}")
    return changed_counts


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for p7_rerun."""
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_mirror = sub.add_parser("mirror", help="build an idempotent symlink mirror data root")
    p_mirror.add_argument("--base", required=True, help="base data root (read-only)")
    p_mirror.add_argument("--root", required=True, help="mirror data root to create or verify")
    p_mirror.add_argument("--holdout", action="append", required=True, metavar="SOURCE=DIR",
                          help="holdout source override (lockbox6, mission3, lmhold)")
    p_mirror.add_argument("--id-marker", default=None, help="required substring in every holdout cell folder name")

    p_score = sub.add_parser("score", help="run lockbox6.score, lmhold.score, and battery-ready in one subprocess")
    p_score.add_argument("--root", required=True, help="mirror data root")
    p_score.add_argument("--out", required=True, help="output directory for score files")

    p_verify = sub.add_parser("verify-first-run", help="re-score base holdouts and compare byte-for-byte with committed")
    p_verify.add_argument("--base", required=True, help="base data root")
    p_verify.add_argument("--committed", required=True, help="committed first-run score directory")
    p_verify.add_argument("--tmp", required=True, help="scratch directory for root and out")

    p_cam = sub.add_parser("camcheck", help="evaluate Ruling 109 rule 5 camera equivalence")
    p_cam.add_argument("--base", required=True, help="base data root")
    p_cam.add_argument("--cells", required=True, help="packaged dataset folder with the 2 new camera cells")
    p_cam.add_argument("--out", required=True, help="output JSON path")

    p_m3a = sub.add_parser("m3a-exploratory", help="apply rule 5 fallback marking M3A rows exploratory")
    p_m3a.add_argument("--scores", required=True, help="input score directory")
    p_m3a.add_argument("--out", required=True, help="new output score directory (must not exist)")

    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.cmd == "mirror":
            mirror(args.base, args.root, _parse_holdouts(args.holdout), id_marker=args.id_marker)
            return 0
        if args.cmd == "score":
            run_score(args.root, args.out)
            return 0
        if args.cmd == "verify-first-run":
            return verify_first_run(args.base, args.committed, args.tmp)
        if args.cmd == "camcheck":
            camcheck(args.base, args.cells, args.out)
            return 0
        if args.cmd == "m3a-exploratory":
            m3a_exploratory(args.scores, args.out)
            return 0
        raise P7RerunError(f"unknown command: {args.cmd}")
    except (P7RerunError, OSError, ValueError, json.JSONDecodeError) as exc:
        msg = " ".join(str(exc).splitlines()).strip()
        print(f"error: {msg}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
