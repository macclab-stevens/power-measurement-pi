"""R6: deployment-energy Mode A with lockbox 4 as training data (R5's table plus the lockbox-4 hooks-off cells), scored with the
size-extrapolation guard AUTO_R6 next to AUTO.

Lockbox 4 was scored once with the frozen R5 models and is now training data, exactly as lockbox 3 was for R5. R6's holdouts
are lockbox 5 and mission holdout 2 (neither is in this table); the mission cells (sources mission, v6, mission2) are scored
from the trace by mission.py and never are Mode A rows. R4's and R5's code (tags r4-frozen, r5-frozen) is not edited.

  uv run python r6.py table                         reports/r6/mode_a_configs_r6.csv (Monsoon and board labels)
  uv run python r6.py mode-a [--split S] [--target T] [--label monsoon|board] [--n-jobs N]
  uv run python r6.py summary                       reports/r6/*.csv summaries, S-LOMO R5 vs R6 (r5_vs_r6_lomo.csv)

Run outputs go to derived/mode_a_r6/; every run appends a runs.jsonl record (command "mode-a-r6") with the table
sha256, so a summary only reads runs of the current table.
"""
import argparse
import hashlib
import json
import sys
import time
import uuid
from pathlib import Path

import pandas as pd

import data
import derive
import evaluate
import r4
import r5
import runlog
import settings
import static
import tables

HERE = Path(__file__).parent
OUT = HERE / "reports" / "r6"
TABLE = OUT / "mode_a_configs_r6.csv"
TRAIN_SOURCES = r5.TRAIN_SOURCES + ("lockbox4",)
HOLDOUTS = ("lockbox", "lockbox5", "mission2")
LOCKBOX4_MODELS = ["shufv2x15", "regnety800", "vitl32", "densenet121", "googlenet", "squeezenet11"]
MODELS = r5.MODELS + LOCKBOX4_MODELS
STATIC_DIRS = r5.STATIC_DIRS + ("lockbox4_static",)   # extra layer-table dirs, skipped when missing
QC_EXTRA = r5.QC_EXTRA + ("lockbox4",)   # sources not in reports/qc_cells.csv: QC is run on them here
TARGETS = r4.TARGETS
CANDS = ["AUTO", "AUTO_R4", "AUTO_R6", "M1Ridge", "M4Physics", "M5Pooled", "ENS", "STACK"]


def deploy_cells(cat: pd.DataFrame) -> pd.DataFrame:
    """The catalogue rows of the R6 table: hooks-off image cells of TRAIN_SOURCES and MODELS, pinned clock, fan full,
    no serve rate, soak or concurrency (the R5 rule with lockbox 4 added). Mission cells (mission, v6, mission2) and the
    holdout sources are not in TRAIN_SOURCES, and a mission's base model is not in MODELS."""
    c = cat[cat["source"].isin(TRAIN_SOURCES)].copy()
    ok = ((c["task"] == "image") & c["base_model"].isin(MODELS) & c["serve_fps"].isna() & c["soak_minutes"].isna()
          & c["concurrent_mode"].isna() & (c["governor"] == "pinned") & (c["fan_mode"] == "full")
          & (c["layer_hooks"].astype(str) == "off"))
    c["mode_a_eligible"] = ok
    return c[ok].reset_index(drop=True)


def static_features(cat: pd.DataFrame) -> pd.DataFrame:
    extra = static.static_layer_tables()
    for d in STATIC_DIRS:
        extra.update(static.static_layer_tables(HERE / d))
    return static.static_table(cat, extra)


def build_table() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(R6 configuration table, model descriptor)."""
    cat = data.catalogue()
    der = derive.derive_all(cat, cache=True)
    ok = _qc_primary(cat, der)
    st = static_features(cat)
    qcf = pd.DataFrame({"cell_id": sorted(ok), "primary": True})
    t = tables.mode_a_table(deploy_cells(cat), der, qcf, st, holdouts=HOLDOUTS)
    return t, static.model_descriptor(st)


def _qc_primary(cat: pd.DataFrame, der: pd.DataFrame) -> set:
    """QC-primary cell ids: reports/qc_cells.csv for the older sources, plus QC run here on QC_EXTRA (r5's rule with
    lockbox 4 added)."""
    import qc
    q = pd.read_csv(HERE / "reports" / "qc_cells.csv")
    ok = set(q.loc[q["primary"].astype(bool), "cell_id"])
    ex = cat[cat["source"].isin(QC_EXTRA)]
    if len(ex):
        eq = qc.run_qc(ex.reset_index(drop=True), der, qc.bounds_from_cfg())
        ok |= set(eq.loc[eq["primary"].astype(bool), "cell_id"])
    return ok


def load_table(label: str = "monsoon") -> tuple[pd.DataFrame, pd.DataFrame, str]:
    t = pd.read_csv(TABLE)
    if label == "board":
        t = tables.board_view(t)
    sha = hashlib.sha256(t.to_csv(index=False).encode()).hexdigest()
    cat = data.catalogue()
    return t, static.model_descriptor(static_features(cat)), sha


def cmd_table(a) -> int:
    t, desc = build_table()
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(TABLE, index=False)
    by = t.groupby("base_model").size()
    print(f"{len(t)} configurations, {t['base_model'].nunique()} base models, {int(t['n_cells'].sum())} cells -> {TABLE}")
    print(by.to_string())
    return 0


def cmd_mode_a(a) -> int:
    import mode_a
    import splits
    t, desc, sha = load_table(a.label)
    seed = settings.seed()
    sp = splits.make_splits(t, seed)
    names = [a.split] if a.split else list(sp)
    targets = [a.target] if a.target else list(TARGETS)
    out = settings.derived_dir() / "mode_a_r6"
    out.mkdir(parents=True, exist_ok=True)
    for name in names:
        for target in targets:
            t0 = time.perf_counter()
            res = mode_a.run_split(t, sp[name], target, seed, desc, n_jobs=a.n_jobs)
            wall = time.perf_counter() - t0
            run_id = uuid.uuid4().hex
            res.to_parquet(out / f"{run_id}.parquet", index=False)
            runlog.append({"run_id": run_id, "command": "mode-a-r6", "label": a.label, "split": name, "target": target,
                           "seed": seed, "table_sha256": sha, "n_folds": len(sp[name]), "wall_s": round(wall, 1)})
            g = res[res["candidate"] == "AUTO_R6"]
            print(f"{a.label} {name} {target}: {len(sp[name])} folds, AUTO_R6 MdAPE "
                  f"{evaluate.metrics(g['y_true'], g['y_pred'])['mdape']:.4f}, "
                  f"{int(g['extrapolated'].sum())} extrapolated rows, {wall:.0f} s", flush=True)
    return 0


def latest_runs(command: str, **kw) -> dict:
    """{(label, split, target): parquet path} of the latest runs of the current R6 table(s)."""
    shas = {lab: load_table(lab)[2] for lab in ("monsoon", "board")}
    out = {}
    for line in (HERE / "runs.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("command") != command:
            continue
        lab = r.get("label", "monsoon")
        if command == "mode-a-r6" and r.get("table_sha256") != shas.get(lab):
            continue
        p = settings.derived_dir() / "mode_a_r6" / f"{r['run_id']}.parquet"
        if p.is_file():
            out[(lab, r.get("split"), r.get("target"))] = p
    return out


def cmd_summary(a) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    runs = latest_runs("mode-a-r6")
    rows = []
    for (lab, split, target), p in sorted(runs.items()):
        s = r4.score(pd.read_parquet(p))
        rows.append(s.assign(label=lab, split=split, target=target))
    if rows:
        s = pd.concat(rows)[["label", "split", "target", "candidate", "n", "mdape_pct", "maxape_pct",
                             "model_balanced_pct", "cov90_pct", "cov90_cf_pct", "width_cf_median"]]
        s.to_csv(OUT / "mode_a_summary.csv", index=False)
        print(s[s["candidate"].isin(CANDS)].round(2).to_string(index=False))
        # per held-out model, S-LOMO energy
        for lab in ("monsoon", "board"):
            p = runs.get((lab, "S-LOMO", "energy_mJ"))
            if p is None:
                continue
            r = pd.read_parquet(p)
            r = r[r["candidate"].isin(CANDS)].copy()
            r["ape_pct"] = 100 * (r["y_pred"] / r["y_true"] - 1).abs()
            pm = r.pivot_table(index="base_model", columns="candidate", values="ape_pct", aggfunc="median")
            pm.to_csv(OUT / f"lomo_by_model_{lab}.csv")
            if lab == "monsoon":
                print(pm.round(1).to_string())
                ex = r[r["candidate"] == "AUTO_R6"].groupby("base_model")["extrapolated"].any()
                print("S-LOMO energy models taking M4Physics (AUTO_R6):", ", ".join(ex.index[ex]) or "none")
                old = pd.read_csv(r5.OUT / "lomo_by_model_monsoon.csv").set_index("base_model")["AUTO"]
                both = sorted(set(old.index) & set(pm.index))
                cmp = pd.DataFrame({"base_model": both, "r5_auto_pct": old.reindex(both).to_numpy(),
                                    "r6_auto_pct": pm["AUTO"].reindex(both).to_numpy(),
                                    "r6_auto_r6_pct": pm["AUTO_R6"].reindex(both).to_numpy()})
                cmp.to_csv(OUT / "r5_vs_r6_lomo.csv", index=False)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("table")
    p = sub.add_parser("mode-a")
    p.add_argument("--split")
    p.add_argument("--target", choices=TARGETS)
    p.add_argument("--label", choices=["monsoon", "board"], default="monsoon")
    p.add_argument("--n-jobs", type=int, default=4)
    sub.add_parser("summary")
    a = ap.parse_args(argv)
    return {"table": cmd_table, "mode-a": cmd_mode_a, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
