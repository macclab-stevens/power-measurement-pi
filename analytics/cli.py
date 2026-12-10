"""Analytics entry point: `cd analytics && uv run python cli.py <subcommand>`.

Later tasks add a subcommand by writing one `cmd_<name>(args)` function (plus an optional
`add_<name>_args(parser)`) and one line in COMMANDS.
"""
import argparse
import sys
from pathlib import Path

import cli_lockbox
import calibrated_check
import cli_report
import settings

REPORTS = settings.HERE / "reports"


def cmd_catalogue(args) -> int:
    import data
    df = data.catalogue()
    REPORTS.mkdir(exist_ok=True)
    out = REPORTS / "catalogue.csv"
    df.to_csv(out, index=False)
    print(f"{len(df)} cells -> {out}")
    print("by source:")
    print(df.groupby("source").size().to_string())
    print("by family:")
    print(df.groupby(["source", "family"]).size().to_string())
    return 0


def cmd_derive(args) -> int:
    import data
    import derive
    import settings as st
    cat = data.catalogue()
    df = derive.derive_all(cat, force=args.force, cache=True)
    print(f"{len(df)} rows from {df['cell_id'].nunique()} cells -> {st.derived_dir() / derive.CACHE_NAME}")
    print(df.groupby("mode").size().to_string())
    worst, worst_cell = 0.0, None
    for _, c in cat.iterrows():
        dj = data.read_json_opt(c["path"], "derived.json")
        sub = df[(df["cell_id"] == c["cell_id"]) & (df["n_frames"] > 0)]
        if dj is None or len(sub) != 1:
            continue
        r = sub.iloc[0]
        for got, want in ((r["energy_mJ_per_image_raw"], dj.get("energy_per_image_mJ")),
                          (r["latency_ms_per_image_raw"] * r["batch"], dj.get("latency_ms_per_frame"))):
            if want:
                rel = abs(got - want) / abs(want)
                if rel > worst:
                    worst, worst_cell = rel, c["cell_id"]
    print(f"worst relative difference raw vs derived.json: {worst:.3e}"
          + (f" ({worst_cell})" if worst_cell else ""))
    return 0


def cmd_qc(args) -> int:
    import resource
    import time
    import data
    import derive
    import qc
    import runlog
    t0 = time.perf_counter()
    cat = data.catalogue()
    der = derive.derive_all(cat, cache=True)       # the full catalogue (the derive cache holds every source)
    cat = data.r6_cells(cat)                       # QC, qc.md and qc_cells.csv cover the R1-R6 training cells (no v7: r7.py ingest)
    bounds = qc.bounds_from_cfg()
    df = qc.run_qc(cat, der, bounds)
    REPORTS.mkdir(exist_ok=True)
    df.to_csv(REPORTS / "qc_cells.csv", index=False)
    (REPORTS / "qc.md").write_text(qc.report_md(df, cat, bounds))
    wall = time.perf_counter() - t0
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0   # KiB on Linux
    print(f"{len(df)} cells -> {REPORTS / 'qc_cells.csv'}, {REPORTS / 'qc.md'}")
    print(f"wall time {wall:.1f} s, peak RSS {rss_mb:.0f} MB")
    print(qc.rule_counts(df, cat).to_string())
    print(qc.quantiles(df).to_string())
    labels = df.attrs["phase_labels"]
    print("phase labels (cells; distinct raw):", ", ".join(
        f"{k!r}({v}; {df.attrs['phase_distinct'][k]})" for k, v in sorted(labels.items())))
    print("unknown phase labels:", sorted(x for x in labels if not qc.is_known_phase(x)) or "none")
    runlog.append({"command": "qc", "bounds": bounds, "n_cells": len(df), "n_include": int(df["include"].sum()),
                   "n_primary": int(df["primary"].sum()), "wall_s": round(wall, 1), "peak_rss_mb": round(rss_mb)})
    return 0


def cmd_tables(args) -> int:
    import data
    import derive
    import pandas as pd
    import runlog
    import static
    import tables
    qc_path = REPORTS / "qc_cells.csv"
    if not qc_path.is_file():
        print(f"error: {qc_path} is missing; run `uv run python cli.py qc` first", file=sys.stderr)
        return 1
    cat = data.catalogue()
    der = derive.derive_all(cat, cache=True)
    t = tables.mode_a_table(cat, der, pd.read_csv(qc_path), static.static_table(cat, static.static_layer_tables()))
    REPORTS.mkdir(exist_ok=True)
    out = REPORTS / "mode_a_configs.csv"
    t.to_csv(out, index=False)
    nf = tables.noise_floor(t)
    print(f"{len(t)} configurations from {int(t['n_cells'].sum())} cells -> {out}")
    print("configurations per base model:")
    print(t.groupby("base_model").size().to_string())
    src = cat.set_index("cell_id")["source"]
    by_src = t["cell_ids"].map(lambda ids: "+".join(sorted({src[i] for i in ids.split(";")})))
    print("configurations per source:")
    print(by_src.value_counts().to_string())
    print(f"noise floor (median energy_cv, n_cells >= 2): {nf:.5f}")
    runlog.append({"command": "tables", "n_configs": len(t), "noise_floor": nf})
    return 0


def cmd_splits(args) -> int:
    import pandas as pd
    import runlog
    import splits
    src = REPORTS / "mode_a_configs.csv"
    if not src.is_file():
        print(f"error: {src} is missing; run `uv run python cli.py tables` first", file=sys.stderr)
        return 1
    t = pd.read_csv(src)
    seed = settings.seed()
    sp = splits.make_splits(t, seed)
    outdir = settings.HERE / "splits"
    hashes = splits.write_splits(sp, outdir)
    for name, folds in sp.items():
        print(f"{name}: {len(folds)} folds -> {outdir / (name + '.csv')}")
        for f in folds:
            print(f"  {f.fold} [{f.similarity_class}] train {len(f.train_keys)} test {len(f.test_keys)}")
    for name, h in hashes.items():
        print(f"sha256 {h}  {name}")
    runlog.append({"command": "splits", "seed": seed, "n_configs": len(t), "sha256": hashes})
    return 0


def _mode_a_inputs():
    """(configuration table, model descriptor) for Mode A, or None if the table is missing."""
    import data
    import pandas as pd
    import static
    src = REPORTS / "mode_a_configs.csv"
    if not src.is_file():
        print(f"error: {src} is missing; run `uv run python cli.py tables` first", file=sys.stderr)
        return None
    return pd.read_csv(src), static.model_descriptor(static.static_table(data.catalogue(), static.static_layer_tables()))


def cmd_mode_a(args) -> int:
    import hashlib
    import tempfile
    import time
    import uuid
    import evaluate
    import mode_a
    import runlog
    import splits
    import tables
    inputs = _mode_a_inputs()
    if inputs is None:
        return 1
    t, desc = inputs
    label = args.label
    if label == "board":     # before anything is split, hashed or run
        try:
            t = tables.board_view(t)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
    seed = args.seed if args.seed is not None else settings.seed()
    sp = splits.make_splits(t, seed)
    names = [args.split] if args.split else list(sp)
    unknown = [n for n in names if n not in sp]
    if unknown:
        print(f"error: unknown split {unknown}; expected one of {list(sp)}", file=sys.stderr)
        return 1
    targets = [args.target] if args.target else list(mode_a.CANDIDATES_BY_TARGET)
    # a board run's table is not the file on disk: hash the table it ran on, so its sha is never a monsoon table's
    table_sha = (runlog.file_hash(REPORTS / "mode_a_configs.csv") if label == "monsoon"
                 else hashlib.sha256(t.to_csv(index=False).encode()).hexdigest())
    out = settings.derived_dir() / "mode_a"
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:   # hash of the folds actually used (RANDOM depends on seed)
        used = splits.write_splits({n: sp[n] for n in names}, tmp)
    for name in names:
        committed = settings.HERE / "splits" / f"{name}.csv"
        for target in targets:
            t0 = time.perf_counter()
            res = mode_a.run_split(t, sp[name], target, seed, desc, n_jobs=args.n_jobs)
            wall = time.perf_counter() - t0
            per = {c: {**evaluate.metrics(g["y_true"], g["y_pred"]),
                       "coverage90": evaluate.coverage(g["y_true"], g["lo90"], g["hi90"])}
                   for c, g in res.groupby("candidate", sort=False)}
            run_id = uuid.uuid4().hex
            res.to_parquet(out / f"{run_id}.parquet", index=False)
            runlog.append({"run_id": run_id, "command": "mode-a", "label": label, "split": name, "target": target, "seed": seed,
                           "split_sha256": used[f"{name}.csv"],
                           "split_file_sha256": runlog.file_hash(committed) if committed.is_file() else None,
                           "table_sha256": table_sha, "n_jobs": args.n_jobs, "metrics": per,
                           "wall_s": round(wall, 1)})
            auto = per["AUTO"]
            print(f"{name} {target}: {len(sp[name])} folds, AUTO MdAPE {auto['mdape']:.4f}, "
                  f"coverage {auto['coverage90']:.2f}, {wall:.0f} s -> {out / (run_id + '.parquet')}")
    return 0


def cmd_deploy_validate(args) -> int:
    import data
    import derive
    import pandas as pd
    import deploy
    import runlog
    qc_path = REPORTS / "qc_cells.csv"
    if not qc_path.is_file():
        print(f"error: {qc_path} is missing; run `uv run python cli.py qc` first", file=sys.stderr)
        return 1
    seed = args.seed if args.seed is not None else settings.seed()
    try:
        preds = deploy.load_mode_a_preds(seed=seed)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    cat = data.catalogue()
    v = deploy.validate(cat, derive.derive_all(cat, cache=True), pd.read_csv(qc_path), preds)
    REPORTS.mkdir(exist_ok=True)
    out = REPORTS / "deploy_validation.csv"
    v.to_csv(out, index=False)
    print(f"{len(v)} rows from {len(preds)} held-out predictions -> {out}")
    summ = v.groupby(["case", "phase"])["ape"].agg(n="size", median="median", max="max")
    print(summ.to_string())
    print("skipped (no prediction):", v.attrs["skipped"] or "none")
    print("fan offsets:", v.attrs["fan_offsets"])
    print("soak factors (leave-one-soak-out):", v.attrs["soak_factors"])
    print(f"Mode A runs {preds.attrs['run_ids']}, seed {seed}, seed matched {preds.attrs['seed_matched']}")
    runlog.append({"command": "deploy-validate", "n_rows": len(v), "skipped": v.attrs["skipped"], "seed": seed,
                   "mode_a_run_ids": preds.attrs["run_ids"], "mode_a_seed_matched": preds.attrs["seed_matched"],
                   "median_ape": {f"{c}/{p}": float(r["median"]) for (c, p), r in summ.iterrows()}})
    return 0


def cmd_mission_validate(args) -> int:
    import mission
    try:
        v, s = mission.mission_validate(source=args.source)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"{len(v)} cells replayed as missions ({args.source} held-out S-LOMO AUTO predictions) -> "
          f"{mission.OUT / 'mission_validate.csv'}")
    r = s.iloc[0]
    print(f"n {int(r['n'])} (skipped {int(r['skipped'])}); MdAPE {100 * r['mdape']:.2f} %, MaxAPE {100 * r['maxape']:.2f} %, "
          f"model-balanced MdAPE {100 * r['model_balanced_mdape']:.2f} %, 90 % band coverage {100 * r['coverage90']:.1f} %")
    print(f"naive (n_images * e only) MdAPE {100 * r['naive_mdape']:.2f} %, model-balanced "
          f"{100 * r['naive_model_balanced_mdape']:.2f} %")
    return 0


def _battery_ready_r7(args, default_scores=None, prefixes=("lockbox6", "lmhold"), holdout_sets=("lockbox6", "lmhold")) -> int:
    """R7 split flags (analytics/tiers.py) from the lockbox-6 / LLM-holdout score frames; none yet -> a message and exit 0. `--margin` defaults
    to the frozen M (reports/r7/frozen/rules.json); another value prints the flags labelled exploratory. `--round r8` calls this with the
    holdout-2 score sets (`_battery_ready_r8`): same gates, same lines."""
    import tiers
    frames = tiers.read_score_frames(getattr(args, "scores", None) or default_scores, prefixes=prefixes)
    if frames is None:
        print(tiers.NOT_SCORED)
        return 0
    frozen = frames.get("frozen_m", tiers.MARGIN)
    m = getattr(args, "margin", None)
    for flag, r in tiers.split_flags(frames, frozen if m is None else m, frozen, holdout_sets=holdout_sets).items():
        tag = " [EXPLORATORY]" if r["exploratory"] else ""
        for g in r["gates"]:
            print(f"{g['gate']:8s} {'PASS' if g['passed'] else 'FAIL':5s} {g['value']}  [{flag}]{tag}")
        print(f"{flag}: {'true' if r['ready'] else 'false'}{tag}" + (f" ({r['note']})" if r["note"] else ""))
    return 0


def _battery_ready_r8(args) -> int:
    """R8 split flags from the holdout-2 score frames (`lockbox7_*` and `lmhold2_*` in reports/r8, or `--scores DIR`)."""
    import r8
    return _battery_ready_r7(args, default_scores=r8.OUT, prefixes=("lockbox7", "lmhold2"), holdout_sets=("lockbox7", "lmhold2"))


def cmd_battery_ready(args) -> int:
    import lockbox4
    import lockbox5
    if getattr(args, "round", "r5") == "r7":
        return _battery_ready_r7(args)
    if getattr(args, "round", "r5") == "r8":
        return _battery_ready_r8(args)
    r6 = getattr(args, "round", "r5") == "r6"
    try:
        frames = (lockbox5 if r6 else lockbox4).read_score_frames()
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    rows = (lockbox5 if r6 else lockbox4).gates(frames)
    for r in rows:
        v = "documented" if r["passed"] is None else ("PASS" if r["passed"] else "FAIL")
        print(f"{r['gate']}  {v:10s} {r['criterion']}: {r['value']}")
    ready, failed = lockbox4.battery_ready(rows)
    print(f"BATTERY_READY: {'true' if ready else 'false'}" + (f" (failed: {', '.join(failed)})" if failed else ""))
    return 0


def cmd_mission_replay(args) -> int:
    import mission
    try:
        v = mission.r6_replay()
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(mission.REPLAY_LABEL)
    print(mission.replay_summary(v).round(2).to_string(index=False))
    print(f"{v['cell_id'].nunique()} cells -> {mission.R6_OUT / 'mission_replay.csv'}")
    return 0


def _lm_quote(args, bundle, prof, timings=None) -> tuple:
    """(lm.LMModel or None, tiers.Context) of a mission-predict run: the R7 LM (`lm.load_r7_lm`, None when lm_model.json is missing
    and None without a `generate` phase in the profile: a vision-only mission never reads lm_table.csv) and the `--lm-timing` records,
    with their warnings on stderr like `--timing`'s. `timings` (the `--timing` image records) make a timed model phase calibrated in
    its quote tier."""
    import lm
    import tiers
    warns: list = []
    lmt = lm.load_lm_timing(args.lm_timing, warns) if args.lm_timing else {}
    for w in warns:
        print(f"warning: {w}", file=sys.stderr)
    lm_model = lm.load_r7_lm() if any(ph["kind"] == "generate" for ph in prof["phases"]) else None      # M7: vision-only never touches lm_table.csv
    return lm_model, tiers.quote_context(bundle, timings=timings, lm_model=lm_model, lm_timings=lmt, cpu_mhz=prof["cpu_mhz"])


def _battery_block(args, res: dict):
    """The battery sizing of a composed mission from the --battery-wh / --mah / --volts options (None without any)."""
    import mission
    if args.battery_wh is None and args.mah is None and args.volts is None:
        return None
    sh = res["harness_share"]          # Ruling 15: the board upper band; without a share the Monsoon one (explain says so)
    return mission.battery(res["board_J"] if sh is not None else res["E_J"], args.battery_wh, args.mah, args.volts,
                           args.conv_eff, args.usable, hi_board_J=mission.board(res["hi_J"], sh) if sh is not None else res["hi_J"],
                           margin=args.margin)


def _mission_predict_r7(args) -> int:
    """`mission-predict --bundle r7`: the R7 bundle (`r7freeze.load_bundle`, "R7 bundle not frozen" and exit 1 without a manifest) composed by
    `r7freeze.predict_mission`. `--timing` reads the image records with the quants the frozen rules enable (int8 only when P3-a is met), and
    `--lm-timing` the LM records through the bundle's LM timing calibration (`r7freeze.load_lm_timings`: a missing or changed calibration
    file is an error, never a silent fall back to raw timings); either makes the request "timed". Prints `lockbox4.explain` with the
    bundle's peak model (`--peaks` overrides it)."""
    import calibrated
    import json
    import lm
    import lockbox4
    import mission
    import peaks
    import r7freeze
    try:
        b = r7freeze.load_bundle()
        prof = mission.as_analytics_profile(json.loads(Path(args.profile).read_text()), cpu_mhz=args.cpu_mhz, fan_mode=args.fan,
                                            rig=args.rig, load_kind=args.load_kind, quant=args.quant)
        tim, lmt = {}, {}
        if args.timing:
            warns: list = []
            quants = r7freeze.TIMING_QUANTS if b["rules"]["int8_enabled"] else ("fp32",)
            tim = calibrated.load_timing(args.timing, warns, prefer_mhz=prof["cpu_mhz"], quants=quants)
            for w in warns:
                print(f"warning: {w}", file=sys.stderr)
        if args.lm_timing:
            warns = []
            lmt = r7freeze.load_lm_timings(args.lm_timing, warns, b, args.lm_calibration)
            for w in warns:
                print(f"warning: {w}", file=sys.stderr)
        lm_model = lm.load_r7_lm() if any(ph["kind"] == "generate" for ph in mission.expand_repeats(prof["phases"])) else None
        res = r7freeze.predict_mission(prof, b, timings=tim, request="timed" if (tim or lmt) else "spec", lm=lm_model, lm_timings=lmt)
        bat = _battery_block(args, res)
        pm = peaks.load_peak_model(args.peaks, explicit=True) if args.peaks is not None else b["peak_model"]
        pk = mission.mission_peaks(res, pm)
    except (lockbox4.lb.LockboxError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(lockbox4.explain(res, bat, pk, show_peaks=True))
    return 0


def cmd_mission_predict(args) -> int:
    import json
    import lockbox4
    import lockbox5
    import mission
    if args.bundle == "r7":
        return _mission_predict_r7(args)
    if args.lm_calibration is not None or args.quant is not None:
        print("error: --lm-calibration and --quant belong to the R7 bundle: add --bundle r7", file=sys.stderr)
        return 1
    try:
        prof = mission.as_analytics_profile(json.loads(Path(args.profile).read_text()), cpu_mhz=args.cpu_mhz,
                                            fan_mode=args.fan, rig=args.rig, load_kind=args.load_kind)
        if lockbox5.MANIFEST.is_file():          # the newest frozen bundle: R6 (swap and idle-decay models), else R5
            b = lockbox5.load_bundle()
            over, cal_flags, tim = {}, [], {}
            if args.timing:
                import calibrated
                warns: list = []
                tim = calibrated.load_timing(args.timing, warns, prefer_mhz=prof["cpu_mhz"])
                for w in warns:
                    print(f"warning: {w}", file=sys.stderr)
                keys = sorted({(p["model"], int(p["imgsz"])) for p in mission.expand_repeats(prof["phases"])
                               if p["kind"] in mission.MODEL_KINDS})
                over, notes = calibrated.predict_per_image_calibrated(b["ctx"], keys, prof["cpu_mhz"], tim,
                                                                      calibrated.load_power_model(b["man"]))
                cal_flags = notes["flags"] if over else []
            lm_model, tctx = _lm_quote(args, b, prof, tim)
            res = lockbox5.predict_mission(prof, b["ctx"], b["load_model"], b["swap_model"], b["idle_model"], b["idle"],
                                           b["offsets"], b["share"], per_image_override=over,
                                           train_precisions={b["man"]["fixed"]["precision"]}, lm=lm_model, tier_ctx=tctx)
            res["flags"] = [*res["flags"], *cal_flags]
        else:
            if args.timing:
                raise ValueError("--timing needs the R6 bundle (python lockbox5.py freeze)")
            b = lockbox4.load_bundle()
            lm_model, tctx = _lm_quote(args, b, prof)
            res = lockbox4.predict_mission(prof, b["ctx"], b["load_model"], b["idle"], b["offsets"], b["share"], lm=lm_model,
                                           tier_ctx=tctx)
        bat = _battery_block(args, res)
        import peaks
        pm = peaks.load_peak_model(args.peaks, explicit=args.peaks is not None)
        pk = mission.mission_peaks(res, pm)
    except (lockbox4.lb.LockboxError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(lockbox4.explain(res, bat, pk, show_peaks=True))
    return 0


def cmd_peak_model(args) -> int:
    import data
    import lockbox4
    import peaks
    if args.round == "r7":              # R7: the frozen table's cells + the record v7 LM / camera / radio cells (peaks.build_r7_peak_model)
        if args.out == str(peaks.PEAK_MODEL_CSV):
            print(f"error: --round r7 needs an explicit --out (the committed {peaks.PEAK_MODEL_CSV} stays the pinned R6 model)", file=sys.stderr)
            return 1
        try:
            df = peaks.build_r7_peak_model(data.catalogue(), args.configs, args.out)
        except (ValueError, OSError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(f"R7 peak model -> {args.out}\n{df.to_string(index=False)}")
        return 0
    ids = peaks.train_cell_ids(args.configs, threads=lockbox4.FIXED["threads"], batch=lockbox4.FIXED["batch"])
    cat = data.catalogue()
    cat = cat[cat["cell_id"].isin(ids)]
    missing = sorted(set(ids) - set(cat["cell_id"]))
    if cat.empty:
        print("error: none of the training cells is in the catalogue", file=sys.stderr)
        return 1
    if missing:
        print(f"warning: {len(missing)} training cells not in the catalogue, e.g. {missing[:3]}", file=sys.stderr)
    df = peaks.peak_model(peaks.peaks_table(cat))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"peak model over {cat['cell_id'].nunique()} cells -> {args.out}\n{df.to_string(index=False)}")
    return 0


def cmd_mode_l(args) -> int:
    import data
    import derive
    import pandas as pd
    import deploy
    import mode_l
    import mode_l_models
    import windows
    qc_path = REPORTS / "qc_cells.csv"
    if not qc_path.is_file():
        print(f"error: {qc_path} is missing; run `uv run python cli.py qc` first", file=sys.stderr)
        return 1
    seed = args.seed if args.seed is not None else settings.seed()
    cat = data.catalogue()
    try:
        preds = deploy.load_mode_a_preds(seed=seed)
    except FileNotFoundError as exc:
        print(f"note: probe mode skipped, {exc}", file=sys.stderr)
        preds = None
    rungs = mode_l_models.default_rungs() if not args.smoke else mode_l_models.first_point(
        mode_l_models.default_rungs())
    out = mode_l.run_all(windows.build_windows(cat), windows.build_pmic_windows(cat), cat,
                         derive.derive_all(cat, cache=True), pd.read_csv(qc_path), seed=seed, n_jobs=args.n_jobs,
                         mode_a_pred=preds, out_dir=settings.derived_dir() / "mode_l", rungs=rungs,
                         folds=args.fold)
    for r, m in out["metrics"].items():
        print(f"{r}: whole-cell MdAPE {m['mdape']:.4f}, bias {m['bias_pct']:+.4f}, "
              f"1 s {m['median_ape_1s']:.3f}, 10 s {m['median_ape_10s']:.3f}, "
              f"forward MAE {m['mae_fwd_W']:.3f} W, forward R2 {m['r2_fwd']:.3f}, all-window R2 {m['r2_all']:.3f}")
    print(f"{out['wall_s']:.0f} s -> {settings.derived_dir() / 'mode_l' / (out['run_id'] + '.parquet')}")
    ex = out["lomo"].attrs["excluded"]
    print(f"excluded non-YOLO windows: {ex or 'none'}")
    if out["probe_skipped"]:
        print("probe skipped (no Mode A S-LOMO predictions)")
    else:
        print(f"probe: {len(out['probe'])} rows; Mode A runs {preds.attrs['run_ids']}, "
              f"seed matched {preds.attrs['seed_matched']}")
    return 0


def _energy_check(df, cat) -> str:
    """Kept-window energy vs an independent per-window recomputation from the trace (finite mean x
    n_samples x dt, the same non-finite handling as windows._label), for one counter cell."""
    import json
    from pathlib import Path
    import numpy as np
    import pandas as pd
    import data
    cid = "yolo11n_480_t4_2400_r00"
    cid = cid if cid in set(df["cell_id"]) else df["cell_id"].iloc[0]
    cell = Path(cat.loc[cat["cell_id"] == cid, "path"].iloc[0])
    w = df[df["cell_id"] == cid]
    tr = data.read_trace(cell, ["t_pi_ns", "P_W"])
    dt = 1.0 / json.loads((cell / "alignment.json").read_text())["slip_rate_hz"]
    t, P = tr["t_pi_ns"].to_numpy(), tr["P_W"].to_numpy(dtype=float)
    ends, starts = w["t_end_ns"].to_numpy(), w["t_start_ns"].to_numpy()
    wid = np.searchsorted(ends, t, side="left")
    ok = wid < len(ends)
    ok[ok] = t[ok] > starts[wid[ok]]
    g = pd.DataFrame({"w": wid[ok], "P": P[ok]}).groupby("w")["P"]
    trace_e = float((g.mean() * g.size() * dt * 1000).sum())     # mean skips NaN; imputed for dropouts
    kept = float(w["E_mJ"].sum())
    return (f"{cid}: window E sum {kept:.1f} mJ, trace E {trace_e:.1f} mJ, rel diff "
            f"{abs(kept - trace_e) / trace_e:.3e} ({int((~np.isfinite(P)).sum())} non-finite samples)")


def cmd_windows(args) -> int:
    import time
    import data
    import runlog
    import windows
    t0 = time.perf_counter()
    cat = data.catalogue()
    w = windows.build_windows(cat, force=args.force)
    p = windows.build_pmic_windows(cat, force=args.force)
    wall = time.perf_counter() - t0
    rss_mb = windows._peak_rss_mb()
    a = w.attrs
    print(f"windows: {len(w)} rows from {w['cell_id'].nunique()} cells -> "
          f"{settings.derived_dir() / windows.WINDOWS_CACHE}")
    print(f"pmic windows: {len(p)} rows from {p['cell_id'].nunique()} cells -> "
          f"{settings.derived_dir() / windows.PMIC_CACHE}")
    print(f"dropped (cover_frac < {windows.MIN_COVER}): {a.get('dropped')} of {a.get('n_intervals')} intervals")
    print(f"guarded windows (zero denominator): {a.get('guards')}; by feature {a.get('guards_by_feature')}")
    print(f"not-counted windows (counted == 0, rates set to 0): {a.get('not_counted')}")
    print(f"slip correction: {a.get('slip_corrected')} cells corrected, {a.get('slip_no_pulses')} slip cells "
          f"skipped for lack of sync pulses")
    print("counted / not counted by phase (top 12 phases by windows):")
    by = w.groupby("phase")["counted"].agg(counted="sum", n="size")
    by["not_counted"] = by["n"] - by["counted"]
    print(by.sort_values("n", ascending=False).head(12)[["counted", "not_counted", "n"]].to_string())
    print(f"PMIC read availability fallbacks (t_avail < t_read): windows cells {a.get('pmic_avail_fallback')}, "
          f"pmic cells {p.attrs.get('pmic_avail_fallback')}")
    print(f"min pmic_age_s {w['pmic_age_s'].min():.6f}, NaN pmic_age_s {int(w['pmic_age_s'].isna().sum())}")
    print(f"PMIC pairs per cell (pairs: n windows-cells): {a.get('pmic_pairs')}; pmic {p.attrs.get('pmic_pairs')}")
    print(f"wall time {wall:.1f} s, peak RSS {rss_mb:.0f} MB")
    print(_energy_check(w, cat))
    runlog.append({"command": "windows", "n_windows": len(w), "n_pmic_windows": len(p),
                   "dropped": a.get("dropped"), "guards": a.get("guards"), "wall_s": round(wall, 1),
                   "peak_rss_mb": round(rss_mb)})
    return 0


def cmd_eda(args) -> int:
    import data
    import derive
    import eda
    import pandas as pd
    import runlog
    paths = [REPORTS / "qc_cells.csv", REPORTS / "mode_a_configs.csv"]
    for p in paths:
        if not p.is_file():
            print(f"error: {p} is missing; run `uv run python cli.py qc` and `tables` first", file=sys.stderr)
            return 1
    cat = data.catalogue()
    import eda_trace_write
    der, qc = derive.derive_all(cat, cache=True), pd.read_csv(paths[0])
    cat = data.training_cells(cat)
    md = eda.write_eda_config(cat, der, qc, pd.read_csv(paths[1]), REPORTS)
    md = eda.splice_trace(md, eda_trace_write.write_eda_trace(cat, der, qc, REPORTS))
    (REPORTS / "eda.md").write_text(md)
    figs = sorted((REPORTS / "fig").glob("eda_*.png"))
    print(f"{len(md.splitlines())} lines -> {REPORTS / 'eda.md'}; {len(figs)} figures, "
          f"{sum(f.stat().st_size for f in figs) / 1e6:.2f} MB")
    runlog.append({"command": "eda", "n_figures": len(figs)})
    return 0


def add_derive_args(p) -> None:
    p.add_argument("--force", action="store_true", help="ignore the cache and recompute")


def add_seed_arg(p) -> None:
    p.add_argument("--seed", type=int, help="prefer the Mode A runs with this seed (default: the config.toml seed)")


def add_mission_args(p) -> None:
    p.add_argument("--source", choices=["r4", "r5"], default="r4",
                   help="whose held-out S-LOMO AUTO predictions to replay: R4 (default) or R5 (needs the R5 Mode A runs)")


def add_round_arg(p) -> None:
    p.add_argument("--round", choices=["r5", "r6", "r7", "r8"], default="r5",
                   help="whose score files to evaluate: R5 (lockbox 4 and missions, default), R6 (lockbox 5, AUTO_R6, mission holdout 2), "
                        "R7 (split flags from the lockbox-6 frames in reports/r7/, tiers.py) or R8 (the same flags from the holdout-2 frames "
                        "lockbox7_* / lmhold2_* in reports/r8/)")
    p.add_argument("--scores", help="--round r7 / r8: directory of the score CSVs (default reports/r7, reports/r8)")
    p.add_argument("--margin", type=float, default=None, help="--round r7 / r8: margin M of the gates (default: the frozen M, 0.25); another value "
                                                              "labels the flags exploratory")


def _clock(v: str):
    """--cpu-mhz value: an integer clock in MHz, or `ondemand`."""
    return v if v == "ondemand" else int(v)


def mission_quants() -> tuple:
    import mission
    return mission.GENERATE_QUANTS


def add_mission_predict_args(p) -> None:
    p.add_argument("profile", help="mission profile JSON: the analytics format (rig, cpu_mhz, fan_mode, phases; see "
                                   "mission.validate_profile) or the run-time format of host/missions/*.json (needs --cpu-mhz)")
    p.add_argument("--cpu-mhz", type=_clock, help="clock of a run-time profile: 1500, 2000, 2400 or ondemand")
    p.add_argument("--fan", default="full", help="fan mode of a run-time profile (default full)")
    p.add_argument("--rig", default="nov2026", help="rig of a run-time profile (default nov2026)")
    p.add_argument("--load-kind", choices=["swap", "cold_start"], default="swap",
                   help="what a run-time profile's load phases are: in-process swaps (default) or process cold starts")
    p.add_argument("--timing", action="append", metavar="PATH",
                   help="R7 calibrated tier: an r7-timing-1 file from src/timing.py, or a directory of them (repeatable); a model "
                        "with a timing at its fp32 (model, imgsz) gets measured latency x predicted power, the others stay blind")
    p.add_argument("--lm-timing", action="append", metavar="PATH",
                   help="R7 calibrated LLM tier: an r7-timing-1 file from src/timing.py --task lm, or a folder of them (repeatable); a generate "
                        "phase needs a record at the mission clock with both prefill and decode (or both rates in the profile), "
                        "and P4-c met in lm_model.json; blind LLM quotes stay refused")
    p.add_argument("--bundle", choices=["r6", "r7"], default="r6",
                   help="r6 (default): the newest frozen R6 / R5 bundle; r7: the Phase 7 freeze (reports/r7/frozen/lockbox6_frozen.json), "
                        "with its rules (int8 and ViT support), tiers, Wi-Fi-associated radio missions and calibrated LLM timings")
    p.add_argument("--quant", choices=list(mission_quants()), help="--bundle r7: the LM quant of a run-time profile's generate phases "
                   "(the cell's --quant; fp32 when absent)")
    p.add_argument("--lm-calibration", metavar="JSON", help="--bundle r7: the LM timing calibration for --lm-timing (default: the file "
                   "the freeze recorded, else reports/r7/p7/lm_timing_calibration.json; a file that is not the frozen one is an error)")
    p.add_argument("--battery-wh", type=float, help="battery capacity in Wh (or --mah and --volts)")
    p.add_argument("--mah", type=float, help="battery capacity in mAh (with --volts)")
    p.add_argument("--volts", type=float, help="battery nominal voltage (with --mah)")
    p.add_argument("--conv-eff", type=float, default=0.90, help="DC-DC efficiency, an assumption (default 0.90)")
    p.add_argument("--usable", type=float, default=0.80, help="usable fraction of the capacity, an assumption (default 0.80)")
    p.add_argument("--margin", type=float, default=0.25, help="safety margin on the required battery capacity (default 0.25)")
    p.add_argument("--peaks", metavar="CSV", help="peak model (cli.py peak-model; default reports/r7/peak_model.csv if present)")


def add_peak_model_args(p) -> None:
    import peaks
    p.add_argument("--round", choices=["r6", "r7"], default="r6",
                   help="r6: the R6 training cells of --configs (default); r7: plus the record v7 LM / camera / radio cells (needs --out)")
    p.add_argument("--configs", default=str(REPORTS / "r6" / "mode_a_configs_r6.csv"),
                   help="Mode A config table whose cell_ids are the training cells (default the R6 table)")
    p.add_argument("--out", default=str(peaks.PEAK_MODEL_CSV), help="CSV to write (default reports/r7/peak_model.csv)")


def add_mode_a_args(p) -> None:
    p.add_argument("--label", choices=["monsoon", "board"], default="monsoon",
                   help="target the Monsoon's measured energy and power (default) or the board's, i.e. minus the "
                        "supply harness's I^2 R heat; a board run is recorded with label board and its own table sha")
    p.add_argument("--split", help="one of S-LOMO S-LSO S-LVO S-LCO RANDOM (default: all)")
    p.add_argument("--target", choices=["energy_mJ", "latency_ms", "mean_P_W"], help="default: all three")
    p.add_argument("--seed", type=int, help="default: the config.toml seed")
    p.add_argument("--n-jobs", type=int, default=2, help="outer folds in parallel (default 2)")


def add_mode_l_args(p) -> None:
    p.add_argument("--seed", type=int, help="default: the config.toml seed")
    p.add_argument("--n-jobs", type=int, default=2, help="outer folds in parallel (default 2)")
    p.add_argument("--fold", action="append", help="hold out only this base model (repeatable; default all)")
    p.add_argument("--smoke", action="store_true", help="first grid point of every rung only")


def add_data_sufficiency_args(p) -> None:
    p.add_argument("--profiles", required=True, help="directory of Pi op profiles (the r6ops_d1 timing runs)")
    p.add_argument("--out-dir", help="where learning_curve.csv, row_support.csv and learning_curve.png go (default reports/r7)")
    p.add_argument("--graphs", help="directory of NUC op graphs (default <data root>/r7/opgraph)")
    p.add_argument("--table", help="R6 configuration table (default reports/r6/mode_a_configs_r6.csv)")
    p.add_argument("--seeds", type=int, default=10, help="seeds per k < every-other-model (default 10)")
    p.add_argument("--jobs", type=int, default=1, help="worker processes (default 1; leave a core free)")
    p.add_argument("--reuse-curve", action="store_true", help="keep the learning_curve.csv already in --out-dir, recompute T2-T5 only")


def cmd_data_sufficiency(args) -> int:
    """R7 exploratory: is the LOMO error spread a data-quantity effect? Learning curves, in-sample, support, noise, bootstrap."""
    import pandas as pd
    import data_sufficiency
    import lockbox5
    import opdata
    import settings
    profiles = opdata.load_profiles(args.profiles)
    table = pd.read_csv(args.table or REPORTS / "r6" / "mode_a_configs_r6.csv")
    graphs = args.graphs or settings.data_root() / "r7" / "opgraph"
    man = lockbox5.load_bundle()["man"]["mode_a"]
    m4 = {t: man[f"{t}/M4Physics"]["params"] for t in ("latency_ms", "mean_P_W", "energy_mJ")}
    out = Path(args.out_dir) if args.out_dir else REPORTS / "r7"
    res = data_sufficiency.run_all(profiles, table, graphs, m4, out, seeds=tuple(range(args.seeds)), jobs=args.jobs,
                                    reuse_curve=args.reuse_curve)
    print(data_sufficiency.render(res))
    print(f"exploratory: training data only, no holdout. -> {out}/learning_curve.csv, row_support.csv, learning_curve.png")
    return 0


# name -> (help, handler, optional function adding arguments to the subparser)
def add_opsum_lomo_args(p) -> None:
    p.add_argument("--profiles", required=True, help="directory of Pi op profiles (r7-timing-1 JSON + _ops.csv, searched recursively)")
    p.add_argument("--out", required=True, help="per-row CSV of predictions and APEs")
    p.add_argument("--graphs", help="directory of NUC op graphs <base_model>_<imgsz>.csv (default <data root>/r7/opgraph)")
    p.add_argument("--table", help="R6 configuration table (default reports/r6/mode_a_configs_r6.csv)")
    p.add_argument("--variant", help="M6OpSum variant of opsum_lomo.VARIANTS (default: the picked one, opsum_lomo.PICK)")
    p.add_argument("--variants-out", help="also run every declared variant on the same rows and write their summary table here "
                                          "(R7 Task 8c: reports/r7/opsum_variants.csv)")


def cmd_opsum_lomo(args) -> int:
    """Leave-one-model-out M6OpSum (per-op latency) vs M4Physics on the R6 configurations of the profiled models."""
    import pandas as pd
    import lockbox5
    import opdata
    import opsum_lomo
    import settings
    variant = args.variant or opsum_lomo.PICK
    if variant not in opsum_lomo.VARIANTS:
        print(f"unknown --variant {variant!r}; declared: {', '.join(opsum_lomo.VARIANTS)}")
        return 2
    warns: list = []
    profiles = opdata.load_profiles(args.profiles, warnings_out=warns)
    for w in warns:
        print(f"warning: {w}")
    table = pd.read_csv(args.table or REPORTS / "r6" / "mode_a_configs_r6.csv")
    graphs = args.graphs or settings.data_root() / "r7" / "opgraph"
    m4_params = lockbox5.load_bundle()["man"]["mode_a"]["latency_ms/M4Physics"]["params"]
    if args.variants_out:
        vt = opsum_lomo.run_variants(profiles, table, graphs, m4_params)
        vt.to_csv(args.variants_out, index=False)
        print("variants (exploratory=false), all on the same rows:")
        print(vt[["variant", "m6_mdape", "m6_p90", "m6_maxape", "worst_model", "m4_mdape", "m4_maxape", "criterion_met", "picked"]]
              .to_string(index=False, float_format=lambda v: f"{100 * v:.2f} %"))
        print(f"-> {args.variants_out}")
    rows, s = opsum_lomo.run(profiles, table, graphs, m4_params, opsum_lomo.VARIANTS[variant])
    rows.to_csv(args.out, index=False)
    print(f"opsum-lomo exploratory=false (R6 training configurations, not holdouts); M4Physics params {m4_params}")
    print(f"M6OpSum variant {variant}{' (picked)' if variant == opsum_lomo.PICK else ''}: {s['m6_params']}")
    print(f"{s['n_models']} held-out models, {s['n_rows']} configurations scored, {s['n_skipped']} skipped (no op graph); "
          f"{profiles['profile_id'].nunique() if len(profiles) else 0} profiles")
    for k, name in (("m6", "M6OpSum"), ("m4", "M4Physics")):
        print(f"{name:10s} MdAPE {100 * s[k + '_mdape']:.2f} %  MaxAPE {100 * s[k + '_maxape']:.2f} %")
    print(f"rows without an unseen op class ({s['n_rows_clean']}): M6OpSum MdAPE {100 * s['m6_mdape_clean']:.2f} %  "
          f"MaxAPE {100 * s['m6_maxape_clean']:.2f} %; M4Physics MdAPE {100 * s['m4_mdape_clean']:.2f} %  "
          f"MaxAPE {100 * s['m4_maxape_clean']:.2f} %")
    t4 = opsum_lomo.subset_summary(rows, threads=4)
    print(f"threads-4 subset ({t4['n_rows']} rows): M6OpSum MdAPE {100 * t4['m6_mdape']:.2f} %  MaxAPE {100 * t4['m6_maxape']:.2f} %; "
          f"M4Physics MdAPE {100 * t4['m4_mdape']:.2f} %  MaxAPE {100 * t4['m4_maxape']:.2f} %")
    print(f"{s['n_unseen_rows']} rows of {len(s['unseen_models'])} models have an op class absent from the training profiles "
          f"(costed 0): {', '.join(s['unseen_models']) or 'none'}")
    print(f"training models per fold (median): M6OpSum {s['train_models_m6_median']:.0f} (profiled only), "
          f"M4Physics {s['train_models_m4_median']:.0f} (all other table models)")
    if s["beta_default_folds"]:
        print(f"beta not selectable (no training R6 row at an unprofiled thread count), default 1.0, in {len(s['beta_default_folds'])} "
              f"of {s['n_models']} folds")
    print(f"criterion (median <= {100 * opsum_lomo.MEDIAN_LIMIT:.1f} %, worst <= {100 * opsum_lomo.WORST_LIMIT:.0f} %): "
          f"{'met' if s['criterion_met'] else 'NOT met'} by M6OpSum")
    if len(rows):
        print("worst M6OpSum rows:")
        print(rows.nlargest(5, "m6_ape")[["base_model", "imgsz", "threads", "cpu_mhz", "latency_ms", "m6_pred_ms", "m4_pred_ms"]]
              .to_string(index=False))
    print(f"-> {args.out}")
    return 0


def add_r8_args(p) -> None:
    import r8
    import r8freeze

    r8.add_subcommands(p)
    sub = next(a for a in p._actions if isinstance(a, argparse._SubParsersAction))
    r8freeze.add_freeze_subcommand(sub)
    pp = sub.add_parser("peripheral", help="build the R8 peripheral table (R7 rows + the Block 1d units) from the packaged r8p cells")
    pp.add_argument("--out", default=str(r8.OUT), help=f"output directory (default {r8.OUT})")


def cmd_r8(args) -> int:
    """Run R8 nested-select, exit-checks, or freeze subcommands."""
    if args.r8_cmd == "freeze":
        import r8freeze

        return r8freeze.run_cli_freeze(args)
    if args.r8_cmd == "peripheral":
        import peripheral_r8

        return peripheral_r8.cmd_peripheral(args)
    import r8
    return r8.run_cli(args)


COMMANDS = {
    "catalogue": ("write reports/catalogue.csv and print counts by source and family", cmd_catalogue, None),
    "derive": ("write the derive.parquet cache; print row counts and the worst raw vs derived.json "
               "difference", cmd_derive, add_derive_args),
    "qc": ("apply data-quality rules Q1-Q6 to every cell; write reports/qc_cells.csv and reports/qc.md",
           cmd_qc, None),
    "tables": ("write reports/mode_a_configs.csv (one row per Mode A configuration; needs reports/"
               "qc_cells.csv from `qc`)", cmd_tables, None),
    "splits": ("write analytics/splits/<split>.csv from reports/mode_a_configs.csv; print sha256 per file",
               cmd_splits, None),
    "mode-a": ("nested Mode A evaluation per split and target (--label board: board-level energy and power) -> "
               "derived/mode_a/<run_id>.parquet and runs.jsonl",
               cmd_mode_a, add_mode_a_args),
    "deploy-validate": ("validate the deployment calculator on serve, ondemand, fan and soak cells using the "
                        "latest S-LOMO Mode A runs (the --seed one if present) -> reports/deploy_validation.csv",
                        cmd_deploy_validate, add_seed_arg),
    "mission-validate": ("replay every R4 hooks-off cell as a mission (idle, load, inference, serve) with the mission "
                         "composer and held-out predictions -> reports/r5/mission_validate{,_summary}.csv",
                         cmd_mission_validate, add_mission_args),
    "mission-predict": ("energy of a mission profile (idle, cold_start / load, swap, infer phases) from the newest frozen bundle (R6 "
                        "if lockbox5.py froze one, else R5; --bundle r7: the Phase 7 freeze): per-phase table, total with 90 % band, board "
                        "energy and an optional battery block; run lockbox5.py (or lockbox4.py, lockbox6.py) freeze first",
                        cmd_mission_predict, add_mission_predict_args),
    "peak-model": ("peak / mean power ratios per (family, kind) over the R6 training cells of threads 4, batch 1 (reads their 5 kHz traces; slow) "
                   "-> reports/r7/peak_model.csv, used by mission-predict for peak power and current",
                   cmd_peak_model, add_peak_model_args),
    "mission-replay": ("leave-one-profile-out replay of the swap and idle-decay models on the spent mission cells (exploratory) "
                       "-> reports/r6/mission_replay.csv", cmd_mission_replay, None),
    "battery-ready": ("evaluate gates G0-G6 (docs/battery-ready.md) from the lockbox-4 and mission scores in reports/r5/ (--round r6: "
                      "lockbox-5 and mission-2 scores in reports/r6/, AUTO_R6); prints BATTERY_READY: true|false",
                      cmd_battery_ready, add_round_arg),
    "data-sufficiency": ("exploratory learning curves, in-sample vs LOMO, support, noise and bootstrap of the LOMO errors: is the "
                         "median-to-tail spread a data-quantity effect? -> reports/r7 CSVs + PNG", cmd_data_sufficiency, add_data_sufficiency_args),
    "opsum-lomo": ("leave-one-model-out of the per-op latency model M6OpSum (Pi op profiles in --profiles, NUC op graphs) vs M4Physics on the "
                   "R6 configurations; MdAPE / MaxAPE, exploratory=false -> --out CSV", cmd_opsum_lomo, add_opsum_lomo_args),
    "windows": ("build derived/windows_r2.parquet (100 ms counter windows) and derived/pmic_windows_r2.parquet "
                "(5 s PMIC windows); print drop, guard and memory figures", cmd_windows, add_derive_args),
    "mode-l": ("Mode L ladder (leave one YOLO model out), PMIC-only check and probe mode -> "
               "derived/mode_l/<run_id>*.parquet and runs.jsonl; needs qc_cells.csv", cmd_mode_l, add_mode_l_args),
    "eda": ("write reports/eda.md (sections 1-10: configuration level plus the trace-level sections 6-8 spliced in) and "
            "reports/fig/eda_*.png; needs qc_cells.csv and mode_a_configs.csv", cmd_eda, None),
    "r8": ("R8 nested selection and exit checks (nested-select, exit-checks)", cmd_r8, add_r8_args),
}


COMMANDS.update(cli_report.COMMANDS)
COMMANDS.update(calibrated_check.COMMANDS)
COMMANDS.update(cli_lockbox.COMMANDS)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="cli.py", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    for name, (help_, fn, add_args) in COMMANDS.items():
        sp = sub.add_parser(name, help=help_)
        if add_args:
            add_args(sp)
        sp.set_defaults(fn=fn)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
