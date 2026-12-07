"""R8 runner (Task 10): pre-registration guard, nested selection (N1-N5), exit checks (P8-3), and rules (P8-4).

Reproduces `docs/review/r8-evidence/nested_cv.py` on the R7 tables (`--r7-tables`) or runs the same nested grids on the
R8 training tables (`r8data`), evaluates every P8-3 exit check with inclusive bounds and `N_MIN = 3`, and derives the
P8-4 `rules.json` dict mechanically with zero ad-hoc overrides.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

import deploy
import lm
import lm_r8
import lockbox4
import mission
import mode_a_models as mm
import peaks
import peaks_r8
import r7
import r7freeze
import r8data
import r8models
import r8seen
import soak_r8

HERE = Path(__file__).resolve().parent
PLAN = HERE.parent / "docs" / "superpowers" / "plans" / "2026-12-06-r8-implementation.md"
_DEFAULT_PLAN = PLAN
_PLAN_REL = PLAN.relative_to(HERE.parent).as_posix()
PREREG_HEADING = "## Pre-registered R8 protocol"
PREREG_COMMIT: str = "8529abced68cea05044164388493d86e3a865a07"
OUT = HERE / "reports" / "r8"
EXIT_CHECKS = OUT / "exit_checks.csv"
N_MIN = 3

CRITERIA = ("P3-b", "P3-a_cal", "P3-a", "P4-a", "P4-b", "P4-c", "S-seen", "S-peak", "S-soak")
BOUNDS = {
    "P3-b": 8.0,
    "P3-a_cal": 8.0,
    "P3-a": 10.0,
    "P4-a": 10.0,
    "P4-b": 15.0,
    "P4-c": 5.0,
    "S-seen": 90.0,
    "S-peak": 94.0,
    "S-soak": 3.0,
}
LOWER_CRITERIA = frozenset({"S-seen", "S-peak"})
RULES_SCHEMA = "r8-rules-1"
VIT_FAMILIES = tuple(r7.VIT_FAMILIES)

_CRITERIA_META = {
    "P3-b": {
        "phase": "3",
        "criterion": "nested S-LOMO mean_P_W max APE on ViT families",
        "statistic": "nested S-LOMO mean_P_W max APE (vit, swin, maxvit)",
        "evidence": "r8models.nested_power / r8models.power_exit_stats",
        "note": "fallback: vit_supported = false (ViT families stay capped at wide)",
    },
    "P3-a_cal": {
        "phase": "3",
        "criterion": "nested S-LOMO mean_P_W max APE on int8 rows",
        "statistic": "nested S-LOMO mean_P_W max APE (int8-static, int8-dynamic)",
        "evidence": "r8models.nested_power / r8models.power_exit_stats",
        "note": "fallback: int8_cal_enabled = false (timed int8 quotes refused)",
    },
    "P3-a": {
        "phase": "3",
        "criterion": "blind int8 energy nested S-LOMO MdAPE",
        "statistic": "min(MdAPE(M1Ridge_a1_E2E), MdAPE(M4L_x_nested_RQP)) on int8",
        "evidence": "r8seen.slomo_blind / r8seen.int8_blind_median",
        "note": "fallback: int8_blind_enabled = false (blind int8 refused)",
    },
    "P4-a": {
        "phase": "4",
        "criterion": "LM decode per token nested LOMO max(ms, mJ) MdAPE",
        "statistic": "nested LOMO max(decode_ms MdAPE, decode_mJ MdAPE)",
        "evidence": "lm_r8.nested_lm / lm_r8.lm_p4_stats",
        "note": "fallback: llm_blind_candidate = false (blind LLM refused)",
    },
    "P4-b": {
        "phase": "4",
        "criterion": "LM prefill per token nested LOMO max(ms, mJ) MdAPE",
        "statistic": "nested LOMO max(prefill_ms MdAPE, prefill_mJ MdAPE)",
        "evidence": "lm_r8.nested_lm / lm_r8.lm_p4_stats",
        "note": "fallback: llm_blind_candidate = false (blind LLM refused)",
    },
    "P4-c": {
        "phase": "4",
        "criterion": f"{r7.P4C_LABEL} LLM energy per token",
        "statistic": "MdAPE max(decode, prefill) over cell pairs",
        "evidence": "r8.lm_calibrated / lm_r8.nested_lm",
        "note": f"{r7.P4C_LABEL}; fallback: llm_calibrated_enabled = false (calibrated generate phases refused)",
    },
    "S-seen": {
        "phase": "r8",
        "criterion": "seen-model nested LOCO LOO conformal coverage (K = models)",
        "statistic": "nested LOCO LOO conformal coverage (K = multi-config models)",
        "evidence": "r8seen.nested_loco",
        "note": "fallback: seen_band = max (conformal level 1.0, widens only; C1)",
    },
    "S-peak": {
        "phase": "r8",
        "criterion": "empirical peak coverage of R8 peak model over training cells",
        "statistic": "100 * empirical peak coverage at PEAK_Q = 0.975",
        "evidence": "peaks_r8.build_r8_peak_model / peaks_r8.peak_coverage",
        "note": "fallback: peak_q = 0.985 (one refit and one recheck; miss recorded)",
    },
    "S-soak": {
        "phase": "r8",
        "criterion": "soak model leave-one-long-run-out max APE",
        "statistic": "leave-one-long-run-out max |pred - truth| / truth (%)",
        "evidence": "soak_r8.loo_long_runs / soak_r8.soak_exit_stat",
        "note": "fallback: soak_enabled = false (D3 = B: > 1800 s tiered wide)",
    },
}


def prereg_section(text: str) -> str:
    """Return `PREREG_HEADING` up to (excluding) the next top-level `## ` heading."""
    lines = text.splitlines(keepends=True)
    start = next(
        (i for i, line in enumerate(lines) if line.rstrip("\r\n") == PREREG_HEADING or line.startswith(PREREG_HEADING)),
        None,
    )
    if start is None:
        raise ValueError(f"prereg_section: heading {PREREG_HEADING!r} not found")
    for i in range(start + 1, len(lines)):
        if lines[i].startswith("## "):
            return "".join(lines[start:i])
    return "".join(lines[start:])


def check_prereg(plan_path: Path = PLAN) -> None:
    """Fail closed if the working-tree pre-registration section differs from `PREREG_COMMIT`."""
    p = Path(PLAN if plan_path is _DEFAULT_PLAN else plan_path)
    repo_root = HERE.parent
    try:
        rel = p.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        rel = _PLAN_REL
    try:
        working_sec = prereg_section(p.read_bytes().decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise RuntimeError(
            f"pre-registration check failed for commit {PREREG_COMMIT} and plan {p}: {exc}"
        ) from exc
    try:
        proc = subprocess.run(
            ["git", "show", f"{PREREG_COMMIT}:{rel}"],
            capture_output=True,
            cwd=repo_root,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(
            f"pre-registration check failed for commit {PREREG_COMMIT} and plan {p}: {exc}"
        ) from exc
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"pre-registration check failed for commit {PREREG_COMMIT} and plan {p}: git show failed ({err or proc.returncode})"
        )
    try:
        committed_sec = prereg_section(proc.stdout.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise RuntimeError(
            f"pre-registration check failed for commit {PREREG_COMMIT} and plan {p}: {exc}"
        ) from exc
    if committed_sec != working_sec:
        raise RuntimeError(
            f"pre-registration section drifted from commit {PREREG_COMMIT} in plan {p}"
        )


def header_line(kind: str = "") -> str:
    """First line of every R8 report: `prereg_commit <sha> plan <path>` (plus ` exploratory`)."""
    line = f"prereg_commit {PREREG_COMMIT} plan {PLAN.relative_to(HERE.parent)}"
    return line + (" exploratory" if kind == "exploratory" else "")


def lm_calibrated(cells: pd.DataFrame, lomo_pred: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    """P4-c on the pairs (i, j) of each gated configuration (ported from `r7.lm_calibrated`).

    `yhat_i = j's measured ms per token * config's leave-one-LM-out pred_<phase>_P_W`, `y_i = i's measured mJ per token`.
    """
    key = lm.CONFIG_KEY
    pred = lomo_pred.set_index(key)
    gated = cells[cells["quant"].isin(lm.GATED_QUANTS)] if "quant" in cells.columns else cells
    rows, short = [], []
    for k, grp in gated.groupby(key, sort=True):
        if k not in pred.index:
            continue
        if len(grp) < 2:
            short.append(tuple(k))
            continue
        for i in grp.index:
            for j in grp.index:
                if i == j:
                    continue
                for ph in ("decode", "prefill"):
                    yhat = float(grp.loc[j, f"{ph}_ms_per_token"]) * float(pred.loc[k, f"pred_{ph}_P_W"])
                    y = float(grp.loc[i, f"{ph}_mJ_per_token"])
                    rows.append({
                        **dict(zip(key, k)),
                        "phase": ph,
                        "cell_i": grp.loc[i, "cell_id"],
                        "cell_j": grp.loc[j, "cell_id"],
                        "y_mJ": y,
                        "yhat_mJ": yhat,
                        "ape": abs(yhat / y - 1.0),
                    })
    cols = key + ["phase", "cell_i", "cell_j", "y_mJ", "yhat_mJ", "ape"]
    return pd.DataFrame(rows, columns=cols), short


def _lm_calibrated_stat(cells: pd.DataFrame, lomo_pred: pd.DataFrame) -> dict:
    pairs, short = lm_calibrated(cells, lomo_pred)
    if pairs.empty:
        return {"value": float("nan"), "n": 0, "decode_pct": float("nan"), "prefill_pct": float("nan"), "n_short": len(short)}
    per = {
        ph: (float(100.0 * np.median(pairs.loc[pairs["phase"] == ph, "ape"])) if (pairs["phase"] == ph).any() else float("nan"))
        for ph in ("decode", "prefill")
    }
    val = max(per.values()) if all(np.isfinite(list(per.values()))) else float("nan")
    n = int((pairs["phase"] == "decode").sum())
    return {"value": float(val), "n": n, "decode_pct": per["decode"], "prefill_pct": per["prefill"], "n_short": len(short)}


def _table_row_for(table: pd.DataFrame, model: str, precision: str, imgsz: int, threads: int, mhz: int) -> pd.DataFrame:
    prec_col = "precision" if "precision" in table.columns else "quant"
    m = (
        (table["base_model"].astype(str) == str(model))
        & (table[prec_col].astype(str) == str(precision))
        & (table["imgsz"].astype(int) == int(imgsz))
        & (table["threads"].astype(int) == int(threads))
        & (table["cpu_mhz"].astype(int) == int(mhz))
    )
    return table[m].iloc[:1]


def _compose_m3b_no_soak(
    cat: pd.DataFrame,
    der: pd.DataFrame,
    table: pd.DataFrame,
    seen_model: r8seen.SeenModel,
    unseen_model: r8seen.UnseenBlind,
) -> float:
    m3b_path = HERE.parent / "host" / "missions" / "M3B.json"
    if not m3b_path.is_file():
        return float("nan")
    prof = mission.expand_profile(json.loads(m3b_path.read_text()), 2000, "full", "nov2026", "swap")
    pimg = {}
    for ph in prof["phases"]:
        if ph["kind"] in mission.MODEL_KINDS:
            key = mission.phase_key(ph)
            if key in pimg:
                continue
            row = _table_row_for(table, ph["model"], ph.get("quant", "fp32"), int(ph["imgsz"]), 4, 2000)
            if row.empty:
                return float("nan")
            e = float(seen_model.predict(row)[0])
            t = float(unseen_model.predict_latency(row)[0])
            pimg[key] = mission.PerImage(e, e, e, t, t, t)

    ok = r8data.r8_qc_primary(cat, der)
    idle_tbl = r7freeze.r7_idle_table(cat, der)
    try:
        idle = lockbox4.idle_for(idle_tbl, prof, None)
    except Exception:
        base_w = float(der["baseline_W"].dropna().median()) if len(der) and "baseline_W" in der.columns else float("nan")
        if not math.isfinite(base_w):
            return float("nan")
        idle = mission.Idle(base_w, base_w, base_w)

    loads = {}
    try:
        load_mdl = r7freeze.cold_start_model_r7(cat, der, table, ok)
        for ph in prof["phases"]:
            if ph["kind"] in mission.LOAD_KINDS:
                row = _table_row_for(table, ph["model"], ph.get("quant", "fp32"), int(ph["imgsz"]), 4, 2000)
                if not row.empty:
                    loads[mission.phase_key(ph)] = load_mdl.predict(
                        ph["model"], int(ph["imgsz"]), ph.get("quant", "fp32"), 2000,
                        params=float(row["params"].iloc[0]), weight_bytes=float(row["weight_bytes"].iloc[0]),
                    )
    except Exception:
        for ph in prof["phases"]:
            if ph["kind"] in mission.LOAD_KINDS:
                loads[mission.phase_key(ph)] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    idle_mdl = None
    try:
        _, idle_mdl, *_ = r7freeze.fit_swap_idle_r7(cat, idle_tbl, mission.table_params(table), sources=r8data.R8_MISSION_SOURCES)
    except Exception:
        idle_mdl = None

    res = mission.compose(prof, pimg, loads, idle, None, idle_model=idle_mdl, soak=None)
    return float(res["E_J"])


def _build_long_runs_with_pred(
    cat: pd.DataFrame,
    der: pd.DataFrame,
    table: pd.DataFrame,
    seen_model: r8seen.SeenModel,
    unseen_model: r8seen.UnseenBlind,
) -> pd.DataFrame:
    """Attach `pred_no_soak_J` to each `r8data.long_runs(cat, der)` row using the R8 Mode A models."""
    lr = r8data.long_runs(cat, der)
    if lr.empty:
        return pd.DataFrame(columns=list(soak_r8.RUN_COLS))
    fder = der[der["mode"] == "forward"].drop_duplicates("cell_id").set_index("cell_id") if len(der) else pd.DataFrame()
    cat_by_id = cat.drop_duplicates("cell_id").set_index("cell_id")

    rows = []
    for r in lr.itertuples():
        if r.source == "mission3" and r.run_id == "M3B":
            pred0 = _compose_m3b_no_soak(cat, der, table, seen_model, unseen_model)
        elif r.source == "r8soak" and r.run_id in cat_by_id.index and r.run_id in fder.index:
            c = cat_by_id.loc[r.run_id]
            d = fder.loc[r.run_id]
            feat = _table_row_for(
                table,
                str(c["base_model"]),
                str(c.get("precision", "fp32")),
                int(c["imgsz"]),
                int(c.get("threads", 4)),
                int(c["cpu_mhz"]),
            )
            if feat.empty:
                continue
            pred0 = float(d["n_images"]) * float(seen_model.predict(feat)[0]) / 1000.0
        else:
            continue
        if math.isfinite(pred0) and pred0 > 0:
            rows.append({
                "run_id": r.run_id,
                "truth_J": float(r.truth_J),
                "pred_no_soak_J": pred0,
                "infer_duty": float(r.infer_duty),
                "idle_share": float(r.idle_share),
            })
    return pd.DataFrame(rows, columns=list(soak_r8.RUN_COLS))


def _nested_picks_frame(
    table: pd.DataFrame,
    nest_p: r8models.NestedPower,
    final_p: tuple,
    nest_lm: lm_r8.NestedLM,
    final_lm: tuple,
    nest_loco: r8seen.NestedLoco,
    final_loco: str,
) -> pd.DataFrame:
    rows = []
    for m_out, picked in nest_p.picks:
        rows.append({"grid": "N1", "outer_unit": str(m_out), "pick": str(picked), "final_pick": str(final_p)})
    for m_out, picked in nest_lm.picks:
        rows.append({"grid": "N2", "outer_unit": str(m_out), "pick": str(picked), "final_pick": str(final_lm)})
    fp_t4, pool_list, _ = r8seen.seen_pool(table)
    has_key = "config_key" in fp_t4.columns
    for idx, picked in zip(pool_list, nest_loco.picks):
        unit = str(fp_t4.iloc[idx]["config_key"]) if has_key else f"{fp_t4.iloc[idx]['base_model']}@{idx}"
        rows.append({"grid": "N3", "outer_unit": unit, "pick": str(picked), "final_pick": str(final_loco)})
    return pd.DataFrame(rows, columns=["grid", "outer_unit", "pick", "final_pick"])


def nested_select(
    table: pd.DataFrame,
    lm_table: pd.DataFrame,
    *,
    cat: pd.DataFrame | None = None,
    der: pd.DataFrame | None = None,
    lm_cells: pd.DataFrame | None = None,
    out: str | Path | None = None,
    seed: int = 0,
) -> dict:
    """Run N1-N5 nested selection and soak LOO on R8 training frames; write models/CSVs to `out` when given."""
    del seed  # deterministic nested CV uses no PRNG
    out_dir = Path(out) if out is not None else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        table.to_csv(out_dir / "mode_a_configs_r8.csv", index=False)
        lm_table.to_csv(out_dir / "lm_table_r8.csv", index=False)

    # N1: Mode A power + blind int8 (P3-b, P3-a_cal, P3-a)
    nest_p = r8models.nested_power(table)
    p_stats = r8models.power_exit_stats(nest_p)
    final_power = r8models.select_final(table)

    slomo_df = r8seen.slomo_blind(table, nest_p)
    i8_blind = r8seen.int8_blind_median(slomo_df, table)
    n_i8 = int((table["is_int8"].to_numpy(int) == 1).sum())

    # N3 & N4: seen-model LOCO (S-seen) + unseen blind
    nest_loco = r8seen.nested_loco(table)
    final_loco = r8seen.select_final_loco(table)

    # N2: LM nested LOMO (P4-a, P4-b, P4-c, band_q)
    nest_lm = lm_r8.nested_lm(lm_table)
    p4_stats = lm_r8.lm_p4_stats(nest_lm)
    final_lm = lm_r8.select_final_lm(lm_table)
    band_q = lm_r8.lm_band(nest_lm, lm_table)
    n_lm = int(len(lm_r8._gated_df(lm_table)))

    # P4-c pairs rule on per-cell LM frame
    if lm_cells is None and cat is not None and der is not None and "task" in cat.columns and (cat["task"] == "lm").any():
        lm_cells, _ = r8data.build_r8_lm((cat, der))
    if lm_cells is not None and len(lm_cells):
        lt_gated = lm_r8._gated_df(lm_table)
        lomo_pred = lt_gated[lm.CONFIG_KEY].copy()
        lomo_pred["pred_decode_P_W"] = nest_lm.pred["decode_P_W"]
        lomo_pred["pred_prefill_P_W"] = nest_lm.pred["prefill_P_W"]
        p4c = _lm_calibrated_stat(lm_cells, lomo_pred)
    else:
        p4c = {"value": float("nan"), "n": 0}

    # N5: R8 peak model + S-peak (with FALLBACK_Q refit & recheck whenever S-peak status is not met)
    peak_q = peaks_r8.PEAK_Q
    if cat is not None:
        peak_ids = r8data.peak_cell_ids(cat, der=der) if der is not None else r8data.peak_cell_ids(cat)
        peak_out = out_dir / "peak_model_r8.csv" if out_dir is not None else None
        peak_model, peak_cov = peaks_r8.build_r8_peak_model(cat, peak_ids, q=peaks_r8.PEAK_Q, out=peak_out)
        n_peak = int(peak_model.loc[peak_model["family"] == peaks.POOLED, "n_cells"].sum()) if len(peak_model) else 0
        cov_pct = 100.0 * float(peak_cov) if np.isfinite(peak_cov) else float("nan")
        speak_entry: dict = {"value": cov_pct, "n": n_peak}
    else:
        speak_entry = {"value": float("nan"), "n": 0}
    if _criterion_status("S-peak", speak_entry["value"], speak_entry["n"]) != "met":
        peak_q = peaks_r8.FALLBACK_Q
        if cat is not None:
            _, fb_cov = peaks_r8.build_r8_peak_model(cat, peak_ids, q=peaks_r8.FALLBACK_Q, out=peak_out)
            speak_entry["fallback_value"] = 100.0 * float(fb_cov) if np.isfinite(fb_cov) else float("nan")
            speak_entry["fallback_q"] = peaks_r8.FALLBACK_Q

    # Soak LOO (S-soak)
    soak_state = None
    if cat is not None and der is not None:
        seen_mdl = r8seen.fit_seen(table, final_loco)
        unseen_mdl = r8seen.UnseenBlind().fit(table, slomo_df)
        runs = _build_long_runs_with_pred(cat, der, table, seen_mdl, unseen_mdl)
        if len(runs):
            sm = soak_r8.fit_soak(runs)
            soak_state = sm.state()
            if len(runs) >= N_MIN:
                loo = soak_r8.loo_long_runs(runs)
                soak_entry = {"value": soak_r8.soak_exit_stat(loo), "n": int(len(loo))}
            else:
                soak_entry = {"value": float("nan"), "n": int(len(runs))}
            if out_dir is not None:
                soak_doc = {
                    "schema": "r8-soak-1",
                    "protocol_commit": PREREG_COMMIT,
                    **soak_state,
                    "n_runs": int(len(runs)),
                    "loo_max_ape_pct": soak_entry["value"],
                }
                (out_dir / "soak_model.json").write_text(json.dumps(soak_doc, indent=2) + "\n")
        else:
            soak_entry = {"value": float("nan"), "n": 0}
    else:
        soak_entry = {"value": float("nan"), "n": 0}

    results: dict = {
        "P3-b": {"value": float(p_stats["vit_max_ape_pct"]), "n": int(p_stats["n_vit"])},
        "P3-a_cal": {"value": float(p_stats["int8_max_ape_pct"]), "n": int(p_stats["n_int8"])},
        "P3-a": {"value": float(i8_blind["statistic"]), "n": n_i8},
        "P4-a": {"value": float(p4_stats["P4-a"]), "n": n_lm},
        "P4-b": {"value": float(p4_stats["P4-b"]), "n": n_lm},
        "P4-c": p4c,
        "S-seen": {"value": float(nest_loco.loo_coverage_pct), "n": int(nest_loco.k_models)},
        "S-peak": speak_entry,
        "S-soak": soak_entry,
        "power_variant": [final_power[0], bool(final_power[1]), bool(final_power[2]), float(final_power[3])],
        "qcf_P": float(nest_p.groups["all"]["qcf"]),
        "seen_variant": str(final_loco),
        "qcf_seen": float(nest_loco.qcf_oof_m),
        "lm_combo": [final_lm[0], final_lm[1], bool(final_lm[2])],
        "lm_band_q": float(band_q),
        "peak_q": float(peak_q),
        "soak_model": soak_state,
    }

    if out_dir is not None:
        picks_df = _nested_picks_frame(table, nest_p, final_power, nest_lm, final_lm, nest_loco, final_loco)
        picks_df.to_csv(out_dir / "nested_select.csv", index=False)

        ex_df = exit_checks(results)
        st_map = dict(zip(ex_df["criterion_id"], ex_df["status"]))
        lm_exits = {c: st_map[c] for c in ("P4-a", "P4-b", "P4-c")}
        lm_r8.write_lm_r8_model(
            out_dir / "lm_table_r8.csv",
            final_lm,
            band_q,
            lm_exits,
            PREREG_COMMIT,
            out=out_dir / "lm_r8_model.json",
        )
        (out_dir / "nested_results.json").write_text(json.dumps(results, indent=2) + "\n")

    return results


def _criterion_status(cid: str, val: float, n: int) -> str:
    if not math.isfinite(val) or n < N_MIN:
        return "not evaluable"
    b = BOUNDS[cid]
    ok = (val >= b) if cid in LOWER_CRITERIA else (val <= b)
    return "met" if ok else "not met"


def exit_checks(results: dict) -> pd.DataFrame:
    """Build the P8-3 exit-check DataFrame (`r7.EXIT_COLUMNS`) in `CRITERIA` order."""
    rows = []
    for cid in CRITERIA:
        meta = _CRITERIA_META[cid]
        entry = results.get(cid) if isinstance(results, dict) else None
        if isinstance(entry, dict):
            raw_v = entry.get("value", float("nan"))
            val = float("nan") if raw_v is None else float(raw_v)
            n = int(entry.get("n", 0) or 0)
        else:
            val, n = float("nan"), 0
        status = _criterion_status(cid, val, n)
        note = meta["note"]
        if isinstance(entry, dict) and "fallback_value" in entry and math.isfinite(float(entry["fallback_value"])):
            note = f"{note}; fallback 0.985 coverage {float(entry['fallback_value']):.4f} %"
        rows.append(
            r7.exit_row(
                criterion_id=cid,
                phase=meta["phase"],
                criterion=meta["criterion"],
                statistic=meta["statistic"],
                value_pct=val,
                bound_pct=BOUNDS[cid],
                status=status,
                n=n,
                protocol_ref=f"{cid} (P8-3)",
                evidence=meta["evidence"],
                note=note,
            )
        )
    return pd.DataFrame(rows, columns=r7.EXIT_COLUMNS)


def write_exit_checks(df: pd.DataFrame, out: str | Path | None = None) -> Path:
    """Write `exit_checks` DataFrame to `out` (file path or directory) and return the path."""
    if out is None:
        path = EXIT_CHECKS
    else:
        p = Path(out)
        path = (p / "exit_checks.csv") if (p.is_dir() or p.suffix == "") else p
    path.parent.mkdir(parents=True, exist_ok=True)
    df[r7.EXIT_COLUMNS].to_csv(path, index=False)
    return path


def freeze_rules(exit_checks_df: pd.DataFrame, margin: float = 0.25) -> dict:
    """Apply P8-3 fallbacks mechanically to produce the P8-4 `rules.json` dict."""
    if exit_checks_df is None or not {"criterion_id", "status"} <= set(exit_checks_df.columns):
        raise ValueError("freeze_rules: no exit checks frame (criterion_id, status)")
    ids = exit_checks_df["criterion_id"].astype(str)
    bad = [c for c in CRITERIA if (ids == c).sum() != 1]
    if bad:
        raise ValueError(f"freeze_rules: exit_checks has no single row for {', '.join(bad)}")
    statuses = {c: str(exit_checks_df.loc[ids == c, "status"].iloc[0]) for c in CRITERIA}
    met = {c: s == "met" for c, s in statuses.items()}
    vit_ok = met["P3-b"]
    i8_blind = met["P3-a"]
    return {
        "schema": RULES_SCHEMA,
        "statuses": statuses,
        "int8_cal_enabled": met["P3-a_cal"],
        "int8_blind_enabled": i8_blind,
        "vit_supported": vit_ok,
        "llm_blind_candidate": met["P4-a"] and met["P4-b"],
        "llm_calibrated_enabled": met["P4-c"],
        "fp16_enabled": False,
        "seen_band": "conformal" if met["S-seen"] else "max",
        "peak_q": peaks_r8.PEAK_Q if met["S-peak"] else peaks_r8.FALLBACK_Q,
        "soak_enabled": met["S-soak"],
        "train_precisions": ["fp32", "int8"] if i8_blind else ["fp32"],
        "capped_families": [] if vit_ok else list(VIT_FAMILIES),
        "margin": float(margin),
    }


def add_subcommands(parser: argparse.ArgumentParser) -> None:
    """Register `nested-select` and `exit-checks` subcommands under `dest='r8_cmd'`."""
    sub = parser.add_subparsers(dest="r8_cmd", required=True)

    ns = sub.add_parser("nested-select", help="run R8 nested selection (N1-N5) and write tables/models")
    ns.add_argument("--out", default=str(OUT), help=f"output directory (default {OUT})")
    ns.add_argument("--r7-tables", action="store_true", help="read committed R7 tables instead of the data root")
    ns.add_argument("--seed", type=int, default=0, help="random seed (default 0)")

    ec = sub.add_parser("exit-checks", help="evaluate P8-3 exit checks and write exit_checks.csv")
    ec.add_argument("--in", dest="in_dir", default=str(OUT), help=f"directory containing nested-select outputs (default {OUT})")
    ec.add_argument("--out", default=None, help="output CSV path (default <in>/exit_checks.csv)")
    ec.add_argument("--margin", type=float, default=0.25, help="gate margin (default 0.25)")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="r8.py", description=__doc__.splitlines()[0])
    add_subcommands(p)
    return p


def run_cli(args: argparse.Namespace) -> int:
    """Execute parsed `r8` subcommand arguments (`nested-select` or `exit-checks`)."""
    if args.r8_cmd == "nested-select":
        check_prereg()
        out_dir = Path(args.out)
        if args.r7_tables:
            r7_dir = HERE / "reports" / "r7"
            table = pd.read_csv(r7_dir / "mode_a_configs_r7.csv")
            lm_table = pd.read_csv(r7_dir / "lm_table.csv")
            res = nested_select(table, lm_table, cat=None, out=out_dir, seed=args.seed)
        else:
            r7.check_pins()
            cat, der = r7._inputs()
            table, _ = r8data.build_r8_table((cat, der))
            lm_cells, lm_table = r8data.build_r8_lm((cat, der))
            res = nested_select(table, lm_table, cat=cat, der=der, lm_cells=lm_cells, out=out_dir, seed=args.seed)
        print(
            f"nested-select -> {out_dir} (power={res['power_variant']}, lm={res['lm_combo']}, "
            f"seen={res['seen_variant']}, peak_q={res['peak_q']})"
        )
        return 0

    if args.r8_cmd == "exit-checks":
        check_prereg()
        in_dir = Path(args.in_dir)
        res_path = in_dir / "nested_results.json"
        if res_path.is_file():
            results = json.loads(res_path.read_text())
        else:
            table = pd.read_csv(in_dir / "mode_a_configs_r8.csv")
            lm_table = pd.read_csv(in_dir / "lm_table_r8.csv")
            results = nested_select(table, lm_table, out=in_dir)
        df = exit_checks(results)
        out_path = write_exit_checks(df, args.out or (in_dir / "exit_checks.csv"))
        rules = freeze_rules(df, margin=args.margin)
        print(df[["criterion_id", "value_pct", "bound_pct", "status", "n"]].to_string(index=False))
        print(f"-> {out_path}")
        print("rules:", json.dumps({k: v for k, v in rules.items() if k != "statuses"}, sort_keys=True))
        return 0

    raise ValueError(f"unknown r8 subcommand {args.r8_cmd!r}")


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return run_cli(args)


if __name__ == "__main__":
    sys.exit(main())
