# R8 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement the approved R8 plan (nested-selected Roofline power, SepQuant LM, corrected seen-model conformal, 0.975 peaks, soak lever, calibrated int8) as new R8 modules and host manifests, freeze them before any holdout-2 cell is measured, then score holdout 2 once.

**Architecture:** R8 code lives in new modules (`analytics/r8*.py`, `lm_r8.py`, `peaks_r8.py`, `tiers_r8.py`, `lockbox7.py`, `lmhold2.py`, `host/matrix_r8*.py`); the only edits to existing files are strictly additive (new tuple entries, new keyword arguments whose defaults keep the old behaviour). A nested-selection runner (`r8.py`) reproduces `docs/review/r8-evidence/nested_cv.py` on the R8 training table, writes `reports/r8/exit_checks.csv`, and the freeze applies those exits mechanically (R7 pattern: `r7freeze` / `lockbox6` / `lmhold`). Holdout 2 is measured only after the `r8-frozen` tag and scored once.

**Tech Stack:** Python 3.12 (analytics venv: numpy, pandas, scipy, scikit-learn, joblib, pytest; no torch), host manifests (stdlib + analytics venv), tools venv (torch, torchvision, transformers) for static tables only.

**Spec:** `docs/review/2026-12-06-r8-plan.md` (section "User decisions (2026-12-06) and controller rulings" governs; D5 was rejected). Evidence: `docs/review/r8-evidence/` (`nested_cv.py` is the reference implementation of every nested number below; `rev1_block1a_fill.csv`, `rev1_lm_inventory.csv`, `rev1_holdout2_vision.csv`, `realistic_missions.csv` are the matrix inputs). Style and flow model: `docs/superpowers/plans/2026-12-04-r7-phase7.md`.

Branch: `r8-plan` (this plan) and, for implementation, the guarded clone the controller names. Data: `~/pi-power-data/` is touched only by the lab tasks (15 onwards) and the data-reading commands the tasks name.

Everything above the first `### Task` heading is the Global Constraints, the Review Focus and the pre-registered protocol. Dispatch it with every task.

## Controller rulings on the draft (2026-12-06, before `PREREG_COMMIT`)

- **C1.** The S-seen fallback widens the band to conformal level 1.0 (`seen_band = "max"`). The draft's weighted 0.92 quantile would have narrowed it after a coverage miss.
- **C2.** Task 2's tests import `matrix_r8`, so Task 1 runs before Task 2.
- **C3.** G6 is LM-only (idle, camera, radio, generate), as resolved in Task 2. `run.py --mission` cannot mix image and generate phases, and a `src/` change is out of scope for R8.
- **C4.** The image timing calibration reuses `reports/r7/p7/timing_calibration_p7.json`; only the LM calibration is re-derived.
- **C5.** CNN int8-dynamic is refused by rule (P8-4), whatever the training count. A missed P3-b keeps the ViT cap; adding cells needs a separate ruling before the freeze.

## Global Constraints

- **R6 and R7 stay reproducible.** No change to the behaviour of any existing function, class or constant used by the R6 or R7 bundles, their frozen artifacts or `cli.py battery-ready --round r7`.
  - R8 code goes into new modules, or into strictly additive registrations: a new tuple entry (`data.SOURCES`, `data.HOLDOUT_SOURCES`, `mode_a_models.FAMILY`), a new keyword argument whose default keeps the old behaviour (`tiers.split_flags(holdout_sets=...)`, `tiers.read_score_frames(prefixes=...)`).
  - Check before every commit of Tasks 3–12: `cd analytics && .venv/bin/python cli.py mission-predict ../host/missions/Q1.json --cpu-mhz 2400` prints `total 2398.99 J (0.6664 Wh), 90 % band 2208.20 - 2696.69 J, duration 422.1 s`; `cli.py battery-ready --round r6` still prints G1 FAIL 9.5 %, G2 FAIL 35.5 %, G3 PASS 1.4 %, G4 FAIL (3.18) and `BATTERY_READY: false (failed: G1, G2, G4)`; `cli.py battery-ready --round r7` output is byte-identical to the output recorded before Task 3 in the scratch file `/tmp/r7_battery_before.txt` (`diff` after).
  - Frozen and spent artifacts are read-only: `analytics/reports/r4`–`r7` (including `reports/r7/frozen`, `frozen_llm`, `rerun`), every `*_frozen.json`, pickles, lockbox prediction CSVs, `analytics/static_flops.csv`, `static_flops_r7.csv`, `static_flops_l6.csv`, `static_params_*.csv`, `host/r7_exclusions.json`, `host/p7_exclusions.json`, `host/matrix_v2.py`–`matrix_v8.py`, every `host/missions/` file that exists today, `analytics/lockbox6_static`, `analytics/lockbox6_opgraph`.
- **Suites stay green.**
  - analytics: `cd analytics && .venv/bin/python -m pytest -q -p no:cacheprovider` (about 18 min);
  - host: `cd host && ../analytics/.venv/bin/python -m pytest -q -p no:cacheprovider`;
  - Pi-side: `tools/.venv/bin/python -m pytest -q tests` from the repo root; tools: `cd tools && .venv/bin/python -m pytest -q`.
  - Each task runs its own test file while iterating. The full suites a task touches run once before its commit; Task 3 (shared `data.py`, `mode_a_models.py`) and Task 9 (`tiers.py`) run the full analytics suite; Task 12 (the last code task) runs all four.
- **Commits.** One commit per task, message `R8 Task N: <title>`, ending with the line `Co-Authored-By: Gemini 4 Hydrogen (agy) <noreply@google.com>`; write the message to a file and use `git commit -F <file>`. Never push. Never stage `analytics/runs.jsonl`. Stage files by name, never `git add -A`. After any CLI run, `git status --short`; restore unexpected tracked changes with `git checkout -- <file>`.
- **Training data: post-fix only** (v3 onward; v1, v2 and lockbox 1 are excluded; `data.PREFIX`-style rule of `r7freeze.PREFIX_SOURCES = ("v1", "v2", "lockbox")`). R8 training = the R7 table + lockbox 5 + the absorbed R7 holdouts (lockbox 6, mission 3, LLM holdout, G1–G3; D1) + Block 1 (1a vision fill, 1b qwen3, 1c soak). Holdout 2 (lockbox 7, mission 4, LLM holdout 2) must be disjoint from all of it; Task 2 and Task 3 each have a test that enforces this.
- **Gates unchanged.** M = 25 %; G-cal worst ape ≤ M/2 = 12.5 %; G-blind worst ape ≤ M = 25 %; G-band coverage ≥ 80 % and median half-width ≤ M/3 = 8.33 %; G-peak coverage ≥ 90 %; at least `N_MIN = 3` rows per gate, else not evaluable, which counts as not met. Flags `BATTERY_READY_{CALIBRATED,CORE,VIT,LLM}` are printed by `cli.py battery-ready --round r8`. D5 was rejected: no limit is raised.
- **Bands.** Every band and conformal scale uses `mode_a.conformal_halfwidth(resid, weights, alpha=0.1, n_folds=K)` (level `min(1, 0.9 * (1 + 1 / K))`). K = the number of exchangeable units: held-out models for S-LOMO / LOCO (23 for the seen-model regime on the R7 table), LM stems for the LM band, never the 5 random folds of the R7 seen regime (that was the bug). A P90 or any other quantile is never substituted for a band.
- **Pre-registration.** The section "Pre-registered R8 protocol" below is fixed by this plan's commit (its full SHA is `PREREG_COMMIT`, recorded by Task 10). Task 10 adds a test that keeps the section at HEAD byte-identical to the same section at `PREREG_COMMIT`. Every model and variant choice is made by nested selection, by the repo runner (`r8.py nested-select`), on training data only, before the freeze. A missed exit check applies its fallback mechanically; no task changes a holdout, rule, bound, grid or candidate after seeing an R8 number. A change to the protocol section needs a controller ruling before the freeze whose reason does not depend on any R8 result.
- **Freeze-before-measure.** No holdout-2 cell is measured before the `r8-frozen` tag exists. The holdout-2 Pi timing records finish at least 24 h before the first holdout-2 Monsoon cell (P7-2); Task 12's scorer labels every timed row with its `p7_2_status` and the freeze refuses a timing set younger than 24 h at the planned start.
- **Report wording (Ruling 111).** The `lockbox7.md` and `lmhold2.md` headers say what is true: "holdout cells measured after the freeze (tag r8-frozen, commit <sha>)". No fixed sentence written for another case (sealed measurement, measured-before-freeze) may appear in them; a test greps both reports for the R7 sealed-measurement wording and finds none.
- **Data and CLIs.** `~/pi-power-data/**` is read-only except the derive cache (`settings.derived_dir()`), the Block 1 and holdout-2 folders the lab tasks create, and `~/pi-power-data/r8/timing/` (Task 16). Tasks 1–12 never read it except where a step names a command that does (none does before Task 17: `cli.py r8 ...` reads it only when the controller runs it), and their tests use synthetic fixtures or committed CSVs under `analytics/reports/`. Never run: `cli.py catalogue`, `qc`, `tables`, `splits`, `deploy-validate`, `mission-validate`, `mission-replay`, `eda`, `data-sufficiency`, `opsum-lomo`, `peak-model`; `table` / `mode-a` of `r4.py`–`r7.py`; every `r7.py` subcommand; `freeze` / `score` of `lockbox2.py`–`lockbox6.py` and `lmhold.py`. `r8.py freeze` and `lockbox7.py` / `lmhold2.py` `freeze` / `score` run only in Tasks 18 and 21. No ssh, no network, no Monsoon in Tasks 1–13. Tests monkeypatch output folders to `tmp_path`.
- **Environments.** analytics code never imports torch. Host code runs under `../analytics/.venv/bin/python` (the host venv has no pytest, numpy or pandas on the NUC: never `uv run`). Tools run under `tools/.venv/bin/python`. Follow the code style: module docstrings that say why, dense comments, type hints, no new third-party dependency.
- **Names.** Sources (catalogue `source` = data folder): `r8a`, `r8lm`, `r8soak` (training) and `lockbox7`, `mission4`, `lmhold2` (holdout). Cell-id prefixes equal the source names. Short model names come from `tools/flop_count.py` `KEYS`; LM names from `lm.bare_name`. Every markdown report starts with `r8.header_line()` (prereg commit, this plan's path, "exploratory" when it is).
- **Lab rules (orchestrator only, never agy).** One Pi 5 unit; no ssh to the Pi while Monsoon cells run; Wi-Fi off except in radio cells (`--allow-wifi`, sink only through the access point, never the EliteBook 192.168.0.11); the 3.3 V rail gate runs before every cell; deploy by pushing `nuc-main` to both lab machines, never mid-run; the user restarts the Monsoon recorder around 2026-12-11 21:00, between blocks (n_total stall check).
- **Committed outputs.** Every file a later task reads is generated by the task that creates it and committed in its commit:

  | file | written by | committed by |
  |---|---|---|
  | `host/matrix_r8.py`, `data/hf_configs/qwen3-0.25b.json`, README row | hand / `rev1_audit.py` dict | Task 1 |
  | `host/matrix_r8h.py`, `host/missions/{M4A,M4B,M4C,M4L,M4V,G4,G5,G6}.json`, `data/hf_configs/{llama-250m,qwen2-700m,qwen3-430m,gemma3-550m}.json` | `matrix_r8h.py --write-profiles` / hand | Task 2 |
  | `host/timing_specs/r8_*.csv`, `analytics/lockbox7_static/*.csv`, `static_flops_l7.csv`, `static_params_l7.csv`, `lockbox7_opgraph/*.csv`, `tools/flop_count.py` KEYS entries | `timing_runs.py specs-r8`, tools | Task 2 |
  | `analytics/reports/r8/{mode_a_configs_r8,lm_table_r8,nested_select,exit_checks}.csv`, `lm_r8_model.json`, `peak_model_r8.csv`, `soak_model.json`, `lm_timing_calibration.json` | `cli.py r8 nested-select`, `exit-checks`, `lm-calibrated-check` | Task 17 (controller) |
  | `analytics/reports/r8/frozen/*`, the PROTOCOL.md R8 amendment | `cli.py r8 freeze` | Task 18 (tag `r8-frozen`) |
  | `analytics/reports/r8/lockbox7*.csv`, `lmhold2*.csv`, `lockbox7.md`, `lmhold2.md`, `battery_ready.txt` | `lockbox7.py score`, `lmhold2.py score`, `cli.py battery-ready --round r8` | Task 21 |

## Review Focus

The five failure modes most likely to bite that no existing R7 test exercises. Each has a named test in the task that owns the code.

1. **Holdout leakage through aliases.** A holdout-2 configuration that equals a training row once short names, quant strings or `int8` / `int8-static` / `int8-dynamic` spellings are normalised (e.g. `resnext101x64` fp32 vs the absorbed `resnext101` int8; `swins` 288 int8d vs Block 1a `swins` 224). Tests: `test_holdout2_disjoint_from_training_by_normalised_key` (Task 2: key `(short, imgsz, mhz, quant)` against the R7 table, the R7f table, lockbox 6, Block 1a, Block 1b stems, soak cells) and `test_r8_table_refuses_a_holdout2_cell` (Task 3).
2. **Conformal K.** The seen-model band must use K = held-out models (23), and a fixture whose row count differs from its model count must change the answer if rows are used instead (K = 93 rows gives level 0.9 x (1 + 1/93), K = 23 gives 0.9 x (1 + 1/23)); K = 5 saturates the level at 1.0 and picks the largest residual. Tests: `test_seen_band_uses_models_not_rows_or_folds` (Task 5), `test_lm_band_k_is_the_stem_count` (Task 6).
3. **Nested-selection leakage.** The variant chosen for outer model m must be independent of m's targets (perturb m's y by x10: same pick) and the final fit must use all training rows with the picked variant only. Tests: `test_outer_pick_ignores_the_held_out_model` (Task 4), the LM twin in Task 6, and the LOCO twin in Task 5.
4. **Tier precedence for int8 and ViT.** Calibrated int8-static on a CNN, calibrated int8-dynamic on ViT/Swin, refused int8-dynamic on a CNN (no training rows), blind int8 refused unless P3-a, ViT cap lifted only for calibrated rows when P3-b is met, fp16 refused always. A full request matrix test in Task 9 (`test_tier_matrix_r8`) with both outcomes of each exit.
5. **R6/R7 reproducibility under additive edits.** `data.HOLDOUT_SOURCES` grows by three names, `mode_a_models.FAMILY` by seven models, `split_flags` and `read_score_frames` by defaulted keywords; `Q1` must still print 2398.99 J and every R7 output stay byte-identical. Tests: `test_r7_defaults_unchanged` (Task 3: pins the old tuples as prefixes of the new ones), `test_split_flags_default_holdout_sets_unchanged` (Task 9), the Q1 and `battery-ready` checks in Task 12.

Other rules with their own tests: the peak rule at the 14 / 15 cell boundary and quantile method (Task 7), the P7-2 24 h label (Task 12), the 1800 s scope bound when D3 falls back to B (Tasks 8 and 11).

## Pre-registered R8 protocol

These rules are fixed by this plan's commit, before any R8 exit number exists. The freeze applies them mechanically; the scorer computes exactly what they say. IDs P8-1 … P8-7 are the references used in every R8 report. APE is |ŷ / y − 1|. A gate or exit is **met** when its unrounded statistic satisfies its bound (inclusive) and its row count is at least `N_MIN = 3`.

### P8-1. Training table

- Mode A table `R8_TABLE` = the R7 frozen table rule (`r7freeze.build_frozen_table`: R7 table + lockbox 5) + lockbox 6 (20 configurations; the int8 rows are `int8-static` L07, L08, L14 and `int8-dynamic` L10, L12, L19, L20) + Block 1a (`r8a`, 24 configurations x 2). Threads 4, batch 1, pinned clock, fan full, hooks off, QC-primary cells only, `precision_bytes=True`, `share_basis="total"`.
- LM table = the 52 R7 record configurations (50 gated: fp32 and int8-dynamic) + the absorbed LLM holdout (stems `danube3-500m`, `llama-160m`, `qwen3-0.6b`, `gemma-3-1b`: configurations H01–H12) + Block 1b (`r8lm`). Training stems: 10 (`smollm2-135m`, `smollm2-360m`, `gemma-3-270m`, `qwen2.5-0.5b`, `tinyllama-1.1b`, `danube3-500m`, `llama-160m`, `qwen3-0.6b`, `gemma-3-1b`, `qwen3-0.25b`). bf16 stays exploratory and enters no fit.
- Mission-side training: missions 1, 2 (swap / idle), mission 3 (M3A, M3B, M3C), G1–G3 and the two soak cells (P8-3 E9). Peak training cells: the R7 peak cells + Block 1 + lockbox 6 / lmhold cells (per-cell ratios, `peaks_r8`).
- Pre-fix sources (`v1`, `v2`, `lockbox`) and every holdout-2 source (`lockbox7`, `mission4`, `lmhold2`) never enter any fit; `r8data.check_r8_table` raises on either.

### P8-2. Candidate grids (nested selection, `r8.py nested-select`)

The reference implementation is `docs/review/r8-evidence/nested_cv.py`; the repo runner must reproduce its numbers on the 153-row R7 table (Task 4–6 reproduction tests) and then run on `R8_TABLE`.

| id | what | grid | nested structure | criterion |
|---|---|---|---|---|
| N1 | Mode A `mean_P_W` | 23 variants: `("M4", log=False, weighted=True, a)` for a in {0.1, 1, 10}; `(ai0, log, not log, a)` for ai0 in {RQ10, RQ20} (`ai/(ai+ai0)`), log in {False, True}, a in {0.1, 0.3, 1, 3, 10} | outer S-LOMO over base models, inner S-LOMO over the remaining models (35 x 34 on the R7 table) | `mode_a._balanced` of per-model arrays |
| N2 | LM decode / prefill / power | 12 combinations: decode in {L1, SepQ_const, SepQ_L} x prefill in {L1, wbs} x `seq_pwr` in {False, True} | outer leave-one-LM-out, inner leave-one-LM-out over the rest (10 x 9 on R8_TABLE) | balanced mean mJ per token (decode + prefill phase cells) |
| N3 | seen-model energy | 9 variants: `LOCO_raw_energy` and `LOCO_lat_x_pwr` with a in {0.1, 1, 10}; `LOCO_M1Ridge` with a in {0.01, 0.1, 1} | outer leave-one-config-out over the fp32 t = 4 rows of models with >= 2 configurations, inner leave-one-config-out over the rest | MdAPE |
| N4 | unseen blind energy | `M1Ridge_fp32only`, a = 1.0, fitted on fp32 rows (no grid) | S-LOMO | n/a |
| N5 | peaks | `PEAK_Q = 0.975`, `MIN_FAMILY_CELLS = 15`, from per-cell ratios | none (fixed) | n/a |

### P8-3. Exit checks (`reports/r8/exit_checks.csv`, statuses `met` / `not met` / `not evaluable`) and fallbacks

| id | statistic and bound | group / n | on a miss (applied mechanically by `r8.freeze_rules`) |
|---|---|---|---|
| P3-b | nested S-LOMO `mean_P_W` max APE <= 8.0 % | ViT families (vit, swin, maxvit), all rows | `vit_supported = false`: ViT families stay capped at `wide` for every request, timed or not (as R7). The extra-cell option of the spec is not mechanical and needs a controller ruling before the freeze. |
| P3-a_cal | nested S-LOMO `mean_P_W` max APE <= 8.0 % | int8 rows (int8-static and int8-dynamic) | `int8_cal_enabled = false`: timed int8 quotes refused (Ruling 34 as in R7). |
| P3-a | blind int8 energy: nested S-LOMO median APE <= 10.0 %, statistic = the smaller median of `M1Ridge_a1_E2E` and `M4L_x_nested_RQP` | int8 rows | `int8_blind_enabled = false` (expected): blind int8 refused. |
| P4-a | LM decode per token, nested leave-one-LM-out median APE of ms and of mJ, each <= 10.0 % (the larger is the statistic) | gated LM rows | `llm_blind_candidate = false`: blind LLM refused. |
| P4-b | LM prefill per token, same, <= 15.0 % | gated LM rows | `llm_blind_candidate = false`. |
| P4-c | calibrated LM (repeat-latency surrogate, `r7.phase4` pairs rule) max(decode, prefill) median APE <= 5.0 % | gated LM rows | `llm_calibrated_enabled = false`: calibrated generate phases refused. |
| S-seen | seen-model nested LOCO: leave-one-model-out coverage of the conformal band (K = models) >= 90 % | fp32 t = 4 models with >= 2 configurations | `seen_band = "max"`: the band widens to the largest model-level absolute log residual (conformal level 1.0), nothing else changes. A fallback only ever widens a band (controller ruling C1). |
| S-peak | empirical peak coverage of the final peak model over the R7 + Block 1 training cells (fraction of (cell, kind) whose `r_max_1ms` ratio is <= the model's) >= 94 % | per (family, kind) pooled | `peak_q = 0.985`: one refit and one recheck; the 0.985 table stays whatever the recheck says, and the miss is recorded. |
| S-soak | soak model leave-one-long-run-out: max absolute signed error of the predicted run energy <= 3.0 % | long runs: M3B (2082 s) and the two 35-min soak cells | `soak_enabled = false` (D3 = B): any mission longer than `deploy.SOAK_RAMP_S = 1800 s` is tiered `wide` with reason "longer than 30 min (D3 = B)" and M4L is scored exploratory. |

### P8-4. Rules (`rules.json`, schema `r8-rules-1`)

`statuses` (every id of P8-3, exactly one row each, else ValueError), `int8_cal_enabled`, `int8_blind_enabled`, `vit_supported`, `llm_blind_candidate = P4-a and P4-b`, `llm_calibrated_enabled = P4-c`, `fp16_enabled = false`, `seen_band` in {conformal, max}, `peak_q`, `soak_enabled`, `train_precisions` (`["fp32"]` plus `"int8"` when `int8_blind_enabled`), `capped_families` (`[]` when `vit_supported`, else `["vit", "swin", "maxvit"]`), `margin = 0.25`. Tier rules (`tiers_r8.tier_of_r8`), in this precedence: refuse rules (threads != 4, batch != 1, fp16, LM rules of R7); int8 rules (int8-static only for non-ViT families, int8-dynamic only for ViT families, so CNN int8-dynamic is always refused: the two lockbox-6 rows (alexnet, vgg11) train the power model but are too few to unlock a quote; a timed int8 request needs `int8_cal_enabled`; an untimed one needs `int8_blind_enabled`; the (family, quant) pair must occur in the training table); ViT cap (`capped_families`, wide, after the refuse rules, before calibrated); calibrated (valid timing record); blind-supported rules of R7 (family, novelty, MACs range, op classes, >= 99 % trained flops); wide.

### P8-5. Holdout 2 (named now; every configuration x 2 repeats)

- **Vision, 24 configurations = 48 cells** (`lockbox7`, ids `L7-C01`…, run order shuffled per round): `C01`–`C10` and `T01`–`T10` exactly as `docs/review/r8-evidence/rev1_holdout2_vision.csv` (all fp32, with its concrete fallbacks) plus four timed-only calibrated int8 configurations. The int8 rows are chosen disjoint from training by `docs/review/r8-evidence/check_int8_holdout2.py` (checked against the R7 table, the R7f table, lockbox 6, Block 1a and the fp32 holdout-2 rows):

  | id | group | model (run string) | imgsz | MHz | quant | fallback if unrunnable |
  |---|---|---|---|---|---|---|
  | I01 | core | `shufv2x15` (`torchvision:shufflenet_v2_x1_5`) | 224 | 2400 | int8-static | `shufv2x05` 224 2400 int8-static |
  | I02 | core | `resnet50` (`torchvision:resnet50`) | 288 | 2000 | int8-static | `resnet18` 288 2000 int8-static |
  | I03 | vit | `swins` (`torchvision:swin_s`) | 288 | 2000 | int8-dynamic | `swint` 320 2000 int8-dynamic |
  | I04 | vit | `vitb32` (`torchvision:vit_b_32`) | 320 | 2000 | int8-dynamic | `vitb32` 256 2000 int8-dynamic |

  I01–I04 are timed-only rows: Pi timing records exist for them (Task 16) and their `spec` request is refused by the rules, so they enter G-cal only. The fallbacks are used only when the Pi cannot build or run the primary one, recorded in `host/r8_holdout2_changes.md` before the freeze, never after.
- **LLM holdout 2, 10 configurations = 20 cells** (`lmhold2`; 4 unseen stems, `gen 32`, threads 4; fp32 at 2400 MHz is the hot class as in `matrix_v8.is_hot`):

  | id | stem | quant | seq | MHz |
  |---|---|---|---|---|
  | H21 | llama-250m | fp32 | 256 | 2400 |
  | H22 | llama-250m | int8-dynamic | 128 | 2000 |
  | H23 | qwen2-700m | fp32 | 256 | 2400 |
  | H24 | qwen2-700m | int8-dynamic | 256 | 1500 |
  | H25 | qwen2-700m | fp32 | 128 | 2000 |
  | H26 | qwen3-430m | fp32 | 256 | 2000 |
  | H27 | qwen3-430m | int8-dynamic | 256 | 2400 |
  | H28 | qwen3-430m | fp32 | 128 | 1500 |
  | H29 | gemma3-550m | fp32 | 256 | 2400 |
  | H30 | gemma3-550m | int8-dynamic | 128 | 2000 |

  The stems are `data/hf_configs/{llama-250m,qwen2-700m,qwen3-430m,gemma3-550m}.json` with the shapes of `rev1_lm_inventory.csv` (llama-250m: L24 H896 nh14 nkv7 I2304 hd64 V49152; qwen2-700m: L28 H1152 nh18 nkv3 I4608 hd64 V151936; qwen3-430m: L24 H896 nh14 nkv7 I2816 hd128 V151936; gemma3-550m: L22 H896 nh8 nkv2 I3584 hd256 V262144; all tied embeddings), `params_M` 250.5 / 707.8 / 433.4 / 547.8.
- **Mission 4, 8 profiles** (3 repeats each = 24 cells; all contain a radio phase, so they run in Wi-Fi sessions with `--allow-wifi`; groups: `m4-radio` = M4A, M4B, M4C, M4V (12 cells, source `mission4`), `m4l` = M4L (3 cells, source `mission4`), `lmgen2` = G4, G5, G6 (9 cells, source `lmhold2`, scored with the LLM holdout as G1–G3 were)):

  | profile | MHz | nominal s | cell | content |
  |---|---|---|---|---|
  | M4A | 2400 | 600 | image, yolo11n 640 fp32 | security camera: idle, camera, radio tx, yolo11n bursts |
  | M4B | 2000 | 480 | image, convnextt 320 fp32 | defect classifier: idle, camera, radio, convnextt bursts |
  | M4V | 2000 | 480 | image, swint 288 fp32 | scene classifier (ViT family): idle, camera, radio, swint bursts |
  | M4C | 1500 | 900 | image, mbv3l 224 fp32 | wildlife monitor, 65 % idle: idle, camera, radio, mbv3l bursts |
  | M4L | 2400 | 2160 | image, yolo11s 640 fp32 | 36-min patrol (> 1800 s): idle, camera, radio, yolo11s bursts |
  | G4 | 2400 | 360 | lm, qwen3-430m int8-dynamic s256 g64 | interactive assistant: idle, 6 generate requests, radio |
  | G5 | 2400 | 420 | lm, gemma3-550m fp32 s256 g96 | batch RAG: idle, 3 generate requests, radio |
  | G6 | 2000 | 300 | lm, qwen2-700m fp32 s128 g64 | field report: idle, camera, radio, generate (see the G6 note in Task 2) |

  Energy shares and half-widths of `realistic_missions.csv` are the design targets, not tested values. Nominal durations are tested (`mission_est_r8h` within 5 %).

### P8-6. Scoring

Holdout 2 is scored once, by `lockbox7.py score` (vision and missions M4*), `lmhold2.py score` (LLM configurations and G4–G6) and `cli.py battery-ready --round r8`, with `tiers.split_flags` semantics unchanged (G-cal on timed calibrated rows, G-blind on spec blind-supported rows per group, G-band on missions, G-peak on peak cells; roles `gated` / `exploratory` decided by the frozen tier). `BATTERY_READY_LLM` is expected to fail on G-band (LM band at K = 10 stems is about 33.8 %); the plan does not try to change that. Blind G4 and G5 are quoted and scored as they are.

### P8-7. Order

Block 1 measured (lab, Task 15) -> holdout-2 Pi timing day, Pi only, finished >= 24 h before the first Block 2 cell (Task 16) -> ingest, `nested-select` and exit checks, review rounds (Task 17; may overlap Task 16 on the NUC) -> PROTOCOL amendment text (Task 13) -> freeze and tag `r8-frozen` (Task 18) -> recorder restart (user) -> Block 2 (Task 19) -> packaging (Task 20) -> score once (Task 21). The Pi timing records feed the calibrated predictions of the freeze, so they precede it; they are not Monsoon cells and are not holdout measurements.

## File Structure

| file | status | responsibility |
|---|---|---|
| `host/matrix_r8.py` | create (T1) | Block 1 manifests: groups `r8a` (48 cells), `r8lm` (26), `r8soak` (2); ids, frames, timeouts, soak args |
| `data/hf_configs/qwen3-0.25b.json`, `README.md` row | create / modify (T1) | the new training LM stem |
| `analytics/tests/test_r8_configs.py` | create (T1) | shape and parameter checks of the new training stem |
| `host/matrix_r8h.py` | create (T2) | holdout-2 manifests (`l7`, `lmh2`, `m4-radio`, `m4l`), mission-4 profiles, disjointness registry, `missing_static` |
| `data/hf_configs/{llama-250m,qwen2-700m,qwen3-430m,gemma3-550m}.json`, `README.md` rows | create / modify (T2) | the four holdout-2 stems |
| `host/missions/{M4A,M4B,M4C,M4L,M4V,G4,G5,G6}.json` | create (T2) | mission-4 profiles (written by `matrix_r8h.py --write-profiles`) |
| `host/timing_runs.py` | modify, additive (T2) | `R8_SETS`, `build_r8_specs`, `specs-r8` subcommand; `build_p7_specs` untouched |
| `host/timing_specs/r8_*.csv` | create (T2) | `images`, `images_subs`, `missions`, `lm_holdout2`, `lm_calib` specs |
| `tools/flop_count.py` | modify, new `KEYS` entries only (T2) | new base-model names of holdout 2 |
| `analytics/lockbox7_static/`, `static_flops_l7.csv`, `static_params_l7.csv`, `lockbox7_opgraph/` | create (T2) | static features and op graphs of holdout-2 and fallback configurations |
| `analytics/data.py` | modify, additive (T3) | `SOURCES` += r8a, r8lm, r8soak, lockbox7, mission4, lmhold2; `HOLDOUT_SOURCES` += lockbox7, mission4, lmhold2 |
| `analytics/mode_a_models.py` | modify, additive (T3) | `FAMILY` += seven holdout-2 models |
| `analytics/r8data.py` | create (T3) | R8 sources, table builders (Mode A, LM, mission, peak cells, soak runs), guards, disjointness |
| `analytics/r8models.py` | create (T4) | ridge helpers, `roofline_qshare_design`, `PowerR8`, the 23 variants, nested S-LOMO selection |
| `analytics/r8seen.py` | create (T5) | seen-model LOCO (N3), unseen blind energy (N4), conformal at K = models, blind per-group bands |
| `analytics/lm_r8.py` | create (T6) | SepQuant / wbs / seq-power LM model, 12-combination nested LOMO, `lm_r8_model.json` with refit check |
| `analytics/peaks_r8.py` | create (T7) | per-cell peak ratios, `PEAK_Q = 0.975`, `MIN_FAMILY_CELLS = 15`, coverage check |
| `analytics/soak_r8.py` | create (T8) | duty-weighted soak factor and long-idle term, leave-one-long-run-out |
| `analytics/tiers.py` | modify, additive (T9) | `split_flags(holdout_sets=...)`, `read_score_frames(prefixes=...)` |
| `analytics/tiers_r8.py` | create (T9) | `tier_of_r8`, `tier_context_r8`, R8 rules |
| `analytics/r8.py` | create (T10) | pre-registration guard, `nested-select`, `exit-checks`, `freeze_rules`, report headers |
| `analytics/cli.py` | modify, additive (T10, T12) | `r8` subcommands; `battery-ready --round r8` |
| `analytics/r8freeze.py` | create (T11) | `R8Ctx`, blind and calibrated per-image quotes, mission composer, freeze (frozen predictions, manifest sha256, pins) |
| `analytics/lockbox7.py`, `analytics/lmhold2.py` | create (T11 freeze, T12 score) | holdout-2 freeze entry points and scorers (reuse `lockbox6` / `lmhold` frame helpers) |
| `analytics/tests/test_r8_*.py`, `test_lockbox7.py`, `test_lmhold2.py`, `host/tests/test_matrix_r8*.py` | create | tests, one file per module |
| `analytics/reports/r8/protocol_amendment.md` | create (T13, orchestrator) | the PROTOCOL.md R8 amendment text the freeze appends |

## Task overview, sizes and parallelism

| # | task | size | depends on | runs in parallel with |
|---|---|---|---|---|
| 1 | Host Block 1 (training fill): `matrix_r8.py`, `qwen3-0.25b` | M | none | 3–9 |
| 2 | Host holdout 2, mission-4 profiles, timing specs, static tables | L | 1 (its tests import `matrix_r8`) | 3–9 |
| 3 | R8 data layer (`r8data.py`, additive `data.py` / `FAMILY`) | M | none (names only) | 1, 2, 4–9 |
| 4 | Power model (Roofline + q_share) and nested N1 | M | none | 3, 5–9 |
| 5 | Seen-model regime and unseen blind energy | M | none | 3, 4, 6–9 |
| 6 | LM R8 model | L | none | 3–5, 7–9 |
| 7 | Peak model R8 | S | none | 3–6, 8, 9 |
| 8 | Soak model | S | none | 3–7, 9 |
| 9 | Tiers R8 | M | none (rules are plain dicts) | 3–8 |
| 10 | `r8.py` runner: nested-select, exit-checks, rules, prereg guard | L | 3, 4, 5, 6, 7, 8 | none |
| 11 | `r8freeze.py`, frozen predictions, `lockbox7.py` / `lmhold2.py` freeze | L | 9, 10 | none |
| 12 | Scoring: `lockbox7.py score`, `lmhold2.py score`, `battery-ready --round r8`; full suites | L | 9, 11 | none |
| 13 | PROTOCOL R8 amendment text (orchestrator, no code) | S | 10 (rules schema) | 11, 12 |
| 14–22 | lab and operational tasks (controller) | | see each | |

Tasks 1 then 2 first (sequential, controller ruling C2): they unblock the Monsoon lab (Block 1, Dec 8) and the Pi timing day. Tasks 3–9 touch disjoint new files (3 and 9 also make additive edits to different existing files) and may run in parallel worktrees; Tasks 10–12 are strictly sequential (shared `cli.py`, shared interfaces).

## Tasks

### Task 1: Host Block 1 (training fill) — `host/matrix_r8.py` and the `qwen3-0.25b` stem (host / data) — size M

**Goal.** The lab can run Block 1 (1a vision fill, 1b qwen3, 1c soak) from three manifests, pre-registered by name, with no holdout-2 configuration in them.

**Files.**
- Create `host/matrix_r8.py`, `host/tests/test_matrix_r8.py`, `analytics/tests/test_r8_configs.py`, `data/hf_configs/qwen3-0.25b.json`.
- Modify `data/hf_configs/README.md` (one row: written by hand from `rev1_audit.py` `PROPOSED_LM_TRAIN_NEW["qwen3-0.25b"]`, today's date, template `qwen3-0.6b.json`).
- Never modify `matrix_v2.py`–`matrix_v8.py`; `matrix_r8` only imports them.

**Interfaces.**
- Consumes: `matrix_v8` (`cell_id8`, `frames8`, `args8`, `_cfg_of`, `lm_row8`, `is_hot`, `_timeout`, `QUANT_OF`, `TASK_OVERHEAD_S`), `matrix_v7` (`QSHORT`), `matrix_v5._row`.
- Produces:
  - `SEED = 20261206`; `GROUPS = ("r8a", "r8lm", "r8soak")`; `REPEATS = {"r8a": 2, "r8lm": 2, "r8soak": 1}`; `FAMILY = {g: g for g in GROUPS}`.
  - `BLOCK1A: list[tuple[str, str, int, int, str]]` = (short, run model, imgsz, MHz, variant `""` | `"int8d"`), 24 entries equal to the rows of `docs/review/r8-evidence/rev1_block1a_fill.csv` with `already_in_r7 == False` (the `googlenet 224 2400` row is already in R7 and is excluded).
  - `EST_MS: dict[tuple[str, int], float]` = (short, imgsz) -> latency at 2400 MHz in ms, for sizing only; frames = `m8.frames8(EST_MS[(short, imgsz)], mhz)` whatever the variant.
  - `R8LM: list[tuple[str, str, int, int]]` = (stem, quant, seq, MHz), the 13 configurations of Block 1b (below).
  - `R8SOAK = [("yolo11s.pt", "yolo11s", 640), ("torchvision:resnet50", "resnet50", 224)]`, fp32, 2400 MHz, `SOAK_MIN = 35`.
  - `soak_row(model, short, imgsz) -> dict`, `a_row(...) -> dict`, `cells(group: str, seed: int = SEED, notes: list | None = None) -> list[dict]`, `main(argv=None) -> int` (`matrix_r8.py {r8a,r8lm,r8soak} --out manifests_r8/<group>.jsonl`).

**Pre-registered content.**
- Block 1b (13 configurations x 2 repeats = 26 cells; stems `qwen3-0.6b`, `qwen3-0.25b`, `gen 32`, threads 4; fp32 at 2400 MHz is hot with `serve=False`, the rest use `lm_row8` defaults):
  - `qwen3-0.6b` (5, completing the absorbed H07–H09): (fp32, 32, 2400), (fp32, 128, 2400), (fp32, 128, 1500), (int8-dynamic, 128, 1500), (int8-dynamic, 512, 2400).
  - `qwen3-0.25b` (8, the R7 per-stem grid minus the two 2000 MHz points): (fp32, 32, 2400), (fp32, 128, 1500), (fp32, 128, 2400), (fp32, 512, 2400), (int8-dynamic, 32, 2400), (int8-dynamic, 128, 1500), (int8-dynamic, 128, 2400), (int8-dynamic, 512, 2400).
  - `lm_row8` needs `LM_EST` entries for both stems: add them to a local dict `LM_EST_R8 = {"qwen3-0.6b": (2.65, 1.37), "qwen3-0.25b": (1.05, 0.55)}` and pass `times=` computed through `m8.lm_times8` after `m8.LM_TIMES8.update(...)` is avoided (matrix_v8 is read-only): write `lm_times_r8` in `matrix_r8` as `m8.lm_times8` with `LM_TIMES8` looked up from `{**m8.LM_TIMES8, **LM_EST_R8}` and pass the result as `times=`.
- Soak (Block 1c): two continuous 35-min fp32 cells at 2400 MHz, ids `r8soak_yolo11s_640_t4_2400_r00` and `r8soak_resnet50_224_t4_2400_r00`, `args8(cfg, "", 30)` with the two `--serve` flags removed (as `m8.mission_args8`) and `--soak-minutes 35` appended; `timeout_s = 35 * 60 + 20 * 60 = 3300`; `est_s = TASK_OVERHEAD_S + 35 * 60 + 60`.
- Ids: `r8a_<short>[_int8d]_<imgsz>_t4_<mhz>_r<rr>` (`cell_id8("r8a", short, variant, imgsz, mhz, r)`), `r8lm_<stem>_<fp32|int8d>_s<seq>_<mhz>_r<rr>`. Rounds hold one repeat of every unit, shuffled per round with `random.Random(f"{SEED}:{group}")`.

- [ ] **Step 1: write the failing tests** (`host/tests/test_matrix_r8.py`; paths relative to the repo root via `Path(__file__).resolve().parents[2]`)

```python
import csv, json, math
from pathlib import Path
import pytest
import matrix_r8 as r8
import matrix_v8 as m8

REPO = Path(__file__).resolve().parents[2]
EVID = REPO / "docs" / "review" / "r8-evidence"

def _fill():
    return [r for r in csv.DictReader(open(EVID / "rev1_block1a_fill.csv")) if r["already_in_r7"] == "False"]

def test_block1a_equals_the_evidence_csv():
    rows = _fill()
    assert len(rows) == 24 and len(r8.BLOCK1A) == 24
    want = sorted((r["model"], int(r["imgsz"]), int(r["cpu_mhz"]), {"fp32": "", "int8-dynamic": "int8d"}[r["quant"]]) for r in rows)
    assert sorted((s, i, f, v) for s, _m, i, f, v in r8.BLOCK1A) == want

def test_group_counts_and_ids():
    a, lm, so = (r8.cells(g) for g in r8.GROUPS)
    assert (len(a), len(lm), len(so)) == (48, 26, 2)
    assert all(c["cell_id"].startswith("r8a_") and c["family"] == "r8a" for c in a)
    assert "r8a_vitb16_int8d_224_t4_2000_r00" in {c["cell_id"] for c in a}
    assert "r8lm_qwen3-0.25b_fp32_s32_2400_r00" in {c["cell_id"] for c in lm}
    assert {c["cell_id"] for c in so} == {"r8soak_yolo11s_640_t4_2400_r00", "r8soak_resnet50_224_t4_2400_r00"}
    assert len({c["cell_id"] for c in a + lm + so}) == 76

def test_rounds_are_shuffled_per_group_and_deterministic():
    a = [c["cell_id"] for c in r8.cells("r8a")]
    assert a == [c["cell_id"] for c in r8.cells("r8a")]
    assert a[:24] != sorted(a[:24]) and {i[-3:] for i in a[:24]} == {"r00"} and {i[-3:] for i in a[24:]} == {"r01"}

def test_image_args_follow_args8_and_frames_rule():
    c = next(c for c in r8.cells("r8a") if c["cell_id"] == "r8a_swint_int8d_288_t4_1500_r00")
    a = c["args"]
    assert a[a.index("--quant") + 1] == "int8-dynamic" and a[a.index("--imgsz") + 1] == "288" and a[a.index("--cpu-mhz") + 1] == "1500"
    assert a[a.index("--frames") + 1] == str(m8.frames8(r8.EST_MS[("swint", 288)], 1500))
    assert m8.frames8(100, 2400) == 120 and m8.frames8(100, 1500) == 75      # the rule the cells inherit

def test_soak_cells():
    for c in r8.cells("r8soak"):
        a = c["args"]
        assert a[a.index("--soak-minutes") + 1] == "35" and "--serve" not in a and a[a.index("--cpu-mhz") + 1] == "2400"
        assert c["timeout_s"] == 3300 and c["est_s"] == pytest.approx(m8.TASK_OVERHEAD_S + 2160, abs=60.1)

def test_lm_cells_hot_class_and_stems():
    lm = r8.cells("r8lm")
    assert {c["cell_id"].split("_")[1] for c in lm} == {"qwen3-0.6b", "qwen3-0.25b"}
    hot = [c for c in lm if "_fp32_" in c["cell_id"] and "_2400_" in c["cell_id"]]
    assert hot and all("--frames-by-mode" in c["args"] and "--serve" in c["args"] and c["args"][c["args"].index("--serve") + 1] == "0" for c in hot)
    assert sorted(set((c["cell_id"].split("_")[1], c["cell_id"].split("_")[2], c["cell_id"].split("_")[3], c["cell_id"].split("_")[4]) for c in lm)) == sorted(
        (s, {"fp32": "fp32", "int8-dynamic": "int8d"}[q], f"s{n}", str(f)) for s, q, n, f in r8.R8LM)
    assert len(r8.R8LM) == 13

def test_no_overlap_with_holdout_configurations():
    held = {(r["model"], int(r["imgsz"]), int(r["cpu_mhz"]), r["quant"]) for r in csv.DictReader(open(EVID / "rev1_holdout2_vision.csv"))}
    mine = {(s, i, f, {"": "fp32", "int8d": "int8-dynamic"}[v]) for s, _m, i, f, v in r8.BLOCK1A}
    assert not (held & mine)
    assert {s for s, _q, _n, _f in r8.R8LM}.isdisjoint({"llama-250m", "qwen2-700m", "qwen3-430m", "gemma3-550m"})

def test_importing_matrix_r8_leaves_v7_v8_outputs_identical():
    import subprocess, sys
    prog = "import json,{pre}matrix_v7 as a,matrix_v8 as b;print(json.dumps([a.cells('r7lm'),b.cells('lmh')],sort_keys=True))"
    run = lambda pre: subprocess.run([sys.executable, "-c", prog.format(pre=pre)], capture_output=True, text=True, cwd=str(Path(r8.__file__).parent)).stdout
    assert run("") and run("") == run("matrix_r8,")
```

Add to `analytics/tests/test_r8_configs.py` (analytics venv):

```python
import json, sys
from pathlib import Path
import pytest
import lm

CONF = Path(__file__).resolve().parents[2] / "data" / "hf_configs"

def test_qwen3_025b_shape_and_params():
    c = json.loads((CONF / "qwen3-0.25b.json").read_text())
    assert (c["model_type"], c["num_hidden_layers"], c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"],
            c["intermediate_size"], c["head_dim"], c["vocab_size"], c["tie_word_embeddings"]) == ("qwen3", 20, 640, 10, 5, 2048, 128, 151936, True)
    assert c["max_position_embeddings"] >= 512 + 32
    p = lm.param_counts(c)
    assert p["params"] / 1e6 == pytest.approx(225.1, abs=0.1) and p["linear_params"] / 1e6 == pytest.approx(225.0, abs=0.1)
```

- [ ] **Step 2:** `cd host && ../analytics/.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_matrix_r8.py` and `cd analytics && .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_r8_configs.py`. Expected: ImportError / ModuleNotFoundError for `matrix_r8`; FileNotFoundError for `qwen3-0.25b.json`.
- [ ] **Step 3: implement** `host/matrix_r8.py` and the config. Requirements the tests do not determine: module docstring in the style of `matrix_v8` (purpose: TRAINING data, nothing here is a holdout; usage line; the Block 1 hour estimates 2.0 / 1.5 / 1.3 h of the spec); `EST_MS` values are sizing-only (nearest probed configuration in `matrix_v4.PROBED_MS` / `matrix_v8.EST_MS` scaled by the MACs ratio, int8-dynamic ViT x 0.6); `qwen3-0.25b.json` = `qwen3-0.6b.json` with `hidden_size 640`, `intermediate_size 2048`, `num_hidden_layers 20`, `num_attention_heads 10`, `num_key_value_heads 5`, `max_window_layers 20`, `head_dim 128`, `vocab_size 151936`, `tie_word_embeddings true`. The manifest rows come from `m5._row(cell_id, family, f"<short>", mhz, r, args)` plus `est_s`, `timeout_s`, `p8_id`. No `--write-profiles`, no radio.
- [ ] **Step 4:** rerun both commands; expected all pass. Run `cd host && ../analytics/.venv/bin/python -m pytest -q -p no:cacheprovider` (whole host suite, green) and `cd host && ../analytics/.venv/bin/python matrix_r8.py r8a --out /tmp/r8a.jsonl` (prints `48 cells, est <h> h`; estimate between 1.2 and 3.0 h) and the same for `r8lm` (26 cells, 0.8–2.5 h) and `r8soak` (2 cells, about 1.3 h). `git status --short` shows only the files of this task.
- [ ] **Step 5: commit** `R8 Task 1: host Block 1 manifests and the qwen3-0.25b stem`.

**Report:** per group the cell count and estimated hours; the 13 LM configurations; whether any (model, imgsz) of Block 1a lacks a layer table (expected: none; static tables exist for all of them: vitb16 224/288/384, vitb32 224/288, swint 224/288, swins 224, maxvitt 224/288, convnextt 320, convnexts 224, regnetx400, regnety800, squeezenet11; yolo11s 640 and resnet50 224 are measured-layer-table rows of the R7 table).

### Task 2: Host holdout 2, mission-4 profiles, timing specs, static tables (host / data / tools) — size L

**Goal.** Every holdout-2 configuration, stem and mission exists as a manifest row, a profile or a spec, disjoint from training, so the Pi timing day (Task 16) and the freeze can start; nothing here is measured or fitted on.

**Files.**
- Create `host/matrix_r8h.py`, `host/tests/test_matrix_r8h.py`, `host/missions/{M4A,M4B,M4C,M4L,M4V,G4,G5,G6}.json` (generated), `host/r8_holdout2_changes.md` (header only: "no substitutes or drops recorded"), `data/hf_configs/{llama-250m,qwen2-700m,qwen3-430m,gemma3-550m}.json`, `analytics/tests/test_r8_holdout_configs.py`, `host/timing_specs/r8_{images,images_subs,missions,lm_holdout2,lm_calib}.csv`, `analytics/lockbox7_static/*.csv`, `analytics/static_flops_l7.csv`, `analytics/static_params_l7.csv`, `analytics/lockbox7_opgraph/*.csv`, `tools/tests/test_flop_count_keys_r8.py`.
- Modify (additive only) `host/timing_runs.py` (new `R8_SETS`, `build_r8_specs`, `estimate_wall_r8`, `specs-r8` subcommand; `build_p7_specs`, `specs-p7`, `_spec_t_s`, `estimate_wall_s` untouched), `data/hf_configs/README.md` (four rows), `tools/flop_count.py` (`KEYS`: new entries only).
- Never modify `host/matrix_v*.py`, `host/missions/` files that exist today, `host/p7_exclusions.json`.

**Interfaces.**
- Consumes: `matrix_v8` (`frames8`, `args8`, `_cfg_of`, `l6_row`, `lm_row8`, `is_hot`, `profile8`, `mission_est8`, `mission_args8`, `generate_args8`, `check_generate_row`, `_timeout`, `SINK`, `QUANT_OF`, `LM_TIMES8`), `matrix_v7` (`radio_target`, `lm_hot_frames`, `QSHORT`), `matrix_v5` (`_row`, `profile_path`, `src_mission`).
- Produces in `matrix_r8h`:
  - `SEED = 20261207`; `GROUPS = ("l7", "lmh2", "m4-radio", "m4l", "lmgen2")`; `REPEATS = {"l7": 2, "lmh2": 2, "m4-radio": 3, "m4l": 3, "lmgen2": 3}`; `FAMILY = {"l7": "lockbox7", "lmh2": "lmhold2", "m4-radio": "mission4", "m4l": "mission4", "lmgen2": "lmhold2"}`.
  - `LOCKBOX7: list[tuple[str, str, str, int, int, str, str]]` = (id, run model, short, imgsz, MHz, variant `""|"int8s"|"int8d"`, group `core|vit`), 24 entries (`C01`–`C10`, `T01`–`T10` from `rev1_holdout2_vision.csv`, then `I01`–`I04` of P8-5).
  - `SUBSTITUTES: dict[str, tuple[str, str, int, int, str]]`, id -> (run model, short, imgsz, MHz, variant): the `fallback_*` columns of the CSV and the I-row fallbacks of P8-5.
  - `LM_HOLDOUT2: list[tuple[str, str, str, int, int]]` (H21–H30 of P8-5); `LM_EST_R8H = {"llama-250m": (1.12, 0.58), "qwen2-700m": (3.16, 1.63), "qwen3-430m": (1.93, 1.0), "gemma3-550m": (2.44, 1.26), "qwen3-0.6b": (2.65, 1.37), "qwen3-0.25b": (1.0, 0.52)}` (sizing only: prefill s at seq 128 and decode s, scaled by parameters from smollm2-135m as `matrix_v7` did); `lm_times_r8h(stem, quant, seq, mhz) -> tuple[float, float]` (as `lm_times8` over `{**m8.LM_TIMES8, **LM_EST_R8H}`); `est_ms_r8h(model, imgsz) -> float` (`m8._est_ms_2400` where it knows the model, else the literal table `EST_MS_R8H`, which also covers the five mission models); `mission_est_r8h(items, mhz, quant="fp32") -> float` (`m8.mission_est8` over `est_ms_r8h` and `lm_times_r8h`; `m8.mission_est8` raises KeyError on the new stems).
  - `MISSIONS4: list[tuple[str, int, str, str, int]]` = (profile, MHz, cell model run string, group, imgsz) for M4A, M4B, M4C, M4V, M4L; `GENERATE4 = [("G4", 2400, "qwen3-430m", "int8-dynamic", 256, 64), ("G5", 2400, "gemma3-550m", "fp32", 256, 96), ("G6", 2000, "qwen2-700m", "fp32", 128, 64)]` (profile, MHz, stem, quant, cell `--seq`, cell `--gen`).
  - `profile_r8(name: str, target: str = m8.SINK) -> dict`, `profiles_r8(names) -> dict[str, dict]`, `mission_row4(name, mhz, r) -> dict`, `lmgen2_rows(check: bool = True) -> list[dict]`, `cells(group, seed=SEED, timing_dir=None, substitute=(), drop=(), notes=None) -> list[dict]`, `training_keys() -> set[tuple[str, int, int, str]]`, `norm_key(short, imgsz, mhz, quant) -> tuple`, `missing_static() -> list[tuple[str, str, int]]` ((short, run string, imgsz) lacking a layer table, a flops row or a params row), `main(argv=None) -> int`.
- Produces in `timing_runs`: `R8_SETS = ("images", "images_subs", "missions", "lm_holdout2", "lm_calib")`, `build_r8_specs(keys=None) -> dict[str, list[dict]]`, `estimate_wall_r8(specs) -> float`.

**Pre-registered content (beyond P8-5).**
- Ids: image cells `lockbox7_<short>[_int8s|_int8d]_<imgsz>_t4_<mhz>_r<rr>` (`cell_id8("lockbox7", ...)`), LM cells `lmhold2_<stem>_<fp32|int8d>_s<seq>_<mhz>_r<rr>` (`lm_row8(..., prefix="lmhold2", family="lmhold2", hot=m8.is_hot(q, mhz), serve=not hot, times=...)`), image-task missions `mission4_<name>_<mhz>_r<rr>`, generate missions `lmgen2_<G>_<mhz>_r<rr>`. Frames per image cell by `m8.frames8(est_ms_r8h(model, imgsz), mhz)` (estimate = nearest `m8.EST_MS` entry scaled by the MACs ratio, `EST_MS_R8H` literal in the module; with `--timing-dir`, the mean latency of the timing file, as `m8.load_timings`).
- `profile_r8`: every profile has `idle`, `camera` and `radio` phases (tx phases carry `target`, `mbps` 5; a mission with a radio phase is scored in a Wi-Fi session). Vision profiles: `load` the cell model, then `repeat` K x [infer n images, radio tx 20 s, camera 15 s fps 5]; K, n and the idle lengths are tuned so that `mission_est_r8h(expanded, mhz)` is within 5 % of the nominal duration of P8-5 (the tuned JSON is then committed and pinned by the test). M4C is idle-dominated (about 65 % of the nominal time in `idle` phases). M4L repeats its burst block until the 2160 s nominal. Generate profiles: G4 `generate qwen3-430m 256/64 requests 1` x 6 with `gap_s` and an idle head and radio tx; G5 `generate gemma3-550m 256/96` x 3 with radio; G6 below.
- **G6 conflict (resolved here, reported to the controller).** The spec describes G6 as camera + yolo11n + qwen2-700m + radio, but `run.py --mission` refuses image phases with `--task lm` and `generate` phases with `--task image` (src/run.py lines 483–487; `mission_profile` docstring). A mixed cell needs a runtime change in `src/`, which is outside this plan. G6 is therefore LM-only: idle, camera (fps 5), radio tx, `generate qwen2-700m 128/64` x R. The spec's yolo11n share (10 %) is replaced by camera and idle time; the quadrature demonstration of mixed groups moves to M4A–M4V (idle + camera + radio + one model). If the user wants the true mixed mission, a `src/` task (L, with Pi tests) must be added before the freeze.
- Timing specs (`build_r8_specs`): `images` = the 24 primaries with `frames` by `m8.frames8` and `warmup 10`; `images_subs` = the 24 fallbacks (run only on demand); `missions` = (yolo11n.pt 640 2400), (torchvision:convnext_tiny 320 2000), (torchvision:swin_t 288 2000), (torchvision:mobilenet_v3_large 224 1500), (yolo11s.pt 640 2400); `lm_holdout2` = H21–H30 x (prefill, decode) via `_lm_spec`-equivalent over `lm_times_r8h` (`frames = m7.lm_hot_frames(t)`, `warmup = max(1, min(5, ceil(5 / t)))`, cool-down 60 s before an fp32-2400 spec else 10 s); `lm_calib` = seven stems (`smollm2-135m`, `smollm2-360m`, `gemma-3-270m`, `qwen2.5-0.5b`, `tinyllama-1.1b`, `qwen3-0.6b`, `qwen3-0.25b`) x {fp32, int8-dynamic} x {1500, 2000, 2400} MHz at seq 128 x (prefill, decode) = 84 specs. The `specs-r8 --out-dir D` subcommand writes `D/r8_<set>.csv` and prints per-set counts and estimated wall minutes.
- Statics: new `KEYS`: `resnet152` -> `resnet152`, `wide_resnet101_2` -> `wresnet101`, `mnasnet1_3` -> `mnasnet13`, `vgg19` -> `vgg19`, `swin_v2_b` -> `swinv2b`, `vit_l_16` -> `vitl16`. `yolo11n-seg` is keyed by its weights stem (`yolo11n-seg:640`; the weights are on the Pi and in the repo root of the NUC if present, else the tool run is skipped and reported).

- [ ] **Step 1: write the failing tests** (`host/tests/test_matrix_r8h.py`; `REPO`, `EVID` as in Task 1; `A = REPO / "analytics" / "reports" / "r7"`)

```python
import csv, json, math, subprocess, sys
from pathlib import Path
import pytest
import matrix_r8 as r8a
import matrix_r8h as h
import matrix_v5 as m5
import matrix_v7 as m7
import matrix_v8 as m8
import timing_runs as tr

REPO = Path(__file__).resolve().parents[2]
EVID = REPO / "docs" / "review" / "r8-evidence"
A = REPO / "analytics" / "reports" / "r7"
SINK = "10.155.36.63:9999"
QUANTIZATION_CLASSES = {"googlenet", "inception_v3", "mobilenet_v2", "mobilenet_v3_large", "resnet18", "resnet50", "resnext101_32x8d",
                        "resnext101_64x4d", "shufflenet_v2_x0_5", "shufflenet_v2_x1_0", "shufflenet_v2_x1_5", "shufflenet_v2_x2_0"}

@pytest.fixture(autouse=True)
def radio_target(monkeypatch):
    monkeypatch.setenv("R7_RADIO_TARGET", SINK)

def test_registry_equals_the_evidence_csv_and_p8_5():
    rows = list(csv.DictReader(open(EVID / "rev1_holdout2_vision.csv")))
    assert len(rows) == 20 and len(h.LOCKBOX7) == 24
    by = {r[0]: r for r in h.LOCKBOX7}
    for r in rows:
        u = by[r["id"]]
        assert (u[2], u[3], u[4], {"": "fp32", "int8s": "int8-static", "int8d": "int8-dynamic"}[u[5]], u[6]) == (
            r["model"], int(r["imgsz"]), int(r["cpu_mhz"]), r["quant"], r["group"])
        assert u[1].split(":", 1)[-1] == r["pi_artifact"].split(":", 1)[-1]
        assert h.SUBSTITUTES[r["id"]][1:4] == (r["fallback_model"], int(r["fallback_imgsz"]), int(r["fallback_mhz"]))
    assert [(u[0], u[2], u[3], u[4], u[5], u[6]) for u in h.LOCKBOX7[20:]] == [
        ("I01", "shufv2x15", 224, 2400, "int8s", "core"), ("I02", "resnet50", 288, 2000, "int8s", "core"),
        ("I03", "swins", 288, 2000, "int8d", "vit"), ("I04", "vitb32", 320, 2000, "int8d", "vit")]
    assert sum(u[6] == "core" for u in h.LOCKBOX7) == 12 and sum(u[6] == "vit" for u in h.LOCKBOX7) == 12

def test_int8_rules_static_only_for_quantization_classes_dynamic_only_for_vit():
    for uid, run, short, _s, _f, v, g in h.LOCKBOX7:
        if v == "int8s":
            assert run.split(":", 1)[1] in QUANTIZATION_CLASSES
        if v == "int8d":
            assert g == "vit"

def test_group_counts_ids_families():
    n = {g: h.cells(g) for g in h.GROUPS}
    assert {g: len(c) for g, c in n.items()} == {"l7": 48, "lmh2": 20, "m4-radio": 12, "m4l": 3, "lmgen2": 9}
    assert "lockbox7_shufv2x15_int8s_224_t4_2400_r00" in {c["cell_id"] for c in n["l7"]}
    assert "lmhold2_gemma3-550m_fp32_s256_2400_r00" in {c["cell_id"] for c in n["lmh2"]}
    assert {c["cell_id"] for c in n["m4l"]} == {f"mission4_M4L_2400_r0{i}" for i in range(3)}
    assert {c["cell_id"] for c in n["lmgen2"]} >= {"lmgen2_G6_2000_r02"}
    assert all(c["family"] == h.FAMILY[g] for g, cs in n.items() for c in cs)
    assert all("--allow-wifi" in c["args"] for g in ("m4-radio", "m4l", "lmgen2") for c in n[g])
    assert not any("--allow-wifi" in c["args"] for g in ("l7", "lmh2") for c in n[g])

def test_lm_holdout2_registry_and_hot_class():
    assert [(u[1], u[2], u[3], u[4]) for u in h.LM_HOLDOUT2] == [
        ("llama-250m", "fp32", 256, 2400), ("llama-250m", "int8-dynamic", 128, 2000), ("qwen2-700m", "fp32", 256, 2400),
        ("qwen2-700m", "int8-dynamic", 256, 1500), ("qwen2-700m", "fp32", 128, 2000), ("qwen3-430m", "fp32", 256, 2000),
        ("qwen3-430m", "int8-dynamic", 256, 2400), ("qwen3-430m", "fp32", 128, 1500), ("gemma3-550m", "fp32", 256, 2400),
        ("gemma3-550m", "int8-dynamic", 128, 2000)]
    hot = [c for c in h.cells("lmh2") if "_fp32_" in c["cell_id"] and "_2400_" in c["cell_id"]]
    assert len(hot) == 6 and all("--frames-by-mode" in c["args"] for c in hot)

def test_holdout2_disjoint_from_training_by_normalised_key():
    train = h.training_keys()
    assert len(train) > 190                       # R7 153 + R7f 6 + lockbox 6 20 + Block 1a 24 unique keys
    for uid, _run, short, imgsz, mhz, v, _g in h.LOCKBOX7:
        assert h.norm_key(short, imgsz, mhz, m8.QUANT_OF[v]) not in train, uid
    held_lm = {u[1] for u in h.LM_HOLDOUT2}
    assert held_lm.isdisjoint({"smollm2-135m", "smollm2-360m", "gemma-3-270m", "qwen2.5-0.5b", "tinyllama-1.1b", "danube3-500m", "llama-160m",
                               "qwen3-0.6b", "gemma-3-1b", "qwen3-0.25b"})
    assert h.norm_key("x", 1, 2, "int8") == h.norm_key("x", 1, 2, "int8-static") == h.norm_key("x", 1, 2, "int8-dynamic")
    assert h.norm_key("x", 1, 2, "int8") != h.norm_key("x", 1, 2, "fp32")

def test_regime_labels_match_training_models():
    models = {k[0] for k in h.training_keys()}
    for r in csv.DictReader(open(EVID / "rev1_holdout2_vision.csv")):
        assert (r["model"] in models) == (r["regime"] == "seen_config"), r["id"]

def test_profiles_validate_nominal_durations_and_kinds():
    nominal = {"M4A": 600, "M4B": 480, "M4V": 480, "M4C": 900, "M4L": 2160, "G4": 360, "G5": 420, "G6": 300}
    mhz = {"M4A": 2400, "M4B": 2000, "M4V": 2000, "M4C": 1500, "M4L": 2400, "G4": 2400, "G5": 2400, "G6": 2000}
    for n, s in nominal.items():
        p = h.profile_r8(n)
        m5.src_mission.validate(p)
        quant = {"G4": "int8-dynamic"}.get(n, "fp32")
        est = h.mission_est_r8h(m5.src_mission.expand(p), mhz[n], quant)
        assert est == pytest.approx(s, rel=0.05), n
        kinds = m5.src_mission.kinds_in(p["phases"])
        assert {"idle", "radio"} <= kinds and (("generate" in kinds) == n.startswith("G")), n
        assert SINK.split(":")[0] != "192.168.0.11" and "192.168.0.11" not in json.dumps(p)

def test_committed_profiles_match_the_generator():
    for n in ("M4A", "M4B", "M4C", "M4L", "M4V", "G4", "G5", "G6"):
        assert json.loads(m5.profile_path(n).read_text()) == h.profile_r8(n)

def test_generate_rows_pass_ruling_68a_and_carry_wifi():
    rows = h.lmgen2_rows()
    assert len(rows) == 9 and {r["cell_id"] for r in rows} == {f"lmgen2_{g}_{f}_r0{i}" for g, f in (("G4", 2400), ("G5", 2400), ("G6", 2000)) for i in range(3)}
    assert all("--allow-wifi" in r["args"] and "--mission" in r["args"] for r in rows)

def test_g6_is_lm_only_because_the_runtime_refuses_mixed_missions():
    assert "load" not in {p["kind"] for p in m5.src_mission.expand(h.profile_r8("G6"))}

def test_timing_specs_counts_and_frames():
    sets = tr.build_r8_specs()
    assert {k: len(v) for k, v in sets.items()} == {"images": 24, "images_subs": 24, "missions": 5, "lm_holdout2": 20, "lm_calib": 84}
    assert all(30 <= int(s["frames"]) <= 300 for s in sets["images"] + sets["missions"])
    d = [s for s in sets["lm_holdout2"] if s["seq"] == "256" and s["cpu_mhz"] == "2400" and s["quant"] == "fp32"]
    assert d and all(s["cooldown_s"] == "60" for s in d)
    assert tr.estimate_wall_r8(sets["images"]) > 0

def test_specs_r8_cli_writes_five_files(tmp_path, capsys):
    assert tr.main(["specs-r8", "--out-dir", str(tmp_path)]) == 0
    assert sorted(p.name for p in tmp_path.glob("r8_*.csv")) == [f"r8_{s}.csv" for s in sorted(tr.R8_SETS)]

def test_committed_specs_equal_the_generator(tmp_path):
    assert tr.main(["specs-r8", "--out-dir", str(tmp_path)]) == 0
    for s in tr.R8_SETS:
        assert (tmp_path / f"r8_{s}.csv").read_text() == (REPO / "host" / "timing_specs" / f"r8_{s}.csv").read_text()

def test_no_static_table_is_missing():
    assert h.missing_static() == []

def test_substitute_and_drop_are_recorded():
    notes = []
    rows = h.cells("l7", substitute=("C01",), drop=("T10",), notes=notes)
    assert len(rows) == 46 and any("substitute C01" in n for n in notes) and any("drop T10" in n for n in notes)
    assert any(r.get("p8_change") == "substitute C01" for r in rows)

def test_older_matrices_and_block1_untouched():
    prog = "import json,{pre}matrix_v8 as b,matrix_r8 as c;print(json.dumps([b.cells('l6'),b.cells('lmh'),c.cells('r8a')],sort_keys=True))"
    run = lambda pre: subprocess.run([sys.executable, "-c", prog.format(pre=pre)], capture_output=True, text=True, cwd=str(Path(h.__file__).parent)).stdout
    assert run("") and run("") == run("matrix_r8h,")
```

(`test_lm_holdout2_registry_and_hot_class`: three fp32-2400 configurations H21, H23, H29 x 2 repeats = 6 hot cells. `test_substitute_and_drop`: 48 rows, minus the 2 repeats of T10 = 46, the substituted C01 rows carry `p8_change`. `norm_key` maps every `int8*` quant to `"int8"` and leaves `fp32` alone.)

`analytics/tests/test_r8_holdout_configs.py` (analytics venv): for each of the four stems, `model_type`, L, H, nh, nkv, I, head_dim, V equal the P8-5 values; `lm.param_counts(c)["params"] / 1e6` equals 250.5 / 707.8 / 433.4 / 547.8 within 0.1 and `linear_params` within 0.2 of 250.5 / 707.6 / 433.4 / 547.7; `max_position_embeddings >= 256 + 96`; the shapes `(model_type, L, H, nh, nkv, I)` are unique across every `data/hf_configs/*.json` (a duplicate shape would make a holdout stem a training twin).

`tools/tests/test_flop_count_keys_r8.py`: the six new `KEYS` entries exist and ten old entries (`resnet18`, `swin_t`, `vit_b_16`, `convnext_tiny`, `resnet101`, `regnet_y_1_6gf`, `swin_v2_s`, `swin_b`, `vgg16`, `inception_v3`) keep their values.

- [ ] **Step 2:** `cd host && ../analytics/.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_matrix_r8h.py`; `cd analytics && .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_r8_holdout_configs.py`; `cd tools && .venv/bin/python -m pytest -q tests/test_flop_count_keys_r8.py`. Expected: ModuleNotFoundError `matrix_r8h`, missing config files, `KeyError` for the new `KEYS`.
- [ ] **Step 3: implement.** Order: (a) `KEYS` entries; (b) the four `hf_configs` (write by hand from the P8-5 shapes with `rev1_audit.py` `PROPOSED_LM_HOLDOUT2` as the source dicts, filling the keys of the nearest committed config of the same `model_type`: `llama-160m.json`, `qwen2.5-0.5b.json`, `qwen3-0.6b.json`, `gemma-3-1b.json`; `max_position_embeddings` at least 2048), README rows; check each builds on the NUC with `AutoModelForCausalLM.from_config` (tools venv, fp32, one forward of 8 tokens) and report params; (c) `matrix_r8h.py` (module docstring: HOLDOUT, nothing fitted on, no cell runs before the `r8-frozen` tag; usage line); (d) `python matrix_r8h.py m4-radio --out /tmp/x.jsonl --write-profiles` writes the eight profiles (`m4l`, `lmgen2` and `m4-radio` each write their own; all need `R7_RADIO_TARGET`); (e) `timing_runs.py`: `build_r8_specs`, `specs-r8`; run `python timing_runs.py specs-r8 --out-dir timing_specs` and commit the five CSVs; (f) `missing_static()` lists what the tools must build: run `static_features.py` per missing (model, imgsz) into `analytics/lockbox7_static/<short>_<imgsz>.csv`, then `flop_count.py --out ../analytics/static_flops_l7.csv <specs>`, `param_count.py --out ../analytics/static_params_l7.csv <specs>` and `op_graph.py --out-dir ../analytics/lockbox7_opgraph <specs>` (fp32 graphs; int8 configurations use the fp32 graph of their (model, imgsz)); expected new tables include resnet152 224, wresnet101 224, mnasnet13 224, vgg19 224, swinv2b 224 and 256, vitl16 224, swinv2s 256, swins 288, vitb32 320 and every fallback not already covered. If a tool cannot build a configuration, stop and report; do not patch `src/`. `git status` must show `static_flops.csv`, `static_flops_r7.csv`, `static_flops_l6.csv` and every `lockbox6_*` file unchanged. `matrix_r8h.missing_static` reads the layer-table folders `analytics/*_static`, `static_v3`, the measured layer tables of the R7 table (a (model, imgsz) in `mode_a_configs_r7.csv` counts as covered), `static_flops*.csv`, `static_params*.csv`.
- [ ] **Step 4:** rerun the three commands; all pass. Then the whole host suite, the tools suite and `cd analytics && .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_r8_holdout_configs.py tests/test_lm.py`. Run `python matrix_r8h.py l7 --out /tmp/l7.jsonl`, `lmh2`, `m4-radio`, `m4l`, `lmgen2` and report cells and estimated hours (expected: l7 about 2.9 h with the LM and Core/ViT rows of the spec's Block 2a split, m4-radio about 0.9 h x 3, m4l about 2.0 h).
- [ ] **Step 5: commit** `R8 Task 2: holdout-2 manifests, mission-4 profiles, timing specs, static tables`.

**Report:** the 24 vision and 10 LM configurations as built; any config the NUC could not build (blocks the freeze until ruled); estimated hours per group; the tuned (K, n, idle) of each profile; the G6 note.

### Task 3: R8 data layer — sources, table builders, guards (analytics) — size M

**Goal.** One module builds every R8 training frame (Mode A table, LM table, mission-side inputs, peak cells, long runs) from the catalogue with the post-fix and holdout guards, and refuses a holdout-2 cell anywhere in them.

**Files.** Create `analytics/r8data.py`, `analytics/tests/test_r8data.py`. Modify (additive) `analytics/data.py` (`SOURCES`, `HOLDOUT_SOURCES`), `analytics/mode_a_models.py` (`FAMILY`). Do not touch `r7.py`, `r7freeze.py`, `lockbox6.py`.

**Interfaces.**
- Consumes: `data.catalogue()`, `derive.derive_all`, `r7freeze` (`FROZEN_SOURCES`, `FROZEN_MODELS`, `FROZEN_STATIC_DIRS`, `FROZEN_PARAMS_EXTRA`, `PREFIX_SOURCES`, `frozen_qc_primary`, `LOCKBOX6`, `FLOPS_L6_CSV`, `PARAMS_L6_CSV`, `R7_MISSION_SOURCES`), `r7` (`deploy_cells`, `lm_record_table`, `load_exclusions`), `tables.mode_a_table`, `static`, `lm.lm_cell_table`, `lm.lm_table`.
- Produces in `r8data`:
  - `TRAIN_NEW = ("lockbox6", "mission3", "lmhold", "r8a", "r8lm", "r8soak")`; `R8_TRAIN_SOURCES = r7freeze.FROZEN_SOURCES + TRAIN_NEW`; `R8_MISSION_SOURCES = r7freeze.R7_MISSION_SOURCES + ("mission3",)`; `HOLDOUT2_SOURCES = ("lockbox7", "mission4", "lmhold2")`; `R8_HOLDOUTS = ("lockbox", *HOLDOUT2_SOURCES)`; `R8_STATIC_DIRS = r7freeze.FROZEN_STATIC_DIRS + ("lockbox6_static",)` (never `lockbox7_static`).
  - `models_r8() -> tuple[str, ...]` (`FROZEN_MODELS` + the short names of `r7freeze.LOCKBOX6` run models + the shorts of Block 1a and soak; sorted, unique).
  - `check_r8_table(t: pd.DataFrame, cat: pd.DataFrame) -> None` (ValueError naming up to three offending ids: a cell of `PREFIX_SOURCES` or `HOLDOUT2_SOURCES`, of mission 2 (`lockbox5.MISSION_SOURCE`), or unknown to the catalogue).
  - `build_r8_table(inputs=None) -> tuple[pd.DataFrame, pd.DataFrame]` (table, descriptor; `r7freeze.build_frozen_table` rule with the R8 sources, models, static dirs and the L6 flops / params extras; QC-primary; `precision_bytes=True`, `share_basis="total"`).
  - `build_r8_lm(inputs=None) -> tuple[pd.DataFrame, pd.DataFrame]` (per-cell rows, aggregated table: the R7 record cells + `lmhold` + `r8lm` cells, QC-primary, gated and bf16 rows carry `role`).
  - `peak_cell_ids(cat) -> list[str]` (R7 peak cells + `lockbox6`, `lmhold`, `r8a`, `r8lm` cells; never `r8soak`, holdout 2 or pre-fix), `long_runs(cat, der) -> pd.DataFrame` (columns `run_id, source, duration_s, truth_J, infer_duty, idle_share`; M3B and the two `r8soak` cells).
  - `check_disjoint(train_ids: set[str], cat: pd.DataFrame) -> None`.

- [ ] **Step 1: write the failing tests** (`analytics/tests/test_r8data.py`; synthetic frames, no data root)

```python
import pandas as pd
import pytest
import data, mode_a_models as mm, r7freeze, r8data

OLD_SOURCES = ("v1", "v2", "v3", "v4", "lockbox", "lockbox2", "lockbox3", "v5", "lockbox4", "mission", "v6", "lockbox5", "mission2", "v7",
               "lockbox6", "mission3", "lmhold")
OLD_HOLDOUTS = ("lockbox", "lockbox2", "lockbox3", "lockbox4", "mission", "lockbox5", "mission2", "lockbox6", "mission3", "lmhold")

def test_r7_defaults_unchanged():
    assert data.SOURCES[:17] == OLD_SOURCES and data.HOLDOUT_SOURCES[:10] == OLD_HOLDOUTS
    assert data.SOURCES[17:] == ("r8a", "r8lm", "r8soak", "lockbox7", "mission4", "lmhold2")
    assert data.HOLDOUT_SOURCES[10:] == ("lockbox7", "mission4", "lmhold2")
    assert r7freeze.FROZEN_HOLDOUTS == ("lockbox", "lockbox6", "mission3", "lmhold") and r7freeze.PREFIX_SOURCES == ("v1", "v2", "lockbox")
    assert [mm.family_of(m) for m in ("resnet50", "swint", "yolo11n", "vgg16", "alexnet", "maxvitt", "vitl32")] == [
        "resnet", "swin", "yolo", "vgg", "alexnet", "maxvit", "vit"]

def test_families_of_the_holdout2_models():
    assert {m: mm.family_of(m) for m in ("resnet152", "wresnet101", "mnasnet13", "vgg19", "swinv2b", "vitl16", "yolo11n-seg")} == {
        "resnet152": "resnet", "wresnet101": "resnet", "mnasnet13": "mobile", "vgg19": "vgg", "swinv2b": "swin", "vitl16": "vit", "yolo11n-seg": "yolo"}

def test_sources_and_static_dirs():
    assert r8data.R8_TRAIN_SOURCES == r7freeze.FROZEN_SOURCES + ("lockbox6", "mission3", "lmhold", "r8a", "r8lm", "r8soak")
    assert set(r8data.R8_TRAIN_SOURCES).isdisjoint(r8data.HOLDOUT2_SOURCES)
    assert "lockbox7_static" not in r8data.R8_STATIC_DIRS and "lockbox6_static" in r8data.R8_STATIC_DIRS
    assert {"alexnet", "vgg16", "inceptionv3", "swinv2s", "swinb", "maxvitt", "shufv2x20"} <= set(r8data.models_r8())

def _cat():
    return pd.DataFrame({"cell_id": ["a", "b", "c", "d", "e"], "source": ["v7", "lockbox6", "r8a", "lockbox7", "v2"]})

def test_r8_table_refuses_a_holdout2_cell():
    t = pd.DataFrame({"cell_ids": ["a;b", "c", "d"]})
    with pytest.raises(ValueError, match="d"):
        r8data.check_r8_table(t, _cat())

def test_r8_table_refuses_pre_fix_and_unknown_cells():
    with pytest.raises(ValueError, match="e"):
        r8data.check_r8_table(pd.DataFrame({"cell_ids": ["a;e"]}), _cat())
    with pytest.raises(ValueError, match="zz"):
        r8data.check_r8_table(pd.DataFrame({"cell_ids": ["a;zz"]}), _cat())
    r8data.check_r8_table(pd.DataFrame({"cell_ids": ["a;b;c"]}), _cat())          # lockbox 6 is training now

def test_disjointness_guard():
    r8data.check_disjoint({"a", "b", "c"}, _cat())
    with pytest.raises(ValueError, match="d"):
        r8data.check_disjoint({"a", "d"}, _cat())
```

- [ ] **Step 2:** `cd analytics && .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_r8data.py`. Expected: ImportError `r8data`; `test_r7_defaults_unchanged` fails on the missing new entries.
- [ ] **Step 3: implement.** `data.SOURCES` and `HOLDOUT_SOURCES` get the new names appended at the end, the first 17 / 10 entries unchanged; `FAMILY` gets `resnet152`, `wresnet101` -> `resnet`; `mnasnet13` -> `mobile`; `vgg19` -> `vgg`; `swinv2b` -> `swin`; `vitl16` -> `vit`; `yolo11n-seg` -> `yolo` under an "R8 holdout 2" comment (no other change). `r8data` follows `r7freeze.build_frozen_table` line for line with the R8 constants (it must not import `lockbox6`); `build_r8_lm` follows `r7.lm_record_table` and adds `sources=("lmhold", "r8lm")` through `lm.lm_cell_table(..., sources=...)`. Where the catalogue lacks an R8 folder (before the lab has run), the builders return what exists and the `real_r8` tests skip (fixture: skip unless `~/pi-power-data/r8a/cells` exists, as `real_p7`).
- [ ] **Step 4:** rerun the test (expected: pass), then the full analytics suite (`cd analytics && .venv/bin/python -m pytest -q -p no:cacheprovider`, about 18 min; green), then the Q1 and `battery-ready --round r6 / r7` checks of the Global Constraints.
- [ ] **Step 5: commit** `R8 Task 3: R8 data layer, sources, guards`.

### Task 4: Power model (Roofline + q_share) and nested selection N1 (analytics) — size M

**Goal.** `mean_P_W` quotes use the Roofline + q_share design with its variant chosen by nested S-LOMO, reproducing the evidence numbers on the R7 table.

**Files.** Create `analytics/r8models.py`, `analytics/tests/test_r8models.py`.

**Interfaces.**
- Consumes: `mode_a._balanced`, `mode_a.conformal_halfwidth`, `mode_a_models` (`M4Physics.power_design`, `_row_weights`, `family_of`); reference: `nested_cv.py` lines 48–75 (ridge helpers) and 149–303, `diag_gates_qshare.py` lines 54–81 (design).
- Produces:
  - `fit_std_ridge(X, y, sw, alpha) -> tuple` and `pred_std_ridge(X, tup) -> np.ndarray` (ported unchanged; equal to `Pipeline(StandardScaler, Ridge(alpha))` with sample weights to 1e-9).
  - `roofline_qshare_design(df: pd.DataFrame, ai0: float) -> np.ndarray` (12 columns: `v2f, v2f*threads, v2f*frac_macs_conv, v2f*log(act_bytes/macs), v2f*log(weight_bytes/macs), v2f*sat, v2f*frac_macs_linear*sat, rig_nov, is_fp16, is_int8*qsh, v2f*is_int8*qsh, is_int8d*qsh` with `sat = ai/(ai+ai0)`, `ai = macs_total/(weight_bytes+act_bytes)`).
  - `POWER_VARIANTS: list[tuple[str, bool, bool, float]]` (23 entries in the order of N1: three `("M4", False, True, a)`, then `(ai0, log, not log, a)` for ai0 in (`"RQ10"`, `"RQ20"`), log in (False, True), a in (0.1, 0.3, 1.0, 3.0, 10.0)).
  - `class PowerR8` with `fit(train: pd.DataFrame, variant: tuple) -> PowerR8`, `predict(df) -> np.ndarray`, `variant_`, `state() -> dict`.
  - `outer_pick(table: pd.DataFrame, m_out: str) -> tuple` (inner S-LOMO over every other model; `mode_a._balanced`; ties: first in grid order).
  - `nested_power(table: pd.DataFrame) -> NestedPower` (dataclass: `pred` aligned to `table`, `picks: list[tuple[str, tuple]]`, `groups: dict[str, dict]` with keys `all_153`-style `all`, `fp32`, `core`, `vit`, `int8`, each carrying `n, k_models, mdape_pct, p90_pct, maxape_pct, qcf, hw_pct, worst_key`; `qcf` = `conformal_halfwidth(|log y/p|, 1/rows-per-model, n_folds=models in the group)`).
  - `select_final(table) -> tuple` (the variant with the lowest balanced full-S-LOMO score).
  - `power_exit_stats(nested: NestedPower) -> dict` -> `{"vit_max_ape_pct", "int8_max_ape_pct", "n_vit", "n_int8"}` (the inputs of P3-b and P3-a_cal).

- [ ] **Step 1: tests** (`analytics/tests/test_r8models.py`; `T = pd.read_csv(<repo>/analytics/reports/r7/mode_a_configs_r7.csv)` with `T["family"] = T["base_model"].map(mm.family_of)`; the evidence module is imported by path with `sys.path.insert(0, <repo>/docs/review/r8-evidence)`)

```python
def test_design_equals_the_evidence_function():
    from diag_gates_qshare import build_roofline_qshare_features as ev
    for ai0 in (10.0, 20.0):
        assert np.allclose(r8m.roofline_qshare_design(T, ai0), ev(T, ai0), rtol=1e-12, atol=0)
    assert r8m.roofline_qshare_design(T, 20.0).shape == (153, 12)

def test_std_ridge_equals_sklearn_pipeline():
    rng = np.random.default_rng(0); X = rng.normal(size=(40, 5)); y = rng.normal(size=40) + 3; sw = rng.uniform(0.5, 2, 40); sw /= sw.mean()
    pipe = Pipeline([("s", StandardScaler()), ("r", Ridge(alpha=0.3))]).fit(X, y, r__sample_weight=sw)
    assert np.allclose(r8m.pred_std_ridge(X, r8m.fit_std_ridge(X, y, sw, 0.3)), pipe.predict(X), atol=1e-9)

def test_variant_grid():
    v = r8m.POWER_VARIANTS
    assert len(v) == 23 and v[:3] == [("M4", False, True, 0.1), ("M4", False, True, 1.0), ("M4", False, True, 10.0)]
    assert v[3] == ("RQ10", False, True, 0.1) and v[8] == ("RQ10", True, False, 0.1) and v[-1] == ("RQ20", True, False, 10.0)

def test_nested_reproduces_the_evidence():
    nest = r8m.nested_power(T)
    g = nest.groups
    assert (g["all"]["n"], g["all"]["k_models"]) == (153, 35)
    assert g["all"]["mdape_pct"] == pytest.approx(2.1702, abs=0.01) and g["all"]["maxape_pct"] == pytest.approx(8.3492, abs=0.01)
    assert g["vit"]["maxape_pct"] == pytest.approx(7.1415, abs=0.01) and g["int8"]["maxape_pct"] == pytest.approx(7.0782, abs=0.01)
    assert g["all"]["qcf"] == pytest.approx(0.0612, abs=0.0005) and g["vit"]["qcf"] == pytest.approx(0.0690, abs=0.0005)
    assert Counter(str(p[1]) for p in nest.picks) == Counter({"('RQ20', False, True, 0.3)": 16, "('RQ20', False, True, 1.0)": 8,
                                                              "('RQ20', False, True, 0.1)": 8, "('RQ20', False, True, 3.0)": 3})
    s = r8m.power_exit_stats(nest)
    assert (s["n_vit"], s["n_int8"]) == (28, 36) and s["vit_max_ape_pct"] <= 8.0 and s["int8_max_ape_pct"] <= 8.0

def test_final_variant_on_the_r7_table():
    assert r8m.select_final(T) == ("RQ20", False, True, 0.3)

def test_outer_pick_ignores_the_held_out_model():
    m = "swint"
    T2 = T.copy(); idx = T2["base_model"] == m
    for c in ("mean_P_W", "energy_mJ"):
        T2.loc[idx, c] = T2.loc[idx, c] * 10.0
    assert r8m.outer_pick(T2, m) == r8m.outer_pick(T, m)

def test_power_model_fit_predict_roundtrip_and_floor():
    mdl = r8m.PowerR8().fit(T, ("RQ20", False, True, 0.3))
    p = mdl.predict(T)
    assert p.shape == (153,) and (p > 0).all() and np.median(np.abs(p / T["mean_P_W"] - 1)) < 0.03
    assert np.allclose(r8m.PowerR8().fit(T, mdl.variant_).predict(T), p)
```

- [ ] **Step 2:** `cd analytics && .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_r8models.py`. Expected: ImportError `r8models`.
- [ ] **Step 3: implement.** Port the named evidence functions into the repo module (the evidence script stays the reference; no import from `docs/`). The log-target variants predict `exp(...)`, the linear ones `max(p, 1e-9)`; `sw = (_row_weights)**2`-equivalent as in `nested_cv.py` (`sw_lin = (1/(y*sqrt(n_per_model)))**2`, `sw_log = 1/n_per_model`, normalised to mean 1). `nested_power` may cache the unordered model pairs as the evidence does (about 3 s); it must not read any column other than the table's. Docstring: why Roofline + q_share (alexnet overshoot of the unbounded `log_act - log_macs` term).
- [ ] **Step 4:** rerun the file (pass, under 60 s); `git status --short` shows the two files.
- [ ] **Step 5: commit** `R8 Task 4: Roofline + q_share power model and nested selection`.

### Task 5: Seen-model regime (K = models), unseen blind energy, blind int8 statistic (analytics) — size M

**Goal.** The seen-model band is the conformal half-width at K = held-out models (the R7 K = 5 bug fixed), the unseen blind energy is `M1Ridge_fp32only`, and the P3-a statistic is computed from the same nested frame.

**Files.** Create `analytics/r8seen.py`, `analytics/tests/test_r8seen.py`.

**Interfaces.**
- Consumes: `r8models` (`fit_std_ridge`, `pred_std_ridge`, `NestedPower`), `mode_a` (`conformal_halfwidth`, `wquantile`), `mode_a_models` (`M4Physics.latency_design`, `features_for`, `feature_matrix`, `_row_weights`); reference: `nested_cv.py` lines 306–402 and 673–861.
- Produces:
  - `LOCO_VARIANTS: list[str]` (the nine names of N3), `seen_pool(table) -> tuple[pd.DataFrame, list[int], list[str]]` (fp32 t = 4 rows, indices of rows whose model has >= 2 configurations, those models).
  - `seen_conformal(log_resid, model_ids, n_models, method="conformal") -> float` (weights `1 / rows of the model`; K = `n_models`; method `"max"` = the largest model-level `|r|` (level 1.0), never narrower than `"conformal"`).
  - `nested_loco(table) -> NestedLoco` (dataclass: `picks, pred, ape, k_models, n_pool, qcf_oof_m, hw_oof_m_pct, loo_coverage_pct, mdape_pct, p90_pct, max_pct, core_mdape_pct, vit_mdape_pct`), `loco_outer_pick(table, i: int) -> str` (inner leave-one-config-out selection for pool row `i`, by MdAPE, ties: first), `select_final_loco(table) -> str` (the variant with the lowest full leave-one-config-out MdAPE) and `fit_seen(table, variant: str) -> SeenModel` (`predict(feats) -> np.ndarray`; the frozen seen-model predictor, fitted on all fp32 t = 4 rows).
  - `class UnseenBlind` (`fit(table)`: `M1Ridge_fp32only`, alpha 1.0 on log energy of fp32 rows, plus the M4 latency NNLS; `predict_energy(df)`, `predict_latency(df)`, `band(group: str) -> float` with groups `core` / `vit` from the S-LOMO frame), `slomo_blind(table, power_pred) -> pd.DataFrame` (columns of `nested_cv_mode_a_e2e.csv`: `pred_E_M4L_RQP`, `pred_E_M1_all`, `pred_E_M1_fp32only`, `pred_lat_M4`), `unseen_stats(table, frame) -> dict` (keys `fp32_113`, `core_fp32`, `vit_fp32`; each `n, k_models, mdape_pct, p90_pct, maxape_pct, qcf, hw_pct` with `qcf` at K = models of the group) and `int8_blind_median(frame, table) -> dict` (`{"M1Ridge_a1_E2E": md, "M4L_x_nested_RQP": md, "statistic": min}` over int8 rows).

- [ ] **Step 1: tests** (R7 table `T` as in Task 4)

```python
def test_nested_loco_reproduces_the_evidence():
    n = r8s.nested_loco(T)
    assert (len(n.pred), n.k_models, n.n_pool) == (93, 23, 105)
    assert Counter(n.picks) == Counter({"LOCO_M1Ridge_a0.01": 73, "LOCO_M1Ridge_a0.1": 20})
    assert n.mdape_pct == pytest.approx(4.3406, abs=0.01) and n.p90_pct == pytest.approx(11.4017, abs=0.01) and n.max_pct == pytest.approx(31.866, abs=0.01)
    assert n.qcf_oof_m == pytest.approx(0.139495, abs=2e-4) and n.hw_oof_m_pct == pytest.approx(13.9948, abs=0.02)
    assert n.loo_coverage_pct == pytest.approx(94.6237, abs=0.01) and n.vit_mdape_pct == pytest.approx(6.7043, abs=0.02)

def test_seen_band_uses_models_not_rows_or_folds(monkeypatch):
    calls = []
    real = mode_a.conformal_halfwidth
    monkeypatch.setattr(mode_a, "conformal_halfwidth", lambda r, w, alpha=0.1, n_folds=None: calls.append(n_folds) or real(r, w, alpha, n_folds))
    models = np.repeat([f"m{i}" for i in range(23)], [5, 4, 4, 4] * 5 + [4, 4, 4])[:93]    # 93 rows, 23 models
    r8s.seen_conformal(np.abs(np.random.default_rng(1).normal(0, 0.1, 93)), models, n_models=23)
    assert calls == [23]
    lvl = lambda k: min(1.0, 0.9 * (1 + 1 / k))
    assert lvl(23) == pytest.approx(0.9391, abs=1e-4) and lvl(93) < lvl(23) and lvl(5) == 1.0       # K = 5 folds saturates the level

def test_max_fallback_widens_never_narrows():
    r = np.array([0.01] * 90 + [0.5] * 3); ids = np.array([f"m{i % 23}" for i in range(93)])
    assert r8s.seen_conformal(r, ids, 23, method="max") == pytest.approx(0.5)
    assert r8s.seen_conformal(r, ids, 23, method="max") >= r8s.seen_conformal(r, ids, 23, method="conformal")

def test_unseen_blind_reproduces_the_evidence():
    p = r8m.nested_power(T)
    f = r8s.slomo_blind(T, p.pred)
    u = r8s.unseen_stats(T, f)
    assert u["core_fp32"]["mdape_pct"] == pytest.approx(6.2461, abs=0.01) and u["core_fp32"]["maxape_pct"] == pytest.approx(46.8178, abs=0.05)
    assert u["core_fp32"]["qcf"] == pytest.approx(0.28013, abs=5e-4) and u["vit_fp32"]["qcf"] == pytest.approx(0.3028, abs=5e-4)

def test_p3a_statistic_is_the_smaller_int8_median():
    f = r8s.slomo_blind(T, r8m.nested_power(T).pred)
    s = r8s.int8_blind_median(f, T)
    assert s["M4L_x_nested_RQP"] == pytest.approx(24.2815, abs=0.02) and s["M1Ridge_a1_E2E"] == pytest.approx(15.2574, abs=0.02)
    assert s["statistic"] == min(s["M4L_x_nested_RQP"], s["M1Ridge_a1_E2E"]) and s["statistic"] > 10.0

def test_loco_pick_ignores_the_held_out_configuration():
    i = r8s.seen_pool(T)[1][0]
    T2 = T.copy(); T2.loc[T2.index[i], "energy_mJ"] *= 10
    assert r8s.loco_outer_pick(T2, i) == r8s.loco_outer_pick(T, i)
```

(the `models = np.repeat(...)` line of the K test is illustrative: any 93-row, 23-model assignment works; the assertion is that the recorded `n_folds` equals the model count, never the row count or 5.)

- [ ] **Step 2:** `... pytest -q -p no:cacheprovider tests/test_r8seen.py`. Expected: ImportError `r8seen`.
- [ ] **Step 3: implement** (port, do not import from `docs/`). The LOCO pair cache of the evidence is an optimisation; the repo version may compute the inner selection directly if it reproduces the numbers. Frozen seen predictor = `fit_seen(table, select_final_loco(table))` where the final variant is the lowest full leave-one-config-out MdAPE.
- [ ] **Step 4:** rerun (pass); `git status --short`.
- [ ] **Step 5: commit** `R8 Task 5: seen-model conformal at K = models, unseen blind energy`.

### Task 6: LM R8 model (SepQuant decode, wbs prefill, seq power) (analytics) — size L

**Goal.** An LM model with the nested-selected combination, a band at K = LM stems, and a coefficients file with a refit check, API-compatible with `lm.LMModel` so `mission.compose` and `tiers.lm_context` accept it.

**Files.** Create `analytics/lm_r8.py`, `analytics/tests/test_lm_r8.py`.

**Interfaces.**
- Consumes: `lm` (`table_row`, `decode_context`, `LMModel.power_design`, `GATED_QUANTS`, `FLOOR`), `mode_a_models._row_weights`, `r8models.fit_std_ridge / pred_std_ridge`, `scipy.optimize.nnls`; reference `nested_cv.py` lines 403–672.
- Produces:
  - `COMBOS: list[tuple[str, str, bool]]` (12: decode in (`"L1"`, `"SepQ_const"`, `"SepQ_L"`) x prefill in (`"L1"`, `"wbs"`) x `seq_pwr` in (False, True), in that nesting order).
  - `class LMR8Model` with `fit(table, combo) -> LMR8Model`, `predict_table(df)`, `predict(model, quant, seq, cpu_mhz, threads=None) -> dict` (the six keys of `LMModel.predict` plus `seq`), `set_band(value, source)`, `band_`, `band_source_`, `seen_`, `state() -> dict`, `from_state(st)`, `r7_meta_` (alias of `r8_meta_`, so `tiers.lm_context` works).
  - `nested_lm(table) -> NestedLM` (dataclass: `pred` six arrays aligned to the gated rows, `picks`, `stats` dict with `dec_ms_md_pct, dec_mJ_md_pct, pre_ms_md_pct, pre_mJ_md_pct, p90_e_pct, r_pref_dec_log`), `select_final_lm(table) -> tuple`, `lm_band(nested, table) -> float` (`conformal_halfwidth` of the pooled decode + prefill mJ |log residuals|, weights `1 / cells of the stem`, `n_folds = number of stems`), `lm_p4_stats(nested) -> dict` (`P4-a` = max(dec ms, dec mJ) median, `P4-b` = max(pre ms, pre mJ) median).
  - `write_lm_r8_model(table_path, combo, band_q, exits, protocol_commit, out=None) -> Path` (schema `r8-lm-1`, keys of `lm.R7_LM_KEYS` plus `combo`, `band_q`; `band` = `sinh(band_q)`), `load_lm_r8(path=None) -> LMR8Model | None` (sha256 check of the table, refit check `lm._state_diff` within `lm.REFIT_RTOL`).

- [ ] **Step 1: tests** (`LT = pd.read_csv(<repo>/analytics/reports/r7/lm_table.csv)`, gated rows only)

```python
def test_combo_grid():
    assert len(lmr8.COMBOS) == 12 and lmr8.COMBOS[0] == ("L1", "L1", False) and lmr8.COMBOS[-1] == ("SepQ_L", "wbs", True)

def test_nested_lm_reproduces_the_evidence():
    n = lmr8.nested_lm(LT)
    s = n.stats
    assert s["dec_ms_md_pct"] == pytest.approx(5.6574, abs=0.01) and s["dec_mJ_md_pct"] == pytest.approx(4.1595, abs=0.01)
    assert s["pre_ms_md_pct"] == pytest.approx(2.4374, abs=0.01) and s["pre_mJ_md_pct"] == pytest.approx(2.9938, abs=0.01)
    assert s["p90_e_pct"] == pytest.approx(12.9446, abs=0.02) and s["r_pref_dec_log"] == pytest.approx(0.3398, abs=0.005)
    p4 = lmr8.lm_p4_stats(n)
    assert p4["P4-a"] <= 10.0 and p4["P4-b"] <= 15.0
    assert lmr8.select_final_lm(LT) == ("SepQ_const", "wbs", True)

def test_lm_band_k_is_the_stem_count(monkeypatch):
    calls = []
    real = mode_a.conformal_halfwidth
    monkeypatch.setattr(mode_a, "conformal_halfwidth", lambda r, w, alpha=0.1, n_folds=None: calls.append(n_folds) or real(r, w, alpha, n_folds))
    n = lmr8.nested_lm(LT)
    q = lmr8.lm_band(n, LT)
    assert calls == [5] and q == pytest.approx(0.3341, abs=0.0005)          # 5 stems in the R7 table; 10 on R8_TABLE, level 0.99

def test_outer_pick_ignores_the_held_out_stem():
    LT2 = LT.copy(); m = "tinyllama-1.1b"; idx = LT2["model"] == m
    for c in ("decode_ms_per_token", "decode_mJ_per_token", "prefill_ms_per_token", "prefill_mJ_per_token", "decode_P_W", "prefill_P_W"):
        LT2.loc[idx, c] = LT2.loc[idx, c] * 10.0
    assert lmr8.outer_pick_lm(LT2, m) == lmr8.outer_pick_lm(LT, m)

def test_seq_power_removes_the_prefill_undershoot():
    off = lmr8.LMR8Model().fit(LT, ("SepQ_const", "wbs", False)).predict_table(LT)
    on = lmr8.LMR8Model().fit(LT, ("SepQ_const", "wbs", True)).predict_table(LT)
    sel = (LT["quant"] == "fp32") & (LT["seq"] == 256) if (LT["seq"] == 256).any() else (LT["quant"] == "fp32") & (LT["seq"] == 512)
    e = lambda p: np.median(np.abs(p["prefill_P_W"][sel] / LT["prefill_P_W"][sel] - 1))
    assert e(on) <= e(off)

def test_state_roundtrip_and_refit_check(tmp_path):
    out = lmr8.write_lm_r8_model(TABLE_COPY, ("SepQ_const", "wbs", True), 0.3341, {"P4-a": "met", "P4-b": "met", "P4-c": "met"}, "abc", out=tmp_path / "m.json")
    m = lmr8.load_lm_r8(out)
    assert m.r7_meta_["calibrated_ok"] is True and set(m.r7_meta_["gated_quants"]) == {"fp32", "int8-dynamic"}
    assert m.band_ == pytest.approx(math.sinh(0.3341)) and m.band_source_ == "lomo"
    doc = json.loads(out.read_text()); doc["coefficients"]["decode_coef"][0] *= 1.01; out.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="refit"):
        lmr8.load_lm_r8(out)

def test_predict_is_compatible_with_mission_compose():
    m = lmr8.LMR8Model().fit(LT, ("SepQ_const", "wbs", True)).set_band(0.3, "lomo")
    r = m.predict("qwen3-0.25b", "fp32", 128, 2400)
    assert set(r) >= {"prefill_ms_per_token", "prefill_P_W", "prefill_mJ_per_token", "decode_ms_per_token", "decode_P_W", "decode_mJ_per_token", "seq"}
```

(`TABLE_COPY` = a tmp copy of `lm_table.csv`; the `sel` line of the seq-power test may use the rows of the table that exist, any fp32 row with `seq >= 256`; the assertion is "no worse".)

- [ ] **Step 2:** `... pytest -q -p no:cacheprovider tests/test_lm_r8.py`. Expected: ImportError `lm_r8`.
- [ ] **Step 3: implement.** The per-quant NNLS and the standardised weighted ridge follow `fit_pred_combo` of the evidence (decode `SepQ_const`: fp32 `[wb, kvb, wb*u, 1]`, int8-dynamic `[wb*u, kvb*u, u, 1]`; `SepQ_L`: fp32 `[wb, kvb, wb*u]`, int8 `[wb*u, kvb*u, L*u]`; prefill `wbs`: fp32 `[wb/s, wb*u/s, mac*u, att*u, 1/s, u]`, int8 `[wb*u/s, mac*u, att*u, 1/s, u]`; `seq_pwr` adds `(1-i8)*v2f*log(s)` and `i8*v2f*log(s)` to the prefill power design only; power ridge alpha 1.0, weights `_row_weights**2` normalised). `L1` columns as `LMModel.decode_design / prefill_design` fitted per quant. State holds every coefficient vector so `from_state` refits nothing. `outer_pick_lm` is the inner leave-one-stem-out selection by the balanced mean mJ score of the evidence (`0.5 * (mean per-stem decode median + mean per-stem prefill median)`).
- [ ] **Step 4:** rerun (pass); `git status --short`.
- [ ] **Step 5: commit** `R8 Task 6: LM R8 model with SepQuant, wbs and seq power`.

### Task 7: Peak model R8 (analytics) — size S

**Goal.** Peak ratios are the 0.975 quantile over per-cell ratios with the 15-cell family rule, recomputed from raw cells, with the coverage exit statistic.

**Files.** Create `analytics/peaks_r8.py`, `analytics/tests/test_peaks_r8.py`. Do not edit `peaks.py`.

**Interfaces.**
- Consumes: `peaks` (`peaks_table`, `kind_of`, `peak_family`, `POOLED`, `PEAK_MODEL_COLS`, `R7_KINDS`, `r7_train_cells`).
- Produces: `PEAK_Q = 0.975`, `FALLBACK_Q = 0.985`, `MIN_FAMILY_CELLS = 15`; `cell_ratios(df: pd.DataFrame) -> pd.DataFrame` (one row per (cell, base_model, kind): max over the cell's phases of `P_W_p99_10ms / mean_P_W` and `P_W_max_1ms / mean_P_W`, plus `family`); `peak_model_r8(df, q=PEAK_Q) -> pd.DataFrame` (columns `PEAK_MODEL_COLS`, `np.quantile(..., q)` with the default linear method); `peak_ratios_r8(model, base_model, kind, min_cells=MIN_FAMILY_CELLS) -> dict | None`; `peak_coverage(cells: pd.DataFrame, model: pd.DataFrame) -> float` (S-peak: fraction of (cell, kind) rows whose `r_max_1ms` is <= `peak_ratios_r8(...)["r_max_1ms"]`); `build_r8_peak_model(cat, ids, q=PEAK_Q, out=None) -> tuple[pd.DataFrame, float]` (model, coverage).

- [ ] **Step 1: tests** (`analytics/tests/test_peaks_r8.py`)

```python
import numpy as np, pandas as pd, pytest
import peaks, peaks_r8 as pk8

def _cells(n, model="regnetx400", hi=lambda k: 1 + k / 20.0, p99=lambda k: 1 + k / 40.0, start=0):
    k = np.arange(1, n + 1)
    return pd.DataFrame({"cell_id": [f"{model}_{start + i}" for i in range(n)], "base_model": model, "phase": "forward", "mean_P_W": 5.0,
                         "P_W_p99_10ms": 5.0 * p99(k), "P_W_max_1ms": 5.0 * hi(k)})

def test_constants():
    assert (pk8.PEAK_Q, pk8.FALLBACK_Q, pk8.MIN_FAMILY_CELLS) == (0.975, 0.985, 15)

def test_quantile_is_the_linear_one_and_exact():
    m = pk8.peak_model_r8(_cells(40))
    r = m[(m["family"] == "regnet") & (m["kind"] == "infer")].iloc[0]
    assert r["r_max_1ms"] == pytest.approx(2.95125, abs=1e-9) and r["r_p99_10ms"] == pytest.approx(1.975625, abs=1e-9) and r["n_cells"] == 40

def test_parity_with_peaks_at_the_old_quantile():
    df = pd.concat([_cells(30), _cells(12, "convnextt", start=100), _cells(7, "vitb16", start=200)])
    pd.testing.assert_frame_equal(pk8.peak_model_r8(df, q=0.90), peaks.peak_model(df))

def test_cell_ratio_is_the_max_over_the_cells_phases():
    df = pd.DataFrame({"cell_id": ["a", "a"], "base_model": "resnet50", "phase": ["forward", "warmup"], "mean_P_W": 5.0,
                       "P_W_p99_10ms": [7.0, 8.0], "P_W_max_1ms": [7.5, 9.5]})
    c = pk8.cell_ratios(df)
    assert len(c) == 1 and c.iloc[0]["r_max_1ms"] == pytest.approx(1.9) and c.iloc[0]["kind"] == "infer"

@pytest.mark.parametrize("n_own, expect", [(14, 2.0), (15, 1.2)])
def test_family_rule_boundary_at_15_cells(n_own, expect):
    df = pd.concat([_cells(n_own, "regnetx400", hi=lambda k: 1.2), _cells(60, "mbv2", hi=lambda k: 2.0, start=500)])
    m = pk8.peak_model_r8(df)
    assert pk8.peak_ratios_r8(m, "regnetx400", "infer")["r_max_1ms"] == pytest.approx(expect)
    assert peaks.peak_ratios(m, "regnetx400", "infer")["r_max_1ms"] == pytest.approx(1.2 if n_own >= 5 else 2.0)     # the R7 rule is untouched

def test_coverage_of_the_model_on_its_own_cells():
    df = _cells(40)
    assert pk8.peak_coverage(pk8.cell_ratios(df), pk8.peak_model_r8(df)) == pytest.approx(0.975)
    assert pk8.peak_coverage(pk8.cell_ratios(df), pk8.peak_model_r8(df, q=pk8.FALLBACK_Q)) >= 0.975
    assert pk8.peak_coverage(pk8.cell_ratios(df), pk8.peak_model_r8(df, q=1.0)) == pytest.approx(1.0)

def test_pooled_row_and_missing_family():
    m = pk8.peak_model_r8(_cells(20))
    assert pk8.peak_ratios_r8(m, "unknownnet", "infer") is not None and pk8.peak_ratios_r8(m, "regnetx400", "decode") is None
```

- [ ] **Step 2:** `... pytest -q -p no:cacheprovider tests/test_peaks_r8.py`. Expected: ImportError `peaks_r8`.
- [ ] **Step 3: implement.** `cell_ratios` and the family loop are `peaks.peak_model` with `q` and the min-cells threshold as parameters; `peak_model_r8(df, q)` writes the same columns, sort order and pooled `*` rows; `build_r8_peak_model` reads the cells of `r8data.peak_cell_ids`, builds `peaks.peaks_table(sub)` (as `peaks.build_r7_peak_model`, with its R7_KINDS rule for LM cells), returns the model and its coverage; the caller (Task 10) decides the 0.985 fallback.
- [ ] **Step 4:** rerun (pass).
- [ ] **Step 5: commit** `R8 Task 7: peak model R8 (0.975, 15 cells, per-cell ratios)`.

### Task 8: Soak model, D3 = A (analytics) — size S

**Goal.** Missions longer than 30 min get a duty-weighted soak factor and a long-idle correction fitted on long runs, with the leave-one-long-run-out exit statistic; D3 = B (scope bound) is available mechanically.

**Files.** Create `analytics/soak_r8.py`, `analytics/tests/test_soak_r8.py`. Do not edit `deploy.py` or `mission.py`.

**Interfaces.**
- Produces: `SOAK_SCOPE_S = 1800.0` (equal to `deploy.SOAK_RAMP_S`); `class SoakModel` (`f_soak: float`, `idle_ratio: float`, `predict(pred_no_soak_J, infer_duty, idle_share) -> float` = `pred * (1 + (f_soak - 1) * infer_duty) * (1 - idle_share + idle_share * idle_ratio)`, `state()`, `from_state`); `fit_soak(runs: pd.DataFrame) -> SoakModel` (runs columns `run_id, truth_J, pred_no_soak_J, infer_duty, idle_share`; bounded least squares of the log ratio `log(truth / pred)` over `f_soak` in [1.0, 1.2] and `idle_ratio` in [0.9, 1.1], start (1.05, 1.0), `scipy.optimize.least_squares`); `loo_long_runs(runs) -> pd.DataFrame` (columns `run_id, signed_err, ape`); `soak_exit_stat(loo) -> float` (max `ape` in percent); `scope_reason(duration_s: float, soak_enabled: bool) -> str | None` (None when enabled or `duration_s <= SOAK_SCOPE_S`, else `"longer than 30 min (D3 = B)"`); `SOAK_UNC = 0.02` (spec section 3.3, "Lever 9 duty soak unc"); `apply_soak(res: dict, model: SoakModel, soak_unc: float = SOAK_UNC) -> dict` (`res` = a `mission.compose` result composed with `soak=None`: when `duration_s > SOAK_SCOPE_S`, `E_J`, `lo_J`, `hi_J` are multiplied by `k = model.predict(E_J, infer_duty, idle_share) / E_J` with the duties read from `res["phases"]` (`kind == "infer"` / `"generate"` time over `duration_s`, idle energy share), `hi_J` and `lo_J` are widened by `soak_unc * E_infer` in quadrature with their existing spread, the flag `soak model (duty-weighted)` replaces `mission.SOAK_NOT_MODELLED`; a shorter mission is returned unchanged).

- [ ] **Step 1: tests**

```python
def _runs(f=1.06, rho=0.99, noise=None):
    rows = []
    for i, (d, w) in enumerate([(0.221, 0.777), (0.95, 0.03), (0.97, 0.02)]):          # M3B-like, and two near-continuous soaks
        pred = 10000.0 + 1000 * i
        truth = pred * (1 + (f - 1) * d) * (1 - w + w * rho) * (1 + (0 if noise is None else noise[i]))
        rows.append({"run_id": f"r{i}", "truth_J": truth, "pred_no_soak_J": pred, "infer_duty": d, "idle_share": w})
    return pd.DataFrame(rows)

def test_fit_recovers_the_generating_parameters():
    m = soak.fit_soak(_runs(1.06, 0.99).iloc[[0, 1]])
    assert m.f_soak == pytest.approx(1.06, abs=1e-4) and m.idle_ratio == pytest.approx(0.99, abs=1e-4)

def test_duty_weighting_is_what_the_evidence_says():
    # evidence (rev1_audit.txt): M3B truth 10151.902 J, no-soak error -0.305 %, infer duty 0.221, f = 1.057 -> +0.952 % (global factor: +5.4 %)
    pred = 10151.902 * (1 - 0.00305)
    m = soak.SoakModel(1.057, 1.0)
    assert 100 * (m.predict(pred, 0.221, 0.777) / 10151.902 - 1) == pytest.approx(0.952, abs=0.03)
    assert 100 * (pred * 1.057 / 10151.902 - 1) == pytest.approx(5.4, abs=0.1)

def test_loo_on_exact_data_is_zero_and_the_exit_is_met():
    loo = soak.loo_long_runs(_runs())
    assert loo["ape"].max() < 1e-6 and soak.soak_exit_stat(loo) <= 3.0

def test_loo_flags_a_run_that_breaks_the_model():
    loo = soak.loo_long_runs(_runs(noise=[0.0, 0.0, 0.05]))
    assert soak.soak_exit_stat(loo) > 3.0 and set(loo["run_id"]) == {"r0", "r1", "r2"}

def test_scope_bound_when_d3_is_b():
    assert soak.SOAK_SCOPE_S == 1800.0 == deploy.SOAK_RAMP_S
    assert soak.scope_reason(2160, soak_enabled=False) == "longer than 30 min (D3 = B)"
    assert soak.scope_reason(1800, soak_enabled=False) is None and soak.scope_reason(2160, soak_enabled=True) is None

def test_apply_soak_scales_a_long_mission_and_leaves_a_short_one():
    ph = lambda kind, E, d: {"kind": kind, "E_J": E, "duration_s": d}
    long_ = {"E_J": 1000.0, "lo_J": 950.0, "hi_J": 1050.0, "duration_s": 2160.0, "flags": [mission.SOAK_NOT_MODELLED],
             "phases": [ph("infer", 300.0, 650.0), ph("idle", 700.0, 1510.0)]}
    out = soak.apply_soak(long_, soak.SoakModel(1.06, 1.0))
    k = 1 + 0.06 * (650.0 / 2160.0)
    assert out["E_J"] == pytest.approx(1000.0 * k) and "soak model (duty-weighted)" in out["flags"] and mission.SOAK_NOT_MODELLED not in out["flags"]
    assert out["hi_J"] - out["E_J"] > 50.0 * k and out["E_J"] - out["lo_J"] > 50.0 * k
    short = {**long_, "duration_s": 1500.0}
    assert soak.apply_soak(short, soak.SoakModel(1.06, 1.0)) == short

def test_state_roundtrip():
    m = soak.SoakModel(1.04, 0.995)
    assert soak.SoakModel.from_state(json.loads(json.dumps(m.state()))).predict(100.0, 0.5, 0.3) == m.predict(100.0, 0.5, 0.3)
```

- [ ] **Step 2:** `... pytest -q -p no:cacheprovider tests/test_soak_r8.py`. Expected: ImportError `soak_r8`.
- [ ] **Step 3: implement** per the interface. With two training runs and two parameters the fit is exactly determined: that is the pre-registered design (the exit check judges the held-out run); no extra prior. A missing or NaN column raises ValueError. `loo_long_runs` fits on the other runs and reports the held-out run's signed error of `predict` against `truth_J` (fraction, with `ape = abs`); it needs at least three runs.
- [ ] **Step 4:** rerun (pass).
- [ ] **Step 5: commit** `R8 Task 8: soak model with leave-one-long-run-out`.

### Task 9: Tiers R8 — rules, int8 and ViT precedence, additive R8 score-frame readers (analytics) — size M

**Goal.** One tier function applies the P8-4 rules in their precedence, and the existing score-frame readers accept the R8 holdout names without changing their defaults.

**Files.** Create `analytics/tiers_r8.py`, `analytics/tests/test_tiers_r8.py`. Modify (additive) `analytics/tiers.py`: `split_flags(frames, m=MARGIN, frozen_m=None, holdout_sets=("lockbox6", "lmhold"))` (the two names in `need = ...` become `holdout_sets[0]` / `holdout_sets[1]`) and `read_score_frames(out_dir=None, prefixes=("lockbox6", "lmhold"))` (the loop variable list). Defaults reproduce today's behaviour exactly.

**Interfaces.**
- Consumes: `tiers` (`Request`, `Context`, `Tier`, `tier_of`, `CALIBRATED`, `BLIND`, `WIDE`, `REFUSE`, `precision_of_quant`), `r7freeze.VIT_FAMILIES`, `soak_r8.scope_reason`.
- Produces: `R8_RULES_SCHEMA = "r8-rules-1"`; `@dataclass(frozen=True) class R8Context(tiers.Context)` with `int8_cal_enabled: bool = False`, `int8_blind_enabled: bool = False`, `int8_families: frozenset = frozenset()` (pairs `(family, quant)` present in the training table), `soak_enabled: bool = True`; `tier_context_r8(ctx: tiers.Context, rules: dict, int8_families, timings=None) -> R8Context`; `tier_of_r8(req: tiers.Request, ctx: R8Context, timed: bool) -> tiers.Tier`; `mission_scope_tier(duration_s: float, ctx: R8Context) -> tiers.Tier | None`; `rules_from_statuses` is in Task 10.

**Precedence of `tier_of_r8`** (first match wins): fp16 -> refuse; threads != 4 or batch != 1 -> refuse (via `tiers.tier_of`); int8 quant: int8-static on a ViT-family model -> refuse; int8-dynamic on a non-ViT model -> refuse (no training rows for a quote); `timed` and not `int8_cal_enabled` -> refuse; not `timed` and not `int8_blind_enabled` -> refuse; `(family, quant)` not in `int8_families` -> refuse; then the delegate `tiers.tier_of` on `dataclasses.replace(ctx, train_precisions=ctx.train_precisions | {"int8"})` (ViT cap, calibrated, blind rules unchanged); fp32 -> `tiers.tier_of(req, ctx)`; LLM requests -> `tiers.tier_of`.

- [ ] **Step 1: tests**

```python
FAM = {"resnet50": "resnet", "shufv2x15": "mobile", "yolo11n": "yolo", "swint": "swin", "swins": "swin", "vitb16": "vit", "vitb32": "vit",
       "alexnet": "alexnet", "swinv2b": "swin"}
def ctx(**kw):
    base = tiers.Context(train_models=frozenset(FAM) - {"swinv2b", "shufv2x15"} | {"mbv2"}, train_precisions=frozenset({"fp32"}), macs_lo=4e7, macs_hi=8e10,
                         trained_classes=frozenset({"conv", "linear"}))
    return t8.tier_context_r8(base, RULES(**kw), {("resnet", "int8-static"), ("mobile", "int8-static"), ("swin", "int8-dynamic"), ("vit", "int8-dynamic")},
                              timings={("resnet50", 288, "int8-static"): object(), ("swins", 288, "int8-dynamic"): object(), ("swins", 224, "fp32"): object(),
                                       ("alexnet", 224, "int8-dynamic"): object(), ("vitb32", 320, "int8-static"): object(), ("shufv2x15", 224, "int8-static"): object(),
                                       ("shufv2x15", 224, "fp16"): object()})

A = dict(int8_cal_enabled=True, int8_blind_enabled=False, vit_supported=True)
B = dict(int8_cal_enabled=False, int8_blind_enabled=False, vit_supported=False)
MATRIX = [   # model, imgsz, quant, timed, tier under rules A, tier under rules B
    ("resnet50", 224, "fp32", False, "blind-supported", "blind-supported"),
    ("resnet50", 288, "int8-static", True, "calibrated", "refuse"),
    ("resnet50", 288, "int8-static", False, "refuse", "refuse"),
    ("alexnet", 224, "int8-dynamic", True, "refuse", "refuse"),
    ("swins", 288, "int8-dynamic", True, "calibrated", "refuse"),
    ("swins", 224, "fp32", True, "calibrated", "wide"),
    ("vitb32", 320, "int8-static", True, "refuse", "refuse"),
    ("shufv2x15", 224, "fp16", True, "refuse", "refuse"),
    ("shufv2x15", 224, "int8-static", True, "calibrated", "refuse"),
    ("swinv2b", 224, "fp32", False, "blind-supported", "wide"),
]
@pytest.mark.parametrize("model,imgsz,quant,timed,a,b", MATRIX)
def test_tier_matrix_r8(model, imgsz, quant, timed, a, b):
    for kw, want in ((A, a), (B, b)):
        req = tiers.Request(model=model, imgsz=imgsz, quant=quant, macs=1e9)
        assert t8.tier_of_r8(req, ctx(**kw), timed).tier == want, (model, quant, kw)

def test_blind_int8_unlocks_only_with_p3a():
    c = ctx(int8_cal_enabled=True, int8_blind_enabled=True, vit_supported=True)
    assert t8.tier_of_r8(tiers.Request(model="resnet50", imgsz=224, quant="int8-static", macs=1e9), c, False).tier == "blind-supported"

def test_thread_and_batch_refusals_survive():
    assert t8.tier_of_r8(tiers.Request(model="resnet50", threads=1, macs=1e9), ctx(**A), False).tier == "refuse"
    assert t8.tier_of_r8(tiers.Request(model="resnet50", batch=2, macs=1e9), ctx(**A), False).tier == "refuse"

def test_mission_scope_tier_d3_b():
    assert t8.mission_scope_tier(2160, ctx(**A, soak_enabled=False)).tier == "wide" and t8.mission_scope_tier(2160, ctx(**A)) is None
    assert t8.mission_scope_tier(1800, ctx(**A, soak_enabled=False)) is None

def test_split_flags_default_holdout_sets_unchanged():
    f = _frames(["lockbox6"])                         # one scored set only
    out = tiers.split_flags(f)
    assert out["BATTERY_READY_LLM"]["gates"][0]["value"].endswith("lmhold not scored")
    out8 = tiers.split_flags(_frames(["lockbox7"]), holdout_sets=("lockbox7", "lmhold2"))
    assert out8["BATTERY_READY_LLM"]["gates"][0]["value"].endswith("lmhold2 not scored")

def test_read_score_frames_prefixes(tmp_path):
    for p in ("lockbox7", "lmhold2"):
        for k in ("energy", "missions", "peaks"):
            pd.DataFrame({"holdout": [p]}).to_csv(tmp_path / f"{p}_{k}.csv", index=False)
        (tmp_path / f"{p}_score_meta.json").write_text(json.dumps({"exploratory": False}))
    f = tiers.read_score_frames(tmp_path, prefixes=("lockbox7", "lmhold2"))
    assert f["scored"] == {"lockbox7", "lmhold2"} and tiers.read_score_frames(tmp_path) is None
```

(`RULES(**kw)` builds the rules dict of P8-4 from its keywords (`int8_cal_enabled`, `int8_blind_enabled`, `vit_supported`, `soak_enabled=True`) with `fp16_enabled False`, `capped_families` derived from `vit_supported`, `train_precisions ["fp32"]`; `_frames` is a small helper returning `{"energy": df, "missions": df, "peaks": df, "scored": set(...)}` of empty-typed frames with the required columns. The B-column "wide" for `swins` fp32 timed and for `swinv2b` is the ViT cap.)

- [ ] **Step 2:** `... pytest -q -p no:cacheprovider tests/test_tiers_r8.py`. Expected: ImportError `tiers_r8`; the two score-frame tests fail on the unexpected keyword.
- [ ] **Step 3: implement** the two additive keywords and the new module. R7 callers pass nothing new, so every R7 output is byte-identical.
- [ ] **Step 4:** rerun (pass), then `tests/test_tiers.py tests/test_r7freeze.py tests/test_lockbox6.py tests/test_lmhold.py` (unchanged green), then the full analytics suite, Q1, `battery-ready --round r6` and `--round r7` against `/tmp/r7_battery_before.txt`.
- [ ] **Step 5: commit** `R8 Task 9: tiers R8 and additive score-frame readers`.

### Task 10: `r8.py` runner — nested-select, exit-checks, rules, pre-registration guard (analytics) — size L

**Goal.** One command fits nothing final but runs every nested selection of P8-2 on the R8 training frames, writes the exit checks of P8-3, and turns them into the rules of P8-4 mechanically.

**Files.** Create `analytics/r8.py`, `analytics/tests/test_r8.py`. Modify (additive) `analytics/cli.py` (one `COMMANDS["r8"]` entry, handler `cmd_r8`, whose `add_args` adds sub-subparsers `nested-select`, `exit-checks` with `dest="r8_cmd"`; `freeze` is added by Task 11). Depends on Tasks 3–8.

**Interfaces.**
- Consumes: `r8data` (`build_r8_table`, `build_r8_lm`, `peak_cell_ids`, `long_runs`), `r8models` (`nested_power`, `select_final`, `power_exit_stats`), `r8seen` (`nested_loco`, `slomo_blind`, `int8_blind_median`, `unseen_stats`), `lm_r8` (`nested_lm`, `select_final_lm`, `lm_p4_stats`, `lm_band`, `write_lm_r8_model`), `peaks_r8` (`build_r8_peak_model`, `PEAK_Q`, `FALLBACK_Q`), `soak_r8` (`fit_soak`, `loo_long_runs`, `soak_exit_stat`), `r7` (`EXIT_COLUMNS`, `EXIT_STATUSES`, `exit_row`, the P4-c pairs rule `phase4_exit` helpers).
- Produces in `r8`:
  - `HERE`, `PLAN = HERE.parent / "docs/superpowers/plans/2026-12-06-r8-implementation.md"`, `PREREG_HEADING = "## Pre-registered R8 protocol"`, `PREREG_COMMIT: str` (the full SHA of the commit that holds this plan, given in the task brief; nothing is measured or frozen before it), `OUT = HERE / "reports" / "r8"`, `EXIT_CHECKS = OUT / "exit_checks.csv"`, `CRITERIA = ("P3-b", "P3-a_cal", "P3-a", "P4-a", "P4-b", "P4-c", "S-seen", "S-peak", "S-soak")`, `BOUNDS = {"P3-b": 8.0, "P3-a_cal": 8.0, "P3-a": 10.0, "P4-a": 10.0, "P4-b": 15.0, "P4-c": 5.0, "S-seen": 90.0, "S-peak": 94.0, "S-soak": 3.0}`, `RULES_SCHEMA = "r8-rules-1"`.
  - `prereg_section(text: str) -> str` (from `PREREG_HEADING` up to, not including, the next line starting with `## `), `header_line(kind: str = "") -> str` (`prereg_commit <sha> plan <path>` plus ` exploratory`).
  - `nested_select(table, lm_table, *, cat=None, out=None, seed: int = 0) -> dict` (runs N1–N5 and the soak leave-one-long-run-out where the inputs exist; with `cat=None` the peak and soak parts are `not evaluable`; writes under `out`: `mode_a_configs_r8.csv`, `lm_table_r8.csv`, `nested_select.csv` (one row per outer pick of N1, N2, N3), `lm_r8_model.json` (final combination refit from `lm_table_r8.csv`), `peak_model_r8.csv`, `soak_model.json`).
  - `exit_checks(results: dict) -> pd.DataFrame` (one `r7.exit_row` per `CRITERIA` id in that order: `statistic` text, `value_pct`, `bound_pct = BOUNDS[id]`, `status` `met` iff the statistic satisfies the bound inclusively and `n >= 3`, else `not met`, `not evaluable` when the statistic is NaN or its inputs are missing) and `write_exit_checks(df, out) -> Path`.
  - `freeze_rules(exit_checks: pd.DataFrame, margin: float = 0.25) -> dict` (P8-4; a missing or duplicated criterion row raises ValueError; only the exact status `met` enables).
  - `build_parser`, `main(argv=None) -> int`; in `cli.py`: `cli.py r8 nested-select [--out DIR] [--r7-tables]` (default: the data root through `r8data`; `--r7-tables` reads the committed `reports/r7/mode_a_configs_r7.csv` and `lm_table.csv`, the reproduction path) and `cli.py r8 exit-checks [--in DIR]`.

- [ ] **Step 1: tests** (`analytics/tests/test_r8.py`)

```python
def test_bounds_in_the_code_equal_the_protocol_section():
    sec = r8.prereg_section(Path(r8.PLAN).read_text())
    for cid, b in r8.BOUNDS.items():
        row = next(l for l in sec.splitlines() if l.startswith(f"| {cid} |"))
        assert re.search(rf"(?<![\d.]){b:g}(\.0)? %", row), cid

def test_prereg_section_is_byte_identical_to_the_commit():
    at_commit = subprocess.run(["git", "show", f"{r8.PREREG_COMMIT}:docs/superpowers/plans/2026-12-06-r8-implementation.md"],
                               capture_output=True, text=True, cwd=REPO)
    assert at_commit.returncode == 0, "the pre-registration commit is not in this clone: fetch it, do not skip"
    assert r8.prereg_section(at_commit.stdout) == r8.prereg_section(Path(r8.PLAN).read_text())

def test_header_line():
    assert r8.header_line().startswith(f"prereg_commit {r8.PREREG_COMMIT} plan docs/superpowers/plans/2026-12-06-r8-implementation.md")
    assert r8.header_line("exploratory").endswith(" exploratory")

def _res(**over):
    base = {"P3-b": 7.1415, "P3-a_cal": 7.0782, "P3-a": 15.2574, "P4-a": 5.6574, "P4-b": 2.9938, "P4-c": 3.0, "S-seen": 94.6237, "S-peak": 96.0, "S-soak": 1.2}
    return {k: {"value": over.get(k, v), "n": 36} for k, v in base.items()}

def test_exit_statuses_on_the_evidence_numbers():
    d = r8.exit_checks(_res()).set_index("criterion_id")
    assert list(d.index) == list(r8.CRITERIA)
    assert d["status"].to_dict() == {"P3-b": "met", "P3-a_cal": "met", "P3-a": "not met", "P4-a": "met", "P4-b": "met", "P4-c": "met",
                                     "S-seen": "met", "S-peak": "met", "S-soak": "met"}

@pytest.mark.parametrize("cid,bound", [("P3-b", 8.0), ("P3-a_cal", 8.0), ("P4-a", 10.0), ("P4-b", 15.0), ("P4-c", 5.0), ("S-soak", 3.0)])
def test_upper_bounds_are_inclusive(cid, bound):
    assert r8.exit_checks(_res(**{cid: bound})).set_index("criterion_id").loc[cid, "status"] == "met"
    assert r8.exit_checks(_res(**{cid: bound + 1e-6})).set_index("criterion_id").loc[cid, "status"] == "not met"

@pytest.mark.parametrize("cid,bound", [("S-seen", 90.0), ("S-peak", 94.0)])
def test_lower_bounds_are_inclusive(cid, bound):
    assert r8.exit_checks(_res(**{cid: bound})).set_index("criterion_id").loc[cid, "status"] == "met"
    assert r8.exit_checks(_res(**{cid: bound - 1e-6})).set_index("criterion_id").loc[cid, "status"] == "not met"

def test_nan_and_few_rows_are_not_evaluable():
    r = _res(); r["P3-b"] = {"value": float("nan"), "n": 28}; r["P4-a"] = {"value": 5.0, "n": 2}
    d = r8.exit_checks(r).set_index("criterion_id")
    assert d.loc["P3-b", "status"] == "not evaluable" and d.loc["P4-a", "status"] == "not evaluable"

def test_rules_all_met_and_each_miss_flips_exactly_its_fields():
    ok = r8.freeze_rules(r8.exit_checks(_res(**{"P3-a": 5.0})))
    want_ok = {"int8_cal_enabled": True, "int8_blind_enabled": True, "vit_supported": True, "llm_blind_candidate": True,
               "llm_calibrated_enabled": True, "fp16_enabled": False, "seen_band": "conformal", "peak_q": 0.975, "soak_enabled": True,
               "train_precisions": ["fp32", "int8"], "capped_families": [], "margin": 0.25, "schema": "r8-rules-1"}
    assert {k: ok[k] for k in want_ok} == want_ok
    flips = {"P3-b": {"vit_supported": False, "capped_families": ["vit", "swin", "maxvit"]}, "P3-a_cal": {"int8_cal_enabled": False},
             "P3-a": {"int8_blind_enabled": False, "train_precisions": ["fp32"]}, "P4-a": {"llm_blind_candidate": False},
             "P4-b": {"llm_blind_candidate": False}, "P4-c": {"llm_calibrated_enabled": False}, "S-seen": {"seen_band": "max"},
             "S-peak": {"peak_q": 0.985}, "S-soak": {"soak_enabled": False}}
    for cid, change in flips.items():
        miss = {"P3-b": 9.0, "P3-a_cal": 9.0, "P3-a": 11.0, "P4-a": 11.0, "P4-b": 16.0, "P4-c": 6.0, "S-seen": 80.0, "S-peak": 90.0, "S-soak": 4.0}[cid]
        got = r8.freeze_rules(r8.exit_checks(_res(**{"P3-a": 5.0, cid: miss})))
        want = {**ok, **change}
        assert {k: v for k, v in got.items() if k != "statuses"} == {k: v for k, v in want.items() if k != "statuses"}, cid

def test_rules_refuse_a_missing_or_duplicated_criterion():
    df = r8.exit_checks(_res())
    with pytest.raises(ValueError, match="P4-c"):
        r8.freeze_rules(df[df["criterion_id"] != "P4-c"])
    with pytest.raises(ValueError, match="P3-b"):
        r8.freeze_rules(pd.concat([df, df[df["criterion_id"] == "P3-b"]]))

def test_not_evaluable_never_enables():
    r = _res(); r["S-soak"] = {"value": float("nan"), "n": 0}
    assert r8.freeze_rules(r8.exit_checks(r))["soak_enabled"] is False

def test_nested_select_reproduces_the_evidence_on_the_r7_tables(tmp_path):
    T = pd.read_csv(A / "mode_a_configs_r7.csv"); LT = pd.read_csv(A / "lm_table.csv")
    res = r8.nested_select(T, LT, out=tmp_path)
    assert res["P3-b"]["value"] == pytest.approx(7.1415, abs=0.01) and res["P3-a_cal"]["value"] == pytest.approx(7.0782, abs=0.01)
    assert res["P3-a"]["value"] == pytest.approx(15.2574, abs=0.02) and res["P4-a"]["value"] == pytest.approx(5.6574, abs=0.01)
    assert res["P4-b"]["value"] == pytest.approx(2.9938, abs=0.01) and res["S-seen"]["value"] == pytest.approx(94.6237, abs=0.02)
    assert (tmp_path / "lm_r8_model.json").is_file() and json.loads((tmp_path / "lm_r8_model.json").read_text())["combo"] == ["SepQ_const", "wbs", True]
    assert (tmp_path / "nested_select.csv").is_file()

def test_cli_r8_subcommands_are_registered():
    a = cli.build_parser().parse_args(["r8", "nested-select", "--r7-tables", "--out", "/tmp/x"])
    assert a.fn is cli.cmd_r8 and a.r8_cmd == "nested-select" and a.r7_tables is True and a.out == "/tmp/x"
    assert cli.build_parser().parse_args(["r8", "exit-checks", "--in", "/tmp/x"]).r8_cmd == "exit-checks"
```

- [ ] **Step 2:** `... pytest -q -p no:cacheprovider tests/test_r8.py`. Expected: ImportError `r8`.
- [ ] **Step 3: implement.** `exit_checks` maps results as: `P3-b` <- `power_exit_stats["vit_max_ape_pct"]` (n = `n_vit`); `P3-a_cal` <- `int8_max_ape_pct`; `P3-a` <- `int8_blind_median["statistic"]`; `P4-a` / `P4-b` <- `lm_p4_stats`; `P4-c` <- the R7 pairs rule of `r7.phase4_exit` applied with the R8 model's leave-one-LM-out predictions (port the helper `r7.py` lines 796–845 into `r8.py`, same inclusive bound 5.0 and the same "repeat-latency surrogate" label); `S-seen` <- `NestedLoco.loo_coverage_pct`; `S-peak` <- 100 x `peak_coverage` (refit at `FALLBACK_Q` and recheck only inside `freeze_rules`' caller, `nested_select`, which records both values); `S-soak` <- `soak_exit_stat`. A criterion whose input is absent is `not evaluable`, never `met`. The `evidence` column names the file and function; `note` carries the fallback sentence of P8-3. No decision depends on a number outside `BOUNDS`.
- [ ] **Step 4:** rerun (pass; the reproduction test under 3 min); `cd analytics && .venv/bin/python cli.py r8 nested-select --r7-tables --out /tmp/r8_repro` then `cli.py r8 exit-checks --in /tmp/r8_repro` and show the table; `git status --short` shows only this task's files (the output went to `/tmp`).
- [ ] **Step 5: commit** `R8 Task 10: r8 runner, exit checks, rules, pre-registration guard`.

### Task 11: `r8freeze.py`, frozen predictions, `lockbox7.py` / `lmhold2.py` freeze (analytics) — size L

**Goal.** The freeze fits the R8 bundle once on the R8 training frames, quotes every holdout-2 configuration and mission (spec and timed), writes every prediction with its sha256 manifest, and refuses to run in any state the protocol forbids.

**Files.** Create `analytics/r8freeze.py`, `analytics/lockbox7.py` (freeze part), `analytics/lmhold2.py` (freeze part), `analytics/tests/test_r8freeze.py`, `analytics/tests/test_lockbox7.py` (freeze tests), `analytics/tests/test_lmhold2.py` (freeze tests). Modify (additive) `analytics/cli.py` (`r8 freeze`). Read first, then reuse by import where a function takes its constants as parameters, and re-implement where it reads an R7 module constant: `lockbox6.py` (`freeze`, `prepare_freeze`, `write_freeze`, `predict_lockbox`, `predict_missions`, `predict_peaks`, `expected_tiers`, `role_of`, `input_records`), `lmhold.py` (`freeze`, `_config_rows`, `_mission_rows`, `verify_pins`), `r7freeze.py` (`R7Ctx`, `save_bundle`, `load_bundle`, `widen`, `mission_tier`, `mission_group`). No edit to those files.

**Interfaces.**
- Consumes: Tasks 3–10 interfaces, `r7freeze.R7Ctx`, `mission.compose`, `mission.PerImage`, `calibrated.load_timing`, `calibrated.load_timing_calibration`, `lm.load_lm_timing_calibration`, `host/matrix_r8h` (through the same `_host()` loader as `lockbox6`).
- Produces in `r8freeze`:
  - `@dataclass class R8Ctx(r7freeze.R7Ctx)` with `power_r8: PowerR8`, `qcf_P: float`, `seen: SeenModel`, `qcf_seen: float`, `unseen: UnseenBlind`, `rules: dict` (the R7 fields `seen` / `new` / `power` stay; R8 adds, never repurposes).
  - `fit_ctx_r8(table, desc_train, rules, lm_table, ..., seed) -> R8Ctx` (final fits: `select_final` variant for power, `select_final_loco` for seen, `UnseenBlind.fit`).
  - `blind_per_image_r8(ctx, keys, cpu_mhz) -> tuple[dict, pd.DataFrame]` (a training base model at a new variant or clock: the seen predictor, band `exp(+/- qcf_seen)`; every other model: `UnseenBlind` energy and latency, band by group; `flagged` / novelty as `r7freeze.blind_per_image`), `predict_per_image_calibrated_r8(ctx, keys, cpu_mhz, timings, calibration=None) -> tuple[dict, dict]` (energy = timing latency x `power_r8` prediction on the key's R7 feature row; band = `hypot(qcf_P, log1p(rel))`), `predict_per_image_r8(ctx, keys, cpu_mhz, rules, timings=None, request="spec") -> tuple` (same four returns as `r7freeze.predict_per_image`, tiers by `tiers_r8.tier_of_r8`).
  - `predict_mission_r8(profile, bundle, timings=None, request="spec", lm=None, lm_timings=None) -> dict` (`mission.compose` with `soak=None`, then `soak_r8.apply_soak` when `rules["soak_enabled"]`, else `soak_r8.scope_reason` makes the mission tier `wide`; LM phases use `LMR8Model`).
  - `save_bundle_r8`, `load_bundle_r8` (pickles + sha256 manifest, refuse a missing or changed file, as `r7freeze`), `freeze(seed, margin=0.25, n_jobs=4, ..., out=None, dry_run=False) -> dict` (`prepare_freeze` + `write_freeze` split as `lockbox6`).
  - `lockbox7.freeze(...)` and `lmhold2.freeze(...)` call the shared `r8freeze` pieces; `cli.py r8 freeze [--dry-run --out-root DIR]` runs both and appends the amendment.
- Files written by the freeze under `reports/r8/frozen/` (lockbox 7 and mission 4) and `reports/r8/frozen_llm/` (LLM holdout 2 and G4–G6): `rules.json`, `mode_a_configs_r8f.csv`, `lockbox7_predictions.csv`, `mission4_predictions.csv`, `peak_model_r8.csv`, `peak_predictions.csv`, `expected_vs_frozen_tiers.csv`, `lockbox7_frozen.json` (every pickle, input and prediction file with sha256, the manifest sha256 of the holdout-2 manifests, the pins of `host/matrix_r8h.py`, `data/hf_configs/*.json` of the four stems, `analytics/reports/r8/exit_checks.csv`, `protocol_amendment.md`), `lmhold2_predictions.csv`, `lmgen2_predictions.csv`, `lmhold2_peak_predictions.csv`, `lmhold2_frozen.json`.

**Freeze refusals (each has a test, all raise `lockbox.LockboxError` before anything is written).** A `lockbox7`, `mission4` or `lmhold2` cell exists under the data root; any frozen output already exists; `exit_checks.csv`, `peripheral_power.csv`, a timing calibration, `protocol_amendment.md` or the holdout-2 manifests are missing; the holdout-2 timing records are younger than 24 h at `planned_start` (`--planned-start ISO`, required; P7-2) or any is dated after `planned_start - 24 h`; a holdout-2 id equals a training id (`r8data.check_disjoint`); a pin differs (`matrix_r8h.py`, a stem config, the exit checks); `git` working tree dirty in `analytics/`, `host/` or `data/` (the tag must name what was run).

- [ ] **Step 1: tests.** Build a miniature synthetic world: the committed R7 tables (`mode_a_configs_r7.csv`, `lm_table.csv`) stand in for the R8 tables (the freeze's table inputs are parameters), synthetic timing records through `tests/synth_lockbox.py` helpers, `tmp_path` outputs, `out_root` dry runs. Required tests, each with exact expectations:
  - `test_blind_seen_model_band_is_the_loco_band`: for `resnet50 224 fp32 @ 2000 MHz` (a training model at a new clock) the energy band is `value * exp(+/- ctx.qcf_seen)` with `ctx.qcf_seen == pytest.approx(0.139495, abs=2e-4)` on the R7 table; for `resnet152` (unseen) it is `exp(+/- 0.2801)` (core) and for `swinv2b` `exp(+/- 0.3028)` (vit).
  - `test_calibrated_energy_is_timing_times_roofline_power`: with a synthetic record of 100.0 ms the energy equals `100.0 * 1.0 * ctx.power_r8.predict(row)` (cal scale 1, offset 0) and the band is `hypot(ctx.qcf_P, log1p(rel))` (`qcf_P == approx(0.0612, abs=5e-4)` on the R7 table).
  - `test_i_rows_are_timed_only`: configuration `I01` has tier `refuse` for `request == "spec"` and `calibrated` (role `gated`) for `timed` when `int8_cal_enabled`, `refuse` otherwise.
  - `test_mission_over_30_min_uses_the_soak_model_or_is_wide`: M4L predicted with `soak_enabled=True` carries the flag `soak model (duty-weighted)`; with `soak_enabled=False` the tier is `wide` with reason `longer than 30 min (D3 = B)` and its role is `exploratory`.
  - `test_lm_phases_use_the_r8_model_and_the_stem_band`: G5 blind energy equals the `LMR8Model` prefill + decode sum and its band is `sinh(lm_r8_model.band_q)`.
  - `test_freeze_refusals` (one parametrized case per refusal above) and `test_freeze_dry_run_writes_only_under_out_root` (no PROTOCOL.md change, no runlog line, no file outside `out_root`).
  - `test_manifest_pins_and_tamper_detection`: change one byte of a pickle, a prediction CSV, `host/matrix_r8h.py` (via a pinned copy) -> `load_bundle_r8` raises naming the file.
  - `test_every_manifest_id_is_predicted_for_both_requests`: 24 vision ids x (`spec`, `timed`) in `lockbox7_predictions.csv`, 5 image-task missions (M4A, M4B, M4C, M4V, M4L) x 2 requests in `mission4_predictions.csv`, 10 LM configurations x 2 phases x 2 requests and G4–G6 x 2 requests in the LLM files; a refused or wide row carries its unrestricted prediction.
  - `test_roles`: `gated` iff tier is calibrated (timed) or blind-supported (spec); a mission row is gated only if complete and every peripheral unit is reproducible (R7 rule).
  - `test_p7_2_status_and_wording`: no frozen file contains the words "sealed" or "Ruling 82".
- [ ] **Step 2:** `... pytest -q -p no:cacheprovider tests/test_r8freeze.py tests/test_lockbox7.py tests/test_lmhold2.py`. Expected: ImportError.
- [ ] **Step 3: implement.** `R8Ctx` extends, never edits, `R7Ctx`; the R7 `AUTO_R6` selections are not fitted (R8 uses its own predictors) so `seen` / `new` are filled with the R8 predictors behind the same `{target: {"model", "qcf", "qcf_physics"}}` interface only where `r7freeze` helpers that the R8 path still calls (`_descriptor`, `lb.novelty_by_model`) need them; where that is awkward, R8 re-implements the helper in `r8freeze`. The protocol amendment is read from `reports/r8/protocol_amendment.md` (Task 13), appended verbatim to `PROTOCOL.md` last, and its sha256 recorded in the manifest. The bundle records the exit checks it applied.
- [ ] **Step 4:** rerun (pass); `cd analytics && .venv/bin/python cli.py r8 freeze --dry-run --out-root /tmp/r8_dry --planned-start 2099-01-01T00:00:00Z ...` against the R7-table stand-ins is not possible without data: the dry run in the lab (Task 18) is the real check. Run the full analytics suite once; Q1 and battery-ready r6 / r7 checks.
- [ ] **Step 5: commit** `R8 Task 11: r8freeze, lockbox7 and lmhold2 freeze`.

### Task 12: scoring — `lockbox7.py score`, `lmhold2.py score`, `battery-ready --round r8`; all suites (analytics) — size L

**Goal.** Holdout 2 is scored once, with R7's frame schema and gate semantics, with report headers that say the cells were measured after the freeze, and `cli.py battery-ready --round r8` prints the four flags.

**Files.** Complete `analytics/lockbox7.py`, `analytics/lmhold2.py` (score parts), extend `analytics/tests/test_lockbox7.py`, `test_lmhold2.py`; modify (additive) `analytics/cli.py` (`battery-ready --round r8`, `--scores DIR`, `--margin`). Never edit `lockbox6.py` / `lmhold.py`.

**Interfaces.**
- Consumes: `lockbox6` frame builders where they take `holdout` / paths as parameters (`holdout_cells`, `holdout_qc`, `scorable`, `image_truth`, `energy_frame`, `mission_frame`, `phase_frame`, `peak_frame`, `write_frames`, `refusal_frame`, `exploratory_frame`, `_ape`, `_covered`), `lmhold` (`energy_frame`, `_truth`, `_peak_pred`), `tiers.split_flags(holdout_sets=("lockbox7", "lmhold2"))`, `tiers.read_score_frames(prefixes=("lockbox7", "lmhold2"))`.
- Produces: `lockbox7.score(seed, allow_code_change=False, out=None, frozen=None) -> dict`, `lmhold2.score(allow_code_change=False, out=None, frozen=None) -> dict`; files in `reports/r8/`: `lockbox7_{energy,missions,peaks,refusals,exploratory}.csv`, `mission4_phase_scores.csv`, `lockbox7.md`, `lockbox7_score_meta.json`, `lmhold2_{energy,missions,peaks,refusals}.csv`, `lmhold2.md`, `lmhold2_score_meta.json`, `battery_ready.txt`; `p7_2_status` per timed row (`met` when the record's UTC time is at least 24 h before the first holdout-2 cell of the set, `not met` otherwise, `not applicable` for spec rows); `cli.py battery-ready --round r8` (`r8` is added to the `--round` choices of `add_round_arg`) prints the same lines as `--round r7` per gate and flag.

- [ ] **Step 1: tests** (synthetic holdout cells via `tests/synth_holdout.py`, exactly the R7 scorer tests' pattern, with R8 ids)
  - `test_score_refuses_before_the_freeze_and_when_outputs_exist` (no `frozen/` -> LockboxError; second `score` -> LockboxError).
  - `test_score_refuses_a_cell_started_before_the_freeze_manifest_time` (`check_started_after` rule: every holdout-2 cell's start must be after `frozen_at_ns` of the manifest; a cell 1 s earlier fails the score naming the cell).
  - `test_frames_have_the_r7_columns_and_the_r8_holdout_names`: `holdout` in {`lockbox7`, `mission4`} for lockbox7 frames and {`lmhold2`, `lmgen2`} for LLM frames; columns equal `lockbox6.ENERGY_COLS`, `MISSION_FRAME_COLS`, `PEAK_FRAME_COLS` (and `lmhold.ENERGY_COLS`).
  - `test_gates_on_a_handmade_frame_set`: a frame set with 3 timed core rows of ape 0.10, 0.11, 0.12 passes G-cal (worst 12 % <= 12.5 %), a fourth at 0.13 fails it; 10 blind core rows with worst 0.249 pass G-blind, 0.251 fails; mission coverage 4/5 passes, 3/5 fails; peak 0.90 passes, 0.899 fails; fewer than 3 rows are `not evaluable`; `BATTERY_READY_LLM` with a median band half-width of 0.0900 fails G-band (limit `0.25 / 3`).
  - `test_p7_2_label`: a record 23 h 59 min before the first cell -> `not met`; 24 h 00 min -> `met`.
  - `test_report_header_says_measured_after_the_freeze`: both `.md` files start with `r8.header_line()` and contain "measured after the freeze (tag r8-frozen"; neither contains "sealed", "Ruling 82" or "measured before the freeze".
  - `test_battery_ready_r8_cli(capsys, tmp_path)`: writes the six score files, runs `cli.main(["battery-ready", "--round", "r8", "--scores", str(tmp_path)])`, expects four `BATTERY_READY_*` lines and exit code 0; without score files prints `tiers.NOT_SCORED`.
  - `test_battery_ready_r6_and_r7_unchanged`: `--round r7` on the committed `reports/r7/rerun` frames prints the lines recorded in `reports/r7/rerun/battery_ready.txt`.
- [ ] **Step 2:** `... pytest -q -p no:cacheprovider tests/test_lockbox7.py tests/test_lmhold2.py`. Expected failures: score functions missing.
- [ ] **Step 3: implement.** The scorer reads the frozen predictions by id and request; truth comes from `derive` rows of the holdout cells; the G4–G6 and M4* missions are scored as they are (no tier change after the fact). `--allow-code-change` marks the score exploratory with the R7 label mechanics (`score_meta.json`).
- [ ] **Step 4:** rerun both files (pass); then **all four suites**: analytics (`cd analytics && .venv/bin/python -m pytest -q -p no:cacheprovider`, report duration), host, Pi-side, tools; Q1 prints `total 2398.99 J (0.6664 Wh), 90 % band 2208.20 - 2696.69 J, duration 422.1 s`; `battery-ready --round r6` and `--round r7` equal their recorded outputs; `git diff --stat main -- analytics/reports/r4 analytics/reports/r5 analytics/reports/r6 analytics/reports/r7` is empty.
- [ ] **Step 5: commit** `R8 Task 12: holdout-2 scoring and battery-ready --round r8`.

### Task 13: PROTOCOL R8 amendment text (orchestrator, no code) — size S

The controller writes `analytics/reports/r8/protocol_amendment.md` before Task 18 and commits it (`R8 Task 13: PROTOCOL R8 amendment text`); the freeze reads it and appends it to `PROTOCOL.md` verbatim, recording its sha256. Contents, each a short paragraph with no number typed by hand that a frozen file already holds: the pre-registration commit and the plan path; the R8 table and LM table (counts, sha256, base models, stems) the freeze fitted on; the exit-check outcomes and the rules they produced (P8-3, P8-4) with the fallbacks applied; the picked variants (power, LM combination, seen-model variant) and the bands (`qcf_P`, `qcf_seen`, LM `band_q` with K = stems, unseen core / vit); the holdout-2 manifests (ids, counts, manifest sha256) and any recorded substitutes; the timing records' dates and the 24 h separation; D1–D6 as decided (D5 rejected: every band at M/3); the statement that holdout-2 cells are measured after tag `r8-frozen`; the gate definitions unchanged; what refuses and why (blind int8, CNN int8-dynamic, fp16, mission scope under D3 = B if applicable); the G6 LM-only note. Review by the controller against `r8freeze.py` output before the commit.

## Lab and operational tasks (controller; agy never runs these)

The lab rules of the Global Constraints apply to every one of them. Dates follow the spec's section 5 with the 24 h separation of the schedule ruling: the last holdout-2 timing record is at least 24 h older than the first holdout-2 Monsoon cell.

### Task 14: merge Tasks 1–2, deploy, pre-lab checks (controller; Mon Dec 7)

- Merge the Task 1 and Task 2 commits into `nuc-main` (files are disjoint from the analytics tasks), run the host and tools suites and the Pi-side suite, check the Q1 line and `battery-ready --round r6`.
- No chain is running: push `nuc-main` to the Pi and to the EliteBook. On the Pi, read-only: `ls data/hf_configs` shows the five new stems; for each new stem and for `qwen3-0.25b` `AutoConfig.for_model` loads (no build); one `from_config` build of `qwen2-700m` fp32 and of `gemma3-550m` fp32 stays under 4.5 GB RSS; `torchvision.models.list_models()` contains every holdout-2 run string (`resnet152`, `wide_resnet101_2`, `resnext101_64x4d`, `mnasnet1_3`, `vgg19`, `swin_v2_b`, `vit_l_16`, `shufflenet_v2_x1_5`); `yolo11n-seg.pt` and `yolo12s.pt` exist; `cat /sys/class/net/wlan0/operstate` = `down`; `pgrep` clean (use a script file or the `pytho[n]` pattern).
- Write the three Block 1 manifests (`matrix_r8.py {r8a,r8lm,r8soak} --out manifests_r8/<g>.jsonl`) and copy them to the EliteBook `~/power-measurement-pi/runs/r8/`.
- Report: deployed commit on both machines; the checks; manifest hours.

### Task 15: Block 1 on the Monsoon (lab, controller; Tue Dec 8 – Wed Dec 9, Wi-Fi off)

- Preconditions: Task 14 done; two `/status` reads and `n_total` increasing (stall check); 3.3 V rail gate before every cell; wlan0 `down`.
- One chain on the EliteBook, started from the NUC, in this order (about 2.0 h, 1.5 h, 1.3 h): `ssh macc2026@192.168.0.11 'cd ~/power-measurement-pi/host && nohup sh -c "for g in r8a r8lm r8soak; do uv run python experiment.py run --manifest ../runs/r8/$g.jsonl --max-attempts 3 --auto-power-cycle 3; done" > ../runs/r8/chain_block1.log 2>&1 < /dev/null &'`. No ssh to the Pi until it ends (progress from the EliteBook's `results.jsonl` and `chain_block1.log` only).
- Re-runs: filtered manifests with the same ids and args; exclusions into `host/r8_exclusions.json` (commit). Every training cell must pass acceptance; a soak cell that aborts is repeated, not dropped (the soak exit check needs both).
- Packaging per source: `cd ~/power-measurement-pi/host && uv run python package_dataset.py --runs ../runs/r8 --manifest ../runs/r8/manifest_<source>.jsonl --out ~/dataset-r8/data/<source> --name <source>_2026-12` (`--dry-run` first), sources `r8a` (48 cells), `r8lm` (26), `r8soak` (2); copy to the NUC `~/pi-power-data/<source>` and compare the sha256 of every file on both machines; any difference stops Task 17.
- Report: per group ok / failed; failures by reason; cells per source.

### Task 16: the holdout-2 timing day (lab, Pi only, no Monsoon; Wed Dec 9 evening – Thu Dec 10)

- After Task 15 ends and its data are copied. Busy check before each set (the driver does it). From the NUC, in this order: `images`, `missions`, `lm_holdout2`, `lm_calib`: `cd host && ../analytics/.venv/bin/python timing_runs.py run --specs timing_specs/r8_<set>.csv --out-dir ~/pi-power-data/r8/timing/r8_d1 --label <set>`; `images_subs` only for a primary that failed to build or was OOM-killed (record it in `host/r8_holdout2_changes.md` with the error; the freeze reads that file); a refused spec is re-run once after 5 min.
- **The last timing record must be dated at least 24 h before the planned first holdout-2 cell (`planned_start`, default Fri Dec 11 21:00 local)**, i.e. finished by Thu Dec 10 20:00. If a set runs late, `planned_start` moves later; nothing else changes.
- Calibrations: the image timing calibration stays `reports/r7/p7/timing_calibration_p7.json` (same Pi, same method; its sha256 is pinned by the freeze); the LM one is re-derived: `cd analytics && .venv/bin/python cli.py lm-calibrated-check --timing ~/pi-power-data/r8/timing/r8_d1/lm_calib --lm-table reports/r8/lm_table_r8.csv --out reports/r8/lm_timing_calibration.json` (after Task 17 wrote `lm_table_r8.csv`).
- Check the folder counts first and stop loudly if one is off: images 24, missions 5, lm_holdout2 20, lm_calib 84, each adjusted only by the recorded substitutions, drops and still-refused specs.
- Report: per set written / refused / failed; max temperatures; substitutions or drops; the UTC time of the last record.

### Task 17: ingest, nested selection, exit checks, review rounds (NUC, controller; Wed Dec 9 – Thu Dec 10)

- Merge Tasks 3–12 into `nuc-main`; run all four suites once (analytics 18 min); Q1 and `battery-ready` r6 / r7 unchanged.
- `cd analytics && .venv/bin/python cli.py r8 nested-select --out reports/r8` (reads `~/pi-power-data` through `r8data`; writes the table, the LM table, the picks, `lm_r8_model.json`, `peak_model_r8.csv`, `soak_model.json`), then `cli.py r8 exit-checks --in reports/r8` (writes `exit_checks.csv`). Run `cli.py r8 nested-select --r7-tables --out /tmp/r8_repro` once more to confirm the evidence numbers still reproduce.
- The exits decide the rules mechanically (P8-3). Two review rounds (code, then model) by the controller and a Sonnet reviewer; a fix may not change a holdout, rule, bound, grid or candidate.
- Commit `R8 Task 17: nested selection and exit checks` with the files under `analytics/reports/r8/` (not `runs.jsonl`). Report every exit value, status and the rules; the picked variants; the bands.

### Task 18: the freeze (controller; Fri Dec 11 morning)

- Preconditions: Tasks 1–17 and 13 committed; all suites green; Q1 and `battery-ready` r6 / r7 unchanged; no `lockbox7`, `mission4` or `lmhold2` cell exists; Task 16 finished (the 24 h rule holds for `planned_start`); the holdout-2 manifests built: `cd host && ../analytics/.venv/bin/python matrix_r8h.py <g> --timing-dir ~/pi-power-data/r8/timing/r8_d1/<images|lm_holdout2> [--substitute ID]... --out manifests_r8/<g>.jsonl` for `l7`, `lmh2`, `m4-radio`, `m4l`, `lmgen2` (the first with `--write-profiles` where profiles changed; they are committed already).
- Dry run: `cd analytics && .venv/bin/python cli.py r8 freeze --dry-run --out-root /tmp/r8_dry --planned-start 2026-12-11T21:00:00Z`; read its report.
- Real freeze: `cli.py r8 freeze --planned-start 2026-12-11T21:00:00Z --margin 0.25`. `git status`: only `reports/r8/frozen*`, `PROTOCOL.md`, `host/manifests_r8/*.jsonl` and `runs.jsonl` changed. Commit `R8 freeze: holdout-2 predictions, rules, PROTOCOL R8 amendment` (not `runs.jsonl`); tag `r8-frozen`.
- Deploy HEAD (the tagged commit) to the Pi and the EliteBook between chains; copy `host/manifests_r8/*.jsonl` to the EliteBook's `~/power-measurement-pi/runs/r8/`.
- Report: the rules; tier counts per request; mission totals and bands; the tag SHA and its time (every holdout-2 cell must start after it).

### Task 19: recorder restart and Block 2 (lab, controller with the user; Fri Dec 11 21:00 – Sun Dec 13)

- The user restarts the Monsoon recorder around 21:00 (about 15 min); then a baseline sanity cell and two `/status` reads with `n_total` increasing. No holdout-2 cell starts before 24 h after the last timing record and after the tag.
- Wi-Fi-off chain first (Block 2a, about 2.9 h): `for g in l7 lmh2` with the Task 15 command form (`runs/r8/chain_2a.log`), Wi-Fi `down`.
- Wi-Fi-on session (Blocks 2b and 2c, about 2.8 h and 2.0 h): before it, re-check the NUC's access-point address (`ip -4 addr show wlp58s0`, expected `10.155.36.63`; otherwise stop and ask, the committed profiles embed it); the user runs the Wi-Fi-on commands, the controller reads wlan0 `up` and that `ip route get <sink>` shows `dev wlan0` from the Pi between chains; then `for g in m4-radio lmgen2 m4l` with `--max-attempts 3 --auto-power-cycle 3`; the user runs the Wi-Fi-off commands; the controller reads `down`. Check every mission cell's `radio_links`, `radio_link_fault`, `rate_ok` and `fps_ok`; a faulty cell is re-run inside the same Wi-Fi-on window.
- A hot LM cell (fp32 at 2400 MHz) that trips the thermal acceptance is re-run once after a cool-down, never dropped silently.
- Report: per group ok / failed; failures by reason; elapsed hours.

### Task 20: re-runs, packaging, copy (lab, controller; Sat Dec 12 – Sun Dec 13)

- Failed cells re-run from filtered manifests (same ids and args; a pre-registered substitute only for a configuration that cannot run, recorded in `host/r8_holdout2_changes.md` before the cell is measured); exclusions into `host/r8_exclusions.json` (Ruling 47 style, commit).
- Packaging one concatenated manifest per source on the EliteBook (`cat l7.jsonl > manifest_lockbox7.jsonl`; `cat m4-radio.jsonl m4l.jsonl > manifest_mission4.jsonl`; `cat lmh2.jsonl lmgen2.jsonl > manifest_lmhold2.jsonl`, committed under `host/manifests_r8/`), `package_dataset.py` per source (`--dry-run` first), expected cells 48, 15, 29 (less any excluded cell, which `excluded.csv` names); `dataset_index.csv` carries only the family of its source (`lmgen2_*` rows carry family `lmhold2`).
- Copy to the NUC `~/pi-power-data/{lockbox7,mission4,lmhold2}` and compare sha256 of every file on both machines.

### Task 21: scoring once (controller; Sun Dec 13)

- `cd analytics && .venv/bin/python lockbox7.py score`, then `lmhold2.py score`, each once; then `cli.py battery-ready --round r8` (writes `reports/r8/battery_ready.txt`). Commit the score files (`R8 scores: ...`) with the four flag lines in the message body. A rescore is `--allow-code-change` and exploratory, never confirmatory.
- Report: the four flags, every gate value and row count; the refusals (blind int8, CNN int8-dynamic, wide ViT if P3-b missed); G4 / G5 / G6 blind and calibrated quotes against truth; expected: `BATTERY_READY_LLM` false on G-band.

### Task 22: the report (controller; Sun Dec 13)

- `analytics/reports/r8/r8_report.md` (header line): exit outcomes and rules, composition measured, the gate table, refusals and what they avoided, calibrated vs blind per family, the K = models seen-model band against the R7 K = 5 band, the LM band at K = stems, the soak outcome (D3 = A or B), open items. Every number read from committed files by a generator script, none typed by hand. Update the ledger and the memory notes.

## Self-review (spec coverage, done before the plan commit)

| spec item | where |
|---|---|
| D1 absorb lockbox 6, mission 3, LLM holdout, G1–G3 | P8-1; Task 3 (`TRAIN_NEW`, `R8_STATIC_DIRS`); Task 12 header and Review Focus 1 |
| D2 S3: 10 core + 10 ViT + 10 LM x 2, plus missions | P8-5; Task 2 (24 + 10 configurations, 48 + 20 cells, 24 mission cells); I01–I04 added by the controller ruling (calibrated int8) |
| D3 = A soak, with fallback B | P8-3 `S-soak`; Task 1 (soak cells), Task 8, Task 9 (`mission_scope_tier`), Task 11 (`apply_soak`) |
| D4 = A, `M1Ridge` fp32 blind, Roofline + q_share calibrated, int8 unlock | Tasks 4, 5, 9, 11; P3-a_cal and P3-a in P8-3 |
| D5 rejected, every band at M/3, `conformal_halfwidth` | Global Constraints "Gates unchanged", "Bands"; Task 6 `lm_band`; P8-6 |
| D6 strict freeze-before-measure; 24 h timing separation | Global Constraints; Task 11 refusals; Task 12 `p7_2_status`; Tasks 16, 18, 19 |
| Lever 1 (23 variants, nested) | Task 4 (reproduction numbers 8.35 %, 7.14 %, 7.08 %) |
| Lever 2 (12 combinations, K = stems) | Task 6 (5.66 %, 4.16 %, 2.44 %, 2.99 %, 12.94 %) |
| Lever 3 (seen-model LOCO, K = 23) | Task 5 (4.34 %, qcf 0.1395, 94.6 % coverage); P8-3 `S-seen` fallback P92 |
| Lever 4 (PEAK_Q 0.975, 15 cells, recomputed from per-cell ratios) | Task 7; P8-3 `S-peak` fallback 0.985 |
| Composition (quadrature across groups, linear within) | already in `mission.compose` (group sums, quadrature of groups); no change; tested through Task 11 mission tests |
| Block 1a (24 x 2), 1b (26 cells), 1c (2 x 35 min) | Task 1 |
| Holdout-2 vision (20 named + 4 calibrated int8), LM stems, mission 4, G4–G6 | P8-5; Task 2 |
| Exit bounds P3-b 8.0, P3-a 10.0, P4-a 10.0, P4-b 15.0, P4-c 5.0, seen 90 %, peaks 94 %, soak 3.0 % | P8-3; Task 10 `BOUNDS` and the drift test against the section |
| Pre-freeze checklist (R7 unchanged, nested-select exits, disjointness, decisions recorded) | Global Constraints, Tasks 3, 10, 17, 18 |

Known conflicts between the brief, the spec and the code, and their resolutions: (1) G6 as written (vision + LM in one mission) cannot run (`run.py` refuses mixed phases): resolved as LM-only, flagged in Task 2. (2) "CNN int8-dynamic stays refused (no training rows)" while D1 absorbs two lockbox-6 CNN int8-dynamic rows (alexnet, vgg11): the refusal is a rule, not a data count (P8-4). (3) The spec lists 10 LM holdout configurations only by count: H21–H30 are fixed by this plan (P8-5). (4) Block 1b gives only counts (10 + 16 cells): the 13 configurations are fixed by Task 1. (5) The spec's ViT-cap "add up to 4 cells" fallback is not mechanical: the plan applies the cap and leaves the extra-cell option to a controller ruling before the freeze. (6) The spec's static LM stems need no static tables; Block 1 needs no new vision tables (all covered), holdout 2 needs the `lockbox7_static` set of Task 2.
