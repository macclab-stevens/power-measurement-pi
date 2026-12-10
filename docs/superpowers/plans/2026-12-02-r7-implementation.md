# R7 implementation plan (software for Phases 1, 6, 2, 3, 4, 5, 7)

Spec: `docs/review/2026-12-02-r7-plan.md` (the plan of record; Part 2 has the phases). Phase 0 is done (commit a4bdb91).
Branch: `r7-plan-phase0`. The controller runs lab work (Pi timing runs, Monsoon cells) between tasks; tasks here are
software only.

## Global Constraints

- **Branch and commits.**
  - Work on branch `r7-plan-phase0`.
  - Commit messages end with the line `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
  - Never push. Never stage `analytics/runs.jsonl`.
- **Frozen artifacts are read-only.**
  - Never modify anything under `analytics/reports/r*/`, any `*_frozen.json`, frozen pickles, or the lockbox
    prediction CSVs.
  - The R6 frozen bundle must keep reproducing its predictions:
    - `analytics/tests/test_lockbox5.py` stays green;
    - `cd analytics && .venv/bin/python cli.py mission-predict ../host/missions/Q1.json --cpu-mhz 2400` still prints
      `total 2398.99 J`.
  - A model class that gains new terms must still load and predict from old pickles: gate new terms on an attribute set
    at fit time, read with `getattr(self, "...", False)`.
- **Spent holdouts.** Any number computed on lockboxes 1–5, mission P1–P3 or Q1–Q3 is exploratory, and its output says
  so: a label column or a header line with the word "exploratory".
- **Environments and test commands** (run from the repo root unless noted):
  - analytics: `cd analytics && .venv/bin/python -m pytest -q`. There is no torch here, so analytics code must never
    import torch.
  - Pi-side `src/`: `tools/.venv/bin/python -m pytest -q tests`.
  - tools: `cd tools && .venv/bin/python -m pytest -q`.
  - host: `cd host && ../analytics/.venv/bin/python -m pytest -q -p no:cacheprovider`.
  - Run the focused tests while iterating. Run the suites your change can affect once before committing; the full
    analytics suite takes about 13 minutes.
- **Pi-side code** (`src/`) runs on the Pi 5: aarch64, Python 3.13, torch 2.14.0, torchvision 0.29, transformers 5.17,
  8 GB RAM, **no internet**.
  - Never download weights at run time: use torchvision `weights=None`, and HF models from local config JSON with
    `from_config`.
  - Pinning the clock goes through `src/pinning.py`. It calls a sudo helper that exists on the Pi only, so tests fake it
    the way `tests/test_mission_main.py` does.
- **Method.**
  - TDD: write the failing test, see it fail for the right reason, then implement.
  - Follow the existing code style: module docstrings that explain the why, dense comments, type hints, no new
    third-party dependencies.
- **Model names.**
  - The analytics short name (base model) comes from `analytics/mission.py` `short_model`: `yolo11n.pt` gives
    `yolo11n`, and `torchvision:<name>` gives `KEYS[name]` from `tools/flop_count.py`.
  - After Task 3 an unlisted torchvision name maps to itself, as in `flop_count.py`.

---

### Task 1: Pi timing tool `src/timing.py`

**Goal.** Time a model on the Pi without the Monsoon, so the calibrated tier (measured latency × predicted power) can
quote it. Same latency definition as `run.py`: wall time of one `task.run_one(mode)` per measured frame, divided by
batch.

**Files.** Create `src/timing.py` and `tests/test_timing.py`.

**Requirements.**
- **CLI:** `python src/timing.py --model M --imgsz N [--task image] [--quant fp32] [--threads 4] [--batch 1]
  [--cpu-mhz 1500|2000|2400] [--fan full|auto] [--frames 50] [--warmup 10] [--heat-soak-s 0] --out PATH.json`.
- **Model building.**
  - Build the model with `tasks.make_task(task, model, opt)`. Build `opt` the way `tools/static_features.py` `_opts`
    and `tools/flop_count.py` do (a SimpleNamespace with the fields `make_task` reads); read `src/tasks.py` for the
    full list.
  - Set threads with `run.apply_threads(n)`. Call `pinning.apply_mode(cpu_mhz, fan, governor)` only when `--cpu-mhz` is
    given; otherwise record the governor as found and do not pin.
- **Run sequence.**
  1. Warm up for `--warmup` frames.
  2. If `--heat-soak-s` > 0, run untimed frames for that many seconds.
  3. Time `--frames` frames one by one with `time.perf_counter`.
  4. Compute the stats with `run.latency_stats` (mean, median, p95, n), and add p90 with the same interpolation.
- **Throttle and clock checks.** Use `sysfs_sampler.SysfsSampler` (read it for its API): start it before the warm-up
  and stop it after timing.
  - Record arm clock min/max, temperature at start and max, and throttle state at start and end. Throttle state comes
    from the same source `run.py` uses (`pinning.status()` / `vcgencmd get_throttled`); read `run.py`.
  - If throttling or under-voltage became active during timing, or the clock left ±25 MHz of a requested pinned clock,
    set `"refused": true` and give a `"refused_reason"`. A refused file is still written, but analytics will not use it.
- **No layer hooks, no op profiler, no PMIC sampler, no Monsoon.**
- **Output JSON.** `{"schema": "r7-timing-1", "model", "task", "imgsz", "quant", "threads", "batch", "cpu_mhz_requested"
  (int or null), "governor", "fan", "arm_mhz_min", "arm_mhz_max", "temp_c_start", "temp_c_max", "throttled_start",
  "throttled_end", "refused", "refused_reason", "frames", "warmup", "heat_soak_s", "latency_ms_per_frame": {mean,
  median, p90, p95, n}, "latency_ms_per_image": {the same divided by batch}, "started_utc", "wall_s", "hostname",
  "kernel", "torch", "torchvision", "git_commit" (from `git rev-parse HEAD` in the repo, or null)}`.
- **Exit status:** 0 when the file is written and not refused; 3 when refused; 2 on a usage error.

**Tests** (fake the task, pinning and sysfs as `tests/test_mission_main.py` does with monkeypatch):
- frame counts are honoured and every key of the JSON is present;
- the stats come from the timed frames only;
- per-image values are divided by batch;
- a run that throttled during timing is refused with exit 3;
- a clock outside tolerance is refused;
- without `--cpu-mhz`, `pinning.apply_mode` is not called;
- the heat soak runs untimed frames for at least the given time (inject a fake clock).

### Task 2: NUC-side driver for Pi timing runs `host/timing_runs.py`

**Goal.** Run lists of timing specs on the Pi over SSH from the NUC and collect the JSON files. It is used for the
104 R6 configurations and the reproducibility test.

**Files.** Create `host/timing_runs.py` and `host/tests/test_timing_runs.py`.

**Requirements.**
- **Spec CSV** columns: `model` (a run.py model string such as `yolo11n.pt` or `torchvision:resnet18`), `imgsz`,
  `cpu_mhz` (empty means unpinned), `threads`, `quant`, `batch`, `frames`, `warmup`, `heat_soak_s`, `fan`.
- **`specs-from-table`** writes the spec CSV for every row of `analytics/reports/r6/mode_a_configs_r6.csv`:
  - only rows with precision fp32, batch 1 and threads 4;
  - the base model is mapped back to a run.py model string: YOLO short names get `.pt`; torchvision names use the
    inverse of `KEYS` in `tools/flop_count.py`, read with `ast` as `analytics/mission.py` `run_model_keys` does (no
    torch import);
  - frames default to 50 and warmup to 10.
- **`run`**: `python host/timing_runs.py run --specs S.csv --out-dir DIR [--host maccpi@192.168.0.243]
  [--repo '~/Desktop/power-measurement-pi'] [--label NAME]`.
  - **Before starting:** abort if the Pi is busy, i.e. it already runs `run.py` or `timing.py`. Use a
    `pgrep -f 'pytho[n].*(run|timing)\.py'` pattern so the check does not match its own SSH command line.
  - **For each spec,** run `ssh HOST 'cd REPO && .venv/bin/python src/timing.py ... --out /tmp/r7timing/<id>.json'`.
    Then copy the file back with `scp` into `DIR/<label>/<id>.json`, where `<id>` is
    `<model short>_<imgsz>_<cpu|ondemand>_<quant>_t<threads>_b<batch>`.
  - **Append one line per spec** to `DIR/<label>/runs.jsonl`: spec, exit code, wall seconds, stderr tail.
  - **Resume:** skip a spec whose JSON already exists with `refused == false`.
  - **Failures:** on SSH or exit failures, retry once after 30 s, then move on.
  - Use `ssh -o BatchMode=yes -o ConnectTimeout=10` and `</dev/null`.
- **Testable core.** Build commands, IDs and resume decisions with pure functions. Inject the subprocess runner.

**Tests:**
- the specs from a small table fixture, including the inverse KEYS mapping and the YOLO `.pt` mapping;
- command construction quotes correctly;
- the busy check aborts on a busy Pi;
- resume skips done specs;
- the retry happens once;
- the `runs.jsonl` line is written.

### Task 3: calibrated tier in analytics `analytics/calibrated.py` + `mission-predict --timing`

**Goal.** Energy per image = measured Pi latency × predicted mean power. A model with a valid timing file gets tier
`calibrated`; others stay `blind` (AUTO_R6). Spec: Part 2, Phase 1.

**Files.**
- Create `analytics/calibrated.py` and `analytics/tests/test_calibrated.py`.
- Modify:
  - `analytics/mission.py`: `PerImage` gets `tier: str = "blind"`; `short_model` falls back to the name itself for a
    torchvision model missing from KEYS;
  - `analytics/lockbox4.py` `explain`: show the tier per model;
  - `analytics/cli.py`: add `--timing PATH` (repeatable; a file or a directory of `*.json`) to `mission-predict`.

**Requirements.**
- **`load_timing(paths) -> dict[(base_model, imgsz, quant), TimingRecord]`.**
  - It reads `r7-timing-1` files and skips refused files with a warning list.
  - The base model is `mission.short_model(model)`.
  - When several files share a key and a clock, the latest `started_utc` wins.
  - `TimingRecord` holds the latency ms per image (**mean**, not median: the R6 table's `latency_ms` is the mean of
    the trace's per-frame durations, `analytics/derive.py:143`, and energy per image is a mean of per-frame energy, so
    mean latency × mean power is the consistent product; keep the median too, for reports), the clock (requested; if unpinned, `arm_mhz_max` rounded
    to the nearest of 1500/2000/2400), the source path and the file's sha256.
- **Power model.** The frozen R6 manifest (`lockbox5.load_bundle()["man"]`) holds the record
  `man["mode_a"]["mean_P_W/M4Physics"]` (pickle path + sha256 + `qcf` 0.0892). Load it with `lockbox4._load_pickle(rec)`.
  Its `qcf` is a half-width in log space (lockbox5 bands are `pred × exp(±q)`). If the record is missing, raise
  `lb.LockboxError` (no refit fallback).
  - Feature rows: the `feats` that `lockbox5.predict_per_image(ctx, keys, cpu_mhz, rig)` returns (it builds them with
    `lockbox4.build_rows`), so power and the blind path share one feature build.
- **Timing calibration** (Ruling 11). Bare `timing.py` latency runs ~1.5 % below `run.py` under measurement conditions
  (perf counters, Monsoon sampler, 10 Hz sysfs): resnet18@224/2400 same session, timing mean 73.4 ms vs run.py 74.3–74.7.
  `load_timing_calibration(path=analytics/reports/r7/timing_calibration.json)` reads `{"scale", "rel", ...}` written
  by Task 4's `calibrated-check`. When present: t_ms = timing mean × scale and q_t = log(1 + rel). When absent: scale
  1.0, rel = LATENCY_TRANSFER_REL, and the flag `timing scale uncalibrated`. Record the file's sha256 in the result.
- **Calibrated `PerImage`:**
  - `e_mJ = t_ms × P_hat`.
  - **Clock.** When the timing clock differs from the mission clock, scale `t_ms` by t̂(f_mission)/t̂(f_timed), using
    the bundle's latency model for both clocks, and add the flag `clock-transferred latency (timed at X MHz)`.
  - **Band.** Half-width in log space = sqrt(q_P² + q_t²), where q_P is the power conformal half-width (`qcf_physics`;
    check whether it is in log space and convert if not) and q_t = log(1 + LATENCY_TRANSFER_REL). Set
    `LATENCY_TRANSFER_REL = 0.03`, a named module constant whose comment says it is replaced by the measured
    reproducibility spread.
  - Set `t_lo`/`t_hi` from q_t, `tier="calibrated"` and `flagged=False`.
- **`predict_per_image_calibrated(ctx, keys, cpu_mhz, timings)`** returns the calibrated `PerImage` for keys with a
  timing record and leaves the others for the existing blind path. `mission-predict --timing` merges both before
  composing.
- **Explain output:** a `tier` column in the per-image table. The header line says
  `calibrated: measured latency on this Pi 5 unit x predicted power (exploratory until lockbox 6)`.

**Tests:**
- a synthetic timing file;
- the arithmetic with fake latency and power models (`e = t × P`, band formula, clock transfer ratio);
- refused files are skipped;
- the latest file wins;
- unknown torchvision names map to themselves;
- the CLI on the `frozen` fixture of `analytics/tests/test_lockbox5.py`, with a timing file for one model: tier
  `calibrated` for that model and `blind` for the other;
- the R6 reproduction constraint still holds without `--timing`.

### Task 4: calibrated checks and exploratory replay

**Goal.** The numbers that decide the Phase 1 exit, and the exploratory replay on spent lockboxes.

**Files.** Create `analytics/calibrated_check.py` and `analytics/tests/test_calibrated_check.py`. Wire it as the
`cli.py` commands `calibrated-check` and `calibrated-replay`.

**Requirements.**
- **`calibrated-check --timing DIR [--timing DIR2] --out CSV`.**
  - For each timing record matching an R6 table configuration (base model, imgsz, clock, fp32, threads 4, batch 1):
    ratio = timing mean latency per image ÷ table `latency_ms` (both are means). Also report the median-based ratio
    (timing median ÷ the median of the cells' run_meta `latency_ms_per_frame.median` ÷ batch) when cell run_meta is
    reachable through the catalogue; skip it otherwise.
  - Summary: median |ratio − 1| and worst |ratio − 1|.
  - When two directories are given (for example day 1 and day 2): per configuration, the relative difference between
    the runs (the cross-session spread), with its median, p90 and max.
  - **Clock-transfer check:** for configurations timed at all three clocks, predict the 1500 and 2000 latency from the
    2400 timing with the Task 3 ratio, then compare with the measured timing at those clocks.
  - Print the summary and write the CSV.
  - **Write `analytics/reports/r7/timing_calibration.json`** (`--calibration-out`, that default): `scale` = median
    over matched configs of (table latency_ms ÷ timing mean latency per image); `rel` = the 90th percentile of
    |ratio_i ÷ median ratio − 1|, or, when a second directory is given, the larger of that and the cross-session p90
    spread; plus `n`, `timing_dirs`, `table` path + sha256, `computed_utc`, and `"exploratory": false` (training configs,
    not holdouts). Task 3 reads it.
- **`calibrated-replay --out CSV`.**
  - Recompute, on lockboxes 3, 4 and 5, measured latency (from their `*_mode_a.csv` `truth` rows) × frozen predicted
    power. The files are `analytics/reports/r4/lockbox3_mode_a.csv`, `analytics/reports/r5/lockbox4_mode_a.csv` and
    `analytics/reports/r6/lockbox5_mode_a.csv`, columns `candidate`, `target`, `pred`, `truth`, `model`, `imgsz`.
  - Candidates: AUTO (lockbox 3 and 4), AUTO_R6 (lockbox 5) and M4Physics.
  - Output: energy APE per configuration, MdAPE and MaxAPE per candidate, and an `exploratory` column set to true.
  - Expected values (from the plan): AUTO family MdAPE 2.5 %, MaxAPE 15.0 %; M4Physics MdAPE 2.0 %, MaxAPE 15.0 %.

**Tests:**
- check: fixture timing files and a small table give the ratios, spreads and clock transfer computed by hand;
- replay: a small fixture CSV gives hand-computed APEs.

### Task 4b: affine timing calibration and a measured clock-transfer band (follow-up from the Phase 1 lab data)

**Evidence** (88 R6 configurations re-timed on 2026-12-02, `r6retime_d1`). Timing mean ÷ table latency has median
0.983. A scale-only calibration leaves a residual, under leave-one-model-out (LOMO), of median 0.95 %, p90 2.5 % and
max 4.7 %, and small models fall short by ~1 ms per frame. An affine calibration t = s × t_timing + a (s 1.0131,
a 0.92 ms) gives a LOMO residual of median 0.56 %, p90 1.56 % and max 4.8 % (swin_t at 1500 and 2000). Clock transfer
from 2400 with the bundle's latency ratio gives |error| median 2.0 %, p90 6.0 % and max 10.4 % (yolov8m 640 at 1500).

**Files.** Modify `analytics/calibrated_check.py`, `analytics/calibrated.py` and their tests.

**Requirements.**
- **`calibrated-check`:**
  - fit `scale` and `offset_ms` by relative least squares, minimising Σ((s·t_i + a)/y_i − 1)²;
  - set `rel` = p90 of the absolute **leave-one-model-out** residual (refit without the held-out model's configurations);
  - set `transfer_rel` = p90 of |transfer error| over the clock-transfer predictions, or null when there are fewer
    than 10;
  - add `"method": "affine-lomo"`;
  - when a second session directory is given, `rel` = max(LOMO p90, cross-session p90), as before;
  - extend `validate_calibration`: offset_ms finite and |offset_ms| < 50, transfer_rel null or in [0, 1);
  - print the LOMO residual summary and the transfer summary.
- **`calibrated.py`:**
  - t_ms = scale × timing mean + offset_ms (offset_ms defaults to 0 when the file lacks it), applied at the timed clock
    before any clock transfer;
  - a clock-transferred entry uses q_t = log(1 + transfer_rel) when the file has it (else log(1 + rel)), and its flag
    text adds ` (band from the measured transfer spread)`.
- **`docs/battery-ready.md`:** an "R7 calibrated tier" subsection. Time the model at the mission clock. A
  clock-transferred quote has a wider band. Give the measured numbers above.

**Tests:**
- the affine fit recovers known s and a on synthetic data;
- the LOMO residual excludes the held-out model from its fit;
- transfer_rel is computed, and is null below 10;
- validation of the new fields;
- calibrated.py applies the offset, and uses transfer_rel for transferred entries;
- an old-format file (no offset_ms, no transfer_rel) behaves as before.

### Task 5: battery outputs, peaks in the quote, margin and efficiency sensitivity (Phase 6)

**Files.**
- Modify `analytics/peaks.py` (add the peak model), `analytics/mission.py` (`battery`, plus a peaks join) and
  `analytics/lockbox4.py` `explain`.
- Add `cli.py mission-predict` options `--margin` (default 0.25) and `--peaks CSV` (default
  `analytics/reports/r7/peak_model.csv` if present).
- Add a command `cli.py peak-model --out analytics/reports/r7/peak_model.csv`.
- Tests: `analytics/tests/test_peaks.py`, `test_mission.py`.

**Requirements.**
- **`peaks.peak_model(peaks_df)`** works on a `peaks_table` output.
  - Map phase labels to kinds:
    - `infer`: `forward`, `serve`, `warmup`, `first:forward` and `mission:<i>:infer`;
    - `load`: `load_weights` and `mission:<i>:load`;
    - `idle`: `idle`, `baseline_A`, `baseline_B` and `mission:<i>:idle`;
    - every other label is ignored.
  - Per (family via `mode_a_models.family_of`, kind) the model gives:
    - `r_p99_10ms`: the 0.90 quantile over cells of `P_W_p99_10ms / mean_P_W`;
    - `r_max_1ms`: the same with `P_W_max_1ms`;
    - `n_cells`.
  - A pooled `family="*"` row per kind is the fallback.
  - `peak-model` computes it over the R6 training cells (cell IDs from `mode_a_configs_r6.csv` `cell_ids`, split on
    `;`) and writes the CSV.
- **Per phase in a composed mission:**
  - `peak_W` = phase mean power × `r_max_1ms` and `p99_W` = phase mean power × `r_p99_10ms`.
  - Phase mean power is E_J ÷ duration_s; for an infer phase use the busy power, `e_mJ/t_ms`, not the gap-diluted mean.
  - `peak_A_5V1` = peak_W ÷ 5.1 (the Pi 5 supply voltage), labelled.
  - Mission-level: max over phases.
  - These are Monsoon-side values; say so in a footnote line.
- **Battery block** (`mission.battery`), extended:
  - required capacity Wh = hi_J ÷ 3600 × (1 + margin) ÷ (conv_eff × usable);
  - a sensitivity table for conv_eff ∈ {0.80, 0.90, 0.95};
  - the line `for this Pi 5 unit; converter efficiency and usable fraction are assumptions`.
  - Existing outputs (missions per charge etc.) stay.
- Without a peak model file the quote still works and prints `peaks: no peak model`.

**Tests:**
- the peak model on a synthetic peaks table, including the quantile, the family fallback and the kind mapping;
- the mission peaks arithmetic;
- the required capacity and the sensitivity rows;
- the R6 reproduction constraint.

### Task 6: per-op profiling in the timing tool (Phase 2 data)

**Files.** Modify `src/timing.py` and `tests/test_timing.py`.

**Requirements.**
- **`--op-profile K`**: after the timed frames, profile K more frames with `torch.profiler.profile(activities=[CPU],
  record_shapes=True)`.
- **Write `--op-out PATH.csv`.** Keep only *top-level* aten events: name starting with `aten::` and no ancestor
  that is also an `aten::` event (walk `evt.cpu_parent`). That keeps platform-specific lower-level kernels out.
- **Aggregate** by (name, input_shapes as a string, input_dtypes as a string, concrete_inputs as a string). Columns:
  `name`, `input_shapes`, `input_dtypes`, `concrete_inputs` (the event's `concrete_inputs`, i.e. scalar and list
  arguments such as conv stride, padding, dilation and groups, stringified; empty if the profiler gives none),
  `calls_per_frame` (count ÷ K), `cpu_time_ms_per_frame` (inclusive time ÷ K), `self_cpu_time_ms_per_frame`.
- **Frame time under profiling.** Also record the profiled frames' own wall times, so `opdata` can measure the
  profiler's overhead: write `profiled_latency_ms_per_frame` into the JSON.
- Timing stays unprofiled and comes first; the profiled frames never enter `latency_ms_*`.

**Tests:**
- with a tiny `nn.Sequential(Conv2d, ReLU, Linear)` fake task: the CSV has `aten::conv2d` / `aten::linear` / `aten::relu`
  top-level rows and no `aten::convolution` child rows;
- `calls_per_frame` is right;
- the profiled latency is recorded separately.

### Task 7: static op graph on the NUC `tools/op_graph.py`

**Goal.** For a model not yet run on the Pi: the top-level aten ops with shapes, FLOPs and bytes, in the same schema as
the Pi's op CSV, so M6OpSum can predict its latency blind.

**Files.** Create `tools/op_graph.py` and `tools/tests/test_op_graph.py`.

**Requirements.**
- **Build the model** as `tools/flop_count.py` does: `make_task`, a zeros input, a warm call.
- **Profile one frame** with `torch.profiler.profile(record_shapes=True, with_flops=True)`.
- **Keep the same top-level aten events and the same `concrete_inputs` column as Task 6.** Per (name, shapes, dtypes,
  concrete_inputs), write:
  - `calls_per_frame`;
  - `flops_per_frame` (from the profiler's `flops`; 0 when it doesn't report);
  - `bytes_in_per_frame`: the sum over input tensors of numel × element size from the shapes and dtypes;
  - `bytes_out_per_frame`: the output size if the event gives it, else null.
- **Bytes helpers.** Put the dtype size and shape parsing in a small function shared conceptually with
  `analytics/opdata.py`, implemented twice because analytics has no torch: there, a plain dict of dtype names to byte
  sizes.
- **CLI:** `python op_graph.py --out-dir DIR SPEC...` with specs as in `flop_count.py` (`tv:<name>:<imgsz>` or
  `<yolo stem>:<imgsz>`). It writes `DIR/<base_model>_<imgsz>.csv`, where the base model follows the KEYS rule
  including the fallback.

**Tests:** `tv:resnet18:32` gives top-level `aten::conv2d` rows, FLOPs > 0 on conv rows, bytes computed by hand for
one conv row, and no child aten rows.

### Task 7b: op-profile specs in the timing driver

**Goal.** Collect the Phase 2 per-op profiles on the Pi with the same driver as the timing runs.

**Files.** Modify `host/timing_runs.py` and `host/tests/test_timing_runs.py`.

**Requirements.**
- **New optional spec column `op_profile`** (an integer K; empty or 0 means none).
  - When set, the remote command adds `--op-profile K --op-out /tmp/r7timing/<id>_ops.csv`.
  - The driver then copies that CSV back to `DIR/<label>/<id>_ops.csv` beside the JSON.
- **`specs-from-table --op-profile K`** fills the column for every spec.
- **Resume:** a spec with `op_profile` set counts as done only when its JSON is not refused **and** has no
  `op_profile_error` **and** its `_ops.csv` exists locally.
- **Compatibility:** spec CSVs without the column still work.

**Tests:**
- command construction with and without op_profile;
- the second scp;
- the resume rule;
- specs-from-table with the flag;
- an old-format spec CSV.

### Task 8: `analytics/opdata.py` and the M6OpSum latency candidate

**Goal.** Latency predicted as a sum of per-op costs learned from the Pi profiles (spec Part 2, Phase 2).

**Files.**
- Create `analytics/opdata.py` and `analytics/tests/test_opdata.py`.
- Add `M6OpSum` to `analytics/mode_a_models.py` with tests in `analytics/tests/test_mode_a_models.py`.
- Add a command `cli.py opsum-lomo --profiles DIR --out CSV`.

**Requirements.**
- **Op classes.** `op_class(name, input_shapes)` maps an aten name to one of:

  | class | ops |
  |---|---|
  | `conv_dw` | conv2d with groups == in_channels, from the weight shape `[C_out, C_in/groups, k, k]` vs the input channels |
  | `conv_1x1` | other 1×1 conv2d |
  | `conv_kxk` | other conv2d |
  | `matmul` | linear, addmm, matmul, mm, bmm, einsum |
  | `attention` | scaled_dot_product_attention and its variants |
  | `norm` | batch_norm, layer_norm, group_norm |
  | `act` | relu, silu, gelu, hardswish, sigmoid and their in-place `_` variants |
  | `pool` | max_pool2d, avg_pool2d, adaptive_* |
  | `elementwise` | add, mul, div, sub, and the like |
  | `memory` | cat, copy_, contiguous, permute, reshape/view/flatten, slice, index, pad, roll, chunk, split |
  | `other` | everything else |

  Shape strings are those written by Tasks 6 and 7: parse them robustly and test against real examples.
- **FLOPs for Pi rows.** The Pi CSV has no flops column, so compute FLOPs analytically for conv (from the input and
  weight shapes, plus stride, padding, dilation and groups parsed from `concrete_inputs`), matmul and attention. If
  those can't be recovered, join on the NUC
  op-graph rows of the same model and imgsz by name and shapes and take the NUC flops; document the join.
- **Normalization:** scale per-op `cpu_time_ms_per_frame` so that its sum over top-level ops × (unprofiled latency ÷
  profiled latency) is booked to ops. The remainder (unprofiled latency − scaled op sum, when positive) goes to a
  `dispatch` pseudo-row per frame. Write an overhead factor per model.
- **`M6OpSum`** (`fit(train, target="latency_ms", params)` / `predict(test)` like the other candidates; latency only;
  `predict` needs per-row op graphs, looked up by (base_model, imgsz) from an injected op-graph store):
  - per class c, time = a_c × flops/(GHz × threads^β) + b_c × bytes/GHz + c_c × calls/GHz, by non-negative least squares
    over the training models' normalized per-op times (scipy `nnls`);
  - plus a per-call dispatch cost × total calls/GHz;
  - **β** comes from the grid {0.5, 0.75, 1.0} in `GRIDS`;
  - **reported latency** = the sum over the model's op graph;
  - **register** it in `CANDIDATES` and `GRIDS` without changing what AUTO_R6 or any frozen selection picks; AUTO's
    candidate list must not gain M6OpSum unless that is explicitly configured.
- **`opsum-lomo`**: leave-one-model-out over the models that have profiles. Train M6OpSum on the other models'
  profiles, predict the held-out model's latency at each of its R6 configurations, and compare with the R6 table
  `latency_ms` and the M4Physics S-LOMO latency. Output: MdAPE and MaxAPE for M6OpSum vs M4Physics on the same rows.
  Exit criterion from the spec: median ≤ 7.9 %, worst ≤ 20 %. Print both.

**Tests:**
- `op_class` on real aten names and shape strings;
- the normalization arithmetic;
- NNLS on a synthetic 3-model dataset recovers known costs;
- predict from an op graph;
- LOMO fold isolation: the held-out model's rows never enter its fit.

### Task 8c: M6OpSum diagnosis and one round of model iteration

**Goal.** Bring M6OpSum's leave-one-model-out latency error toward the Phase 2 exit (median ≤ 7.9 %, worst ≤ 20 %) on the
full Phase 2 profile set (`r6ops_d1`, 88 R6 configurations). The data are training configurations, not holdouts, so
iteration is allowed. It must be disciplined: a fixed list of variants, all reported, and one pick.

**Files.** Modify `analytics/mode_a_models.py` (M6OpSum only), `analytics/opsum_lomo.py`, `analytics/opdata.py` if a
feature changes, and their tests. Write the diagnostic report to `analytics/reports/r7/opsum_diagnosis.md` and the
per-variant LOMO table to `analytics/reports/r7/opsum_variants.csv`.

**Requirements.**
- **Diagnose first:**
  - in-sample error (fit on all profiled models, predict each);
  - LOMO error per model;
  - per op class, the share of the held-out error;
  - for each held-out model, how its NUC op graph compares with its own Pi profile: the same ops, and the same features
    summed per class.

  This separates "the model form is too weak" from "the held-out graph differs from what the Pi runs" and from "too few
  training models of that kind".
- **Variants, declared in the report before they are run (at most 6):**
  - weighting each model equally (relative error) in the NNLS;
  - splitting a class by arithmetic intensity (flops/bytes) into two bins at a fixed threshold;
  - a per-class roofline-style feature;
  - anything the diagnosis points to.

  Report every variant's LOMO MdAPE / MaxAPE on the same rows. Pick by LOMO MdAPE, with MaxAPE as the tie-break.
- **Keep M6OpSum's interface** (fit / predict / unseen_classes, store injection). It stays out of AUTO.
- If no variant meets the exit, say so in the report. The op graph remains used for features and for the tier's
  op-coverage check (Task 15).

**Tests:** each new feature or weighting is unit-tested on synthetic data, and the LOMO fold isolation tests stay
green.

### Task 8d: declared calibration variants for M6OpSum (second round)

**Goal.** Test whether M6OpSum's level bias can be removed honestly. The bias was diagnosed in Task 8c: in-sample, −1.6 %
on classification models and −12.7 % on YOLO, and −12.7 % LOMO.

**Files.** `analytics/opsum_lomo.py`, `analytics/mode_a_models.py` (M6OpSum only), their tests,
`analytics/reports/r7/opsum_diagnosis.md` (a new section 6) and `analytics/reports/r7/opsum_variants.csv` (append the
rows).

**Variants.** They were declared in the ledger (Ruling 32, amended) before any was run, all on the same 96 LOMO rows:
- **V7a:** V6, with the Phase 1 map from timing to table applied to the prediction, t_table = scale × t + offset_ms. The
  constants come from `analytics/reports/r7/timing_calibration.json` and are fixed, not refitted.
- **V7b:** V6 × s_fold, where s_fold is the median over the fold's training profiles of (profile unprofiled latency ÷
  V6's in-sample prediction of that profile).
- **V7c:** V7a and V7b combined. s_fold is computed against the table-mapped latencies.
- **V7d:** V6 × s_fold,task, with s computed separately over the fold's training detection (YOLO) profiles and its
  classification profiles. The task is known from the request.

**Requirements.**
- No held-out data enters any s.
- Pick by LOMO MdAPE, with MaxAPE as the tie-break (within 0.1 point). Compare against V6 and against M4Physics on the
  same rows.
- If a V7 variant beats V6, set PICK to it and make it the opsum-lomo default.
- State whether the exit (median ≤ 7.9 %, worst ≤ 20 %) is met.
- M6OpSum stays out of AUTO either way.

**Tests:**
- each scale computed from training rows only (fold isolation with a spy);
- V7a applies the file's constants;
- V7d uses the task split;
- the PICK guard still holds.

### Task 9: image tasks: ViT/MaxViT input size, torchvision int8, fp16 classifiers (Phase 3 Pi side)

**Files.** Modify `src/tasks.py` (ImageTask.load, around lines 160–200), `src/run.py` (guard at about line 414) and
`src/yolo_variants.py` if needed. Tests go in `tests/test_tasks_steps.py` or a new `tests/test_image_variants.py`.

**Requirements.**
- **Input size.**
  - torchvision `vit_*` gets `image_size=imgsz` (it must be divisible by the patch size; error clearly if not).
  - `maxvit_t` gets `input_size=(imgsz, imgsz)`.
  - Swin works at any size divisible by 32; check and error clearly otherwise.
- **`--quant int8-static` for torchvision:**
  - use `torchvision.models.quantization.<name>(weights=None, quantize=True, backend="qnnpack")` where that model exists
    (resnet18/50, resnext101_32x8d, mobilenet_v2/v3_large, googlenet, inception_v3, shufflenet_v2_x*);
  - set `torch.backends.quantized.engine = "qnnpack"` first;
  - otherwise fail with a clear error naming the supported models;
  - record `variant` as for YOLO int8: `quantized_modules` = the count of quantized Conv/Linear modules.
- **`--quant int8-dynamic` for torchvision:** `torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=qint8)`.
  Linear-heavy models (ViT, Swin) only; error if 0 modules quantized.
- **`--quant fp16` for torchvision:** `model.half()` and `.half()` inputs; record `executed_dtype` as `float16`.
- **Lift the YOLO-only guard** for these cases only; keep int8-dynamic refused for YOLO (0 modules) as now.
- **Keep every existing YOLO path unchanged.**

**Tests:**
- vit_b_16 at imgsz 256 builds and runs on a zeros input (use `weights=None`; keep it fast: a single forward);
- maxvit at 256;
- quantized resnet18 with quantize=True runs and counts > 0 quantized modules;
- `int8-dynamic` on vit_b_32 quantizes > 0 Linear;
- fp16 resnet18 output dtype is float16;
- the unsupported-model error message.

### Task 10: precision-aware analytics (Phase 3 analytics side)

**Files.** Modify `analytics/static.py`, `analytics/tables.py`, `analytics/mode_a_models.py` (`M4Physics.power_design`),
`analytics/lockbox4.py` (`FIXED`, `build_rows`), `analytics/lockbox5.py` (load/swap `"fp32"` at about line 224) and
`analytics/mission.py` (phase `quant` field: validate_profile, expand_profile), plus tests.

**Requirements.**
- **Weight bytes** = params × bytes per parameter of the precision (`mission.BYTES_PER_PARAM`). For int8, use params ×
  (quantized share × 1 + (1 − quantized share) × 4), where quantized share = the fraction of MACs in quantized
  modules. Quantized modules report 0 MACs, so take the share from the fp32 graph of the same model: the fraction of
  conv/linear MACs belonging to module types that the variant quantized (its `n_quantized_modules`). Document the
  approximation in a comment.
- **`M4Physics`** gains two power terms, `v2f·(log_weight_bytes − log_macs)` (memory-bound) and `v2f·is_int8`, only
  when fitted with `params["mem_terms"]=True`. The flag is stored as `self.mem_terms_`. An old pickle without the
  attribute behaves exactly as before; test this by pickling a model fitted without the flag and checking its
  predictions are unchanged after the code change. A frozen selection must not switch to the new terms.
- **Precision in prediction rows.** Prediction rows carry precision, threads and batch from the request:
  - `lockbox4.build_rows` accepts per-key precision (default fp32), and `FIXED` stays the default;
  - mission phases accept `quant` (fp32 | int8 | fp16, default fp32), passed through to per-image and load/swap
    predictions;
  - a request for fp16 adds the flag `fp16 is slower than fp32 on the Pi 5 CPU (eager PyTorch): expect more energy`.
- R6 reproduction constraint (Global Constraints).

**Tests:**
- the weight-bytes arithmetic;
- the mem-terms switch;
- old-pickle compatibility;
- the quant field validation and pass-through;
- the fp16 flag;
- the R6 bundle reproduction tests stay green.

### Task 11: language-model task upgrades (Phase 4 Pi side)

**Files.** Modify `src/tasks.py` (TokenLMTask, about line 450) and `src/run.py` (guard at about line 414). Add
`data/hf_configs/` with config JSONs. Tests go in `tests/`.

**Requirements.**
- **`hf-config:<name>`** loads `data/hf_configs/<name>.json` via `transformers.AutoConfig.from_dict` (or
  `from_pretrained` on the directory) and `AutoModelForCausalLM.from_config`, with no download.
  - Add config JSONs for SmolLM2-135M, SmolLM2-360M, Qwen2.5-0.5B, TinyLlama-1.1B and gemma-3-270m. The NUC root `.venv`
    has transformers and may have internet. If a config can't be fetched, write it by hand from the published
    architecture: hidden size, layers, heads, KV heads, intermediate size, vocab, max positions, rope theta, tie
    embeddings. Record the source in `data/hf_configs/README.md`.
- **Prefill:** one forward over `--seq` random token IDs (fixed seed), `use_cache=True`.
- **Decode:** a real KV-cache decode of a fixed number of new tokens (a new arg `--gen N`, default 32), greedy over
  random logits, with no EOS stop. Each measured decode iteration = one token step with the cache, and the cache is
  cropped back to `--seq` after each iteration so every iteration has the same context length. Read how
  `measured_loop` calls `run_one(mode)` per frame; mode `decode` = one token step.
- **Quantization:** `--quant int8-dynamic` (quantize_dynamic on nn.Linear) and `--quant bf16` (`model.to(bfloat16)`).
  Lift the `run.py` guard for `--task lm` with these two.
- **`minigpt` paths stay as they are.**

**Tests:**
- a tiny config (2 layers, hidden 64) built from a dict;
- prefill runs, and decode steps keep the cache length constant at seq;
- int8-dynamic quantizes > 0 Linear;
- bf16 runs;
- no network access: monkeypatch `from_pretrained` to raise.

### Task 12: language-model analytics and the `generate` phase (Phase 4 analytics side)

**Files.** Create `analytics/lm.py` and `analytics/tests/test_lm.py`. Modify `analytics/mission.py` (a `generate` kind)
and `analytics/data.py` only if the catalogue needs LM fields.

**Requirements.**
- **Per-phase LM latency** comes from run_meta `latency_ms_per_mode` (added in R7 Phase 0, commit a4bdb91):
  `{"prefill": {mean, median, p95, n}, "decode": {...}}`. Phase energy comes from the trace or phase_energy, as for
  image cells.
- **`lm_table(cat, derived)`:** one row per LM configuration (model, quant, seq, gen, cpu_mhz, threads) from cells with
  task `lm`. It gives prefill latency per token, prefill energy per token, decode latency per token, decode energy per
  token and mean power per phase. Use the `derived.json` / phase_energy conventions of image cells; read `derive.py`
  and `verify_cell` outputs for the `prefill` and `decode` modes. Static descriptors come from the config: params,
  weight bytes by dtype, layers, hidden size, KV bytes per token = 2 × layers × kv_heads × head_dim × dtype bytes.
- **`LMModel`.**
  - decode time per token = a × weight_bytes/GHz + b × kv_bytes(seq)/GHz + c;
  - prefill time per token = d × macs_per_token(seq)/GHz + e × seq × attention term + f;
  - power per phase = ridge on v2f, v2f·log(weight_bytes/macs_per_token) and is_int8;
  - fitted by NNLS and ridge like M4Physics, with leave-one-model-out evaluation.
- **`generate` phase** in mission profiles: `{"kind": "generate", "model": M, "quant": Q, "prompt_tokens": P,
  "new_tokens": N, "gap_s": G, "requests": R}`. Energy = R × (prefill(P) + N × decode) + gaps at idle power. A
  calibrated variant accepts measured tokens per second.
- **Without LM training data,** a `generate` phase is reported unsupported (`complete=False`) with the reason
  `no LM training data`, as compose does for unknown kinds.

**Tests:**
- table building from synthetic LM cells;
- the model fit recovers synthetic coefficients;
- generate-phase arithmetic;
- unsupported without data.

### Task 13: camera and radio phases (Phase 5)

**Files.** Modify `src/mission_profile.py` (run-time phase kinds) and `analytics/mission.py` (compose kinds `camera` and
`radio`). Tests go in `tests/test_mission_profile.py` and `analytics/tests/test_mission.py`.

**Requirements.**
- **Run-time `camera` phase:** `{"kind": "camera", "duration_s": D, "fps": F}` captures frames with `src/cam.py`
  `Camera` at 640×480 and sleeps to hold F fps. It writes the usual `mission:<i>:camera` marker. If Picamera2 can't be
  imported or opened, the phase fails with a clear error.
- **Run-time `radio` phase:** `{"kind": "radio", "duration_s": D, "mode": "idle"|"tx", "target": "host:port", "mbps":
  R}`. `idle` sleeps with Wi-Fi associated. `tx` streams UDP at R Mbit/s to the target. It records the bytes sent.
  - Wi-Fi state is not changed by the code: the operator enables it for radio cells.
  - `run.py` must refuse a radio phase unless `--allow-wifi` is passed. The README §4.8 says Wi-Fi must be off while
    measuring; radio cells are a separate cell kind with their own QC, flagged in run_meta.
- **Analytics `camera` and `radio` kinds:**
  - energy = phase power × duration, from a phase-power table `analytics/reports/r7/peripheral_power.csv` with columns
    kind, fps or mode, mbps, cpu_mhz, P_W, lo_W, hi_W;
  - without a matching row, the phase is unsupported as now, with the reason `no peripheral data`;
  - an `infer_with_camera` combination is out of scope for this task.

**Tests:**
- run-time phase validation and markers with a fake camera and a fake socket;
- the `--allow-wifi` refusal;
- analytics arithmetic with a fixture power table;
- unsupported without a row.

### Task 14: pre-registered collection matrix `host/matrix_v7.py`

**Files.** Create `host/matrix_v7.py` and `host/tests/test_matrix_v7.py`, following `host/matrix_v6.py` and
`host/matrix_v5.py` (read them for the cell spec format, the naming and the run.py arguments).

**Requirements.** Cell groups, each selectable by name:
- **`r7q` (quantization):**
  - torchvision int8-static (resnet18, resnet50, mobilenet_v2, mobilenet_v3_large, googlenet, shufflenet_v2_x1_0) at
    1500, 2000 and 2400 MHz × 2 repeats (Ruling 37: 1500 MHz restored; the earlier cut to 68 cells left the int8 × clock power
    interaction unidentifiable, and the spec's Phase 3 table counts about 98);
  - fp32 twins of any of those not in the R6 table (8 twin units after the 1500 MHz addition; r7q is now 100 cells);
  - YOLO int8-static (yolov8n, yolov8s, yolo12n) at 2000 and 2400 × 2;
  - int8-dynamic for vit_b_16, vit_b_32, swin_t and swin_s at 1500 and 2400 × 2 (Ruling 37);
  - fp16 for resnet18, mobilenet_v2, vit_b_16, yolo11n and efficientnet_b0 at 2400 × 2;
  - ViT/Swin at new sizes: vit_b_16 at 288 and 384, swin_t at 288 (1500 and 2400 × 2, Ruling 37).
- **`r7lm` (LLMs):**
  - SmolLM2-135M, SmolLM2-360M, gemma-3-270m, Qwen2.5-0.5B and TinyLlama-1.1B;
  - fp32 and int8-dynamic, seq 32/128/512 at 2400, and seq 128 at 1500 and 2000;
  - 2 repeats;
  - plus 4 bf16 probe cells (SmolLM2-135M and Qwen2.5-0.5B, seq 128, 2400 × 2);
  - a `r7lm-probe` group of 2 cells (TinyLlama fp32 seq 512 at 2400; Qwen int8 seq 512) to run first.
- **`r7p` (peripherals):**
  - camera at 5/15/30 fps × 1500/2400 × 2;
  - 6 capture-while-infer cells: mission profiles with camera and infer phases, so the combined cost is measured;
  - radio: idle-associated and tx at 1/5/20 Mbit/s at 2400 × 2 (cells carry `--allow-wifi`).
- **Pre-registration.** The module docstring states the purpose and that these are training data. Lockbox 6 is not
  defined here.

**Tests:** cell counts per group, unique cell IDs, and run.py argument strings for one cell of each kind.

### Task 15: tiers and split readiness (Phase 7 software; the freeze comes later)

**Files.** Create `analytics/tiers.py` and `analytics/tests/test_tiers.py`. Modify `analytics/cli.py` (add `battery-ready`
round `r7` that prints split flags from a gates table) and `docs/battery-ready.md` (an R7 section).

**Requirements.**
- **`tier_of(request, ctx)`** returns calibrated / blind-supported / wide / refuse with a reason, by the spec's rules
  (Part 2, Phase 7):
  - **calibrated:** a valid timing record;
  - **blind-supported:** the family is in the training table (`family_of`), the novelty flag is false, MACs are inside
    the training range, and ≥ 99 % of static MACs fall in op classes with training data (from Task 7's op graph when
    available; otherwise skip that criterion and mark it unchecked);
  - **refuse:** a precision not in training, threads ≠ 4, batch ≠ 1, or an LLM without LM training data;
  - **wide:** everything else.
- **Gates in margin M** (default 0.25):
  - G-cal: calibrated worst-case energy error ≤ M/2;
  - G-blind: blind-supported worst ≤ M;
  - G-band: mission coverage ≥ 80 % and median half-width ≤ M/3;
  - G-peak: peak envelope coverage ≥ 90 %.
  - Computed from score frames given as inputs.
  - `battery-ready --round r7` prints `BATTERY_READY_CALIBRATED`, `_CORE`, `_VIT` and `_LLM`. Without lockbox-6 score
    files it prints `not scored yet (lockbox 6 not measured)` and exits 0.
- The R5/R6 rounds are unchanged.

**Tests:**
- each tier rule;
- the gate arithmetic in M;
- the split flags;
- the not-scored message;
- R6 battery-ready output unchanged.
