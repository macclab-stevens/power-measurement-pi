# Battery-ready gates (R5)

A battery plan for a vision mission on the Pi 5 is quoted only when every gate below passes. `cli.py battery-ready`
prints `BATTERY_READY: true|false` and the failed gates. The numbers come from the one-shot lockbox-4 and
mission-holdout scores (`analytics/reports/r5/lockbox4.md`), never from cross-validation.

| Gate | Criterion | Evidence |
|---|---|---|
| G0 Scope | CPU PyTorch vision inference on the Pi 5, hooks off, pinned clock or ondemand, fan full / auto / off | `analytics/PROTOCOL.md` |
| G1 Per-image | Lockbox 4 AUTO energy MdAPE ≤ 8 % | lockbox-4 score |
| G2 Tail | Lockbox 4 AUTO energy MaxAPE ≤ 20 % on seen families | lockbox-4 score |
| G3 Mission | Mission holdout total-energy MdAPE ≤ 10 % | mission score |
| G4 Interval | Mission 90 % band covers ≥ 80 % of mission cells, and its median half-width is ≤ 1.5 × the median absolute error (both relative: half-width ÷ predicted energy, error ÷ measured energy, because the missions differ about 3× in energy) | mission score |
| G5 Family | Unseen-family MdAPE < 25 %, or the composer flags those models as not supported (novelty flag) | lockbox-4 score |
| G6 Harness | Board-corrected energy is reported beside the Monsoon energy; the harness loss is a one-signed bias, not a ± band | composer output |

## What a quote contains

- Mission energy in J and Wh on the Monsoon label, its 90 % band, and the per-phase table.
- Board energy = Monsoon × (1 − harness share of the rig); nov2026: 7.0 %.
- Battery energy = board energy ÷ DC-DC efficiency. Runtime = usable capacity ÷ battery energy per mission. The
  efficiency (default 0.90) and the usable fraction (default 0.80) are assumptions printed with the result. Replace
  them with the converter's and the battery's datasheet values.

### R7 Phase 0 additions (`docs/review/2026-12-02-r7-plan.md`)

- **Run-time profiles.** `cli.py mission-predict` also takes a run-time profile (`host/missions/*.json`, the format
  `run.py --mission` executes) with `--cpu-mhz` (and `--fan`, `--rig`, `--load-kind`). Its in-process loads are read as
  swaps, as R6 reads its holdout missions.
- **Long missions.** A mission longer than 30 minutes predicted without a soak factor, which is what `mission-predict`
  does, now carries the flag "longer than 30 min: soak (thermal drift) not modelled".
- **Peak power and current.** `analytics/peaks.py` reports them per phase from a cell's trace: p99, p99.9 and max of
  power and current over 1, 10 and 100 ms windows, with context-read spikes left out. Over the R6 training cells, the
  forward phase's p99 over 10 ms windows is 1.03–1.79 × its mean power, highest for YOLO. Peak current at 2400 MHz is
  3.26 A on single samples and 3.19 A over 1 ms windows. These are Monsoon-side values, taken at 5.40 V through the
  harness. They are not part of the quote yet (R7 Phase 6).

### R7 calibrated tier

- **Time the model at the mission clock.** Energy per image is latency measured on the Pi (`src/timing.py`) times predicted
  power. Bare timing runs a little faster than a measurement run (the R6 table's latency), so `calibrated-check` fits an
  affine correction, t = scale x timing + offset_ms, to the 88 R6 configurations re-timed on 2026-12-02: scale 1.0131,
  offset 0.92 ms (small models fall about 1 ms short per frame). Left out one model at a time, it reproduces the table's
  latency with a median error of 0.56 %, p90 1.56 % and a maximum of 4.8 % (swin_t at 1500 and 2000 MHz). A scale alone
  gave 0.95 %, 2.5 % and 4.7 %.
- **A clock-transferred quote has a wider band.** A model timed at 2400 MHz and quoted at another clock is moved by the
  bundle's latency ratio and flagged. Over the 34 predictions to 1500 and 2000 MHz the transfer error has a median of
  2.0 %, p90 6.0 % and a maximum of 10.4 % (yolov8m at 640, 1500 MHz). Such a quote takes its timing band from that
  measured p90 (`transfer_rel`) instead of the 1.6 % above. Timing at the mission clock avoids it.
- **Field conditions.** Nine of the configurations were re-timed under the deployed setup, the ondemand governor and
  fan auto, after a 10-minute heat soak (`repro_ondemand_d1`). Their latency differs from the pinned, fan-full timing by
  a median of 1.6 %, p90 2.45 % and a maximum of 2.6 %. The committed calibration
  (`analytics/reports/r7/timing_calibration.json`: scale 1.0125, offset 0.93 ms) therefore uses rel = 2.45 %, the
  larger of that spread and the 1.6 % residual. These were all same-day runs; a cross-day repeat is still to do.
- **Phase 1 exit: median met (0.56 % <= 1 %), worst not met (4.8 % LOMO > 3 %), clock transfer median met (2.0 % <= 3 %),
  cross-day repeat pending.**
- **Thermal limit.** With fan auto, vit_b_16 under continuous inference reached 83.7 °C and hit the Pi 5's soft
  temperature limit (get_throttled 0xe0008). The timing tool refused that run. A mission that runs a large ViT
  back-to-back with the stock fan curve will throttle: use the fan at full or gaps between requests, and time the model
  in that same setup.

## Not covered

Camera capture, radio (Wi-Fi is off during every measurement), training, language models, and missions longer than
the 30-minute soak ramp, which are extrapolated and flagged. A torchvision load phase was measured as random weight
initialisation, not a read from storage.

## R7 support tiers and split flags (Task 15; `analytics/tiers.py`)

`tiers.tier_of(request, ctx)` returns one of four tiers with a reason:

- **refuse** (checked first; the reason names the rule): an LLM without LM training data (`lm.py` reports none today), threads
  != 4, batch != 1, and a precision outside the training precisions, timed or not (Ruling 34 below).
- **calibrated:** a valid timing record for (model, imgsz, precision) at a training precision.
- **blind-supported:** the family is in the training table (`family_of`), the novelty flag is false, MACs are inside the training
  range, `M6OpSum.unseen_classes` is empty and at least 99 % of static flops (NUC op graph, by op class) fall in op classes of the
  Pi profile training set. Without an op graph the last criterion is reported "unchecked" and the request stays blind-supported.
- **wide:** everything else.

Controller rulings recorded here:

- **Ruling 23.** An op class with no training coefficient (`M6OpSum.unseen_classes` non-empty) makes a request not
  blind-supported: it falls to wide. The 99 % criterion compares the NUC op graph's flops by op class with the classes in the Pi
  profile training set; with no op graph it is "unchecked".
- **Ruling 28 (fp16).** fp16 speed on the Pi 5 CPU is model-dependent, so the old flag "fp16 is slower than fp32" was wrong. Measured
  on the Pi (2026-12-02): resnet18 fp16 46.5 ms vs fp32 73.0 ms (1.6x faster); vit_b_16 fp16 about 99.5 s vs about 0.5 s fp32
  (about 200x slower). `mission.FP16_FLAG` now reads "fp16 speed on the Pi 5 CPU is model-dependent (resnet18 ran 1.6x faster,
  vit_b_16 about 200x slower than fp32); fp16 is not quoted until fp16 power data exists (Phase 3)" (reworded under Ruling 34).
- **Ruling 34 (no quote for an untrained precision; amends Ruling 28).** A model phase whose precision is not a training
  precision of the frozen bundle (R6: fp32 only) is refused with the reason "precision <q> is not a training precision of the frozen
  bundle (refuse; tiers.tier_of)", timed or not: the power of that precision is untrained and the calibrated quote path is
  fp32-only. `tiers.precision_refusal` is the one rule, used by `tier_of` and by `mission-predict` (`lockbox4/5.predict_mission`
  mark the phase refused, `complete` is False). `calibrated.load_timing*` drop non-fp32 records (after the warning) so the label
  and the quote agree, and skip LM timing files (`task != image`): LM timings get their own loader with the Phase 4 wiring.
  `mission-predict` applies only the precision rule; `tier_of`'s threads rule is not applied there (the R6 bundle trained
  threads 1/2/4), and printing the full tier per quote stays a follow-up.
- **Ruling 36 (never size a battery from an incomplete mission).** When a phase is unsupported or refused, the total line says
  "LOWER BOUND (incomplete)", the battery block prints "required capacity: NOT SIZED" with the phases and reasons (no capacity,
  sensitivity rows or missions per charge), and the peak block lists the phases the peak could not cover ("peak excludes phases ...").

**Split flags.** `cli.py battery-ready --round r7 [--scores DIR] [--margin M]` reads the lockbox-6 score frames from
`analytics/reports/r7/` (`lockbox6_energy.csv`: group, tier, ape; `lockbox6_missions.csv`: group, covered, half_width_rel;
`lockbox6_peaks.csv`: group, covered; group is core / vit / llm; tier calibrated / blind). Gates in the margin M (default 0.25):
G-cal worst calibrated error <= M/2; G-blind worst blind-supported error <= M; G-band mission coverage >= 80 % and median
half-width <= M/3; G-peak peak-envelope coverage >= 90 %. `BATTERY_READY_CALIBRATED` needs G-cal, G-band and G-peak over all
groups; `_CORE`, `_VIT` and `_LLM` need G-blind, G-band and G-peak over that group (no rows: not ready). Without the files it
prints `not scored yet (lockbox 6 not measured)` and exits 0. R5 and R6 rounds are unchanged.

**Pi timing smoke runs, 2026-12-02 (Pi only, no energy yet; 2400 MHz, fan full).**

| Model | Precision | ms per image |
|---|---|---|
| resnet18 | fp32 / int8-static / fp16 | 73.0 / 58.0 / 46.5 |
| mobilenet_v2 | int8-static | 17.5 |
| yolov8n | fp32 / int8 | 243.1 / 207.6 |
| yolo12n | fp32 / int8 | 335.4 / 316.3 |
| vit_b_32 | int8-dynamic | 210 |

Language models (Pi-only timing smoke runs, no energy yet): smollm2-135m decode at seq 128, fp32 307 / int8-dynamic 84 / bf16
59 ms per token; prefill at seq 128 592 ms. gemma-3-270m decode fp32 571 / int8-dynamic 110 ms per token.

### R7 tiers, fix round 1

- **LLM requests (Ruling 33).** An LLM without LM training data is refused first, even when timed (a calibrated quote still needs a
  predicted power). With LM data an LLM is keyed by (model, seq, quant): calibrated when a valid LM timing record exists, otherwise
  refused with "blind LLM not confirmed (LLM holdout pending)" until Phase 4 is confirmed. It never goes through the vision
  family / MACs checks.
- **Score frames (P7-6, Task 11).** Every frame carries `holdout`, `group`, `request` (spec | timed), `tier`, `role` (gated | exploratory) and
  `p7_2_status`; energy adds `id`, `ape`; missions `covered`, `half_width_rel`; peaks `covered`. Each flag selects its own rows and nothing is
  pooled: CALIBRATED = gated, timed, calibrated rows of every group; CORE / VIT / LLM = gated, spec, blind-supported rows of that group
  (`blind` is accepted as an alias). Wide, refuse and exploratory rows never enter a statistic. A frame without tier / request / role
  makes every gate not evaluable. Fewer than 3 rows (configurations for energy, cells otherwise) is not evaluable, which is not met.
  `lockbox6_score_meta.json` marks a score made with `--allow-code-change`: every flag is then printed `[EXPLORATORY]`.
- **NaN.** A NaN (or a missing column) in ape, covered or half_width_rel fails that gate for that group, with a reason; it never passes.
- **Static-MAC share.** The 99 % criterion uses the op graph's flops column; flops = 2 x MACs, so the share is the static-MAC share.
- **Follow-up.** `mission-predict` applies `tiers.quote_context` and `tiers.quote_tiers` (`cli.py`, `lockbox5.py`); printing the full tier per quote stays a follow-up.

## R7 final form (Phase 7; `docs/superpowers/plans/2026-12-04-r7-phase7.md`)

The R7 quote is finished by the Phase 7 freeze. Its rules are fixed in the plan's pre-registered section and recorded in
`reports/r7/frozen/rules.json` and the PROTOCOL.md final amendment (`r7freeze.protocol_amendment` renders it from the freeze outcome).

- **What the quote does (P7-5).** The tier order is refuse, ViT cap, calibrated, blind-supported, wide. Wide quotes carry a band of at
  least +-M and never enter a gate. int8 is quoted only when exit P3-a is met; ViT families are capped at wide unless P3-b is met;
  blind LLM quotes stay refused (Ruling 33) whatever P4-a / P4-b say; a timed LLM needs P4-c; fp16 stays refused. The R7 bundle is
  selected with `mission-predict --bundle r7`, the R7 quote path added by Task 8b; the default stays R6, so the R6 quote and `battery-ready --round r6` are unchanged.
- **Flags (P7-6).** `BATTERY_READY_CALIBRATED`, `_CORE`, `_VIT` and `_LLM` come from `cli.py battery-ready --round r7`, in the margin
  M = 25 % unless the freeze recorded another value: calibrated worst energy error <= M/2, blind-supported worst <= M, mission
  band coverage >= 80 % with median half-width <= M/3, peak-envelope coverage >= 90 %, at least 3 rows per gate (fewer: not
  evaluable, which counts as not met). Spent holdouts (lockboxes 1-5, missions P1-P3 and Q1-Q3) never feed a flag.
- **Refusals have consequences.** With P3-a not met, int8 rows are exploratory (scored for refusal correctness only); with P3-b not
  met, ViT rows are capped at wide and exploratory, so `BATTERY_READY_VIT` is not evaluable (counts as not met); with P4-a / P4-b not
  met, blind LLM rows are exploratory and `BATTERY_READY_LLM` is not evaluable; P5-a applies per peripheral unit; fp16 stays
  refused (Ruling 34). The quotes and the frozen fit hold for this Pi 5 unit.
- **How it was frozen.** Training uses post-fix data only (v3 onward; v1, v2 and lockbox 1 excluded, files kept). The Phase 7
  holdouts were measured before the freeze with the data sealed (the user's decision, Ruling 82); this replaces
  freeze-before-measure for this round only. The data stays on the EliteBook in runs/p7; nothing is packaged, copied, derived, QC'd
  or aligned by the controller or any agent until both tags exist; the controller reads only orchestrator pass/fail/stage lines, as
  needed to re-run failures; a sha256 manifest of runs/p7 is taken before unsealing and recorded in the freeze commit message and in
  PROTOCOL.md; any choice change after cells started requires a ruling made without reading cell data.
- **Timing day (Ruling 91).** The amendment prints the actual timing and Monsoon timestamps and the P7-2 status per holdout (met /
  nominal / not met). Calibrated-tier results of a holdout whose timing was not on a clearly different day from its Monsoon session
  are optimistic relative to the pre-registered design and are flagged.
