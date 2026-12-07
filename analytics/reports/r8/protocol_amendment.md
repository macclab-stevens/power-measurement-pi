- **R8 (plan `docs/superpowers/plans/2026-12-06-r8-implementation.md`, spec `docs/review/2026-12-06-r8-plan.md`, pre-registered at
  `8529abced68cea05044164388493d86e3a865a07`; frozen at tag `r8-frozen`).** R8 is written to make the BATTERY_READY flags true,
  confirmed on a fresh holdout (holdout 2), scored once, after a freeze. The quotes and the frozen fit hold for this Pi 5 unit.
  - **Freeze before measure (D6).** No holdout-2 cell (sources `lockbox7`, `mission4`, `lmhold2`) is measured before tag
    `r8-frozen`. The holdout-2 Pi timing records end at least 24 h
    before the first holdout-2 Monsoon cell. The freeze records their dates and the planned start.
  - **Gates unchanged.** M = 25 %. Calibrated worst energy error ≤ M/2. Blind-supported worst ≤ M. Mission band coverage
    ≥ 80 % with median half-width ≤ M/3. Peak-envelope coverage ≥ 90 % of cells. At least 3 rows per gate, else not
    evaluable, and not evaluable counts as not met. The flags BATTERY_READY_{CALIBRATED,CORE,VIT,LLM} are printed by
    `cli.py battery-ready --round r8`.
  - **User decisions (2026-12-06).**
    - D1: lockbox 6, mission 3, the R7 LLM holdout and G1–G3 (all spent at R7) are absorbed into training.
    - D2: holdout 2 is 10 core and 10 ViT configurations × 2, plus 4 calibrated int8 configurations × 2, 10 LLM
      configurations × 2, mission 4 (M4A, M4B, M4C, M4V, M4L × 3) and the generate missions G4–G6 × 3.
    - D3 = A: missions over 30 min use the duty-weighted soak model. If its exit check misses, D3 = B applies and those
      missions are tier wide.
    - D4 = A: blind CNN quotes use `M1Ridge` fp32. Calibrated quotes use measured latency × the Roofline + q_share power
      model. Calibrated int8 is unlocked by P3-a_cal.
    - D5 rejected: every band uses `mode_a.conformal_halfwidth` with K = the number of exchangeable units, and every
      G-band stays at M/3.
    - D6: strict freeze-before-measure.
  - **Training set.** Post-fix data only (v3 onward; v1, v2 and lockbox 1 are excluded). The sources are the R7 frozen
    sources, plus lockbox 6, mission 3 and the LLM holdout (D1), plus Block 1 (`r8a` vision fill, `r8lm` qwen3 stems, `r8soak`
    35-min soak cells, and Block 1d `r8p` below), all of it training data recorded ahead of tag `r8-frozen`. For lockbox 6, mission 3 and the LLM holdout, only the re-measured
    cells (after the camera fault) enter. The tables are `reports/r8/mode_a_configs_r8.csv` and
    `reports/r8/lm_table_r8.csv`; the freeze records their row counts, base models, stems and sha256.
  - **Peripheral table (Block 1d, controller ruling 2026-12-07).** The pre-registered profiles M4B, M4V and G6 run camera
    (5 fps) and radio (tx 5 Mbit/s) phases at 2000 MHz, and M4C runs a radio phase at 1500 MHz. The R7 table
    `reports/r7/peripheral_power.csv` has camera at 1500 and 2400 MHz and radio at 2400 MHz only, and `mission.compose`
    matches the clock exactly, so the freeze dry run refused all four profiles ("no peripheral data").
    - The missing units were measured as training data before the freeze: source `r8p`, cells `r8p_camera_fps5_2000`,
      `r8p_radio_tx5_2000` and `r8p_radio_tx5_1500`, 2 repeats each, with R7's own 60 s single-phase profiles.
    - Radio idle (associated) was measured too, `r8p_radio_idle_2000` and `r8p_radio_idle_1500`, 2 repeats each. The P7-5
      Wi-Fi association delta (radio idle minus the R6 idle at the mission clock) is otherwise undefined at those clocks, and
      `mission.compose` would then price M4B, M4C and G6 without it and without a flag.
    - The R8 mission composers carry the R6 frozen idle table that the delta is defined against, as the R7 freeze did
      (`lockbox6._r6_idle`).
    - The R8 freeze prices missions with `reports/r8/peripheral_power_r8.csv`: the R7 rows unchanged, then the new units,
      built by the R7 P5 rules (`cli.py r8 peripheral`).
    - The decision came from the profiles and the table's coverage, not from any holdout-2 outcome. No holdout, rule,
      bound, grid or candidate changed.
  - **Bands.** Seen models use leave-one-configuration-out conformal with K = the number of models (this fixes the R7 band,
    where K = 5 folds saturated the level at 1.0). The LLM band is conformal with K = the number of stems. The unseen core
    and ViT bands are conformal over S-LOMO with K = the number of models in the group. The values are in the frozen
    bundle.
  - **Exit checks and rules.** The exit checks of P8-3 were run on training data only, by `cli.py r8 nested-select` and
    `cli.py r8 exit-checks`. A missed check applied its pre-registered fallback mechanically.
    - Outcomes: `reports/r8/exit_checks.csv`.
    - Rules: `reports/r8/frozen/rules.json`, schema `r8-rules-1`.
    - The freeze records the sha256 of both files.
    - P3-b (ViT power, nested max 9.38 % against 8.0 %): not met, so `vit_supported = false` and the vit, swin and
      maxvit families are capped at wide.
    - P3-a_cal (int8 power, nested max 8.94 % against 8.0 %): not met, so `int8_cal_enabled = false` (timed int8 quotes
      refused).
    - P3-a (blind int8 energy, median 17.95 % against 10.0 %): not met, so `int8_blind_enabled = false` and
      `train_precisions = ["fp32"]`.
    - P4-a (LLM decode, 4.12 % against 10.0 %) and P4-b (LLM prefill, 4.12 % against 15.0 %): met, so
      `llm_blind_candidate = true`.
    - P4-c (calibrated LLM, 1.81 % against 5.0 %): met, so `llm_calibrated_enabled = true`.
    - S-seen (seen-model coverage 93.9 % against 90 %, K = 27 models): met, so `seen_band = "conformal"`.
    - S-peak (peak coverage 96.2 % against 94 %): met, so `peak_q = 0.975`.
    - S-soak (leave-one-long-run-out max 6.04 % against 3.0 %): not met, so `soak_enabled = false` (D3 = B): missions
      over 30 min are tier wide and M4L is exploratory.
    - `fp16_enabled = false` and `margin = 0.25` by rule.
    - Picked variants (nested selection): power RQ20 with alpha 0.1; seen model LOCO_M1Ridge with alpha 0.1; LLM SepQ_L
      decode, wbs prefill, with the seq power term. The LLM timing calibration is re-derived from the holdout-2 timing
      day's `lm_calib` set into `reports/r8/lm_timing_calibration.json`; the image timing calibration stays the R7 one.
  - **Refusals.** fp16. Threads ≠ 4 or batch ≠ 1. int8-static on a ViT-family model. int8-dynamic on a CNN (a rule, not a
    data count). Calibrated int8 unless P3-a_cal is met. Blind int8 unless P3-a is met. An int8 (family, quant) pair absent
    from training. A request flagged timed with no matching timing record is treated as not timed (controller ruling, Task 9).
    ViT families are capped at wide when P3-b is not met. Missions over 30 min are tier wide under D3 = B.
  - **Holdout 2.** The manifests are written by `host/matrix_r8h.py` and committed with the freeze, which records their
    sha256. Substitutes and drops are listed in `host/r8_holdout2_changes.md` before any holdout-2 cell is measured.
    - One substitute was recorded before the freeze: C06, because the harness cannot run `yolo11n-seg` (its segmentation
      head returns a tuple that the image NMS rejects). The pre-registered fallback `yolov8m` at 512 px and 2000 MHz is
      measured in its place. There are no drops.
    - G6 is LLM-only (idle, camera, radio, generate): `run.py --mission` cannot mix image and generate phases (controller
      ruling C3).
    - G4 and G5 follow the P8-5 generate profile (idle, generate, radio) and have no camera phase.
  - **Scoring.** Once per holdout, by `lockbox7.py score` and `lmhold2.py score`, then `cli.py battery-ready --round r8`.
    A rescore is exploratory. Spent holdouts (lockboxes 1–6, missions P, Q, 3, the R7 LLM holdout, G1–G3) stay exploratory.
