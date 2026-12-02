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
- **Thermal limit.** With fan auto, vit_b_16 under continuous inference reached 83.7 °C and hit the Pi 5's soft
  temperature limit (get_throttled 0xe0008). The timing tool refused that run. A mission that runs a large ViT
  back-to-back with the stock fan curve will throttle: use the fan at full or gaps between requests, and time the model
  in that same setup.

## Not covered

Camera capture, radio (Wi-Fi is off during every measurement), training, language models, and missions longer than
the 30-minute soak ramp, which are extrapolated and flagged. A torchvision load phase was measured as random weight
initialisation, not a read from storage.
