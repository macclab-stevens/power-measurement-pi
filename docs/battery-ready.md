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

## Not covered

Camera capture, radio (Wi-Fi is off during every measurement), training, language models, and missions longer than
the 30-minute soak ramp, which are extrapolated and flagged. A torchvision load phase was measured as random weight
initialisation, not a read from storage.
