# R7 Phase 7: re-measuring the holdout after the camera fault (Ruling 109)

Written and committed on 2026-12-06, **before any re-measured cell ran**. The frozen predictions are unchanged: tag `r7-frozen` (cd1a45f) and tag `r7-llm-frozen` (fb59a48). This document fixes how the holdout is re-measured and scored, before any new truth exists.

## The fault

- **Cause:** the Pi's camera, an imx708_wide_noir (Camera Module 3 Wide NoIR), failed. It drew extra current on the Pi's 3.3 V rail (`vcgencmd pmic_read_adc`, 3V3_SYS_A).
- **Rail readings:**

  | when | 3V3_SYS_A |
  |---|---|
  | normal, every earlier session | 0.137–0.156 A |
  | Phase 7 sessions (the fault) | 0.353–0.360 A |
  | idle Pi, just before the swap | 0.403 A |

- **Effect at the 5 V input:** about 0.75 W. The Phase 7 idle baselines were 0.7–0.9 W above every earlier session.
- **When:** not detected from the boot at 2026-12-04 16:33, which followed the 14:25 power-path loss, until 2026-12-06 00:20.
- **What it affected:** all 73 sealed holdout cells (lockbox6 40, lmhold 27, mission3 6), all measured on Dec 5 in this state.
- **What it did not affect:** the training cells of the frozen models. Their collection ended on Dec 3.
- **Timing files:** the Dec 4 timing day ran during the fault, but those runs are latency only. Throttled runs were refused, so the extra rail load does not enter them.
- **Fix:** on 2026-12-06 the camera was replaced by an imx708 (Camera Module 3: standard lens, IR filter). 3V3_SYS at idle then read 0.143–0.149 A. Throttling 0x0, wlan0 down, and a full-resolution capture works.

## Rules (fixed now)

1. **The first scores stay on record, labelled FAULTY RIG.** These are the lockbox6 and lmhold scores, and the mission 3 phase scores, from `lockbox6.py score` and `lmhold.py score` (commit a0019f4 and this commit). `reports/r7/FAULTY_RIG.md` labels them. They are not the confirmatory Phase 7 result.
2. **The same 76 holdout specs are measured once more:** lockbox 6 (40), the LLM holdout (24), the G1–G3 generate missions (3), mission 3 M3B/M3C (6) and M3A (3). The cell ids are new, with `_m2` before the repeat number (`host/manifests_p7r`). The spec, order and arguments are otherwise byte-identical to `host/manifests_p7`.
   - This is freeze-before-measure: every re-measured cell starts after `frozen_at_ns` and has no entry in the sealed manifest (Ruling 106 checks both).
3. **Scored once, with the frozen scoring code unchanged:** `lockbox6.score` and `lmhold.score`, with a clean code pin.
   - **Inputs:** the unchanged frozen files. The data root mirrors `~/pi-power-data`, but its `lockbox6`, `mission3` and `lmhold` folders hold only the re-measured cells.
   - **Outputs:** `reports/r7/rerun/`.
   - **The re-score is the confirmatory R7 Phase 7 result, whatever it shows.** The flags come from `cli.py battery-ready --round r7 --scores reports/r7/rerun`.
4. **One re-measurement only.** Another needs a rig fault verified by the checks below, which are fixed before any score is seen:
   - 3V3_SYS at idle above 0.25 A, or
   - the idle baseline more than 0.3 W above the pre-fault sessions.
5. **Camera equivalence.** The new module is a different imx708 variant from the one the camera training cells used (imx708_wide_noir: the same sensor, a different lens and IR filter).
   - **Test:** before M3A, run 2 cells of the Phase 5 spec `r7p_camera_fps15` at 2400 MHz (`camcheck`).
   - **Measure:** the mean camera-phase power of those 2 cells (`peripheral` P_phase_W), against the mean of the training cells `r7p_camera_fps15_2400_r00` / `_r01`.
   - **Within 3 %** (the Phase 5 reproducibility exit): M3A is scored as frozen, gated where its rows are gated.
   - **Otherwise:** every M3A row is exploratory, reported but not gated.
   - M3B and M3C have no camera phase.
6. **Rail checks.** The measurement chain reads 3V3_SYS at idle before every group and after the last one, as the median of 3 reads. Any reading above 0.25 A stops the chain, and rule 4 applies to the cells it bounds.
7. **Unchanged:** `host/p7_exclusions.json` (no exclusions), the QC and the P5 filters.
