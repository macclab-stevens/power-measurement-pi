Written by the controller after the confirmatory re-score. It contains no numbers: the figures are in the sections above and in `rerun/`.

1. **No battery-ready flag holds.** Each failed gate points to a different fix. Any change made from these rows is exploratory until a fresh holdout confirms it.
   - **G-cal (calibrated):** one CNN at the top clock is over-predicted, and outside its band. The fp32 LLM prefill rows at the top clock are under-predicted. Every other calibrated row passes.
   - **G-peak (calibrated and core):** the misses are small overshoots, all on the hottest loads: fp32 LLMs at the top clock, and one RegNet. Until a revised peak model is confirmed, size the converter and the battery's C-rate with headroom above the envelope.
   - **G-band (core):** fails on band **width**, not coverage. Every blind mission row is covered, but the M3C band is wide. Band calibration is the lever, not the point prediction.
   - **VIT and LLM:** not evaluable. The frozen tier rules leave no gated, blind-supported row in either group. A future holdout needs such rows, or the gate definition must change. That is a protocol decision for the user.
2. **Spent holdouts.** Lockbox 6, mission holdout 3 and the LLM holdout are spent. From now on they are exploratory only, like lockboxes 1–5 and missions P and Q.
3. **int8 is refused.** Every int8 lockbox-6 row is refused, because int8 is not a training precision of the frozen bundle. To quote int8, train a bundle that includes the int8 rows, then confirm it on a fresh holdout. The refusals table shows what the unrestricted predictions would have scored (exploratory).
4. **Swap phase.** In the mission phase-kind table, swap is the least accurate phase kind. Its share of mission energy is small.
5. **Report wording (Ruling 111).** The fixed header text of `lockbox6.md` and `lmhold.md` describes sealed, pre-freeze cells. Correct it in the next round's code, once changing the scoring code is allowed again.
6. **Rig health.** Every cell now runs only behind the 3.3 V rail gate (stages `rail` and `rig_fault`), which is deployed on both lab machines. A failing peripheral therefore stops a run before it is measured, instead of contaminating it.
7. **Recorder.** The Monsoon recorder must be restarted before its sample counter stalls, around 2026-12-11. The user will do this.
8. **Scope of every quote.** Quotes hold for this Pi 5 unit only. Converter efficiency and usable battery capacity remain assumptions until a converter and battery are measured.
