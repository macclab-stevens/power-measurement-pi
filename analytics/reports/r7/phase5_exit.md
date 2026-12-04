protocol_commit 58d64e524279359f3f97f787b9f9abdea850008f plan docs/superpowers/plans/2026-12-03-r7-ingest.md

# Phase 5 exit report (protocol P5): camera and radio

Files: `peripheral_cells.csv` (one row per record r7p camera or radio cell, with the filters), `peripheral_power.csv` (the table `mission.compose` prices from), `duty_check.csv` (exploratory), `phase5_exit.csv`. 20 cells, 10 units; the claim is reproducibility (leave-one-repeat-out), nothing is fitted.

## The criteria

| criterion_id | criterion | statistic | value_pct | bound_pct | status | n | note |
|---|---|---|---|---|---|---|---|
| P5-a | camera and radio steady power reproducible across repeats | worst-unit (max - min) / mean of the two repeats' steady power | 2.2057 | 3.0000 | met | 10 | worst unit radio idle 0 Mbit/s @ 2400 MHz; 10 of 10 units reproducible |
| P5-b | one mission-3 profile uses both camera and radio | deferred | nan | nan | deferred | 0 | mission 3 (Phase 7) |

P5-a is met when every unit has two passing repeats and the unrounded steady-power rel_range is <= 3.0 %; the value is the worst unit's. P5-b is deferred to Phase 7. On a miss the row stays in `peripheral_power.csv` with its widened band and `reproducible` False, and `compose` flags it in every quote that uses it.

## Per unit

rel_range columns are percent of the mean over the passing repeats; `rel_range_dynamic` (P - baseline_W) is exploratory: the dynamic part is a few tenths of a watt, so its relative spread is large.

| kind | fps | mode | mbps | cpu_mhz | n_pass | P_W | rel_range | rel_range_phase | rel_range_dynamic | reproducible |
|---|---|---|---|---|---|---|---|---|---|---|
| camera | 5.000 | nan | nan | 1500 | 2 | 4.006 | 0.051 | 0.019 | 18.193 | True |
| camera | 5.000 | nan | nan | 2400 | 2 | 4.861 | 0.763 | 0.757 | 106.964 | True |
| camera | 15.000 | nan | nan | 1500 | 2 | 4.087 | 0.791 | 0.809 | 1.658 | True |
| camera | 15.000 | nan | nan | 2400 | 2 | 4.948 | 0.519 | 0.531 | 5.314 | True |
| camera | 30.000 | nan | nan | 1500 | 2 | 4.192 | 0.089 | 0.081 | 0.435 | True |
| camera | 30.000 | nan | nan | 2400 | 2 | 5.087 | 0.756 | 0.935 | 31.484 | True |
| radio | nan | idle | 0.000 | 2400 | 2 | 4.942 | 2.206 | 2.206 | nan | True |
| radio | nan | tx | 1.000 | 2400 | 2 | 5.120 | 0.567 | 0.567 | 3.033 | True |
| radio | nan | tx | 5.000 | 2400 | 2 | 5.225 | 1.047 | 1.047 | 67.073 | True |
| radio | nan | tx | 20.000 | 2400 | 2 | 5.526 | 0.278 | 0.278 | 28.147 | True |

## Failed filters

none: every record cell passes (alignment, QC-primary, fps_ok / rate_ok, link and device checks).

## Wi-Fi association delta

`peripheral.wifi_assoc_delta_W()` at 2400 MHz: **+0.0624 W** (radio idle row of `peripheral_power.csv` minus the R6 frozen idle power for nov2026, 2400 MHz, fan full).

## Duty check (exploratory)

Exploratory, never gated (protocol Exploratory; Ruling 30: sequential duty cycles, one repeat each). The six `r7p_duty_*` cells are priced with the `mission-predict` defaults, the R6 bundle and the table above, and compared with the measured energy of their `mission:*` labels.

| cell_id | pred_J | truth_J | ape_pct | ape_pct_idle | ape_pct_load | ape_pct_camera | ape_pct_infer | complete |
|---|---|---|---|---|---|---|---|---|
| r7p_duty_mbv3_fps15_2400_r00 | 371.10 | 385.18 | 3.66 | 0.29 | 37.75 | 4.36 | 0.12 | True |
| r7p_duty_mbv3_fps30_2400_r00 | 381.10 | 392.86 | 2.99 | 0.29 | 38.87 | 3.41 | 1.52 | True |
| r7p_duty_mbv3_fps5_2400_r00 | 366.21 | 384.39 | 4.73 | 0.75 | 39.14 | 5.56 | 0.26 | True |
| r7p_duty_resnet18_fps15_2400_r00 | 451.75 | 463.63 | 2.56 | 1.47 | 2.69 | 5.90 | 7.69 | True |
| r7p_duty_resnet18_fps30_2400_r00 | 461.75 | 463.31 | 0.34 | 0.27 | 3.56 | 3.37 | 9.44 | True |
| r7p_duty_resnet18_fps5_2400_r00 | 446.86 | 466.24 | 4.16 | 5.87 | 0.52 | 7.28 | 6.80 | True |

Whole-mission APE: median 3.32 %, max 4.73 % (exploratory).
