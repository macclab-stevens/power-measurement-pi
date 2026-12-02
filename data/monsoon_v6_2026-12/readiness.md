# Predictor readiness: monsoon_v6_2026-12

Generated 2026-12-02T01:22:39 by `host/package_dataset.py`.
7 of 10 items satisfied. Each line is computed from the data in this folder where it can be.

- [x] **All cells ok, or explicitly excluded with a reason.** 6 kept + 0 excluded = 6 of 6 manifest cells
- [ ] **Alignment residual < 1 ms for every kept cell, DVFS included.** worst 0.2152 ms (v6_T1_2400_r01) over 6 cells; NO DVFS cell in this selection
- [ ] **Counter coverage >= 95 % for every v2 cell.** 6 v2 cells; 6 without counter data, e.g. v6_T1_2400_r00
- [x] **Holdout recorded for every cell.** run_meta.holdout present and equal to the model rule for all cells; cells per tag: none 6
- [ ] **Every quantized variant has mAP, energy/frame and latency/frame.** no quantized cell in this selection
- [x] **mAP of every YOLO cell measured on the Pi (plan Task 16).** 6 of 6 YOLO cells carry a Pi-measured mAP reference
- [x] **Coverage table published.** coverage.csv written (dimension, value, n_cells)
- [x] **README and manifest included, with the v1-vs-v2 counter split.** README.md with the counter-split section; manifest.jsonl + results.jsonl copied; committing them to the dataset branch is the controller's step
- [x] **Probe outcomes documented.** 8 of 8 probes have an outcome in dataset-v2.md section 6
- [x] **Trace repack verified (parquet identical, events gz identical).** 6 of 6 cells repacked and verified (schema, row count, values; gz bytes)
