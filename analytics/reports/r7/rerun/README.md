# R7 Phase 7 re-measurement: the confirmatory score (Ruling 109)

This folder holds **the** confirmatory score of lockbox 6, mission holdout 3 and the LLM holdout (with generate missions G1–G3). The first scores, in
`../`, were taken while a failed camera loaded the Pi's 3.3 V rail. They are kept, labelled FAULTY RIG (`../FAULTY_RIG.md`), and are not confirmatory.
Protocol: `docs/review/2026-12-06-r7-rerun-protocol.md`. It was fixed in f2dd3c3, before any re-measured cell ran.

## Data

- The same 76 holdout specs were measured once more, under new ids `<first id>_m2_rNN`. Manifests are in `host/manifests_p7r/`; the camcheck cells are separate.
- Recorded by the EliteBook (Monsoon) on 2026-12-06. Every cell started after both freezes: lockbox 6 and the LLM holdout, both 2026-12-05.
- `verify_sealed_cells` (Ruling 106) checked that none of them has an entry in the sealed manifest.
- `chain_log.txt` is the run log. It holds every cell's outcome, and the 3V3_SYS rail median before each group and after the last one (rule 6; the rule 4 fault threshold is 0.25 A).
- The data were packaged per source by `host/package_dataset.py` (`runs/p7r/pkg_p7r.sh` on the EliteBook).
  - Sources: `lockbox6` (40 cells), `lmhold` (27), `mission3` (9), `camcheck` (2). The trace repack was verified, and no cell was excluded.
  - `data_sha256.txt` lists the sha256 of every file that was scored.

## Scoring (rule 3: frozen files and code unchanged)

```
cd analytics
.venv/bin/python scripts/p7_rerun.py camcheck --base ~/pi-power-data --cells ~/pi-power-data-rerun/src/camcheck --out reports/r7/rerun/camcheck.json
.venv/bin/python scripts/p7_rerun.py mirror --base ~/pi-power-data --root ~/pi-power-data-rerun/root \
    --holdout lockbox6=~/pi-power-data-rerun/src/lockbox6 --holdout mission3=~/pi-power-data-rerun/src/mission3 \
    --holdout lmhold=~/pi-power-data-rerun/src/lmhold --id-marker _m2_
.venv/bin/python scripts/p7_rerun.py score --root ~/pi-power-data-rerun/root --out reports/r7/rerun
```

- The mirror links every base data folder except `derived`, and puts the re-measured folders in place of `lockbox6`, `mission3` and `lmhold`.
- `score` runs `lockbox6.score`, `lmhold.score` and `cli.py battery-ready --round r7` once, with `ANALYTICS_DATA` set to the mirror.
- Both score labels are "confirmatory: frozen models, frozen predictions, unchanged code", and the code pins are clean (`*_score_meta.json`).
- Before this score, `p7_rerun.py verify-first-run` (the same driver and code) reproduced the committed first-run scores byte for byte from the first-run data.

## Rule outcomes

- **Rule 5, camcheck:** `camcheck.json`, verdict **equivalent**. M3A is therefore gated as frozen, and `m3a-exploratory` was not run.
- **Rule 4, one re-measurement:** no rig fault was found. The rail checks are in `chain_log.txt`, and the camcheck baselines in `camcheck.json`.
- **The result:** `battery_ready.txt` holds the flags.
  - The detail reports are `lockbox6.md` and `lmhold.md`; the row scores are in the CSVs.
  - `tests/test_lockbox6.py::test_real_holdout_qc_runs_and_every_configuration_has_a_primary_cell` passes with `ANALYTICS_DATA` set to the mirror.

## Known wording issue in the generated reports (not changed: rule 3)

The header sentences of `lockbox6.md` and `lmhold.md` are fixed text written for the first run. They say the holdout cells "were measured sealed before the
freeze", and `lmhold.md` adds that every scored cell "has the run_meta.json sha256 of its sealed entry".
- For these cells that is not what happened: they were measured after the freeze, and were checked as such by the Ruling 106 branch of
  `verify_sealed_cells`.
- Changing the text would change pinned code, so it stays.

The comparison with the first run is in `../phase7_report.md` (exploratory).
