# FAULTY RIG: these Phase 7 scores are not the confirmatory result

The files listed below were scored once from the holdout cells measured on 2026-12-05. During that session a failed camera drew about 0.75 W of extra current on the Pi's 3.3 V rail: 3V3_SYS read 0.353–0.360 A, against 0.137–0.156 A normally. Every measured truth in these files therefore includes a load the frozen models never saw.

Files:
- `lockbox6.md`
- `lockbox6_*.csv`
- `lockbox6_score_meta.json`
- `mission3_phase_scores.csv`
- `lmhold.md`
- `lmhold_*.csv` and `lmhold_score_meta.json`

They stay on record unchanged. The holdout is re-measured once with the camera replaced, against the same frozen predictions. That re-score, in `reports/r7/rerun/`, is the confirmatory result. See `docs/review/2026-12-06-r7-rerun-protocol.md` (Ruling 109).
