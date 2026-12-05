# Phase 7 holdout changes (Task 15)

None. Every lockbox-6 configuration, every LLM-holdout configuration and every mission profile was measured as pre-registered: no substitution, no drop, and every timed configuration has its timing file from the Dec 4 timing day (images 20 / 20, missions 6 / 6, lm_holdout 24 / 24, lm_calib 60 / 60).

Not a holdout change, recorded for completeness: in the cross-day reproducibility set repro_ondemand_d2 (ondemand governor, fan auto, heat soak), three specs were refused for thermal throttling on Dec 4; each was re-run once on Dec 5 (P7-2): one passed, two were refused again (throttled at end, one with an under-voltage alarm), so that set has 8 of 10 files. The first refused files are kept in repro_ondemand_d2/_refused_first/.

The three mission-3 radio cells (profile M3A) could not run before the freeze (camera not detected); they are measured after the freeze (Ruling 106).
