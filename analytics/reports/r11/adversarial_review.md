# R11 independent adversarial review

Status: design, implementation, barrier and final results reviews complete. Reviewer did not fit models or perform lab operations. Reserved results were inspected only after one-time scoring and publication of `swiglu_test_predictions.csv`.

## Scientific claim boundary

The requested experiment requires distinct operation-family regressors trained against individually observed operation timings. Whole-network labels regressed jointly against aggregate operator counts do not satisfy that request. Existing profiler durations are normalized timing proxies, not independently measured per-operation energy. Summed predicted latency multiplied by an independently predicted whole-network power is a composed energy prediction, not a sum of measured operation energies.

R9 fixed physical plus GP remains the baseline. R10's previously unblinded 20 test observations are development data for R11. Reusing them cannot establish independent prospective performance. Frozen R10 artifacts must remain unchanged. No production change follows from development results alone.

## Gates before interpreting performance

1. Split by complete held-out architecture, including all inputs, clocks, repeats and profiles. Related variants should also receive a sensitivity analysis by architecture family. Raw operation-row splits give invalidly optimistic evidence.
2. All learned normalization, feature scaling, model selection, power mappings and total-latency calibration use only proper-fit architectures. Define the operation target explicitly. Scaling a training profile's operation times by its own unprofiled/profiled ratio defines a proxy target; using a held-out ratio during prediction is leakage.
3. Prediction consumes portable graph geometry, calls and request clock only. NUC duration columns and held-out Pi timing/dispatch residuals must be excluded explicitly. A graph loader preferring Pi profiles needs particular scrutiny.
4. Audit fused parent/child selection and backend semantics. Native attention, decomposed attention and opaque einsum cannot be silently treated as interchangeable. Report missing preprocessing, postprocessing and dispatch work.
5. Unsupported classes receive an explicit shared fallback or partial pooling and an out-of-support flag. They must never become zero cost. Report their predicted share and error separately.
6. Report operation rows, profiles, configurations and independent architecture counts per class. A large number of repeated operation rows is not large independent support. Weighting must prevent long graphs or many profiles from arbitrarily dominating.
7. SwiGLU requires evidence of the composite gate/up projections, SiLU, multiplication and down projection. Generic SiLU is insufficient; a composite cost must replace its constituents to avoid counting GEMM twice. If evidence is absent, state that no SwiGLU regressor was trained.
8. Compare every declared method against the same R9 baseline on identical eligible folds. Publish exclusions, fallback coverage, median, P90, worst error, signed bias and architecture-level errors for both latency and energy. Keep failed tails and split sensitivity visible.
9. Any uncertainty evaluation must use architecture-grouped out-of-fold errors, keep calibration architecture labels out of proper-fit, and state its empirical domain. Exchangeability for unknown architectures is an assumption, not an automatic guarantee.

## R7 warning signs

The existing R7 diagnosis found substantial in-sample model misspecification: universal inverse-clock scaling, conflation of memory views with copies/cat, global with window pooling, opaque einsum with ordinary GEMM, and omission of GEMM reduction length and arithmetic intensity. At 1500 versus 2400 MHz the observed whole-network slowdown was approximately 1.19–1.34, not the assumed 1.6. Shape features should describe these mechanisms rather than only total FLOPs.

R7 V7d reached 5.31% development median APE after eleven variants across two rounds and task-specific fitted scaling, but still had 26.30% worst APE. That selected development figure does not demonstrate an independent improvement. R7 also explicitly zero-costed unseen opaque matmul, a failure mode R11 must avoid.

## Minimal bounded comparison

Freeze one small candidate list before scoring: a simple physically motivated per-class regressor and one flexible regressor, both with the same shared fallback and geometry. Use architecture-grouped development evaluation to compare their composed latency and energy against the unchanged R9 baseline. If selecting a winner from those results, label its score development performance. Reserve any genuinely new prospective labels before acquisition and unblind once only after the prediction artifact and acceptance criteria are frozen.

## Pending review

- Whether separate operation models actually fit individually labeled rows.
- Leakage barriers and proper-fit boundaries in source code.
- Class support, SwiGLU availability and fused-operation accounting.
- Matched baseline comparison, failure cases and final claim wording.

## Proposed protocol review before fitting

The proposed two fixed candidates (nonnegative ridge physics and fixed ExtraTrees log residual), per-refined-class fits, shared positive fallback, NUC-only structural inference, three architecture-grouped splits and family sensitivity are scientifically reasonable for a bounded retrospective comparison. Reporting both raw sums and task-calibrated sums makes the contribution of whole-network calibration inspectable. The proposed 369 observed cells across 55 architectures are development evidence only.

Pre-freeze clarifications communicated to the implementer:

- Only 35 architectures have Pi operation targets. Distinguish those from architectures with only whole-network observations. Report each fold's operation-support count and fallback coverage.
- R9's algorithm can remain unchanged, but its fitted power/GP state must exclude held-out architectures for a grouped comparison. A pretrained state containing validation labels would invalidate the outer result; disclose any unavoidable overlap explicitly.
- Fit task calibration from training-only NUC graph sums to training-only whole-network latency. Missing overhead is absorbed by that calibration; it is not independently measured operation cost.
- Define relative-error duration floors and architecture weighting in advance. Normalize each architecture's final contribution so tiny operations and repeated profiles do not dominate arbitrarily.
- Define architecture families before scoring rather than using results to decide which related models belong together.

The proposed separate standalone SwiGLU experiment can supply genuine composite latency targets, provided all three projections, SiLU and gate multiplication are included exactly once. Record bias choice, FP32 layout, CPU backend, inference mode, actual clocks and thermal state. Generate tensors outside the timed region and distinguish warm-cache repeated execution from first-call latency. Two randomized rounds measure repeatability; they do not increase the six independent training geometries to hundreds of independent examples. Reserved dimensions support a narrow geometry-extrapolation test, not full LLM energy or broad family-generalization claims. Keep both fixed models' failures visible without changing hyperparameters after reserved labels are seen.

## Initial source review (before fitting)

Reviewed `r11_models.py`, `r11_study.py`, `tools/r11_swiglu.py` and the frozen protocol without opening reserved timing labels. The central implementation does fit distinct class experts against individual normalized Pi operation labels. A class must have three architectures and thirty rows; unsupported classes receive pooled positive physics estimates. Geometry-only NUC inference explicitly selects six structural columns. Both whole-network and operation training exclude the outer test architectures; R9 power, latency and energy models are refitted on proper-fit observations. The task calibration masks test architectures and averages first within architecture. No direct held-out timing leakage was found in that prediction path.

The standalone benchmark executes exactly three bias-free linear projections, SiLU and multiplication under CPU inference mode; inputs and weights are initialized outside timing. Frozen predictions are constructed from configuration geometry without reading reserved timing files. No source edits or model fits were made by this reviewer.

Pre-acquisition blockers communicated:

1. Reserved scoring uses an inner merge after checking only the raw row count. Mismatched configuration keys could silently remove observations. Require exact key-set equality, unique keys, complete output cardinality, valid positive finite samples/predictions and expected protocol/config identities.
2. Prediction/model/freeze outputs can be overwritten by rerunning the freeze stage. Add an existing-artifact guard before any write and bind acquisition to the frozen prediction/model/manifest hashes. The acquisition runner currently verifies only the protocol hash.

Nonblocking reporting corrections: output and intermediate tensors allocate within the timed eager block, so “all allocations excluded” is inaccurate; only input/weight construction is excluded. SwiGLU bytes and derived output features are analytic proxies rather than exact memory traffic/output cardinality. Its byte expression does not include the final down-projection output write. These approximations should be disclosed and kept fixed after evaluation.

## Barrier recheck at e61e6bd

Both pre-acquisition blockers are resolved in the reviewed source. The freeze stage rejects existing artifacts before fitting or writing. Acquisition verifies frozen predictions, model and training hashes; raw records bind the freeze manifest. Scoring checks the exact registered unique configuration keys, all thirty-six outputs, positive finite timings and predictions, source/protocol identity and recorded quality conditions. The source freeze now records all analytics Python modules and standalone acquisition/pinning dependencies. `protocol_clarifications.md` resolves the allocation wording and correctly limits the geometric proxies and overlapping-family claim. No remaining pre-acquisition blocker was found. This recheck concerns code barriers, not an endorsement of unobserved performance.

## Final results review and verdict

Independently recomputed metrics directly from the final prediction CSVs, without fitting or changing predictions. All 22,140 whole-network prediction rows are finite; every method/target/complete split has 369 unique cells. Recorded proper-fit architecture identities have no overlap with their registered outer test architectures. Recomputed baseline/tree energy medians and worst errors agree with the report, as do both standalone SwiGLU summaries. Protocol, training data, model, frozen predictions and test scoring hashes match; every entry in `result_hashes.json` matches its file.

The separate collector only combines completed shards. Its handling of three headerless empty operation-score shards is consistent with frozen families lacking Pi operation labels; the whole-network predictions remain present. This recovery does not constitute a refit or result-dependent selection.

**Verdict: the requested operation-specific models were actually trained, the bounded comparison is interpretable, and the current baseline should be retained.** Trees improve retrospective architecture-split energy MdAPE to 4.70%, 5.71% and 4.57% versus baseline 7.14%, 8.53% and 7.25%. However, their worst errors increase to 50.97–57.04%. Family-held-out energy has only a small median gain (7.88% versus 8.16%), worse P90 (19.13% versus 17.31%) and a much worse maximum (67.64% versus 24.91%). The worst family case is shufv2x05 at size224/2400MHz. These are development results on previously observed data, not independent whole-network confirmation.

The positive fallback meets the implementation's no-zero rule but does not establish adequate support: opaque matmul has 99.96% class underprediction in the first registered architecture split. Predicted fallback share reaches 55.89% in the full evaluation. This is a material limitation for unsupported kernels and backend regimes. Main compute-class trees improve strongly, while metadata/copy/other and opaque categories remain poorly modeled. Whole-network task scaling and error cancellation can hide individual operation failures; the raw and class-level tables appropriately preserve them.

The genuinely prospective, separately acquired SwiGLU composite test supports only the limited preregistered block-latency result. Trees pass its gate with 5.37% MdAPE, 10.19% P90 and 11.53% maximum/worst underprediction. Physics fails with 11.33% MdAPE and 26.28% worst underprediction. Both candidates are retained, and no test-based winner selection changes a production model. Two reserved geometries and eighteen token/clock conditions do not establish broad tail coverage, family-disjoint transfer or full-LLM energy accuracy. Those labels are now observed and unavailable for reuse as untouched confirmation.

Reporting nits communicated: define bias as mean signed percent error; explicitly label the displayed operation-error table as the first predetermined architecture seed; make weak fallback coverage visible alongside its positivity. No score-altering implementation error was found in the reviewed result path. No production or historical acceptance changes are supported by this review.
