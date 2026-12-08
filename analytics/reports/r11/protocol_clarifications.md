# R11 pre-fit clarifications

The protocol remains frozen at commit a2326a3. These wording clarifications do not change its settings or criteria. They are recorded before fitting and before reserved test acquisition.

- “All allocations excluded” refers to input and weight construction. Intermediate and output tensor allocations inside the eager SwiGLU expression are timed. The intended domain is warm-cache eager CPU execution with contiguous FP32 tensors and no biases.
- SwiGLU FLOPs are an analytic work proxy: three dense products contribute 6MHI; the additional 5MI term approximates activation/gating work. Sigmoid is not literally five floating-point arithmetic operations. The byte and output-element terms are geometry proxies, not measured memory traffic or exact cardinalities of every intermediate.
- Two rounds estimate within-session repeatability. Six training and two reserved configurations are the independent geometry counts. Their model families overlap; this is not a family-disjoint language-model test.
- Runtime acquisition source and all frozen prediction/model hashes are pinned in the reserved records. A freeze cannot be overwritten by the experiment script. Test scoring requires all 36 exact registered geometry/clock/round keys.
