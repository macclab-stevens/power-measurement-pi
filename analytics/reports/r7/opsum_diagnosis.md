# M6OpSum diagnosis and one round of model iteration (R7 Task 8c)

exploratory=false: everything here is computed on the R6 training configurations (`r6ops_d1`: 88 Pi op profiles of the 35
R6 models at their R6 sizes and clocks, fp32, threads 4, batch 1; R6 table `reports/r6/mode_a_configs_r6.csv`, 96 fp32 /
batch 1 / hooks-off rows) and the 52 NUC op graphs. No lockbox or mission number was used anywhere.

Exit criterion (Phase 2): LOMO median APE <= 7.9 %, worst APE <= 20 %.

## 1. Baseline on the full set

`cli.py opsum-lomo --profiles .../r6ops_d1` at BASE 3b80d2f (35 held-out models, 96 configurations, 0 skipped, 88 profiles):

| model | MdAPE | MaxAPE |
|---|---|---|
| M6OpSum (baseline) | 17.96 % | 86.19 % |
| M4Physics (same rows) | 11.11 % | 77.97 % |

beta was chosen per fold (0.75 in 33 folds, 0.5 in the yolo11n / yolo11s folds).

## 2. Diagnosis (baseline model only; no alternative model was fitted for it)

### 2.1 In-sample vs LOMO: the model form is too weak

Fit on all 88 profiles, predict each R6 row (scratch scripts, numbers below):

| | MdAPE | MaxAPE |
|---|---|---|
| in-sample, NUC graph | 14.6 % | 85.2 % |
| in-sample, the model's own Pi graph | 16.8 % | 97.0 % |
| in-sample, on the 88 profiles' own unprofiled latency | 18.2 % | 105.8 % |
| LOMO (baseline) | 18.0 % | 86.2 % |

Most of the LOMO error is already there in-sample: the model cannot fit its own training data. Only the ViTs (and yolo11m,
maxvit) get much worse out of sample. In-sample signed error per model (mean over its rows) vs LOMO:

| model | rows | in-sample mean err | LOMO mean err | LOMO max APE | M4 LOMO mean err |
|---|---|---|---|---|---|
| convnexts | 1 | +10.8 % | +11.9 % | 11.9 % | +6.5 % |
| convnextt | 4 | +17.8 % | +23.4 % | 44.5 % | +23.1 % |
| densenet121 | 1 | +6.6 % | +6.5 % | 6.5 % | +2.0 % |
| effb0 | 4 | +20.9 % | +23.9 % | 52.4 % | -3.9 % |
| effb1 | 1 | +18.3 % | +18.8 % | 18.8 % | -10.2 % |
| effb2 | 1 | +19.8 % | +20.4 % | 20.4 % | -10.9 % |
| googlenet | 1 | +3.9 % | +3.8 % | 3.8 % | -24.1 % |
| maxvitt | 3 | +34.5 % | +18.4 % | 36.5 % | -9.4 % |
| mbv2 | 1 | +9.7 % | +9.9 % | 9.9 % | -0.2 % |
| mbv3 | 4 | +41.4 % | +43.3 % | 67.9 % | +13.2 % |
| mbv3l | 1 | +19.2 % | +19.4 % | 19.4 % | -9.1 % |
| mnasnet10 | 1 | +28.8 % | +28.9 % | 28.9 % | +10.1 % |
| regnetx400 | 2 | +23.4 % | +25.0 % | 36.2 % | +0.2 % |
| regnety800 | 1 | +39.5 % | +41.8 % | 41.8 % | +12.2 % |
| resnet18 | 4 | +24.9 % | +31.4 % | 54.5 % | -4.1 % |
| resnet34 | 1 | +28.9 % | +32.3 % | 32.3 % | -11.4 % |
| resnet50 | 1 | +45.3 % | +47.6 % | 47.6 % | +3.2 % |
| shufv2 | 3 | +47.6 % | +48.4 % | 62.1 % | -5.9 % |
| shufv2x05 | 2 | +71.3 % | +72.2 % | 86.2 % | +10.9 % |
| shufv2x15 | 1 | +52.4 % | +52.6 % | 52.6 % | -2.5 % |
| squeezenet11 | 1 | -3.0 % | -3.2 % | 3.2 % | +4.9 % |
| swins | 1 | +45.6 % | +52.6 % | 52.6 % | -1.2 % |
| swint | 3 | +47.0 % | +52.9 % | 70.0 % | +4.9 % |
| vitb16 | 3 | -5.0 % | +29.7 % | 42.0 % | +62.8 % |
| vitb32 | 3 | +18.6 % | +57.1 % | 82.2 % | -33.1 % |
| vitl32 | 1 | -10.8 % | -36.7 % | 36.7 % | -49.8 % |
| yolo11m | 6 | -11.3 % | -19.4 % | 33.4 % | -12.3 % |
| yolo11n | 12 | -6.7 % | -12.4 % | 27.6 % | +6.6 % |
| yolo11s | 8 | -4.2 % | -5.4 % | 27.0 % | -1.7 % |
| yolo12m | 1 | -19.6 % | -20.4 % | 20.4 % | -20.6 % |
| yolo12n | 4 | +6.0 % | +6.6 % | 18.1 % | -7.5 % |
| yolo12s | 3 | -2.5 % | -2.3 % | 14.4 % | -5.8 % |
| yolov8m | 3 | +4.4 % | +12.2 % | 23.3 % | +14.5 % |
| yolov8n | 6 | -8.7 % | -8.9 % | 24.3 % | -1.1 % |
| yolov8s | 3 | -3.3 % | -3.1 % | 12.5 % | +4.1 % |

Two systematic patterns stand out:

1. **Clock.** Median in-sample signed error is +36.0 % at 1500 MHz, +9.9 % at 2000 MHz, -0.3 % at 2400 MHz (LOMO: +39.1 /
   +21.3 / -1.2 %). Every term of the model scales as 1/GHz (1500 -> 2400 MHz predicts 1.6x), but the measured
   latency of the 17 model/size pairs profiled at both clocks only grows 1.19x-1.34x (mean 1.265x): about half of the
   time at 2400 MHz does not scale with the core clock (memory stalls, fixed-time work). Per op class, summed time
   1500/2400: norm 1.08, elementwise 1.09, other 1.11, memory 1.12, conv_dw 1.13, conv_1x1 1.19, matmul 1.28, dispatch
   1.28, attention 1.33, conv_kxk 1.34, act 1.42, pool 1.55. The NNLS, unweighted, is dominated by the many 2400 MHz
   rows, so 1500/2000 MHz rows are over-predicted.
2. **Scale.** Small classification models are over-predicted (+20 to +70 %), large YOLO under-predicted (-5 to -20 %).
   The per-op NNLS is unweighted, so a few large YOLO ops set every coefficient.

### 2.2 Per op class share of the held-out error

LOMO fit, NUC graph of the held-out model, per profile: err_c = (predicted time of class c - measured normalized time of c)
/ latency. Shares of sum |err_c| over the 88 held-out profiles:

| class | share of abs error | mean signed err (of latency) | share of measured time |
|---|---|---|---|
| memory | 16.2 % | +4.2 % | 2.6 % |
| conv_1x1 | 14.2 % | +3.1 % | 29.2 % |
| conv_kxk | 13.4 % | +1.2 % | 32.5 % |
| matmul | 13.3 % | +2.9 % | 12.3 % |
| conv_dw | 10.9 % | +5.8 % | 3.2 % |
| attention | 8.2 % | +33.3 % (ViTs only) | 3.3 % |
| dispatch | 7.9 % | -0.2 % | 3.7 % |
| pool | 5.9 % | +1.8 % | 0.6 % |
| act | 4.4 % | +0.9 % | 5.9 % |
| norm | 2.3 % | -0.1 % | 4.4 % |
| other | 1.9 % | -0.7 % | 0.9 % |
| elementwise | 1.4 % | -0.3 % | 1.4 % |

memory, pool and conv_dw carry far more error than time. The coefficients of the all-profile fit show why
(per op, at 1 GHz):

- **memory** is charged 0.27 ms per call and nothing per byte. The class mixes `aten::cat` (581 calls, 757 us per call at
  2400 MHz, but 0 bytes: its TensorList input has no shape) with metadata-only views (view 6 us, select 5 us, slice 6 us,
  permute 11 us, transpose 12 us per call). The per-call cost that `cat` needs over-charges every view, so swin
  (+31 to +34 % of latency from memory alone) and shufflenet (+21 to +55 %) are over-predicted.
- **pool** is charged 0.89 ms per call. `max_pool2d` (YOLO SPPF, resnet stem: 1.39 ms per call at 2400 MHz) sets it, and
  the SE blocks' `adaptive_avg_pool2d` (0.11 ms per call) are over-charged: effb* +8 to +10 %, mbv3 +18 %, regnety800
  +11 % of latency from pool.
- **matmul** is charged 2.38 ms per call besides its flops and bytes. maxvit's 44 `aten::einsum` calls (73.8 ms, 16 % of
  its latency) have 0 flops and 0 bytes (TensorList input, the known feature gap), so only the per-call column can
  explain them, and every `linear` call of convnext / swin / ViT is over-charged.
- **attention** (`_native_multi_head_attention`) exists only in the three ViTs; holding one out leaves two. Its
  measured rate (31.5-66.9 GFLOP/s) is close to the same models' matmul rate (36-82 GFLOP/s): it is mostly GEMM work.
- **efficiency vs arithmetic intensity.** Within a flop class the measured rate rises steeply with flops/bytes and with
  the GEMM reduction length K = C_in/groups x kh x kw (at 2400 MHz, time-weighted): conv_1x1 0.8 GFLOP/s at AI < 2,
  18.5 at 16-32, 27.4 at 32-64, 41.9 at 64-128, 54.2 at 128-256; conv_kxk 17.9 at 16-32 up to 80.1 above 256; matmul
  1.0 (GEMV heads) at AI < 2, 38.7 at 16-32, 74-87 above 32; by K, conv_1x1 3.3 GFLOP/s at K <= 16 up to 58.6 above
  512, conv_kxk 6.4 at K 16-32 (image stems) up to 77.5 above 512, conv_dw 1.8 (3x3) / 6.3 (5x5) / 14.7 (7x7). The
  linear form a*flops + b*bytes gives rate 1/(a + b/AI): rising and saturating, roughly right but with one shape per class.

### 2.3 NUC op graph vs the model's own Pi profile

| | classification (30 model/size pairs) | YOLO (22 pairs) |
|---|---|---|
| ops in the NUC graph only | 0 | 0 |
| ops in the Pi profile only (rows) | 15 (input preprocessing: lift_fresh, detach_, to, permute, contiguous, div, sub, unsqueeze, ...; softmax/topk) | 94-106 (preprocessing + detection post-processing: index, amax, argsort, select, slice, clamp_, item, ...) |
| flops NUC / Pi | 1.000 | 1.000 |
| bytes NUC / Pi | 0.89-0.996 | 0.87-0.98 |
| calls NUC / Pi | 0.77-0.99 | 0.50-0.74 |
| shared ops whose calls differ | none | one op, by one call |

Same ops with identical features per class for everything the NUC graph contains; the Pi additionally runs the task's
pre/post-processing (the timed `task.run_one`), which `tools/op_graph.py` does not profile. Those Pi-only ops take
0.8 % of the latency in the median (max 3.5 %, mbv3_320), plus their share of the unattributed `dispatch` time: the
YOLO profiles have 232 extra calls (yolov8n_320: 430 calls on the Pi vs 233 in the NUC graph, dispatch 13 % of its
latency), so a NUC-graph prediction misses roughly 1-9 % of a YOLO latency (most for the small YOLOs at 320/480).
Swapping the held-out model's own Pi graph in for its NUC graph does NOT reduce the LOMO error (88 profiles: MdAPE 21.8 %
with the Pi graph vs 19.9 % with the NUC graph): the graph difference is a small, one-signed error, not the main one.
Its fix belongs in tools/op_graph.py (profile the whole `task.run_one`), outside this task's files.

### 2.4 Verdict

- **Model form too weak (dominant):** clock scaling (all terms 1/GHz), scale bias of the unweighted NNLS, and classes
  that mix different cost mechanisms (memory: views vs copies vs featureless cat; pool: window vs global; matmul: the
  featureless einsum); efficiency varies with AI / GEMM K within a class.
- **Held-out graph differs from what the Pi runs (small):** pre/post-processing missing from NUC graphs; one-signed,
  -1 to -9 % on YOLO, about -1 to -3 % on classification models.
- **Too few training models of that kind:** attention (3 ViTs), einsum (maxvit only), the shufflenet-style channel
  shuffle (3 shufflenets), window attention (2 swins). The ViTs are the only models whose LOMO error is much worse than
  in-sample.

## 3. Variants, declared before any of them was run

Each variant is a set of M6OpSum params on top of the baseline; beta is chosen per fold exactly as for the baseline
(`opsum_lomo.pick_beta`, training models' R6 rows at unprofiled thread counts, grid 0.5/0.75/1.0). All are scored by
`opsum-lomo` on the same 96 rows, with M4Physics on the same rows. They form a ladder: V2 builds on V1, V3 on V2, and
V4, V5, V6 each add one efficiency feature to V3.

| id | params added | what it is | why (diagnosis) |
|---|---|---|---|
| V1 | `weight: "model"` | NNLS rows (ops and dispatch) weighted by 1 / (latency of their profile x sqrt(profiles of their model in the training fold)): relative error, every model the same total weight | 2.1 scale bias; brief item 1 |
| V2 | + `clock_free: true` | every column (flops/(GHz T^beta), bytes/GHz, calls/GHz; dispatch calls/GHz) also enters without the 1/GHz, as a non-negative clock-free twin | 2.1 clock: measured 1500/2400 ratio 1.19-1.34, model 1.6 |
| V3 | + `refine: true` | refined op classes (`opdata.refine_ops`, the same function on Pi and NUC rows): memory -> memory_view (metadata-only: view, permute, transpose, swapaxes, t, select, slice, narrow, unsqueeze, squeeze, expand, expand_as, alias, flatten, unflatten, chunk, split, split_with_sizes, dropout, lift_fresh), memory_cat (cat, stack; their unknown bytes imputed as calls x the frame's mean input bytes per call of its `act` ops, else of all its ops with bytes), memory_copy (the rest: contiguous, reshape, copy, clone, index, pad, roll, fill, zeros, new_zeros, ...); pool -> pool_window (max_pool2d, avg_pool2d) / pool_global (adaptive_*); attention pooled into matmul; a flop-class op with 0 flops and 0 bytes (einsum with a TensorList input) -> <class>_opaque | 2.2 memory, pool, matmul per-call coefficients; attention has 3 models |
| V4 | V3 + `ai_split: 32` | each flop class (conv_dw, conv_1x1, conv_kxk, matmul) split into _lo (flops/bytes < 32 FLOP/byte) and _hi (>= 32), each with its own coefficients | brief item 2; 32 is where the matmul rate saturates and near the middle of the conv AI ranges (2.2) |
| V5 | V3 + `roofline: true` | per flop class one more column, the Pi 5 hardware roofline time max(flops / (16 FLOP/cycle x GHz x T^beta), bytes / 17.07 GB/s) (Cortex-A76: 2 x 128-bit FMA = 16 FP32 FLOP per cycle per core; LPDDR4X-4267 on 32 bits) | brief item 3 |
| V6 | V3 + `out_term: true` | per flop class one more feature, output elements = flops / (2K) with K the GEMM reduction length from the shapes (conv: C_in/groups x kh x kw; linear: in_features; matmul/mm/bmm/addmm: inner dim; MHA: embed dim); it enters as /GHz and, with V2, clock-free | 2.2 rate rises with K: rate = 1/(a + e/K) per class; bytes counts inputs only, never outputs |

Pick rule (declared): among the baseline and V1-V6, the lowest LOMO MdAPE over the 96 rows; MdAPEs equal to 0.1
percentage point are a tie, broken by the lower MaxAPE. The pick becomes opsum-lomo's default M6OpSum params. If no
variant meets the exit, this report says so.

## 4. Results (each variant run once, after section 3 was committed in 184b967)

`cli.py opsum-lomo --profiles .../r6ops_d1 --out OUT.csv --variants-out reports/r7/opsum_variants.csv`: 35 held-out models,
the same 96 configurations for every variant (asserted by `run_variants`), 0 skipped; beta 0.75 in every fold of the picked
variant. M4Physics is scored on the same rows and does not depend on the variant.

| variant | M6 MdAPE | M6 P90 | M6 MaxAPE | worst row | M4 MdAPE | M4 MaxAPE | picked |
|---|---|---|---|---|---|---|---|
| baseline | 17.96 % | 52.46 % | 86.19 % | shufv2x05_224@1500/t4 | 11.11 % | 77.97 % |  |
| V1 | 22.78 % | 38.00 % | 62.28 % | vitb32_224@1500/t4 | 11.11 % | 77.97 % |  |
| V2 | 20.78 % | 31.80 % | 43.71 % | yolo11n_960@2400/t4 | 11.11 % | 77.97 % |  |
| V3 | 19.45 % | 30.96 % | 41.01 % | yolo11n_960@2400/t4 | 11.11 % | 77.97 % |  |
| V4 | 19.86 % | 29.66 % | 41.79 % | yolo11n_960@2400/t4 | 11.11 % | 77.97 % |  |
| V5 | 19.46 % | 30.94 % | 41.01 % | yolo11n_960@2400/t4 | 11.11 % | 77.97 % |  |
| V6 | 12.67 % | 22.81 % | 30.88 % | yolo11m_960@2400/t4 | 11.11 % | 77.97 % | yes |

**Pick: V6** (weight model + clock-free twins + refined classes + output-elements term) by the declared rule: lowest
MdAPE, 12.67 %, no tie (next: V3 19.45 %). It is `opsum_lomo.PICK` and the default of `opsum-lomo`. (Fix round 1: the tie
in `pick_variant` is "within 0.1 point of the minimum MdAPE", not equality after rounding; the pick does not change, V6 leads
by 6.78 points.)

**Exit criterion NOT met.** V6: median 12.67 % (> 7.9 %), worst 30.88 % (> 20 %). Against M4Physics on the same rows:
the median is still worse (12.67 vs 11.11 %), the tail much better (P90 22.8 vs 31.5 %, MaxAPE 30.9 vs 78.0 %); 33 of the
96 rows are within 7.9 % for each of them (13 rows for both), 19 (V6) vs 21 (M4) above 20 %. By family, V6 MdAPE is 7.0 % on the classification
models (M4 10.2 %) and 15.6 % on the YOLO models (M4 12.8 %). Three maxvit rows carry an unseen class (`matmul_opaque`, its
einsum, present in no other model) and are flagged; without them V6 is 12.45 % / 30.88 %.

So, per ruling 24 and the plan's fallback, Phase 2 ends with the op graph used for features and for the tier's op-coverage
check (Task 15); M6OpSum is not a blind-latency candidate, and stays out of AUTO / AUTO_R6.

## 5. Reading the results (post-hoc: none of this picked anything)

In-sample (fit on all 88 profiles, beta by `pick_beta` on all models, each R6 row predicted from its NUC graph):

| variant | in-sample MdAPE | in-sample MaxAPE | median signed error at 1500 / 2000 / 2400 MHz |
|---|---|---|---|
| baseline | 14.64 % | 85.16 % | +36.0 / +9.9 / -0.3 % |
| V1 | 19.97 % | 50.62 % | -3.4 / -17.4 / -23.5 % |
| V2 | 16.32 % | 43.47 % | -14.6 / -16.8 / -16.0 % |
| V3 | 17.03 % | 40.76 % | -16.0 / -15.1 / -17.0 % |
| V4 | 15.18 % | 41.39 % | -14.2 / -13.9 / -15.2 % |
| V5 | 17.02 % | 40.76 % | -16.0 / -15.1 / -17.0 % |
| V6 | 11.31 % | 29.36 % | -11.1 / -10.7 / -11.3 % |

- **V1 (relative weighting)** removes the small-vs-large-model bias and shrinks the tail (MaxAPE 86 -> 62 %), but with every
  term still 1/GHz the relative fit now trades the clocks the other way (in-sample -3 % at 1500, -24 % at 2400 MHz): the
  median gets worse.
- **V2 (clock-free twins)** makes the error flat across clocks (in-sample -15 to -17 % at every clock), as the diagnosis
  predicted; MaxAPE 43.7 %.
- **V3 (refined classes)** helps the classes it targets (swin, shufflenet, the SE models; MaxAPE 41.0 %).
- **V4 (AI split at 32)** buys a little P90 (29.7 %) and costs a little median: one fixed threshold is a blunt cut.
- **V5 (hardware roofline)** is V3 to within 0.01 point: with a ridge of 4-6.4 FLOP/byte (16 FLOP/cycle/core, 17.07 GB/s)
  almost every conv / matmul row sits on the compute side, where the column is collinear with flops/(GHz x T^beta).
- **V6 (output elements)** is the one large gain (MdAPE 19.45 -> 12.67 %, MaxAPE 41.0 -> 30.9 %, in-sample 17.0 -> 11.3 %):
  the time per flop falling with the GEMM reduction length K (section 2.2) is what the a*flops + b*bytes form missed.

What keeps V6 above the exit:

1. **A negative level bias, mostly on YOLO.** In-sample, V6 is -11 % in the median at every clock (all `weight: model`
   variants have a negative bias); LOMO, -12.1 / -13.5 / -12.0 % at 1500 / 2000 / 2400 MHz, and all ten worst rows are
   under-predictions. This alone keeps the median above 7.9 %. Fix round 1 separated its sources (section 5.1): the fit
   itself accounts for most of it, and almost all of that on the YOLO profiles; the NUC graph difference, the training vs
   scoring target offset and fold effects add 1.4-2.2 points each. Hypothesis (not tested here): with every model weighted
   equally, the shared per-class coefficients are set mostly by the 26 classification models and under-fit the 9 YOLO
   models' ops, and least squares on individual ops does not tie the class sums to the profile totals. Next step, in a
   separately declared task: fit on per-(profile, class) sums, or one calibration of the totals per fold.
2. **Large YOLO at 640/960 px.** yolo11m_960 -31 %, yolo11s_960 -28 %, yolo11m_640 -24 to -26 %, yolo11n_960 -26 %: the
   largest activation maps are slower per flop than anything the features describe, on top of the missing pre/post-processing
   (section 2.3, -1 to -9 %; its fix belongs in tools/op_graph.py).
3. **Too few models of a kind.** maxvit (-23 %, its einsum unseen when it is held out, flagged), vitb16 (-18 to -25 %, the
   only ViT at 197 tokens), vitl32 (-15 %).

### 5.1 Where V6's level bias comes from (fix round 1)

`opsum_lomo.bias_decomposition` (V6 params, in-sample: fit on all 88 profiles, beta 0.75 from `pick_beta`, so no fold
effect): per profile its own unprofiled latency `prof_ms` (the training target), the matching R6 table latency `r6_ms` (what
LOMO is scored against; all 88 profiles have one), and the prediction of its configuration from its own Pi graph (`pred_pi`,
pre/post-processing ops included) and from the NUC graph (`pred_nuc`).

Training vs scoring target, prof_ms / r6_ms over the 88 profiles: median 0.985, p10 0.962, p90 0.992 (min 0.934, max
0.995). The timing runs are about 1.5 % faster than the R6 table, as Phase 1 measured (reports/r7/timing_calibration.json:
t_table = 1.0125 x t_timing + 0.93 ms).

Median signed error, step by step:

| | all (88) | classification (50) | YOLO (38) |
|---|---|---|---|
| fit alone: pred_pi vs prof_ms | -7.4 % | -1.6 % | -12.7 % |
| + NUC graph (no pre/post-processing): pred_nuc vs prof_ms | -9.6 % | -3.0 % | -15.7 % |
| + target offset: pred_nuc vs r6_ms (in-sample) | -11.3 % | -6.3 % | -16.6 % |
| (for reference) prof_ms / r6_ms - 1 | -1.5 % | -2.3 % | -1.0 % |
| + fold effect: LOMO V6 vs r6_ms, same 88 rows | -12.7 % | | |

LOMO V6 against the profiles' own latency on those rows: -11.6 %. Medians do not add exactly, but the order is clear:
the fit is the largest part (-7.4 points), and it is concentrated on the YOLO profiles (-12.7 % vs -1.6 %); the NUC graph
difference (about -2 points), the target offset (about -1.5) and fold effects (about -1.4) are each small.

## 6. What changed in the code

- `opdata.py`: `refined_class`, `refine_ops` (refined classes, cat bytes imputation), `gemm_k`, `FLOP_CLASSES`, `VIEWS`,
  `CATS`, `GLOBAL_POOLS`. `op_class`, `op_features` and the loaders are unchanged.
- `mode_a_models.py`, M6OpSum only: the options `weight`, `clock_free`, `refine`, `ai_split`, `roofline`, `out_term` (all off
  by default, so `M6OpSum().fit(frame, "latency_ms", {"beta": b})` is the Task 8b model), `row_weights`, `dispatch_coef_free_`;
  options are attributes set at fit time and read with getattr(..., off) in predict / unseen_classes, so a Task 8b pickle
  predicts as before; an unknown option is a ValueError. GRIDS (beta only) and the AUTO lists are unchanged.
- `opsum_lomo.py`: `VARIANTS` (as declared), `PICK = "V6"` (default of `run`), `pick_beta` and `run` take the variant
  params, `pick_variant` (tie: within 0.1 point of the minimum MdAPE), `run_variants`, `bias_decomposition` (section 5.1).
  M6OpSum.predict prepares each graph once (fix round 1). `cli.py opsum-lomo`: `--variant`, `--variants-out`.
