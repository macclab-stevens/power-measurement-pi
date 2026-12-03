# Is the error spread caused by limited training data? (EXPLORATORY, training data only)

Status: exploratory. Every number below is a leave-one-model-out (LOMO) score on the 96 R6 training configurations (35 models), the same
rows as `opsum_variants.csv`. No lockbox (1-5) and no mission (P1-P3, Q1-Q3) is used; PICK stays V7d; no frozen artifact and no model default
changed. The analysis is the one declared in `data-sufficiency-brief.md` before any result was seen (T1-T5); the two additions made
afterwards are marked "post-hoc". Reproduce: `cd analytics && OMP_NUM_THREADS=1 .venv/bin/python cli.py data-sufficiency --profiles
~/pi-power-data/r7/timing/r6ops_d1 --jobs 3` (about 20 min; prints every table below). Code: `analytics/data_sufficiency.py`; outputs:
`learning_curve.csv`, `row_support.csv`, `learning_curve.png` (all rows labelled exploratory).

Protocol check: with k = 34 (every other model; nothing to draw) the code reproduces the committed full LOMO exactly: V7d 5.31 % median /
26.30 % max, M4Physics latency 11.11 % / 77.97 %. For k = 9, 17, 26, each held-out model gets k training models drawn from the other 34,
stratified by task (YOLO / classification, in proportion), 10 seeds (0-9), seeded by (seed, k, held-out model); V7d's profiles, beta pick and
per-task scales and M4Physics's R6 rows are all restricted to those k models; the held-out model never enters (spy test). M4Physics
hyperparameters are the frozen manifest ones (latency beta 0.5, power alpha 0.01, energy both).

## Answer in brief

**The spread is mostly not a shortage of training models.** The median-to-tail ratio does not narrow as models are added, the curves are
flat from k = 17-26 on, most of the tail is already there when the models are fitted on the held-out rows themselves, and what remains is
a handful of configurations of a kind the data does not cover (threads 1 / 2, unique architectures) or that the form cannot express.
Measurement noise is far too small to matter. The worst-case (max) statistic is unstable with 35 models, so it should not be read as a
sharp quantity.

## T1 learning curves (H-data)

Mean +- sd over 10 seeds (k = 34 is the single deterministic run). "top-5" = mean of the 5 largest APEs.

| model | k | median | p90 | max | top-5 mean |
|---|---|---|---|---|---|
| V7d | 9 | 7.83 % +- 1.55 | 22.74 % +- 3.42 | 415.95 % +- 1037.89 (one seed blows up) | 249.37 % +- 597.97 |
| V7d | 17 | 6.62 % +- 0.86 | 18.37 % +- 1.46 | 43.19 % +- 11.06 | 32.28 % +- 7.43 |
| V7d | 26 | 5.46 % +- 0.33 | 18.19 % +- 1.18 | 39.31 % +- 13.46 | 26.90 % +- 3.72 |
| V7d | 34 | 5.31 % | 17.84 % | 26.30 % | 22.09 % |
| M4Physics latency | 9 | 12.60 % +- 0.89 | 36.72 % +- 4.27 | 105.72 % +- 53.55 | 75.00 % +- 29.07 |
| M4Physics latency | 17 | 12.21 % +- 0.88 | 33.80 % +- 3.91 | 91.01 % +- 31.79 | 64.70 % +- 17.44 |
| M4Physics latency | 26 | 11.43 % +- 0.40 | 30.80 % +- 1.92 | 74.74 % +- 12.19 | 54.45 % +- 6.40 |
| M4Physics latency | 34 | 11.11 % | 31.54 % | 77.97 % | 55.98 % |
| M4Physics power | 9 | 2.42 % +- 0.36 | 8.03 % +- 0.99 | 22.28 % +- 9.65 | 16.00 % +- 5.29 |
| M4Physics power | 17 | 2.09 % +- 0.14 | 7.64 % +- 0.83 | 16.81 % +- 2.26 | 13.28 % +- 1.70 |
| M4Physics power | 26 | 2.10 % +- 0.19 | 6.71 % +- 0.53 | 14.13 % +- 0.98 | 11.41 % +- 0.62 |
| M4Physics power | 34 | 2.14 % | 6.83 % | 14.83 % | 11.67 % |
| M4Physics energy | 9 | 11.48 % +- 1.08 | 34.43 % +- 4.77 | 97.50 % +- 58.69 | 69.00 % +- 33.25 |
| M4Physics energy | 17 | 10.98 % +- 0.84 | 32.04 % +- 4.16 | 79.49 % +- 25.96 | 56.85 % +- 12.80 |
| M4Physics energy | 26 | 10.38 % +- 0.31 | 27.34 % +- 2.75 | 66.53 % +- 8.14 | 49.28 % +- 3.20 |
| M4Physics energy | 34 | 10.67 % | 28.04 % | 68.89 % | 48.88 % |

Reading:
- Evidence for H-data: every error falls from k = 9 to 17 (V7d median 7.83 -> 6.62 %, p90 22.7 -> 18.4 %; M4 latency p90 36.7 -> 33.8 %),
  and the V7d max falls 43 -> 26 % between k = 17 and 34. Too few models does hurt at the bottom of the range, and a V7d seed at k = 9 loses
  a whole task's scale (415 % max).
- Evidence against: from k = 26 to 34 the changes are within one seed sd (V7d median -0.15 pt, p90 -0.35 pt, sd 1.2; M4 latency median -0.3 pt,
  p90 +0.7 pt, max +3.2 pt; M4 power and energy p90 / max move by less than their sd). The p90 / median ratio, which is the spread, does not
  shrink: V7d 2.9, 2.8, 3.3, 3.4 and M4 latency 2.9, 2.8, 2.7, 2.8 at k = 9, 17, 26, 34. Adding models lowers the level, not the spread.
- V7d max: 26.3 % at k = 34 is one row (yolo11s_640@2400/t1) that is 28.3 % in-sample; the k = 26 mean of 39 % has sd 13 pt, so the apparent
  improvement from k = 26 to 34 is within a seed sd.

Fits y(k) = a + b k^-c on the 4 seed means (3 parameters, 1 degree of freedom: read as a description, not as a forecast; the bootstrap interval
covers seed noise only, not the choice of functional form):

| model | stat | plateau a | c | k = 34 | k = 70 (5-95 %) | k = 140 (5-95 %) |
|---|---|---|---|---|---|---|
| V7d | p90 | ill-posed (c hit its bound 3.0); the curve is flat at 17.8-18.4 % from k = 17 | | 17.84 % | not extrapolated | not extrapolated |
| V7d | max | ill-posed (c at its bound); a = 9.3 % is not trustworthy | | 26.30 % | not extrapolated | not extrapolated |
| M4 latency | p90 | 27.7 % (seed CI 0.0-31.1 %) | 0.76 | 31.54 % | 29.6 % (27.8-31.1) | 28.8 % (25.2-31.1) |
| M4 latency | max | 50.2 % (0.0-74.6 %) | 0.60 | 77.97 % | 66.4 % (60.0-75.8) | 60.9 % (48.3-74.7) |
| M4 power | p90 | 0.0 % (0.0-6.4 %), poorly determined | 0.14 | 6.83 % | 6.1 % (5.9-6.5) | 5.5 % (5.3-6.4) |
| M4 power | max | 13.3 % (0.0-14.2 %) | 1.63 | 14.83 % | 13.6 % (12.2-14.3) | 13.4 % (10.6-14.2) |
| M4 energy | p90 | 0.0 % (0.0-26.1 %), poorly determined | 0.18 | 28.04 % | 24.1 % (23.4-26.6) | 21.4 % (20.4-26.2) |
| M4 energy | max | 56.4 % (0.0-66.9 %) | 1.04 | 68.89 % | 61.3 % (53.6-67.3) | 58.8 % (44.0-66.9) |

Even taken at face value, doubling the models (k = 70) would move M4 latency p90 by about 2 points (31.5 -> 29.6 %) and the max by about 11
points (78 -> 66 %, an interval that still includes 76 %); power and energy plateaus are not identified (the lower bound sits at 0).
Doubling again (k = 140) is an extrapolation four times beyond the data. The plateau of the M4 latency tail (p90 about 28 %, max about 50-60 %)
is far above its median (11 %).

## T2 in-sample vs LOMO per row (H-form against generalization)

Fitted on all 35 models and scored on the same 96 rows (rows are R6 training configurations, so in-sample means the row itself was fitted):

| model | in-sample median | p90 | max | LOMO median | p90 | max | rows > 20 % in-sample |
|---|---|---|---|---|---|---|---|
| V7d | 4.61 % | 13.04 % | 28.26 % | 5.31 % | 17.84 % | 26.30 % | 1 |
| M4 latency | 10.10 % | 28.26 % | 45.64 % | 11.11 % | 31.54 % | 77.97 % | 18 |
| M4 power | 1.83 % | 6.06 % | 11.48 % | 2.14 % | 6.83 % | 14.83 % | 0 |
| M4 energy | 9.28 % | 22.85 % | 42.11 % | 10.67 % | 28.04 % | 68.89 % | 13 |

- For: H-form carries most of the tail. The in-sample p90 is 73 % (V7d) and 90 % (M4 latency) of the LOMO p90; the LOMO-minus-in-sample gap
  per row has a p90 of only 2.1 pt (V7d) and 3.5 pt (M4 latency). Of the 25 V7d rows above twice its median, 19 are already at least half as
  large in-sample; of M4's 17, 15. V7d's worst row (yolo11s_640@2400/t1, 26.3 %) is 28.3 % in-sample: the model cannot fit it even when it has
  seen it. Same for effb0_320 (18.6 / 17.9), googlenet_224@2000 (18.3 / 16.3), yolo11m_960 (18.2 / 16.2), shufv2x05_224 (21.3 / 17.2).
  M4's whole power curve: tail 14.8 % out-of-sample vs 11.5 % in-sample.
- Against: the generalization gap is large for a few rows: maxvitt 3 rows (LOMO 19.7-20.5 % vs 0.1-4.1 % in-sample), vitb16 (22.1 / 8.1 %,
  17.9 / 6.9 %), and M4 vitb16 (78 / 43 %, 61 / 30 %, 49 / 20 %). Those are the rows where a model of that kind is missing from the training
  set (H-cov below), not a general shortage.

## T3 support attribution (H-cov)

Spearman rho of the LOMO APE with each support measure over the 96 rows (a measure that helps would give a positive rho for distance and
rarity, a negative one for same-family count):

| measure | V7d | M4 latency |
|---|---|---|
| n_family_train (other models of its family_set) | +0.25 (p = 0.02) | +0.21 (p = 0.04) |
| nn_dist (standardized log macs, log params, imgsz, threads, cpu_mhz) | +0.10 (p = 0.33) | +0.23 (p = 0.02) |
| rare_flops_share (flops in op classes seen in < 3 other models) | undefined (zero for every row) | undefined |
| rare_calls_share (post-hoc: same, by op calls) | +0.28 (p = 0.01), only the 3 maxvit rows are non-zero | -0.00 (p = 0.98) |
| threads != 4 (8 rows: 4 at t1, 4 at t2) | +0.13 (p = 0.19) | +0.15 (p = 0.15) |
| imgsz outside its family's training range | -0.22 (p = 0.03) | -0.05 (p = 0.63) |

- The family count has the wrong sign (rows of the big v4 family are not better predicted than singletons), the nearest-neighbour distance is
  barely related to V7d's error, and the only positive V7d association is the three maxvit rows. Support measures do not explain the spread
  across the board; coverage matters for specific rows.
- Threads: every Pi profile is at threads 4, so beta (the thread exponent) is learned only from R6 rows at other counts. The 8 rows at
  threads 1 / 2 have V7d median 13.3 % (max 26.3 %) against 5.2 % (max 22.1 %) for the 88 threads-4 rows; M4 22.6 % / 40.1 % against 11.0 %. This
  is a coverage gap of a different kind: it is not helped by more threads-4 models, and in-sample is no better (14.8 % median), i.e. it is the
  thread-scaling form plus the absence of profiles at those counts.
- maxvitt has an op class (the `matmul_opaque` einsum) that no other model has: 4.3 % of its calls, 0 flops. The rule (flag at 5 %, fixed before
  the run) labels its rows "H-data"; the cause is a unique architecture (H-cov in substance), and the in-sample error of 0.1-4.1 % shows the
  generalization gap is entirely that missing op class.

10 worst V7d rows (supports = the declared rule `explain_row`: H-form if in-sample >= half the LOMO APE and > 10 %; H-noise if cv >= a quarter
of the APE; H-cov if a support flag fires; else H-data):

| row | V7d LOMO | V7d in-sample | M4 LOMO | M4 in-sample | same-family models | nn dist | rare flops / calls | thr != 4 | imgsz out | lat cv | rule says |
|---|---|---|---|---|---|---|---|---|---|---|---|
| yolo11s_640@2400/t1 | 26.30 % | 28.26 % | 31.87 % | 31.64 % | 12 | 1.38 | 0 / 0 | yes | no | 0.01 % | H-form (and thread coverage) |
| vitb16_224@1500/t4 | 22.10 % | 8.10 % | 77.97 % | 43.43 % | 12 | 0.73 | 0 / 0 | no | no | 0.35 % | H-cov (far from the table) |
| shufv2x05_224@2400/t4 | 21.30 % | 17.20 % | 10.12 % | 5.47 % | 4 | 0.60 | 0 / 0 | no | no | 0.85 % | H-form |
| maxvitt_224@2400/t4 | 20.50 % | 4.11 % | 20.74 % | 20.32 % | 12 | 0.09 | 0 / 4.3 % | no | no | 0.45 % | H-data (unique op class) |
| maxvitt_224@2000/t4 | 20.26 % | 2.67 % | 11.46 % | 10.98 % | 12 | 0.14 | 0 / 4.3 % | no | no | 0.15 % | H-data (unique op class) |
| maxvitt_224@1500/t4 | 19.72 % | 0.11 % | 4.05 % | 4.64 % | 12 | 0.14 | 0 / 4.3 % | no | no | 0.51 % | H-data (unique op class) |
| effb0_320@2400/t4 | 18.58 % | 17.93 % | 17.55 % | 17.13 % | 12 | 0.50 | 0 / 0 | no | no | 0.44 % | H-form |
| googlenet_224@2000/t4 | 18.26 % | 16.31 % | 24.08 % | 22.59 % | 5 | 0.53 | 0 / 0 | no | no | 0.42 % | H-form |
| yolo11m_960@2400/t4 | 18.21 % | 16.17 % | 23.04 % | 22.42 % | 12 | 0.98 | 0 / 0 | no | no | 0.11 % | H-form |
| vitb16_224@2000/t4 | 17.94 % | 6.88 % | 61.36 % | 30.11 % | 12 | 0.73 | 0 / 0 | no | no | 0.07 % | H-cov (far from the table) |

Counts of the rule's label: V7d, over all 96 rows H-data 55, H-cov 16, H-form 14, H-noise 11; over the 13 rows above 15 %: H-form 7, H-data 4
(three are maxvit), H-cov 2. M4 latency over the 11 rows above 30 %: H-form 9, H-cov 1, H-data 1. The M4 latency rows are mostly
H-form: ViTs (vitb16 / vitb32 / vitl32: 5 of the 10 worst), YOLO at threads 1 and convnext_tiny, in-sample 30-46 %. M4's ViT error is
partly also generalization (vitb16 78 % out vs 43 % in), which V7d fixes through its per-op classes (vitb16 22 %, vitb32 1-2 %).

## T4 noise floor (H-noise)

- latency_cv over the 96 rows: median 0.27 %, mean 0.36 %, max 2.58 %; energy_cv: median 0.42 %, mean 0.57 %, max 2.32 %.
- Profile / R6 latency ratio over 88 profiles that have an R6 row: median 0.985, IQR 0.014, range 0.934-0.995, sd of the log ratio 1.3 %
  (YOLO 0.5 %, classification 1.4 %); the two tasks sit at 0.990 and 0.977.
- Against: the noise floor (0.3 % median, 2.6 % worst) is 20-60 times below the 5-26 % V7d errors and 11-78 % M4 errors; no row in the 10 worst
  has a cv above 0.9 %. The systematic part (profile / R6 offset, 1.5 %) is what the task scale already removes. H-noise explains the
  rows with the smallest errors only (the 11 rows labelled H-noise are all small errors).

## T5 metric stability (H-metric)

Bootstrap over models (B = 200; all rows of a drawn model come along), 90 % interval of the k = 34 LOMO statistic; point value in front:

| model | median | p90 | max |
|---|---|---|---|
| V7d | 5.31 % (3.71-6.87) | 17.84 % (11.87-19.72) | 26.30 % (20.50-26.30) |
| M4 latency | 11.11 % (9.18-12.86) | 31.54 % (21.26-41.62) | 77.97 % (41.54-77.97) |
| M4 power | 2.14 % (1.42-2.46) | 6.83 % (4.19-8.87) | 14.83 % (11.67-14.83) |
| M4 energy | 10.67 % (7.87-12.13) | 28.04 % (19.28-38.23) | 68.89 % (34.60-68.89) |

- For H-metric: the max is the sample maximum, so its interval is bounded above by the observed value and its lower end is far down (M4 latency
  41.5-78 %): three of the four worst M4 rows are one model (vitb16 at three clocks: 78, 61, 49 %). The p90 interval is also wide (M4 latency 21-42 %). The median is stable
  (+-1.5 pt V7d, +-1.8 pt M4). A "worst case of 26 % vs 78 %" gap between V7d and M4 is large enough to survive these intervals (V7d max <= 26.3,
  M4 max >= 41.5), but the exact tail numbers cannot be quoted to the point.
- Against: the statistic being noisy does not make the tail go away: the p90 of V7d (11.9-19.7 %) is still 2-4 times its median.

## Verdicts

| explanation | verdict | main evidence |
|---|---|---|
| H-data (too few models) | minor contribution, not the main cause | curves flat from k = 17-26 (V7d p90 18.4 -> 18.2 -> 17.8 %; M4 median 11.4 -> 11.1 %); p90/median ratio constant (2.8-3.4); but k = 9 -> 17 does help, so very small sets do hurt |
| H-cov (coverage gaps) | real but confined to specific rows | maxvitt x3 (unique op class, in-sample 0.1-4.1 % vs LOMO 20 %), vitb16 (22 % vs 8 %), 8 threads 1 / 2 rows (V7d median 13 % vs 5 %); no general relation to support measures (rho +0.10 for distance) |
| H-form (form cannot represent) | main driver of M4's tail, and of most of V7d's p90 | in-sample p90 = 73 % (V7d) / 90 % (M4) of LOMO p90; V7d worst row 28.3 % in-sample; M4 18 rows > 20 % in-sample |
| H-noise | rejected | cv 0.3 % median, 2.6 % max; ratio sd 1.3 % |
| H-metric (statistic unstable) | part of how the tail looks, not of why it exists | max 90 % interval 20.5-26.3 % (V7d), 41.5-78 % (M4); median stable |

**Verdict.** The gap between median and worst case is not mainly caused by too few training models: the tail is already present in-sample, does
not shrink between 26 and 34 models, and is made of a small set of configurations whose kind is missing from training or that the model form
misses; the max statistic additionally exaggerates it because it is a single row out of 96 (a handful of models) and has a very wide bootstrap interval.

## What data would shrink the tail most (sized from T1 / T3)

1. More models alone: little. Extrapolated from the M4 latency fit, k = 70 buys about 2 pt of p90 and about 11 pt of max, with a plateau well above the median;
   from k = 26 to 34 V7d gained 0.35 pt of p90. Not the first thing to spend measurement time on.
2. Targeted configurations, in this order: (a) profiles and R6 rows at threads 1, 2 and 3 for 4-6 models of different sizes: it directly covers the 8 weakest
   structural rows (V7d median 13 % there, thread exponent beta being picked on 8 R6 rows with no profile at that count); (b) per-op profiles of more
   unique-architecture models next to the ones that fail, ViT at several token counts and hybrid attention / conv models (maxvit, swin), so the held-out
   vitb16 (22 %) and maxvit (20 %) rows see a neighbour and the opaque-einsum class is not unique; (c) YOLO at 640 / 960 px on several sizes (yolo11m_960 is 18 %
   LOMO and 16 % in-sample, so this also needs a feature, not only data: the per-op out_term already helps but the form still misses it).
3. More configurations per model (median 2 today): not tested here; the within-model clock axis is already well fitted (V7d in-sample median 4.6 %),
   so configurations at new thread counts and image sizes carry the information, not repeats at other clocks.

## Concerns

- The k < 34 draws leave out different models per fold and use only 10 seeds; V7d at k = 9 has a seed with a 416 % max (a task whose scale
  lost its stratum), which inflates its mean; use the medians or p90 at that k.
- 4 points for a 3-parameter law: plateaus are descriptive and the V7d fits are ill-posed (c at its bound). Extrapolations to k = 70 / 140 carry
  seed noise only; the functional form is a further, unquantified uncertainty.
- k = 34 is the whole data set (35 models); there is no unobserved large-k regime, and every claim about more models is an extrapolation.
- V7d was selected on these same 96 rows over 11 variants (opsum_diagnosis.md section 6.3), so its LOMO numbers carry a selection effect;
  the learning-curve shape is less affected by that than the level.
- The explanation rule `explain_row` and its thresholds (half, 10 %, quarter, 5 %, 75th percentile) were fixed in code before the first run; the
  rare_calls_share column was added after the first run when rare_flops_share came out zero for every row (maxvit's unseen class carries no flops),
  and T2-T5 were recomputed (`--reuse-curve`; the learning curve itself is unchanged). The maxvit rows land at 4.3 % calls, just under the 5 % flag.
- Rows at threads 1 / 2 are 8 of 96 (3 of them in the worst-10 of M4), confounding "threads" with the YOLO models they belong to.
