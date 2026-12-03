# Is the error spread caused by limited training data? (EXPLORATORY, training data only)

Status: exploratory. Every number below is a leave-one-model-out (LOMO) score on the 96 R6 training configurations (35 models), the same
rows as `opsum_variants.csv`. No lockbox (1-5) and no mission (P1-P3, Q1-Q3) is used; PICK stays V7d; no frozen artifact and no model default
changed. The analysis is the one declared in `data-sufficiency-brief.md` before any result was seen (T1-T5); the additions made
afterwards are marked "post-hoc" (the fix-round-1 changes of 2026-12-03 are listed at the end). Reproduce: `cd analytics && OMP_NUM_THREADS=1 .venv/bin/python cli.py data-sufficiency --profiles
~/pi-power-data/r7/timing/r6ops_d1 --jobs 3` (about 20 min; prints every table below). Code: `analytics/data_sufficiency.py`; outputs:
`learning_curve.csv`, `row_support.csv`, `learning_curve.png` (all rows labelled exploratory).

Protocol check: with k = 34 (every other model; nothing to draw) the code reproduces the committed full LOMO exactly: V7d 5.31 % median /
26.30 % max, M4Physics latency 11.11 % / 77.97 %. For k = 9, 17, 26, each held-out model gets k training models drawn from the other 34,
stratified by task (YOLO / classification, in proportion), 10 seeds (0-9), seeded by (seed, k, held-out model); V7d's profiles, beta pick and
per-task scales and M4Physics's R6 rows are all restricted to those k models; the held-out model never enters (spy test). M4Physics
hyperparameters are the frozen manifest ones (latency beta 0.5, power alpha 0.01, energy both).

## Answer in brief

**The spread is not caused by a shortage of training models. V7d's worst case does fall from k = 26 to 34, but that fall is mostly the thread
exponent beta losing its only data, not model count.** "Spread" has two meanings here. The p90 / median ratio is constant in k (V7d 2.9, 2.8,
3.3, 3.4; M4 latency 2.9, 2.8, 2.7, 2.8 at k = 9, 17, 26, 34). The max / median ratio of V7d falls (median over seeds 6.3, 5.9, 5.0 at k = 17, 26, 34;
M4 latency flat at 7.0, 6.6, 7.0), but V7d's max and top-5 fall between k = 26 and 34 almost entirely in the seeds where some fold loses the only
other model with threads != 4 rows (yolo11n and yolo11s): beta then falls back to 1.0 and a threads-1 YOLO row reaches 40-60 %. Seeds at k = 26
without that situation have a mean max of 29.1 % against 26.3 % at k = 34 (T1 table below). V7d's median, p90 and M4's statistics are flat from
k = 26 (V7d p90 from k = 17). Most of the tail is already present when the models are fitted on the held-out rows themselves, and what remains is a
handful of configurations of a kind the data does not cover (threads 1 / 2, unique architectures such as maxvit and vitb16) or that the form cannot
express (M4's ViT / YOLO rows; V7d's worst row at k = 34, yolo11s_640@2400/t1, is 28.3 % in-sample). Measurement noise is far too small to
matter. The worst-case (max) statistic is unstable with 35 models, so it should not be read as a sharp quantity.

## T1 learning curves (H-data)

Mean +- sd over 10 seeds (k = 34 is the single deterministic run). "top-5" = mean of the 5 largest APEs.

| model | k | median | p90 | max | top-5 mean |
|---|---|---|---|---|---|
| V7d | 9 | 7.83 % +- 1.55 | 22.74 % +- 3.42 | 415.95 % +- 1037.89 (two seeds blow up: 3360 % and 321 %) | 249.37 % +- 597.97 |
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

Reading (uncertainty yardstick: the standard error (SE) of the 10-seed mean, sd / sqrt(10), and the number of the 10 seeds at k = 26 that lie above
the deterministic k = 34 value; "one sd" is the spread of single draws and is not the right scale for a mean):
- Evidence for H-data: every error falls from k = 9 to 17 (V7d median 7.83 -> 6.62 %, p90 22.7 -> 18.4 %; M4 latency p90 36.7 -> 33.8 %), the V7d median
  keeps falling to k = 26 (6.62 -> 5.46 %, about 4 SE), and V7d's worst case falls from k = 26 to 34: max (seed median) 39.9, 33.3, 26.3 % and top-5 31.7,
  27.4, 22.1 % at k = 17, 26, 34, with 9 of 10 seeds at k = 26 above the k = 34 value for both (max: seed mean 39.3 %, SE 4.3 pt, 3.1 SE above 26.3;
  top-5: 26.9 %, SE 1.2 pt, 4.1 SE above 22.1). Too few models does hurt at the bottom of the range. The next bullet says what the V7d worst-case fall
  consists of.
- The V7d worst-case fall is mostly the threads / beta confound, not more models. Only yolo11n and yolo11s have rows at threads != 4, and beta is picked
  on those rows; a fold that holds one of them out and has not drawn the other has nothing to pick beta on, beta is 1.0, and the held-out model's
  threads-1 / 2 rows are predicted without a thread exponent (`beta_confounded_seeds`, the same `stratified_subset` draws as the study). V7d
  max / top-5 / p90 / median by seed group (means over seeds):

  | k | seeds with such a fold | max (their seeds) | seeds without | max (their seeds) | top-5 with / without | p90 with / without |
  |---|---|---|---|---|---|---|
  | 9 | 8 of 10 (1, 2, 3, 5-9) | 94 % (321 % in seed 6: yolo12n, no yolo12 in training) | 2 (0, 4) | 1703 % (seed 4: 3360 %, vitb32 with no ViT in training; seed 0: 45.5 %) | 64 / 993 % | 23.3 / 20.4 % |
  | 17 | 8 of 10 (0, 1, 2, 4, 6-9) | 46.1 % | 2 (3, 5) | 31.6 % | 34.3 / 24.1 % | 18.5 / 17.9 % |
  | 26 | 5 of 10 (5-9) | 49.5 % (33.6, 60.2, 40.6, 57.9, 55.0) | 5 (0-4) | 29.1 % (26.6, 32.9, 32.4, 29.2, 24.6) | 30.0 / 23.8 % | 18.6 / 17.8 % |
  | 34 | none (all other models present) | | | 26.3 % | | 17.8 % |

  Without the confound the V7d max is nearly flat from k = 26 (29.1 % against 26.3 %). A re-run of six seeds' folds in the review put the worst
  row in four of them at a threads-1 YOLO row of 40-60 %; vitb16 contributes partly (22-33 % at k = 26 against 22 % at k = 34); maxvit does not move
  (19-22 % against 20 %). So of V7d's worst-case fall, the large part is whether beta can be estimated, a thread-coverage effect, not a model-count
  effect. The confound is shown at k = 26. At k = 17 it rests on only 2 unconfounded seeds (3 and 5; max 31.6 % against 46.1 % for the 8
  confounded ones). At k = 9 the table does not separate it: the blow-ups there are missing-architecture cases (seed 4, vitb32 with no ViT, is in the
  unconfounded group; seed 6's 321 % is yolo12n), so k = 9 is left out of the claim.
- Evidence against H-data: V7d's median is flat from k = 26 (5.46 -> 5.31 %: 1.5 SE, 6 of 10 seeds above) and its p90 from k = 17 (18.37 -> 18.19 ->
  17.84 %: 0.9 SE from k = 26, 6 of 10 above). M4 latency is flat from k = 26 in every statistic: seeds at k = 26 above the k = 34 value 7, 4, 3 and 4 of
  10 for median, p90, max and top-5, and the k = 26 mean minus the k = 34 value is +2.5, -1.2, -0.8, -0.8 SE (median 11.43 -> 11.11 %, p90 30.8 -> 31.5 %,
  max 74.7 -> 78.0 %, top-5 54.5 -> 56.0 %). M4 power and energy are flat in most statistics from k = 26, but a few move by more than that: M4 power max
  14.1 -> 14.8 % (-2.2 SE) and M4 energy median 10.38 -> 10.67 % (-2.9 SE, a rise at k = 34, i.e. no gain), all within 0.7 pt. Adding models lowers
  the level, not the p90 / median ratio.
- V7d max at k = 34: 26.3 % is one row, yolo11s_640@2400/t1, which is 28.3 % in-sample and a threads-1 row: that row is bound by form and thread
  coverage, so further models alone are unlikely to take V7d's max much below it.
- k = 9 blow-ups: two V7d seeds explode, seed 4 (max 3360 %: vitb32 predicted at 8824 ms against 255 ms, no ViT among its 9 training models) and
  seed 6 (321 %: yolo12n predicted at 1426 ms against 339 ms, no yolo12 in training). The task scale is normal in both (1.06, 1.21); the cause is a
  missing architecture, the coverage story (H-cov) showing up at small k. They inflate the k = 9 mean and sd (415.95 % +- 1037.89); use the median or
  p90 at that k. (The first version of this report said one seed and a lost task scale; both were wrong.)

Fits y(k) = a + b k^-c on the 4 seed means (3 parameters, 1 degree of freedom: read as a description, not as a forecast; the bootstrap interval
covers seed noise only, not the choice of functional form). A fit is ill-posed, and not extrapolated, when c sits at its bound or the plateau a
is indistinguishable from 0 (fix round 1: the a = 0 case is now handled like the c case, which removes the two power / energy p90 rows). The
plateau interval is over the refits that succeeded (last column):

| model | stat | plateau a (5-95 %) | c | k = 34 | k = 70 (5-95 %) | k = 140 (5-95 %) | ok refits of 500 |
|---|---|---|---|---|---|---|---|
| V7d | p90 | ill-posed (c at its bound 3.0); the curve is flat at 17.8-18.4 % from k = 17 | | 17.84 % | not extrapolated | not extrapolated | |
| V7d | max | ill-posed (c at its bound); a = 9.3 % is not trustworthy | | 26.30 % | not extrapolated | not extrapolated | |
| M4 latency | p90 | 27.7 % (13.1-31.1 %) | 0.76 | 31.54 % | 29.6 % (28.4-31.2) | 28.8 % (26.4-31.1) | 364 |
| M4 latency | max | 50.2 % (24.3-75.6 %) | 0.60 | 77.97 % | 66.4 % (60.3-75.9) | 60.9 % (52.1-75.7) | 229 |
| M4 power | p90 | ill-posed (a at its lower bound 0) | | 6.83 % | not extrapolated | not extrapolated | |
| M4 power | max | 13.3 % (7.9-14.2 %) | 1.63 | 14.83 % | 13.6 % (12.4-14.3) | 13.4 % (11.1-14.2) | 429 |
| M4 energy | p90 | ill-posed (a at its lower bound 0) | | 28.04 % | not extrapolated | not extrapolated | |
| M4 energy | max | 56.4 % (24.8-67.3 %) | 1.04 | 68.89 % | 61.3 % (55.5-67.5) | 58.8 % (48.7-67.4) | 255 |

Only 229-429 of 500 refits are ok for the fitted rows (403-499 in the first version of this table, before fits with a plateau at 0 were rejected), so
the intervals describe the seed draws that gave a well-posed curve; the dropped refits put the plateau at 0, so the lower ends of the plateau
intervals above (13.1, 24.3, 7.9, 24.8 %) are optimistic (the first version showed 0.0 for all). Taken at face value, doubling the models (k = 70) would move M4 latency p90 by
about 2 points (31.5 -> 29.6 %) and the max by about 11 points (78 -> 66 %, with an interval that still reaches 76 %); the plateau intervals are
wide (M4 latency p90 13-31 %, max 24-76 %), so where the plateau sits relative to the median is not identified. Doubling again (k = 140) is an
extrapolation four times beyond the data.

## T2 in-sample vs LOMO per row (H-form against generalization)

Fitted on all 35 models and scored on the same 96 rows (rows are R6 training configurations). "In-sample" differs by model. M4Physics: the row's own table row is in the fit, and the frozen
regularization is part of what the in-sample error contains (so H-form below means form plus regularization). V7d: the model's own Pi
profiles are in the fit and beta was picked on these R6 rows, but the 8 threads-1 / 2 rows have no profile at all, so nothing but beta has seen them:

| model | in-sample median | p90 | max | LOMO median | p90 | max | rows > 20 % in-sample |
|---|---|---|---|---|---|---|---|
| V7d | 4.61 % | 13.04 % | 28.26 % | 5.31 % | 17.84 % | 26.30 % | 1 |
| M4 latency | 10.10 % | 28.26 % | 45.64 % | 11.11 % | 31.54 % | 77.97 % | 18 |
| M4 power | 1.83 % | 6.06 % | 11.48 % | 2.14 % | 6.83 % | 14.83 % | 0 |
| M4 energy | 9.28 % | 22.85 % | 42.11 % | 10.67 % | 28.04 % | 68.89 % | 13 |

- For: H-form carries most of the tail. The in-sample p90 is 73 % (V7d) and 90 % (M4 latency) of the LOMO p90; the LOMO-minus-in-sample gap
  per row has a p90 of only 2.1 pt (V7d) and 3.5 pt (M4 latency). Of the 25 V7d rows above twice its median, 19 are already at least half as
  large in-sample; of M4's 17, 15. V7d's worst row (yolo11s_640@2400/t1, 26.3 %) is 28.3 % in-sample: the fitted model (this row's R6 value was used
  to pick beta, and the model's own profiles are in the fit) is no closer to it than the held-out one. Same for effb0_320 (18.6 / 17.9), googlenet_224@2000 (18.3 / 16.3), yolo11m_960 (18.2 / 16.2), shufv2x05_224 (21.3 / 17.2).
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
  thread-scaling form plus the absence of profiles at those counts. Confound: only yolo11n and yolo11s have threads != 4 rows and beta is picked
  on those rows only, so it falls back to 1.0 whenever neither is among the k training models (58 % of the folds at k = 9, 20 % at k = 17, 5 % at
  k = 26); the k-dependence of those 8 rows (V7d's worst row among them) measures whether beta can be estimated at all, not model count.
- maxvitt has an op class (the `matmul_opaque` einsum) that no other model has: 4.3 % of its calls, 0 flops. The rule (flag at 5 %, fixed before
  the run) labels its rows "H-data"; the cause is a unique architecture (H-cov in substance), and the in-sample error of 0.1-4.1 % shows a large
  generalization gap, consistent with the missing op class as its cause; no ablation was run to show it is the only one.

10 worst V7d rows (supports = the declared rule `explain_row`: H-form if in-sample >= half the LOMO APE and > 10 %; H-noise if cv >= a quarter
of the APE; H-cov if a support flag fires; "no-gap" if LOMO is within 1 point of in-sample (added in fix round 1); else H-data). Post hoc:
the rare-class flag reads max(rare_flops_share, rare_calls_share) >= 5 %; the calls share was added after the first run, which changed the
rule's input, and it changed no label (the largest calls share is 4.3 %):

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

Counts of the rule's label (fix round 1 split the residual bucket: 30 of the 55 V7d rows first labelled "H-data" had a LOMO error within 1 point of
their in-sample error, so there was no gap to explain; the label was misleading): V7d, over all 96 rows no-gap 30, H-data 25, H-cov 16, H-form 14,
H-noise 11; over the 13 rows above 15 %: H-form 7, H-data 4 (three are maxvit), H-cov 2, i.e. 6 of the 13 are generalization-gap rows (maxvitt x3,
vitb16 x3) and 7 are form-bound. M4 latency over all 96: H-form 47, no-gap 25, H-cov 10, H-data 8, H-noise 6; over the 11 rows above 30 %: H-form 9,
H-cov 1, H-data 1. The M4 latency rows are mostly H-form: ViTs (vitb16 x3, vitb32 x2, vitl32: 6 of the 10 worst), YOLO at threads 1 and
convnext_tiny, in-sample 30-46 %. M4's ViT error is partly also generalization (vitb16 78 % out vs 43 % in), which V7d fixes through its per-op
classes (vitb16 22 %, vitb32 1-2 %).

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

- For H-metric: the max is the sample maximum, so a bootstrap of it can never exceed the observed value (the upper ends equal the point) and its
  lower end is far down (M4 latency 41.5-78 %): three of the four worst M4 rows are one model (vitb16 at three clocks: 78, 61, 49 %). The p90
  interval is also wide (M4 latency 21-42 %). The median is stable (+-1.5 pt V7d, +-1.8 pt M4). The two models' intervals are marginal intervals
  over the same models, not a paired comparison, and no paired bootstrap of (M4 max - V7d max) was run: the statement that V7d's worst case is
  below M4's is read from the point values (26 vs 78 %) and the 90 % lower ends (20.5 vs 41.5 %), and the exact tail numbers cannot be quoted to the point.
- Against: the statistic being noisy does not make the tail go away: the p90 of V7d (11.9-19.7 %) is still 2-4 times its median.

## Verdicts

| explanation | verdict | main evidence |
|---|---|---|
| H-data (too few models) | not the cause of the typical spread or of M4's tail; V7d's worst-case fall is mostly the threads / beta confound | V7d max / top-5 fall 26 -> 34 in 9 of 10 seeds (max 3.1 SE, top-5 4.1 SE), but mostly through the threads / beta confound (seeds at k = 26 without it: max 29.1 % vs 26.3 %); V7d median flat from 26, p90 from 17 (0.9-1.5 SE); M4 latency flat from 26 in all statistics; p90 / median ratio constant (2.7-3.4); max / median ratio shrinks for V7d only (6.3, 5.9, 5.0) |
| H-cov (coverage gaps) | real, confined to specific rows: threads 1 / 2 (shown at k = 26 to be the source of most of V7d's worst-case excess) and maxvit / vitb16 | maxvitt x3 (unique op class, in-sample 0.1-4.1 % vs LOMO 20 %), vitb16 (22 % vs 8 %): 6 of V7d's 13 rows above 15 %; 8 threads 1 / 2 rows (V7d median 13 % vs 5 %); no general relation to support measures (rho +0.10 for distance) |
| H-form (form cannot represent) | main driver of M4's tail and of V7d's worst row; about half of V7d's tail rows | in-sample p90 = 73 % (V7d) / 90 % (M4) of LOMO p90; 7 of V7d's 13 rows above 15 % are form-bound; V7d worst row 28.3 % in-sample; M4 18 rows > 20 % in-sample |
| H-noise | rejected | cv 0.3 % median, 2.6 % max; ratio sd 1.3 % |
| H-metric (statistic unstable) | part of how the tail looks, not of why it exists | max 90 % interval 20.5-26.3 % (V7d), 41.5-78 % (M4); median stable |

**Verdict.** The gap between median and worst case is not caused by too few training models. The typical error is flat in k (V7d median from
k = 26, p90 from 17; M4 from 26), the p90 / median ratio does not change, the tail is already present in-sample, and M4's tail is form-bound.
V7d's worst case does fall from k = 26 to 34, but mostly because folds that keep the only other thread-varied YOLO model can estimate beta
(without the confound the max is 29.1 % at k = 26 against 26.3 % at k = 34); vitb16 contributes a little and maxvit is flat. What is left at
k = 34 is led by a form- and threads-bound row. The max statistic additionally exaggerates the tail because it is one row of 96 with a very wide
bootstrap interval.

## What data would shrink the tail most (sized from T1 / T3)

1. Threads 1, 2 and 3 data first: profiles and R6 rows at those counts for 4-6 models of different sizes (YOLO and classification). It is both the
   cause of V7d's current worst row (yolo11s_640@2400/t1, 26 %, form- and thread-bound) and, at k = 26, the source of most of V7d's worst-case excess over k = 34 (the beta
   fallback), and the 8 threads != 4 rows are the weakest structural rows (V7d median 13 % there against 5 %).
2. More models of the same kinds: little for the typical error and for M4 (k = 70 buys about 2 pt of p90 and about 11 pt of max on the M4 latency fit,
   whose plateau is not identified; V7d p90 gained 0.35 pt from k = 26 to 34). More diverse models, new architectures next to the unusual ones (ViT at
   other token counts so vitb16 22 % and maxvit 20 % see a neighbour and the opaque-einsum class is not unique, hybrid attention / conv models such as
   swin, more YOLO generations), help the specific generalization-gap rows (6 of V7d's 13 rows above 15 %), a smaller effect on the max than the
   threads data. Separately, YOLO at 640 / 960 px: yolo11m_960 is 18 % LOMO and 16 % in-sample, so that tail needs a feature, not only data (the
   per-op out_term already helps but the form still misses it).
3. More configurations per model (median 2 today): not tested here; the within-model clock axis is already well fitted (V7d in-sample median 4.6 %),
   so configurations at new thread counts and image sizes carry the information, not repeats at other clocks.

## Concerns

- The k < 34 draws leave out different models per fold and use only 10 seeds; two V7d seeds at k = 9 explode (3360 % and 321 %) because an
  architecture is missing from the 9 training models (no ViT; no yolo12), which inflates the k = 9 mean and sd; use the median or p90 at that k.
- Threads confound: only yolo11n and yolo11s have threads != 4 rows and beta is picked on those rows, so beta defaults to 1.0 whenever a held-out
  one of them has not drawn the other: 13, 11 and 5 of the 20 yolo11n / yolo11s folds at k = 9, 17, 26 (65, 55, 25 %); counted over all 350 folds
  with no thread-varied model in training at all (T3's measure), 58, 20 and 5 %. That inflates the small-k error of those 8 rows and
  makes their k-dependence a statement about beta estimability, not model count. It accounts for most of V7d's worst-case fall from k = 26 to 34
  (seeds with the confound at k = 26: max 49.5 %; without: 29.1 %; k = 34: 26.3 %), so the answer-in-brief, T1 and the verdict say so.
- 4 points for a 3-parameter law: plateaus are descriptive, the V7d fits are ill-posed (c at its bound) and so are the power and energy p90 fits
  (a at 0); the plateau intervals are over the ok refits only (229-429 of 500). Extrapolations to k = 70 / 140 carry
  seed noise only; the functional form is a further, unquantified uncertainty.
- k = 34 is the whole data set (35 models); there is no unobserved large-k regime, and every claim about more models is an extrapolation.
- V7d was selected on these same 96 rows over 11 variants (opsum_diagnosis.md section 6.3), so its LOMO numbers carry a selection effect;
  the learning-curve shape is less affected by that than the level.
- The explanation rule `explain_row` and its thresholds (half, 10 %, quarter, 5 %, 75th percentile) were fixed in code before the first run (one commit, so
  this cannot be checked from history); the rare_calls_share column was added after the first run when rare_flops_share came out zero for every
  row (maxvit's unseen class carries no flops). That changed the rule's input post hoc (max of the two shares) but no label (the largest calls share
  is 4.3 %, just under the 5 % flag). T2-T5 were recomputed with `--reuse-curve`; the learning curve itself is unchanged.
- Rows at threads 1 / 2 are 8 of 96 (3 of them in the worst-10 of M4), confounding "threads" with the YOLO models they belong to.
- `--reuse-curve` trusts that the learning_curve.csv in the folder came from the same code and inputs; only the k = 34 rows are recomputed and
  checked against the committed numbers.

## Fix rounds (2026-12-03): what changed

Round 2: N1 the V7d worst-case fall from k = 26 to 34 is mostly the threads / beta confound (per-seed table in T1; `beta_confounded_seeds`), answer in brief, verdicts, data section and Concerns made consistent, threads data ranked first; N2 the power / energy SE claim corrected; N6 the plateau lower ends are optimistic; N7 in-sample wording; N8 median flat from 26, p90 from 17; plot docstring.

Round 1:

The T1 reading, answer in brief, verdict and data section were rewritten (V7d's worst case still falls to k = 34; SE and seed counts instead of seed
sd; p90 / median versus max / median); the k = 9 blow-up explanation, the in-sample definition, the T5 argument and the "entirely" claim were
corrected; the M4 ViT count is 6. Recomputed from the saved curve: the "no-gap" label (H-data counts), the power-law fit rule (a at 0 is ill-posed:
M4 power p90 and energy p90 lose their extrapolation; plateau intervals and ok-refit counts changed), and the figure (bars = min-max over seeds).
Unchanged: every learning-curve number, T2, the Spearman table, T4, T5.
