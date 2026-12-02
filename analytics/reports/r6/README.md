# R6: fixing what R5's holdouts exposed (2026-12-02)

The plan is in `docs/review/2026-12-02-r6-plan.md`, the protocol amendment in `../../PROTOCOL.md`, and the gates in
`docs/battery-ready.md`.

**Verdict: `BATTERY_READY: false`** (G1, G2 and G4 fail). The mission composer, R6's main fix, now predicts whole
missions within **1.4 %** (worst 3.4 %, 9/9 inside the band). The weak link is per-image accuracy on architectures
never measured. On lockbox 5 the predictor of record missed G1 and G2. Pooled over the 18 never-seen models of
lockboxes 3–5, no candidate is consistently best (§4).

**What changed.**
- **Load phases.** Model loads are split into `cold_start`, a process start (R5's model), and `swap`, a model reloaded
  inside a running process. Swap is fitted on in-process loads from the spent R5 missions and six new v6 training
  missions, which swap 12 models at 1500 / 2000 / 2400 MHz.
- **First-use ruling.** A swap that is the first use of its framework also imports that framework, so it is not swap
  training data.
- **Idle.** Idle follows a fitted decay below the post-inference baseline, about −2.7 %.
- **Predictor of record.** `AUTO_R6` is AUTO with a size-extrapolation guard: M4Physics outside the training MACs range.
- **Training data.** Lockbox 4 joined training: 104 configurations, 35 models, 239 cells.

Frozen at 13f21f4 (tag `r6-frozen`, pushed before any holdout cell); then 27 cells, all ok; then one score.

## 1. Mission holdout 2 (confirmatory; `lockbox5.md`)

| profile | what it does | clock | measured | predicted (90 % band) | error |
|---|---|---|---|---|---|
| Q1 | two YOLO detectors duty-cycled, swap between them, 120 s idle | 2400 | 2366 J | 2399 J (2208–2697) | +1.2 to +2.0 % |
| Q2 | two classifiers serving with 1.0 s and 0.3 s gaps | 2400 | 1001 J | 1030 J (993–1086) | +2.7 to +3.4 % |
| Q3 | bursts separated by a 180 s idle | 2000 | 1153 J | 1158 J (1122–1212) | +0.4 to +0.5 % |

MdAPE **1.4 %**, MaxAPE 3.4 %, coverage **9/9** (R5 missions: 4.2 %, 8.0 %, 6/9).

By phase kind, totals over the 9 cells:

| kind | phases | measured | predicted | error |
|---|---|---|---|---|
| idle | 45 | 8934 J | 8966 J | +0.36 % |
| swap | 18 | 74.9 J | 75.7 J | +1.0 % (R5's load: +769 %) |
| inference | 42 | 4539 J | 4721 J | +4.0 % |

Both R5 failure modes are fixed. The remaining mission error is the per-image predictor on in-training models.

G4 still fails, because the band is now too wide for the error: median half-width 4.5 % against a median error of
1.4 %, a ratio of 3.18 (criterion ≤ 1.5). The band is calibrated (9/9), but with three profiles it cannot be made both
sharp and safe. G4's ratio was pre-registered against R5's opposite problem.

## 2. Lockbox 5 (confirmatory)

| model | relation | AUTO_R6 energy | latency | power | M4Physics energy |
|---|---|---|---|---|---|
| yolov8l 640 @ 2000 | larger than any training model (guard on) | **1.8 %** | 3.3 % | 4.9 % | 1.8 % |
| mnasnet0_5 @ 2400 | mnasnet1_0 | 0.8 % | 2.4 % | 1.2 % | 9.9 % |
| squeezenet1_0 @ 2000 | squeezenet1_1 | **35.5 %** low | 38.1 % | 5.3 % | 4.8 % |
| resnext50_32x4d @ 1500 | resnet50 | 2.3 % | 7.4 % | 0.5 % | 1.4 % |
| efficientnet_v2_s @ 2400 | effb0/1/2 | **28.3 %** high | 30.3 % | 2.3 % | 10.1 % |
| swin_v2_t @ 2000 | swint, swins | 16.8 % high | 17.8 % | 5.2 % | 2.5 % |

AUTO_R6: MdAPE **9.5 %**, MaxAPE 35.5 %, 5/6 inside the band. The guard did its job: yolov8l, outside the size range,
took M4Physics and came within 1.8 %, where the ridge alone would have extrapolated.

Inside the range, AUTO's ridge (M1Ridge) erred by 17–36 % on three models, and M4Physics would have scored 3.7 %
median here. Power is right everywhere (≤ 5.3 %): every miss is a latency error.

## 3. Gates (`cli.py battery-ready --round r6`)

| gate | value | |
|---|---|---|
| G1 lockbox energy MdAPE ≤ 8 % | 9.5 % | **fail** |
| G2 seen-family MaxAPE ≤ 20 % | 35.5 % (squeezenet1_0) | **fail** |
| G3 mission MdAPE ≤ 10 % | 1.4 % | pass |
| G4 coverage ≥ 80 % and half-width ≤ 1.5 × error | 100 %, 3.18 | **fail** (band too wide) |
| G5 unseen families | no unseen-family model in lockbox 5 | n/a (R5: 6.2 %) |

## 4. Per-image accuracy on never-seen models, pooled (post hoc, exploratory)

18 blind models from lockboxes 3, 4 and 5, scored with their frozen predictions:

| candidate | median | worst | within 10 % |
|---|---|---|---|
| AUTO (ridge, chosen by inner CV) | 7.4 % | 35.5 % | 56 % |
| M4Physics | 6.4 % | 42.7 % | 72 % |
| ENS (geometric mean of ridge and physics) | 6.3 % | 32.8 % | 67 % |
| M5Pooled | 8.6 % | 40.8 % | 61 % |

Per lockbox, the best candidate changes:

| lockbox | AUTO | M4Physics | ENS |
|---|---|---|---|
| 3 | 6.9 % | 6.4 % | 3.3 % |
| 4 | 5.4 % | 9.3 % | 10.3 % |
| 5 | 17.7 % | 3.7 % | 8.4 % |

The honest statement for an arbitrary new architecture is therefore about a 6–7 % median error, with one model in
three to one in two beyond 10 %, and a worst case of 30–40 % whichever candidate is chosen. Six models per lockbox is
too few to tell the candidates apart.

## 5. Cross-validation on the R6 table (exploratory; S-LOMO, 35 models)

| target | AUTO MdAPE / MaxAPE | AUTO_R6 MdAPE / MaxAPE |
|---|---|---|
| energy per image | 6.66 / 91.8 % | 6.66 / **34.8 %** |
| latency | 7.86 / 68.9 % | 7.86 / **32.7 %** |
| power | 1.85 / 36.2 % | 1.91 / 36.2 % |

Exploratory replay of the spent missions (leave one profile out, inference at its measured energy): whole-mission error
P1 +0.1 %, P2 −0.1 %, P3 −0.4 %, against R5's +7.9 %, +1.1 % and +5.5 %.

## 6. What this means for battery planning

- **A known model.** For a model already measured, at any clock, the composer predicts a whole mission (idle, swaps,
  bursts, serving) within a few percent, with a calibrated band. `cli.py mission-predict` with the R6 bundle does it,
  including board energy and battery runtime.
- **A never-measured architecture.** Expect a 6–7 % median per-image error, and plan for the band. For a battery
  decision, measuring one cell of the new model (about 30 s on the rig) makes it a known model.
- **What a next round would change.**
  - A candidate rule chosen on the pooled 18 blind models: ENS or M4Physics as the default. That needs a fresh lockbox
    to confirm.
  - G4 reworded to allow calibrated bands at small errors, for example by bounding the half-width in absolute
    percent.
