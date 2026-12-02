# R5: mission energy and battery planning (2026-12-01)

R5 turns the per-image predictor into a **mission** predictor: the energy of an ordered list of phases (idle, model
load, inference bursts, closed-loop serving) with a 90 % band, a board-corrected figure and a battery runtime. The plan,
including why parts of an external plan were changed, is in `docs/review/2026-12-01-r5-plan.md`; the protocol
amendment is in `../../PROTOCOL.md`; the gates are in `docs/battery-ready.md`.

**Verdict: `BATTERY_READY: false`.** The one-shot holdouts pass G1, G3 and G5 and fail G2 (21.0 % against 20 %) and G4
(coverage 6/9). §4 shows that most of the mission error has one identifiable cause, which R6 should fix and confirm on
a new holdout. The numbers below are not fitted to these holdouts.

**What is new**
- **Data.**
  - v5 training cells: 18, all ok. They add shufflenet_v2_x0_5, regnet_x_400mf and mnasnet1_0, plus more clocks for
    shufv2 and vitb32.
  - Lockbox 4: 18 cells.
  - The mission holdout: 9 cells, scripted with `run.py --mission`.
  - Dataset branches `dataset-2026-12-{v5,lockbox4,mission}`.
- **R5 table.** R4 plus lockbox 3 (now training data) plus v5: 98 configurations, 29 base models, 221 cells
  (`mode_a_configs_r5.csv`).
- **Composer** (`mission.py`). A mission's per-image error is shared by all of its images, so the band scales with N.
  Models and idle combine in quadrature. Load phases come from a model of the measured load energy.

Commands:
- `uv run python r5.py {table, mode-a, summary}`
- `uv run python cli.py mission-validate [--source r4|r5]`
- `uv run python lockbox4.py {freeze, score}`
- `uv run python cli.py battery-ready`
- `uv run python cli.py mission-predict profile.json --battery-wh W`

## 1. Lockbox 4, scored once (confirmatory; `lockbox4.md`)

Six never-collected models, frozen at commit 078130f (tag `r5-frozen`, pushed before the first lockbox-4 cell).

| model | family in training? | energy APE | latency APE | power APE | inside 90 % |
|---|---|---|---|---|---|
| shufflenet_v2_x1_5 @ 2000 MHz | yes (shufv2, shufv2x05) | 3.8 % | 0.6 % | 4.4 % | yes |
| regnet_y_800mf @ 1500 | yes (regnetx400) | 4.7 % | 10.0 % | 0.7 % | yes |
| vit_l_32 @ 2400 | yes (vitb16, vitb32) | **21.0 %** low | 29.5 % low | 15.0 % high | no |
| densenet121 @ 2400 | no | 1.8 % | 7.3 % | 1.4 % | yes |
| googlenet @ 2000 | no | 6.2 % | 4.6 % | 6.3 % | yes |
| squeezenet1_1 @ 1500 | no | **32.1 %** low | 28.2 % low | 3.2 % | no |

AUTO energy MdAPE **5.4 %** (lockbox 3 under R4: 6.9 %). Seen families 4.7 %, unseen 6.2 %. 4/6 inside the band.
None of the six was novelty-flagged, including the two misses. Both misses are latency errors:
- **vit_l_32** runs at 938 ms per image against 662 ms predicted.
- **squeezenet1_1** runs at 44.6 ms against 32.0 ms. It is a tiny model, 0.35 GMACs.

## 2. Missions, scored once (confirmatory)

| profile | what it does | measured | predicted (90 % band) | error |
|---|---|---|---|---|
| P1 | yolo11n duty-cycled: 60 s idle, load, 10 × (20 images, 10 s idle), 30 s idle | 1442 J | 1553 J (1381–1789) | +7.7 % |
| P2 | mobilenet_v3_small serving 300 images with 0.5 s gaps | 775 J | 808 J (783–840) | +4.2 %, outside |
| P3 | resnet50 then efficientnet_b0 (load, 50 images each), 60 s idle | 454 J | 473 J (435–525) | +4.2 % |

Mission MdAPE **4.2 %** (G3 ≤ 10 %: pass), MaxAPE 8.0 %, coverage 6/9 (G4 ≥ 80 %: fail). The three repeats of a
profile agree within 1 %, so this is really three independent results, not nine.

By phase kind (`mission_phase_scores.csv`):

| kind | measured | predicted | error |
|---|---|---|---|
| inference (39 phases) | 4413 J | 4456 J | **+1.0 %** |
| idle (39 phases) | 3559 J | 3662 J | +2.9 % |
| load (12 phases) | 44 J | 385 J | **+769 %** |

## 3. Gates (`cli.py battery-ready`)

| gate | criterion | value | |
|---|---|---|---|
| G1 | lockbox-4 energy MdAPE ≤ 8 % | 5.4 % | pass |
| G2 | seen-family MaxAPE ≤ 20 % | 21.0 % (vit_l_32) | **fail** |
| G3 | mission MdAPE ≤ 10 % | 4.2 % | pass |
| G4 | mission coverage ≥ 80 %, half-width ≤ 1.5 × error | 66.7 %, 2.24 | **fail** |
| G5 | unseen-family MdAPE < 25 % or flagged | 6.2 % | pass |

## 4. What went wrong, and what R6 should change (post hoc, exploratory)

1. **Two different load events.**
   - **What the composer modelled.** The load model was fitted on the cells' `load_weights` phase, which is a **cold
     process start**: Python, torch and ultralytics imports plus model construction. That takes about 20 s for YOLO.
   - **What the missions did.** A mission's `load` swaps a model inside an already-running process, in 0.1–0.3 s.
   - **Effect.** Replacing only the predicted load energy with the measured one would take mission MdAPE from 4.2 % to
     **1.7 %**. Replacing the idle energy as well would bring P1 and P3 within 2 % (P2 has no idle phase and stays at +3.0 %).
   - **Fix.** The composer needs two phase kinds, `cold_start` and `swap`. The mission cells now hold the swap
     measurements.
2. **Idle runs cooler than the baselines.** The idle table comes from baselines measured right after sustained
   inference, while a mission's long idle cools down. That gives +2.9 %. The P2 band (±3.5 %) is too narrow to absorb
   that bias.
3. **Per-image tails.**
   - **The models.** Tiny models (squeezenet1_1; shufflenet_v2_x0_5, which is predicted +115 % when held out in S-LOMO)
     and vit_l_32 sit outside the range the ridge interpolates.
   - **The flag.** The novelty flag missed all three.
   - **Consequence.** Adding v5 made S-LOMO worse (§5), because a model smaller than everything else in training is now
     a fold.

## 5. Cross-validation on the final R5 table (exploratory)

S-LOMO, AUTO, 29 base models:

| target | MdAPE | MaxAPE | conformal coverage |
|---|---|---|---|
| energy per image | 5.75 % | 124.7 % (shufv2x05) | 93.9 % |
| latency | 8.35 % | 70.5 % | 92.9 % |
| power | 2.05 % | 15.9 % | 91.8 % |

Board label: energy MdAPE 6.25 %. On the 26-model table before v5 the energy MdAPE was 3.7 %. On the held-out tiny
shufflenet_v2_x0_5, M4Physics is at 8.7 % while AUTO (M1Ridge) is at 115 %. The physics form extrapolates in model
size where the ridge does not, which points R6 at a size-aware selector. Mission replay of the 185 R4 cells with held-out R5
predictions gives MdAPE 5.1 % and 94.6 % coverage; ignoring load and idle gives 28 %. That replay uses cold-start loads
on both sides, so it did not expose problem 1.

## 6. What a battery quote looks like today

`cli.py mission-predict` gives:
- energy on the Monsoon label with the 90 % band;
- board energy = Monsoon × (1 − 7.0 %), on the nov2026 rig;
- battery energy = board ÷ 0.90 DC-DC efficiency (an assumption);
- runtime = 0.80 × capacity ÷ battery energy per mission.

It is not battery-ready (§3). Until R6, a mission that swaps models in a running process is overpredicted by the load
term; a mission that starts the process once is modelled as measured.
