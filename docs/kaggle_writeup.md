**Private 0.386 (public 0.538), #236 of about 7,420 teams, silver.** Thanks to Enveda and Kaggle for the competition,
and to everyone who shared notebooks and datasets: almost all of our pipeline is the community's work. Our part was
three small, guarded re-ranking steps, a reproducible way to build submissions, and the choice of the final two.

## TL;DR

- We started from the public 0.531 notebook ("Neural Rank-1 Swap" by sanpier) and added three steps: **k1lock** (ours),
  **Iter17** (cosmorin's step) and the **W3 rank-1 unlock** (khangtruong's rule, re-implemented). W3 alone added
  **+0.015** on private.
- Most of our public-LB gains did not carry over: 19 submissions on the 0.531 notebook spread over 0.528–0.534 public
  but only 0.364–0.372 private.
- We chose the final pair with a rough simulation of the private board, hedging the high-variance W3 step with a pick
  that does not contain it.
- Code, the submitted notebooks, builders that reproduce them byte for byte, tests, and the public and private scores of
  our last 50 submissions: https://github.com/synthdataofficial44/enveda-casmi26-silver-solution

## Results

| Notebook | Public | Private |
|---|---|---|
| Public 0.531 notebook, code unchanged | 0.531 | 0.364 |
| + k1lock | 0.532 | 0.368 |
| + Iter17 | 0.532 | 0.370 |
| + k1lock + Iter17 | 0.534 | 0.371 |
| + k1lock + W3 | 0.536 | 0.382 |
| **+ k1lock + Iter17 + W3 (final)** | **0.538** | **0.386** |

## The base: the public stack

The 0.531 notebook chains a lot of shared work: candidate generation and LightGBM ranking with an analog channel
(V66AG), a virtual tier, late stages applied only outside the "weak" group (STRAT), and a same-formula fusion of six
scorers. The fusion takes two forward simulators (ICEBERG, GLACIER) and four neural scorers (Mr.Liang's V10, V9,
V7-CrossPhys and V11), z-scores each scorer inside each formula group and combines them with a 1/rank prior, with rank 1
locked. sanpier's step on top swaps rank 1 on lists the simulators could not score, when all four neural scorers prefer
a same-formula candidate to the leader.

## Our three steps

**1. k1lock: reorder ranks 2–25 with the leader inside the fusion.** The public fusion removes the leader before it
fuses ranks 2–25. ezberch's public "k1f" step fuses the whole top 25 and lets rank 1 move. k1lock fuses the whole top 25
and then puts rank 1 back, so only ranks 2–25 change. The leader's isomers are now z-scored together with the leader,
so a group that the lock left with two members, which a fusion with weight sum 1 can never reorder, can change order.
It is one line in the late cell. Private +0.004; k1f, which also moves rank 1, read +0.006 and was in hindsight the
better variant.

**2. Iter17: cosmorin's step.** One last cell calls a function from cosmorin's public dataset (CC0). It reorders ranks
2–25 of every list whose library match is below 0.80, combining eight self-trained scorers with the four cached neural
scores (score = −log(1 + place) + 0.31 × fused z). Rank 1 never moves. The calling cell is ours and checks the script's
SHA-256. Private +0.006 on the base, +0.003 on top of k1lock.

**3. W3 rank-1 unlock: khangtruong's rule, our code.** Run the six-scorer fusion once more with the scorer weights
multiplied by 3. If an isomer of the leader (same formula, another InChIKey-14) then comes first, it becomes rank 1 and
the old leader rank 2; nothing else moves. In a two-isomer group the prior's z-scores are ±1, so a flip needs more than
(1 + 1/W)/2 = 2/3 of the weighted scorers. Lists with a library match of 0.825 or more and the STRAT weak group are
skipped. Public +0.004, private **+0.015**: net, roughly eight molecules moving from rank 2 to rank 1.

## Guarded cells, built by code

- Every submission is the public notebook patched by a Python builder: exact-text edits checked by assertions, packed
  cells unpacked and repacked losslessly, Kaggle's source-size limit checked. Rebuilding all 12 notebooks reproduces the
  submitted files byte for byte.
- Kaggle runs a code-competition notebook twice. In the commit run (12 scorable visible molecules) our cells run as dry
  runs with their guards off, so their code meets real lists and any error stops the commit before a submission is
  spent. In the scoring rerun, any error, a missing upstream state or a late start leaves `submission.csv` as the cells
  above wrote it. Each step writes an audit JSON.
- Flow tests run each cell on a stub world: the threshold, the guards and the failure modes.
- All 50 of our last submissions scored without an error.

## What the leaderboard taught us

![Public vs private score of our 48 distinct submissions](https://raw.githubusercontent.com/synthdataofficial44/enveda-casmi26-silver-solution/main/docs/public_vs_private.png)

*Each point is one of our last 50 submissions (Dec 2–14), with two resubmissions of identical output left out. Kaggle
shows scores to 0.001; points are jittered by up to 0.0004, inside that rounding, so that equal scores stay visible.*

- With about 127 public molecules, one molecule moving from rank 3 to rank 2 is worth +0.0013 public, and from rank 2
  to rank 1 +0.0039. Most of our public differences were one or two such moves.
- 19 submissions on the 0.531 notebook (scorer weights ×1.5 and ×0.75, ICEBERG/GLACIER mixes, swap caps, an Iter17
  sweep) spread over 0.528–0.534 public but only 0.364–0.372 private. The sweep of Iter17's `alpha_jn` read 0.529–0.534
  public and 0.371–0.372 private: flat.
- Our earlier climb from 0.513 to 0.526 public went with private falling from about 0.370 to about 0.360 (Spearman
  −0.58 over those 27 submissions).
- One variant we discarded would have helped: letting sanpier's rank-1 swap also fire on lists that ICEBERG and GLACIER
  did score (its "arm b", logged but off in the public notebook) read 0.531 public, no change, but 0.370 private (+0.006).
- A step that changes rank 1 on many lists has a large private spread. W3 paid off; it could as well have cost us.

## Choosing the final two

On Dec 13 about 800 teams were above the first copy of the public 0.532 notebook, most of them, we assumed, small
changes probed on the public set. We modelled the private board with a rough Monte Carlo (assumed effect sizes for our
steps and for that crowd of copies) and compared five pairs of our submissions. **v174e (with W3) + v157e (k1lock only)**
was the best for silver, or within 0.02 of the best, in 14 of 15 scenarios; it hedges W3 with a pick that does not
contain it. Kaggle orders equal private scores by submission time, so among identical outputs we selected the oldest
copy. In the event W3 won on private, so the hedge was not needed.

## Acknowledgements

sanpier (Saner Turhaner) for the 0.531 notebook; jnliang (Mr.Liang) for the six-scorer fusion and the scorer datasets;
omerfarukmerey for STRAT; José Pedro Solano and dennis6886 for V66AG; kozykappa, koushikrudra, jiyuhao1213,
adityaraj0612, ahmedberatozer, ishankarnick, popwenman, dmitriigluzdov, taeyangg4, samartalwar and bgunshui for the
pieces credited in the base notebook; ezberch for k1f; cosmorin for Iter17 and its dataset; khangtruong for the W3 rule.

## Links

- Code, notebooks and scores: https://github.com/synthdataofficial44/enveda-casmi26-silver-solution
- Base notebook: https://www.kaggle.com/code/sanpier/casmi26-lb-0-531-neural-rank-1-swap
- Iter17 dataset: https://www.kaggle.com/datasets/cosmorin/casmi26-neon-3neural-scorers
- W3 rule: https://github.com/khangtruong-ui/enveda-casmi-2026
