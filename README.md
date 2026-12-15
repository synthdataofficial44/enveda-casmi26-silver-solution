# Enveda CASMI 2026: silver medal solution (private 0.386, #236)

Our solution to the Kaggle competition
[Enveda CASMI 2026 – Molecule ID From Mass Spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra):
three small, guarded re-ranking steps on top of the community's public 0.531 notebook, the builders that turn that
notebook into each of our submissions byte for byte, and the public and private scores of our last 50 submissions.

| Notebook | Public | Private |
|---|---|---|
| Public 0.531 notebook ([sanpier](https://www.kaggle.com/code/sanpier/casmi26-lb-0-531-neural-rank-1-swap)), code unchanged | 0.531 | 0.364 |
| + k1lock (ours) | 0.532 | 0.368 |
| + k1lock + Iter17 (cosmorin's step, our calling cell) | 0.534 | 0.371 |
| + k1lock + W3 rank-1 unlock (khangtruong's rule, our code) | 0.536 | 0.382 |
| **+ k1lock + Iter17 + W3 (final pick)** | **0.538** | **0.386** |

Final standing on Dec 15, 2026: **#236 of about 7,420 teams, silver medal zone** (Kaggle marks the private leaderboard
as preliminary until the results are verified). Metric: mean reciprocal rank of the correct 2D structure (first block of
the InChIKey) within 25 ranked candidates per molecule.

## What the notebook does

**The public stack (not ours).** The base is the public 0.531 notebook, which itself stands on a long chain of
community notebooks: candidate generation and ranking with an analog channel and LightGBM weights (V66AG), a virtual
tier, late stages applied by molecule group (STRAT), a six-scorer same-formula fusion of two forward simulators
(ICEBERG, GLACIER) and four neural scorers (Mr.Liang's V10, V9, V7-CrossPhys and V11), and a neural rank-1 swap. See
[Credits](#credits).

**Our three steps**, each a small cell or a one-line change, added with guards:

1. **k1lock** (our variant of ezberch's public "k1f" step). The public fusion locks rank 1 and fuses ranks 2–25
   without the leader. k1lock fuses the whole top 25, the leader included in the per-formula z-scores, and then puts
   rank 1 back. Only ranks 2–25 change. Private +0.004; ezberch's k1f, which also lets rank 1 move, read +0.006.
2. **Iter17** (cosmorin's step; the calling cell is ours). One last cell calls a function from cosmorin's public
   dataset that re-orders ranks 2–25 of every list whose library match is below 0.80, with eight self-trained scorers
   and the four cached neural scores. Rank 1 never moves. Private +0.003 on top of k1lock.
3. **W3 rank-1 unlock** (khangtruong's rule; his repository has no licence, so this cell is our own code from his
   description). The six-scorer fusion runs once more with the scorer weights multiplied by 3. If an isomer of the
   leader (same formula, another InChIKey-14) then comes first, it takes rank 1 and the old leader rank 2; nothing
   else moves. In a two-isomer group a flip needs more than two thirds of the weighted scorers. Lists with a library
   match of 0.825 or more and the STRAT weak group are skipped. Private +0.015, our largest gain by far.

**Guards.** Kaggle runs each notebook twice: a commit run on the visible test file (12 molecules that can be scored)
and the scoring rerun on the hidden test set. In the commit run our cells are dry runs with their guards off, so their
code meets real lists and any error stops the commit before a submission is spent. In the scoring rerun any error, a
missing upstream state or a late start leaves `submission.csv` as the cells above wrote it. Each step writes an audit
JSON. All 50 of our last submissions scored without an error.

## Public gains mostly did not carry over

![Public vs private score of our 48 distinct submissions](docs/public_vs_private.png)

*Each point is one of our last 50 submissions (Dec 2–14), with two resubmissions of identical output left out (48
points). Kaggle shows scores to 0.001; points are jittered by up to 0.0004, inside that rounding, so that equal scores
stay visible. Public = about 31 % of the hidden test molecules, private = about 69 %.*

- The 19 submissions built on the 0.531 notebook without W3 span 0.528–0.534 public but only 0.364–0.372 private.
  Our sweep of Iter17's `alpha_jn` read 0.529–0.534 public and 0.371–0.372 private.
- Over the earlier experiments the public climb from 0.513 to 0.526 went with private falling from about 0.370 to
  about 0.360 (Spearman −0.58 over those 27 submissions).
- With about 127 public molecules, one molecule moving from rank 3 to rank 2 is worth +0.0013 public, and from rank 2
  to rank 1 +0.0039. Most of our public differences were one or two such moves.
- W3 was the exception: +0.004 public, +0.015 private (net, about eight molecules moving from rank 2 to rank 1 on
  about 273).

## How we chose the two final submissions

[`analysis/simulate_final_pairs.py`](analysis/simulate_final_pairs.py) is a rough Monte Carlo of the private board with
assumed effect sizes for our steps and for the copies of public notebooks that crowded the board. W3 changes rank 1 on
many lists, so we gave it a large spread either way. The chosen pair, **v174e (with W3) + v157e (k1lock only, no W3,
no Iter17)**, was the best for silver, or within 0.02 of the best, in 14 of 15 scenarios. It hedges the high-variance step with a
pick that does not contain it. Of identical outputs we selected the oldest copy, because equal private scores are
ordered by submission time. In the event W3 won on private, so the hedge was not needed.

## Repository layout

```
notebooks/    the seven key notebooks exactly as submitted, and SHA256SUMS of all 12 notebooks the builders write
builders/     make_v152 … make_v174: patch the public notebook into each submission (standard library only)
tests/        flow tests of our cells on stub worlds
tools/        rebuild_and_verify.py: rebuild all 12 notebooks, check them byte for byte, run the tests
analysis/     simulate_final_pairs.py (final-pair choice) and plot_public_vs_private.py (the figure)
results/      submissions.csv (public and private score of our last 50 submissions), final_pairs_simulation.csv
third_party/  the three upstream files the builders read (Apache-2.0 / CC0, see THIRD_PARTY.md)
docs/         the figure and our Kaggle writeup
```

## Reproduce

**On Kaggle.** Import `notebooks/casmi26-v174e-nr1-k1lock-it17-u3.ipynb` (File → Import notebook). Its 26 inputs are
recorded in the notebook; if the right-hand panel shows 25, add `cosmorin/casmi26-neon-3neural-scorers`. Choose GPU
T4 x2 and turn the internet off, run it (Save Version → Save & Run All), then submit it as a late submission. The
first cell of each notebook describes it and lists the log lines its commit run should print.

**Rebuild the notebooks.** `python3 tools/rebuild_and_verify.py` rebuilds all 12 notebooks from
`third_party/sanpier/…` in a temporary copy and checks each against `notebooks/SHA256SUMS`: a match means the builders
reproduce the submitted files exactly. It then runs the tests. The builders and two of the tests need only Python 3.8+;
`tests/test_v174.py` also needs pandas, pyarrow and RDKit and is skipped without them. Every change we made is marked
`ours (vNNNe…)` in the code.

**The analysis.** `python3 analysis/simulate_final_pairs.py` reproduces `results/final_pairs_simulation.csv` exactly
(numpy, pandas; about 20 s). `python3 analysis/plot_public_vs_private.py` draws the figure (matplotlib).

## Credits

Almost all of the pipeline is the work of the CASMI 2026 community on Kaggle; our part is the three steps above, the
builders and the choice of final submissions.

- **sanpier** (Saner Turhaner): the 0.531 notebook with the neural rank-1 swap, our base.
- **jnliang** (Mr.Liang): the six-scorer fusion and the V10, V9, V7-CrossPhys, V7-XInst and V11 scorer datasets.
- **omerfarukmerey** (Omer Faruk Merey): the late stages by molecule group (STRAT).
- **José Pedro Solano** and **dennis6886**: the V66AG pipeline, analog channel and LightGBM weights, and its reproduction.
- **kozykappa** (Kydyrbek Kozykorpesh): ICE + GL fusion, the H1N1 / AS355 studies and 12 analog neighbours.
- **koushikrudra** (the analog rank-2 insert), **jiyuhao1213** (`FUSE_KEEP1`), **adityaraj0612** and **ahmedberatozer**
  (the `casmi26-iceberg` and `casmi26-glacier` datasets), **ishankarnick** (virtual tier, weak group), **popwenman**
  (`casmi26-scorer-train-v80`), **dmitriigluzdov**, **taeyangg4**, **samartalwar**, **bgunshui**, and the "From Peaks to
  Structures" notebook.
- **ezberch**: the "k1f" step that k1lock varies.
- **cosmorin**: the Iter17 step and its dataset (CC0), and a public reimplementation of the W3 rule.
- **khangtruong**: the W3 rank-1 unlock rule
  ([khangtruong-ui/enveda-casmi-2026](https://github.com/khangtruong-ui/enveda-casmi-2026)).

Thanks to Enveda and Kaggle for hosting the competition.

## Licence

Apache License 2.0 ([LICENSE](LICENSE)); copyright and attributions in [NOTICE](NOTICE). The notebooks are derived from
public Kaggle notebooks released under Apache 2.0; [THIRD_PARTY.md](THIRD_PARTY.md) lists the upstream files, their
authors and licences, and what we changed. No competition data is included: get it from the competition page under
its own terms.
