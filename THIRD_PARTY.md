# Third-party material

This repository contains or is derived from the following public work. Kaggle publishes public notebooks under the
Apache License 2.0, as each notebook page states (read for the base notebook on Dec 15, 2026).

| In this repo | Source | Author | Licence | Our changes |
|---|---|---|---|---|
| `third_party/sanpier/casmi26-lb-0-531-neural-rank-1-swap_v1.ipynb` | Kaggle notebook [CASMI26 LB 0.531 · Neural Rank-1 Swap](https://www.kaggle.com/code/sanpier/casmi26-lb-0-531-neural-rank-1-swap), version 1 | Saner Turhaner (sanpier), built on the notebooks credited in its first cell | Apache-2.0 | cell outputs removed |
| `third_party/ezberch/k1f_v196_cell37.txt` | the late cell of ezberch's public 0.527 "k1f" notebook, version 196 (read on Dec 7, 2026) | ezberch | Apache-2.0 | decoded from the notebook's packed cell; otherwise unchanged |
| `third_party/cosmorin/neon17_e160_12arch_fdb_fusion.py` | Kaggle dataset [CASMI26 Neon 3 Self-Trained Neural Scorers](https://www.kaggle.com/datasets/cosmorin/casmi26-neon-3neural-scorers), dataset version 23626163 | cosmorin | CC0-1.0 | none (SHA-256 `7053a276…a7f`) |
| `notebooks/*.ipynb` | built from the sanpier notebook by `builders/` | sanpier and the upstream authors it credits; our cells and edits | Apache-2.0 | each change is marked `ours (vNNNe…)` in the code and described in the notebook's first cell |

Ideas used without copying code:

- The W3 rank-1 unlock rule is khangtruong's ([khangtruong-ui/enveda-casmi-2026](https://github.com/khangtruong-ui/enveda-casmi-2026),
  no licence). The cell in `builders/make_v174.py` is our own code, written from his description.
- The Iter17 step is cosmorin's (Kaggle discussion 766558). The cell that calls his function is ours; the function
  runs from his dataset, which the notebooks attach as an input.
- `builders/make_v156.py` (k1f) uses three code lines of ezberch's notebook and checks them against the file above.

The notebooks read further public Kaggle datasets and one notebook output as inputs at run time (listed in each
notebook's metadata and on the base notebook's Input tab); none of them is included here. No competition data is
included.
