# Graph-XGB for outdoor-to-indoor 4G in-building coverage prediction

Code, per-node results and figures for the paper *Graph-XGB for Outdoor-to-Indoor 4G In-Building Coverage
Prediction* (Version 2, December 2026). The paper predicts five 4G serving-cell indicators (RSSI, RSRP, RSRQ,
SNR, CQI) at unmeasured indoor points of a building served only by outdoor macro cells, measures how much of
each indicator any location-based model can predict, and turns CQI into a quality-class map with conformal
prediction sets and an uncertainty-guided follow-up measurement protocol.

This release replaces the earlier code of this repository (generative cVAE augmentation for Graph-XGB). That
approach showed no robust benefit and is not part of the paper; it remains available in the git history
(commit `4373788`).

## What is here

| Path | Contents |
| --- | --- |
| `code/` | Graph-XGB encoder and heads, label-lag features, CQI class heads, conformal sets, densification simulation, statistics, number and figure generation |
| `data/node_provenance.csv` | Source of every graph node (walk test, edge-computing dataset, exterior file) |
| `cache/node_walk_info.csv` | Logging time, serving PCI and carrier count of the walk-test nodes (used by protocol P4) |
| `results/` | Every per-node prediction and summary: `e1` (P1, 10x5-fold CV), `floor` (P2), `region` (P3), `e6` (P4, walk time blocks), `dens` (densification), `ceiling` (semivariograms, label reliability) |
| `figures/` | Result figures of the paper and the 3D coverage map |
| `docs/data_provenance.md` | How the graph nodes map to the raw measurement files |

## Data

The measurements and the building graph are public in
[`uts-aiot-ibc-research/graph-xgb`](https://github.com/uts-aiot-ibc-research/graph-xgb) at commit `1f2dfba`:
the graph is `apps/backend/models/final/final-clean-graph.pt` (613 nodes: 229 exterior, 384 interior,
11 floors) and the raw files are in `apps/backend/data/`. Clone it to `external/graph-xgb` or point
`GXB_REPO` to a clone.

## Environment

CPU only. Python 3.13 with the versions in `requirements.txt` (torch 2.15, torch_geometric 2.8.1,
xgboost 3.4.1, scikit-learn 1.10). Optional environment variables: `GXB_REPO` (graph-xgb clone),
`GXB_RES` (results folder, default `results/`), `GXB_FIGS` (figures folder), `GXB_THREADS` (CPU threads).

## Reproduce

Run from `code/`. Times are for 4 CPU threads.

| # | Command | Writes | Time |
| --- | --- | --- | --- |
| 1 | `python ceiling.py` | `results/ceiling/`: semivariograms, predictability ceilings, neighbour-pair class agreement | < 1 min |
| 2 | `python node_time.py` | `cache/node_walk_info.csv` | < 1 min |
| 3 | `python cache_encoders.py e1 floor region e6` | `cache/enc_*.npz`: encoder (GATv2) trained per evaluation unit, 10 principal components and multitask outputs (95 units) | ~35 min |
| 4 | `python exp_v2.py --protocol e1 --out ../results/e1` (then `floor`, `region`, `e6`) | `pred.csv` (CQI class heads), `reg.csv` (five-indicator regression), `conf.csv` (conformal calibration) | ~10 s per unit |
| 5 | `python exp_dens.py --out ../results/dens` | `results/dens/dens.csv`: simulated densification, five selection rules, 5 rounds | ~10 s per unit |
| 5b | `python exp_rev.py --protocol e1 --out ../results/e1` (then `floor`, `region`, `e6`) | `reg_rev.csv`, `pred_rev.csv`: encoder-free XGBoost on `[s]` and `[s, label lag]`, ordinary kriging (same floor and 3D) | ~1 s per unit |
| 5c | `python exp_dens_rev.py --mode controls --out ../results/dens` and `--mode sparse` | `dens_controls.csv` (no-retraining baseline, retrained vs round-0 model on the same nodes), `dens_sparse.csv` (sparse first walk) | ~5 s per unit |
| 5d | `GXB_MASK_ULDL=1 GXB_CACHE=<dir> python cache_encoders.py e1`, then `GXB_MASK_ULDL=1 GXB_CACHE=<dir> python exp_v2.py --protocol e1 --units 0-14 --out ../results/sensitivity_uldl` and `GXB_MASK_ULDL=1 python exp_rev.py --protocol e1 --out ../results/sensitivity_uldl/e1` | UL/DL hidden for internal nodes (3 repeats) | ~15 min |
| 6 | `python analyze_conformal.py ../results/e1` (and the other protocols) | conformal coverage, risk-coverage, Poor ranking | < 1 min |
| 7 | `python stats_v2.py ../results/e1` | `results/e1/tests.csv`: corrected resampled t-tests, Holm adjustment | < 1 min |
| 8 | `python make_numbers.py OUTDIR` | `numbers.tex` and table bodies used by the manuscript | < 1 min |
| 9 | `python fig_data.py`, `python fig_results.py indicators cqi dens`, `python make_map_input.py > ../figures/node_pred_rep0.csv`, `python fig3d.py ../figures/node_pred_rep0.csv ../figures/fig_3dmap.pdf` | figures | < 2 min |

`explore_heads.py` holds the exploratory head and feature variants that are summarised but not tabulated in
the paper. Seeds are fixed per evaluation unit (P1: `1000 + 10*repeat + fold`). `SHA256SUMS` lists the hashes
of the released results.

## Main results (P1, 10x5-fold cross-validation, 384 interior nodes)

| Indicator | Ceiling (approx. R2) | Graph-XGB + label lag R2 | RMSE |
| --- | --- | --- | --- |
| RSSI | 0.83 | 0.73 | 6.65 dBm |
| RSRP | 0.81 | 0.74 | 6.78 dBm |
| RSRQ | 0.50 | 0.25 | 1.89 dB |
| SNR | 0.35 | 0.09 | 6.15 dB |
| CQI (index) | 0.37 | 0.16 | 2.73 |

On the 163 walk-test-only nodes the label-lag RMSE is 1.34, 1.31, 1.27, 1.10 and 1.13 times the short-distance
error floor of RSSI, RSRP, RSRQ, SNR and CQI. Ordinary kriging and encoder-free XGBoost match Graph-XGB between
measured points; the encoder helps mainly when a whole floor is unmeasured (P2).

CQI quality classes (Poor 0-6, Medium 7-9, Good 10-15): balanced accuracy 0.53 for the class-balanced head
against 0.41 for the published regression head (Holm p = 0.002); Poor recall 0.43 against 0.02. In simulation,
measuring the least confident 37% of the unmeasured points first brings the CQI map (measured plus predicted
points) to a balanced accuracy of 0.75; with 80% of the building already labelled this gain comes from the
choice of points, not from retraining (`dens_controls.csv`). Hiding the UL/DL throughput fields changes nothing.

## Licence and citation

Please cite the paper when using this code. Licence: to be confirmed by the authors.
