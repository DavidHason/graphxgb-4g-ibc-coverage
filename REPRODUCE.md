# Reproducing the paper's results

Paper: *Conditional Generative Data Augmentation for Graph-XGB Indoor Signal Prediction under Limited
Training Supervision* (target: IEEE Transactions on Vehicular Technology). Every number, table row and
result figure in the paper is produced by the scripts below from recorded files; none is typed by hand
except the published Graph-XGB metrics copied from Rudd et al. (doi 10.1007/978-981-92-6910-5_2).

## 1. External inputs (pinned)

| Input | Where | Version |
| --- | --- | --- |
| Graph, raw and processed measurement CSVs | `github.com/uts-aiot-ibc-research/graph-xgb`, `apps/backend/models/final/final-clean-graph.pt` and `apps/backend/data/` | commit `1f2dfba` |
| Pilot results of the original experiment | `data/experiment_snapshot/` (copied from `github.com/25692308/graph-xgb-limited-data-augmentation`) | commit `6ad8916`; SHA-256 in `data/experiment_snapshot/SHA256SUMS` |

Measurements: 4G LTE serving-cell indicators (Band 3, 1800 MHz; Band 28, 700 MHz) of the outdoor macro
cells serving one building with no indoor system; 5G was switched off on the handset by design. About half
of the internal nodes and most external nodes come from a second file the graph-xgb repository names a
simulated dataset (see `docs/data_provenance.md`).

## 2. Environment

CPU only. Python 3.13 with torch 2.15, torch_geometric 2.8.1, xgboost 3.4.1, scikit-learn 1.10.0,
numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, matplotlib 3.11.2. Run Python with `-I`.

```bash
git clone https://github.com/uts-aiot-ibc-research/graph-xgb /tmp/gx && git -C /tmp/gx checkout 1f2dfba
GRAPH=/tmp/gx/apps/backend/models/final/final-clean-graph.pt
```

## 3. Steps (from the repository root)

| # | Command | Writes | Time (CPU) |
| --- | --- | --- | --- |
| 1 | `python -I analysis/q1_analysis.py` | pilot statistics in `outputs/analysis/` | < 1 min |
| 2 | `python -I analysis/make_table_rows.py` | pilot table rows (printed) | < 1 min |
| 3 | `python -I analysis/checks/node_provenance.py --repo /tmp/gx` | `outputs/analysis/node_provenance*.csv` | < 1 min |
| 4 | `python -I analysis/rerun/run_resampled.py --graph $GRAPH` | main design: `outputs/rerun/` (metrics, per-node predictions, diagnostics) | about 17 min for 40 units; resumable, `--budget` limits one call |
| 5 | `python -I analysis/rerun/run_controls.py --graph $GRAPH` | control run: `outputs/rerun_controls/` | about 25 min |
| 6 | `python -I analysis/rerun/analyse_rerun.py` | Holm tests, two-level bootstrap, `rerun_table_rows.tex`, `manuscript/figures/fig_rerun.pdf` | a few minutes |
| 7 | `python -I analysis/rerun/analyse_revision.py --graph $GRAPH` | power, contrasts, controls, subsets, references, diagnostics: `outputs/analysis/revision_*.csv` | a few minutes |
| 8 | `python -I analysis/rerun/make_controls_table.py` | `outputs/analysis/revision_controls_table.tex` (rows of Table III) | < 1 min |
| 9 | `python -I analysis/figures/make_revision_figures.py` | `fig_data_baselines.pdf`, `fig_controls.pdf`, `fig_diag_rerun.pdf` | < 1 min |

## 4. Determinism

Seeds: subset, encoder, PCA, cVAE and generation use seed 42 + r for replicate r (r = 0..9); XGBoost uses
five seeds per replicate. Encoder training on a multi-threaded CPU is close to, but not guaranteed to be,
bit-reproducible: the independent control run reproduced the main design's metrics exactly in 39 of 40
replicate units (25%, replicate 0 differed), so every control is compared with the baseline of its own run.

## 5. Checksums

`SHA256SUMS` lists the SHA-256 of every recorded result file, table-row file and figure used
by the final manuscript. Verify with `sha256sum -c SHA256SUMS`.
