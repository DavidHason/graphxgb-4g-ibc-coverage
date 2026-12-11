# Conditional generative data augmentation for Graph-XGB (code and results)

Code, recorded results and figures for the paper *Conditional Generative Data Augmentation for Graph-XGB
Indoor Signal Prediction under Limited Training Supervision* (D. H. Rudd and M. Han, submitted to IEEE
Transactions on Vehicular Technology).

The study asks whether conditional variational autoencoders (cVAEs) can replace part of the labelled indoor
measurements that Graph-XGB needs. It reduces the 268 labelled training nodes of one building to 50%, 25% and
10%, compares a non-augmented baseline with two cVAE variants and with copy-only, decoder-mean and jitter
controls, over ten independently drawn subsets per level.

## Contents

| Path | What it holds |
| --- | --- |
| `REPRODUCE.md` | Step-by-step commands, environment and seeds |
| `analysis/rerun/` | Main design (`run_resampled.py`), control run (`run_controls.py`), statistics (`analyse_rerun.py`, `analyse_revision.py`), table rows |
| `analysis/figures/` | Figure scripts (vector PDF output) |
| `analysis/checks/node_provenance.py` | Traces every graph node to its raw source file |
| `analysis/q1_analysis.py`, `make_table_rows.py` | Analysis of the pilot run |
| `data/experiment_snapshot/` | Recorded pilot results (with `SHA256SUMS`) |
| `outputs/rerun/`, `outputs/rerun_controls/` | Per-replicate metrics, per-node test predictions, generator diagnostics |
| `outputs/analysis/` | All derived statistics used in the paper |
| `manuscript/figures/` | The paper's figures |
| `docs/data_provenance.md` | Measurement setup and node sources |
| `SHA256SUMS` | Checksums of every result file and figure |

## Data

The graph and the raw measurement files are public in
[uts-aiot-ibc-research/graph-xgb](https://github.com/uts-aiot-ibc-research/graph-xgb) (commit `1f2dfba`).
The pilot run used the code in
[25692308/graph-xgb-limited-data-augmentation](https://github.com/25692308/graph-xgb-limited-data-augmentation)
(commit `6ad8916`).

## Citation

Please cite the paper once published. [Citation to be added.]
