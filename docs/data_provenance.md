# Data provenance

Script: `analysis/checks/node_provenance.py`, run on `uts-aiot-ibc-research/graph-xgb` at commit `1f2dfba`.
Per-node result: `outputs/analysis/node_provenance.csv` (summary: `node_provenance_summary.csv`). Each graph
node was matched to a raw row by its five RF labels plus its UL and DL values (to one decimal).

## Measurements

- The study measures how much coverage outdoor macro cells deliver inside a building with no indoor system.
  5G was switched off on the handset by design, so every logged point is a 4G LTE serving-cell measurement:
  Band 3 (1800 MHz, EARFCN 1725) or Band 28 (700 MHz, EARFCN 9260), with two to four aggregated carriers.
  The logger's 5G NR fields are empty by design.
- The walk tests were logged with TEMS Pocket and cross-checked with a second application (G-MoN Pro).
- The building-core file in the same folder uses the same two LTE channels (Band 28 on levels 6-10, Band 3
  on GF-5); it was not used for the node matching.
- `UL` and `DL` are per-point fields of the measurement log, recorded at indoor nodes too.

## Node sources

The graph (`final-clean-graph.pt`) is built by the repository's `p01-data-pipeline.ipynb`, which stacks the
real internal walk-test file, the real external file and a second paired internal/external file named
`0-Simulated Dataset for DM v1.csv`.

| Split | Walk-test file only | Second file only | Both | Real external file | Unmatched | Total |
|---|---|---|---|---|---|---|
| Train | 112 | 132 | 21 | 0 | 3 | 268 |
| Validation | 26 | 25 | 2 | 0 | 5 | 58 |
| Test | 25 | 29 | 3 | 0 | 1 | 58 |
| External | 0 | 202 | 0 | 27 | 0 | 229 |

All 186 internal nodes that match only the second file are on floor 0; floors 1-10 have no such node. The
paper reports the main effects on all test nodes and on the 25 test nodes from the walk-test file only.
