# Data provenance

Data: `uts-aiot-ibc-research/graph-xgb` at commit `1f2dfba`. Per-node result: `data/node_provenance.csv`. Each graph
node was matched to a raw row by its five RF labels plus its UL and DL values (to one decimal).

## Measurements

- The study measures how much coverage outdoor macro cells deliver inside a building with no indoor system.
  5G was switched off on the handset by design, so every logged point is a 4G (LTE) serving-cell measurement:
  Band 3 (1800 MHz, EARFCN 1725) or Band 28 (700 MHz, EARFCN 9260), with two to four aggregated carriers.
  The logger's 5G NR fields are empty by design.
- The walk tests were logged with TEMS Pocket and cross-checked with a second application (G-MoN Pro).
- The building-core file in the same folder uses the same two 4G channels (Band 28 on levels 6-10, Band 3
  on GF-5); it was not used for the node matching.
- `UL` and `DL` are the logger's per-point uplink and downlink throughput fields, recorded at indoor nodes too. They are not radio indicators; `results/sensitivity_uldl/` repeats P1 with them hidden for internal nodes (no change).

## Node sources

The graph (`final-clean-graph.pt`) is built by the repository's `p01-data-pipeline.ipynb`, which stacks the
real internal walk-test file, the real external file and a second paired internal/external file named
`0-Simulated Dataset for DM v1.csv`. This second file is a preprocessed dataset produced in an earlier
edge-computing study on a Raspberry Pi gateway; the paper calls it the edge-computing dataset.

| Split | Walk-test file only | Edge-computing dataset only | Both | Real external file | Unmatched | Total |
|---|---|---|---|---|---|---|
| Train | 112 | 132 | 21 | 0 | 3 | 268 |
| Validation | 26 | 25 | 2 | 0 | 5 | 58 |
| Test | 25 | 29 | 3 | 0 | 1 | 58 |
| External | 0 | 202 | 0 | 27 | 0 | 229 |

The split column is the fixed split of the original Graph-XGB release; Version 2 evaluates with repeated
cross-validation and blocked protocols instead. All 186 internal nodes that match only the edge-computing dataset
are on floor 0; floors 1-10 have no such node. The paper also reports results on the 163 internal nodes measured
only in the walk test.
