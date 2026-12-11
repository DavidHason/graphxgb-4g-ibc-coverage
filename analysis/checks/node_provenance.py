"""Trace every node of the Graph-XGB graph back to the raw file it came from.

A node is matched to a raw row when its five RF labels (RSSI, RSRP, RSRQ, SNR, CQI) and its UL and DL
values agree to one decimal. Raw files are those in uts-aiot-ibc-research/graph-xgb @ 1f2dfba,
apps/backend/data/: the internal walk-test file, the external RF file, and "Simulated Dataset for DM v1.csv",
which the repository's data pipeline (p01-data-pipeline.ipynb) stacks as extra internal (_int) and external
(_ext) rows. It also tabulates the radio system and band of the real walk-test rows.

Usage: python -I analysis/checks/node_provenance.py --repo /path/to/graph-xgb
Output: outputs/analysis/node_provenance.csv (one row per node) and node_provenance_summary.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
RF = ["RSSI", "RSRP", "RSRQ", "SNR", "CQI"]
REN = {"RSRP/RSCP": "RSRP", "RSRQ/ECIO": "RSRQ"}


def keys(df):
    return {tuple(np.round(r, 1)) for r in df[RF + ["UL", "DL"]].to_numpy(float)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    a = ap.parse_args()
    data = Path(a.repo) / "apps" / "backend" / "data"
    g = torch.load(Path(a.repo) / "apps/backend/models/final/final-clean-graph.pt", weights_only=False)
    y = g.scaler_y.inverse_transform(g.y_reg.numpy())
    f = g.scaler_x.inverse_transform(g.x[:, :7].numpy())
    ri = pd.read_csv(data / "1-Internal walktest value - DATASET_01.09.2024.csv").rename(columns=REN)
    rx = pd.read_csv(data / "2-External_RF_Data_Collection_one_side_bldg.csv").rename(columns=REN)
    sim = pd.read_csv(data / "Simulated Dataset for DM v1.csv")
    K = {"walktest": keys(ri), "external_real": keys(rx),
         "sim_int": keys(sim.rename(columns={c + "_int": c for c in RF})),
         "sim_ext": keys(sim.rename(columns={c + "_ext": c for c in RF}))}
    src = []
    for i in range(len(y)):
        k = tuple(np.round(np.r_[y[i], f[i, 3], f[i, 4]], 1))
        hits = [n for n, s in K.items() if k in s]
        src.append("+".join(hits) if hits else "unmatched")
    split = np.where(g.train_mask.numpy(), "train", np.where(g.val_mask.numpy(), "val",
                     np.where(g.test_mask.numpy(), "test", "external")))
    nodes = pd.DataFrame(dict(node=range(len(y)), internal=g.is_internal.numpy().astype(int), split=split,
                              floor=np.rint(f[:, 6]).astype(int), source=src))
    out = ROOT / "outputs" / "analysis"
    nodes.to_csv(out / "node_provenance.csv", index=False)
    summ = nodes.groupby(["split", "source"]).size().unstack(fill_value=0)
    summ.to_csv(out / "node_provenance_summary.csv")
    print(summ)
    print("\nreal walk-test rows by radio system / band:")
    print(ri.groupby(["SYSTEM", "BAND", "NR_STATE"], dropna=False).size())
    print("\nexternal rows by radio system / band:")
    print(rx.groupby(["SYSTEM", "BAND", "NR_STATE"], dropna=False).size())


if __name__ == "__main__":
    main()
