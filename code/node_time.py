"""Map walk-test nodes of the graph to their raw walk-test rows (five RF labels + UL/DL to one decimal, as in
node_provenance.py) and attach the logging time (seconds since the first row), serving PCI and CA count."""
from pathlib import Path

import numpy as np
import pandas as pd

import pipeline as P

DATA = Path(P.GRAPH).parents[2] / "data"
REN = {"RSRP/RSCP": "RSRP", "RSRQ/ECIO": "RSRQ"}


def node_walk_info(ctx):
    ri = pd.read_csv(DATA / "1-Internal walktest value - DATASET_01.09.2024.csv").rename(columns=REN)
    t = pd.to_numeric(ri["TIME"], errors="coerce").values * 86400.0
    ri["t_s"] = t - np.nanmin(t)
    key = {}
    for i, r in enumerate(np.round(ri[P.RF + ["UL", "DL"]].to_numpy(float), 1)):
        key.setdefault(tuple(r), []).append(i)
    out = pd.DataFrame(dict(node=np.arange(ctx["n"]), t_s=np.nan, pci=np.nan, ca=np.nan, nrows=0))
    for n in np.where(ctx["internal"])[0]:
        k = tuple(np.round(np.r_[ctx["y"][n], ctx["f7"][n, 3], ctx["f7"][n, 4]], 1))
        rows = key.get(k, [])
        if rows:
            out.loc[n, "t_s"] = ri.t_s.values[rows].mean()
            out.loc[n, "pci"] = pd.to_numeric(ri["PCI/PSC/BSIC"], errors="coerce").values[rows[0]]
            out.loc[n, "ca"] = pd.to_numeric(ri["CA"], errors="coerce").values[rows[0]]
            out.loc[n, "nrows"] = len(rows)
    return out


if __name__ == "__main__":
    d, ctx = P.load()
    o = node_walk_info(ctx)
    o.to_csv(Path(__file__).resolve().parents[1] / "cache" / "node_walk_info.csv", index=False)
    w = o[ctx["source"] == "walktest"]
    print(len(w), w.t_s.notna().sum(), w.t_s.max(), (w.nrows > 1).sum())
