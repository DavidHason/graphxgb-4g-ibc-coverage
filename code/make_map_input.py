"""Per-node input of the 3D map (fig3d.py) from the first P1 repeat: predicted CQI class of the proposed head,
whether its Mondrian conformal set at alpha = 0.2 is a singleton and whether it contains Poor, and the label-lag model's predicted RSRP.
Usage: python make_map_input.py > ../figures/node_pred_rep0.csv"""
import sys
import numpy as np
import pandas as pd
import pipeline as P


def qhat(s, alpha):  # same rule as analyze_conformal.py
    n = len(s)
    if n == 0:
        return 1.0
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return 1.0 if k > n else np.sort(s)[k - 1]


ALPHA = 0.2
pred = pd.read_csv(P.RES / "e1/pred.csv"); pred = pred[(pred.model == "clf_bal_ens") & (pred.feat == "FL") & (pred.rep == 0)]
conf = pd.read_csv(P.RES / "e1/conf.csv"); conf = conf[conf.rep == 0]
reg = pd.read_csv(P.RES / "e1/reg.csv"); reg = reg[(reg.model == "xgb_FL") & (reg.target == "RSRP") & (reg.rep == 0)]
rows = []
for fold, g in pred.groupby("fold"):
    c = conf[conf.fold == fold]; Pc = c[["p0", "p1", "p2"]].values; tc = c.true_class.values
    sc = 1 - Pc[np.arange(len(tc)), tc]
    q = np.array([qhat(sc[tc == k], ALPHA) for k in range(3)])
    Pt = g[["p0", "p1", "p2"]].values; S = (1 - Pt) <= q[None, :]
    rows.append(pd.DataFrame(dict(node=g.node.values, cls=Pt.argmax(1), single=(S.sum(1) == 1).astype(int),
                                  poor_in=S[:, 0].astype(int))))
out = pd.concat(rows).merge(reg[["node", "pred"]].rename(columns={"pred": "rsrp"}), on="node").sort_values("node")
out.to_csv(sys.stdout, index=False)
