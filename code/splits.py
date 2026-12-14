"""Evaluation units shared by every V2 experiment (same seeds as the earlier CQI study).

e1      10x5-fold stratified CV over the 384 internal nodes; rest split 80/20 into train/val.
floor   leave-one-floor-out (11 floors) x 2 repeats.
region  leave-one-region-out (4 k-means regions of the footprint, all floors) x 2 repeats.
Each unit: dict(protocol, rep, fold, seed, tr, va, te).
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.model_selection import StratifiedKFold, train_test_split

import pipeline as P


def units(ctx, protocol, repeats=None):
    internal = np.where(ctx["internal"])[0]
    c3 = P.to_class(ctx["y"][:, 4])
    out = []
    if protocol == "e1":
        for r in (repeats if repeats is not None else range(10)):
            skf = StratifiedKFold(5, shuffle=True, random_state=1000 + r)
            for f, (a, b) in enumerate(skf.split(internal, c3[internal])):
                seed = 1000 + 10 * r + f
                rest, te = internal[a], internal[b]
                tr, va = train_test_split(rest, test_size=0.2, stratify=c3[rest], random_state=seed)
                out.append(dict(protocol="e1", rep=r, fold=f, seed=seed, tr=np.sort(tr), va=np.sort(va), te=np.sort(te)))
        return out
    if protocol in ("floor", "region"):
        if protocol == "floor":
            block = ctx["floor"][internal]
        else:
            xy = np.c_[ctx["xm"][internal], ctx["ym"][internal]]
            block = KMeans(4, n_init=20, random_state=0).fit_predict(xy)
        for r in (repeats if repeats is not None else range(2)):
            for b in np.unique(block):
                seed = 2000 + 100 * r + int(b)
                te = internal[block == b]; rest = internal[block != b]
                tr, va = train_test_split(rest, test_size=0.2, stratify=c3[rest], random_state=seed)
                out.append(dict(protocol=protocol, rep=r, fold=int(b), seed=seed, tr=np.sort(tr), va=np.sort(va),
                                te=np.sort(te)))
        return out
    if protocol == "e6":
        import pandas as pd
        from pathlib import Path
        info = pd.read_csv(Path(__file__).resolve().parents[1] / "cache" / "node_walk_info.csv")
        walk = np.where(ctx["internal"] & (ctx["source"] == "walktest"))[0]
        t = info.t_s.values
        for r in (repeats if repeats is not None else range(3)):
            seg = np.floor((t[walk] + 20.0 * r) / 60.0).astype(int)
            useg = np.unique(seg)
            rng = np.random.default_rng(5000 + r)
            fold_of = dict(zip(useg, rng.permutation(np.arange(len(useg)) % 5)))
            fo = np.array([fold_of[s_] for s_ in seg])
            for f in range(5):
                seed = 5000 + 10 * r + f
                te = walk[fo == f]
                near = walk[np.array([np.min(np.abs(t[w] - t[te])) <= 30.0 for w in walk])]
                rest = np.setdiff1d(internal, np.r_[te, near])
                tr, va = train_test_split(rest, test_size=0.2, stratify=c3[rest], random_state=seed)
                out.append(dict(protocol="e6", rep=r, fold=f, seed=seed, tr=np.sort(tr), va=np.sort(va), te=np.sort(te)))
        return out
    raise ValueError(protocol)
