"""X4: simulated human-in-the-loop densification on E1 units.

For each unit the test fold plays the unmeasured part of the building. In each of R rounds the current
model selects a batch (10% of the test fold) for a follow-up walk; their true labels are revealed and
join the training nodes; label features and the class-balanced head are rebuilt (the unit's encoder is
kept). The coverage map of the test fold combines measured labels and model predictions.

Strategies: random, least_conf (1 - max p), poor_prob (highest P(Poor)), hybrid (alternating poor_prob /
least_conf picks), spread (farthest from any labelled node on the same floor; no model).
Usage: python exp_dens.py --out DIR [--units a-b] [--rounds 5]
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

import pipeline as P
import v2feat as V
from cache_encoders import path as enc_path
from exp_v2 import ens_clf_rows
from splits import units

STRATS = ["random", "least_conf", "poor_prob", "hybrid", "spread"]


def features(ctx, F0, pos, tr, nodes):
    return np.concatenate([F0[nodes], P.spatial_lag(ctx, tr, nodes)], 1)


def predict(ctx, F0, pos, tr, va, nodes, c3, seed):
    Xtr = features(ctx, F0, pos, tr, tr); Xva = features(ctx, F0, pos, tr, va); Xn = features(ctx, F0, pos, tr, nodes)
    return ens_clf_rows(Xtr, c3[tr], Xva, c3[va], Xn, seed, n_seeds=3)


def bacc(t, p):
    return np.mean([np.mean(p[t == k] == k) for k in range(3) if (t == k).any()])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--units", default=None)
    ap.add_argument("--rounds", type=int, default=5)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    d, ctx = P.load()
    pos = np.nan_to_num(V.position_features(ctx), nan=0.0)
    c3 = P.to_class(ctx["y"][:, 4]); fl, xm, ym = ctx["floor"], ctx["xm"], ctx["ym"]
    us = units(ctx, "e1")
    if a.units:
        lo, hi = map(int, a.units.split("-")); us = us[lo:hi + 1]
    done = set()
    if (out / "dens.csv").exists():
        dd = pd.read_csv(out / "dens.csv"); done = set(zip(dd.rep, dd.fold))
    for u in us:
        if (u["rep"], u["fold"]) in done or not enc_path(u).exists():
            continue
        t0 = time.time()
        z = np.load(enc_path(u)); F0 = np.concatenate([z["pc"], ctx["xg"]], 1)
        tr0, va, te, seed = u["tr"], u["va"], u["te"], u["seed"]
        batch = max(1, int(round(0.1 * len(te))))
        rows = []
        p0 = predict(ctx, F0, pos, tr0, va, te, c3, seed)
        for s in STRATS:
            rng = np.random.default_rng(seed)
            tr = tr0.copy(); measured = np.zeros(len(te), bool); p = p0.copy()
            for k in range(a.rounds + 1):
                pred = p.argmax(1)
                mp = np.where(measured, c3[te], pred)
                um = ~measured
                rows.append(dict(rep=u["rep"], fold=u["fold"], strategy=s, round=k, frac=measured.mean(),
                                 map_ba=bacc(c3[te], mp), map_poor_rec=np.mean(mp[c3[te] == 0] == 0),
                                 model_ba_unmeasured=bacc(c3[te][um], pred[um]) if um.sum() > 5 else np.nan))
                if k == a.rounds:
                    break
                cand = np.where(~measured)[0]
                if s == "random":
                    pick = rng.choice(cand, min(batch, len(cand)), replace=False)
                elif s == "least_conf":
                    pick = cand[np.argsort(p[cand].max(1))[:batch]]
                elif s == "poor_prob":
                    pick = cand[np.argsort(-p[cand, 0])[:batch]]
                elif s == "hybrid":
                    a1 = list(cand[np.argsort(-p[cand, 0])]); a2 = list(cand[np.argsort(p[cand].max(1))])
                    pick = []
                    while len(pick) < min(batch, len(cand)):
                        for lst in (a1, a2):
                            while lst and lst[0] in pick:
                                lst.pop(0)
                            if lst and len(pick) < batch:
                                pick.append(lst.pop(0))
                    pick = np.array(pick)
                else:  # spread: farthest from labelled nodes on the same floor
                    lab = np.r_[tr, te[measured]]
                    dist = []
                    for c in cand:
                        n = te[c]; s_ = lab[fl[lab] == fl[n]]
                        dist.append(np.min(np.hypot(xm[s_] - xm[n], ym[s_] - ym[n])) if len(s_) else 1e9)
                    pick = cand[np.argsort(-np.array(dist))[:batch]]
                measured[pick] = True
                tr = np.sort(np.r_[tr0, te[measured]])
                if s != "spread" or True:
                    p_new = predict(ctx, F0, pos, tr, va, te, c3, seed)
                    p = p_new
        pd.DataFrame(rows).to_csv(out / "dens.csv", mode="a", header=not (out / "dens.csv").exists(), index=False)
        print(f"dens r{u['rep']} f{u['fold']}: {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
