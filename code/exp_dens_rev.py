"""Densification controls added in the revision (review of draft 1).

Mode "controls" (E1 units, the unit's encoder as in exp_dens.py):
  least_conf / random      as in exp_dens.py, but each round also records the balanced accuracy of the
                           round-0 model on exactly the same still-unmeasured nodes (no retraining), so the
                           retraining gain is separated from the removal of the measured (hardest) nodes;
                           map_ba_fixed is the map when the unmeasured nodes keep their round-0 predictions.
  least_conf_fixed         points chosen by the round-0 probabilities, labels substituted, no retraining.
Mode "sparse": a sparse first walk. Only 30% of the internal nodes (stratified) start labelled; the other
  70% are unmeasured; each round measures 5% of the internal nodes (about 19). Features are [s_i, l_i]
  (no encoder, which would otherwise need retraining on the sparse set); strategies random, least_conf,
  least_conf_fixed. Six rounds take the labelled share from 30% to 60%.
Usage: python exp_dens_rev.py --mode controls|sparse --out DIR
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import pipeline as P
from cache_encoders import path as enc_path
from exp_v2 import ens_clf_rows
from splits import units


def bacc(t, p):
    return np.mean([np.mean(p[t == k] == k) for k in range(3) if (t == k).any()])


def predict(ctx, F, tr, va, nodes, c3, seed):
    f = lambda nn: np.concatenate([F[nn], P.spatial_lag(ctx, tr, nn)], 1)
    return ens_clf_rows(f(tr), c3[tr], f(va), c3[va], f(nodes), seed, n_seeds=3)


def simulate(ctx, F, tr0, va, pool, c3, seed, batch, rounds, strategies, base):
    rows = []
    p0 = predict(ctx, F, tr0, va, pool, c3, seed)
    t = c3[pool]
    for s in strategies:
        rng = np.random.default_rng(seed)
        measured = np.zeros(len(pool), bool); p = p0.copy()
        for k in range(rounds + 1):
            pred, pred0 = p.argmax(1), p0.argmax(1)
            um = ~measured
            mp = np.where(measured, t, pred); mp0 = np.where(measured, t, pred0)
            rows.append(dict(base, strategy=s, round=k, frac=measured.mean(), n_measured=int(measured.sum()),
                             map_ba=bacc(t, mp), map_ba_fixed=bacc(t, mp0),
                             map_poor_rec=np.mean(mp[t == 0] == 0),
                             model_ba_unmeasured=bacc(t[um], pred[um]) if um.sum() > 5 else np.nan,
                             round0_ba_unmeasured=bacc(t[um], pred0[um]) if um.sum() > 5 else np.nan,
                             n_poor_unmeasured=int((t[um] == 0).sum())))
            if k == rounds:
                break
            cand = np.where(um)[0]
            if s == "random":
                pick = rng.choice(cand, min(batch, len(cand)), replace=False)
            elif s == "least_conf":
                pick = cand[np.argsort(p[cand].max(1))[:batch]]
            else:  # least_conf_fixed
                pick = cand[np.argsort(p0[cand].max(1))[:batch]]
            measured[pick] = True
            if s != "least_conf_fixed":
                p = predict(ctx, F, np.sort(np.r_[tr0, pool[measured]]), va, pool, c3, seed)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["controls", "sparse"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fn = out / f"dens_{a.mode}.csv"
    _, ctx = P.load()
    c3 = P.to_class(ctx["y"][:, 4])
    internal = np.where(ctx["internal"])[0]
    done = set()
    if fn.exists():
        dd = pd.read_csv(fn); done = set(zip(dd.rep, dd.fold))
    us = units(ctx, "e1")
    if a.mode == "sparse":
        us = [u for u in us if u["fold"] == 0]  # one unit per repeat (10)
    for u in us:
        if (u["rep"], u["fold"]) in done:
            continue
        t0 = time.time(); seed = u["seed"]; base = dict(rep=u["rep"], fold=u["fold"])
        if a.mode == "controls":
            z = np.load(enc_path(u)); F = np.concatenate([z["pc"], ctx["xg"]], 1)
            batch = max(1, int(round(0.1 * len(u["te"]))))
            rows = simulate(ctx, F, u["tr"], u["va"], u["te"], c3, seed, batch, 5,
                            ["random", "least_conf", "least_conf_fixed"], base)
        else:
            F = ctx["xg"]
            lab, pool = train_test_split(internal, train_size=0.3, stratify=c3[internal], random_state=seed)
            tr, va = train_test_split(lab, test_size=0.2, stratify=c3[lab], random_state=seed)
            batch = int(round(0.05 * len(internal)))
            rows = simulate(ctx, F, np.sort(tr), np.sort(va), np.sort(pool), c3, seed, batch, 6,
                            ["random", "least_conf", "least_conf_fixed"], base)
        pd.DataFrame(rows).to_csv(fn, mode="a", header=not fn.exists(), index=False)
        print(f"{a.mode} r{u['rep']} f{u['fold']}: {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
