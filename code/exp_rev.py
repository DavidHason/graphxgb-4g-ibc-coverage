"""Revision baselines that need no graph encoder (review of draft 1).

For every evaluation unit of a protocol:
  xgb_S    XGBoost regression on the 14 node inputs s_i alone (no encoder, no label lag)
  xgb_SL   XGBoost regression on [s_i, l_i] (no encoder)
  krig     same-floor ordinary kriging of the 16 nearest training labels, exponential variogram fitted to
           the same-floor walk-test semivariogram (results/ceiling/variogram_fit.csv); n/a on a floor
           without training labels
  krig3d   ordinary kriging over all floors with 3D distance (vertical distance x3, as in the graph)
Class predictions of the kriged CQI (rounded) are written as model "krig_map".

Usage: python exp_rev.py --protocol e1|floor|region|e6 --out DIR
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

import pipeline as P
from splits import units

RF = P.RF
VFIT = Path(__file__).resolve().parents[1] / "results" / "ceiling" / "variogram_fit.csv"
K_NEAR = 16
VSCALE = 3.0


def gamma(h, c0, c1, a):
    """Exponential variogram; distinct points at zero distance (repeat positions) get the nugget, plus a
    small jitter so that co-located points do not make the system singular."""
    return c0 + 1e-3 * (c0 + c1) + c1 * (1 - np.exp(-h / a))


def ok_predict(coords_s, vals, coords_t, par):
    """Ordinary kriging prediction at one target from source points (coordinates in m)."""
    n = len(vals)
    if n == 0:
        return np.nan
    if n == 1:
        return float(vals[0])
    D = np.linalg.norm(coords_s[:, None] - coords_s[None], axis=2)
    A = np.ones((n + 1, n + 1)); A[:n, :n] = gamma(D, *par); np.fill_diagonal(A, 0.0)
    b = np.ones(n + 1); b[:n] = gamma(np.linalg.norm(coords_s - coords_t, axis=1), *par)
    try:
        w = np.linalg.solve(A, b)[:n]
    except np.linalg.LinAlgError:
        w = np.linalg.lstsq(A, b, rcond=None)[0][:n]
    return float(w @ vals)


def kriging(ctx, src, nodes, pars, three_d=False):
    y, fl, xm, ym, alt = ctx["y"], ctx["floor"], ctx["xm"], ctx["ym"], ctx["alt"]
    out = np.full((len(nodes), 5), np.nan)
    for i, n in enumerate(nodes):
        pool = src[src != n]
        if three_d:
            c = np.c_[xm[pool], ym[pool], VSCALE * (alt[pool] - alt[n])]
            ct = np.array([xm[n], ym[n], 0.0])
        else:
            pool = pool[fl[pool] == fl[n]]
            if len(pool) == 0:
                continue
            c = np.c_[xm[pool], ym[pool]]
            ct = np.array([xm[n], ym[n]])
        o = np.argsort(np.linalg.norm(c - ct, axis=1))[:K_NEAR]
        for t_i, t in enumerate(RF):
            out[i, t_i] = ok_predict(c[o], y[pool[o], t_i], ct, pars[t])
    return out


def run(ctx, u, pars):
    y = ctx["y"]; c3 = P.to_class(y[:, 4])
    tr, va, te, seed = u["tr"], u["va"], u["te"], u["seed"]
    n = ctx["n"]; idx = np.r_[tr, va, te]
    lagb = np.zeros((n, 10), np.float32); lagb[idx] = P.spatial_lag(ctx, tr, idx)
    S = ctx["xg"]; SL = np.concatenate([S, lagb], 1)
    reg, pred = [], []
    base = dict(protocol=u["protocol"], rep=u["rep"], fold=u["fold"])

    def addreg(model, t, vals):
        for i, nn in enumerate(te):
            reg.append(dict(base, model=model, target=t, node=int(nn), true=float(y[nn, RF.index(t)]),
                            pred=float(vals[i])))

    for fs, X in [("S", S), ("SL", SL)]:
        for t_i, t in enumerate(RF):
            m = P._xgb_reg(t, seed)
            m.fit(X[tr], y[tr, t_i], eval_set=[(X[va], y[va, t_i])], verbose=False)
            addreg(f"xgb_{fs}", t, m.predict(X[te]))
    for nm, three in [("krig", False), ("krig3d", True)]:
        k = kriging(ctx, tr, te, pars, three)
        for t_i, t in enumerate(RF):
            addreg(nm, t, k[:, t_i])
        if nm == "krig":
            ok = ~np.isnan(k[:, 4])
            for i, nn in enumerate(te):
                if ok[i]:
                    pred.append(dict(base, model="krig_map", feat="-", node=int(nn), cqi=float(y[nn, 4]),
                                     true_class=int(c3[nn]),
                                     pred_class=int(P.to_class(np.clip(np.round(k[i:i + 1, 4]), 0, 15))[0]),
                                     pred_exact=float(k[i, 4])))
    return reg, pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    _, ctx = P.load()
    vf = pd.read_csv(VFIT).set_index("indicator")
    pars = {t: (vf.loc[t, "nugget"], vf.loc[t, "partial_sill"], vf.loc[t, "range_m"]) for t in RF}
    done = set()
    if (out / "done_rev.csv").exists():
        dd = pd.read_csv(out / "done_rev.csv"); done = set(zip(dd.rep, dd.fold))
    for u in units(ctx, a.protocol):
        if (u["rep"], u["fold"]) in done:
            continue
        t0 = time.time()
        reg, pred = run(ctx, u, pars)
        for nm, rr in [("reg_rev", reg), ("pred_rev", pred)]:
            if rr:
                pd.DataFrame(rr).to_csv(out / f"{nm}.csv", mode="a", header=not (out / f"{nm}.csv").exists(),
                                        index=False)
        pd.DataFrame([dict(rep=u["rep"], fold=u["fold"])]).to_csv(
            out / "done_rev.csv", mode="a", header=not (out / "done_rev.csv").exists(), index=False)
        print(f"{u['protocol']} r{u['rep']} f{u['fold']}: {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
