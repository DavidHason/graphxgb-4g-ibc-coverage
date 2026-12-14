"""V2 experiments on cached encoders (X0 five indicators, X1 conformal, X2 ordinal / decision rules,
X3 multi-scale + adjacent-floor features with floor dropout).

Usage: python exp_v2.py --protocol e1|floor|region --out DIR [--units a-b]
Writes pred.csv (one row per model x test node, class probabilities), reg.csv (five-indicator regression
predictions) and conf.csv (inner out-of-fold calibration scores for conformal sets).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

import pipeline as P
import v2feat as V
from cache_encoders import path as enc_path
from splits import units

RF = P.RF


def ens_clf(X, c, tr, va, te, seed, n_seeds=5, extra=None, w_extra=0.5):
    """Class-balanced XGBoost averaged over seeds. extra = (X_extra, c_extra) training rows."""
    ps = []
    for s in range(n_seeds):
        if extra is None:
            p, _ = P.head_clf(X[tr], c[tr], X[va], c[va], X[te], 3, seed + 7919 * s, weighted=True)
        else:
            p, _ = P.head_clf(X[tr], c[tr], X[va], c[va], X[te], 3, seed + 7919 * s, weighted=True,
                              Xextra=extra[0], cextra=extra[1], wextra=w_extra)
        ps.append(p)
    return np.mean(ps, 0)


def ens_clf_rows(Xtr, ctr, Xva, cva, Xte, seed, n_seeds=5):
    ps = [P.head_clf(Xtr, ctr, Xva, cva, Xte, 3, seed + 7919 * s, weighted=True)[0] for s in range(n_seeds)]
    return np.mean(ps, 0)


def ordinal_cum(Xtr, ctr, Xva, cva, Xte, seed, n_seeds=3):
    """Frank-Hall cumulative balanced heads, seed-averaged; returns class probabilities and the two
    cumulative probabilities P(C>0), P(C>1) for validation and test rows."""
    cum_va, cum_te = np.zeros((len(Xva), 2)), np.zeros((len(Xte), 2))
    for s in range(n_seeds):
        for k in range(2):
            b_tr, b_va = (ctr > k).astype(int), (cva > k).astype(int)
            X2 = np.vstack([Xva, Xte])
            p, _ = P.head_clf(Xtr, b_tr, Xva, b_va, X2, 2, seed + 7919 * s, weighted=True)
            cum_va[:, k] += p[:len(Xva), 1] / n_seeds
            cum_te[:, k] += p[len(Xva):, 1] / n_seeds
    return cum_va, cum_te


def cum_to_prob(cum):
    cum = np.minimum.accumulate(cum, axis=1)
    Pm = np.c_[1 - cum[:, 0], cum[:, 0] - cum[:, 1], cum[:, 1]]
    Pm = np.clip(Pm, 0, None)
    return Pm / Pm.sum(1, keepdims=True)


def tune_cum_thresholds(cum_va, c_va):
    """Thresholds t0, t1 on P(C>0), P(C>1) maximising balanced accuracy on validation rows."""
    grid = np.linspace(0.2, 0.8, 25)
    best, bt = -1, (0.5, 0.5)
    for t0 in grid:
        for t1 in grid:
            pred = (cum_va[:, 0] > t0).astype(int) + ((cum_va[:, 0] > t0) & (cum_va[:, 1] > t1)).astype(int)
            ba = np.mean([np.mean(pred[c_va == k] == k) for k in range(3) if (c_va == k).any()])
            if ba > best + 1e-9:
                best, bt = ba, (t0, t1)
    return bt


def apply_cum(cum, t):
    return (cum[:, 0] > t[0]).astype(int) + ((cum[:, 0] > t[0]) & (cum[:, 1] > t[1])).astype(int)


def tune_offsets(p_va, c_va):
    """Additive log-probability offsets for classes 0 and 2 that maximise validation balanced accuracy."""
    lp = np.log(np.clip(p_va, 1e-6, 1))
    grid = np.linspace(-1.0, 1.0, 21)
    best, bo = -1, (0.0, 0.0)
    for a in grid:
        for b in grid:
            pred = (lp + np.array([a, 0, b])).argmax(1)
            ba = np.mean([np.mean(pred[c_va == k] == k) for k in range(3) if (c_va == k).any()])
            if ba > best + 1e-9 or (abs(ba - best) < 1e-9 and abs(a) + abs(b) < sum(map(abs, bo))):
                best, bo = ba, (a, b)
    return np.array([bo[0], 0.0, bo[1]])


COST = np.array([[0, 1, 3], [1, 0, 1], [2, 1, 0]], float)  # rows true, cols predicted; missing Poor costs most


def min_cost(p, prior_w):
    """Minimum expected cost on balanced (prior-equalised) probabilities."""
    q = p * prior_w; q = q / q.sum(1, keepdims=True)
    return (q @ COST).argmin(1)


def smoothed_targets(ctx, tr, radius=3.0):
    """Training targets denoised by a weighted class vote of the node and its same-floor training
    neighbours within `radius` m (self weight 1, neighbours 1/(d+1))."""
    c3 = P.to_class(ctx["y"][:, 4]); fl, xm, ym = ctx["floor"], ctx["xm"], ctx["ym"]
    out = c3.copy()
    for n in tr:
        s = tr[(tr != n) & (fl[tr] == fl[n])]
        d = np.hypot(xm[s] - xm[n], ym[s] - ym[n]); m = d <= radius
        h = np.bincount([c3[n]], minlength=3).astype(float)
        if m.any():
            h += np.bincount(c3[s[m]], weights=1.0 / (d[m] + 1.0), minlength=3)
        out[n] = int(np.argmax(h)) if h.max() > h[c3[n]] else c3[n]
    return out


def run(ctx, d_unused, u, pos):
    y = ctx["y"]; cqi = y[:, 4]; c3 = P.to_class(cqi)
    tr, va, te, seed = u["tr"], u["va"], u["te"], u["seed"]
    z = np.load(enc_path(u))
    pc, direct = z["pc"], z["direct"]
    n = ctx["n"]
    F0 = np.concatenate([pc, ctx["xg"]], 1)
    idx = np.r_[tr, va, te]
    lagb = np.zeros((n, 10), np.float32); lagb[idx] = P.spatial_lag(ctx, tr, idx)
    FL = np.concatenate([F0, lagb], 1)
    labf, names = V.all_label_features(ctx, tr, idx)
    LF = np.full((n, labf.shape[1]), np.nan, np.float32); LF[idx] = labf
    FM = np.concatenate([F0, LF, pos], 1)
    # floor dropout copies of training rows
    hide = np.ones(len(tr), bool)
    labh, _ = V.all_label_features(ctx, tr, tr, hide)
    FMh = np.concatenate([F0[tr], labh, pos[tr]], 1)

    rows, regrows = [], []

    def add(model, feat, prob=None, pred=None, exact=None):
        if pred is None:
            pred = prob.argmax(1)
        for i, nn in enumerate(te):
            r = dict(protocol=u["protocol"], rep=u["rep"], fold=u["fold"], model=model, feat=feat, node=int(nn),
                     cqi=float(cqi[nn]), true_class=int(c3[nn]), pred_class=int(pred[i]))
            if prob is not None:
                r.update(p0=float(prob[i, 0]), p1=float(prob[i, 1]), p2=float(prob[i, 2]))
            if exact is not None:
                r["pred_exact"] = float(exact[i])
            rows.append(r)

    # ---------- references
    maj = np.bincount(c3[tr], minlength=3).argmax()
    add("majority", "-", pred=np.full(len(te), maj))
    fl = ctx["floor"]
    fm = np.array([np.bincount(c3[tr][fl[tr] == fl[t]], minlength=3).argmax() if (fl[tr] == fl[t]).any() else maj
                   for t in te])
    add("floor_majority", "-", pred=fm)
    add("idw_map", "lag", pred=P.to_class(np.clip(np.round(lagb[te, 4]), 0, 15)), exact=lagb[te, 4])
    # model-free adjacent-floor predictor: IDW class shares of 8 nearest labels on floors above/below / prior
    ci = names.index("adj_idw_poor")
    sh = LF[te, ci:ci + 3]
    prior = np.bincount(c3[tr], minlength=3) / len(tr)
    ok = ~np.isnan(sh).any(1)
    adjp = np.tile(prior, (len(te), 1)); adjp[ok] = sh[ok]
    add("adjfloor_vote", "lag", prob=(adjp / prior) / (adjp / prior).sum(1, keepdims=True))

    # ---------- X0: five-indicator regression (published head on F0; with base lag FL)
    for fs, X in [("F0", F0), ("FL", FL), ("FM", FM)]:
        for t_i, t in enumerate(RF):
            m = P._xgb_reg(t, seed)
            m.fit(X[tr], y[tr, t_i], eval_set=[(X[va], y[va, t_i])], verbose=False)
            pt = m.predict(X[te])
            for i, nn in enumerate(te):
                regrows.append(dict(protocol=u["protocol"], rep=u["rep"], fold=u["fold"], model=f"xgb_{fs}",
                                    target=t, node=int(nn), true=float(y[nn, t_i]), pred=float(pt[i])))
            if t == "CQI" and fs == "F0":
                add("reg_map", "F0", pred=P.to_class(np.clip(np.round(pt), 0, 15)), exact=pt)
    for t_i, t in enumerate(RF):
        for nm, val in [("idw", lagb[te, t_i]), ("encoder_direct", direct[te, t_i])]:
            for i, nn in enumerate(te):
                regrows.append(dict(protocol=u["protocol"], rep=u["rep"], fold=u["fold"], model=nm, target=t,
                                    node=int(nn), true=float(y[nn, t_i]), pred=float(val[i])))

    # ---------- class heads
    # proposed head: class-balanced XGBoost on FL (F0 + same-floor label lag), averaged over 5 seeds
    X2 = np.vstack([FL[va], FL[te]])
    pe = ens_clf_rows(FL[tr], c3[tr], FL[va], c3[va], X2, seed)
    pe_va, pe_te = pe[:len(va)], pe[len(va):]
    add("clf_bal_ens", "FL", prob=pe_te)
    p, _ = P.head_clf(FL[tr], c3[tr], FL[va], c3[va], FL[te], 3, seed, weighted=True)
    add("clf_bal", "FL", prob=p)
    p, _ = P.head_clf(F0[tr], c3[tr], F0[va], c3[va], F0[te], 3, seed, weighted=True)
    add("clf_bal", "F0", prob=p)
    S = ctx["xg"]; SL = np.concatenate([S, lagb], 1)
    p, _ = P.head_clf(SL[tr], c3[tr], SL[va], c3[va], SL[te], 3, seed, weighted=True)
    add("clf_bal", "SL", prob=p)
    # X3 ablations: richer label features
    p, _ = P.head_clf(FM[tr], c3[tr], FM[va], c3[va], FM[te], 3, seed, weighted=True)
    add("clf_bal", "FM", prob=p)
    pd_ = ens_clf(FM, c3, tr, va, te, seed, extra=(FMh, c3[tr]), w_extra=0.5)
    add("clf_bal_ens_fdrop", "FM", prob=pd_)
    # X2: decision rules and ordinal heads
    off = tune_offsets(pe_va, c3[va])
    add("clf_bal_ens_offset", "FL", prob=pe_te, pred=(np.log(np.clip(pe_te, 1e-6, 1)) + off).argmax(1))
    add("clf_bal_ens_mincost", "FL", prob=pe_te, pred=min_cost(pe_te, np.ones(3)))
    cva, cte = ordinal_cum(FL[tr], c3[tr], FL[va], c3[va], FL[te], seed)
    add("ord_cum", "FL", prob=cum_to_prob(cte))
    t = tune_cum_thresholds(cva, c3[va])
    add("ord_cum_tuned", "FL", prob=cum_to_prob(cte), pred=apply_cum(cte, t))
    pv, pt, _ = P.head_reg(FL[tr], cqi[tr], FL[va], cqi[va], FL[te], seed)
    thr = P.prior_thresholds(pv, c3[tr], 3)
    add("reg_prior", "FL", pred=np.searchsorted(thr, pt), exact=pt)
    cs = smoothed_targets(ctx, tr)
    ps = ens_clf_rows(FL[tr], cs[tr], FL[va], c3[va], FL[te], seed)
    add("clf_bal_ens_smooth", "FL", prob=ps)

    # ---------- X1: calibration scores from inner out-of-fold ensemble probabilities on training rows
    confrows = []
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    oof = np.zeros((len(tr), 3))
    for a, b in skf.split(tr, c3[tr]):
        lag_in = P.spatial_lag(ctx, tr[a], np.r_[tr[a], va, tr[b]])
        Xa = np.c_[F0[tr[a]], lag_in[:len(a)]]
        Xv = np.c_[F0[va], lag_in[len(a):len(a) + len(va)]]
        Xb = np.c_[F0[tr[b]], lag_in[len(a) + len(va):]]
        oof[b] = ens_clf_rows(Xa, c3[tr[a]], Xv, c3[va], Xb, seed, n_seeds=5)
    for i, nn in enumerate(tr):
        confrows.append(dict(protocol=u["protocol"], rep=u["rep"], fold=u["fold"], node=int(nn),
                             true_class=int(c3[nn]), p0=oof[i, 0], p1=oof[i, 1], p2=oof[i, 2]))
    return rows, regrows, confrows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--units", default=None)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    d, ctx = P.load()
    pos = np.nan_to_num(V.position_features(ctx), nan=0.0)
    us = units(ctx, a.protocol)
    if a.units:
        lo, hi = map(int, a.units.split("-")); us = us[lo:hi + 1]
    done = set()
    if (out / "done.csv").exists():
        dd = pd.read_csv(out / "done.csv"); done = set(zip(dd.rep, dd.fold))
    for u in us:
        if (u["rep"], u["fold"]) in done or not enc_path(u).exists():
            continue
        t0 = time.time()
        rows, regrows, confrows = run(ctx, d, u, pos)
        for nm, rr in [("pred", rows), ("reg", regrows), ("conf", confrows)]:
            pd.DataFrame(rr).to_csv(out / f"{nm}.csv", mode="a", header=not (out / f"{nm}.csv").exists(), index=False)
        pd.DataFrame([dict(rep=u["rep"], fold=u["fold"])]).to_csv(out / "done.csv", mode="a",
                                                                  header=not (out / "done.csv").exists(), index=False)
        print(f"{u['protocol']} r{u['rep']} f{u['fold']}: {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
