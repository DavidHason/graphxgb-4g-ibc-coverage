"""Shared pipeline: graph loading, Graph-XGB encoder per evaluation unit (graphxgb_core), label-lag
(spatial-lag) features computed leave-one-out from training labels only, XGBoost regression and CQI class heads
(class-balanced, ordinal, prior-matched), CQI quality classes and class metrics.
"""
from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score, confusion_matrix,
                             f1_score, mean_absolute_error, mean_squared_error, r2_score, recall_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))
import graphxgb_core as R  # noqa: E402

torch.set_num_threads(int(os.environ.get("GXB_THREADS", "2")))
R.XGB_BASE["n_jobs"] = int(os.environ.get("GXB_THREADS", "2"))

ROOT = Path(__file__).resolve().parents[1]
GXB_REPO = Path(os.environ.get("GXB_REPO", ROOT / "external" / "graph-xgb"))  # clone of uts-aiot-ibc-research/graph-xgb @ 1f2dfba
GRAPH = os.environ.get("GXB_GRAPH", str(GXB_REPO / "apps/backend/models/final/final-clean-graph.pt"))
PROV = os.environ.get("GXB_PROV", str(ROOT / "data" / "node_provenance.csv"))
RES = Path(os.environ.get("GXB_RES", ROOT / "results"))
FIGS = Path(os.environ.get("GXB_FIGS", ROOT / "figures"))
RF = ["RSSI", "RSRP", "RSRQ", "SNR", "CQI"]

# 4-bit CQI index: 1-6 QPSK, 7-9 16QAM, 10-15 64QAM, 0 = out of range. Quality classes (authors' choice):
# Poor 0-6, Medium 7-9, Good 10-15 (results/sensitivity_poor05/ holds a full P1 re-run with Poor 0-5).
SCHEMES = {
    "3class": dict(edges=[6, 9], names=["Poor (0-6)", "Medium (7-9)", "Good (10-15)"]),
    "3class_poor05": dict(edges=[5, 9], names=["Poor (0-5)", "Medium (6-9)", "Good (10-15)"]),
    "4class": dict(edges=[6, 9, 12], names=["Poor (0-6)", "Medium (7-9)", "Good (10-12)", "Excellent (13-15)"]),
    "binary_good": dict(edges=[9], names=["Below 64QAM (0-9)", "64QAM (10-15)"]),
    "binary_poor": dict(edges=[6], names=["Poor (0-6)", "Not poor (7-15)"]),
    "binary_poor05": dict(edges=[5], names=["Poor (0-5)", "Not poor (6-15)"]),
}


def to_class(cqi, scheme="3class"):
    return np.searchsorted(np.asarray(SCHEMES[scheme]["edges"]) + 0.5, np.asarray(cqi, float)).astype(int)


# ----------------------------------------------------------------------------------------------- data
def load():
    d = torch.load(GRAPH, weights_only=False)
    if os.environ.get("GXB_MASK_ULDL") == "1":
        # sensitivity: hide the per-point UL/DL throughput fields (columns 3, 4) of every internal node
        d.x[d.is_internal.bool(), 3:5] = 0.0
    xg = d.x.numpy().astype(np.float32)
    f7 = d.scaler_x.inverse_transform(xg[:, :7])
    y = d.scaler_y.inverse_transform(d.y_reg.numpy()).astype(np.float32)
    y[:, 4] = np.clip(np.rint(y[:, 4]), 0, 15)
    lat, lon = f7[:, 0], f7[:, 1]
    xm = (lon - lon.mean()) * 111320 * np.cos(np.radians(lat.mean()))
    ym = (lat - lat.mean()) * 110540
    split = np.where(d.train_mask.numpy(), "train", np.where(d.val_mask.numpy(), "val",
                     np.where(d.test_mask.numpy(), "test", "external")))
    prov = pd.read_csv(PROV)
    assert len(prov) == d.num_nodes
    ctx = dict(n=d.num_nodes, xg=xg, f7=f7.astype(np.float32), y=y, xm=xm, ym=ym, alt=f7[:, 2],
               floor=np.rint(f7[:, 6]).astype(int), internal=d.is_internal.numpy().astype(bool), split=split,
               source=prov.source.values)
    ctx["real"] = ctx["source"] == "walktest"
    return d, ctx


# ----------------------------------------------------------------------------------------------- encoder
def encode(d, tr, va, seed):
    """Train the Graph-XGB encoder on labelled nodes `tr` (early stopping on `va`); return 10 PCs and the
    encoder's own multitask predictions (original units)."""
    gnn = R.train_gnn(d, torch.tensor(tr), torch.tensor(va), seed)
    emb = gnn.embed(d.x, d.edge_index, d.edge_attr).numpy()
    es = StandardScaler().fit(emb[tr])
    pca = PCA(R.PCA_N, random_state=seed).fit(es.transform(emb[tr]))
    pc = pca.transform(es.transform(emb)).astype(np.float32)
    gnn.eval()
    with torch.no_grad():
        direct = gnn(d.x, d.edge_index, d.edge_attr).numpy()
    direct = d.scaler_y.inverse_transform(direct)
    return pc, direct


# ----------------------------------------------------------------------------------------------- spatial lag
def spatial_lag(ctx, src, nodes, k=8):
    """Same-floor inverse-distance-weighted mean of the labels of the k nearest *source* (training) nodes,
    excluding the node itself (leave-one-out for training nodes), as in the IDW reference
    (horizontal distance + 1 m, weights 1/d^2). Also the 3-class composition of those neighbours and the
    distance to the nearest one. Falls back to all floors when a floor has no source node."""
    y, fl, xm, ym = ctx["y"], ctx["floor"], ctx["xm"], ctx["ym"]
    c3 = to_class(y[:, 4])
    out = np.zeros((len(nodes), 5 + 3 + 2), np.float32)
    for i, n in enumerate(nodes):
        pool = src[src != n]
        same = pool[fl[pool] == fl[n]]
        if len(same):
            pool = same
        dd = np.hypot(xm[pool] - xm[n], ym[pool] - ym[n]) + 1.0
        o = np.argsort(dd)[:k]
        w = 1.0 / dd[o] ** 2
        out[i, :5] = (w[:, None] * y[pool[o]]).sum(0) / w.sum()
        out[i, 5:8] = np.bincount(c3[pool[o]], weights=w, minlength=3) / w.sum()
        out[i, 8] = dd[o].min()
        out[i, 9] = float(len(same) > 0)
    return out


LAG_NAMES = [f"lag_{t}" for t in RF] + ["lag_share_poor", "lag_share_fair", "lag_share_good", "lag_dmin",
                                        "lag_samefloor"]


# ----------------------------------------------------------------------------------------------- XGBoost
def _xgb_reg(t, seed):
    return xgb.XGBRegressor(**R.XGB_BASE, **R.XGB_T[t], random_state=seed, verbosity=0)


def _xgb_clf(n_class, seed):
    kw = dict(R.XGB_BASE, **R.XGB_T["CQI"])
    if n_class > 2:
        return xgb.XGBClassifier(**kw, objective="multi:softprob", eval_metric="mlogloss", random_state=seed,
                                 verbosity=0)
    return xgb.XGBClassifier(**kw, objective="binary:logistic", eval_metric="logloss", random_state=seed,
                             verbosity=0)


def balanced_weights(c, n_class):
    cnt = np.bincount(c, minlength=n_class).astype(float)
    cnt[cnt == 0] = 1
    return (len(c) / (n_class * cnt))[c]


def cascade(X, y, tr, va, te, seed, targets=("RSSI", "RSRP", "RSRQ", "SNR", "CQI"), n_inner=5):
    """Cross-fitted predictions of the RF targets: out-of-fold for the training rows, mean of the fold
    models for validation / test rows. Returns arrays aligned with tr, va, te."""
    cols = [RF.index(t) for t in targets]
    o_tr = np.zeros((len(tr), len(cols)), np.float32)
    o_va = np.zeros((len(va), len(cols)), np.float32)
    o_te = np.zeros((len(te), len(cols)), np.float32)
    kf = StratifiedKFold(n_inner, shuffle=True, random_state=seed)
    strat = to_class(y[tr, 4])
    for a, b in kf.split(tr, strat):
        for j, (t, c) in enumerate(zip(targets, cols)):
            m = _xgb_reg(t, seed)
            m.fit(X[tr[a]], y[tr[a], c], eval_set=[(X[va], y[va, c])], verbose=False)
            o_tr[b, j] = m.predict(X[tr[b]])
            o_va[:, j] += m.predict(X[va]) / n_inner
            o_te[:, j] += m.predict(X[te]) / n_inner
    return o_tr, o_va, o_te


# ----------------------------------------------------------------------------------------------- heads
def head_reg(Xtr, ytr, Xva, yva, Xte, seed):
    m = _xgb_reg("CQI", seed)
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    return m.predict(Xva), m.predict(Xte), m.best_iteration


def prior_thresholds(pred_va, c_tr, n_class):
    """Cut points on the continuous regression output that reproduce the training class proportions
    on the validation predictions (no test labels, no tuning on a metric)."""
    pri = np.cumsum(np.bincount(c_tr, minlength=n_class) / len(c_tr))[:-1]
    return np.quantile(pred_va, pri)


def head_clf(Xtr, ctr, Xva, cva, Xte, n_class, seed, weighted, Xextra=None, cextra=None, wextra=None):
    m = _xgb_clf(n_class, seed)
    if Xextra is not None and len(Xextra):
        Xtr = np.vstack([Xtr, Xextra]); ctr = np.r_[ctr, cextra]
    w = balanced_weights(ctr, n_class) if weighted else np.ones(len(ctr))
    if Xextra is not None and wextra is not None and len(Xextra):
        w[-len(Xextra):] *= wextra
    wv = balanced_weights(cva, n_class) if weighted else np.ones(len(cva))
    m.fit(Xtr, ctr, sample_weight=w, eval_set=[(Xva, cva)], sample_weight_eval_set=[wv], verbose=False)
    p = m.predict_proba(Xte)
    if n_class == 2 and p.ndim == 1:
        p = np.c_[1 - p, p]
    return p, m.best_iteration


def head_ordinal(Xtr, ctr, Xva, cva, Xte, n_class, seed):
    """Frank & Hall (2001) cumulative decomposition: one balanced binary XGBoost per threshold
    P(C > k); class probabilities from successive differences."""
    cum = np.zeros((len(Xte), n_class - 1))
    for k in range(n_class - 1):
        b_tr, b_va = (ctr > k).astype(int), (cva > k).astype(int)
        p, _ = head_clf(Xtr, b_tr, Xva, b_va, Xte, 2, seed, weighted=True)
        cum[:, k] = p[:, 1]
    cum = np.minimum.accumulate(cum, axis=1)  # enforce monotone cumulative probabilities
    P = np.zeros((len(Xte), n_class))
    P[:, 0] = 1 - cum[:, 0]
    for k in range(1, n_class - 1):
        P[:, k] = cum[:, k - 1] - cum[:, k]
    P[:, -1] = cum[:, -1]
    P = np.clip(P, 0, None)
    return P / P.sum(1, keepdims=True)


# ----------------------------------------------------------------------------------------------- metrics
def class_metrics(c_true, c_pred, n_class):
    lab = list(range(n_class))
    rec = recall_score(c_true, c_pred, labels=lab, average=None, zero_division=0)
    out = dict(bal_acc=balanced_accuracy_score(c_true, c_pred), macro_f1=f1_score(c_true, c_pred, labels=lab,
               average="macro", zero_division=0), acc=accuracy_score(c_true, c_pred))
    out["qwk"] = cohen_kappa_score(c_true, c_pred, labels=lab, weights="quadratic") if n_class > 2 else \
        cohen_kappa_score(c_true, c_pred, labels=lab)
    for i, r in enumerate(rec):
        out[f"recall_{i}"] = r
    out["far_error"] = float(np.mean(np.abs(np.asarray(c_true) - np.asarray(c_pred)) >= 2)) if n_class > 2 else np.nan
    return out


def reg_metrics(y_true, y_pred):
    yp = np.clip(np.round(y_pred), 0, 15)
    return dict(rmse=float(np.sqrt(mean_squared_error(y_true, yp))), mae=float(mean_absolute_error(y_true, yp)),
                r2=float(r2_score(y_true, yp)), within1=float(np.mean(np.abs(y_true - yp) <= 1)))


def confusion(c_true, c_pred, n_class):
    return confusion_matrix(c_true, c_pred, labels=list(range(n_class)))
