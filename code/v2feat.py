"""V2 label-neighbourhood features for Graph-XGB (all computed from training labels only).

lag_base   the k=8 same-floor IDW lag of the earlier study (pipeline.spatial_lag), 10 columns
multiscale same-floor class shares, mean CQI and neighbour count within radii 3, 6, 10, 15 m
           (leave-one-out for training rows; NaN when no labelled neighbour lies within the radius)
adjfloor   class shares and mean CQI of labelled points on the floors directly above and below within
           5 and 10 m horizontally, IDW over the 8 nearest of them, and the distance to the nearest
position   floor-relative position: distance to the floor centroid and to the edge of the floor's convex
           hull of all internal nodes (a facade proxy; uses locations only, no labels)
floor dropout (training rows only): extra copies of training rows whose same-floor labels are hidden, so a
           model sees the adjacent-floor fallback during training.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull

import pipeline as P

RADII = (3.0, 6.0, 10.0, 15.0)
ADJ_R = (5.0, 10.0)


def _shares(cls, w, k=3):
    s = w.sum()
    return np.bincount(cls, weights=w, minlength=k) / s if s > 0 else np.full(k, np.nan)


def position_features(ctx):
    xm, ym, fl, inter = ctx["xm"], ctx["ym"], ctx["floor"], ctx["internal"]
    out = np.full((ctx["n"], 2), np.nan, np.float32)
    for f in np.unique(fl[inter]):
        idx = np.where(inter & (fl == f))[0]
        pts = np.c_[xm[idx], ym[idx]]
        c = pts.mean(0)
        out[idx, 0] = np.hypot(*(pts - c).T)
        if len(idx) >= 4:
            try:
                h = ConvexHull(pts)
                eq = h.equations  # a x + b y + c <= 0 inside; distance = -(a x + b y + c)
                out[idx, 1] = np.min(-(pts @ eq[:, :2].T + eq[:, 2]), axis=1)
            except Exception:
                out[idx, 1] = 0.0
    return out


POS_NAMES = ["pos_dcentroid", "pos_dhull"]


def label_features(ctx, src, nodes, hide_same_floor=None):
    """src: labelled node ids; nodes: nodes to describe. hide_same_floor: optional bool array (len(nodes))
    that hides all same-floor labels for that row (floor dropout)."""
    y, fl, xm, ym = ctx["y"], ctx["floor"], ctx["xm"], ctx["ym"]
    cqi = y[:, 4]; c3 = P.to_class(cqi)
    cols = []
    for r in RADII:
        cols += [f"ms{int(r)}_poor", f"ms{int(r)}_fair", f"ms{int(r)}_good", f"ms{int(r)}_cqi", f"ms{int(r)}_n"]
    for r in ADJ_R:
        cols += [f"adj{int(r)}_poor", f"adj{int(r)}_fair", f"adj{int(r)}_good", f"adj{int(r)}_cqi", f"adj{int(r)}_n"]
    cols += ["adj_idw_cqi", "adj_idw_poor", "adj_idw_fair", "adj_idw_good", "adj_dmin"]
    out = np.full((len(nodes), len(cols)), np.nan, np.float32)
    for i, n in enumerate(nodes):
        pool = src[src != n]
        same = pool[fl[pool] == fl[n]]
        if hide_same_floor is not None and hide_same_floor[i]:
            same = same[:0]
        j = 0
        if len(same):
            dd = np.hypot(xm[same] - xm[n], ym[same] - ym[n])
        for r in RADII:
            if len(same):
                m = dd <= r
                if m.any():
                    w = 1.0 / (dd[m] + 1.0) ** 2
                    out[i, j:j + 3] = _shares(c3[same[m]], w)
                    out[i, j + 3] = (w * cqi[same[m]]).sum() / w.sum()
                out[i, j + 4] = m.sum()
            else:
                out[i, j + 4] = 0
            j += 5
        adj = pool[np.abs(fl[pool] - fl[n]) == 1]
        if len(adj):
            da = np.hypot(xm[adj] - xm[n], ym[adj] - ym[n])
        for r in ADJ_R:
            if len(adj):
                m = da <= r
                if m.any():
                    w = 1.0 / (da[m] + 1.0) ** 2
                    out[i, j:j + 3] = _shares(c3[adj[m]], w)
                    out[i, j + 3] = (w * cqi[adj[m]]).sum() / w.sum()
                out[i, j + 4] = m.sum()
            else:
                out[i, j + 4] = 0
            j += 5
        if len(adj):
            o = np.argsort(da)[:8]
            w = 1.0 / (da[o] + 1.0) ** 2
            out[i, j] = (w * cqi[adj[o]]).sum() / w.sum()
            out[i, j + 1:j + 4] = _shares(c3[adj[o]], w)
            out[i, j + 4] = da[o].min()
    return out, cols


def base_lag(ctx, src, nodes, hide_same_floor=None):
    """pipeline.spatial_lag with optional floor dropout (falls back to all floors, as the original)."""
    if hide_same_floor is None or not hide_same_floor.any():
        return P.spatial_lag(ctx, src, nodes)
    out = np.zeros((len(nodes), 10), np.float32)
    keep = ~hide_same_floor
    if keep.any():
        out[keep] = P.spatial_lag(ctx, src, nodes[keep])
    fl = ctx["floor"]
    for i in np.where(hide_same_floor)[0]:
        n = nodes[i]
        s = src[(src != n) & (fl[src] != fl[n])]
        out[i] = P.spatial_lag(ctx, s, np.array([n]))[0]
        out[i, 9] = 0.0
    return out


def all_label_features(ctx, src, nodes, hide=None):
    a = base_lag(ctx, src, nodes, hide)
    b, cols = label_features(ctx, src, nodes, hide)
    return np.concatenate([a, b], 1), P.LAG_NAMES + cols
