"""Volumetric indoor coverage map: per-floor interpolation of Graph-XGB out-of-fold predictions at the
indoor nodes, drawn as stacked floor slabs (top row) with 2D plan views of four floors (bottom row).

(a) predicted RSRP (dBm); (b) CQI map in five operational categories from the class prediction and its
Mondrian conformal set at alpha = 0.2: confident Poor / Medium / Good (singleton set), "Poor possible"
(set of two or three classes containing Poor), "Medium or Good" (ambiguous set without Poor).
Masking (both panels): cells inside the convex hull of the internal nodes and within DMAX m of a node of
the same floor; RSRP is interpolated linearly (nearest node at the edges), the CQI category is that of
the nearest node. (c-f) plan views of the CQI categories with the node positions.
Usage: python fig3d.py NODE_PRED.csv OUT.pdf   (columns node, rsrp, cls, single, poor_in)
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.path import Path as MPath
from scipy.interpolate import griddata
from scipy.spatial import ConvexHull, cKDTree
from fig_common import style

import pipeline as P

DMAX = 8.0          # m, interpolation support
GRID = 1.5          # m, cell size
DZ = 1.0            # vertical spacing per floor in the drawing (floor index units)
# categories: 0 Poor, 1 Medium, 2 Good (confident), 3 Poor possible, 4 Medium or Good (ambiguous)
CAT_COL = ["#D55E00", "#E69F00", "#0072B2", "#CC79A7", "#C8D3DC"]
CAT_LAB = ["Poor (CQI 0-6), confident", "Medium (7-9), confident", "Good (10-15), confident",
           "Poor possible (set contains Poor)", "Medium or Good (ambiguous)"]
PLAN_FLOORS = [0, 1, 5, 10]


def category(pred):
    c = np.where(pred.single.values == 1, pred.cls.values, np.where(pred.poor_in.values == 1, 3, 4))
    return pd.Series(c, index=pred.index)


def floor_grid(hull_path, x0, x1, y0, y1):
    gx = np.arange(x0, x1 + GRID, GRID); gy = np.arange(y0, y1 + GRID, GRID)
    GX, GY = np.meshgrid(gx, gy)
    inside = hull_path.contains_points(np.c_[GX.ravel(), GY.ravel()]).reshape(GX.shape)
    return GX, GY, inside


def interp(px, py, v, GX, GY):
    z = griddata(np.c_[px, py], v, (GX, GY), method="linear")
    zn = griddata(np.c_[px, py], v, (GX, GY), method="nearest")
    return np.where(np.isnan(z), zn, z)


def layer(panel, nodes, pred, cat, xm, ym, hp, box, cmap, norm):
    GX, GY, inside = floor_grid(hp, *box)
    tree = cKDTree(np.c_[xm[nodes], ym[nodes]])
    dist, nn_i = tree.query(np.c_[GX.ravel(), GY.ravel()])
    sup = inside & (dist.reshape(GX.shape) <= DMAX)
    if panel == "rsrp":
        fc = cmap(norm(interp(xm[nodes], ym[nodes], pred.loc[nodes, "rsrp"].values, GX, GY)))
    else:
        k = cat.loc[nodes].values[nn_i].reshape(GX.shape)
        fc = np.array([matplotlib.colors.to_rgba(CAT_COL[c]) for c in k.ravel()]).reshape(k.shape + (4,))
    fc[..., 3] = np.where(sup, 0.95, 0.0)
    return GX, GY, fc


def main():
    pred = pd.read_csv(sys.argv[1]).set_index("node")
    cat = category(pred)
    d, ctx = P.load()
    inter = np.where(ctx["internal"])[0]
    xm, ym, fl = ctx["xm"], ctx["ym"], ctx["floor"]
    hull = ConvexHull(np.c_[xm[inter], ym[inter]])
    hp = MPath(np.c_[xm[inter], ym[inter]][hull.vertices])
    box = (xm[inter].min(), xm[inter].max(), ym[inter].min(), ym[inter].max())
    x0, x1, y0, y1 = box
    hv = np.r_[hull.vertices, hull.vertices[:1]]
    style(); plt.rcParams["savefig.bbox"] = "standard"
    fig = plt.figure(figsize=(7.16, 5.3))
    norm = Normalize(-120, -70); cmap = plt.get_cmap("viridis")
    gs = fig.add_gridspec(2, 4, height_ratios=[1.45, 1.0], hspace=0.12, wspace=0.08,
                          left=0.02, right=0.98, top=0.97, bottom=0.12)
    for k, panel in enumerate(["rsrp", "cqi"]):
        ax = fig.add_subplot(gs[0, 2 * k:2 * k + 2], projection="3d", computed_zorder=False)
        for f in range(11):
            nodes = inter[fl[inter] == f]
            nodes = nodes[np.isin(nodes, pred.index)]
            if len(nodes) < 3:
                continue
            GX, GY, fc = layer(panel, nodes, pred, cat, xm, ym, hp, box, cmap, norm)
            ax.plot(xm[inter][hv], ym[inter][hv], f * DZ, color="0.55", lw=0.4, zorder=f * 3)
            ax.plot_surface(GX, GY, np.full(GX.shape, f * DZ), facecolors=fc, rstride=1, cstride=1,
                            shade=False, linewidth=0, antialiased=False, rasterized=True, zorder=f * 3 + 1)
        ax.set_xlabel("East (m)", fontsize=6, labelpad=-6); ax.set_ylabel("North (m)", fontsize=6, labelpad=-6)
        ax.set_zlabel("Floor", fontsize=6, labelpad=-8)
        ax.set_zticks(range(0, 11, 2)); ax.tick_params(labelsize=5, pad=-3)
        ax.set_box_aspect((x1 - x0, y1 - y0, 85)); ax.view_init(elev=16, azim=-60)
        for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
            pane.fill = False; pane.set_edgecolor("0.85")
        ax.set_title(["(a) Predicted RSRP", "(b) CQI class and conformal set (0.80)"][k], fontsize=8, pad=-2)
        if panel == "rsrp":
            sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
            cb = fig.colorbar(sm, ax=ax, shrink=0.45, pad=0.02, aspect=14)
            cb.set_label("RSRP (dBm)", fontsize=6); cb.ax.tick_params(labelsize=5)
    for j, f in enumerate(PLAN_FLOORS):
        ax = fig.add_subplot(gs[1, j])
        nodes = inter[fl[inter] == f]; nodes = nodes[np.isin(nodes, pred.index)]
        GX, GY, fc = layer("cqi", nodes, pred, cat, xm, ym, hp, box, cmap, norm)
        ax.imshow(fc, origin="lower", extent=(GX.min() - GRID / 2, GX.max() + GRID / 2, GY.min() - GRID / 2,
                                               GY.max() + GRID / 2), interpolation="nearest", rasterized=True)
        ax.plot(xm[inter][hv], ym[inter][hv], color="0.45", lw=0.5)
        ax.scatter(xm[nodes], ym[nodes], s=3, c="k", marker="o", linewidths=0)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        name = "Ground floor" if f == 0 else f"Level {f}"
        ax.set_title(f"({'cdef'[j]}) {name}, {len(nodes)} nodes", fontsize=7, pad=2)
    hs = [Patch(color=c) for c in CAT_COL] + [Line2D([], [], ls="", marker="o", ms=2.5, color="k")]
    fig.legend(hs, CAT_LAB + ["measured node"], fontsize=6, loc="lower center", bbox_to_anchor=(0.5, 0.0),
               frameon=False, ncol=3, columnspacing=1.0, handlelength=1.2)
    fig.savefig(sys.argv[2], dpi=300)
    fig.savefig(sys.argv[2].replace(".pdf", ".png"), dpi=200)


if __name__ == "__main__":
    main()
