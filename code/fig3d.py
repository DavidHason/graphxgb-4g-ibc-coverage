"""3D volumetric indoor coverage map: per-floor interpolation of Graph-XGB out-of-fold predictions at the
indoor nodes (the method of the earlier Graph-XGB visualisation), drawn as stacked floor slabs.

(a) predicted RSRP (dBm); (b) predicted CQI class, with low-confidence areas in grey ("measure here").
Cells farther than DMAX metres from any node of that floor are left blank (no prediction support).
Usage: python fig3d.py NODE_PRED.csv OUT.pdf   (columns node, rsrp, cls, single: conformal singleton at alpha=0.2)
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.patches import Patch
from matplotlib.path import Path as MPath
from scipy.interpolate import griddata
from scipy.spatial import ConvexHull, cKDTree
from fig_common import style

import pipeline as P

DMAX = 8.0          # m, interpolation support
GRID = 1.5          # m, cell size
DZ = 1.0            # vertical spacing per floor in the drawing (floor index units)
CONF_MIN = 0.55     # below this class probability a cell is shown as uncertain
CLS_COL = ["#D55E00", "#E69F00", "#0072B2"]   # Okabe-Ito: Poor, Medium, Good
UNC_COL = "#BBBBBB"


def floor_grid(xm, ym, hull_path, x0, x1, y0, y1):
    gx = np.arange(x0, x1 + GRID, GRID); gy = np.arange(y0, y1 + GRID, GRID)
    GX, GY = np.meshgrid(gx, gy)
    inside = hull_path.contains_points(np.c_[GX.ravel(), GY.ravel()]).reshape(GX.shape)
    return GX, GY, inside


def interp(px, py, v, GX, GY):
    z = griddata(np.c_[px, py], v, (GX, GY), method="linear")
    zn = griddata(np.c_[px, py], v, (GX, GY), method="nearest")
    return np.where(np.isnan(z), zn, z)


def main():
    pred = pd.read_csv(sys.argv[1]).set_index("node")
    d, ctx = P.load()
    inter = np.where(ctx["internal"])[0]
    xm, ym, fl = ctx["xm"], ctx["ym"], ctx["floor"]
    hull = ConvexHull(np.c_[xm[inter], ym[inter]])
    hp = MPath(np.c_[xm[inter], ym[inter]][hull.vertices])
    x0, x1, y0, y1 = xm[inter].min(), xm[inter].max(), ym[inter].min(), ym[inter].max()
    style(); plt.rcParams["savefig.bbox"] = "standard"
    fig = plt.figure(figsize=(7.16, 4.3))
    norm = Normalize(-120, -70); cmap = plt.get_cmap("viridis")
    for k, panel in enumerate(["rsrp", "cqi"]):
        ax = fig.add_subplot(1, 2, k + 1, projection="3d", computed_zorder=False)
        for f in range(11):
            nodes = inter[fl[inter] == f]
            nodes = nodes[np.isin(nodes, pred.index)]
            if len(nodes) < 3:
                continue
            GX, GY, inside = floor_grid(xm, ym, hp, x0, x1, y0, y1)
            dist, _ = cKDTree(np.c_[xm[nodes], ym[nodes]]).query(np.c_[GX.ravel(), GY.ravel()])
            sup = inside & (dist.reshape(GX.shape) <= DMAX)
            if panel == "rsrp":
                v = interp(xm[nodes], ym[nodes], pred.loc[nodes, "rsrp"].values, GX, GY)
                fc = cmap(norm(v))
            else:
                _, nn_i = cKDTree(np.c_[xm[nodes], ym[nodes]]).query(np.c_[GX.ravel(), GY.ravel()])
                cls = pred.loc[nodes, "cls"].values[nn_i].reshape(GX.shape)
                sure = pred.loc[nodes, "single"].values[nn_i].reshape(GX.shape).astype(bool)
                fc = np.array([matplotlib.colors.to_rgba(CLS_COL[c]) for c in cls.ravel()]).reshape(cls.shape + (4,))
                pale = 0.62 * np.ones(3) + 0.38 * fc[..., :3]
                fc[..., :3] = np.where(sure[..., None], fc[..., :3], pale)
            fc[..., 3] = np.where(sup, 0.92, 0.0)
            # faint outline of the building footprint on every floor
            hv = np.r_[hull.vertices, hull.vertices[:1]]
            ax.plot(xm[inter][hv], ym[inter][hv], f * DZ, color="0.55", lw=0.4, zorder=f * 3)
            ax.plot_surface(GX, GY, np.full(GX.shape, f * DZ), facecolors=fc, rstride=1, cstride=1,
                            shade=False, linewidth=0, antialiased=False, rasterized=True, zorder=f * 3 + 1)
        ax.set_xlabel("East (m)", fontsize=6, labelpad=-6); ax.set_ylabel("North (m)", fontsize=6, labelpad=-6)
        ax.set_zlabel("Floor", fontsize=6, labelpad=-8)
        ax.set_zticks(range(0, 11, 2)); ax.tick_params(labelsize=5, pad=-3)
        ax.set_box_aspect((x1 - x0, y1 - y0, 85)); ax.view_init(elev=16, azim=-60)
        for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
            pane.fill = False; pane.set_edgecolor("0.85")
        ax.set_title(["(a) Predicted RSRP", "(b) Predicted CQI class"][k], fontsize=8, pad=-2)
        if panel == "rsrp":
            sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
            cb = fig.colorbar(sm, ax=ax, shrink=0.45, pad=0.02, aspect=14)
            cb.set_label("RSRP (dBm)", fontsize=6); cb.ax.tick_params(labelsize=5)
        else:
            pal = [0.62 * np.ones(3) + 0.38 * np.array(matplotlib.colors.to_rgb(c)) for c in CLS_COL]
            hs = [Patch(color=c) for c in CLS_COL] + [Patch(color=c) for c in pal]
            fig.legend(hs, ["Poor (CQI 0-5)", "Medium (6-9)", "Good (10-15)", "Poor, ambiguous", "Medium, ambiguous",
                           "Good, ambiguous"], fontsize=6, loc="lower center", bbox_to_anchor=(0.5, 0.0),
                      frameon=False, ncol=6, columnspacing=0.8, handlelength=1.2)
    fig.subplots_adjust(left=0.0, right=0.98, top=0.97, bottom=0.07, wspace=0.05)
    fig.savefig(sys.argv[2], dpi=300)
    fig.savefig(sys.argv[2].replace(".pdf", ".png"), dpi=200)


if __name__ == "__main__":
    main()
