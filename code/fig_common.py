"""Shared figure style (validated palette from the dataviz reference instance, light mode).
Categorical slots 1-5: blue, orange, aqua, yellow, magenta (adjacent CVD dE >= 11.8; slots 1-3 pass all-pairs).
Slots 2-5 sit below 3:1 on white, so every figure carries a legend and/or direct labels plus marker shapes.
"""
import glob

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager

for _f in glob.glob("/usr/share/fonts/truetype/liberation/LiberationSerif-*.ttf"):
    font_manager.fontManager.addfont(_f)

S = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
MARK = ["o", "s", "^", "D", "v", "P", "X", "*"]
COL_W, DBL_W = 3.5, 7.16


def style():
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["Liberation Serif", "DejaVu Serif"], "mathtext.fontset": "stix", "font.size": 8,
        "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "text.color": TEXT, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.4, "lines.markersize": 4,
        "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02, "figure.dpi": 150,
    })


def panel_label(ax, s):
    ax.set_title(s, loc="left", fontsize=8, color=TEXT)
