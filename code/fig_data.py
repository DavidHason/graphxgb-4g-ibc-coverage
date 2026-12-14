"""Figure: data and predictability ceiling.
(a) internal nodes per floor by source file; (b) CQI distribution of the internal nodes with the
modulation-aligned classes; (c) normalised same-floor semivariograms of the five indicators (real walk-test
file only)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import pipeline as P
from fig_common import S, TEXT, TEXT2, MARK, DBL_W, style, panel_label

OUT = P.FIGS; OUT.mkdir(parents=True, exist_ok=True)
RES = P.RES


def main():
    style()
    d, ctx = P.load()
    i = np.where(ctx["internal"])[0]
    src = pd.Series(ctx["source"][i]).replace({"walktest": "Walk test only", "sim_int": "Edge-computing dataset only",
                                               "walktest+sim_int": "Both", "unmatched": "Building core"})
    fl = ctx["floor"][i]
    order = ["Walk test only", "Both", "Edge-computing dataset only", "Building core"]
    tab = pd.crosstab(fl, src).reindex(columns=order, fill_value=0)
    fig, ax = plt.subplots(1, 3, figsize=(DBL_W, 2.15), gridspec_kw=dict(width_ratios=[1.05, 1.0, 1.25], wspace=0.38))
    # (a)
    bottom = np.zeros(len(tab))
    for k, c in enumerate(order):
        ax[0].bar(tab.index, tab[c], bottom=bottom, color=S[k], width=0.78, label=c, edgecolor="white", linewidth=0.8)
        bottom += tab[c].values
    ax[0].set_xlabel("Floor index"); ax[0].set_ylabel("Internal nodes")
    ax[0].set_xticks(range(0, 11))
    ax[0].legend(loc="upper right", bbox_to_anchor=(1.02, 1.0), handlelength=1, borderaxespad=0.1, fontsize=6); ax[0].set_xlim(-0.7, 10.7)
    panel_label(ax[0], "(a) Internal nodes by source")
    # (b)
    cqi = ctx["y"][i, 4].astype(int)
    cnt = np.bincount(cqi, minlength=16)
    _e = P.SCHEMES["3class"]["edges"]
    bands = [(-0.5, _e[0] + 0.5, "Poor"), (_e[0] + 0.5, _e[1] + 0.5, "Medium"), (_e[1] + 0.5, 15.5, "Good")]
    for k, (a, b, lab) in enumerate(bands):
        ax[1].axvspan(a, b, color=["#f3f3f3", "#e9e9e9", "#f3f3f3"][k], zorder=0, lw=0)
        n = int(cnt[int(a + 0.5):int(b + 0.5)].sum())
        ax[1].text((a + b) / 2, cnt.max() * 1.47, f"{lab}\nn = {n}", ha="center", va="top", fontsize=6.5, color=TEXT)
    ax[1].bar(np.arange(16), cnt, color=S[0], width=0.72)
    ax[1].set_xlim(-0.6, 15.6); ax[1].set_ylim(0, cnt.max() * 1.5)
    ax[1].set_xticks(range(0, 16, 3)); ax[1].set_xlabel("CQI index"); ax[1].set_ylabel("Internal nodes")
    ax[1].grid(axis="x", visible=False)
    panel_label(ax[1], "(b) CQI and quality classes")
    # (c)
    sv = pd.read_csv(RES / "ceiling" / "semivariogram.csv")
    sv = sv[(sv.source == "walk-test (real)") & (sv.hi <= 30)]
    names = ["RSSI", "RSRP", "RSRQ", "SNR", "CQI"]
    vf = pd.read_csv(RES / "ceiling" / "variogram_fit.csv").set_index("indicator")
    for k, nme in enumerate(names):
        g = sv[sv.indicator == nme]
        ax[2].plot(g.h_mean, g.gamma_norm, marker=MARK[k], color=S[k], label=nme, ms=3.5)
        se = vf.loc[nme, "first_bin_se_floor_jackknife"]
        ax[2].errorbar(g.h_mean.iloc[0] + 0.25 * (k - 2), g.gamma_norm.iloc[0], yerr=se, color=S[k], lw=0.8, capsize=1.5)
    ax[2].axhline(1.0, color=TEXT2, lw=0.8, ls="--")
    ax[2].text(0.6, 1.02, "variance", fontsize=6.5, color=TEXT2, ha="left", va="bottom")
    ax[2].set_xlabel("Same-floor distance (m)"); ax[2].set_ylabel(r"Semivariance / variance")
    ax[2].set_ylim(0, 1.42); ax[2].set_xlim(0, 27)
    ax[2].legend(loc="upper left", ncol=3, handlelength=1.4, columnspacing=0.8)
    ax[2].annotate("power", xy=(5.1, 0.18), xytext=(9, 0.04), fontsize=6.5, color=TEXT2, arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.6))
    ax[2].annotate("quality", xy=(5.1, 0.64), xytext=(9.5, 0.52), fontsize=6.5, color=TEXT2, arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.6))
    panel_label(ax[2], "(c) Spatial structure (walk test)")
    fig.savefig(OUT / "fig_data_ceiling.pdf")
    print("saved", OUT / "fig_data_ceiling.pdf", tab.sum().to_dict())


if __name__ == "__main__":
    main()
