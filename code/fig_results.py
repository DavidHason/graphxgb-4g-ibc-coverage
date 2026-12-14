"""Result figures for V2: indicators vs ceiling (fig_indicators), CQI classes and uncertainty (fig_cqi),
densification (fig_dens). Reads results/{e1,floor,region,e6,dens}."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

from fig_common import S, TEXT, TEXT2, MARK, DBL_W, COL_W, style, panel_label

import pipeline as P
R = P.RES; OUT = P.FIGS
IND = ["RSSI", "RSRP", "RSRQ", "SNR", "CQI"]


def load_reg(p):
    r = pd.read_csv(R / p / "reg.csv")
    if (R / p / "reg_rev.csv").exists():
        r = pd.concat([r, pd.read_csv(R / p / "reg_rev.csv")])
    return r.dropna(subset=["pred"])


def r2_table(reg):
    def f(g):
        e = g.pred - g.true
        return 1 - np.sum(e ** 2) / np.sum((g.true - g.true.mean()) ** 2)
    m = reg.groupby(["model", "target", "rep"]).apply(f).reset_index(name="r2")
    return m.groupby(["model", "target"]).r2.agg(["mean", "std"]).reset_index()


MODELS = [("xgb_F0", "Graph-XGB, published features"), ("xgb_FL", "Graph-XGB + label lag"),
          ("xgb_S", "XGBoost, no encoder"), ("krig3d", "Ordinary kriging (3D)"),
          ("idw", "Same-floor IDW of labels"), ("encoder_direct", "Encoder output only")]


def fig_indicators():
    v = pd.read_csv(R / "ceiling" / "variogram_fit.csv").set_index("indicator")
    ceil, se = v.ceiling_r2_first_bin, v.first_bin_se_floor_jackknife
    fig, axs = plt.subplots(1, 2, figsize=(DBL_W, 2.7), gridspec_kw=dict(wspace=0.2, width_ratios=[1.35, 1]))
    nm = len(MODELS); w = 0.8 / nm
    ax = axs[0]
    t = r2_table(load_reg("e1"))
    x = np.arange(5)
    for k, (m, lab) in enumerate(MODELS):
        g = t[t.model == m].set_index("target").reindex(IND)
        ax.bar(x + (k - (nm - 1) / 2) * w, g["mean"], w * 0.92, yerr=g["std"], color=S[k], label=lab,
               error_kw=dict(lw=0.6, capsize=1.0, ecolor=TEXT2))
    for i, ind in enumerate(IND):
        ax.fill_between([i - 0.45, i + 0.45], ceil[ind] - se[ind], ceil[ind] + se[ind], color=TEXT, alpha=0.10, lw=0)
        ax.plot([i - 0.45, i + 0.45], [ceil[ind]] * 2, color=TEXT, lw=1.2, ls="--")
    ax.axhline(0, color=TEXT2, lw=0.6)
    ax.set_xticks(x); ax.set_xticklabels(IND); ax.set_ylim(-0.1, 1.1)
    ax.set_ylabel(r"$R^2$ (P1, 384 internal nodes)"); panel_label(ax, "(a) Five indicators, interpolation (P1)")
    ax.plot([], [], color=TEXT, ls="--", label="Ceiling $\\pm$ SE (walk-test rows)")
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=6, handlelength=1.4, columnspacing=1.0,
               bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(bottom=0.26)
    ax = axs[1]
    prots = ["e1", "floor", "region", "e6"]
    x = np.arange(4)
    regs = {p: load_reg(p) for p in prots}
    for k, (m, lab) in enumerate(MODELS):
        vals, sds = [], []
        for p in prots:
            r = regs[p]; r = r[(r.model == m) & (r.target == "RSRP")]
            e = r.groupby("rep").apply(lambda g: np.sqrt(np.mean((g.pred - g.true) ** 2)))
            vals.append(e.mean()); sds.append(e.std())
        ax.bar(x + (k - (nm - 1) / 2) * w, vals, w * 0.92, yerr=sds, color=S[k], error_kw=dict(lw=0.6, capsize=1.0, ecolor=TEXT2))
    ax.set_xticks(x); ax.set_xticklabels(["P1\ninterpolation", "P2\nfloor", "P3\nregion", "P4\nwalk time"])
    ax.set_ylabel("RSRP RMSE (dB)"); ax.set_ylim(0, 20)
    panel_label(ax, "(b) RSRP error under four protocols")
    fig.savefig(OUT / "fig_indicators.pdf")


def bacc(t, p):
    return np.mean([np.mean(p[t == k] == k) for k in range(3) if (t == k).any()])


def fig_cqi():
    d = pd.read_csv(R / "e1" / "pred.csv")
    fig = plt.figure(figsize=(DBL_W, 2.1))
    gs = fig.add_gridspec(1, 4, width_ratios=[0.8, 0.8, 1.1, 1.1], wspace=0.55)
    for k, (m, f, title) in enumerate([("reg_map", "F0", "(a) Published head"), ("clf_bal_ens", "FL", "(b) Proposed head")]):
        ax = fig.add_subplot(gs[0, k])
        g = d[(d.model == m) & (d.feat == f)]
        cm = confusion_matrix(g.true_class, g.pred_class, labels=[0, 1, 2]).astype(float)
        cm = 100 * cm / cm.sum(1, keepdims=True)
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center", fontsize=7, color="white" if cm[i, j] > 55 else TEXT)
        ax.set_xticks(range(3)); ax.set_yticks(range(3)); ax.set_xticklabels(["P", "M", "G"]); ax.set_yticklabels(["P", "M", "G"])
        ax.set_xlabel("Predicted"); ax.grid(False)
        if k == 0:
            ax.set_ylabel("True class")
        panel_label(ax, title)
    # (c) risk-coverage
    ax = fig.add_subplot(gs[0, 2])
    g = d[(d.model == "clf_bal_ens") & (d.feat == "FL")]
    covs = np.linspace(0.1, 1.0, 19); ba, acc = [], []
    for rep, gg in g.groupby("rep"):
        P = gg[["p0", "p1", "p2"]].values; t = gg.true_class.values; p = P.argmax(1); o = np.argsort(-P.max(1))
        ba.append([bacc(t[o[:int(c * len(t))]], p[o[:int(c * len(t))]]) for c in covs])
        acc.append([np.mean(t[o[:int(c * len(t))]] == p[o[:int(c * len(t))]]) for c in covs])
    for arr, lab, k in [(acc, "Accuracy", 1), (ba, "Balanced accuracy", 0)]:
        a = np.array(arr); ax.plot(covs, a.mean(0), color=S[k], marker=MARK[k], ms=2.5, label=lab)
        ax.fill_between(covs, a.mean(0) - a.std(0), a.mean(0) + a.std(0), color=S[k], alpha=0.18, lw=0)
    gp = d[(d.model == "reg_map") & (d.feat == "F0")]
    pub = np.mean([bacc(x.true_class.values, x.pred_class.values) for _, x in gp.groupby("rep")])
    ax.axhline(pub, color=TEXT2, ls=":", lw=1); ax.text(0.12, pub + 0.01, "published head, bal. acc., all nodes", fontsize=6, color=TEXT2)
    ax.set_xlabel("Coverage (most confident first)"); ax.set_ylabel("Score"); ax.set_ylim(0.35, 0.85)
    ax.set_xticks([0.1, 0.3, 0.5, 0.7, 1.0])
    ax.legend(loc="upper right", fontsize=6); panel_label(ax, "(c) Risk-coverage")
    # (d) Poor ranking: precision and recall at top-k
    ax = fig.add_subplot(gs[0, 3])
    fr = np.linspace(0.02, 0.5, 25); pr, rc = [], []
    for rep, gg in g.groupby("rep"):
        y = (gg.true_class.values == 0); o = np.argsort(-gg.p0.values)
        pr.append([y[o[:max(1, int(f * len(y)))]].mean() for f in fr]); rc.append([y[o[:max(1, int(f * len(y)))]].sum() / y.sum() for f in fr])
    for arr, lab, k in [(pr, "Precision (Poor)", 0), (rc, "Recall (Poor)", 2)]:
        a = np.array(arr); ax.plot(fr, a.mean(0), color=S[k], marker=MARK[k], ms=2.5, label=lab)
        ax.fill_between(fr, a.mean(0) - a.std(0), a.mean(0) + a.std(0), color=S[k], alpha=0.18, lw=0)
    base = (g[g.rep == 0].true_class == 0).mean()
    ax.axhline(base, color=TEXT2, ls=":", lw=1); ax.text(0.3, base + 0.015, "Poor base rate", fontsize=6, color=TEXT2)
    ax.set_xlabel("Share of nodes flagged (by P(Poor))"); ax.set_ylim(0, 0.8)
    ax.legend(loc="center right", fontsize=6); panel_label(ax, "(d) Poor ranking")
    fig.savefig(OUT / "fig_cqi.pdf")


def fig_dens():
    d = pd.read_csv(R / "dens" / "dens.csv")
    ctl = pd.read_csv(R / "dens" / "dens_controls.csv"); sp = pd.read_csv(R / "dens" / "dens_sparse.csv")
    lab = {"least_conf": "Least confident", "poor_prob": "Most probably Poor", "hybrid": "Hybrid",
           "spread": "Farthest from labels", "random": "Random", "least_conf_fixed": "Least confident, no retraining"}
    fig, axs = plt.subplots(1, 3, figsize=(DBL_W, 2.4), gridspec_kw=dict(wspace=0.32))

    def curve(ax, dd, s, col, k, ls="-"):
        g = dd[dd.strategy == s].groupby(["round", "rep"])[["frac", col]].mean().groupby("round")
        m, sd = g.mean(), g.std()
        ax.plot(100 * m.frac, m[col], color=S[k], marker=MARK[k], ms=3, ls=ls, label=lab[s])
        ax.fill_between(100 * m.frac, m[col] - sd[col], m[col] + sd[col], color=S[k], alpha=0.12, lw=0)

    for k, s in enumerate(["least_conf", "hybrid", "poor_prob", "spread", "random"]):
        curve(axs[0], d, s, "map_ba", k); curve(axs[1], d, s, "map_poor_rec", k)
    curve(axs[0], ctl, "least_conf_fixed", "map_ba", 6, ls="--")
    for k, s in [(0, "least_conf"), (6, "least_conf_fixed"), (4, "random")]:
        curve(axs[2], sp, s, "map_ba", k, ls="--" if s.endswith("fixed") else "-")
    for ax in (axs[0], axs[2]):
        ax.axhline(0.75, color=TEXT2, ls=":", lw=1)
        ax.set_ylabel("Balanced accuracy of the map")
    axs[1].set_ylabel("Poor recall of the map")
    for ax in axs:
        ax.set_xlabel("Extra points measured (% of unmeasured)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, fontsize=6, handlelength=1.6, columnspacing=1.0, bbox_to_anchor=(0.5, -0.03))
    fig.subplots_adjust(bottom=0.3)
    panel_label(axs[0], "(a) Dense start: map balanced acc."); panel_label(axs[1], "(b) Dense start: Poor found")
    panel_label(axs[2], "(c) Sparse start (30% labelled)")
    fig.savefig(OUT / "fig_dens.pdf")


if __name__ == "__main__":
    style()
    for name in sys.argv[1:]:
        globals()[f"fig_{name}"]()
        print("saved", name)
