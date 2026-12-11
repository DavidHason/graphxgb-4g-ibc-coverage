"""Figures for the paper, generated from recorded outputs only.

fig_data_baselines.pdf  (a) internal nodes per floor by split and source; (b) CQI RMSE of the Graph-XGB
                        baseline and three reference predictors by supervision level; (c) baseline RMSE
                        change for all five indicators relative to full supervision (10 replicates).
fig_controls.pdf        (a) CQI RMSE change of each augmentation arm and control vs. its matched baseline in
                        the control run; (b) cVAE-A and copy-only effects on test-node subsets at 100%.
fig_diag_rerun.pdf      (a) best cVAE epoch vs. total KL for all 80 re-run models; (b) per-floor mean of
                        synthetic vs. real labels for the original cVAE-A (snapshot).

Inputs: outputs/rerun/, outputs/rerun_controls/, outputs/analysis/ (revision_*.csv, node_provenance.csv),
        data/experiment_snapshot/cvae/. Usage: python -I analysis/figures/make_revision_figures.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
RUN, CTL, ANA = ROOT / "outputs" / "rerun", ROOT / "outputs" / "rerun_controls", ROOT / "outputs" / "analysis"
SNAP, FIG = ROOT / "data" / "experiment_snapshot" / "cvae", ROOT / "manuscript" / "figures"
LEVELS = ["100%", "50%", "25%", "10%"]
TARGETS = ["RSSI", "RSRP", "RSRQ", "SNR", "CQI"]
plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.1,
})
OK = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"]   # Okabe-Ito


def ci95(x):
    x = np.asarray(x, float)
    return x.mean(), stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def fig_data_baselines():
    prov = pd.read_csv(ANA / "node_provenance.csv")
    m = pd.read_csv(RUN / "metrics.csv")
    rep = m[m.method == "Baseline"].groupby(["level", "rep", "target"]).rmse.mean().reset_index()
    refs = pd.read_csv(ANA / "revision_reference_rows.csv")
    fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.45), gridspec_kw={"width_ratios": [1.25, 1, 1]})
    # (a) nodes per floor
    ax = axs[0]
    internal = prov[prov.internal == 1].copy()
    internal["src"] = np.where(internal.source == "walktest", "real walk-test file",
                       np.where(internal.source == "sim_int", "simulated file", "both / other"))
    floors = range(0, 11)
    bottom = np.zeros(11)
    for k, (s, hatch) in enumerate([("real walk-test file", ""), ("both / other", "...."), ("simulated file", "////")]):
        c = internal[(internal.split == "train") & (internal.src == s)].floor.value_counts().reindex(floors, fill_value=0)
        ax.bar(floors, c.values, bottom=bottom, color=["#7f7f7f", "#bdbdbd", "white"][k], edgecolor="black",
               lw=0.4, hatch=hatch, label=f"train: {s}")
        bottom += c.values
    te = internal[internal.split == "test"].floor.value_counts().reindex(floors, fill_value=0)
    ax.plot(list(floors), te.values, "o", color=OK[1], ms=3.5, label="test nodes (all sources)")
    ax.axvspan(0.5, 9.5, color=OK[0], alpha=0.07, lw=0)
    ax.text(5, 152, "augmented floors 1-9", ha="center", fontsize=6.5, color=OK[0])
    ax.set_xticks(list(floors)); ax.set_xlabel("Floor index"); ax.set_ylabel("Internal nodes")
    ax.set_title("(a) Nodes per floor (100%)")
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.9), handlelength=1.2, fontsize=6)
    # (b) CQI RMSE of the baseline and reference predictors
    ax = axs[1]
    series = [("Graph-XGB baseline", rep[rep.target == "CQI"], OK[0], "o")]
    for k, name in enumerate(["Training mean", "Floor mean", "Same-floor IDW"]):
        series.append((name, refs[(refs.method == name) & (refs.target == "CQI")], OK[k + 1], "sdv"[k]))
    for j, (name, d, col, mk) in enumerate(series):
        mu, hw = zip(*[ci95(d[d.level == lv].rmse) if d[d.level == lv].rmse.std() > 0 else (d[d.level == lv].rmse.mean(), 0)
                       for lv in LEVELS])
        x = np.arange(4) + (j - 1.5) * 0.09
        ax.errorbar(x, mu, yerr=hw, color=col, marker=mk, ms=3.5, capsize=2, lw=0.9, label=name)
    sd = pd.read_csv(ANA / "revision_test_sd.csv").set_index("target").test_sd["CQI"]
    ax.axhline(sd, color="#999999", ls=":", lw=0.8, label="test-label SD")
    ax.set_xticks(range(4), LEVELS); ax.set_xlabel("Indoor training supervision"); ax.set_ylabel("CQI test RMSE")
    ax.set_title("(b) CQI vs. references")
    ax.legend(frameon=False, loc="upper left", handlelength=1.4)
    # (c) baseline degradation, all targets
    ax = axs[2]
    for k, t in enumerate(TARGETS):
        d = rep[rep.target == t].pivot(index="rep", columns="level", values="rmse")
        full = d["100%"].mean()
        mu, hw = zip(*[ci95((d[lv] - full) / full * 100) for lv in LEVELS])
        ax.errorbar(np.arange(4) + (k - 2) * 0.06, mu, yerr=hw, color=OK[k], marker="osd^v"[k], ms=3.2, capsize=1.5,
                    lw=0.9, label=t)
    ax.axhline(0, color="#999999", lw=0.6, ls=":")
    ax.set_xticks(range(4), LEVELS); ax.set_xlabel("Indoor training supervision")
    ax.set_ylabel("RMSE change (%)")
    ax.set_title("(c) Baseline vs. 100%")
    ax.legend(frameon=False, loc="upper left", ncol=1, handlelength=1.2)
    fig.tight_layout()
    fig.savefig(FIG / "fig_data_baselines.pdf", format="pdf", bbox_inches="tight")


def fig_diag_rerun():
    dg = pd.read_csv(RUN / "diagnostics.csv")
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.3), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axs[0]
    for k, lv in enumerate(LEVELS):
        for v, mk in [("A", "o"), ("B", "s")]:
            d = dg[(dg.level == lv) & (dg.variant == v)]
            ax.scatter(d.total_kl, d.cvae_best_epoch, s=14, marker=mk, color=OK[k], edgecolor="black", lw=0.3,
                       alpha=0.85, label=f"{v}, {lv}")
    z = dg[dg.active_units == 0]
    ax.scatter(z.total_kl, z.cvae_best_epoch, s=46, facecolor="none", edgecolor="black", lw=0.8,
               label="no active unit")
    ax.set_xscale("log"); ax.axvline(0.1, color="#999999", ls=":", lw=0.7)
    ax.set_xlabel("Total KL of the posterior (nats, log scale)"); ax.set_ylabel("Best cVAE epoch")
    ax.set_title("(a) Main design: latent use vs. training")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.36), fontsize=5.8, handletextpad=0.1, columnspacing=0.5)
    ax = axs[1]
    for k, (lv, col) in enumerate([("100", OK[0]), ("25", OK[2]), ("10", OK[1])]):
        q = pd.read_csv(SNAP / f"week5_raw_cvae_floorwise_quality_{lv}.csv")
        for t, mk in [("RSSI", "o"), ("RSRP", "^")]:
            z = q[(q.Target == t) & (q.Real_N > 0)]
            ax.scatter(z.Real_Mean, z.Synthetic_Mean, s=6 + 2 * z.Real_N, marker=mk, color=col, edgecolor="black",
                       lw=0.3, alpha=0.85, label=f"{lv}%, {t}")
    lo, hi = ax.get_xlim()
    ax.plot([lo, hi], [lo, hi], color="#999999", lw=0.7, ls="--")
    ax.set_xlabel("Real same-floor mean (dBm)"); ax.set_ylabel("Synthetic mean (dBm)")
    ax.set_title("(b) Pilot cVAE-A: synthetic vs. real, per floor")
    yl = ax.get_ylim(); ax.set_ylim(yl[0], yl[1] + 0.45 * (yl[1] - yl[0]))
    ax.legend(frameon=False, ncol=3, loc="upper left", fontsize=6, handletextpad=0.2)
    fig.tight_layout()
    fig.savefig(FIG / "fig_diag_rerun.pdf", format="pdf", bbox_inches="tight")


def fig_controls():
    m = pd.read_csv(CTL / "metrics.csv")
    rep = m[m.target == "CQI"].groupby(["level", "rep", "method"]).rmse.mean().unstack("method")
    arms = [("Copy", OK[6], "D"), ("Jitter", OK[4], "v"), ("cVAE-A mean", OK[5], "^"), ("cVAE-A", OK[0], "o"),
            ("cVAE-B", OK[1], "s")]
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.3), gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axs[0]
    for k, (a, col, mk) in enumerate(arms):
        mu, hw = [], []
        for lv in LEVELS:
            d = rep.loc[lv][a] - rep.loc[lv]["Baseline"]
            x = LEVELS.index(lv) + (k - 2) * 0.13
            ax.scatter(np.full(len(d), x), d, s=4, color=col, alpha=0.35, lw=0, marker=mk)
            mu_, hw_ = ci95(d); mu.append(mu_); hw.append(hw_)
        ax.errorbar(np.arange(4) + (k - 2) * 0.13, mu, yerr=hw, color=col, marker=mk, ms=3.8, capsize=2, lw=0,
                    elinewidth=1, mec="black", mew=0.4, label=a)
    ax.axhline(0, color="#999999", lw=0.6, ls=":")
    ax.set_xticks(range(4), LEVELS); ax.set_xlabel("Indoor training supervision")
    ax.set_ylabel("CQI RMSE change vs. baseline")
    ax.set_title("(a) Augmentation arms and controls (control run)")
    ax.legend(frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.02), fontsize=6, handletextpad=0.1,
              columnspacing=0.6)
    yl = ax.get_ylim(); ax.set_ylim(yl[0], yl[1] + 0.12 * (yl[1] - yl[0]))
    ax = axs[1]
    sub = pd.read_csv(ANA / "revision_subsets.csv")
    sub = sub[(sub.level == "100%") & (sub.method == "cVAE-A")]
    names = ["floors 1-9", "floor 0", "real walk-test only", "simulated file only"]
    y = np.arange(len(names))
    sr = pd.read_csv(ANA / "revision_subset_rows.csv")
    sr = sr[sr.level == "100%"]
    for k, (a, col, mk) in enumerate([("cVAE-A", OK[0], "o"), ("cVAE-A mean", OK[5], "^"), ("Copy", OK[6], "D")]):
        mu, hw = [], []
        for nm in names:
            d = sr[(sr.subset == nm) & (sr.method == a)].delta
            mu_, hw_ = ci95(d); mu.append(mu_); hw.append(hw_)
        ax.errorbar(mu, y + (k - 1) * 0.2, xerr=hw, color=col, marker=mk, ms=3.8, capsize=2, lw=0, elinewidth=1,
                    mec="black", mew=0.4, label=a)
    ax.axvline(0, color="#999999", lw=0.6, ls=":")
    nn = dict(zip(sr.subset, sr.n_nodes))
    ax.set_yticks(y, [f"{n} ({nn[n]})" for n in names]); ax.invert_yaxis()
    ax.set_xlabel("CQI RMSE change at 100%")
    ax.set_title("(b) Test-node subsets at 100% (control run)")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.02), fontsize=6, handletextpad=0.1,
              columnspacing=0.6)
    ax.set_ylim(len(names) - 0.5, -0.95)
    fig.tight_layout()
    fig.savefig(FIG / "fig_controls.pdf", format="pdf", bbox_inches="tight")


if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["data", "diag", "controls"]
    if "data" in which:
        fig_data_baselines()
    if "diag" in which:
        fig_diag_rerun()
    if "controls" in which:
        fig_controls()
    print("written:", which)
