"""Result figures for the manuscript, generated only from recorded results.

Inputs: data/experiment_snapshot/ (read-only copy of the experiment repository's results)
        outputs/analysis/ (written by analysis/q1_analysis.py; run that first)
Outputs: manuscript/figures/fig_*.pdf (vector)

Usage:  python3 analysis/q1_analysis.py && python3 analysis/figures/make_figures.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SNAP = ROOT / "data" / "experiment_snapshot"
ANA = ROOT / "outputs" / "analysis"
FIG = ROOT / "manuscript" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

LEVELS = ["100%", "50%", "25%", "10%"]
X = np.arange(len(LEVELS))
TARGETS = ["RSSI", "RSRP", "RSRQ", "SNR", "CQI"]
# Okabe-Ito colour-blind-safe palette; markers also differ so figures read in greyscale.
C = {"base": "#000000", "A": "#0072B2", "B": "#D55E00", "jit": "#009E73", "idw": "#CC79A7", "grey": "#999999"}

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.1,
})
ONE_COL = 3.45  # inches, IEEE single column


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", format="pdf", bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ Fig. 2 baseline degradation + reproduction gap
deg = pd.read_csv(ANA / "baseline_degradation.csv")
gap = pd.read_csv(ANA / "reproduction_gap.csv")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.3), gridspec_kw={"width_ratios": [1.25, 1]})
styles = {"RSSI": ("#0072B2", "o"), "RSRP": ("#56B4E9", "s"), "RSRQ": ("#009E73", "^"),
          "SNR": ("#E69F00", "v"), "CQI": ("#D55E00", "D")}
for t in TARGETS:
    d = deg[deg.Target == t].set_index("Data_Level").loc[LEVELS]
    ref = d.loc["100%", "RMSE_Mean"]
    col, mk = styles[t]
    ax1.errorbar(X, 100 * (d.RMSE_Mean / ref - 1), yerr=100 * d.RMSE_Std / ref, color=col, marker=mk,
                 ms=3.5, capsize=2, label=t)
ax1.axhline(0, color=C["grey"], lw=0.6, ls=":")
ax1.set_xticks(X, [f"{l}\n(n={n})" for l, n in zip(LEVELS, [268, 134, 67, 27])])
ax1.set_xlabel("Indoor training supervision (real labelled nodes)")
ax1.set_ylabel("Test RMSE change vs. 100% (%)")
ax1.set_title("(a) Baseline degradation, mean $\\pm$ SD over 3 XGBoost seeds")
ax1.legend(ncol=2, frameon=False, loc="upper left")
w = 0.36
xi = np.arange(len(TARGETS))
ax2.bar(xi - w / 2, gap.R2, w, color="white", edgecolor="black", hatch="///", label="Published v8 (9-seed ensemble)")
ax2.bar(xi + w / 2, gap.Reproduced_R2, w, yerr=gap.Reproduced_R2_SD, capsize=2, color=C["A"],
        label="Reproduced, 100% (single model, 3 seeds)")
ax2.set_xticks(xi, TARGETS)
ax2.set_ylabel("Test $R^2$")
ax2.set_title("(b) Reproduced vs. published Graph-XGB")
ax2.set_ylim(0, 1.0)
ax2.legend(frameon=False, loc="upper right", fontsize=6.5)
fig.tight_layout()
save(fig, "fig_baseline")

# ------------------------------------------------------------------ Fig. 3 CQI paired effects with per-seed values
master = pd.read_csv(SNAP / "downstream_evaluation" / "week6_master_downstream_results.csv")
paired = pd.read_csv(ANA / "paired_seed_analysis.csv")
power = pd.read_csv(ANA / "power_mde_cqi_rmse.csv")
conv = pd.read_csv(SNAP / "augmentation" / "week4_floor_balanced_cqi_improvement.csv")
fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.5), sharex=True)
for ax, metric, unit in [(axes[0], "RMSE", "$\\Delta$ CQI RMSE"), (axes[1], "MAE", "$\\Delta$ CQI MAE")]:
    for k, (tag, name) in enumerate([("A", "Variant A (raw RF)"), ("B", "Variant B (10-PC)")]):
        off = -0.12 if tag == "A" else 0.12
        mk = "o" if tag == "A" else "s"
        for i, lvl in enumerate(LEVELS):
            meth = "Variant A - Raw RF cVAE" if tag == "A" else "Variant B - 10-PC cVAE"
            a = master[(master.Data_Level == lvl) & (master.Method == meth) & (master.Target == "CQI")].sort_values("Seed")
            b = master[(master.Data_Level == lvl) & (master.Method == "Baseline") & (master.Target == "CQI")].sort_values("Seed")
            dd = a[metric].to_numpy() - b[metric].to_numpy()
            ax.scatter(np.full(3, i + off), dd, s=7, color=C[tag], alpha=0.45, marker=mk, lw=0)
        r = paired[(paired.Target == "CQI") & (paired.Metric == metric) & (paired.Variant == tag)].set_index("Data_Level").loc[LEVELS]
        ax.errorbar(X + off, r.Delta_Mean, yerr=[r.Delta_Mean - r.CI95_Low, r.CI95_High - r.Delta_Mean],
                    fmt=mk, color=C[tag], ms=4, capsize=2, label=f"{name}: mean, 95% CI")
    for aug, col, mk, lab in [("Floor_Jitter_200", C["jit"], "^", "Gaussian jitter (1 run)"),
                              ("Floor_IDW_200", C["idw"], "v", "IDW (1 run)")]:
        c = conv[conv.Augmentation == aug].set_index("Data_Level").loc[LEVELS]
        ax.scatter(X, c[f"Delta_{metric}"], color=col, marker=mk, s=16, zorder=3, label=lab, edgecolor="black", lw=0.3)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_ylabel(f"{unit} (augmented $-$ baseline)")
    ax.set_xticks(X, LEVELS)
    ax.set_xlabel("Indoor training supervision")
if True:
    ax = axes[0]
    mdeA = power[power.Variant == "A"].set_index("Data_Level").loc[LEVELS].MDE_RMSE
    ax.fill_between(X, -mdeA, mdeA, color=C["grey"], alpha=0.15, lw=0, label="Variant A MDE ($n{=}3$, 80% power)")
axes[0].set_title("(a) CQI RMSE; below 0 = augmentation helps")
axes[1].set_title("(b) CQI MAE; one step = 1/58 CQI unit")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.12))
fig.tight_layout(rect=(0, 0.08, 1, 1))
save(fig, "fig_cqi_effects")

# ------------------------------------------------------------------ Fig. 4 cross-target heatmap
fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.0), sharey=True)
rm = paired[paired.Metric == "RMSE"]
vmax = 12
for ax, tag, title in [(axes[0], "A", "(a) Variant A, raw RF space"), (axes[1], "B", "(b) Variant B, 10-PC space")]:
    sub = rm[rm.Variant == tag]
    M = sub.pivot(index="Data_Level", columns="Target", values="Rel_Change_Pct").loc[LEVELS, TARGETS]
    P = sub.pivot(index="Data_Level", columns="Target", values="p").loc[LEVELS, TARGETS]
    im = ax.imshow(M.to_numpy(), cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    for i in range(len(LEVELS)):
        for j in range(len(TARGETS)):
            v = M.iat[i, j]
            star = "*" if P.iat[i, j] < 0.05 else ""
            ax.text(j, i, f"{v:+.1f}{star}", ha="center", va="center", fontsize=6.5,
                    color="white" if abs(v) > 7 else "black")
    ax.set_xticks(range(len(TARGETS)), TARGETS)
    ax.set_yticks(range(len(LEVELS)), LEVELS)
    ax.set_title(title)
    for s in ax.spines.values():
        s.set_visible(False)
axes[0].set_ylabel("Supervision")
cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
cb.set_label("RMSE change vs. matched\nbaseline (%), blue = better")
save(fig, "fig_cross_target")

# ------------------------------------------------------------------ Fig. 5 synthetic-data diagnostics
comp = pd.read_csv(ANA / "augmentation_composition.csv").set_index("Data_Level").loc[LEVELS]
lat = pd.read_csv(ANA / "latent_diagnostics.csv")
qual = pd.read_csv(SNAP / "final_results" / "week7_quality_vs_downstream.csv")
fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(7.1, 2.3))
a1.bar(X - 0.2, comp.Source_Nodes_Floors_1_9, 0.4, color=C["grey"], label="Real source nodes (floors 1-9)")
a1.set_ylabel("Real source nodes, floors 1-9 (bars)")
a1.set_xticks(X, LEVELS)
a1b = a1.twinx()
a1b.spines["right"].set_visible(True)
a1b.plot(X + 0.2, comp.Synthetic_per_Source_Node, "k^-", ms=4, label="Synthetic rows per source node")
a1b.set_ylabel("Synthetic rows per source (line)")
for i, v in enumerate(comp.Synthetic_per_Source_Node):
    a1b.annotate(f"{v:.0f}", (i + 0.2, v), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=6.5)
a1.set_title("(a) Composition")
h1, l1 = a1.get_legend_handles_labels(); h2, l2 = a1b.get_legend_handles_labels()

a1b.set_ylim(0, 160)
for tag, mk in [("A", "o"), ("B", "s")]:
    q = qual[qual.Variant.str.startswith(tag)].set_index("Data_Level").loc[LEVELS]
    a2.errorbar(X, q.Mean_Std_Ratio, yerr=[q.Mean_Std_Ratio - q.Min_Std_Ratio, q.Max_Std_Ratio - q.Mean_Std_Ratio],
                fmt=mk + "-", color=C[tag], ms=4, capsize=2, label=f"Variant {tag}")
    l = lat[lat.Variant == tag].set_index("Data_Level").loc[LEVELS]
    a3.plot(X, l.Total_KL, mk + "-", color=C[tag], ms=4, label=f"Variant {tag}: total KL")
    for i, au in enumerate(l.Active_Units):
        a3.annotate(str(au), (i, l.Total_KL.iat[i]), textcoords="offset points",
                    xytext=(5 if tag == "A" else -5, 4), fontsize=6.5, color=C[tag])
a2.axhline(1, color=C["grey"], ls=":", lw=0.8)
a2.set_xticks(X, LEVELS); a2.set_ylabel("Synthetic/real SD ratio")
a2.set_title("(b) Synthetic variability")
a2.legend(frameon=False)
a3.set_xticks(X, LEVELS); a3.set_ylabel("Mean KL per sample (nats)")
a3.set_title("(c) Latent use (active units of 8)")
a3.legend(frameon=False)
for a in (a1, a2, a3):
    a.set_xlabel("Indoor training supervision")
fig.tight_layout()
save(fig, "fig_diagnostics")
print("figures written to", FIG)
