"""Statistics and figure for the independent-replicate re-run (analysis/rerun/run_resampled.py).

Unit of analysis: the replicate r (subset, encoder, PCA, cVAE and generation seed 42 + r).
Each replicate's metric is the mean over the five XGBoost seeds, so every test is paired over
R = 10 replicates. Holm correction runs over all 160 tests (4 levels x 4 methods x 5 targets x
2 metrics). A two-level paired bootstrap (replicates and the 58 test nodes resampled together) gives an
interval for CQI RMSE that includes both replicate and test-set uncertainty.

Inputs:  outputs/rerun/metrics.csv, predictions_cqi.csv, diagnostics.csv
Outputs: outputs/analysis/rerun_paired_stats.csv, rerun_cqi_bootstrap.csv,
         rerun_baseline.csv, rerun_diagnostics_summary.csv, manuscript/figures/fig_rerun.pdf

Usage:  python3 analysis/rerun/analyse_rerun.py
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
RUN = ROOT / "outputs" / "rerun"
ANA = ROOT / "outputs" / "analysis"
FIG = ROOT / "manuscript" / "figures"
ANA.mkdir(parents=True, exist_ok=True)

LEVELS = ["100%", "50%", "25%", "10%"]
TARGETS = ["RSSI", "RSRP", "RSRQ", "SNR", "CQI"]
METHODS = ["cVAE-A", "cVAE-B", "cVAE-A capped", "cVAE-B capped"]


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for i, idx in enumerate(order):
        run = max(run, min(1.0, (len(p) - i) * p[idx]))
        adj[idx] = run
    return adj


m = pd.read_csv(RUN / "metrics.csv")
rep = m.groupby(["level", "rep", "method", "target"])[["rmse", "mae", "r2"]].mean().reset_index()

# ------------------------------------------------------------------ baseline per level
base = rep[rep.method == "Baseline"].groupby(["level", "target"])[["rmse", "mae", "r2"]].agg(["mean", "std"])
base.columns = ["_".join(c) for c in base.columns]
base.reset_index().to_csv(ANA / "rerun_baseline.csv", index=False)

# ------------------------------------------------------------------ paired replicate-level tests
rows = []
for (lv, t), g in rep.groupby(["level", "target"]):
    b = g[g.method == "Baseline"].set_index("rep")
    for meth in METHODS:
        a = g[g.method == meth].set_index("rep")
        for met in ["rmse", "mae"]:
            d = (a[met] - b[met]).dropna()
            n = len(d)
            ci = stats.t.interval(0.95, n - 1, d.mean(), stats.sem(d))
            w = stats.wilcoxon(d).pvalue if (d != 0).any() else 1.0
            rows.append(dict(level=lv, target=t, method=meth, metric=met, n=n, base_mean=b[met].mean(),
                             delta=d.mean(), rel_pct=100 * d.mean() / b[met].mean(), ci_lo=ci[0], ci_hi=ci[1],
                             p_t=stats.ttest_1samp(d, 0).pvalue, p_wilcoxon=w, d_z=d.mean() / d.std(ddof=1),
                             n_improved=int((d < 0).sum())))
st = pd.DataFrame(rows)
st["p_holm_all"] = holm(st.p_t)
cqi = st.target == "CQI"
st.loc[cqi, "p_holm_cqi"] = holm(st.loc[cqi, "p_t"])
st.to_csv(ANA / "rerun_paired_stats.csv", index=False)

# ------------------------------------------------------------------ two-level bootstrap (CQI RMSE)
# Each draw resamples the 10 replicates and, independently, the 58 test nodes (one node resample
# shared by all replicates and methods in that draw). For each drawn replicate the RMSE is computed per
# XGBoost seed on the drawn nodes and averaged over seeds, as for the replicate metric; the statistic is
# the mean over drawn replicates of the paired difference, i.e. the same quantity as the Delta column.
pr = pd.read_csv(RUN / "predictions_cqi.csv")
pr["se"] = (pr.pred - pr.y) ** 2
rng = np.random.default_rng(2026)
B = 4000
brow = []
for lv in LEVELS:
    sub = pr[pr.level == lv]
    cube = {}
    for meth in ["Baseline"] + METHODS:
        c = sub[sub.method == meth].pivot_table(index=["rep", "xgb_seed"], columns="node", values="se")
        cube[meth] = c.values.reshape(len(c.index.levels[0]), len(c.index.levels[1]), c.shape[1])
    R_, S_, N_ = cube["Baseline"].shape
    reps = rng.integers(0, R_, size=(B, R_))
    w = rng.multinomial(N_, np.full(N_, 1 / N_), size=B) / N_          # node weights, B x N
    def rmse(cb):  # -> B x R_ (replicates in their original order), seed-averaged RMSE on drawn nodes
        return np.sqrt(np.einsum("rsn,bn->brs", cb, w)).mean(2)
    rb = rmse(cube["Baseline"])
    for meth in METHODS:
        d = rmse(cube[meth]) - rb                                        # B x R_
        diff = np.take_along_axis(d, reps, 1).mean(1)
        point = (np.sqrt(cube[meth].mean(2)).mean(1) - np.sqrt(cube["Baseline"].mean(2)).mean(1)).mean()
        brow.append(dict(level=lv, method=meth, delta_rmse=point,
                         boot_lo=np.percentile(diff, 2.5), boot_hi=np.percentile(diff, 97.5),
                         p_boot_two_sided=min(1.0, 2 * min((diff >= 0).mean(), (diff <= 0).mean()))))
pd.DataFrame(brow).to_csv(ANA / "rerun_cqi_bootstrap.csv", index=False)

# ------------------------------------------------------------------ diagnostics summary
dg = pd.read_csv(RUN / "diagnostics.csv")
ds = dg.groupby(["level", "variant"]).agg(
    au_mean=("active_units", "mean"), au_min=("active_units", "min"), au_max=("active_units", "max"),
    collapsed=("active_units", lambda s: int((s == 0).sum())), kl_median=("total_kl", "median"),
    sd_ratio_mean=("sd_ratio", "mean"), sd_ratio_min=("sd_ratio", "min"), epochs_mean=("cvae_epochs", "mean"))
ds.reset_index().to_csv(ANA / "rerun_diagnostics_summary.csv", index=False)
comp = m[m.method == "cVAE-A"].drop_duplicates(["level", "rep"]).groupby("level")[["n_syn", "n_src"]].agg(["mean", "min", "max"])
comp.columns = ["_".join(c) for c in comp.columns]
comp.reset_index().to_csv(ANA / "rerun_composition.csv", index=False)

# ------------------------------------------------------------------ figure
plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.1,
})
COL = {"cVAE-A": "#0072B2", "cVAE-B": "#D55E00", "cVAE-A capped": "#56B4E9", "cVAE-B capped": "#E69F00"}
MK = {"cVAE-A": "o", "cVAE-B": "s", "cVAE-A capped": "^", "cVAE-B capped": "v"}
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.6), gridspec_kw={"width_ratios": [1.15, 1]})
cq = rep[rep.target == "CQI"]
off = np.linspace(-0.3, 0.3, len(METHODS))
for k, meth in enumerate(METHODS):
    for i, lv in enumerate(LEVELS):
        g = cq[cq.level == lv]
        d = (g[g.method == meth].set_index("rep").rmse - g[g.method == "Baseline"].set_index("rep").rmse)
        x = i + off[k]
        ax1.scatter(np.full(len(d), x) + rng.uniform(-0.03, 0.03, len(d)), d, s=5, color=COL[meth], alpha=0.45,
                    marker=MK[meth], lw=0)
        s = st[(st.level == lv) & (st.method == meth) & (st.target == "CQI") & (st.metric == "rmse")].iloc[0]
        ax1.errorbar(x, s.delta, yerr=[[s.delta - s.ci_lo], [s.ci_hi - s.delta]], color=COL[meth], marker=MK[meth],
                     ms=4, capsize=2, mec="black", mew=0.4, label=meth if i == 0 else None)
ax1.axhline(0, color="#999999", lw=0.6, ls=":")
ax1.set_xticks(range(len(LEVELS)), LEVELS)
ax1.set_xlabel("Indoor training supervision")
ax1.set_ylabel("CQI RMSE change vs. baseline")
ax1.set_title("(a) CQI, 10 independent replicates")
ax1.legend(ncol=2, frameon=False, loc="upper left", handletextpad=0.3, columnspacing=0.8)
lo_, hi_ = ax1.get_ylim()
ax1.set_ylim(lo_, hi_ + 0.30 * (hi_ - lo_))  # room for the legend above the data

# (b) heatmap of relative RMSE change, rows = method x level, cols = target
lab, M, P = [], [], []
for meth in ["cVAE-A", "cVAE-B"]:
    for lv in LEVELS:
        r = st[(st.method == meth) & (st.level == lv) & (st.metric == "rmse")].set_index("target").loc[TARGETS]
        M.append(r.rel_pct.values); P.append(r.p_holm_all.values); lab.append(f"{meth[-1]} {lv}")
M, P = np.array(M), np.array(P)
lim = np.nanmax(np.abs(M))
im = ax2.imshow(M, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        star = "*" if P[i, j] < 0.05 else ""
        ax2.text(j, i, f"{M[i, j]:+.1f}{star}", ha="center", va="center", fontsize=6,
                 color="white" if abs(M[i, j]) > 0.6 * lim else "black")
ax2.set_xticks(range(len(TARGETS)), TARGETS)
ax2.set_yticks(range(len(lab)), lab)
ax2.axhline(3.5, color="black", lw=0.6)
ax2.set_title("(b) RMSE change (%), all targets")
cb = fig.colorbar(im, ax=ax2, fraction=0.05, pad=0.02)
cb.set_label("% vs. baseline (blue = better)", fontsize=7)
fig.tight_layout()
fig.savefig(FIG / "fig_rerun.pdf", format="pdf", bbox_inches="tight")
print("written: rerun stats, bootstrap, diagnostics, fig_rerun.pdf")

# ------------------------------------------------------------------ LaTeX rows for tab:rerun (copied into results.tex)
bs = pd.read_csv(ANA / "rerun_cqi_bootstrap.csv").set_index(["level", "method"])
bl = base.reset_index().set_index(["level", "target"])
lines = []
for lv in LEVELS:
    first = True
    for meth in METHODS:
        s = st[(st.level == lv) & (st.method == meth) & (st.target == "CQI") & (st.metric == "rmse")].iloc[0]
        b = bs.loc[(lv, meth)]
        head = (f"\\multirow{{4}}{{*}}{{{lv.replace('%', chr(92) + '%')} ({bl.loc[(lv, 'CQI'), 'rmse_mean']:.3f})}}"
                if first else "")
        f = lambda v: f"{v:+.3f}".replace("-", "$-$")
        p = f"{s.p_t:.3f}" if s.p_t >= 0.001 else "$<$0.001"
        rel = f"{s.rel_pct:+.1f}".replace("-", "$-$")
        lines.append(f"{head} & {meth} & {f(s.delta)} [{f(s.ci_lo)}, {f(s.ci_hi)}] & {rel} & {p} & "
                     f"{s.p_holm_cqi:.3f} & {s.n_improved}/10 & [{f(b.boot_lo)}, {f(b.boot_hi)}] \\\\")
        first = False
    lines.append("\\midrule")
(ANA / "rerun_table_rows.tex").write_text("\n".join(lines[:-1]) + "\n")
