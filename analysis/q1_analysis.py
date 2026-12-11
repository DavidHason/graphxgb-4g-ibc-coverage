"""Re-analysis of the recorded Graph-XGB limited-supervision augmentation results.

Reads only the read-only snapshot in data/experiment_snapshot/ (SHA-256 manifest in
SHA256SUMS) and writes derived tables to outputs/analysis/. No experiment is re-run and
no value is typed by hand, except the published Graph-XGB (v8) test metrics, which are
copied from Table 1 and Table 2 of Rudd et al., LNCS 17175 (doi 10.1007/978-981-92-6910-5_2).

Usage:  python3 analysis/q1_analysis.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
SNAP = ROOT / "data" / "experiment_snapshot"
OUT = ROOT / "outputs" / "analysis"
OUT.mkdir(parents=True, exist_ok=True)

LEVELS = ["100%", "50%", "25%", "10%"]
TARGETS = ["RSSI", "RSRP", "RSRQ", "SNR", "CQI"]
METHODS = {"Variant A - Raw RF cVAE": "A", "Variant B - 10-PC cVAE": "B"}
N_TEST = 58  # fixed internal test partition (README of the experiment repository)

# Published Graph-XGB (v8, 9-seed meta-ensemble) test metrics: Tables 1-2 of the LNCS paper.
PUBLISHED = pd.DataFrame(
    {
        "Target": TARGETS,
        "R2": [0.759, 0.770, 0.268, 0.146, 0.195],
        "MAE": [5.16, 4.62, 1.27, 4.76, 2.33],
        "RMSE": [6.43, 6.36, 1.70, 6.06, 2.86],
    }
)


def holm(pvals: np.ndarray) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (step-down, monotone)."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def mde_dz(n: int, alpha: float = 0.05, power: float = 0.80) -> float:
    """Smallest standardised paired effect |d_z| a two-sided paired t-test detects with the given power."""
    df = n - 1
    tcrit = stats.t.ppf(1 - alpha / 2, df)
    lo, hi = 0.01, 50.0
    for _ in range(200):
        mid = (lo + hi) / 2
        nc = mid * np.sqrt(n)
        pw = 1 - stats.nct.cdf(tcrit, df, nc) + stats.nct.cdf(-tcrit, df, nc)
        lo, hi = (mid, hi) if pw < power else (lo, mid)
    return hi


# ---------------------------------------------------------------- 1. paired seed analysis
master = pd.read_csv(SNAP / "downstream_evaluation" / "week6_master_downstream_results.csv")
rows = []
for level in LEVELS:
    base = master[(master.Data_Level == level) & (master.Method == "Baseline")]
    for method, tag in METHODS.items():
        aug = master[(master.Data_Level == level) & (master.Method == method)]
        for target in TARGETS:
            b = base[base.Target == target].set_index("Seed").sort_index()
            a = aug[aug.Target == target].set_index("Seed").sort_index()
            assert list(a.index) == list(b.index) == [42, 52, 62]
            for metric in ["RMSE", "MAE", "R2"]:
                d = (a[metric] - b[metric]).to_numpy()
                n = len(d)
                mean, sd = d.mean(), d.std(ddof=1)
                se = sd / np.sqrt(n)
                tcrit = stats.t.ppf(0.975, n - 1)
                if sd > 0:
                    t, p = stats.ttest_rel(a[metric], b[metric])
                else:
                    t, p = (np.inf if mean != 0 else 0.0), (0.0 if mean != 0 else 1.0)
                rows.append(
                    dict(
                        Data_Level=level, Variant=tag, Target=target, Metric=metric, N=n,
                        Baseline_Mean=b[metric].mean(), Baseline_SD=b[metric].std(ddof=1),
                        Aug_Mean=a[metric].mean(), Delta_Mean=mean, Delta_SD=sd,
                        CI95_Low=mean - tcrit * se, CI95_High=mean + tcrit * se,
                        Rel_Change_Pct=100 * mean / b[metric].mean() if metric != "R2" else np.nan,
                        dz=mean / sd if sd > 0 else np.nan, t=t, p=p,
                    )
                )
paired = pd.DataFrame(rows)
cqi = paired.Target == "CQI"
paired.loc[cqi, "p_Holm_CQI_family"] = holm(paired.loc[cqi, "p"].to_numpy())
paired["p_Holm_all"] = holm(paired["p"].to_numpy())
paired.to_csv(OUT / "paired_seed_analysis.csv", index=False)

# CQI MAE on a 58-node test set with integer-valued CQI labels and (as recorded) integer
# predictions moves in steps of 1/58; express MAE differences as summed absolute CQI units.
cqi_mae = paired[(paired.Target == "CQI") & (paired.Metric == "MAE")].copy()
cqi_mae["Delta_Abs_CQI_Units_per_TestSet"] = cqi_mae.Delta_Mean * N_TEST
cqi_mae[["Data_Level", "Variant", "Delta_Mean", "Delta_Abs_CQI_Units_per_TestSet", "p"]].to_csv(
    OUT / "cqi_mae_resolution.csv", index=False
)
mae_vals = master[master.Target == "CQI"].MAE.to_numpy() * N_TEST
mae_integer_share = float(np.mean(np.isclose(mae_vals, np.round(mae_vals), atol=1e-3)))

# Power: minimum detectable effect with n = 3 seeds, expressed in RMSE units per level.
mde = mde_dz(3)
power_rows = []
for level in LEVELS:
    for tag in ["A", "B"]:
        r = paired[(paired.Data_Level == level) & (paired.Variant == tag)
                   & (paired.Target == "CQI") & (paired.Metric == "RMSE")].iloc[0]
        power_rows.append(dict(Data_Level=level, Variant=tag, MDE_dz=mde,
                               Delta_SD=r.Delta_SD, MDE_RMSE=mde * r.Delta_SD,
                               MDE_RMSE_Pct=100 * mde * r.Delta_SD / r.Baseline_Mean,
                               Observed_Delta=r.Delta_Mean))
pd.DataFrame(power_rows).to_csv(OUT / "power_mde_cqi_rmse.csv", index=False)

# ---------------------------------------------------------------- 2. sign consistency
sign_rows = []
for level in LEVELS:
    for tag in ["A", "B"]:
        sub = paired[(paired.Data_Level == level) & (paired.Variant == tag) & (paired.Metric == "RMSE")]
        sign_rows.append(dict(Data_Level=level, Variant=tag,
                              Targets_Improved=int((sub.Delta_Mean < 0).sum()),
                              Targets_Worse=int((sub.Delta_Mean > 0).sum()),
                              Mean_Rel_RMSE_Change_Pct=float(sub.Rel_Change_Pct.mean())))
pd.DataFrame(sign_rows).to_csv(OUT / "cross_target_sign_consistency.csv", index=False)

# ---------------------------------------------------------------- 3. augmentation composition
bal = pd.read_csv(SNAP / "final_results" / "week7_augmentation_balance_summary.csv")
jit = bal[bal.Augmentation == "Floor_Jitter_200"].set_index("Data_Level")
qual = pd.read_csv(SNAP / "final_results" / "week7_quality_vs_downstream.csv")
comp_rows = []
for level in LEVELS:
    q = qual[qual.Data_Level == level].iloc[0]
    src = int(jit.loc[level, "Real"])          # real training nodes on the augmented floors 1-9
    syn = int(q.Synthetic_N)                    # cVAE synthetic rows (same for A and B)
    real = int(q.Real_Train_N)
    assert syn == int(jit.loc[level, "Synthetic"])
    comp_rows.append(dict(Data_Level=level, Real_Train_N=real, Source_Nodes_Floors_1_9=src,
                          Real_Nodes_Floors_0_10=real - src, Synthetic_N=syn,
                          Floors_Without_Source=int(jit.loc[level, "Incomplete_Floors"]),
                          Synthetic_per_Source_Node=syn / src, Synthetic_to_Real=syn / real,
                          Synthetic_Share_of_Training=syn / (syn + real)))
comp = pd.DataFrame(comp_rows)
comp.to_csv(OUT / "augmentation_composition.csv", index=False)

# ---------------------------------------------------------------- 4. latent-space diagnostics
lat_rows = []
for tag, stem in [("A", "raw_cvae"), ("B", "pc_cvae")]:
    for level in LEVELS:
        s = level.rstrip("%")
        mu = np.load(SNAP / "cvae" / f"week5_{stem}_latent_mu_{s}.npy")
        lv = np.load(SNAP / "cvae" / f"week5_{stem}_latent_logvar_{s}.npy")
        kl_dim = 0.5 * (mu**2 + np.exp(lv) - lv - 1).mean(axis=0)   # mean KL per latent dimension
        au = int((mu.var(axis=0, ddof=0) > 0.01).sum())              # active units (Burda et al. criterion)
        hist = pd.read_csv(SNAP / "cvae" / f"week5_{stem}_training_history_{s}.csv")
        best = hist.loc[hist.Val_Total.idxmin()]
        lat_rows.append(dict(Variant=tag, Data_Level=level, N_Encoded=mu.shape[0],
                             Latent_Dim=mu.shape[1], Total_KL=float(kl_dim.sum()),
                             Max_KL_Dim=float(kl_dim.max()), Active_Units=au,
                             Epochs_Run=int(hist.Epoch.max()), Best_Epoch=int(best.Epoch),
                             Best_Val_Total=float(best.Val_Total),
                             Best_Val_Recon=float(best.Val_Reconstruction),
                             Best_Val_KL=float(best.Val_KL)))
latent = pd.DataFrame(lat_rows)
latent.to_csv(OUT / "latent_diagnostics.csv", index=False)

# ---------------------------------------------------------------- 5. fidelity per RF target (Variant A)
fid = pd.read_csv(SNAP / "cvae" / "week5_raw_cvae_distribution_all_levels.csv")
fid["Std_Mean_Shift"] = fid.Mean_Difference / fid.Real_Std
fid[["Data_Level", "Target", "Real_Mean", "Synthetic_Mean", "Std_Ratio", "Range_Ratio",
     "Std_Mean_Shift"]].to_csv(OUT / "variant_a_fidelity_by_target.csv", index=False)

# ---------------------------------------------------------------- 6. association: diagnostics vs CQI effect
assoc = qual[["Data_Level", "Variant", "Mean_Std_Ratio", "Best_Val_Loss", "Delta_RMSE"]].copy()
assoc["Source_Nodes"] = assoc.Data_Level.map(comp.set_index("Data_Level").Source_Nodes_Floors_1_9)
assoc["Synthetic_per_Source"] = assoc.Data_Level.map(comp.set_index("Data_Level").Synthetic_per_Source_Node)
assoc.to_csv(OUT / "diagnostics_vs_cqi_effect.csv", index=False)
spear = []
for col in ["Mean_Std_Ratio", "Source_Nodes", "Synthetic_per_Source"]:
    rho, p = stats.spearmanr(assoc[col], assoc.Delta_RMSE)
    spear.append(dict(Variable=col, Spearman_rho=rho, p=p, n=len(assoc)))
pd.DataFrame(spear).to_csv(OUT / "spearman_diagnostics_vs_cqi_delta_rmse.csv", index=False)

# ---------------------------------------------------------------- 7. reproduction gap
base_sum = pd.read_csv(SNAP / "final_results" / "week7_baseline_summary.csv")
full = base_sum[base_sum.Data_Level == "100%"].set_index("Target")
gap = PUBLISHED.set_index("Target").copy()
for m in ["R2", "MAE", "RMSE"]:
    gap[f"Reproduced_{m}"] = full[f"{m}_Mean"]
    gap[f"Reproduced_{m}_SD"] = full[f"{m}_Std"]
gap.reset_index().to_csv(OUT / "reproduction_gap.csv", index=False)

# ---------------------------------------------------------------- 8. baseline degradation curve
deg = base_sum.copy()
ref = deg[deg.Data_Level == "100%"].set_index("Target")
deg["RMSE_Rel_to_100_Pct"] = deg.apply(lambda r: 100 * (r.RMSE_Mean / ref.loc[r.Target, "RMSE_Mean"] - 1), axis=1)
deg.to_csv(OUT / "baseline_degradation.csv", index=False)

# ---------------------------------------------------------------- 9. alternative split protocols (baseline only)
split = pd.read_csv(SNAP / "limited_data" / "week3_split_level_results.csv")
split[split.Target == "CQI"].to_csv(OUT / "baseline_alternative_splits_cqi.csv", index=False)

# ---------------------------------------------------------------- summary printout
pd.set_option("display.width", 200)
print("Minimum detectable |d_z| (n=3, alpha=.05, power=.80):", round(mde, 2))
print("Share of CQI MAE values that are integer multiples of 1/58:", mae_integer_share)
print(paired[(paired.Target == "CQI")][["Data_Level", "Variant", "Metric", "Delta_Mean", "CI95_Low",
                                       "CI95_High", "dz", "p", "p_Holm_CQI_family"]].round(4).to_string())
print(paired[paired.p < 0.05][["Data_Level", "Variant", "Target", "Metric", "Delta_Mean", "p", "p_Holm_all"]]
      .round(4).to_string())
print(pd.read_csv(OUT / "power_mde_cqi_rmse.csv").round(3).to_string())
print(pd.read_csv(OUT / "cross_target_sign_consistency.csv").round(2).to_string())
print(comp.round(3).to_string())
print(latent.round(3).to_string())
print(pd.read_csv(OUT / "spearman_diagnostics_vs_cqi_delta_rmse.csv").round(3).to_string())
print(gap.round(3).to_string())
print(cqi_mae.round(3).to_string())
print(split[split.Target == "CQI"].round(3).to_string())
