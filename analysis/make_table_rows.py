"""Print LaTeX table rows from the recorded results, so that manuscript tables are copied
from computed values rather than typed by hand. Writes outputs/analysis/table_rows.tex.

Usage:  python3 analysis/q1_analysis.py && python3 analysis/make_table_rows.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SNAP = ROOT / "data" / "experiment_snapshot"
ANA = ROOT / "outputs" / "analysis"
LEVELS = ["100%", "50%", "25%", "10%"]
out = []


def f(x, d=3):
    return f"{x:.{d}f}".replace("-", "$-$")


# Table: CQI results per method and level
cmp_ = pd.read_csv(SNAP / "final_results" / "week7_integrated_cqi_comparison.csv")
names = {"Baseline": "Baseline (real only)", "Floor Jitter": "Gaussian jitter$^\\dagger$",
         "Floor IDW": "IDW$^\\dagger$", "Variant A - Raw RF cVAE": "cVAE-A (raw RF)",
         "Variant B - 10-PC cVAE": "cVAE-B (10-PC)"}
out.append("% ---- tab:cqi")
for lvl in LEVELS:
    sub = cmp_[cmp_.Data_Level == lvl]
    first = True
    for m, lab in names.items():
        r = sub[sub.Method == m].iloc[0]
        def ms(col):
            v = r[f"{col}_Mean"]
            s = r[f"{col}_Std"]
            return f(v) if pd.isna(s) else f"{f(v)} $\\pm$ {f(s)}"
        head = f"\\multirow{{5}}{{*}}{{{lvl.replace('%', '\\%')} ({int(r.Real_Train_N)})}}" if first else ""
        out.append(f"{head} & {lab} & {int(r.Total_Train_N)} & {ms('RMSE')} & {ms('MAE')} & {ms('R2')} \\\\")
        first = False
    out.append("\\midrule")

# Table: paired statistics, CQI RMSE and MAE
p = pd.read_csv(ANA / "paired_seed_analysis.csv")
out.append("% ---- tab:paired")
for lvl in LEVELS:
    for v in ["A", "B"]:
        cells = []
        for metric in ["RMSE", "MAE"]:
            r = p[(p.Data_Level == lvl) & (p.Variant == v) & (p.Target == "CQI") & (p.Metric == metric)].iloc[0]
            cells.append(f"{f(r.Delta_Mean)} & [{f(r.CI95_Low, 2)}, {f(r.CI95_High, 2)}] & {f(r.dz, 2)} & {f(r.p, 3)}")
        out.append(f"{lvl.replace('%', '\\%')} & {v} & " + " & ".join(cells) + " \\\\")

# Table: reproduction gap
g = pd.read_csv(ANA / "reproduction_gap.csv")
out.append("% ---- tab:repro")
for _, r in g.iterrows():
    out.append(f"{r.Target} & {f(r.R2)} & {f(r.Reproduced_R2)} $\\pm$ {f(r.Reproduced_R2_SD)} & "
               f"{f(r.RMSE, 2)} & {f(r.Reproduced_RMSE, 2)} $\\pm$ {f(r.Reproduced_RMSE_SD, 2)} & "
               f"{f(r.MAE, 2)} & {f(r.Reproduced_MAE, 2)} $\\pm$ {f(r.Reproduced_MAE_SD, 2)} \\\\")

# Table: composition + diagnostics
c = pd.read_csv(ANA / "augmentation_composition.csv").set_index("Data_Level")
lat = pd.read_csv(ANA / "latent_diagnostics.csv")
q = pd.read_csv(SNAP / "final_results" / "week7_quality_vs_downstream.csv")
out.append("% ---- tab:diag")
for lvl in LEVELS:
    cc = c.loc[lvl]
    for v in ["A", "B"]:
        l = lat[(lat.Variant == v) & (lat.Data_Level == lvl)].iloc[0]
        qq = q[(q.Data_Level == lvl) & (q.Variant.str.startswith(v))].iloc[0]
        lead = (f"\\multirow{{2}}{{*}}{{{lvl.replace('%', '\\%')}}} & \\multirow{{2}}{{*}}{{{int(cc.Real_Train_N)}/{int(cc.Source_Nodes_Floors_1_9)}}} & "
                f"\\multirow{{2}}{{*}}{{{int(cc.Synthetic_N)}}} & \\multirow{{2}}{{*}}{{{cc.Synthetic_per_Source_Node:.1f}}}") if v == "A" else " & & &"
        out.append(f"{lead} & {v} & {l.Epochs_Run} ({l.Best_Epoch}) & {f(l.Best_Val_Total)} & {f(l.Total_KL)} & "
                   f"{l.Active_Units} & {f(qq.Mean_Std_Ratio)} \\\\")
    out.append("\\midrule")

(ANA / "table_rows.tex").write_text("\n".join(out) + "\n")
print("\n".join(out))
