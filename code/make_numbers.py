"""Generate manuscript/generated/numbers.tex (macros) and table bodies from results/.
Usage: make_numbers.py OUTDIR"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from analyze_v2 import summary, metrics

import pipeline as P
R = P.RES; OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
IND = ["RSSI", "RSRP", "RSRQ", "SNR", "CQI"]
M = {}


def f2(x, n=2):
    return f"{x:.{n}f}"


def pct(x):
    return f"{100 * x:.0f}\\%"


# CQI class boundaries and label reliability of neighbouring walk-test rows
_e = P.SCHEMES["3class"]["edges"]
M["binsPoor"] = f"0--{_e[0]}"; M["binsMed"] = f"{_e[0] + 1}--{_e[1]}"; M["binsGood"] = f"{_e[1] + 1}--15"
_rel = pd.read_csv(R / "ceiling/pair_reliability.csv").set_index("target")
M["relAgree"] = pct(_rel.loc["3class", "agree"]); M["relKappa"] = f2(_rel.loc["3class", "kappa"]); M["relBa"] = f2(_rel.loc["3class", "bal_acc_pair"])
M["relPoorAgree"] = pct(_rel.loc["binary_poor", "agree"]); M["relPoorKappa"] = f2(_rel.loc["binary_poor", "kappa"]); M["relPoorBa"] = f2(_rel.loc["binary_poor", "bal_acc_pair"])
M["relExact"] = pct(_rel.loc["CQI exact", "agree"]); M["relWithin"] = pct(_rel.loc["CQI exact", "within1"])

# ceilings
v = pd.read_csv(R / "ceiling/variogram_fit.csv").set_index("indicator")
for i in IND:
    M[f"cv{i}"] = f2(v.loc[i, "first_bin"]); M[f"ceil{i}"] = f2(v.loc[i, "ceiling_r2_first_bin"])


def reg_tab(p):
    r = pd.read_csv(R / p / "reg.csv")
    def f(g):
        e = g.pred - g.true
        return pd.Series(dict(r2=1 - np.sum(e ** 2) / np.sum((g.true - g.true.mean()) ** 2), rmse=np.sqrt(np.mean(e ** 2))))
    return r.groupby(["model", "target", "rep"]).apply(f).groupby(["model", "target"]).agg(["mean", "std"])


REG = {p: reg_tab(p) for p in ["e1", "floor", "region", "e6"]}
r1 = REG["e1"]
for i in IND:
    for m, k in [("xgb_F0", "Pub"), ("xgb_FL", "Lag"), ("idw", "Idw"), ("encoder_direct", "Enc")]:
        M[f"rtwo{k}{i}"] = f2(r1.loc[(m, i), ("r2", "mean")]); M[f"rmse{k}{i}"] = f2(r1.loc[(m, i), ("rmse", "mean")])
    M[f"share{i}"] = pct(r1.loc[("xgb_FL", i), ("r2", "mean")] / v.loc[i, "ceiling_r2_first_bin"])

# indicator table (table*): ceiling | P1 R2 Enc Pub Lag IDW | P1 RMSE Pub Lag IDW | P2 RMSE Pub Lag | P3 RMSE Pub Lag | P4 RMSE Pub Lag
unit = {"RSSI": "dBm", "RSRP": "dBm", "RSRQ": "dB", "SNR": "dB", "CQI": "index"}
rows = []
for i in IND:
    best = max(["xgb_F0", "xgb_FL", "idw", "encoder_direct"], key=lambda m: r1.loc[(m, i), ("r2", "mean")])
    cells = [f"{i} ({unit[i]})", f2(v.loc[i, 'ceiling_r2_first_bin'])]
    for m in ["encoder_direct", "xgb_F0", "xgb_FL", "idw"]:
        s = f2(r1.loc[(m, i), ("r2", "mean")])
        cells.append(f"\\textbf{{{s}}}" if m == best else s)
    for p in ["e1", "floor", "region", "e6"]:
        t = REG[p]; ms = ["xgb_F0", "xgb_FL", "idw"]
        bm = min(ms, key=lambda m: t.loc[(m, i), ("rmse", "mean")])
        for m in ms:
            s = f2(t.loc[(m, i), ("rmse", "mean")])
            cells.append(f"\\textbf{{{s}}}" if m == bm else s)
    rows.append(" & ".join(cells) + " \\\\")
(OUT / "tab_indicators.tex").write_text("\n".join(rows) + "\n")
for p, k in [("floor", "Two"), ("region", "Three"), ("e6", "Four")]:
    for i in IND:
        for m, mk in [("xgb_F0", "Pub"), ("xgb_FL", "Lag"), ("idw", "Idw")]:
            M[f"rtwo{mk}{i}P{k}"] = f2(REG[p].loc[(m, i), ("r2", "mean")])
            M[f"rmse{mk}{i}P{k}"] = f2(REG[p].loc[(m, i), ("rmse", "mean")], 1)

# CQI class heads across protocols
heads = [("majority", "-", "Majority class"), ("floor_majority", "-", "Floor majority"), ("idw_map", "lag", "Same-floor IDW of labels"),
         ("adjfloor_vote", "lag", "Vote of labels on adjacent floors"),
         ("reg_map", "F0", "Published regression, rounded"), ("reg_prior", "FL", "Regression, prior-matched cut points"),
         ("ord_cum", "FL", "Ordinal (Frank--Hall)"), ("ord_cum_tuned", "FL", "Ordinal, tuned thresholds"),
         ("clf_bal_ens_mincost", "FL", "Minimum expected cost"), ("clf_bal_ens_offset", "FL", "Tuned decision offsets"),
         ("clf_bal_ens_smooth", "FL", "Smoothed training labels"), ("clf_bal", "F0", "Class-balanced, no label lag"),
         ("clf_bal", "SL", "Class-balanced, no encoder"), ("clf_bal", "FM", "Class-balanced, richer features"),
         ("clf_bal_ens_fdrop", "FM", "Richer features + floor dropout"), ("clf_bal_ens", "FL", "Proposed (class-balanced, 5 seeds)")]
S = {}
for p in ["e1", "floor", "region", "e6"]:
    d = pd.read_csv(R / p / "pred.csv"); s, _ = summary(d); S[p] = s
rows = []
for m, f, lab in heads:
    a = S["e1"].loc[(m, f)]
    cells = [lab, f"{a.bal_acc:.3f}\\,$\\pm$\\,{a.ba_sd:.3f}", f2(a.macro_f1), f2(a.qwk), f2(a.rec_poor), f2(a.rec_fair), f2(a.rec_good), f2(a.severe)]
    for p in ["floor", "region", "e6"]:
        cells.append(f"{S[p].loc[(m, f)].bal_acc:.3f}")
    line = " & ".join(cells) + " \\\\"
    if m == "clf_bal_ens":
        line = "\\midrule\n" + line
    rows.append(line)
(OUT / "tab_cqi.tex").write_text("\n".join(rows) + "\n")
for p, k in [("e1", "One"), ("floor", "Two"), ("region", "Three"), ("e6", "Four")]:
    for m, f, mk in [("clf_bal_ens", "FL", "Prop"), ("reg_map", "F0", "Pub"), ("idw_map", "lag", "Idw"), ("adjfloor_vote", "lag", "Adj"),
                     ("clf_bal", "F0", "NoLag"), ("floor_majority", "-", "FlMaj"), ("clf_bal_ens_fdrop", "FM", "Fdrop"), ("clf_bal", "SL", "NoEnc"),
                     ("ord_cum_tuned", "FL", "OrdT"), ("reg_prior", "FL", "Prior"), ("ord_cum", "FL", "Ord"), ("clf_bal", "FM", "Rich")]:
        a = S[p].loc[(m, f)]
        M[f"ba{mk}P{k}"] = f2(a.bal_acc); M[f"poor{mk}P{k}"] = f2(a.rec_poor); M[f"qwk{mk}P{k}"] = f2(a.qwk)
        M[f"fone{mk}P{k}"] = f2(a.macro_f1); M[f"sev{mk}P{k}"] = f2(a.severe)
a = S["e1"].loc[("clf_bal_ens", "FL")]
M["baSdPropPOne"] = f"{a.ba_sd:.3f}"; M["recMedPropPOne"] = f2(a.rec_fair); M["recGoodPropPOne"] = f2(a.rec_good)
M["poorPctPropPOne"] = pct(a.rec_poor); M["poorPctPubPOne"] = pct(S["e1"].loc[("reg_map", "F0")].rec_poor)

# tests
t = pd.read_csv(R / "e1/tests.csv")
def T(b, metric):
    return t[(t.b == b) & (t.metric == metric)].iloc[0]
for b, metric, k in [("reg_map/F0", "ba", "PubBa"), ("reg_map/F0", "f1", "PubFone"), ("idw_map/lag", "ba", "IdwBa"), ("idw_map/lag", "qwk", "IdwQwk"),
                     ("clf_bal/F0", "ba", "NoLagBa"), ("clf_bal/SL", "ba", "NoEncBa"), ("clf_bal/FM", "ba", "RichBa"),
                     ("ord_cum_tuned/FL", "ba", "OrdBa"), ("reg_prior/FL", "ba", "PriorBa"), ("reg_prior/FL", "qwk", "PriorQwk"),
                     ("clf_bal/FL", "ba", "SingleBa"), ("clf_bal_ens_fdrop/FM", "ba", "FdropBa")]:
    r = T(b, metric)
    M[f"d{k}"] = f"{r.delta:+.3f}"; M[f"ci{k}"] = f"[{r.lo:.3f}, {r.hi:.3f}]"; M[f"p{k}"] = f"{r.p:.3f}"
    M[f"w{k}"] = f"{int(r.wins)}"
    if not np.isnan(r.p_holm):
        M[f"ph{k}"] = f"{r.p_holm:.3f}" if r.p_holm >= 0.001 else "<0.001"

# conformal
CF = {p: pd.read_csv(R / p / "conformal_clf_bal_ens_FL.csv").groupby("alpha").mean() for p in ["e1", "floor", "region", "e6"]}
rows = []
for al in (0.1, 0.2, 0.3):
    c = CF["e1"].loc[al]
    rows.append(" & ".join([f"{1 - al:.1f}", f2(c.cov_all), f2(c.cov_poor), f2(c.cov_med), f2(c.cov_good), f2(c.mean_size), f2(c.singleton),
                            f2(c.single_acc), f2(c.poor_flag_share), f2(CF["floor"].loc[al].cov_poor), f2(CF["e6"].loc[al].cov_poor)]) + " \\\\")
(OUT / "tab_conformal.tex").write_text("\n".join(rows) + "\n")
for al, k in [(0.1, "Ninety"), (0.2, "Eighty"), (0.3, "Seventy")]:
    for p, pk in [("e1", "One"), ("floor", "Two"), ("region", "Three"), ("e6", "Four")]:
        c = CF[p].loc[al]
        for col, ck in [("cov_all", "cov"), ("cov_poor", "covPoor"), ("cov_med", "covMed"), ("cov_good", "covGood"), ("mean_size", "size"),
                        ("singleton", "single"), ("single_acc", "singleAcc"), ("single_ba", "singleBa"), ("poor_flag_share", "flagShare"),
                        ("poor_single_prec", "poorPrec")]:
            M[f"{ck}{k}P{pk}"] = f2(c[col])
        M[f"singlePct{k}P{pk}"] = pct(c.singleton); M[f"flagPct{k}P{pk}"] = pct(c.poor_flag_share)
rc = pd.read_csv(R / "e1/riskcov_clf_bal_ens_FL.csv").groupby("coverage").mean()
for cov, k in [(0.2, "Twenty"), (0.3, "Thirty"), (0.5, "Fifty"), (1.0, "All")]:
    M[f"rcBa{k}"] = f2(rc.loc[cov, "ba"]); M[f"rcAcc{k}"] = f2(rc.loc[cov, "acc"]); M[f"rcSev{k}"] = f2(rc.loc[cov, "severe"])
rk = pd.read_csv(R / "e1/poorrank_clf_bal_ens_FL.csv").groupby("top").mean()
M["poorAuc"] = f2(rk.loc[-1, "prec"])
for top, k in [(0.05, "Five"), (0.1, "Ten"), (0.2, "Twenty"), (0.3, "Thirty")]:
    M[f"rkPrec{k}"] = f2(rk.loc[top, "prec"]); M[f"rkRec{k}"] = f2(rk.loc[top, "rec"]); M[f"rkLift{k}"] = f"{rk.loc[top, 'lift']:.1f}"
_g = pd.read_csv(R / "e1/pred.csv"); _g = _g[(_g.model == "clf_bal_ens") & (_g.rep == 0)]
M["poorBase"] = f2((_g.true_class == 0).mean())
for _k, _n in zip(["nPoor", "nMed", "nGood"], np.bincount(_g.true_class, minlength=3)):
    M[_k] = str(_n)

# walk-test-only nodes (P1)
prov = pd.read_csv(P.PROV)
wn = set(prov[prov.source == "walktest"].node)
d = pd.read_csv(R / "e1/pred.csv"); d = d[d.node.isin(wn)]
sw, _ = summary(d)
M["nWalkOnly"] = str(len(wn))
for m, f, mk in [("clf_bal_ens", "FL", "Prop"), ("reg_map", "F0", "Pub"), ("idw_map", "lag", "Idw"), ("clf_bal", "F0", "NoLag")]:
    M[f"baWalk{mk}"] = f2(sw.loc[(m, f)].bal_acc); M[f"poorWalk{mk}"] = f2(sw.loc[(m, f)].rec_poor)
r = pd.read_csv(R / "e1/reg.csv"); r = r[r.node.isin(wn)]
def fr(g):
    e = g.pred - g.true
    return 1 - np.sum(e ** 2) / np.sum((g.true - g.true.mean()) ** 2)
rw = r.groupby(["model", "target", "rep"]).apply(fr).groupby(["model", "target"]).mean()
ew = r.groupby(["model", "target", "rep"]).apply(lambda g: np.sqrt(np.mean((g.pred - g.true) ** 2))).groupby(["model", "target"]).mean()
for i in IND:
    for m, mk in [("xgb_F0", "Pub"), ("xgb_FL", "Lag"), ("idw", "Idw")]:
        M[f"rtwoWalk{mk}{i}"] = f2(rw.loc[(m, i)]); M[f"rmseWalk{mk}{i}"] = f"{ew.loc[(m, i)]:.1f}"
    M[f"sdWalk{i}"] = f"{r[(r.model == 'xgb_FL') & (r.target == i) & (r.rep == 0)].true.std():.1f}"
    allint = pd.read_csv(R / "e1/reg.csv"); allint = allint[(allint.model == "xgb_FL") & (allint.target == i) & (allint.rep == 0)]
    M[f"sdAll{i}"] = f"{allint.true.std():.1f}"
cnt = d[(d.model == "clf_bal_ens") & (d.rep == 0)].true_class.value_counts()
M["nWalkPoor"] = str(cnt.get(0, 0)); M["nWalkMed"] = str(cnt.get(1, 0)); M["nWalkGood"] = str(cnt.get(2, 0))

# densification
dp = R / "dens/dens.csv"
if dp.exists():
    dd = pd.read_csv(dp)
    g = dd.groupby(["strategy", "round", "rep"])[["frac", "map_ba", "map_poor_rec", "model_ba_unmeasured"]].mean().groupby(["strategy", "round"]).mean()
    names = {"random": "Rand", "least_conf": "Lc", "poor_prob": "Pp", "hybrid": "Hy", "spread": "Sp"}
    for s, k in names.items():
        for rd, rk_ in [(1, "One"), (2, "Two"), (3, "Three"), (4, "Four"), (5, "Five")]:
            if (s, rd) in g.index:
                M[f"dens{k}Ba{rk_}"] = f2(g.loc[(s, rd), "map_ba"]); M[f"dens{k}Poor{rk_}"] = f2(g.loc[(s, rd), "map_poor_rec"])
                M[f"dens{k}Model{rk_}"] = f2(g.loc[(s, rd), "model_ba_unmeasured"])
        x = g.loc[s]
        def reach(col, thr):
            fr_, val = x["frac"].values, x[col].values
            for j in range(1, len(val)):
                if val[j] >= thr:
                    a0, a1 = val[j - 1], val[j]; f0, f1_ = fr_[j - 1], fr_[j]
                    return f0 + (thr - a0) / (a1 - a0) * (f1_ - f0) if a1 > a0 else f1_
            return np.nan
        rb = reach("map_ba", 0.75); rp = reach("map_poor_rec", 0.75)
        M[f"dens{k}ReachBa"] = "not reached" if np.isnan(rb) else pct(rb)
        M[f"dens{k}ReachPoor"] = "not reached" if np.isnan(rp) else pct(rp)
    M["densZeroBa"] = f2(g.loc[("random", 0), "map_ba"]); M["densZeroPoor"] = f2(g.loc[("random", 0), "map_poor_rec"])
    M["densReps"] = str(dd.rep.nunique())

lines = ["% generated by make_numbers.py; do not edit"] + [f"\\newcommand{{\\{k}}}{{{v_}}}" for k, v_ in sorted(M.items())]
(OUT / "numbers.tex").write_text("\n".join(lines) + "\n")
print(len(M), "macros")

# paired least-confident vs random at round 4, points per round
if dp.exists():
    a = dd[(dd["round"] == 4)].groupby(["strategy", "rep"]).map_ba.mean().unstack("strategy")
    diff = a.least_conf - a.random
    M2 = {"densDiffLcRand": f"{diff.mean():+.3f}", "densDiffLcRandSd": f"{diff.std():.3f}", "densWinsLcRand": str(int((diff > 0).sum())),
          "densDiffLcSp": f"{(a.least_conf - a.spread).mean():+.3f}", "densWinsLcSp": str(int((a.least_conf > a.spread).sum()))}
    nte = 384 / 5
    M2["densBatch"] = str(int(round(0.1 * nte))); M2["densTe"] = str(int(round(nte)))
    with open(OUT / "numbers.tex", "a") as fh:
        for k, v_ in sorted(M2.items()):
            fh.write(f"\\newcommand{{\\{k}}}{{{v_}}}\n")
    print(M2)

# sensitivity: CQI classes with Poor 0-5 (full P1 re-run in results/sensitivity_poor05)
sp = R / "sensitivity_poor05"
if sp.exists():
    d5 = pd.read_csv(sp / "pred.csv"); s5, _ = summary(d5)
    g5 = d5[(d5.model == "clf_bal_ens") & (d5.rep == 0)]
    t5 = pd.read_csv(sp / "tests.csv"); r5 = t5[(t5.b == "reg_map/F0") & (t5.metric == "ba")].iloc[0]
    M3 = {"sensNPoor": str(int((g5.true_class == 0).sum())), "sensBaProp": f2(s5.loc[("clf_bal_ens", "FL")].bal_acc),
          "sensBaPub": f2(s5.loc[("reg_map", "F0")].bal_acc), "sensPoorProp": f2(s5.loc[("clf_bal_ens", "FL")].rec_poor),
          "sensPHolm": f2(r5.p_holm), "sensRelPoorKappa": f2(_rel.loc["binary_poor05", "kappa"])}
    with open(OUT / "numbers.tex", "a") as fh:
        for k, v_ in sorted(M3.items()):
            fh.write(f"\\newcommand{{\\{k}}}{{{v_}}}\n")
    print(M3)
