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


def reg_tab(p, nodes=None):
    r = pd.concat([pd.read_csv(R / p / "reg.csv"), pd.read_csv(R / p / "reg_rev.csv")])
    r = r.dropna(subset=["pred"])
    if nodes is not None:
        r = r[r.node.isin(nodes)]
    def f(g):
        e = g.pred - g.true
        return pd.Series(dict(r2=1 - np.sum(e ** 2) / np.sum((g.true - g.true.mean()) ** 2), rmse=np.sqrt(np.mean(e ** 2)),
                              mae=np.mean(np.abs(e))))
    return r.groupby(["model", "target", "rep"]).apply(f).groupby(["model", "target"]).agg(["mean", "std"])


REG = {p: reg_tab(p) for p in ["e1", "floor", "region", "e6"]}
r1 = REG["e1"]
MK = [("encoder_direct", "Enc"), ("xgb_F0", "Pub"), ("xgb_FL", "Lag"), ("xgb_S", "S"), ("xgb_SL", "SL"), ("idw", "Idw"),
      ("krig", "Krig"), ("krig3d", "Kthree")]
for i in IND:
    for m, k in MK:
        M[f"rtwo{k}{i}"] = f2(r1.loc[(m, i), ("r2", "mean")]); M[f"rmse{k}{i}"] = f2(r1.loc[(m, i), ("rmse", "mean")])
    M[f"share{i}"] = pct(r1.loc[("xgb_FL", i), ("r2", "mean")] / v.loc[i, "ceiling_r2_first_bin"])
    M[f"ceilSe{i}"] = f2(v.loc[i, "first_bin_se_floor_jackknife"]); M[f"rmseFloor{i}"] = f"{v.loc[i, 'rmse_floor']:.1f}"
    M[f"ceilEight{i}"] = f2(1 - v.loc[i, "first_bin_le8m"]); M[f"sdWalkRows{i}"] = f"{v.loc[i, 'sd_walk']:.1f}"
M["nPairsEight"] = str(int(v.n_pairs_le8m.iloc[0])); M["nPairsFour"] = str(int(v.n_pairs_le4m.iloc[0]))
_cc = pd.read_csv(R / "ceiling/ceiling_consistent_rows.csv").iloc[0]
M["consRows"] = str(int(_cc.rows)); M["consDropped"] = str(int(_cc.dropped))
M["consCqiMin"] = str(int(_cc.dropped_cqi_min)); M["consCqiMax"] = str(int(_cc.dropped_cqi_max))
for i in IND:
    M[f"ceilCons{i}"] = f2(_cc[f"ceiling_{i}"])
M["consAgree"] = pct(_cc.agree3); M["consKappa"] = f2(_cc.kappa3)
M["relExactKappa"] = f2(_rel.loc["CQI exact", "kappa"]); M["relExactQwk"] = f2(_rel.loc["CQI exact", "qwk"])
M["relQwk"] = f2(_rel.loc["3class", "qwk"])

# walk-test-only nodes: P1 predictions of the models trained on all internal nodes, scored on these nodes only
prov = pd.read_csv(P.PROV)
wn = set(prov[prov.source == "walktest"].node)
RW = reg_tab("e1", wn)
for i in IND:
    for m, k in MK:
        M[f"rtwoWalk{k}{i}"] = f2(RW.loc[(m, i), ("r2", "mean")]); M[f"rmseWalk{k}{i}"] = f"{RW.loc[(m, i), ('rmse', 'mean')]:.1f}"
    M[f"shareWalk{i}"] = pct(RW.loc[("xgb_FL", i), ("r2", "mean")] / v.loc[i, "ceiling_r2_first_bin"])
    M[f"floorRatio{i}"] = f"{r1.loc[('xgb_FL', i), ('rmse', 'mean')] / v.loc[i, 'rmse_floor']:.1f}"
    M[f"floorRatioWalk{i}"] = f"{RW.loc[('xgb_FL', i), ('rmse', 'mean')] / v.loc[i, 'rmse_floor']:.2f}"
    M[f"floorRatioWalkKthree{i}"] = f"{RW.loc[('krig3d', i), ('rmse', 'mean')] / v.loc[i, 'rmse_floor']:.2f}"

# Table IV: P1 R2 (all internal nodes and walk-test-only nodes) with ceilings and error floors
unit = {"RSSI": "dBm", "RSRP": "dBm", "RSRQ": "dB", "SNR": "dB", "CQI": "index"}
rows = []
cols = [m for m, _ in MK]
for i in IND:
    best = max(cols, key=lambda m: r1.loc[(m, i), ("r2", "mean")])
    cells = [f"{i} ({unit[i]})", f"{v.loc[i, 'ceiling_r2_first_bin']:.2f}\,$\pm$\,{v.loc[i, 'first_bin_se_floor_jackknife']:.2f}",
             f"{v.loc[i, 'rmse_floor']:.1f}"]
    for m in cols:
        s_ = f2(r1.loc[(m, i), ("r2", "mean")])
        cells.append(f"\\textbf{{{s_}}}" if m == best else s_)
    for m in ["xgb_FL", "idw", "krig3d"]:
        cells.append(f2(RW.loc[(m, i), ("r2", "mean")]))
    cells.append(f"{RW.loc[('xgb_FL', i), ('rmse', 'mean')]:.1f}")
    rows.append(" & ".join(cells) + " \\\\")
(OUT / "tab_indicators.tex").write_text("\n".join(rows) + "\n")

# Table: RMSE under the four protocols
rows = []
pname = {"e1": "P1", "floor": "P2", "region": "P3", "e6": "P4"}
for p in ["e1", "floor", "region", "e6"]:
    t = REG[p]
    for i in IND:
        ms = [m for m in cols if (m, i) in t.index and not np.isnan(t.loc[(m, i), ("rmse", "mean")])]
        bm = min(ms, key=lambda m: t.loc[(m, i), ("rmse", "mean")])
        nd = 2 if i in ("RSRQ", "CQI") else 1
        cells = [f"{pname[p]} {i}" if i != "RSSI" or True else ""]
        for m in cols:
            if m not in ms:
                cells.append("--"); continue
            s_ = f"{t.loc[(m, i), ('rmse', 'mean')]:.{nd}f}"
            cells.append(f"\\textbf{{{s_}}}" if m == bm else s_)
        line = " & ".join(cells) + " \\\\"
        if i == "RSSI" and p != "e1":
            line = "\\midrule\n" + line
        rows.append(line)
(OUT / "tab_rmse.tex").write_text("\n".join(rows) + "\n")
for p, k in [("floor", "Two"), ("region", "Three"), ("e6", "Four")]:
    for i in IND:
        for m, mk in MK:
            if (m, i) in REG[p].index and not np.isnan(REG[p].loc[(m, i), ("rmse", "mean")]):
                M[f"rtwo{mk}{i}P{k}"] = f2(REG[p].loc[(m, i), ("r2", "mean")])
                M[f"rmse{mk}{i}P{k}"] = f2(REG[p].loc[(m, i), ("rmse", "mean")], 1)

# UL/DL sensitivity (UL and DL hidden for internal nodes; P1, 3 repeats)
su = R / "sensitivity_uldl"
if su.exists():
    du = pd.read_csv(su / "pred.csv"); reps = sorted(du.rep.unique())
    so = pd.read_csv(R / "e1/pred.csv"); so = so[so.rep.isin(reps)]
    a_, _ = summary(du); b_, _ = summary(so)
    M["uldlReps"] = str(len(reps))
    M["uldlBaProp"] = f2(a_.loc[("clf_bal_ens", "FL")].bal_acc); M["uldlBaPropOrig"] = f2(b_.loc[("clf_bal_ens", "FL")].bal_acc)
    M["uldlPoorProp"] = f2(a_.loc[("clf_bal_ens", "FL")].rec_poor); M["uldlPoorPropOrig"] = f2(b_.loc[("clf_bal_ens", "FL")].rec_poor)
    ru = pd.read_csv(su / "reg.csv"); ro = pd.read_csv(R / "e1/reg.csv"); ro = ro[ro.rep.isin(reps)]
    def r2(d_, m, i):
        g = d_[(d_.model == m) & (d_.target == i)]
        return g.groupby("rep").apply(lambda x: 1 - np.sum((x.pred - x.true) ** 2) / np.sum((x.true - x.true.mean()) ** 2)).mean()
    for i in IND:
        M[f"uldlRtwo{i}"] = f2(r2(ru, "xgb_FL", i)); M[f"uldlRtwoOrig{i}"] = f2(r2(ro, "xgb_FL", i))
    ruS = pd.read_csv(su / "e1/reg_rev.csv")
    M["uldlRtwoSRSRP"] = f2(r2(ruS, "xgb_S", "RSRP"))

# CQI class heads across protocols
heads = [("majority", "-", "Majority class"), ("floor_majority", "-", "Floor majority"), ("idw_map", "lag", "Same-floor IDW of labels"), ("krig_map", "-", "Same-floor kriging of labels"),
         ("adjfloor_vote", "lag", "Vote of labels on adjacent floors"),
         ("reg_map", "F0", "Published regression, rounded"), ("reg_prior", "FL", "Regression, prior-matched cut points"),
         ("ord_cum", "FL", "Ordinal (Frank--Hall)"), ("ord_cum_tuned", "FL", "Ordinal, tuned thresholds"),
         ("clf_bal_ens_mincost", "FL", "Minimum expected cost"), ("clf_bal_ens_offset", "FL", "Tuned decision offsets"),
         ("clf_bal_ens_smooth", "FL", "Smoothed training labels"), ("clf_bal", "F0", "Class-balanced, no label lag"),
         ("clf_bal", "SL", "Class-balanced, no encoder"), ("clf_bal", "FM", "Class-balanced, richer features"),
         ("clf_bal_ens_fdrop", "FM", "Richer features + floor dropout"), ("clf_bal_ens", "FL", "Proposed (class-balanced, 5 seeds)")]
S = {}
for p in ["e1", "floor", "region", "e6"]:
    d = pd.read_csv(R / p / "pred.csv")
    if (R / p / "pred_rev.csv").exists():
        d = pd.concat([d, pd.read_csv(R / p / "pred_rev.csv")])
    s, _ = summary(d); S[p] = s
rows = []
for m, f, lab in heads:
    a = S["e1"].loc[(m, f)]
    cells = [lab, f"{a.bal_acc:.3f}\\,$\\pm$\\,{a.ba_sd:.3f}", f2(a.macro_f1), f2(a.qwk), f2(a.rec_poor), f2(a.rec_fair), f2(a.rec_good), f2(a.severe)]
    for p in ["floor", "region", "e6"]:
        cells.append(f"{S[p].loc[(m, f)].bal_acc:.3f}" if (m, f) in S[p].index else "--")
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
        M[f"rec{mk}P{k}"] = f"{a.rec_poor:.2f}/{a.rec_fair:.2f}/{a.rec_good:.2f}"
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
CFR = {p: pd.read_csv(R / p / "conformal_clf_bal_ens_FL.csv") for p in ["e1", "floor", "region", "e6"]}
CF = {p: CFR[p].groupby("alpha").mean() for p in CFR}
CFS = {p: CFR[p].groupby("alpha").std() for p in CFR}
rows = []
for p, lab in [("e1", "P1"), ("floor", "P2"), ("e6", "P4")]:
    for al in (0.1, 0.2, 0.3):
        c, sd = CF[p].loc[al], CFS[p].loc[al]
        line = " & ".join([lab if al == 0.1 else "", f"{1 - al:.1f}", f2(c.cov_all), f"{c.cov_poor:.2f}\\,({sd.cov_poor:.2f})",
                           f2(c.cov_med), f2(c.cov_good), f2(c.mean_size), f"{c.singleton:.2f}\\,({sd.singleton:.2f})",
                           f2(c.single_acc), f2(c.poor_flag_share)]) + " \\\\"
        if al == 0.1 and p != "e1":
            line = "\\midrule\n" + line
        rows.append(line)
(OUT / "tab_conformal.tex").write_text("\n".join(rows) + "\n")
M["emptyMax"] = f2(max(CFR[p]["empty"].max() for p in CFR))
for al, k in [(0.1, "Ninety"), (0.2, "Eighty"), (0.3, "Seventy")]:
    for p, pk in [("e1", "One"), ("floor", "Two"), ("region", "Three"), ("e6", "Four")]:
        c = CF[p].loc[al]
        for col, ck in [("cov_all", "cov"), ("cov_poor", "covPoor"), ("cov_med", "covMed"), ("cov_good", "covGood"), ("mean_size", "size"),
                        ("singleton", "single"), ("single_acc", "singleAcc"), ("single_ba", "singleBa"), ("poor_flag_share", "flagShare"),
                        ("poor_single_prec", "poorPrec")]:
            M[f"{ck}{k}P{pk}"] = f2(c[col])
        M[f"singlePct{k}P{pk}"] = pct(c.singleton); M[f"flagPct{k}P{pk}"] = pct(c.poor_flag_share)
        M[f"covPoorSd{k}P{pk}"] = f2(CFS[p].loc[al].cov_poor)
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
_fl = pd.read_csv(P.PROV).set_index("node").floor
for _sfx, _m in [("GF", _g.node.map(_fl) == 0), ("Up", _g.node.map(_fl) > 0)]:
    for _k, _n in zip(["nPoor", "nMed", "nGood"], np.bincount(_g.true_class[_m.values], minlength=3)):
        M[_k + _sfx] = str(_n)

# walk-test-only nodes (P1), CQI classes
d = pd.read_csv(R / "e1/pred.csv"); d = d[d.node.isin(wn)]
sw, _ = summary(d)
M["nWalkOnly"] = str(len(wn))
for m, f, mk in [("clf_bal_ens", "FL", "Prop"), ("reg_map", "F0", "Pub"), ("idw_map", "lag", "Idw"), ("clf_bal", "F0", "NoLag")]:
    M[f"baWalk{mk}"] = f2(sw.loc[(m, f)].bal_acc); M[f"poorWalk{mk}"] = f2(sw.loc[(m, f)].rec_poor)
r = pd.read_csv(R / "e1/reg.csv")
for i in IND:
    M[f"sdWalk{i}"] = f"{r[(r.model == 'xgb_FL') & (r.target == i) & (r.rep == 0) & r.node.isin(wn)].true.std():.1f}"
    M[f"sdAll{i}"] = f"{r[(r.model == 'xgb_FL') & (r.target == i) & (r.rep == 0)].true.std():.1f}"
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

# densification controls (no retraining, same-node comparison) and sparse first walk
M4 = {}
def reach_frac(x, col, thr=0.75):
    fr_, val = x["frac"].values, x[col].values
    for j in range(1, len(val)):
        if val[j] >= thr:
            a0, a1 = val[j - 1], val[j]; f0, f1_ = fr_[j - 1], fr_[j]
            return f0 + (thr - a0) / (a1 - a0) * (f1_ - f0) if a1 > a0 else f1_
    return np.nan
for mode, mk in [("controls", "Ctl"), ("sparse", "Sparse")]:
    fp = R / f"dens/dens_{mode}.csv"
    if not fp.exists():
        continue
    dc = pd.read_csv(fp)
    g = dc.groupby(["strategy", "round", "rep"]).mean(numeric_only=True).groupby(["strategy", "round"]).mean()
    last = int(dc["round"].max())
    for st, sk in [("random", "Rand"), ("least_conf", "Lc"), ("least_conf_fixed", "Fix")]:
        x = g.loc[st]
        rb = reach_frac(x, "map_ba")
        M4[f"dens{mk}{sk}Reach"] = "not reached" if np.isnan(rb) else pct(rb)
        M4[f"dens{mk}{sk}BaLast"] = f2(x.loc[last, "map_ba"]); M4[f"dens{mk}{sk}FixedMapLast"] = f2(x.loc[last, "map_ba_fixed"])
        M4[f"dens{mk}{sk}ModelLast"] = f2(x.loc[last, "model_ba_unmeasured"]); M4[f"dens{mk}{sk}RoundZeroLast"] = f2(x.loc[last, "round0_ba_unmeasured"])
        M4[f"dens{mk}{sk}FracLast"] = pct(x.loc[last, "frac"])
    M4[f"dens{mk}ZeroBa"] = f2(g.loc[("random", 0), "map_ba"]); M4[f"dens{mk}Last"] = str(last)
    a_ = dc[dc["round"] == last].groupby(["strategy", "rep"]).map_ba.mean().unstack("strategy")
    M4[f"dens{mk}DiffLcFix"] = f"{(a_.least_conf - a_.least_conf_fixed).mean():+.3f}"
    M4[f"dens{mk}DiffLcRand"] = f"{(a_.least_conf - a_.random).mean():+.3f}"
    M4[f"dens{mk}WinsLcFix"] = str(int((a_.least_conf > a_.least_conf_fixed).sum())); M4[f"dens{mk}Reps"] = str(len(a_))
    b_ = dc[dc["round"] == last].groupby(["strategy", "rep"])[["model_ba_unmeasured", "round0_ba_unmeasured"]].mean()
    gain = (b_.model_ba_unmeasured - b_.round0_ba_unmeasured).unstack("strategy")
    M4[f"dens{mk}RetrainGainLc"] = f"{gain.least_conf.mean():+.3f}"; M4[f"dens{mk}RetrainGainRand"] = f"{gain.random.mean():+.3f}"
if M4:
    M4["densSparseBatch"] = str(int(round(0.05 * 384))); M4["densSparsePool"] = str(384 - int(round(0.3 * 384)))
    with open(OUT / "numbers.tex", "a") as fh:
        for k, v_ in sorted(M4.items()):
            fh.write(f"\\newcommand{{\\{k}}}{{{v_}}}\n")
    print(M4)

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
