"""X1: class-conditional (Mondrian) split-conformal sets for the proposed head, calibrated per unit on inner
out-of-fold probabilities of the training nodes (score 1 - p_true). Also risk-coverage and Poor ranking.
Usage: analyze_conformal.py RESDIR [MODEL FEAT]"""
import sys
import numpy as np
import pandas as pd

D = sys.argv[1]; MODEL = sys.argv[2] if len(sys.argv) > 2 else "clf_bal_ens"; FEAT = sys.argv[3] if len(sys.argv) > 3 else "FL"
pred = pd.read_csv(f"{D}/pred.csv"); pred = pred[(pred.model == MODEL) & (pred.feat == FEAT)]
conf = pd.read_csv(f"{D}/conf.csv")


def bacc(t, p):
    return np.mean([np.mean(p[t == k] == k) for k in range(3) if (t == k).any()])


def qhat(s, alpha):
    n = len(s)
    if n == 0:
        return 1.0
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return 1.0 if k > n else np.sort(s)[k - 1]


rows = []
for alpha in (0.1, 0.2, 0.3):
    for (rep, fold), g in pred.groupby(["rep", "fold"]):
        c = conf[(conf.rep == rep) & (conf.fold == fold)]
        Pc = c[["p0", "p1", "p2"]].values; tc = c.true_class.values
        sc = 1 - Pc[np.arange(len(tc)), tc]
        q = np.array([qhat(sc[tc == k], alpha) for k in range(3)])
        P = g[["p0", "p1", "p2"]].values; t = g.true_class.values
        S = (1 - P) <= q[None, :]
        for i in range(len(t)):
            rows.append(dict(alpha=alpha, rep=rep, fold=fold, true=t[i], size=S[i].sum(), cover=S[i, t[i]],
                             single=S[i].sum() == 1, pred=int(P[i].argmax()), setpred=int(np.argmax(S[i])) if S[i].sum() == 1 else -1,
                             poor_in=S[i, 0], p0=P[i, 0], pmax=P[i].max()))
r = pd.DataFrame(rows)
out = []
for (alpha, rep), g in r.groupby(["alpha", "rep"]):
    s = g[g.single]
    out.append(dict(alpha=alpha, rep=rep, cov_all=g.cover.mean(),
                    cov_poor=g[g.true == 0].cover.mean(), cov_med=g[g.true == 1].cover.mean(), cov_good=g[g.true == 2].cover.mean(),
                    mean_size=g["size"].mean(), singleton=g.single.mean(), empty=(g["size"] == 0).mean(),
                    single_acc=(s.setpred == s.true).mean(), single_ba=bacc(s.true.values, s.setpred.values),
                    poor_single_prec=((s.setpred == 0) & (s.true == 0)).sum() / max(1, (s.setpred == 0).sum()),
                    poor_single_n=(s.setpred == 0).sum(),
                    poor_flag_rec=g[g.true == 0].poor_in.mean(), poor_flag_share=g.poor_in.mean()))
o = pd.DataFrame(out)
o.to_csv(f"{D}/conformal_{MODEL}_{FEAT}.csv", index=False)
print("Mondrian conformal (mean over repeats)")
print(o.groupby("alpha").mean().drop(columns="rep").round(3).T.to_string())
# risk-coverage on max probability and Poor ranking
rc, rk = [], []
for rep, g in pred.groupby("rep"):
    P = g[["p0", "p1", "p2"]].values; t = g.true_class.values; p = P.argmax(1)
    o_ = np.argsort(-P.max(1))
    for cov in (0.2, 0.3, 0.5, 0.7, 1.0):
        k = o_[:int(round(cov * len(t)))]
        rc.append(dict(rep=rep, coverage=cov, ba=bacc(t[k], p[k]), acc=np.mean(t[k] == p[k]),
                       severe=np.mean(np.abs(t[k] - p[k]) >= 2)))
    o2 = np.argsort(-P[:, 0]); y = (t == 0)
    for f in (0.05, 0.1, 0.15, 0.2, 0.3):
        k = o2[:int(round(f * len(t)))]
        rk.append(dict(rep=rep, top=f, prec=y[k].mean(), rec=y[k].sum() / y.sum(), lift=y[k].mean() / y.mean()))
    from sklearn.metrics import roc_auc_score
    rk.append(dict(rep=rep, top=-1, prec=roc_auc_score(y, P[:, 0]), rec=np.nan, lift=np.nan))
pd.DataFrame(rc).to_csv(f"{D}/riskcov_{MODEL}_{FEAT}.csv", index=False); pd.DataFrame(rk).to_csv(f"{D}/poorrank_{MODEL}_{FEAT}.csv", index=False)
print("risk-coverage"); print(pd.DataFrame(rc).groupby("coverage").agg(["mean", "std"]).drop(columns="rep").round(3).to_string())
print("Poor ranking (top=-1 row: AUC)"); print(pd.DataFrame(rk).groupby("top").mean().drop(columns="rep").round(3).to_string())
