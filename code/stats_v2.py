"""Corrected resampled t-tests (Nadeau-Bengio) on per-fold differences of P1 (E1), Holm over the confirmatory
family. Usage: stats_v2.py RESDIR"""
import sys
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score

D = sys.argv[1]
d = pd.read_csv(f"{D}/pred.csv")


def fold_metric(g, metric):
    t, p = g.true_class.values, g.pred_class.values
    if metric == "ba":
        return balanced_accuracy_score(t, p)
    if metric == "f1":
        return f1_score(t, p, labels=[0, 1, 2], average="macro")
    if metric == "qwk":
        return cohen_kappa_score(t, p, labels=[0, 1, 2], weights="quadratic")


def nb_test(a, b, metric, ratio=0.25):
    ga = d[(d.model == a[0]) & (d.feat == a[1])].groupby(["rep", "fold"])
    gb = d[(d.model == b[0]) & (d.feat == b[1])].groupby(["rep", "fold"])
    ma = ga.apply(lambda g: fold_metric(g, metric)); mb = gb.apply(lambda g: fold_metric(g, metric))
    diff = (ma - mb).dropna().values; J = len(diff)
    var = np.var(diff, ddof=1) * (1 / J + ratio)
    t = diff.mean() / np.sqrt(var); p = 2 * stats.t.sf(abs(t), J - 1)
    h = stats.t.ppf(0.975, J - 1) * np.sqrt(var)
    return dict(a=a, b=b, metric=metric, delta=diff.mean(), lo=diff.mean() - h, hi=diff.mean() + h, p=p,
                wins=int((diff > 0).sum()), J=J)


prop = ("clf_bal_ens", "FL")
conf = [nb_test(prop, ("reg_map", "F0"), "ba"), nb_test(prop, ("reg_map", "F0"), "f1"),
        nb_test(prop, ("idw_map", "lag"), "ba"), nb_test(prop, ("idw_map", "lag"), "qwk")]
ps = np.array([c["p"] for c in conf]); o = np.argsort(ps); m = len(ps); adj = np.zeros(m); run = 0
for k, i in enumerate(o):
    run = max(run, min(1, (m - k) * ps[i])); adj[i] = run
for c, a in zip(conf, adj):
    c["p_holm"] = a
expl = [nb_test(prop, x, "ba") for x in [("clf_bal", "F0"), ("clf_bal", "SL"), ("clf_bal", "FM"), ("ord_cum_tuned", "FL"),
                                         ("reg_prior", "FL"), ("clf_bal_ens_offset", "FL"), ("clf_bal_ens_smooth", "FL"),
                                         ("clf_bal_ens_fdrop", "FM"), ("clf_bal", "FL")]]
expl += [nb_test(prop, ("reg_prior", "FL"), "qwk")]
out = pd.DataFrame(conf + expl)
out["a"] = out.a.map(lambda x: "/".join(x)); out["b"] = out.b.map(lambda x: "/".join(x))
print(out.round(4).to_string())
out.to_csv(f"{D}/tests.csv", index=False)
