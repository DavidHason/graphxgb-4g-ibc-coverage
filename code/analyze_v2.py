"""Pooled metrics per repeat (mean, SD over repeats) for exp_v2 outputs. Usage: analyze_v2.py DIR"""
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, recall_score


def metrics(g):
    t, p = g.true_class.values, g.pred_class.values
    rec = recall_score(t, p, labels=[0, 1, 2], average=None, zero_division=0)
    return pd.Series(dict(bal_acc=balanced_accuracy_score(t, p), macro_f1=f1_score(t, p, labels=[0, 1, 2], average="macro"),
                          qwk=cohen_kappa_score(t, p, labels=[0, 1, 2], weights="quadratic"), acc=np.mean(t == p),
                          rec_poor=rec[0], rec_fair=rec[1], rec_good=rec[2], severe=np.mean(np.abs(t - p) >= 2),
                          n=len(t)))


def summary(d, keys=("model", "feat")):
    m = d.groupby(list(keys) + ["rep"]).apply(metrics).reset_index()
    agg = m.groupby(list(keys)).agg(["mean", "std"])
    cols = ["bal_acc", "macro_f1", "qwk", "rec_poor", "rec_fair", "rec_good", "severe"]
    out = pd.DataFrame({c: agg[(c, "mean")] for c in cols})
    out["ba_sd"] = agg[("bal_acc", "std")]
    return out.sort_values("bal_acc", ascending=False), m


def reg_summary(r):
    def f(g):
        e = g.pred - g.true
        return pd.Series(dict(rmse=np.sqrt(np.mean(e ** 2)), mae=np.mean(np.abs(e)),
                              r2=1 - np.sum(e ** 2) / np.sum((g.true - g.true.mean()) ** 2)))
    m = r.groupby(["model", "target", "rep"]).apply(f).reset_index()
    return m.groupby(["target", "model"])[["r2", "rmse", "mae"]].agg(["mean", "std"]).round(3)


if __name__ == "__main__":
    D = sys.argv[1]
    d = pd.read_csv(f"{D}/pred.csv")
    s, _ = summary(d)
    print(s.round(3).to_string())
    if len(sys.argv) > 2:
        r = pd.read_csv(f"{D}/reg.csv")
        print(reg_summary(r).to_string())
