"""Exploratory head / feature variants on cached E1 units (repeats given). Prints pooled BA per repeat."""
import sys
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import pipeline as P, v2feat as V
from cache_encoders import path as enc_path
from splits import units
from analyze_v2 import summary

reps = list(range(int(sys.argv[1]), int(sys.argv[2]) + 1))
d, ctx = P.load()
pos = np.nan_to_num(V.position_features(ctx), nan=0.0)
c3 = P.to_class(ctx["y"][:, 4])
rows = []

def clf(Xtr, ctr, Xva, cva, Xte, seed, **kw):
    base = dict(P.R.XGB_BASE, **P.R.XGB_T["CQI"]); base.update(kw)
    m = xgb.XGBClassifier(**base, objective="multi:softprob", eval_metric="mlogloss", random_state=seed, verbosity=0)
    m.fit(Xtr, ctr, sample_weight=P.balanced_weights(ctr, 3), eval_set=[(Xva, cva)],
          sample_weight_eval_set=[P.balanced_weights(cva, 3)], verbose=False)
    return m.predict_proba(Xte), m.predict_proba(Xva)

for u in units(ctx, "e1", reps):
    tr, va, te, seed = u["tr"], u["va"], u["te"], u["seed"]
    z = np.load(enc_path(u)); F0 = np.concatenate([z["pc"], ctx["xg"]], 1); S = ctx["xg"]
    idx = np.r_[tr, va, te]; n = ctx["n"]
    lag = np.zeros((n, 10), np.float32); lag[idx] = P.spatial_lag(ctx, tr, idx)
    labf, names = V.all_label_features(ctx, tr, idx)
    LF = np.full((n, labf.shape[1]), np.nan, np.float32); LF[idx] = labf
    adj_cols = [i for i, c in enumerate(names) if c.startswith("adj")]
    ms6 = [i for i, c in enumerate(names) if c.startswith("ms6") or c.startswith("ms10")]
    sets = {"FL": np.c_[F0, lag], "SL": np.c_[S, lag], "FL+adj": np.c_[F0, lag, LF[:, adj_cols]],
            "FL+ms": np.c_[F0, lag, LF[:, ms6]], "FL+pos": np.c_[F0, lag, pos]}
    def add(name, p):
        for i, nn in enumerate(te):
            rows.append(dict(model=name, feat="-", rep=u["rep"], true_class=c3[nn], pred_class=int(p[i].argmax())))
    for nm, X in sets.items():
        p, _ = clf(X[tr], c3[tr], X[va], c3[va], X[te], seed); add(nm, p)
    X = sets["FL"]
    # simpler / more regularised trees, tuned on validation BA
    best = None
    for md in (2, 3, 5):
        for mcw in (1, 2, 4):
            p, pv = clf(X[tr], c3[tr], X[va], c3[va], X[te], seed, max_depth=md, min_child_weight=mcw)
            ba = np.mean([np.mean(pv[c3[va] == k].argmax(1) == k) for k in range(3)])
            if best is None or ba > best[0]:
                best = (ba, p)
            if md == 3 and mcw == 4:
                add("FL_d3_mcw4", p)
    add("FL_tuned_val", best[1])
    # logistic regression on lag shares + floor + IDW labels
    cols = np.r_[0:10]
    sc = StandardScaler().fit(lag[tr]); lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)
    lr.fit(sc.transform(lag[tr]), c3[tr]); add("logreg_lag", lr.predict_proba(sc.transform(lag[te])))
    print(u["rep"], u["fold"], flush=True)
d_ = pd.DataFrame(rows); s, _ = summary(d_); print(s.round(3).to_string())
