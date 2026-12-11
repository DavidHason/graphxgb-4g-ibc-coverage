"""Control arms for the independent-replicate re-run.

For every level and replicate this script rebuilds exactly the same training subset, encoder, PCA
and cVAE-A as analysis/rerun/run_resampled.py (same seeds, same code, imported from it), draws the
same uncapped source nodes, and trains XGBoost on four extra training sets:

  * Copy        - the source rows duplicated unchanged (real features, real labels): duplication only;
  * cVAE-A mean - cVAE-A labels decoded at z = 0 (the decoder's conditional mean), no latent sampling;
  * Jitter      - floor-aware Gaussian jitter (5% of the floor's per-feature SD on the 10 PCs and of the
                  per-target SD on the labels), the reference method, now inside the replicate design;
  * Baseline    - repeated, to check that the rebuild matches the stored re-run.

It also records the number of boosting rounds XGBoost kept (best_iteration + 1) for every model,
including the stored methods Baseline, cVAE-A and cVAE-B.

Outputs: outputs/rerun_controls/metrics.csv, trees.csv, predictions_cqi.csv (appended; resumable).
Usage:  python -I analysis/rerun/run_controls.py --graph PATH [--replicates 0-9] [--levels ...]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.decomposition import PCA
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_resampled as R  # noqa: E402

OUT = R.ROOT / "outputs" / "rerun_controls"
OUT.mkdir(parents=True, exist_ok=True)
JITTER_FRAC = 0.05


def fit_xgb_trees(Xtr, ytr, Xva, yva, Xte, seed):
    preds, trees = np.zeros((len(Xte), 5)), {}
    for j, t in enumerate(R.RF):
        mdl = xgb.XGBRegressor(**R.XGB_BASE, **R.XGB_T[t], random_state=seed, verbosity=0)
        mdl.fit(Xtr, ytr[:, j], eval_set=[(Xva, yva[:, j])], verbose=False)
        p = mdl.predict(Xte)
        if t == "CQI":
            p = np.clip(np.round(p), 0, 15)
        preds[:, j] = p
        trees[t] = int(mdl.best_iteration) + 1
    return preds, trees


@torch.no_grad()
def decode_mean(model, c_scaled_src):
    z = torch.zeros(len(c_scaled_src), model.z)
    return model.dec(torch.cat([z, torch.tensor(c_scaled_src, dtype=torch.float32)], 1)).numpy()


def run_unit(data, ctx, level, frac, rep):
    seed = 42 + rep
    tr_full = np.where(ctx["train"])[0]
    rng = np.random.default_rng(seed)
    sel = tr_full.copy() if frac >= 1 else rng.choice(tr_full, size=int(round(len(tr_full) * frac)), replace=False)
    tr = np.zeros(ctx["n"], bool); tr[sel] = True
    tm, vm = torch.tensor(tr), torch.tensor(ctx["val"])
    t0 = time.time()
    gnn = R.train_gnn(data, tm, vm, seed)
    emb = gnn.embed(data.x, data.edge_index, data.edge_attr).numpy()
    es = StandardScaler().fit(emb[tr]); pca = PCA(R.PCA_N, random_state=seed).fit(es.transform(emb[tr]))
    pc = pca.transform(es.transform(emb)).astype(np.float32)
    X = np.concatenate([pc, ctx["xg"]], 1)
    y, cond, floors = ctx["y"], ctx["cond"], ctx["floor"]
    va, te = ctx["val"], ctx["test"]
    tr_idx = np.where(tr)[0]

    cs = StandardScaler().fit(cond[tr])
    ys = StandardScaler().fit(y[tr]); ps = StandardScaler().fit(pc[tr])
    mA, _ = R.train_cvae(ys.transform(y[tr]), cs.transform(cond[tr]), ys.transform(y[va]), cs.transform(cond[va]), seed)
    mB, _ = R.train_cvae(ps.transform(pc[tr]), cs.transform(cond[tr]), ps.transform(pc[va]), cs.transform(cond[va]), seed)

    loc, _ = R.plan_sources(floors[tr], np.random.default_rng(seed), None)
    g = tr_idx[loc]
    sets = {"Baseline": (X[tr], y[tr], 0)}
    if len(g):
        ya = ys.inverse_transform(R.generate(mA, cs.transform(cond[g]), seed)); ya[:, 4] = np.clip(np.round(ya[:, 4]), 0, 15)
        pb = ps.inverse_transform(R.generate(mB, cs.transform(cond[g]), seed + 1))
        ym = ys.inverse_transform(decode_mean(mA, cs.transform(cond[g]))); ym[:, 4] = np.clip(np.round(ym[:, 4]), 0, 15)
        # floor-aware Gaussian jitter on the copied source rows
        jr = np.random.default_rng(seed + 2)
        Xj, yj = X[g].copy(), y[g].astype(np.float64).copy()
        for f in np.unique(floors[g]):
            on_f = tr_idx[floors[tr_idx] == f]
            rows = floors[g] == f
            sd_pc = pc[on_f].std(0) if len(on_f) > 1 else np.zeros(R.PCA_N)
            sd_y = y[on_f].std(0) if len(on_f) > 1 else np.zeros(5)
            Xj[rows, :R.PCA_N] += jr.normal(0, 1, (rows.sum(), R.PCA_N)) * JITTER_FRAC * sd_pc
            yj[rows] += jr.normal(0, 1, (rows.sum(), 5)) * JITTER_FRAC * sd_y
        yj[:, 4] = np.clip(np.round(yj[:, 4]), 0, 15)
        sets.update({
            "cVAE-A": (np.vstack([X[tr], X[g]]), np.vstack([y[tr], ya]), len(g)),
            "cVAE-B": (np.vstack([X[tr], np.concatenate([pb, ctx["xg"][g]], 1)]), np.vstack([y[tr], y[g]]), len(g)),
            "Copy": (np.vstack([X[tr], X[g]]), np.vstack([y[tr], y[g]]), len(g)),
            "cVAE-A mean": (np.vstack([X[tr], X[g]]), np.vstack([y[tr], ym]), len(g)),
            "Jitter": (np.vstack([X[tr], Xj]), np.vstack([y[tr], yj]), len(g)),
        })

    mrows, trows, prow = [], [], []
    for meth, (Xt, yt, nsyn) in sets.items():
        for s in R.XGB_SEEDS:
            P, trees = fit_xgb_trees(Xt, yt, X[va], y[va], X[te], s)
            for j, t in enumerate(R.RF):
                mrows.append(dict(level=level, rep=rep, method=meth, xgb_seed=s, target=t,
                                  rmse=float(np.sqrt(mean_squared_error(y[te, j], P[:, j]))),
                                  mae=float(np.mean(np.abs(y[te, j] - P[:, j]))), r2=float(r2_score(y[te, j], P[:, j])),
                                  n_real=int(tr.sum()), n_syn=int(nsyn)))
                trows.append(dict(level=level, rep=rep, method=meth, xgb_seed=s, target=t, trees=trees[t]))
            prow.append(pd.DataFrame(dict(level=level, rep=rep, method=meth, xgb_seed=s,
                                          node=np.where(te)[0], y=y[te, 4], pred=P[:, 4])))
    for name, rows in [("metrics", mrows), ("trees", trows)]:
        f = OUT / f"{name}.csv"
        pd.DataFrame(rows).to_csv(f, mode="a", header=not f.exists(), index=False)
    f = OUT / "predictions_cqi.csv"
    pd.concat(prow).to_csv(f, mode="a", header=not f.exists(), index=False)
    print(f"{level} rep {rep}: {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True)
    ap.add_argument("--replicates", default="0-9")
    ap.add_argument("--levels", default="100%,50%,25%,10%")
    a = ap.parse_args()
    lo, hi = map(int, a.replicates.split("-"))
    data = torch.load(a.graph, weights_only=False).to(R.DEVICE)
    xg = data.x.detach().numpy()
    first7 = data.scaler_x.inverse_transform(xg[:, :7])
    ctx = dict(n=data.num_nodes, train=data.train_mask.numpy(), val=data.val_mask.numpy(), test=data.test_mask.numpy(),
               xg=xg, cond=first7.astype(np.float32), floor=np.rint(first7[:, 6]).astype(int),
               y=data.scaler_y.inverse_transform(data.y_reg.detach().numpy()).astype(np.float32))
    done = set()
    if (OUT / "trees.csv").exists():
        d = pd.read_csv(OUT / "trees.csv"); done = set(zip(d.level, d.rep))
    for rep in range(lo, hi + 1):
        for level in a.levels.split(","):
            if (level, rep) not in done:
                run_unit(data, ctx, level, R.LEVELS[level], rep)


if __name__ == "__main__":
    main()
