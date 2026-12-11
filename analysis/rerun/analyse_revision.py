"""Additional analyses for the paper. Reads only recorded outputs.

  1. power at the decision threshold: MDE for an unadjusted test and for Holm's first step over 32 and
     160 tests, and each cVAE-A interval as a share of the supervision gap;
  2. level contrast: Welch test of the cVAE-A CQI effect at 100% against 25% and 10%;
  3. direct paired cVAE-A vs cVAE-B test per level;
  4. collapse by two criteria (no active unit; total KL < 0.1 nats), best epoch and optimiser steps,
     and a Mann-Whitney test of the CQI effect by collapse status at 10%;
  5. per-floor and real-walk-test-only CQI effects from the per-node predictions;
  6. reference predictors: training mean, floor mean, same-floor IDW on the labels;
  7. operational CQI metric: share of test nodes within +/-1 CQI step;
  8. same-floor label shift and SD ratio of the original cVAE-A from the snapshot, and the
     RSRQ - (RSRP - RSSI) consistency of real vs synthetic cVAE-A labels;
  9. original vs re-run replicate 0 on seeds 42/52/62.

Inputs: outputs/rerun/*.csv, outputs/analysis/node_provenance.csv, data/experiment_snapshot/,
        the graph file (--graph) for coordinates and labels.
Outputs: outputs/analysis/revision_*.csv and a printed summary.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
RUN, ANA, SNAP = ROOT / "outputs" / "rerun", ROOT / "outputs" / "analysis", ROOT / "data" / "experiment_snapshot"
CTL = ROOT / "outputs" / "rerun_controls"
LEVELS = ["100%", "50%", "25%", "10%"]
FRAC = {"100%": 1.0, "50%": 0.5, "25%": 0.25, "10%": 0.1}
RF = ["RSSI", "RSRP", "RSRQ", "SNR", "CQI"]


def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); adj = np.empty_like(p); run = 0.0
    for i, idx in enumerate(order):
        run = max(run, min(1.0, (len(p) - i) * p[idx])); adj[idx] = run
    return adj


def mde_dz(n, alpha, power=0.8):
    tc = stats.t.ppf(1 - alpha / 2, n - 1)
    for d in np.arange(0.3, 4, 0.0005):
        nc = d * np.sqrt(n)
        if 1 - stats.nct.cdf(tc, n - 1, nc) + stats.nct.cdf(-tc, n - 1, nc) >= power:
            return d
    return np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True)
    a = ap.parse_args()
    out = {}
    m = pd.read_csv(RUN / "metrics.csv")
    rep = m.groupby(["level", "rep", "method", "target"])[["rmse", "mae", "r2"]].mean().reset_index()
    cqi = rep[rep.target == "CQI"].pivot_table(index=["level", "rep"], columns="method", values="rmse")
    dA = (cqi["cVAE-A"] - cqi["Baseline"])
    dB = (cqi["cVAE-B"] - cqi["Baseline"])
    base = cqi["Baseline"].groupby("level").mean()

    # 1. power
    dz = {k: mde_dz(10, al) for k, al in [("unadj", 0.05), ("holm32", 0.05 / 32), ("holm160", 0.05 / 160)]}
    rows = []
    for lv in LEVELS:
        d = dA.loc[lv]; sd = d.std(ddof=1); ci = stats.t.interval(0.95, 9, d.mean(), sd / np.sqrt(10))
        gap = base[lv] - base["100%"]
        r = dict(level=lv, base=base[lv], gap=gap, delta=d.mean(), ci_lo=ci[0], ci_hi=ci[1])
        for k, z in dz.items():
            r[f"mde_{k}"] = z * sd; r[f"mde_{k}_pct"] = z * sd / base[lv] * 100
        if gap > 0.05:
            r["recover_lo_pct"], r["recover_hi_pct"] = -ci[1] / gap * 100, -ci[0] / gap * 100
        rows.append(r)
    pw = pd.DataFrame(rows); pw.to_csv(ANA / "revision_power.csv", index=False)
    out["dz"] = dz; out["power"] = pw

    # 2. level contrast, 3. A vs B
    lc = []
    for lv in ["50%", "25%", "10%"]:
        t = stats.ttest_ind(dA.loc["100%"], dA.loc[lv], equal_var=False)
        lc.append(dict(contrast=f"100% vs {lv}", diff=dA.loc["100%"].mean() - dA.loc[lv].mean(), p=t.pvalue))
    for lv in LEVELS:
        d = (cqi.loc[lv]["cVAE-A"] - cqi.loc[lv]["cVAE-B"])
        lc.append(dict(contrast=f"A vs B at {lv}", diff=d.mean(), p=stats.ttest_1samp(d, 0).pvalue))
    lc = pd.DataFrame(lc); lc.to_csv(ANA / "revision_contrasts.csv", index=False); out["contrasts"] = lc

    # 4. collapse
    dg = pd.read_csv(RUN / "diagnostics.csv")
    dg["steps_per_epoch"] = np.ceil(dg.n_real / 32).astype(int)
    dg["best_steps"] = dg.cvae_best_epoch * dg.steps_per_epoch
    dg["collapsed_au"] = dg.active_units == 0
    dg["collapsed_kl"] = dg.total_kl < 0.1
    col = dg.groupby(["level", "variant"]).agg(n_au=("collapsed_au", "sum"), n_kl=("collapsed_kl", "sum"),
                                               kl_min=("total_kl", "min"), kl_max=("total_kl", "max"),
                                               best_epoch_med=("cvae_best_epoch", "median"),
                                               best_steps_med=("best_steps", "median")).reset_index()
    a10 = dg[(dg.level == "10%") & (dg.variant == "A")].set_index("rep")
    eff = dA.loc["10%"]
    mw = {}
    for crit in ["collapsed_au", "collapsed_kl"]:
        c, nc = eff[a10[crit]], eff[~a10[crit]]
        mw[crit] = dict(n_c=len(c), n_nc=len(nc), mean_c=c.mean(), mean_nc=nc.mean(),
                        p=stats.mannwhitneyu(c, nc).pvalue if len(c) and len(nc) else np.nan)
    ep = dg.assign(grp=np.where(dg.collapsed_au, "collapsed", "active")).groupby("grp").cvae_best_epoch.describe()
    col.to_csv(ANA / "revision_collapse.csv", index=False)
    out["collapse"], out["collapse_mw"], out["collapse_epochs"] = col, mw, ep

    # graph-derived node info
    g = torch.load(a.graph, weights_only=False)
    y = g.scaler_y.inverse_transform(g.y_reg.numpy())
    f7 = g.scaler_x.inverse_transform(g.x[:, :7].numpy())
    prov = pd.read_csv(ANA / "node_provenance.csv")
    te = np.where(g.test_mask.numpy())[0]
    out["test_floors"] = prov.loc[te].floor.value_counts().sort_index()
    out["train_floors"] = prov[prov.split == "train"].floor.value_counts().sort_index()

    # 5. per-floor and real-only effects (seed-averaged RMSE per replicate on a node subset)
    pr = pd.read_csv(RUN / "predictions_cqi.csv")
    pr["se"] = (pr.pred - pr.y) ** 2
    pr = pr.merge(prov[["node", "floor", "source"]], on="node")
    subsets = {"floor 0": pr.floor == 0, "floors 1-9": pr.floor.between(1, 9),
               "real walk-test only": pr.source == "walktest", "simulated file only": pr.source == "sim_int"}
    sr = []
    for name, mask in subsets.items():
        s = pr[mask].groupby(["level", "rep", "method", "xgb_seed"]).se.mean().pipe(np.sqrt) \
            .groupby(["level", "rep", "method"]).mean().unstack("method")
        nn = pr[mask & (pr.level == "100%") & (pr.rep == 0) & (pr.method == "Baseline") & (pr.xgb_seed == 42)].shape[0]
        for lv in LEVELS:
            for meth in ["cVAE-A", "cVAE-B"]:
                d = s.loc[lv][meth] - s.loc[lv]["Baseline"]
                sr.append(dict(subset=name, n_nodes=nn, level=lv, method=meth, base=s.loc[lv]["Baseline"].mean(),
                               delta=d.mean(), rel_pct=d.mean() / s.loc[lv]["Baseline"].mean() * 100,
                               p=stats.ttest_1samp(d, 0).pvalue, better=int((d < 0).sum())))
    sr = pd.DataFrame(sr); sr.to_csv(ANA / "revision_subsets.csv", index=False); out["subsets"] = sr

    # 5b. the same subsets in the control run (cVAE-A, copy-only, decoder mean vs. the control run's baseline)
    cp = CTL / "predictions_cqi.csv"
    if cp.exists():
        pc = pd.read_csv(cp); pc["se"] = (pc.pred - pc.y) ** 2
        pc = pc.merge(prov[["node", "floor", "source"]], on="node")
        cs = {"floor 0": pc.floor == 0, "floors 1-9": pc.floor.between(1, 9),
              "real walk-test only": pc.source == "walktest", "simulated file only": pc.source == "sim_int",
              "all test nodes": pc.floor >= 0}
        rows_ = []
        for name, mask in cs.items():
            s_ = pc[mask].groupby(["level", "rep", "method", "xgb_seed"]).se.mean().pipe(np.sqrt) \
                .groupby(["level", "rep", "method"]).mean().unstack("method")
            nn = int(pc[mask & (pc.level == "100%") & (pc.rep == 0) & (pc.method == "Baseline") & (pc.xgb_seed == 42)].shape[0])
            for (lv, r), row in s_.iterrows():
                for meth in [c for c in s_.columns if c != "Baseline"]:
                    rows_.append(dict(subset=name, n_nodes=nn, level=lv, rep=r, method=meth, delta=row[meth] - row["Baseline"]))
        sr2 = pd.DataFrame(rows_); sr2.to_csv(ANA / "revision_subset_rows.csv", index=False)
        out["control_subsets_100"] = sr2[sr2.level == "100%"].groupby(["subset", "method"]).delta.agg(
            ["mean", lambda d: stats.ttest_1samp(d, 0).pvalue, lambda d: int((d < 0).sum())])

    # 5c. control arms: paired change vs. the control run's baseline, Holm over the 20 CQI RMSE tests,
    #     plus the contrasts cVAE-A - Copy and cVAE-A - cVAE-A mean; tree counts
    if (CTL / "metrics.csv").exists():
        cm = pd.read_csv(CTL / "metrics.csv")
        crep = cm.groupby(["level", "rep", "method", "target"]).rmse.mean().unstack("method")
        rows_ = []
        for (lv, tg), g_ in crep.groupby(level=[0, 2]):
            for arm in ["Copy", "Jitter", "cVAE-A mean", "cVAE-A", "cVAE-B"]:
                d = (g_[arm] - g_["Baseline"]).values
                ci = stats.t.interval(0.95, len(d) - 1, d.mean(), stats.sem(d))
                rows_.append(dict(level=lv, target=tg, arm=arm, base=g_["Baseline"].mean(), delta=d.mean(),
                                  rel_pct=d.mean() / g_["Baseline"].mean() * 100, ci_lo=ci[0], ci_hi=ci[1],
                                  p=stats.ttest_1samp(d, 0).pvalue, better=int((d < 0).sum())))
            for a_, b_ in [("cVAE-A", "Copy"), ("cVAE-A", "cVAE-A mean")]:
                d = (g_[a_] - g_[b_]).values
                rows_.append(dict(level=lv, target=tg, arm=f"{a_} vs {b_}", delta=d.mean(),
                                  p=stats.ttest_1samp(d, 0).pvalue, better=int((d < 0).sum())))
        ctl = pd.DataFrame(rows_)
        fam = (ctl.target == "CQI") & ~ctl.arm.str.contains(" vs ")
        ctl.loc[fam, "p_holm_cqi"] = holm(ctl.loc[fam, "p"].values)
        ctl.to_csv(ANA / "revision_controls.csv", index=False)
        tr = pd.read_csv(CTL / "trees.csv")
        trees = tr[tr.target == "CQI"].groupby(["level", "method"]).trees.median().unstack()
        trees.to_csv(ANA / "revision_trees_cqi.csv")
        same = pd.read_csv(RUN / "metrics.csv").merge(cm, on=["level", "rep", "method", "xgb_seed", "target"], suffixes=("_m", "_c"))
        same["dd"] = (same.rmse_m - same.rmse_c).abs()
        out["control_vs_main_identical_units"] = int((same.groupby(["level", "rep"]).dd.max() < 1e-9).sum())
        out["controls_cqi"] = ctl[ctl.target == "CQI"]
        out["controls_100_all"] = ctl[(ctl.level == "100%") & ~ctl.arm.str.contains(" vs ")].pivot(index="arm", columns="target", values="rel_pct")
        out["trees"] = trees

    # 6. reference predictors on the same subsets as the re-run
    tr_full = np.where(g.train_mask.numpy())[0]
    lat, lon = f7[:, 0], f7[:, 1]
    xm = (lon - lon.mean()) * 111320 * np.cos(np.radians(lat.mean())); ym_ = (lat - lat.mean()) * 110540
    fl = np.rint(f7[:, 6]).astype(int)
    rr = []
    for lv in LEVELS:
        for r in range(10):
            rng = np.random.default_rng(42 + r)
            frac = FRAC[lv]
            sel = tr_full.copy() if frac >= 1 else rng.choice(tr_full, size=int(round(len(tr_full) * frac)), replace=False)
            P = {"Training mean": np.tile(y[sel].mean(0), (len(te), 1)), "Floor mean": np.zeros((len(te), 5)),
                 "Same-floor IDW": np.zeros((len(te), 5))}
            for i, n in enumerate(te):
                same = sel[fl[sel] == fl[n]]
                P["Floor mean"][i] = y[same].mean(0) if len(same) else y[sel].mean(0)
                pool = same if len(same) else sel
                d = np.hypot(xm[pool] - xm[n], ym_[pool] - ym_[n]) + 1.0
                k = np.argsort(d)[:8]; w = 1 / d[k] ** 2
                P["Same-floor IDW"][i] = (w[:, None] * y[pool][k]).sum(0) / w.sum()
            for name, p in P.items():
                p = p.copy(); p[:, 4] = np.clip(np.round(p[:, 4]), 0, 15)
                for j, t in enumerate(RF):
                    e = y[te, j] - p[:, j]
                    rr.append(dict(level=lv, rep=r, method=name, target=t, rmse=np.sqrt((e ** 2).mean()),
                                   r2=1 - (e ** 2).sum() / ((y[te, j] - y[te, j].mean()) ** 2).sum()))
    rr = pd.DataFrame(rr)
    rr.to_csv(ANA / "revision_reference_rows.csv", index=False)
    pd.DataFrame(dict(target=RF, test_sd=y[te].std(0))).to_csv(ANA / "revision_test_sd.csv", index=False)
    refs = pd.concat([rr, rep[rep.method == "Baseline"][["level", "rep", "method", "target", "rmse", "r2"]]])
    rs = refs.groupby(["level", "method", "target"])[["rmse", "r2"]].agg(["mean", "std"]).round(4)
    rs.to_csv(ANA / "revision_reference_predictors.csv"); out["refs"] = rs.xs("CQI", level="target")
    out["test_sd"] = y[te].std(0)

    # 7. within +/-1 CQI step
    pr["hit1"] = (pr.pred - pr.y).abs() <= 1
    h = pr.groupby(["level", "rep", "method"]).hit1.mean().unstack("method")
    h1 = h.groupby("level")[["Baseline", "cVAE-A", "cVAE-B"]].mean() * 100
    h1.to_csv(ANA / "revision_within1.csv"); out["within1"] = h1

    # 8. same-floor label shift / SD ratio (original cVAE-A) and RSRQ consistency
    fs = []
    for lv in ["100", "50", "25", "10"]:
        q = pd.read_csv(SNAP / "cvae" / f"week5_raw_cvae_floorwise_quality_{lv}.csv")
        for t in ["RSSI", "RSRP", "CQI"]:
            z = q[q.Target == t]
            wts = z.Synthetic_N / z.Synthetic_N.sum()
            sdr = (z.Synthetic_Std / z.Real_Std).replace([np.inf], np.nan)
            fs.append(dict(level=lv + "%", target=t, shift_same_floor=(wts * (z.Synthetic_Mean - z.Real_Mean)).sum(),
                           sd_ratio_floor_median=sdr[z.Real_N > 1].median()))
    fs = pd.DataFrame(fs); fs.to_csv(ANA / "revision_same_floor.csv", index=False); out["same_floor"] = fs
    internal = g.is_internal.numpy().astype(bool)
    real_res = y[internal, 2] - (y[internal, 1] - y[internal, 0])
    cons = [dict(set="real internal nodes", sd=real_res.std(), mean=real_res.mean())]
    for lv in ["100", "25", "10"]:
        s = pd.read_csv(SNAP / "cvae" / f"week5_raw_cvae_synthetic_rf_{lv}.csv")
        res = s.RSRQ - (s.RSRP - s.RSSI)
        cons.append(dict(set=f"cVAE-A synthetic {lv}%", sd=res.std(), mean=res.mean()))
    cons = pd.DataFrame(cons); cons.to_csv(ANA / "revision_rsrq_consistency.csv", index=False); out["rsrq"] = cons

    # 9. original vs re-run replicate 0 on seeds 42/52/62
    r0 = m[(m.rep == 0) & (m.xgb_seed.isin([42, 52, 62])) & (m.target == "CQI")].groupby(["level", "method"]).rmse.mean().unstack()
    out["rep0"] = (r0[["cVAE-A", "cVAE-B"]].sub(r0["Baseline"], axis=0)).round(3)

    for k, v in out.items():
        print(f"\n=== {k}\n{v if not isinstance(v, pd.DataFrame) else v.round(4).to_string()}")


if __name__ == "__main__":
    main()
