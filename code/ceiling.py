"""Spatial predictability ceiling of each indicator from the real walk-test file.

Empirical same-floor semivariograms of RSSI, RSRP, RSRQ, SNR and CQI (normalised by the variance), an
exponential-plus-nugget fit, and the reliability of the CQI class labels between neighbouring samples on
the same floor. Only the real indoor walk-test file is used (220 rows, one session, 1 Sep 2024).

Writes: results/ceiling/semivariogram.csv, variogram_fit.csv, pair_reliability.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline as P  # noqa: E402

RAW = str(P.GXB_REPO / "apps/backend/data/1-Internal walktest value - DATASET_01.09.2024.csv")
SIM = str(P.GXB_REPO / "apps/backend/data/Simulated Dataset for DM v1.csv")
OUT = P.RES / "ceiling"; OUT.mkdir(parents=True, exist_ok=True)
BINS = [0, 6, 8, 11, 15, 20, 30, 60]


def load_real():
    ri = pd.read_csv(RAW).rename(columns={"RSRP/RSCP": "RSRP", "RSRQ/ECIO": "RSRQ", "ALTITUDE(m)": "ALT"})
    lat0 = ri.LAT.mean()
    ri["x"] = (ri.LON - ri.LON.mean()) * 111320 * np.cos(np.radians(lat0))
    ri["y"] = (ri.LAT - lat0) * 110540
    ri["level"] = ri.ALT
    return ri


def pairs(df):
    i, j = np.triu_indices(len(df), 1)
    same = df.level.values[i] == df.level.values[j]
    d = np.hypot(df.x.values[i] - df.x.values[j], df.y.values[i] - df.y.values[j])
    return i[same], j[same], d[same]


def semivariogram(df, cols, boot=0, seed=0):
    i, j, d = pairs(df)
    rows = []
    for k in cols:
        v = df[k].values.astype(float); var = v.var(ddof=1)
        for lo, hi in zip(BINS[:-1], BINS[1:]):
            m = (d > lo) & (d <= hi)
            g = 0.5 * np.mean((v[i[m]] - v[j[m]]) ** 2) / var
            rows.append(dict(indicator=k, lo=lo, hi=hi, h_mean=float(d[m].mean()), n_pairs=int(m.sum()), gamma_norm=g))
    return pd.DataFrame(rows)


def expo(h, c0, c1, a):
    return c0 + c1 * (1 - np.exp(-h / a))


def fit(sv):
    out = []
    for k, g in sv.groupby("indicator", sort=False):
        g = g[g.hi <= 30]
        try:
            p, _ = curve_fit(expo, g.h_mean, g.gamma_norm, p0=[0.3, 0.5, 10], sigma=1 / np.sqrt(g.n_pairs),
                             bounds=([0, 0, 0.5], [1.5, 1.5, 200]), maxfev=20000)
        except RuntimeError:
            p = [np.nan] * 3
        out.append(dict(indicator=k, nugget=p[0], partial_sill=p[1], range_m=p[2], first_bin=g.gamma_norm.iloc[0]))
    return pd.DataFrame(out)


def floor_jackknife(df, cols):
    """Leave-one-floor-out jackknife of the first-bin normalised semivariance (pairs are same-floor)."""
    levels = sorted(df.level.unique()); res = {k: [] for k in cols}
    for L in levels:
        sub = df[df.level != L].reset_index(drop=True)
        sv = semivariogram(sub, cols)
        for k in cols:
            res[k].append(sv[(sv.indicator == k) & (sv.lo == 0)].gamma_norm.iloc[0])
    n = len(levels); out = {}
    for k in cols:
        a = np.array(res[k]); out[k] = float(np.sqrt((n - 1) / n * np.sum((a - a.mean()) ** 2)))
    return out


def pair_reliability(df, maxd=6.0):
    i, j, d = pairs(df)
    m = d <= maxd
    i, j = i[m], j[m]
    rows = []
    c = df.CQI.values.astype(int)
    a, b = np.r_[c[i], c[j]], np.r_[c[j], c[i]]  # symmetrised
    rows.append(dict(target="CQI exact", n_pairs=len(i), agree=float(np.mean(c[i] == c[j])),
                     within1=float(np.mean(np.abs(c[i] - c[j]) <= 1)), pearson=float(np.corrcoef(c[i], c[j])[0, 1]),
                     kappa=cohen_kappa_score(a, b), qwk=cohen_kappa_score(a, b, weights="quadratic")))
    for sc in ["3class", "4class", "binary_good", "binary_poor", "3class_poor05", "binary_poor05"]:
        k = P.to_class(c, sc)
        nk = len(P.SCHEMES[sc]["edges"]) + 1
        a, b = np.r_[k[i], k[j]], np.r_[k[j], k[i]]  # symmetrised
        rows.append(dict(target=sc, n_pairs=len(i), agree=float(np.mean(k[i] == k[j])), within1=np.nan,
                         pearson=np.nan, kappa=cohen_kappa_score(a, b),
                         qwk=cohen_kappa_score(a, b, weights="quadratic") if nk > 2 else np.nan,
                         bal_acc_pair=P.class_metrics(a, b, nk)["bal_acc"]))
    return pd.DataFrame(rows)


def main():
    cols = ["RSSI", "RSRP", "RSRQ", "SNR", "CQI"]
    ri = load_real()
    sv = semivariogram(ri, cols); sv["source"] = "walk-test (real)"
    ft = fit(sv)
    jk = floor_jackknife(ri, cols)
    ft["first_bin_se_floor_jackknife"] = ft.indicator.map(jk)
    ft["ceiling_r2_first_bin"] = 1 - ft.first_bin
    ft["ceiling_r2_nugget"] = 1 - ft.nugget
    ft["sd_walk"] = [float(ri[k].std(ddof=1)) for k in ft.indicator]
    # error floor in native units: RMSE of a predictor that knew the smooth spatial component exactly
    ft["rmse_floor"] = np.sqrt(ft.first_bin) * ft.sd_walk
    # sensitivity of the first-bin estimate to its upper edge
    for e in [4, 5, 8]:
        i_, j_, d_ = pairs(ri)
        m_ = d_ <= e
        ft[f"first_bin_le{e}m"] = [float(0.5 * np.mean((ri[k].values[i_[m_]] - ri[k].values[j_[m_]]) ** 2)
                                         / ri[k].var(ddof=1)) for k in ft.indicator]
        ft[f"n_pairs_le{e}m"] = int(m_.sum())
    # second ("simulated") file, internal columns, for contrast (all rows at 1.5 m)
    sim = pd.read_csv(SIM)
    lat0 = sim.LAT.mean()
    sim = sim.assign(x=(sim.LON - sim.LON.mean()) * 111320 * np.cos(np.radians(lat0)), y=(sim.LAT - lat0) * 110540,
                     level=sim.Altitude)
    for c in cols:
        sim[c] = sim[f"{c}_int"]
    sv2 = semivariogram(sim, cols); sv2["source"] = "second file (internal columns)"
    pd.concat([sv, sv2]).to_csv(OUT / "semivariogram.csv", index=False)
    ft.to_csv(OUT / "variogram_fit.csv", index=False)
    # semivariance between floors (pairs on different levels, any distance)
    i, j = np.triu_indices(len(ri), 1)
    other = ri.level.values[i] != ri.level.values[j]
    cross = {k: float(0.5 * np.mean((ri[k].values[i[other]] - ri[k].values[j[other]]) ** 2) / ri[k].var(ddof=1)) for k in cols}
    pd.DataFrame([cross]).to_csv(OUT / "cross_floor.csv", index=False)
    rel = pair_reliability(ri)
    rel.to_csv(OUT / "pair_reliability.csv", index=False)
    # sensitivity: the same estimates on the rows that pass the graph's consistency rule
    bad = (((ri.RSRP > -75) & (ri.CQI < 4)) | ((ri.SNR > 18) & (ri.CQI < 6)) | ((ri.RSRP < -115) & (ri.CQI > 10))
           | ((ri.SNR < -8) & (ri.CQI > 6)) | ((ri.RSRP < -105) & (ri.SNR > 20)))
    kept = ri[~bad].reset_index(drop=True)
    svk = semivariogram(kept, cols); svk = svk[svk.lo == 0]
    relk = pair_reliability(kept).set_index("target")
    pd.DataFrame([dict(rows=len(kept), dropped=int(bad.sum()), dropped_cqi_min=int(ri.CQI[bad].min()),
                       dropped_cqi_max=int(ri.CQI[bad].max()), n_pairs=int(svk.n_pairs.iloc[0]),
                       **{f"ceiling_{k}": float(1 - g) for k, g in zip(svk.indicator, svk.gamma_norm)},
                       agree3=relk.loc["3class", "agree"], kappa3=relk.loc["3class", "kappa"])]
                 ).to_csv(OUT / "ceiling_consistent_rows.csv", index=False)
    ri_stats = dict(rows=len(ri), date=str(pd.to_datetime(ri.DATE.iloc[0], unit="D", origin="1899-12-30").date()),
                    t_start_h=float(ri.TIME.min() * 24), t_end_h=float(ri.TIME.max() * 24),
                    levels=int(ri.level.nunique()), cqi_var=float(ri.CQI.var()))
    pd.DataFrame([ri_stats]).to_csv(OUT / "walktest_summary.csv", index=False)
    print(ft.round(3).to_string()); print(rel.round(3).to_string()); print(ri_stats)
    print(sv2.pivot(index="lo", columns="indicator", values="gamma_norm").round(2))


if __name__ == "__main__":
    main()
