"""Re-run of the limited-supervision augmentation experiment with independently resampled
training subsets, more regressor seeds, a capped augmentation variant and saved per-node
test predictions.

The model code (GATv2 encoder, cVAE, XGBoost settings, floor-balanced generation) follows the
experiment repository 25692308/graph-xgb-limited-data-augmentation @ 6ad8916
(src/p05_cvae_augmentation.ipynb, src/p06_downstream_augmentation_experiment.ipynb).
Differences from that protocol, all deliberate:
  * subset seed, encoder seed and cVAE seed vary together over R replicates (seed 42 = original);
  * Variant B's encoder/PCA and its cVAE are trained in one pass (no reload of saved PCs);
  * a capped variant limits synthetic rows per floor to CAP x real rows on that floor;
  * per-node test predictions are saved.

Inputs: the graph file final-clean-graph.pt from uts-aiot-ibc-research/graph-xgb
        (apps/backend/models/final/), path given with --graph.
Outputs: outputs/rerun/metrics.csv, predictions.csv, diagnostics.csv (appended; resumable).

Usage:
  python analysis/rerun/run_resampled.py --graph PATH --replicates 0-9 [--levels 25,10]
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import xgboost as xgb
from sklearn.decomposition import PCA
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torch_geometric.nn import GATv2Conv

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "rerun"
OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(4)
DEVICE = torch.device("cpu")

RF = ["RSSI", "RSRP", "RSRQ", "SNR", "CQI"]
LEVELS = {"100%": 1.0, "50%": 0.5, "25%": 0.25, "10%": 0.1}
T_PER_FLOOR = 200
TARGET_FLOORS = list(range(1, 10))
CAP = 1.0          # capped variant: at most CAP x real rows added per floor
XGB_SEEDS = [42, 52, 62, 72, 82]
PCA_N = 10
TASK_W = torch.tensor([1.0, 1.0, 2.0, 2.0, 1.0])
GNN_CFG = dict(hidden=32, heads=4, dropout=0.3, lr=1e-3, weight_decay=0.01, epochs=3000, patience=300)
CVAE_CFG = dict(hidden_1=64, hidden_2=32, latent_dim=8, beta=1.0, lr=1e-3, weight_decay=1e-5,
                batch_size=32, epochs=500, patience=50)
XGB_BASE = dict(n_estimators=1000, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                n_jobs=4, early_stopping_rounds=50)
XGB_T = {
    "RSSI": dict(max_depth=4, min_child_weight=3, reg_alpha=0.1, reg_lambda=1.0),
    "RSRP": dict(max_depth=4, min_child_weight=3, reg_alpha=0.1, reg_lambda=1.0),
    "RSRQ": dict(max_depth=6, min_child_weight=1, reg_alpha=0.05, reg_lambda=0.5),
    "SNR": dict(max_depth=6, min_child_weight=1, reg_alpha=0.05, reg_lambda=0.5),
    "CQI": dict(max_depth=5, min_child_weight=2, reg_alpha=0.05, reg_lambda=0.5),
}


# --------------------------------------------------------------------------- models
class SpiderGNN(nn.Module):
    def __init__(self, in_dim=14, hidden=32, heads=4, dropout=0.3):
        super().__init__()
        total = hidden * heads
        self.conv1 = GATv2Conv(in_dim, hidden, heads=heads, edge_dim=4, concat=True)
        self.conv2 = GATv2Conv(total, hidden, heads=heads, edge_dim=4, concat=True)
        self.ln1, self.ln2 = nn.LayerNorm(total), nn.LayerNorm(total)
        self.res_proj = nn.Linear(in_dim, total)
        self.shared_mlp = nn.Sequential(nn.Linear(total, total), nn.GELU(), nn.LayerNorm(total), nn.Dropout(dropout))
        head = lambda: nn.Sequential(nn.Linear(total, 128), nn.GELU(), nn.Linear(128, 1))
        self.head_rssi, self.head_rsrp, self.head_rsrq, self.head_snr = head(), head(), head(), head()
        self.head_cqi = nn.Sequential(nn.Linear(total + 1, 128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, 1))

    def _trunk(self, x, ei, ea):
        identity = self.res_proj(x)
        x = F.elu(self.ln1(self.conv1(x, ei, ea)))
        x = F.elu(self.ln2(self.conv2(x, ei, ea)))
        return x + identity

    def forward(self, x, ei, ea):
        shared = self.shared_mlp(self._trunk(x, ei, ea))
        snr = self.head_snr(shared)
        cqi = self.head_cqi(torch.cat([shared, snr.detach()], 1))
        return torch.cat([self.head_rssi(shared), self.head_rsrp(shared), self.head_rsrq(shared), snr, cqi], 1)

    @torch.no_grad()
    def embed(self, x, ei, ea):
        self.eval()
        h = self.shared_mlp[0](self._trunk(x, ei, ea))
        return self.shared_mlp[2](self.shared_mlp[1](h))


def reg_loss(pred, target):
    per = F.smooth_l1_loss(pred, target, beta=0.1, reduction="none")
    return (per.mean(0) * TASK_W).sum()


class CVAE(nn.Module):
    def __init__(self, v_dim, c_dim=7, h1=64, h2=32, z=8):
        super().__init__()
        self.z = z
        self.enc = nn.Sequential(nn.Linear(v_dim + c_dim, h1), nn.ReLU(), nn.Linear(h1, h2), nn.ReLU())
        self.mu, self.lv = nn.Linear(h2, z), nn.Linear(h2, z)
        self.dec = nn.Sequential(nn.Linear(z + c_dim, h2), nn.ReLU(), nn.Linear(h2, h1), nn.ReLU(), nn.Linear(h1, v_dim))

    def encode(self, v, c):
        h = self.enc(torch.cat([v, c], 1))
        return self.mu(h), self.lv(h)

    def forward(self, v, c):
        mu, lv = self.encode(v, c)
        zz = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
        return self.dec(torch.cat([zz, c], 1)), mu, lv


def cvae_loss(rec, v, mu, lv, beta):
    r = F.mse_loss(rec, v)
    kl = -0.5 * torch.mean(1 + lv - mu.pow(2) - lv.exp())
    return r + beta * kl, r, kl


# --------------------------------------------------------------------------- training
def train_gnn(data, train_mask, val_mask, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    c = GNN_CFG
    m = SpiderGNN(14, c["hidden"], c["heads"], c["dropout"])
    opt = torch.optim.AdamW(m.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=50, min_lr=1e-6)
    best, state, bad = float("inf"), None, 0
    for _ in range(c["epochs"]):
        m.train(); opt.zero_grad()
        loss = reg_loss(m(data.x, data.edge_index, data.edge_attr)[train_mask], data.y_reg[train_mask])
        loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        m.eval()
        with torch.no_grad():
            vl = reg_loss(m(data.x, data.edge_index, data.edge_attr)[val_mask], data.y_reg[val_mask]).item()
        sch.step(vl)
        if vl < best:
            best, state, bad = vl, {k: v.clone() for k, v in m.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= c["patience"]:
                break
    m.load_state_dict(state)
    return m


def train_cvae(v_tr, c_tr, v_va, c_va, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    k = CVAE_CFG
    m = CVAE(v_tr.shape[1], c_tr.shape[1], k["hidden_1"], k["hidden_2"], k["latent_dim"])
    opt = torch.optim.Adam(m.parameters(), lr=k["lr"], weight_decay=k["weight_decay"])
    t = lambda a: torch.tensor(a, dtype=torch.float32)
    tl = DataLoader(TensorDataset(t(v_tr), t(c_tr)), batch_size=k["batch_size"], shuffle=True)
    vl_ = DataLoader(TensorDataset(t(v_va), t(c_va)), batch_size=k["batch_size"], shuffle=False)
    best, state, bad, ep_run, best_ep = float("inf"), None, 0, 0, 0
    for ep in range(1, k["epochs"] + 1):
        m.train()
        for vb, cb in tl:
            opt.zero_grad()
            rec, mu, lv = m(vb, cb); loss = cvae_loss(rec, vb, mu, lv, k["beta"])[0]
            loss.backward(); opt.step()
        m.eval(); tot, n = 0.0, 0
        with torch.no_grad():
            for vb, cb in vl_:
                rec, mu, lv = m(vb, cb); tot += cvae_loss(rec, vb, mu, lv, k["beta"])[0].item() * len(vb); n += len(vb)
        val = tot / n; ep_run = ep
        if val < best:
            best, state, bad, best_ep = val, {kk: vv.clone() for kk, vv in m.state_dict().items()}, 0, ep
        else:
            bad += 1
            if bad >= k["patience"]:
                break
    m.load_state_dict(state); m.eval()
    with torch.no_grad():
        mu, lv = m.encode(t(v_tr), t(c_tr))
    mu, lv = mu.numpy(), lv.numpy()
    kl = 0.5 * (mu**2 + np.exp(lv) - lv - 1).mean(0)
    diag = dict(cvae_epochs=ep_run, cvae_best_epoch=best_ep, cvae_best_val=best, total_kl=float(kl.sum()),
                active_units=int((mu.var(0) > 0.01).sum()))
    return m, diag


def plan_sources(floors_tr, rng, cap=None):
    """Source indices (local to the training subset) for floor-balanced generation."""
    src, flo = [], []
    for f in TARGET_FLOORS:
        idx = np.where(floors_tr == f)[0]
        n = len(idx)
        need = max(0, T_PER_FLOOR - n)
        if cap is not None:
            need = min(need, int(round(cap * n)))
        if n == 0 or need == 0:
            continue
        src.append(rng.choice(idx, size=need, replace=True)); flo.append(np.full(need, f))
    if not src:
        return np.empty(0, int), np.empty(0, int)
    return np.concatenate(src), np.concatenate(flo)


@torch.no_grad()
def generate(model, c_scaled_src, seed):
    torch.manual_seed(seed)
    z = torch.randn(len(c_scaled_src), model.z)
    return model.dec(torch.cat([z, torch.tensor(c_scaled_src, dtype=torch.float32)], 1)).numpy()


def fit_xgb(Xtr, ytr, Xva, yva, Xte, seed):
    preds = np.zeros((len(Xte), 5))
    for j, t in enumerate(RF):
        mdl = xgb.XGBRegressor(**XGB_BASE, **XGB_T[t], random_state=seed, verbosity=0)
        mdl.fit(Xtr, ytr[:, j], eval_set=[(Xva, yva[:, j])], verbose=False)
        p = mdl.predict(Xte)
        if t == "CQI":
            p = np.clip(np.round(p), 0, 15)
        preds[:, j] = p
    return preds


# --------------------------------------------------------------------------- main loop
def run_unit(data, ctx, level, frac, rep, done):
    seed = 42 + rep           # rep 0 reproduces the original seed-42 protocol
    tr_full = np.where(ctx["train"])[0]
    rng = np.random.default_rng(seed)
    sel = tr_full.copy() if frac >= 1 else rng.choice(tr_full, size=int(round(len(tr_full) * frac)), replace=False)
    tr = np.zeros(ctx["n"], bool); tr[sel] = True
    tm, vm = torch.tensor(tr), torch.tensor(ctx["val"])
    t0 = time.time()
    gnn = train_gnn(data, tm, vm, seed)
    emb = gnn.embed(data.x, data.edge_index, data.edge_attr).numpy()
    es = StandardScaler().fit(emb[tr]); pca = PCA(PCA_N, random_state=seed).fit(es.transform(emb[tr]))
    pc = pca.transform(es.transform(emb)).astype(np.float32)
    X = np.concatenate([pc, ctx["xg"]], 1)
    y, cond, floors = ctx["y"], ctx["cond"], ctx["floor"]
    va, te = ctx["val"], ctx["test"]
    tr_idx = np.where(tr)[0]

    # cVAE-A (raw RF) and cVAE-B (10 PCs)
    cs = StandardScaler().fit(cond[tr])
    ys = StandardScaler().fit(y[tr]); ps = StandardScaler().fit(pc[tr])
    mA, dA = train_cvae(ys.transform(y[tr]), cs.transform(cond[tr]), ys.transform(y[va]), cs.transform(cond[va]), seed)
    mB, dB = train_cvae(ps.transform(pc[tr]), cs.transform(cond[tr]), ps.transform(pc[va]), cs.transform(cond[va]), seed)

    sets = {"Baseline": (X[tr], y[tr], 0, 0)}
    for tag, cap in [("", None), (" capped", CAP)]:
        loc, _ = plan_sources(floors[tr], np.random.default_rng(seed), cap)
        g = tr_idx[loc]
        n_src = len(np.unique(g))
        if len(g):
            ya = ys.inverse_transform(generate(mA, cs.transform(cond[g]), seed))
            ya[:, 4] = np.clip(np.round(ya[:, 4]), 0, 15)
            pb = ps.inverse_transform(generate(mB, cs.transform(cond[g]), seed + 1))
            XA, yA = X[g], ya
            XB, yB = np.concatenate([pb, ctx["xg"][g]], 1), y[g]
            sd_ratio_A = float(np.mean(ya.std(0) / y[tr].std(0)))
            sd_ratio_B = float(np.mean(pb.std(0) / pc[tr].std(0)))
        else:
            XA = XB = np.empty((0, X.shape[1])); yA = yB = np.empty((0, 5)); sd_ratio_A = sd_ratio_B = np.nan
        sets[f"cVAE-A{tag}"] = (np.vstack([X[tr], XA]), np.vstack([y[tr], yA]), len(g), n_src)
        sets[f"cVAE-B{tag}"] = (np.vstack([X[tr], XB]), np.vstack([y[tr], yB]), len(g), n_src)
        ctx.setdefault("sd", {})[tag] = (sd_ratio_A, sd_ratio_B)

    mrows, prow = [], []
    for meth, (Xt, yt, nsyn, nsrc) in sets.items():
        for s in XGB_SEEDS:
            P = fit_xgb(Xt, yt, X[va], y[va], X[te], s)
            for j, t in enumerate(RF):
                yt_te = y[te, j]
                mrows.append(dict(level=level, rep=rep, method=meth, xgb_seed=s, target=t,
                                  rmse=float(np.sqrt(mean_squared_error(yt_te, P[:, j]))),
                                  mae=float(np.mean(np.abs(yt_te - P[:, j]))), r2=float(r2_score(yt_te, P[:, j])),
                                  n_real=int(tr.sum()), n_syn=int(nsyn), n_src=int(nsrc)))
            if t == "CQI":
                prow.append(pd.DataFrame(dict(level=level, rep=rep, method=meth, xgb_seed=s,
                                              node=np.where(te)[0], y=y[te, 4], pred=P[:, 4])))
    diag = []
    for v, d in [("A", dA), ("B", dB)]:
        diag.append(dict(level=level, rep=rep, variant=v, n_real=int(tr.sum()), pca_var=float(pca.explained_variance_ratio_.sum()),
                         sd_ratio=ctx["sd"][""][0 if v == "A" else 1], sd_ratio_capped=ctx["sd"][" capped"][0 if v == "A" else 1], **d))
    pd.DataFrame(mrows).to_csv(OUT / "metrics.csv", mode="a", header=not (OUT / "metrics.csv").exists(), index=False)
    pd.concat(prow).to_csv(OUT / "predictions_cqi.csv", mode="a", header=not (OUT / "predictions_cqi.csv").exists(), index=False)
    pd.DataFrame(diag).to_csv(OUT / "diagnostics.csv", mode="a", header=not (OUT / "diagnostics.csv").exists(), index=False)
    print(f"{level} rep {rep}: {time.time() - t0:.0f}s, cVAE AU A={dA['active_units']} B={dB['active_units']}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True)
    ap.add_argument("--replicates", default="0-9")
    ap.add_argument("--levels", default="100%,50%,25%,10%")
    ap.add_argument("--budget", type=float, default=520, help="stop starting new units after this many seconds")
    a = ap.parse_args()
    lo, hi = map(int, a.replicates.split("-"))
    data = torch.load(a.graph, weights_only=False).to(DEVICE)
    xg = data.x.detach().numpy()
    first7 = data.scaler_x.inverse_transform(xg[:, :7])
    ctx = dict(n=data.num_nodes, train=data.train_mask.numpy(), val=data.val_mask.numpy(), test=data.test_mask.numpy(),
               xg=xg, cond=first7.astype(np.float32), floor=np.rint(first7[:, 6]).astype(int),
               y=data.scaler_y.inverse_transform(data.y_reg.detach().numpy()).astype(np.float32))
    done = set()
    if (OUT / "diagnostics.csv").exists():
        d = pd.read_csv(OUT / "diagnostics.csv"); done = set(zip(d.level, d.rep))
    start = time.time()
    for rep in range(lo, hi + 1):
        for level in a.levels.split(","):
            if (level, rep) in done:
                continue
            if time.time() - start > a.budget:
                print("budget reached; rerun to continue"); return
            if LEVELS[level] >= 1 and rep > 0:
                pass  # 100%: same subset, different encoder / cVAE / generation seeds
            run_unit(data, ctx, level, LEVELS[level], rep, done)


if __name__ == "__main__":
    main()
