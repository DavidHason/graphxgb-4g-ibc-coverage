"""Graph-XGB core: GATv2 encoder (SpiderGNN), its multitask training, and the XGBoost settings per indicator.

Extracted unchanged from the original Graph-XGB experiment code (encoder architecture, loss, task weights and
per-indicator XGBoost hyper-parameters); the generative-augmentation parts of that code are not used in this
paper and were removed.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GATv2Conv

DEVICE = torch.device("cpu")
RF = ["RSSI", "RSRP", "RSRQ", "SNR", "CQI"]
PCA_N = 10
TASK_W = torch.tensor([1.0, 1.0, 2.0, 2.0, 1.0])
GNN_CFG = dict(hidden=32, heads=4, dropout=0.3, lr=1e-3, weight_decay=0.01, epochs=3000, patience=300)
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


