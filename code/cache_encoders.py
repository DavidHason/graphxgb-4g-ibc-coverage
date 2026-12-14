"""Train the Graph-XGB encoder once per evaluation unit and cache its 10 PCs and multitask outputs.
Usage: python cache_encoders.py PROTOCOL [PROTOCOL ...]"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

import pipeline as P
from splits import units

CACHE = Path(os.environ.get("GXB_CACHE", Path(__file__).resolve().parents[1] / "cache"))


def path(u):
    return CACHE / f"enc_{u['protocol']}_r{u['rep']}_f{u['fold']}.npz"


def main():
    d, ctx = P.load()
    CACHE.mkdir(exist_ok=True)
    for prot in sys.argv[1:]:
        for u in units(ctx, prot):
            p = path(u)
            if p.exists():
                continue
            t0 = time.time()
            pc, direct = P.encode(d, u["tr"], u["va"], u["seed"])
            np.savez_compressed(p, pc=pc, direct=direct, tr=u["tr"], va=u["va"], te=u["te"])
            print(f"{p.name} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
