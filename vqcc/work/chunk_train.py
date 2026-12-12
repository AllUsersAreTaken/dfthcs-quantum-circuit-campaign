"""Chunked rho-annealed training that checkpoints every chunk.

Usage: python work/chunk_train.py R B C

Chunks (epochs, lr, rho):
  1500 3e-4 1e-4 | 1500 1.5e-4 1e-3 | 1500 8e-5 1e-2 | 1500 4e-5 5e-2 | 1000 2e-5 1e-1

Chunk 0 warm-starts from the norm-ordered baseline slice; each later chunk
warm-starts from the previous chunk's npz.  Every chunk is saved, so a
checkpoint can be screened or the chain stopped at any point.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KIT = os.path.join(ROOT, "data", "starter_kit")
os.chdir(KIT)
sys.path.insert(0, KIT)

import numpy as np  # noqa: E402

from starter.task1_factorization.solution_io import read_factorization  # noqa: E402
from starter.task1_factorization.train_df_thc_qaggle import train_system  # noqa: E402

BASE = os.path.join(KIT, "baselines", "FeMoCo76o113e_65_60_60_ep50000_seed0.npz")
SCHEDULE = [(1500, 3e-4, 1e-4), (1500, 1.5e-4, 1e-3), (1500, 8e-5, 1e-2),
            (1500, 4e-5, 5e-2), (1000, 2e-5, 1e-1)]

R, B, C = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
first = int(sys.argv[4]) if len(sys.argv) > 4 else 0


def seed_from_baseline():
    params, _ = read_factorization(BASE)
    U = np.asarray(params["U"], dtype=np.float64)
    W = np.asarray(params["W"], dtype=np.float64)
    H2_I = np.asarray(params["H2_I"], dtype=np.float64)
    weight = np.linalg.norm(U, axis=(1, 2)) * np.abs(W).sum(axis=(1, 2))
    order = np.argsort(-weight)[:R]
    path = os.path.join(ROOT, "work", f"seed_{R}_{B}_{C}.npz")
    if os.path.exists(path):
        os.remove(path)
    np.savez(
        path,
        U=U[order][:, :B, :],
        W=W[order][:, :B, :],
        H2_I=H2_I[order][:, :C],
        H1_I=np.asarray(params["H1_I"]),
        Hsym_lower=np.asarray(params["Hsym_lower"]),
    )
    return path


seed = seed_from_baseline() if first == 0 else None
for k in range(first, len(SCHEDULE)):
    epochs, lr, rho = SCHEDULE[k]
    if k > 0:
        seed = os.path.join(KIT, "starter", "task1_factorization", "runs", f"r_{R}_{B}_{C}_c{k - 1}.npz")
    out = f"starter/task1_factorization/runs/r_{R}_{B}_{C}_c{k}.npz"
    print(f"=== chunk {k}: {epochs} epochs lr {lr} rho {rho} seed {seed}", flush=True)
    train_system(
        "FeMoCo76o113e",
        epochs=epochs,
        lr=lr,
        rho=rho,
        print_interval=500,
        rank=R,
        bases=B,
        copies=C,
        save=True,
        seed_solution_file=os.path.abspath(seed),
        output_file=out,
    )
