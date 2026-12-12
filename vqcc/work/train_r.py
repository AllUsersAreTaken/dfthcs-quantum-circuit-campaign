"""Train one shape from a norm-ordered slice of the packaged baseline.

Usage: python work/train_r.py R B C [EPOCHS] [LR] [SEEDFILE]

The baseline's rho blocks are reordered by descending weight (||U[r]||_2 *
||W[r]||_1) before slicing, so the kept R blocks are the most important ones.
The sliced seed is written under work/ and the trained factorization to
data/starter_kit/starter/task1_factorization/runs/.
"""
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KIT = os.path.join(ROOT, "data", "starter_kit")
os.chdir(KIT)
sys.path.insert(0, KIT)

import numpy as np  # noqa: E402

from starter.task1_factorization.solution_io import read_factorization  # noqa: E402
from starter.task1_factorization.train_df_thc_qaggle import train_system  # noqa: E402

BASE = os.path.join(KIT, "baselines", "FeMoCo76o113e_65_60_60_ep50000_seed0.npz")
R, B, C = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
epochs = int(sys.argv[4]) if len(sys.argv) > 4 else 20000
lr = float(sys.argv[5]) if len(sys.argv) > 5 else 3e-4
seed_file = sys.argv[6] if len(sys.argv) > 6 else None

if seed_file is None:
    params, _ = read_factorization(BASE)
    U = np.asarray(params["U"], dtype=np.float64)
    W = np.asarray(params["W"], dtype=np.float64)
    H2_I = np.asarray(params["H2_I"], dtype=np.float64)
    weight = np.linalg.norm(U, axis=(1, 2)) * np.abs(W).sum(axis=(1, 2))
    order = np.argsort(-weight)[:R]
    seed_path = os.path.join(ROOT, "work", f"seed_{R}_{B}_{C}.npz")
    if os.path.exists(seed_path):
        os.remove(seed_path)
    np.savez(
        seed_path,
        U=U[order][:, :B, :],
        W=W[order][:, :B, :],
        H2_I=H2_I[order][:, :C],
        H1_I=np.asarray(params["H1_I"]),
        Hsym_lower=np.asarray(params["Hsym_lower"]),
    )
    seed_file = seed_path
    print(f"seed written: {seed_path} with the {R} heaviest rho blocks")

train_system(
    "FeMoCo76o113e",
    epochs=epochs,
    lr=lr,
    print_interval=500,
    rank=R,
    bases=B,
    copies=C,
    save=True,
    seed_solution_file=os.path.abspath(seed_file),
    output_file=f"starter/task1_factorization/runs/r_{R}_{B}_{C}.npz",
)
