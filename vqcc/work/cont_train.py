"""Continue a factorization from a checkpoint with an explicit chunk schedule.

Usage:
    python work/cont_train.py R B C "EP,LR,RHO;EP,LR,RHO;..." [FIRST] [SEED.npz]

Chunk 0 defaults to a weight-sorted slice of the packaged baseline; each later
chunk warm-starts from the previous chunk's npz, so a run can stop at any
checkpoint.  Thread counts are capped so the process does not fight the rest of
the machine for all 16 cores.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=4")

import sys  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KIT = os.path.join(ROOT, "data", "starter_kit")
os.chdir(KIT)
sys.path.insert(0, KIT)

import numpy as np  # noqa: E402

from starter.task1_factorization.solution_io import read_factorization  # noqa: E402
from starter.task1_factorization.train_df_thc_qaggle import train_system  # noqa: E402

BASE = os.path.join(KIT, "baselines", "FeMoCo76o113e_65_60_60_ep50000_seed0.npz")
RUNS = os.path.join(KIT, "starter", "task1_factorization", "runs")

R, B, C = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
schedule = [
    (int(p.split(",")[0]), float(p.split(",")[1]), float(p.split(",")[2]))
    for p in sys.argv[4].split(";")
]
first = int(sys.argv[5]) if len(sys.argv) > 5 else 0
seed = sys.argv[6] if len(sys.argv) > 6 else None


def slice_seed():
    params, _ = read_factorization(BASE)
    U = np.asarray(params["U"], dtype=np.float64)
    W = np.asarray(params["W"], dtype=np.float64)
    H2_I = np.asarray(params["H2_I"], dtype=np.float64)
    weight = np.linalg.norm(U, axis=(1, 2)) * np.abs(W).sum(axis=(1, 2))
    order = np.argsort(-weight)[:R]
    path = os.path.join(ROOT, "work", f"seed_{R}_{B}_{C}.npz")
    if os.path.exists(path):
        os.remove(path)
    np.savez(path, U=U[order][:, :B, :], W=W[order][:, :B, :], H2_I=H2_I[order][:, :C],
             H1_I=np.asarray(params["H1_I"]), Hsym_lower=np.asarray(params["Hsym_lower"]))
    return path


for k in range(first, len(schedule)):
    epochs, lr, rho = schedule[k]
    if seed is None:
        seed = slice_seed() if k == 0 else os.path.join(RUNS, f"c_{R}_{B}_{C}_{k - 1}.npz")
    out = f"starter/task1_factorization/runs/c_{R}_{B}_{C}_{k}.npz"
    print(f"=== chunk {k}: {epochs} ep, lr {lr}, rho {rho}, seed {os.path.basename(seed)}", flush=True)
    train_system("FeMoCo76o113e", epochs=epochs, lr=lr, rho=rho, print_interval=250,
                 rank=R, bases=B, copies=C, save=True,
                 seed_solution_file=os.path.abspath(seed), output_file=out)
    seed = os.path.join(RUNS, f"c_{R}_{B}_{C}_{k}.npz") if k + 1 < len(schedule) else None
