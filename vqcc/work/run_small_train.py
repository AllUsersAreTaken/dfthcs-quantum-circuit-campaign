"""Train a small-shape DF-THC factorization (first-principles shape axis).

Usage: python work/run_small_train.py R B C [EPOCHS] [LR]
Runs from the starter kit root, seeds from the packaged baseline, writes
starter/task1_factorization/runs/small_R_B_C.npz
"""
import os
import sys

KIT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "starter_kit")
os.chdir(KIT)
sys.path.insert(0, KIT)

from starter.task1_factorization.train_df_thc_qaggle import train_system  # noqa: E402

R, B, C = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
epochs = int(sys.argv[4]) if len(sys.argv) > 4 else 20000
lr = float(sys.argv[5]) if len(sys.argv) > 5 else 5e-4

train_system(
    "FeMoCo76o113e",
    epochs=epochs,
    lr=lr,
    print_interval=500,
    rank=R,
    bases=B,
    copies=C,
    save=True,
    output_file=f"starter/task1_factorization/runs/small_{R}_{B}_{C}.npz",
)
