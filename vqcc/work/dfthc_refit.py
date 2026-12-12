"""Re-fit the FeMoCo76o113e DF-THC factorization at a smaller (R, B, C).

Seeds from the shipped baseline (top-left block of U/W), freezes the symmetry
shift, and writes runs/refit_<R>_<B>_<C>.npz.  Score the result with
dfthc_lambda.py after rebuilding the angle words.

Usage:
    python dfthc_refit.py --rank 60 --bases 60 --copies 60 --epochs 300
"""

from __future__ import annotations

import argparse
import os
import pathlib
import sys

KIT = pathlib.Path(__file__).resolve().parent.parent / 'data/starter_kit'
sys.path.insert(0, str(KIT))

from starter.task1_factorization.train_df_thc_qaggle import train_system  # noqa: E402

BASELINE = KIT / 'baselines/FeMoCo76o113e_65_60_60_ep50000_seed0.npz'


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--rank', type=int, default=60)
    ap.add_argument('--bases', type=int, default=60)
    ap.add_argument('--copies', type=int, default=60)
    ap.add_argument('--epochs', type=int, default=300)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    runs = pathlib.Path(__file__).resolve().parent / 'runs'
    runs.mkdir(exist_ok=True)
    out = runs / f'refit_{args.rank}_{args.bases}_{args.copies}.npz'
    if out.exists():
        os.remove(out)

    train_system(
        'FeMoCo76o113e',
        epochs=args.epochs,
        lr=args.lr,
        rank=args.rank,
        bases=args.bases,
        copies=args.copies,
        seed=args.seed,
        print_interval=max(1, args.epochs // 10),
        seed_solution_file=str(BASELINE),
        output_file=str(out),
    )


if __name__ == '__main__':
    main()
