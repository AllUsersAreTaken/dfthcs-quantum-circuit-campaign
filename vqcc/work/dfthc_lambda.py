"""Reproduce the dfthcsos metrics from the factorization and split Lambda.

Lambda = lambda_h1 + lambda_h2, with

    lambda_h2 = 1/4 sum_(r,c) ( sum_b |w_b| + |W_rc + sum_b w_b| )^2

Lowers the score directly: `lambda_eff = sqrt(E_gap * (2 Lambda - E_gap))`.

Usage:
    python dfthc_lambda.py [SUBMISSION.npz]
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / 'vqcc/third_party/verifiers'))

from dfthcsos.verify import evaluate_words, load_inputs  # noqa: E402


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else 'dfthc_b0/submission.npz'
    z = np.load(path)
    inputs = load_inputs(path)
    # The verifier uses the normalized `w` and `W`, not the raw npz arrays.
    w_b, W_rc = np.asarray(inputs.w, dtype=np.float64), np.asarray(inputs.W, dtype=np.float64)

    lambda_h2 = 0.25 * np.sum(
        (np.abs(w_b).sum(axis=1) + np.abs(W_rc + w_b.sum(axis=1))) ** 2
    )
    print(f'w_b {w_b.shape}, W_rc {W_rc.shape}')
    print(f'max |W_rc + sum_b w_b| = {np.abs(W_rc + w_b.sum(axis=1)).max():.3e}')
    print(f'max |w_b| = {np.abs(w_b).max():.4e}')

    metrics = evaluate_words(inputs, z['angle_words'], z['tree_edges'], 12)
    Lambda = metrics['Lambda']
    print(f'\nmetrics: error_1 {1e3 * metrics["error_1"]:.4f} mHa, '
          f'error_2 {1e3 * metrics["error_2"]:.4f} mHa')
    print(f'Lambda {Lambda:.6f}   E_gap {metrics["E_gap"]:.6f}   '
          f'lambda_eff {metrics["lambda_eff"]:.6f}')
    print(f'split: lambda_h2 {lambda_h2:.6f} ({100 * lambda_h2 / Lambda:.1f}%), '
          f'lambda_h1 {Lambda - lambda_h2:.6f}')


if __name__ == '__main__':
    main()
