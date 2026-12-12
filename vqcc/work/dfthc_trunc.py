"""Try to lower Lambda by truncating small w_b terms, keeping error_2 under 20 mHa.

The angle words encode the u_b vectors only; w_b is a classical weight tensor, so
zeroing small weights keeps the circuits (and T, Q) unchanged and moves only
lambda_eff.  Score = lambda_eff * 93237 * 730.

Usage:
    python dfthc_trunc.py [SUBMISSION.npz]
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / 'vqcc/third_party/verifiers'))

from dfthcsos.scoreinfra.dfthc_math import evaluate_dfthc_angle_words  # noqa: E402
from dfthcsos.verify import load_inputs  # noqa: E402

T_TOTAL = 93237
Q_TOTAL = 730
ERROR_LIMIT = 0.020


def score_of(metrics: dict) -> float:
    if not (metrics['error_1'] < ERROR_LIMIT and metrics['error_2'] < ERROR_LIMIT):
        return float('inf')
    if not metrics['gap_in_domain']:
        return float('inf')
    return metrics['lambda_eff'] * T_TOTAL * Q_TOTAL


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else 'dfthc_b0/submission.npz'
    z = np.load(path)
    inputs = load_inputs(path)
    words, tree = z['angle_words'], z['tree_edges']
    w, W = np.asarray(inputs.w, dtype=np.float64), np.asarray(inputs.W, dtype=np.float64)

    def run(w_try: np.ndarray, label: str) -> dict:
        m = evaluate_dfthc_angle_words(
            words, w_try, W, inputs.S, inputs.beta_1, inputs.ref,
            brot=12, tree_edges=tree, energy_upper=inputs.energy_upper,
        )
        zeroed = 100.0 * np.mean(w_try == 0.0)
        print(f'{label:>14}  zeroed {zeroed:5.1f}%  Lambda {m["Lambda"]:9.4f}  '
              f'lambda_eff {m["lambda_eff"]:8.4f}  e1 {1e3 * m["error_1"]:6.3f}  '
              f'e2 {1e3 * m["error_2"]:7.3f} mHa  score {score_of(m):.6e}')
        return m

    base = run(w, 'baseline')
    print(f'baseline score {score_of(base):.6e}\n')

    best = (score_of(base), 'baseline', w)
    for tau in (0.002, 0.005, 0.01, 0.015, 0.02, 0.03, 0.05):
        w_try = np.where(np.abs(w) < tau, 0.0, w)
        m = run(w_try, f'tau {tau}')
        if score_of(m) < best[0]:
            best = (score_of(m), f'tau {tau}', w_try)

    print()
    for keep in (55, 50, 45, 40, 35, 30, 25):
        order = np.argsort(-np.abs(w), axis=1)
        mask = np.zeros(w.shape, dtype=bool)
        np.put_along_axis(mask, order[:, :keep, :], True, axis=1)
        w_try = np.where(mask, w, 0.0)
        m = run(w_try, f'top {keep}')
        if score_of(m) < best[0]:
            best = (score_of(m), f'top {keep}', w_try)

    print(f'\nbest: {best[1]}  score {best[0]:.6e}  '
          f'({score_of(base) / best[0]:.4f}x)')
    if best[1] != 'baseline':
        out = dict(np.load(path))
        out['W'] = best[2].astype(np.float32)
        np.savez('dfthc_trunc.npz', **out)
        print('wrote dfthc_trunc.npz')


if __name__ == '__main__':
    main()
