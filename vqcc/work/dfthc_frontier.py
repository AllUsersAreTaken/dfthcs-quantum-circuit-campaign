"""Rank vs accuracy frontier for dfthcsos, computed with the exact t-space identity.

For each rank r the retained groups are the r with the smallest individual
contribution is dropped first (greedy, measured), and

    error_2^2 = ||t - sum_c x_c x_c^T||^2

is evaluated in the compressed 2926-dim space. Circuit numbers use the measured
build rules: L = N + r*B, K = ceil((N-1)/J), J*brot <= 105 (QUBIT_CAP 128 minus
selection 12 minus workspace 11), T_angles = 2*K*(L-2), heuristic T = 13,757,
Q = 90 + J*brot + 544.
"""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
KIT = ROOT / 'data/starter_kit'
sys.path.insert(0, str(KIT))

import numpy as np  # noqa: E402

from verifier.reference import load_factorization  # noqa: E402
from verifier.score import load_inputs  # noqa: E402

FACT = KIT / 'baselines/FeMoCo76o113e_65_60_60_ep50000_seed0.npz'
N, B, C, BROT = 76, 60, 60, 12
LAMBDA_EFF = 49.30136925057438          # measured on the rank-65 build
HEUR_T = 13_757                          # measured (outer 846 + inner 9461 + givens 3450)

t = np.load(ROOT / 'work/dfthc_t_matrix.npy')
m = t.shape[0]
tri = np.triu_indices(N)
off = tri[0] != tri[1]
tn = float(np.sum(t * t))
sq2 = np.sqrt(2.0)


def vec_sym(X):
    x = np.asarray(X)[tri].copy()
    x[off] *= sq2
    return x


params = load_factorization(FACT)
U = np.asarray(params['U'], dtype=np.float64)
U = U / np.linalg.norm(U, axis=-1, keepdims=True)
w = np.asarray(params['W'], dtype=np.float64)
R65 = U.shape[0]

# Per-group contribution to ||t||: ||sum_c x_c x_c^T|| (measured, not assumed).
Xfull = np.empty((R65 * C, m))
for r in range(R65):
    for c in range(C):
        Xfull[r * C + c] = vec_sym((U[r].T * w[r][:, c]) @ U[r])
group_mass = np.array([np.sqrt(max(0.0, float(np.sum((Xfull[r * C:(r + 1) * C].T
                                                        @ Xfull[r * C:(r + 1) * C]) ** 2))))
                       for r in range(R65)])
order = np.argsort(group_mass)                      # drop the smallest-mass groups first
print('group mass (sorted asc, first 10):', (1e3 * np.sort(group_mass)[:10]).round(2))

print('\n rank     L    K  J   T_angles   T_total   Q    err_2(mHa)   score')
for r in range(R65, 40, -1):
    keep = np.sort(order[R65 - r:]) if r < R65 else np.arange(R65)
    Xk = Xfull[np.concatenate([np.arange(g * C, (g + 1) * C) for g in keep])]
    S = Xk.T @ Xk
    err = float(np.sqrt(max(0.0, tn - 2.0 * np.sum(Xk * (Xk @ t)) + np.sum(S * S))))
    L = N + r * B
    J = min(8, 105 // BROT)
    K = -(-(N - 1) // J)
    T_ang = 2 * K * (L - 2)
    T = T_ang + HEUR_T
    Q = 90 + J * BROT + 544
    score = LAMBDA_EFF * T * Q
    flag = 'PASS' if 1e3 * err <= 20.0 else 'fail'
    print(f'{r:5d} {L:6d} {K:3d} {J:2d} {T_ang:10d} {T:9d} {Q:5d}   '
          f'{1e3*err:8.3f} {score:14.6g}  {flag}')
