"""Rank-drop scan: which rho can be removed with the least two-body error?

Continuous mode (no angle rounding): error_2 = ||Z - T0||_F with
Z = sum_(rho c) X^(rho c) (x) X^(rho c), T0 = (S (x) I + I (x) S)/2 + tei.
Prints the ranking, then writes truncated factorizations work/dfthc_drop{K}.npz.

Usage: python dfthc_rankdrop.py [K1 K2 ...]
"""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
KIT = ROOT / 'data/starter_kit'
sys.path.insert(0, str(KIT))
sys.path.insert(0, str(KIT / 'starter/task3_circuits'))

import numpy as np  # noqa: E402

from verifier.reference import FACTORIZATION_KEYS, load_factorization  # noqa: E402
from verifier.score import load_inputs, symmetric_lower  # noqa: E402

FACT = KIT / 'baselines/FeMoCo76o113e_65_60_60_ep50000_seed0.npz'
SYSTEM = 'FeMoCo76o113e'

params = load_factorization(FACT)
inputs = load_inputs(SYSTEM, FACT)
w, W, S, beta_1 = inputs.w, inputs.W, inputs.S, inputs.beta_1
r_total, B, C = w.shape
N = inputs.num_orbitals
tei = np.asarray(inputs.ref['tei'], dtype=np.float64)

# X^(rho c) from the exact normalized U rows (continuous mode).
raw_u = np.asarray(params['U'], dtype=np.float64)
u = raw_u / np.linalg.norm(raw_u, axis=-1, keepdims=True)
u = u.reshape(r_total, B, N)
X = np.einsum('tjp,tjq,tjl->tlpq', u, u, w, optimize=True)   # (R,C,N,N)
X = np.tril(X) + np.swapaxes(np.tril(X, k=-1), -1, -2)
print('w', w.shape, 'U', params['U'].shape, 'H2_I', params['H2_I'].shape,
      'e1_shift', float(np.abs(u).sum() * 0))

T0 = 0.5 * (np.einsum('pq,rs->pqrs', S, np.eye(N)) + np.einsum('pq,rs->pqrs', np.eye(N), S)) + tei
T0 = T0.reshape(N * N, N * N)

M = X.reshape(r_total * C, N * N)        # rows = (rho, c)
Z = M.T @ M
G = Z - T0
base = float(np.sqrt(np.sum(G * G)))
print(f'rank {r_total}: error_2 = {1e3*base:.4f} mHa')

# Removing rho t removes Y_t = sum_c x_(t,c) x_(t,c)^T.
cands = []
for t in range(r_total):
    Mt = M[t * C:(t + 1) * C]
    Y = Mt.T @ Mt
    err = float(np.sqrt(np.sum((G - Y) ** 2)))
    cands.append((err, t))
cands.sort()
print('single-drop ranking (error_2 mHa):')
for err, t in cands[:8]:
    print(f'  drop rho {t:3d} -> {1e3*err:.4f}  (+{1e3*(err-base):.4f})')

ks = [int(a) for a in sys.argv[1:]] or [1, 2, 3]
drop: list[int] = []
Ysum = np.zeros_like(G)
for k in ks:
    while len(drop) < k:
        best = min(
            ((float(np.sqrt(np.sum((G - Ysum - M[t*C:(t+1)*C].T @ M[t*C:(t+1)*C]) ** 2))), t)
             for t in range(r_total) if t not in drop)
        )
        drop.append(best[1])
        Ysum = Ysum + M[best[1]*C:(best[1]+1)*C].T @ M[best[1]*C:(best[1]+1)*C]
    keep = [t for t in range(r_total) if t not in drop]
    err = float(np.sqrt(np.sum((G - Ysum) ** 2)))
    out = ROOT / 'work' / f'dfthc_drop{k}.npz'
    trunc = {key: np.asarray(params[key]) for key in FACTORIZATION_KEYS}
    trunc['U'] = np.asarray(params['U'])[keep]
    trunc['W'] = np.asarray(params['W'])[keep]
    trunc['H2_I'] = np.asarray(params['H2_I'])[keep]
    np.savez(out, **trunc)
    print(f'k={k}: drop {drop} -> continuous error_2 {1e3*err:.4f} mHa, wrote {out}')
