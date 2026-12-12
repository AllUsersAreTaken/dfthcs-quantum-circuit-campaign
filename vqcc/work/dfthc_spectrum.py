"""Symmetric-subspace spectrum of the dfthc two-body target (verifier convention).

The verifier subtracts the identity shifts only on diagonal index pairs:
    error_2 = || sum_rc X_rc (x) X_rc - tei - 1/2 S_pq d_rs - 1/2 S_rs d_pq ||_F
so the target stays inside the span of {E_i (x) E_j} (E_i symmetric, unit Frobenius).

On that span the identity  ||t - sum_c x_c x_c^T||^2_F + c0^2  reproduces error_2^2,
with x_c the symmetric matrix X_rc as a 2926-vector. The eigenvalues of t give the
ideal (unconstrained) floor for any number of components M >= rank(t):
    floor(M)^2 = c0^2 + sum_{k>M} lam_k^2 + sum_{lam_k<0} lam_k^2.
"""

from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
KIT = ROOT / 'data/starter_kit'
sys.path.insert(0, str(KIT))
sys.path.insert(0, str(KIT / 'starter/task3_circuits'))

import numpy as np  # noqa: E402

from verifier.reference import load_factorization  # noqa: E402
from verifier.score import load_inputs, symmetric_lower  # noqa: E402

FACT = KIT / 'baselines/FeMoCo76o113e_65_60_60_ep50000_seed0.npz'
SYSTEM = 'FeMoCo76o113e'

inputs = load_inputs(SYSTEM, FACT)
N = inputs.num_orbitals
S = inputs.S
tei = np.asarray(inputs.ref['tei'], dtype=np.float64)

T0 = tei.copy()
d = np.arange(N)
T0[:, :, d, d] += 0.5 * S[:, :, None]
T0[d, d, :, :] += 0.5 * S[None, :, :]
T0 = T0.reshape(N * N, N * N)
norm_T0_sq = float(np.sum(T0 * T0))

idx = [(p, q) for p in range(N) for q in range(p, N)]
m = len(idx)
A = np.zeros((N * N, m))
for i, (p, q) in enumerate(idx):
    scale = 1.0 / np.sqrt(2.0) if p != q else 1.0
    A[p * N + q, i] = scale
    A[q * N + p, i] = scale

t = A.T @ (T0 @ A)
t = 0.5 * (t + t.T)
norm_t_sq = float(np.sum(t * t))
c0_sq = max(0.0, norm_T0_sq - norm_t_sq)
print(f'N={N} m={m}  ||T0||^2={norm_T0_sq:.8f} ||t||^2={norm_t_sq:.8f} '
      f'c0={1e3*np.sqrt(c0_sq):.6f} mHa')

evals = np.linalg.eigvalsh(t)
pos = evals[evals > 0]
neg = evals[evals < 0]
print(f'eigenvalues >0: {pos.size}, <0: {neg.size}, max {pos[-1]:.6f}, min {neg[0]:.6f}')
neg_sq = float(np.sum(neg * neg))
print('negative part alone = %.4f mHa' % (1e3 * np.sqrt(neg_sq)))

desc = evals[::-1]
sq = np.square(desc)
tail = np.concatenate([np.cumsum(sq[::-1])[::-1], [0.0]])
print('floor(M) in mHa for M components:')
for M in (2926, 2900, 2850, 2800, 2600, 2400, 2000, 1800, 1500, 1000):
    print(f'  M={M:5d}  floor={1e3*np.sqrt(c0_sq + tail[M] + neg_sq):9.4f}')

# Validate the identity on the installed rank-65 factorization.
params = load_factorization(FACT)
raw_u = np.asarray(params['U'], dtype=np.float64)
u = raw_u / np.linalg.norm(raw_u, axis=-1, keepdims=True)
u = u.reshape(-1, 60, N)
X = np.einsum('tjp,tjq,tjl->tlpq', u, u, inputs.w, optimize=True)
X = symmetric_lower(X)
xc = X.reshape(-1, N * N) @ A
res_sq = norm_t_sq - 2.0 * float(np.sum(xc * (xc @ t))) + float(np.sum((xc @ xc.T) ** 2))
print('installed rank-65: err_2 via identity = %.4f mHa   (verifier: 16.1332)'
      % (1e3 * np.sqrt(max(0.0, c0_sq + res_sq))))
print('  components:', xc.shape, ' sum ||x_c||^2 =', float(np.sum(xc * xc)))

json.dump({'c0_mHa': 1e3 * np.sqrt(c0_sq), 'neg_mHa': 1e3 * np.sqrt(neg_sq),
           'floor_by_M': {str(M): 1e3 * np.sqrt(c0_sq + tail[M] + neg_sq)
                          for M in (2926, 2900, 2800, 2600, 2400, 2000, 1800, 1000)}},
          open(ROOT / 'work/dfthc_spectrum.json', 'w'), indent=2)
np.save(ROOT / 'work/dfthc_t_matrix.npy', t)
np.save(ROOT / 'work/dfthc_basis.npy', A)
np.save(ROOT / 'work/dfthc_t_evals.npy', evals)
np.save(ROOT / 'work/dfthc_t_evecs.npy', np.linalg.eigh(t)[1])
print('saved work/dfthc_t_matrix.npy, dfthc_basis.npy, dfthc_t_evals.npy, dfthc_t_evecs.npy')
