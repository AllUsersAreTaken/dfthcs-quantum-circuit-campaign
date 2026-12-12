"""Diagnostic: is the block-coordinate group update descending at reduced rank?

Prints the global error after every group of one sweep at the given rank, plus the
local objective before/after the very first group.
"""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
KIT = ROOT / 'data/starter_kit'
sys.path.insert(0, str(KIT))

import numpy as np  # noqa: E402

from verifier.reference import load_factorization  # noqa: E402

N, B, C = 76, 60, 60
rank = int(sys.argv[1]) if len(sys.argv) > 1 else 64
tri = np.triu_indices(N)
off = tri[0] != tri[1]
sq2 = np.sqrt(2.0)


def vec(X):
    x = np.asarray(X)[tri].copy()
    x[off] *= sq2
    return x


def comps(Ur, Wr):
    return np.stack([vec((Ur.T * Wr[:, c]) @ Ur) for c in range(C)])


def phi_matrix(Ur):
    Z = np.empty((t.shape[0], B))
    for b in range(B):
        u = Ur[b]
        Z[:, b] = vec(np.outer(u, u))
    return Z


t = np.load(ROOT / 'work/dfthc_t_matrix.npy')
tn = float(np.sum(t * t))
p = load_factorization(KIT / 'baselines/FeMoCo76o113e_65_60_60_ep50000_seed0.npz')
U = np.asarray(p['U'], dtype=np.float64)[:rank]
U = U / np.linalg.norm(U, axis=1, keepdims=True)
W = np.asarray(p['W'], dtype=np.float64)[:rank].copy()
X = np.concatenate([comps(U[r], W[r]) for r in range(rank)], axis=0)


def gerr(Xv):
    S = Xv.T @ Xv
    return 1e3 * float(np.sqrt(max(0.0, tn - 2.0 * np.sum(Xv * (Xv @ t)) + np.sum(S * S))))


print('start err_2 = %.4f mHa' % gerr(X))
R = t - X.T @ X
for r in range(rank):
    sl = slice(r * C, (r + 1) * C)
    Xr = X[sl]
    Xold = Xr.copy()
    Phi = phi_matrix(U[r])
    K = (U[r] @ U[r].T) ** 2
    Bc = np.linalg.cholesky(K).T
    Binv = np.linalg.inv(Bc)
    Rex = R + Xold.T @ Xold
    loc_before = float(np.sqrt(np.sum((Rex - Xold.T @ Xold) ** 2)))
    M = Phi.T @ (Rex @ Phi)
    G = Binv.T @ M @ Binv
    ev, Ue = np.linalg.eigh(0.5 * (G + G.T))
    Wr = Binv @ (Ue * np.sqrt(np.clip(ev, 0.0, None)))
    Xr = comps(U[r], Wr)
    loc_after = float(np.sqrt(np.sum((Rex - Xr.T @ Xr) ** 2)))
    R += Xold.T @ Xold - Xr.T @ Xr
    X[sl] = Xr
    print('group %2d  local %.5f -> %.5f   global %.4f mHa' % (r, loc_before, loc_after, gerr(X)))
print('final err_2 = %.4f mHa' % gerr(X))
