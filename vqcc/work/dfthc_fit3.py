"""Cost-aware fit: orthonormal frames, so the weights are eigenvalues.

For a group with orthonormal u_b the reachable set is {V D V^T, D diagonal} and
the 1-norm sum_b |w_b| is bounded below by the nuclear norm of X_c, which is what
lambda_H2 = 1/4 sum (|w_B| + sum_b |w_b|)^2 charges. The block update is the same
exact PSD solve (the Gram K = (u_b.u_b')^2 is the identity for an orthonormal
frame). H2_I is written as W_old + sum_b w so that W is unchanged.

Usage: python dfthc_fit3.py RANK SWEEPS OUT.npz
"""

from __future__ import annotations

import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
KIT = ROOT / 'data/starter_kit'
sys.path.insert(0, str(KIT))

import numpy as np  # noqa: E402

from verifier.reference import FACTORIZATION_KEYS, load_factorization  # noqa: E402

FACT = KIT / 'baselines/FeMoCo76o113e_65_60_60_ep50000_seed0.npz'
N, B, C = 76, 60, 60
rank = int(sys.argv[1])
sweeps = int(sys.argv[2])
out_path = pathlib.Path(sys.argv[3])

tri = np.triu_indices(N)
off = tri[0] != tri[1]
sq2 = np.sqrt(2.0)
t = np.load(ROOT / 'work/dfthc_t_matrix.npy')
m = t.shape[0]
tn = float(np.sum(t * t))


def vec(X):
    x = np.asarray(X)[tri].copy()
    x[off] *= sq2
    return x


def comps(Ur, Wr):
    return np.stack([vec((Ur.T * Wr[:, c]) @ Ur) for c in range(C)])


def gerr(Xv):
    S = Xv.T @ Xv
    return float(np.sqrt(max(0.0, tn - 2.0 * np.sum(Xv * (Xv @ t)) + np.sum(S * S))))


p = load_factorization(FACT)
raw = np.asarray(p['U'], dtype=np.float64)[:rank]
raw /= np.linalg.norm(raw, axis=2, keepdims=True)
w0 = np.asarray(p['W'], dtype=np.float64)[:rank]

# Orthonormal frame from each group's aggregate: V_r = top-60 eigenvectors of
# sum_c X_c (which is the group's total two-body mass).
U = np.zeros((rank, B, N))
W = np.zeros((rank, B, C))
for r in range(rank):
    Xsum = np.zeros((N, N))
    for c in range(C):
        Xc = (raw[r].T * w0[r][:, c]) @ raw[r]
        Xsum += Xc     # aggregate over c (signed weights keep the total operator)
    ev, Q = np.linalg.eigh(Xsum)
    idx = np.argsort(-np.abs(ev))[:B]
    V = Q[:, idx]
    U[r] = V.T
    for c in range(C):
        Xc = (raw[r].T * w0[r][:, c]) @ raw[r]
        W[r, :, c] = np.diag(V.T @ Xc @ V)

X = np.concatenate([comps(U[r], W[r]) for r in range(rank)], axis=0)
print('orthonormal-frame init err_2 = %.4f mHa' % (1e3 * gerr(X)), flush=True)
print('sum |w| = %.4f  (tournament %d rows: %.4f)'
      % (np.abs(W).sum(), rank, np.abs(w0).sum()), flush=True)

R = t - X.T @ X
best = (gerr(X), W.copy(), U.copy())
for sweep in range(sweeps):
    t0 = time.time()
    for r in range(rank):
        sl = slice(r * C, (r + 1) * C)
        Xold = X[sl].copy()
        Rex = R + Xold.T @ Xold
        Phi = np.stack([vec(np.outer(U[r][b], U[r][b])) for b in range(B)], axis=1)
        for _ in range(2):
            M = Phi.T @ (Rex @ Phi)
            ev, Ue = np.linalg.eigh(0.5 * (M + M.T))
            Wr = Ue * np.sqrt(np.clip(ev, 0.0, None))     # orthonormal frame: K = I
            Xr = comps(U[r], Wr)
        R += Xold.T @ Xold - Xr.T @ Xr
        X[sl] = Xr
        W[r] = Wr
    err = gerr(X)
    print('sweep %3d err_2 = %8.4f mHa  sum|w| = %.4f  (%.1fs)'
          % (sweep, 1e3 * err, np.abs(W).sum(), time.time() - t0), flush=True)
    if err < best[0]:
        best = (err, W.copy(), U.copy())

err_b, W_b, U_b = best
print('best err_2 = %.4f mHa  sum|w| = %.4f' % (1e3 * err_b, np.abs(W_b).sum()))
W_old = np.asarray(p['H2_I'], dtype=np.float64) - np.asarray(p['W'], dtype=np.float64).sum(axis=1)
keep = {k: np.asarray(p[k]) for k in FACTORIZATION_KEYS}
keep['U'] = U_b
keep['W'] = W_b
keep['H2_I'] = W_old[:rank] + W_b.sum(axis=1)
np.savez(out_path, **keep)
print('wrote', out_path)
