"""Corrected reduced-rank DFTHC fitter (Gauss-Seidel block updates, monotone).

Per group the verifier builds X_c = sum_b w[b,c] u_b u_b^T from B=60 unit rows.
With Phi = [vec(u_b u_b^T)] and Phi^T Phi = K = (u_b.u_b')^2, Phi = Q Bc
(Bc^T Bc = K), the optimal block is G = PSD(Bc^-T (Phi^T R_ex Phi) Bc^-1) and
w = Bc^-1 eigroot(G). The residual is updated after every group, so each update
is guaranteed not to increase ||t - sum_c x_c x_c^T||.

Usage: python dfthc_fit2.py RANK SWEEPS [OUT.npz] [--frame]
"""

from __future__ import annotations

import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
KIT = ROOT / 'data/starter_kit'
sys.path.insert(0, str(KIT))

import numpy as np  # noqa: E402

from verifier.reference import load_factorization  # noqa: E402

FACT = KIT / 'baselines/FeMoCo76o113e_65_60_60_ep50000_seed0.npz'
N, B, C = 76, 60, 60
USE_FRAME = '--frame' in sys.argv
args = [a for a in sys.argv[1:] if not a.startswith('--')]
rank = int(args[0])
sweeps = int(args[1])
out = pathlib.Path(args[2]) if len(args) > 2 else ROOT / 'work' / f'dfthc_fit2_r{rank}.npz'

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


def mat(x):
    v = np.asarray(x).copy()
    v[off] /= sq2
    X = np.zeros((N, N))
    X[tri] = v
    return X + np.triu(X, 1).T


def comps(Ur, Wr):
    return np.stack([vec((Ur.T * Wr[:, c]) @ Ur) for c in range(C)])


def phi_mat(Ur):
    Z = np.empty((m, B))
    for b in range(B):
        u = Ur[b]
        Z[:, b] = vec(np.outer(u, u))
    return Z


def gerr(Xv):
    S = Xv.T @ Xv
    return float(np.sqrt(max(0.0, tn - 2.0 * np.sum(Xv * (Xv @ t)) + np.sum(S * S))))


p = load_factorization(FACT)
raw = np.asarray(p['U'], dtype=np.float64)[:rank]
U = raw / np.linalg.norm(raw, axis=2, keepdims=True)        # unit rows
W = np.asarray(p['W'], dtype=np.float64)[:rank].copy()
X = np.concatenate([comps(U[r], W[r]) for r in range(rank)], axis=0)
print('init err_2 = %.4f mHa  (verifier, rank 64 reference: 28.5136)' % (1e3 * gerr(X)), flush=True)

R = t - X.T @ X
best = (gerr(X), W.copy(), U.copy())
for sweep in range(sweeps):
    t0 = time.time()
    worst = 0.0
    for r in range(rank):
        sl = slice(r * C, (r + 1) * C)
        Xold = X[sl].copy()
        before = gerr(X)
        Phi = phi_mat(U[r])
        K = (U[r] @ U[r].T) ** 2
        Bc = np.linalg.cholesky(K).T
        Binv = np.linalg.inv(Bc)
        Rex = R + Xold.T @ Xold
        for _ in range(2):
            M = Phi.T @ (Rex @ Phi)
            G = Binv.T @ M @ Binv
            ev, Ue = np.linalg.eigh(0.5 * (G + G.T))
            Wr = Binv @ (Ue * np.sqrt(np.clip(ev, 0.0, None)))
            Xr = comps(U[r], Wr)
            if USE_FRAME:
                Rex2 = R + Xr.T @ Xr
                g = -4.0 * (Xr @ Rex2.T)
                Gc = np.stack([mat(g[c]) for c in range(C)], axis=0)
                gU = 2.0 * np.einsum('cb,cbp->bp', Wr, np.einsum('cpq,bq->cbp', Gc, U[r]))
                cur = float(np.sum((Rex2 - Xr.T @ Xr) ** 2))
                for eta in (1e-2, 2e-3, 4e-4, 0.0):
                    Un = U[r] - eta * gU
                    Un /= np.linalg.norm(Un, axis=1, keepdims=True)
                    Phi_n = phi_mat(Un)
                    K_n = (Un @ Un.T) ** 2
                    Bn = np.linalg.cholesky(K_n).T
                    Bninv = np.linalg.inv(Bn)
                    Mn = Phi_n.T @ (Rex2 @ Phi_n)
                    Gn = Bninv.T @ Mn @ Bninv
                    evn, Uen = np.linalg.eigh(0.5 * (Gn + Gn.T))
                    Wn = Bninv @ (Uen * np.sqrt(np.clip(evn, 0.0, None)))
                    Xn = comps(Un, Wn)
                    val = float(np.sum((Rex2 - Xn.T @ Xn) ** 2))
                    if val < cur - 1e-18:
                        U[r], Phi, Bc, Binv, Wr, Xr = Un, Phi_n, Bn, Bninv, Wn, Xn
                        cur = val
        R += Xold.T @ Xold - Xr.T @ Xr
        X[sl] = Xr
        W[r] = Wr
        after = gerr(X)
        worst = max(worst, after - before)
    err = gerr(X)
    print('sweep %3d  err_2 = %8.4f mHa   (worst group increase %+.2e, %.1fs)'
          % (sweep, 1e3 * err, 1e3 * worst, time.time() - t0), flush=True)
    if err < best[0]:
        best = (err, W.copy(), U.copy())
    if 1e3 * err <= 17.0 and sweep > 1:
        break

err_b, W_b, U_b = best
print('best err_2 = %.4f mHa at rank %d' % (1e3 * err_b, rank))
from verifier.reference import FACTORIZATION_KEYS  # noqa: E402

keep = {k: np.asarray(p[k]) for k in FACTORIZATION_KEYS}
keep['U'], keep['W'] = U_b, W_b
keep['H2_I'] = np.asarray(p['H2_I'], dtype=np.float64)[:rank]
np.savez(out, **keep)
print('wrote', out)
