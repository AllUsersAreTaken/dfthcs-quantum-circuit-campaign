"""Low-rank DFTHC fit: block-coordinate ALS in the symmetric 2926-dim space.

Per rank rho the verifier builds X_{rho c} = sum_b w[b,c] u_b u_b^T from the B=60
unit rows u_b, so every X of a group lies in the 60-dim span
L = span{vec(u_b u_b^T)}. With Phi = [vec(u_b u_b^T)] (2926 x B), Phi^T Phi = K
= (u_b.u_b')^2 and Phi = Q Bc (Bc^T Bc = K), the group's block problem becomes
    min_{G >= 0} || R_ex - Q G Q^T ||^2   =>   G = PSD( Bc^-T (Phi^T R_ex Phi) Bc^-1 )
and the weights are w = Bc^-1 eigroot(G). No orthonormality of the frame is assumed.

error_2^2 = ||t - sum_c x_c x_c^T||^2 (+ c0^2 = 0), reproduced exactly on the
installed factorization (16.1332 mHa).

Usage: python dfthc_lowrank_fit.py R SWEEPS [OUT.npz]
"""

from __future__ import annotations

import os
import pathlib
import sys
import time

NOFRAME = bool(os.environ.get('NOFRAME'))

ROOT = pathlib.Path(__file__).resolve().parent.parent
KIT = ROOT / 'data/starter_kit'
sys.path.insert(0, str(KIT))

import numpy as np  # noqa: E402

from verifier.reference import FACTORIZATION_KEYS, load_factorization  # noqa: E402

FACT = KIT / 'baselines/FeMoCo76o113e_65_60_60_ep50000_seed0.npz'
N, B, C = 76, 60, 60

rank = int(sys.argv[1])
sweeps = int(sys.argv[2])
out_path = pathlib.Path(sys.argv[3]) if len(sys.argv) > 3 else ROOT / 'work' / f'dfthc_fit_r{rank}.npz'

t = np.load(ROOT / 'work/dfthc_t_matrix.npy')
m = t.shape[0]
tri = np.triu_indices(N)
off = tri[0] != tri[1]
t_norm_sq = float(np.sum(t * t))
sq2 = np.sqrt(2.0)


def vec_sym(X):
    x = np.asarray(X)[tri].copy()
    x[off] *= sq2
    return x


def mat_sym(x):
    vals = np.asarray(x).copy()
    vals[off] /= sq2
    X = np.zeros((N, N))
    X[tri] = vals
    return X + np.triu(X, 1).T


def phi_matrix(Ur):
    """(m, B) columns vec(u_b u_b^T)."""
    Z = np.empty((m, B))
    for b in range(B):
        u = Ur[b]
        Z[:, b] = vec_sym(np.outer(u, u))
    return Z


def comps(Ur, Wr):
    out = np.empty((C, m))
    for c in range(C):
        out[c] = vec_sym((Ur.T * Wr[:, c]) @ Ur)
    return out


def error_of(Xv):
    S = Xv.T @ Xv
    return float(np.sqrt(max(0.0, t_norm_sq - 2.0 * np.sum(Xv * (Xv @ t)) + np.sum(S * S))))


params = load_factorization(FACT)
raw_u = np.asarray(params['U'], dtype=np.float64)
U = np.stack([
    (lambda A: A / np.linalg.norm(A, axis=1, keepdims=True))(raw_u[r])
    for r in range(rank)
])
W = np.asarray(params['W'], dtype=np.float64)[:rank].copy()     # lowercase w, (R,B,C) ORDER: (R,C,B)

X = np.concatenate([comps(U[r], W[r]) for r in range(rank)], axis=0)
err0 = error_of(X)
print('init err_2 (t-space) = %.4f mHa   [rank 65 reference: 16.1332]' % (1e3 * err0), flush=True)

best = (err0, W.copy(), U.copy())
for sweep in range(sweeps):
    t0 = time.time()
    R = t - X.T @ X
    for r in range(rank):
        sl = slice(r * C, (r + 1) * C)
        Ur, Wr = U[r], W[r]
        Phi = phi_matrix(Ur)
        K = (Ur @ Ur.T) ** 2
        Bc = np.linalg.cholesky(K).T                      # Bc^T Bc = K
        Binv = np.linalg.inv(Bc)
        Xr = X[sl]
        Xold = Xr.copy()
        for it in range(3):
            Rex = R + Xr.T @ Xr
            M = Phi.T @ (Rex @ Phi)
            G = Binv.T @ M @ Binv
            ev, Ue = np.linalg.eigh(0.5 * (G + G.T))
            Gp = (Ue * np.clip(ev, 0.0, None)) @ Ue.T
            Zg = Ue * np.sqrt(np.clip(ev, 0.0, None))
            Wr = Binv @ Zg                                # (B, C) weights
            Xr = comps(Ur, Wr)
            Rex = R + Xr.T @ Xr
            # gradient step on the frame (rows of U)
            g = Xr @ Rex.T                                # (C, m) = x_c^T R_ex
            g = -4.0 * g
            Gc = np.stack([mat_sym(g[c]) for c in range(C)], axis=0)
            gU = 2.0 * np.einsum('cb,cbp->bp', Wr, np.einsum('cpq,bq->cbp', Gc, Ur))
            nrm = float(np.linalg.norm(gU))
            if nrm > 1e-14:
                best_val, best_eta = float(np.sum((Rex - Xr.T @ Xr) ** 2)), 0.0
                for eta in ((2e-2, 5e-3, 1e-3) if not NOFRAME else ()):
                    Un = Ur - eta * gU
                    Un /= np.linalg.norm(Un, axis=1, keepdims=True)
                    Xn = comps(Un, Wr)
                    val = float(np.sum((Rex - Xn.T @ Xn) ** 2))
                    if best_val is None or val < best_val:
                        best_val, best_eta = val, eta
                if best_eta:
                    Ur = Ur - best_eta * gU
                    Ur /= np.linalg.norm(Ur, axis=1, keepdims=True)
                    Phi = phi_matrix(Ur)
                    K = (Ur @ Ur.T) ** 2
                    Bc = np.linalg.cholesky(K).T
                    Binv = np.linalg.inv(Bc)
                    M = Phi.T @ (Rex @ Phi)
                    G = Binv.T @ M @ Binv
                    ev, Ue = np.linalg.eigh(0.5 * (G + G.T))
                    Wr = Binv @ (Ue * np.sqrt(np.clip(ev, 0.0, None)))
                    Xr = comps(Ur, Wr)
        U[r], W[r] = Ur, Wr
        R += Xold.T @ Xold - Xr.T @ Xr          # Gauss-Seidel: keep the residual current
        X[sl] = Xr
    err = error_of(X)
    print(f'sweep {sweep:3d}  err_2 = {1e3*err:9.4f} mHa   ({time.time()-t0:.1f}s)', flush=True)
    if err < best[0]:
        best = (err, W.copy(), U.copy())

err_best, W_best, U_best = best
print('best err_2 = %.4f mHa at rank %d' % (1e3 * err_best, rank))

params0 = load_factorization(FACT)
keep = {key: np.asarray(params0[key]) for key in FACTORIZATION_KEYS}
keep['U'] = U_best
keep['W'] = W_best
keep['H2_I'] = np.asarray(params0['H2_I'], dtype=np.float64)[:rank]
np.savez(out_path, **keep)
print('wrote', out_path)
