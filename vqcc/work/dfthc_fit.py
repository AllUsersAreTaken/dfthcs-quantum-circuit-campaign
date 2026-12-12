"""Numpy ALS fit of a rank-59 (U, W) pair against the full-rank X tensor.

X^(rho c) = sum_b w_b^(rho c) u_b^(rho) u_b^(rho)^T with unit u rows.

Block coordinate descent:
  * W step: linear least squares, per (rho, c), normal equations
    G[b,b'] = (u_b . u_b')^2.
  * U step: u_b maximises u^T M u, solved by shifted power iteration.

The objective is the relative Frobenius distance to the full-rank X.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

SRC = Path('dfthc_b0')
OUT = Path('dfthc_fit59')
RANK = 59
ITERS = int(sys.argv[1]) if len(sys.argv) > 1 else 40
TRACE = Path('fit_trace.txt')


def recon(u: np.ndarray, w: np.ndarray) -> np.ndarray:
    un = u / np.linalg.norm(u, axis=2, keepdims=True)
    return np.einsum('tjp,tjq,tjl->tlpq', un, un, w, optimize=True)


def main() -> None:
    data = dict(np.load(SRC / 'submission.npz', allow_pickle=False))
    u0 = data['U'].astype(np.float64)
    w0 = data['W'].astype(np.float64)
    X = recon(u0, w0)
    nx = float(np.linalg.norm(X))
    print(f'full rank {u0.shape} X {X.shape} |X| {nx:.4f}', flush=True)

    u = u0[:, :RANK, :].copy()
    w = w0[:, :RANK, :].copy()
    u /= np.linalg.norm(u, axis=2, keepdims=True)
    n_r, n_b, n_n = u.shape
    n_c = w.shape[2]

    trace = []
    for it in range(ITERS):
        # ---- W step
        gram = np.einsum('rbp,rcp->rbc', u, u) ** 2  # (R, B, B)
        rhs = np.einsum('rbp,rcpq,rbq->rcb', u, X, u, optimize=True)  # (R, C, B)
        for r in range(n_r):
            w[r] = np.linalg.solve(gram[r], rhs[r].T)  # (B, C)

        # ---- U step
        weighted = np.einsum('rbc,rcpq->rbpq', w, X, optimize=True)  # (R, B, N, N)
        ww = np.einsum('rbc,rkc->rbk', w, w)  # (R, B, B)
        for r in range(n_r):
            for b in range(n_b):
                m = weighted[r, b] - np.einsum('k,kp,kq->pq', ww[r, b], u[r], u[r], optimize=True)
                m += ww[r, b, b] * np.outer(u[r, b], u[r, b])
                shift = max(0.0, -np.linalg.eigvalsh(m)[0]) + 1e-12
                vec = u[r, b].copy()
                for _ in range(6):
                    vec = (m + shift * np.eye(n_n)) @ vec
                    nrm = np.linalg.norm(vec)
                    if nrm == 0.0 or not np.isfinite(nrm):
                        break
                    vec /= nrm
                u[r, b] = vec

        pred = recon(u, w)
        rel = float(np.linalg.norm(X - pred) / nx)
        trace.append(rel)
        print(f'iter {it:3d} rel {rel:.6e}', flush=True)

    TRACE.write_text('\n'.join(f'{i} {v:.8e}' for i, v in enumerate(trace)) + '\n')

    out = OUT
    out.mkdir(parents=True, exist_ok=True)
    data['U'] = u.astype(np.float32)
    data['W'] = w.astype(np.float32)
    np.savez(out / 'submission.npz', **data)
    for path in SRC.glob('angle_k_*'):
        (out / path.name).write_bytes(path.read_bytes())
    print(f'saved {out}  final rel {trace[-1]:.6e}', flush=True)


if __name__ == '__main__':
    main()
