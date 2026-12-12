"""Column-weighted ALS that keeps the model admissible.

Objective: ||(X - sum_b w_b u_b u_b^T) D||_F with D = diag(z), z > 0.
U rows stay unit inside every iteration (re-projected), so the fitted object is
always a genuine rank-59 factorization of X.

Usage: python dfthc_fit_w2.py ITERS WEIGHT OUTDIR TRACE
  core  : z = sqrt|diag(Hsym)| with Hsym = symmetric_from_lower(Hsym_lower, 76)
  mass  : z = per-orbital row mass of X
  flat  : z = 1 (control run under the same code path)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

SRC = Path('dfthc_b0')
RANK = 59
N = 76


def recon(u: np.ndarray, w: np.ndarray) -> np.ndarray:
    un = u / np.linalg.norm(u, axis=2, keepdims=True)
    return np.einsum('tjp,tjq,tjl->tlpq', un, un, w, optimize=True)


def symmetric_from_lower(lower: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros((n, n), dtype=np.float64)
    idx = np.tril_indices(n)
    out[idx] = lower
    out[(idx[1], idx[0])] = lower
    return out


def main() -> None:
    iters = int(sys.argv[1])
    kind = sys.argv[2]
    outdir = Path(sys.argv[3])
    trace_path = Path(sys.argv[4])

    data = dict(np.load(SRC / 'submission.npz', allow_pickle=False))
    u0 = data['U'].astype(np.float64)
    w0 = data['W'].astype(np.float64)
    X = recon(u0, w0)
    nx = float(np.linalg.norm(X))

    if kind == 'core':
        hsym = symmetric_from_lower(data['Hsym_lower'].astype(np.float64), X.shape[2])
        z = np.sqrt(np.abs(np.diag(hsym)))
    elif kind == 'mass':
        z = np.sqrt(np.abs(X).mean(axis=(0, 1)).sum(axis=1))
    elif kind == 'flat':
        z = np.ones(X.shape[2])
    else:
        raise SystemExit(f'unknown weight {kind}')
    z = z / z.max()
    z = np.maximum(z, 1e-3)
    D = z[None, :]  # column weights for the (p, q) matrices

    u = u0[:, :RANK, :].copy()
    w = w0[:, :RANK, :].copy()
    u /= np.linalg.norm(u, axis=2, keepdims=True)
    n_r, n_b, n_n = u.shape

    trace = []
    best = (np.inf, u.copy(), w.copy())
    for it in range(iters):
        # ---- weighted W solve, exact for the D-weighted objective
        for r in range(n_r):
            ur = u[r]                                  # (B, N)
            A = np.einsum('bp,bq->bpq', ur, ur)        # (B, N, N)
            Ad = A * D                                  # weight q column
            G = Ad.reshape(n_b, -1) @ Ad.reshape(n_b, -1).T
            Xd = (X[r] * D[None, :])                    # (C, N, N)
            rhs = Xd.reshape(n_c := X.shape[1], -1) @ Ad.reshape(n_b, -1).T  # (C, B)
            try:
                w[r] = np.linalg.solve(G, rhs.T)
            except np.linalg.LinAlgError:
                w[r] = np.linalg.lstsq(G, rhs.T, rcond=None)[0]

        # ---- U step: unweighted quadratic form, rows re-projected to unit norm
        weighted = np.einsum('rbc,rcpq->rbpq', w, X, optimize=True)
        ww = np.einsum('rbc,rkc->rbk', w, w)
        for r in range(n_r):
            for b in range(n_b):
                m = weighted[r, b] - np.einsum('k,kp,kq->pq', ww[r, b], u[r], u[r], optimize=True)
                m += ww[r, b, b] * np.outer(u[r, b], u[r, b])
                shift = float(np.linalg.norm(m, 'fro')) + 1e-12
                vec = u[r, b].copy()
                for _ in range(8):
                    vec = (m + shift * np.eye(n_n)) @ vec
                    nrm = np.linalg.norm(vec)
                    if nrm == 0.0 or not np.isfinite(nrm):
                        break
                    vec /= nrm
                u[r, b] = vec / max(np.linalg.norm(vec), 1e-300)

        rel = float(np.linalg.norm(X - recon(u, w)) / nx)
        trace.append(rel)
        if rel < best[0]:
            best = (rel, u.copy(), w.copy())
        if it % 10 == 0 or it == iters - 1:
            print(f'{kind} iter {it:3d} rel {rel:.6e}', flush=True)

    trace_path.write_text('\n'.join(f'{i} {v:.8e}' for i, v in enumerate(trace)) + '\n')
    outdir.mkdir(parents=True, exist_ok=True)
    data['U'] = best[1].astype(np.float32)
    data['W'] = best[2].astype(np.float32)
    np.savez(outdir / 'submission.npz', **data)
    for path in SRC.glob('angle_k_*'):
        (outdir / path.name).write_bytes(path.read_bytes())
    print(f'{kind} saved {outdir} best unweighted rel {best[0]:.6e}', flush=True)


if __name__ == '__main__':
    main()
