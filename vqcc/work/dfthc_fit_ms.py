"""Multi-start ALS fit of a rank-59 (U, W) pair.

Usage: python dfthc_fit_ms.py ITERS SEED OUTDIR TRACE
Seed 0 = rank-coherent truncation, seed > 0 = truncation + random perturbation.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

SRC = Path('dfthc_b0')
RANK = 59


def recon(u: np.ndarray, w: np.ndarray) -> np.ndarray:
    un = u / np.linalg.norm(u, axis=2, keepdims=True)
    return np.einsum('tjp,tjq,tjl->tlpq', un, un, w, optimize=True)


def main() -> None:
    iters = int(sys.argv[1])
    seed = int(sys.argv[2])
    outdir = Path(sys.argv[3])
    trace_path = Path(sys.argv[4])

    data = dict(np.load(SRC / 'submission.npz', allow_pickle=False))
    u0 = data['U'].astype(np.float64)
    w0 = data['W'].astype(np.float64)
    X = recon(u0, w0)
    nx = float(np.linalg.norm(X))

    rng = np.random.default_rng(seed)
    u = u0[:, :RANK, :].copy()
    w = w0[:, :RANK, :].copy()
    if seed > 0:
        u += 0.02 * u.std() * rng.standard_normal(u.shape)
        w += 0.05 * w.std() * rng.standard_normal(w.shape)
    u /= np.linalg.norm(u, axis=2, keepdims=True)

    n_r, n_b, n_n = u.shape
    trace = []
    for it in range(iters):
        gram = np.einsum('rbp,rcp->rbc', u, u) ** 2
        rhs = np.einsum('rbp,rcpq,rbq->rcb', u, X, u, optimize=True)
        for r in range(n_r):
            try:
                w[r] = np.linalg.solve(gram[r], rhs[r].T)
            except np.linalg.LinAlgError:
                w[r] = np.linalg.lstsq(gram[r], rhs[r].T, rcond=None)[0]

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
                u[r, b] = vec

        rel = float(np.linalg.norm(X - recon(u, w)) / nx)
        trace.append(rel)
        if it % 10 == 0 or it == iters - 1:
            print(f'seed {seed} iter {it:3d} rel {rel:.6e}', flush=True)

    trace_path.write_text('\n'.join(f'{i} {v:.8e}' for i, v in enumerate(trace)) + '\n')
    outdir.mkdir(parents=True, exist_ok=True)
    data['U'] = u.astype(np.float32)
    data['W'] = w.astype(np.float32)
    np.savez(outdir / 'submission.npz', **data)
    for path in SRC.glob('angle_k_*'):
        (outdir / path.name).write_bytes(path.read_bytes())
    print(f'seed {seed} saved {outdir} final rel {trace[-1]:.6e}', flush=True)


if __name__ == '__main__':
    main()
