"""Energy-weighted ALS for a rank-59 (U, W) pair.

Weighting: diag(p) X diag(p) = sum_b w_b (p*u_b)(p*u_b)^T exactly, so the weighted
problem is the ordinary one in v = p*u. Fit v with unit rows, then recover
u = normalize(v / p) so the verifier still sees unit rows.

Usage: python dfthc_fit_w.py ITERS WEIGHT OUTDIR TRACE
  WEIGHT: core  (p = sqrt|diag Hsym|)
          mass  (p = sqrt of per-orbital X mass)
          nat   (p = sqrt of per-orbital diagonal of sum_c X)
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


def weights(kind: str, X: np.ndarray, hsym: np.ndarray, n: int) -> np.ndarray:
    if kind == 'core':
        p = np.sqrt(np.abs(np.diag(hsym).astype(np.float64)))
    elif kind == 'mass':
        p = np.sqrt(np.abs(X).mean(axis=(0, 1)).sum(axis=1))
    elif kind == 'nat':
        p = np.sqrt(np.abs(np.einsum('rcpp->p', X)) / (X.shape[0] * X.shape[1]))
    else:
        raise SystemExit(f'unknown weight {kind}')
    p = p / p.max()
    return np.maximum(p, 1e-3)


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
    p = weights(kind, X, data['Hsym_lower'], X.shape[2])
    Xw = X * p[None, None, :, None] * p[None, None, None, :]
    nw = float(np.linalg.norm(Xw))

    # start from the unweighted truncation, mapped into the weighted space
    u = u0[:, :RANK, :].copy()
    w = w0[:, :RANK, :].copy()
    v = u * p[None, None, :]
    v /= np.linalg.norm(v, axis=2, keepdims=True)

    n_r, n_b, n_n = v.shape
    best = (np.inf, None, None)
    trace = []
    for it in range(iters):
        gram = np.einsum('rbp,rcp->rbc', v, v) ** 2
        rhs = np.einsum('rbp,rcpq,rbq->rcb', v, Xw, v, optimize=True)
        for r in range(n_r):
            try:
                w[r] = np.linalg.solve(gram[r], rhs[r].T)
            except np.linalg.LinAlgError:
                w[r] = np.linalg.lstsq(gram[r], rhs[r].T, rcond=None)[0]

        weighted = np.einsum('rbc,rcpq->rbpq', w, Xw, optimize=True)
        ww = np.einsum('rbc,rkc->rbk', w, w)
        for r in range(n_r):
            for b in range(n_b):
                m = weighted[r, b] - np.einsum('k,kp,kq->pq', ww[r, b], v[r], v[r], optimize=True)
                m += ww[r, b, b] * np.outer(v[r, b], v[r, b])
                shift = float(np.linalg.norm(m, 'fro')) + 1e-12
                vec = v[r, b].copy()
                for _ in range(8):
                    vec = (m + shift * np.eye(n_n)) @ vec
                    nrm = np.linalg.norm(vec)
                    if nrm == 0.0 or not np.isfinite(nrm):
                        break
                    vec /= nrm
                v[r, b] = vec

        # map back to u = v / p and measure the true unweighted objective
        u = v / p[None, None, :]
        u /= np.linalg.norm(u, axis=2, keepdims=True)
        rel = float(np.linalg.norm(X - recon(u, w)) / nx)
        wrel = float(np.linalg.norm(Xw - np.einsum('tjp,tjq,tjl->tlpq', v,
                                                   v, w / np.linalg.norm(v, axis=2)[:, :, None] ** 2
                                                   if False else w, optimize=True)) / nw)
        trace.append((rel, wrel))
        if rel < best[0]:
            best = (rel, u.copy(), w.copy())
        if it % 10 == 0 or it == iters - 1:
            print(f'{kind} iter {it:3d} rel {rel:.6e} weighted {wrel:.6e}', flush=True)

    trace_path.write_text('\n'.join(f'{i} {a:.8e} {b:.8e}' for i, (a, b) in enumerate(trace)) + '\n')
    outdir.mkdir(parents=True, exist_ok=True)
    data['U'] = best[1].astype(np.float32)
    data['W'] = best[2].astype(np.float32)
    np.savez(outdir / 'submission.npz', **data)
    for path in SRC.glob('angle_k_*'):
        (outdir / path.name).write_bytes(path.read_bytes())
    print(f'{kind} saved {outdir} best rel {best[0]:.6e}', flush=True)


if __name__ == '__main__':
    main()
