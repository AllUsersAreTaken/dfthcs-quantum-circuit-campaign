"""Rank-64 fit with the VERIFIED one-body term, analytic gradient and a mu sweep.

Verified convention (proved by array capture at the verifier's call site):
    W_rho_c = H2_I - sum_b w[rho,b,c]
    h1'      = H1_THC - (eta/2) S + beta_1 I - sum_rc W_rho_c X_rc
    Lambda   = sum|eig(h1')| + 1/4 sum_rc (sum_b|w| + |W_rc|)^2
    E_SOS    = ecore - n*beta_1 - (lambda_h1 - sum_eig) - 1/2 sum W_rc^2
    E_gap    = E_up - E_SOS ,  lambda_eff = sqrt(E_gap (2 Lambda - E_gap))

Objective:  J = (E_two / 1e-3)^2 + mu * max(0, lambda_eff - LAMBDA_EFF_REF)^2
U is frozen at the truncated-anchor init (row-normalised); only W moves.

Usage: python dfthc_r64_penalty_fit.py MU [STEPS] [OUT.npz] [--fd]
"""

from __future__ import annotations

import sys, pathlib, json

ROOT = pathlib.Path(__file__).resolve().parent.parent
KIT = ROOT / "data/starter_kit"
sys.path.insert(0, str(KIT))
sys.path.insert(0, str(ROOT / "vqcc/third_party/verifiers"))

import numpy as np
from verifier.reference import FACTORIZATION_KEYS, load_factorization
from verifier.score import load_inputs
from dfthcsos.scoreinfra import dfthc_math as dm

MU = float(sys.argv[1])
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else 400
OUT = pathlib.Path(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3].endswith(".npz") else None
DO_FD = "--fd" in sys.argv

N, B, C = 76, 60, 60
R = 64
LAMBDA_EFF_REF = 48.98740625056867

FACT = KIT / "baselines/FeMoCo76o113e_65_60_60_ep50000_seed0.npz"
t = np.load(ROOT / "work/dfthc_t_matrix.npy")
tri = np.triu_indices(N)
off = tri[0] != tri[1]
t_norm_sq = float(np.sum(t * t))

base = load_factorization(FACT)
inp = load_inputs("FeMoCo76o113e", base)
h1_thc = np.asarray(inp.ref["h1_thc"], dtype=np.float64)
Sm = np.asarray(inp.S, dtype=np.float64)
beta_1 = float(inp.beta_1)
nel = int(inp.ref["electrons"])
ecore = float(inp.ref["ecore"])
Eup = float(inp.energy_upper)

raw_u = np.asarray(base["U"], dtype=np.float64)
U = raw_u[:R] / np.linalg.norm(raw_u[:R], axis=2)[:, :, None]
W0 = np.asarray(base["W"], dtype=np.float64)[:R].copy()
H2 = np.asarray(base["H2_I"], dtype=np.float64)[:R].copy()


def vec_sym(X):
    x = np.asarray(X)[tri].copy()
    x[off] *= np.sqrt(2.0)
    return x


def two_body_err(w):
    """|| t - sum_c x_c x_c^T || in the symmetric vec space; x_c length 2926."""
    phi = np.empty((R, B, t.shape[0]))
    for rho in range(R):
        for b in range(B):
            phi[rho, b] = vec_sym(np.outer(U[rho, b], U[rho, b]))
    x = np.einsum("rbc,rbm->rcm", w, phi, optimize=True).reshape(R * C, -1)
    S = x.T @ x
    e2 = t_norm_sq - 2.0 * float(np.sum(x * (x @ t))) + float(np.sum(S * S))
    return float(np.sqrt(max(0.0, e2))), x, S, phi


def one_body(w):
    Wrc = H2 - w.sum(axis=1)
    X = np.empty((R, C, N, N))
    for rho in range(R):
        X[rho] = np.einsum("bc,bpq->cpq", w[rho], np.einsum("bp,bq->bpq", U[rho], U[rho]))
    h1p = h1_thc - 0.5 * nel * Sm + beta_1 * np.eye(N) - np.einsum("rc,rcpq->pq", Wrc, X)
    h1p = 0.5 * (h1p + h1p.T)
    ev, Vv = np.linalg.eigh(h1p)
    l1 = float(np.sum(np.abs(ev)))
    l2 = float(dm.lambda_h2(w, Wrc))
    Lam = l1 + l2
    E_sos = ecore - nel * beta_1 - (l1 - float(np.sum(ev))) - 0.5 * float(np.sum(Wrc ** 2))
    gap = Eup - E_sos
    le = float(np.sqrt(gap * (2 * Lam - gap))) if 0.0 < gap < 2 * Lam else float("nan")
    return dict(Wrc=Wrc, X=X, ev=ev, V=Vv, l1=l1, l2=l2, Lam=Lam, gap=gap, le=le,
                E_sos=E_sos, sumev=float(np.sum(ev)))


def objective(w):
    e2, x, S, phi = two_body_err(w)
    ob = one_body(w)
    pen = max(0.0, ob["le"] - LAMBDA_EFF_REF)
    J = (e2 / 1e-3) ** 2 + MU * pen ** 2
    return J, e2, ob, pen


def grad(w):
    e2, x, S, phi = two_body_err(w)
    M = t - S                                   # residual operator (2926 x 2926)
    ob = one_body(w)
    Osc = ob["X"]; ev = ob["ev"]; Vv = ob["V"]; Wrc = ob["Wrc"]
    sgn = np.sign(ev)
    Sig = (Vv * sgn) @ Vv.T                     # d lambda_h1 / d h1'
    Sig2 = (Vv * (sgn - 1.0)) @ Vv.T            # d (lambda_h1 - sum eig) / d h1'
    Lam = ob["Lam"]; gap = ob["gap"]; le = ob["le"]
    pen = le - LAMBDA_EFF_REF
    # two-body: dE/dw = -4 phi_b^T (M x_c)
    MX = (M @ x.T).T.reshape(R, C, -1)          # (R, C, 2926)
    g2 = -4.0 * np.einsum("rbm,rcm->rbc", phi, MX, optimize=True)
    # one-body pieces
    tA = np.einsum("pq,rcpq->rc", Sig, Osc)             # trace(Sig A_rc)
    uSu = np.einsum("rbp,pq,rbq->rb", U, Sig, U)        # u_b^T Sig u_b
    tB = np.einsum("pq,rcpq->rc", Sig2, Osc)
    uS2u = np.einsum("rbp,pq,rbq->rb", U, Sig2, U)
    g_l1 = tA[:, :, None] - Wrc[:, :, None] * uSu[:, None, :]
    g_l1 = np.transpose(g_l1, (0, 2, 1))
    g_sube = tB[:, :, None] - Wrc[:, :, None] * uS2u[:, None, :]
    g_sube = np.transpose(g_sube, (0, 2, 1))
    # lambda_h2(w, Wrc) internally forms w_B = Wrc + sum_b w = H2_I, so it does
    # NOT depend on w through Wrc: d lambda_h2 / d w = 1/2 (sum_b|w| + |H2_I|) sign(w)
    p_rc = np.abs(w).sum(axis=1) + np.abs(H2)
    g_l2 = np.transpose(0.5 * p_rc[:, :, None] * np.sign(w), (0, 2, 1))   # (R,B,C)
    # Wish = Wrc^2 / 2
    g_w2 = -Wrc
    gE = g_sube - Wrc[:, None, :]                        # dE_gap/dw  (R,B,C)
    gL = g_l1 + g_l2
    coef_g = (Lam - gap) / le
    coef_L = gap / le
    g_le = coef_g * gE + coef_L * gL
    dJ = g2 / (1e-3) ** 2        # g2 is already d(E_two^2)/dw
    if MU > 0 and pen > 0:
        dJ = dJ + 2.0 * MU * pen * g_le
    return dJ, e2, ob, pen


if __name__ == "__main__":
    w = W0.copy()
    J, e2, ob, pen = objective(w)
    print("INIT  J=%.6f  err2=%.4f mHa  Lambda=%.6f  E_gap=%.6f  lam_h1=%.6f  lam_eff=%.6f  pen=%.4f"
          % (J, 1e3 * e2, ob["Lam"], ob["gap"], ob["l1"], ob["le"], pen), flush=True)

    if DO_FD:
        g, *_ = grad(w)
        rng = np.random.default_rng(0)
        picks = [(int(rng.integers(R)), int(rng.integers(B)), int(rng.integers(C))) for _ in range(4)]
        picks += [(0, 0, 0), (R - 1, B - 1, C - 1)]
        h = 1e-6
        print("FD CHECK of dJ/dw (analytic vs central difference):", flush=True)
        for (r_, b_, c_) in picks:
            wp = w.copy(); wp[r_, b_, c_] += h
            wm = w.copy(); wm[r_, b_, c_] -= h
            Jp, e2p, obp, _ = objective(wp)
            Jm, e2m, obm, _ = objective(wm)
            fd = (Jp - Jm) / (2 * h)
            an = g[r_, b_, c_]
            print("  dJ/dw[%2d,%2d,%2d]  analytic=% .6e  FD=% .6e  ratio=%.4f  sign %s"
                  % (r_, b_, c_, an, fd, (an / fd if fd else float("nan")),
                     "OK" if np.sign(an) == np.sign(fd) else "MISMATCH"), flush=True)
        print("DONE-FD", flush=True)
        sys.exit(0)

    m = np.zeros_like(w); v = np.zeros_like(w)
    b1, b2, eps = 0.9, 0.999, 1e-12
    lr = 3e-3
    best = (J, w.copy())
    for it in range(1, STEPS + 1):
        g, e2, ob, pen = grad(w)
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        mh = m / (1 - b1 ** it); vh = v / (1 - b2 ** it)
        while True:
            wn = w - lr * mh / (np.sqrt(vh) + eps)
            Jn, e2n, obn, penn = objective(wn)
            if Jn <= J or lr < 1e-9:
                break
            lr *= 0.5
        w = wn; J, e2, ob, pen = Jn, e2n, obn, penn
        lr = min(lr * 1.01, 3e-3)
        if J < best[0]:
            best = (J, w.copy())
        if it % 5 == 0 or it == 1:
            print("it %4d  J=%.6f  err2=%.4f mHa  |dM|=%.5f  Lambda=%.6f  E_gap=%.6f  lam_h1=%.6f  lam_eff=%.6f  lr=%.2e"
                  % (it, J, 1e3 * e2, float(np.linalg.norm((H2 - w.sum(1)) - (H2 - W0.sum(1)))),
                     ob["Lam"], ob["gap"], ob["l1"], ob["le"], lr), flush=True)
        if it > 40 and abs(J - best[0]) < 1e-12 and it > 60:
            print("converged at it", it, flush=True)
            break

    Jp, e2p, obp, _ = objective(best[1])
    print("BEST  J=%.6f  err2=%.4f mHa  Lambda=%.6f  E_gap=%.6f  lam_h1=%.6f  lam_eff=%.6f"
          % (Jp, 1e3 * e2p, obp["Lam"], obp["gap"], obp["l1"], obp["le"]), flush=True)
    if OUT is not None:
        keep = {k: np.asarray(base[k]) for k in FACTORIZATION_KEYS}
        keep["U"] = U; keep["W"] = best[1]; keep["H2_I"] = H2
        np.savez(OUT, **keep)
        print("wrote", OUT, flush=True)
