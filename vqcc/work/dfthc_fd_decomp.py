"""Per-term analytic-vs-FD decomposition at the truncated-anchor init.

Prints, for each probe coordinate, the two-body and penalty contributions
separately: analytic derivative and central difference, side by side.

Usage: python work/dfthc_fd_decomp.py [MU]
"""
import sys, pathlib, importlib.util

HERE = pathlib.Path(__file__).resolve().parent
sys.argv = ["x", sys.argv[1] if len(sys.argv) > 1 else "10", "0"]
spec = importlib.util.spec_from_file_location("pen", HERE / "dfthc_r64_penalty_fit.py")
pen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pen)

import numpy as np

w0 = pen.W0.copy()
MU = pen.MU
REF = pen.LAMBDA_EFF_REF


def parts(w):
    """(T1 analytic-style value, T2 value, e2, lambda_eff, pen)."""
    e2, x, S, phi = pen.two_body_err(w)
    ob = pen.one_body(w)
    p = max(0.0, ob["le"] - REF)
    return e2 ** 2 * 1e6, MU * p ** 2, e2, ob["le"], p, ob


def analytic_parts(w):
    e2, x, S, phi = pen.two_body_err(w)
    M = pen.t - S
    MX = (M @ x.T).T.reshape(pen.R, pen.C, -1)
    g2 = -4.0 * np.einsum("rbm,rcm->rbc", phi, MX, optimize=True) / (1e-3) ** 2
    ob = pen.one_body(w)
    ev = ob["ev"]; Vv = ob["V"]; Wrc = ob["Wrc"]; Osc = ob["X"]
    sgn = np.sign(ev)
    Sig = (Vv * sgn) @ Vv.T
    Sig2 = (Vv * (sgn - 1.0)) @ Vv.T
    tA = np.einsum("pq,rcpq->rc", Sig, Osc)
    uSu = np.einsum("rbp,pq,rbq->rb", pen.U, Sig, pen.U)
    tB = np.einsum("pq,rcpq->rc", Sig2, Osc)
    uS2u = np.einsum("rbp,pq,rbq->rb", pen.U, Sig2, pen.U)
    g_l1 = np.transpose(tA[:, :, None] - Wrc[:, :, None] * uSu[:, None, :], (0, 2, 1))
    g_sube = np.transpose(tB[:, :, None] - Wrc[:, :, None] * uS2u[:, None, :], (0, 2, 1))
    p_rc = np.abs(w).sum(axis=1) + np.abs(pen.H2)
    g_l2 = np.transpose(0.5 * p_rc[:, :, None] * np.sign(w), (0, 2, 1))   # (R,B,C)
    gE = g_sube - Wrc[:, None, :]
    gL = g_l1 + g_l2
    coef_g = (ob["Lam"] - ob["gap"]) / ob["le"]
    coef_L = ob["gap"] / ob["le"]
    dle = coef_g * gE + coef_L * gL
    pen_ = max(0.0, ob["le"] - REF)
    g_pen = 2.0 * MU * pen_ * dle
    return g2, g_pen, dle, ob


T1_0, T2_0, e2_0, le_0, pen_0, ob0 = parts(w0)
g2a, gpena, dlea, oba = analytic_parts(w0)
print("INIT  T1=%.4f  T2=%.4f  J=%.4f  e2=%.4f mHa  lam_eff=%.6f  Lambda=%.6f  E_gap=%.6f  lam_h1=%.6f"
      % (T1_0, T2_0, T1_0 + T2_0, 1e3 * e2_0, le_0, ob0["Lam"], ob0["gap"], ob0["l1"]), flush=True)
dlea_fd = np.zeros_like(w0)
h = 1e-6
probes = [(54, 38, 30), (4, 0, 10), (52, 38, 54), (0, 0, 0), (63, 59, 59), (17, 18, 2)]
print("%-14s %13s %13s %13s %13s %11s %11s" % ("coord", "dT1 an", "dT1 FD", "dT2 an", "dT2 FD", "dlam an", "dlam FD"), flush=True)
for (r_, b_, c_) in probes:
    wp = w0.copy(); wp[r_, b_, c_] += h
    wm = w0.copy(); wm[r_, b_, c_] -= h
    T1p, T2p, _, lep, _, _ = parts(wp)
    T1m, T2m, _, lem, _, _ = parts(wm)
    print("%-14s %13.6e %13.6e %13.6e %13.6e %11.6f %11.6f"
          % ("[%d,%d,%d]" % (r_, b_, c_), g2a[r_, b_, c_], (T1p - T1m) / (2 * h),
             gpena[r_, b_, c_], (T2p - T2m) / (2 * h),
             dlea[r_, b_, c_], (lep - lem) / (2 * h)), flush=True)

print("\nSUB-TERM FD (lambda_h1, lambda_h2, E_gap):", flush=True)
g2a2, gpena2, dlea2, oba2 = analytic_parts(w0)
ev = oba2["ev"]
print("eigenvalues: min %.3e  |0| band %.3e..%.3e  count |lam|<1e-2: %d  <1e-4: %d"
      % (ev.min(), np.sort(np.abs(ev))[0], np.sort(np.abs(ev))[3],
         int((np.abs(ev) < 1e-2).sum()), int((np.abs(ev) < 1e-4).sum())), flush=True)
for (r_, b_, c_) in probes:
    wp = w0.copy(); wp[r_, b_, c_] += h
    wm = w0.copy(); wm[r_, b_, c_] -= h
    op = pen.one_body(wp); om = pen.one_body(wm)
    dl1 = (op["l1"] - om["l1"]) / (2 * h)
    dl2 = (op["l2"] - om["l2"]) / (2 * h)
    dg = (op["gap"] - om["gap"]) / (2 * h)
    # analytic sub-terms
    Wrc = oba2["Wrc"]; Osc = oba2["X"]; Vv = oba2["V"]; sgn = np.sign(ev)
    Sig = (Vv * sgn) @ Vv.T; Sig2 = (Vv * (sgn - 1.0)) @ Vv.T
    tA = np.einsum("pq,rcpq->rc", Sig, Osc); uSu = np.einsum("rbp,pq,rbq->rb", pen.U, Sig, pen.U)
    gl1 = (tA[r_, c_] - Wrc[r_, c_] * uSu[r_, b_])
    p_rc = np.abs(w0).sum(axis=1) + np.abs(pen.H2)
    gl2 = 0.5 * p_rc[r_, c_] * np.sign(w0[r_, b_, c_])
    tB = np.einsum("pq,rcpq->rc", Sig2, Osc); uS2u = np.einsum("rbp,pq,rbq->rb", pen.U, Sig2, pen.U)
    gsub = (tB[r_, c_] - Wrc[r_, c_] * uS2u[r_, b_])
    print("[%d,%d,%d] dl1 an % .6f FD % .6f | dl2 an % .6f FD % .6f | dGap an % .6f FD % .6f"
          % (r_, b_, c_, gl1, dl1, gl2, dl2, gsub - Wrc[r_, c_], dg), flush=True)
