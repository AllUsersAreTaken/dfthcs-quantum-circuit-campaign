"""Rank frontier with measured lambda_eff and the exact cost model per rank.

For each rank r: truncate the tournament solve to r rhos, run the verifier's own
evaluate_inputs (continuous mode) for error_2 / lambda_eff, then combine with
    L = N + r*B, K = ceil((N-1)/J), J = 8 (the 128-qubit cap: 12 + 8*12 + 11 = 119),
    T_angles = 2*K*(L-2), Q = heuristic persistent + J*brot + max(temp, 11)
using verifier.score.heuristic_costs for the state-preparation part.
"""

from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
KIT = ROOT / 'data/starter_kit'
sys.path.insert(0, str(KIT))

import numpy as np  # noqa: E402

from verifier.reference import FACTORIZATION_KEYS, load_factorization  # noqa: E402
from verifier.score import heuristic_costs, load_inputs, evaluate_inputs  # noqa: E402

FACT = KIT / 'baselines/FeMoCo76o113e_65_60_60_ep50000_seed0.npz'
SYSTEM = 'FeMoCo76o113e'
N, B, C, BROT, J = 76, 60, 60, 12, 8
ENTRY = 3_355_599_588.3155365

p = load_factorization(FACT)
rows = []
for r in [int(a) for a in sys.argv[1:]] or [65, 64, 63, 62, 61, 60, 59]:
    d = {k: np.asarray(p[k]) for k in FACTORIZATION_KEYS}
    d['U'], d['W'], d['H2_I'] = d['U'][:r], d['W'][:r], d['H2_I'][:r]
    m = evaluate_inputs(load_inputs(SYSTEM, d))
    h = heuristic_costs(N, r, B, C, BROT, 10)
    L = N + r * B
    K = -(-(N - 1) // J)
    T_ang = 2 * K * (L - 2)
    T = T_ang + h['toffoli']
    Q = h['persistent_qubits'] + J * BROT + max(h['temporary_qubits'], 11)
    score = float(m['lambda_eff']) * T * Q
    rows.append(dict(rank=r, L=L, error_2_mHa=1e3 * m['error_2'],
                     error_1_mHa=1e3 * m['error_1'], lambda_eff=m['lambda_eff'],
                     Lambda=m['Lambda'], E_gap=m['E_gap'], K=K, J=J,
                     T_angles=T_ang, T=T, Q=Q, score=score,
                     passes=1e3 * m['error_2'] <= 20.0,
                     beats_entry=score < ENTRY))
    print(f"rank {r:2d} L={L} err2={1e3*m['error_2']:8.3f} mHa lam_eff={m['lambda_eff']:9.5f} "
          f"T_ang={T_ang} T={T} Q={Q} score={score:.6g} "
          f"{'PASS' if 1e3*m['error_2']<=20 else 'fail'} "
          f"{'BEATS' if score<ENTRY else 'worse'}", flush=True)

json.dump(rows, open(ROOT / 'work/dfthc_frontier_measured.json', 'w'), indent=2)
