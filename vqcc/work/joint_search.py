"""Joint search over the invsqrt width vector, with a stronger table fit.

Two changes from `tune_invsqrt.py --refine`:

* The fit keeps going after the +-1 coordinate descent stalls: a second pass
  with +-2 steps, then more +-1 sweeps, until the worst ratio stops falling.
* Widths are moved as a vector, not one at a time. A candidate may grow one
  width (extra fraction bits) to pay for a qubit cut in another.

The score is the verifier's own: Q * (CCX + T/4), with the rotation count the
built circuit actually carries (`num_z_pow`) and the rotation epsilon the
verifier derives from the model margin.
"""

from __future__ import annotations

import dataclasses
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, '../vqcc/third_party/verifiers')

import invsqrt_table as it  # noqa: E402
import tune_invsqrt as tt  # noqa: E402
from invsqrt.verify_submission_invsqrt import rotation_t_count  # noqa: E402

T_PER_TOFFOLI = 4
REFERENCE = 2076774.2337
BASE = it.Design(addr_bits=8, degree=3, w0=28, w1=20, w2=12, w3=3,
                 delta_bits=14, drop_phase_bits=3, binary_shift=True, bias=0)


def fit(design: it.Design, table=None, rounds: int = 4) -> tuple[np.ndarray, float]:
    """Coordinate descent, then a +-2 pass, until the worst ratio stalls."""
    table = it.refine_table(design, sweeps=rounds, table=table, verbose=False)
    best_table, best_worst = table
    for _ in range(3):
        nxt, worst = it.refine_table(design, sweeps=2, table=best_table,
                                     verbose=False)
        if worst >= best_worst - 1e-12:
            best_table, best_worst = nxt if worst < best_worst else best_table, min(worst, best_worst)
            break
        best_table, best_worst = nxt, worst
    return best_table, best_worst


def real_score(design: it.Design, table: np.ndarray) -> tuple[float, dict]:
    worst, margin = tt.margin_units(design, table)
    circuit = it.build(design, table=table)
    stats = circuit.operation_statistics()
    q = circuit.num_qubits
    n_rot = int(stats.num_z_pow(min_clifford_hierarchy_level=4))
    eps = math.pi * margin / n_rot if n_rot else None
    t_rot = rotation_t_count(eps) if n_rot else 0.0
    c = stats.num_toffoli_like + (stats.num_t_like + n_rot * t_rot) / T_PER_TOFFOLI
    return q * c, {'worst': worst, 'Q': q, 'CCX': stats.num_toffoli_like,
                   'n_rot': n_rot, 'C': c}


CANDIDATES = {
    'base': {},
    'delta13': dict(delta_bits=13),
    'delta15': dict(delta_bits=15),
    'delta16': dict(delta_bits=16),
    'drop4': dict(drop_phase_bits=4),
    'drop5': dict(drop_phase_bits=5),
    'delta13 drop4': dict(delta_bits=13, drop_phase_bits=4),
    'delta15 drop4': dict(delta_bits=15, drop_phase_bits=4),
    'delta15 drop5': dict(delta_bits=15, drop_phase_bits=5),
    'delta15 w2-11': dict(delta_bits=15, w2=11),
    'delta16 w2-11': dict(delta_bits=16, w2=11),
    'delta15 w3-2': dict(delta_bits=15, w3=2),
    'delta15 w2-11 w3-2': dict(delta_bits=15, w2=11, w3=2),
    'delta15 addr7': dict(delta_bits=15, addr_bits=7),
    'delta15 bias2': dict(delta_bits=15, bias=2),
    'delta15 bias4': dict(delta_bits=15, bias=4),
    'adasm delta15 drop4 bias2': dict(delta_bits=15, drop_phase_bits=4, bias=2),
}


def main() -> None:
    seed_table = np.load('best_w3.npy')
    results = []
    for name, changes in CANDIDATES.items():
        t0 = time.monotonic()
        try:
            d = dataclasses.replace(BASE, **changes)
        except ValueError as exc:
            print(f'{name:>26}  bad design: {exc}', flush=True)
            continue
        start = it.int_table(d) if changes else seed_table
        try:
            table, worst = fit(d, table=start)
        except (ValueError, IndexError, OverflowError) as exc:
            print(f'{name:>26}  fit failed: {type(exc).__name__}: {exc}', flush=True)
            continue
        line = f'{name:>26} {worst:>8.4f}'
        if worst >= 1.0:
            print(f'{line}  fail', flush=True)
            continue
        try:
            value, info = real_score(d, table)
        except Exception as exc:  # noqa: BLE001
            print(f'{line}  build failed: {type(exc).__name__}: {exc}', flush=True)
            continue
        print(f'{line} Q={info["Q"]} CCX={info["CCX"]} n_rot={info["n_rot"]} '
              f'C={info["C"]:.2f} score={value:,.0f} ({REFERENCE / value:.2f}x) '
              f'[{time.monotonic() - t0:.0f}s]', flush=True)
        results.append((value, name, d, table, info))

    if not results:
        raise SystemExit('no candidate passed')
    results.sort(key=lambda r: r[0])
    value, name, design, table, info = results[0]
    print(f'\nBEST {name}: {value:,.0f} ({REFERENCE / value:.3f}x) {info}', flush=True)
    it.build(design, table=table).to_file('joint_best.kmb', format='kmb')
    np.save('joint_best.npy', table)
    Path('joint_best.design.json').write_text(json.dumps(dataclasses.asdict(design), indent=2))
    print('wrote joint_best.kmb / .npy / .design.json', flush=True)


if __name__ == '__main__':
    main()
