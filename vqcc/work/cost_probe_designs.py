"""Print Q / CCX / true C / score for a list of designs, without fitting.

No fit is done, so a design whose ratio is above 1 is still reported: this is a
cost probe, not a candidate list.
"""

from __future__ import annotations

import dataclasses
import math
import sys

import numpy as np

sys.path.insert(0, '.')

import invsqrt_table as it  # noqa: E402
import tune_invsqrt as tt  # noqa: E402

BASE = it.Design(addr_bits=8, degree=3, w0=28, w1=20, w2=12, w3=3,
                 delta_bits=14, drop_phase_bits=3, binary_shift=True, bias=0)

VARIANTS = {
    'base': {},
    'w0 27': dict(w0=27),
    'w0 26': dict(w0=26),
    'w1 19': dict(w1=19),
    'w1 18': dict(w1=18),
    'w2 11': dict(w2=11),
    'w2 10': dict(w2=10),
    'w3 2': dict(w3=2),
    'w3 1': dict(w3=1),
    'delta 13': dict(delta_bits=13),
    'delta 12': dict(delta_bits=12),
    'drop 4': dict(drop_phase_bits=4),
    'drop 5': dict(drop_phase_bits=5),
    'drop 2': dict(drop_phase_bits=2),
    'bias 1': dict(bias=1),
    'bias 4': dict(bias=4),
    'bias -2': dict(bias=-2),
    'addr 7': dict(addr_bits=7),
    'w0 27 bias 2': dict(w0=27, bias=2),
    'w0 27 bias 4': dict(w0=27, bias=4),
    'w1 19 w2 11': dict(w1=19, w2=11),
    'w2 11 w3 2': dict(w2=11, w3=2),
    'w1 19 w3 2': dict(w1=19, w3=2),
}


def true_cost(design: it.Design, table, n_rot_hint: int) -> tuple[float, dict]:
    """Score using the rotation count the built circuit actually carries."""
    worst, margin = tt.margin_units(design, table)
    circuit = it.build(design, table=table, compute_only=True)
    stats = circuit.operation_statistics()
    q = circuit.num_qubits
    n_rot = n_rot_hint
    if n_rot and margin > 0:
        eps = math.pi * margin / n_rot
        t_rot = n_rot * (0.56 * math.log2(1 / eps) + 5.3)
    else:
        eps, t_rot = 0.0, 0.0
    c = stats.num_toffoli_like + (stats.num_t_like + t_rot) / 4
    return q * c, {'worst': worst, 'Q': q, 'CCX': stats.num_toffoli_like,
                   'n_rot': n_rot, 'c': c}


def main() -> None:
    table = np.load('best_w3.npy')
    print(f'{"name":>16} {"err/tol":>8} {"Q":>4} {"CCX":>6} {"C":>9} {"score":>12}')
    for name, changes in VARIANTS.items():
        try:
            d = dataclasses.replace(BASE, **changes)
            _, margin = tt.margin_units(d, table if not changes else None)
        except Exception as exc:  # noqa: BLE001
            print(f'{name:>16}  {type(exc).__name__}: {exc}')
            continue
        try:
            d_table = np.load('best_w3.npy') if not changes else it.int_table(d)
            value, info = true_cost(d, d_table, d.output_bits - d.drop_phase_bits)
        except Exception as exc:  # noqa: BLE001
            print(f'{name:>16}  build {type(exc).__name__}: {exc}')
            continue
        print(f'{name:>16} {info["worst"]:>8.3f} {info["Q"]:>4} {info["CCX"]:>6} '
              f'{info["c"]:>9.2f} {value:>12,.0f}')


if __name__ == '__main__':
    main()
