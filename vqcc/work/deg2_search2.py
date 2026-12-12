"""Second grid around the quadratic winner (addr 9, w1 19, w2 13)."""

from __future__ import annotations

import dataclasses
import json
import math
import sys
import time

import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, '../vqcc/third_party/verifiers')

import invsqrt_table as it  # noqa: E402
import strong_fit as sf  # noqa: E402
import tune_invsqrt as tt  # noqa: E402
from invsqrt.verify_submission_invsqrt import rotation_t_count  # noqa: E402

REFERENCE = 2076774.2337
XS = np.arange(1, it.MAX_X + 1)


def score_of(design, table):
    _, margin = tt.margin_units(design, table)
    circuit = it.build(design, table=table)
    stats = circuit.operation_statistics()
    n_rot = int(stats.num_z_pow(min_clifford_hierarchy_level=4))
    eps = math.pi * margin / n_rot if n_rot else None
    t_rot = rotation_t_count(eps) if n_rot else 0.0
    c = stats.num_toffoli_like + (stats.num_t_like + n_rot * t_rot) / 4
    return circuit.num_qubits * c, {'Q': circuit.num_qubits,
                                    'CCX': stats.num_toffoli_like,
                                    'n_rot': n_rot, 'C': c}


def main() -> None:
    cases = json.loads(open('deg2_cases2.json').read())
    for addr, w0, w1, w2 in cases:
        d = it.Design(addr_bits=addr, degree=2, w0=w0, w1=w1, w2=w2, w3=2,
                      delta_bits=it.WIDTH - addr, drop_phase_bits=3,
                      binary_shift=True, bias=0)
        tag = f'deg2_a{addr}_w{w1}_{w2}_b{w0}'
        t0 = time.monotonic()
        table, worst = it.refine_table(d, sweeps=3, verbose=False)
        if worst >= 1.0:
            print(f'{tag} worst {worst:.3f} fail [{time.monotonic() - t0:.0f}s]', flush=True)
            continue
        limits = np.array([w + (1 if k == 0 else 0) for k, w in enumerate(d.widths)])
        subs = sf.segments(d, XS)
        table, worst = sf.two_d_pass(d, table, XS, subs, limits)
        if worst >= 1.0:
            print(f'{tag} after 2-D {worst:.3f} fail [{time.monotonic() - t0:.0f}s]', flush=True)
            continue
        value, info = score_of(d, table)
        print(f'{tag} worst {worst:.3f} Q={info["Q"]} CCX={info["CCX"]} '
              f'n_rot={info["n_rot"]} C={info["C"]:.2f} score={value:,.0f} '
              f'({REFERENCE / value:.2f}x) [{time.monotonic() - t0:.0f}s]', flush=True)
        it.build(d, table=table).to_file(f'{tag}.kmb', format='kmb')
        np.save(f'{tag}.npy', table)
        open(f'{tag}.design.json', 'w').write(json.dumps(dataclasses.asdict(d), indent=2))


if __name__ == '__main__':
    main()
