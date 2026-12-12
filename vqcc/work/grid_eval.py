"""Evaluate a JSON list of full design dicts: fit, ratio, real score.

Usage:
    python grid_eval.py designs.json [tag_prefix]
"""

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


def main() -> None:
    path = sys.argv[1]
    designs = json.loads(open(path).read())
    for spec in designs:
        spec = dict(spec)
        name = spec.pop('name', '')
        spec.pop('tag', None)
        d = it.Design(**spec)
        tag = f"{spec.get('tag', 'g')}_{d.degree}_a{d.addr_bits}_w{d.w1}_{d.w2}_b{d.bias}_d{d.drop_phase_bits}"
        t0 = time.monotonic()
        table, worst = it.refine_table(d, sweeps=3, verbose=False)
        if worst >= 1.0:
            print(f'{tag} {worst:.3f} fail [{time.monotonic() - t0:.0f}s]', flush=True)
            continue
        limits = np.array([w + (1 if k == 0 else 0) for k, w in enumerate(d.widths)])
        table, worst = sf.two_d_pass(d, table, XS, sf.segments(d, XS), limits)
        if worst >= 1.0:
            print(f'{tag} after 2-D {worst:.3f} fail', flush=True)
            continue
        _, margin = tt.margin_units(d, table)
        circuit = it.build(d, table=table)
        stats = circuit.operation_statistics()
        n_rot = int(stats.num_z_pow(min_clifford_hierarchy_level=4))
        eps = math.pi * margin / n_rot if n_rot else None
        t_rot = rotation_t_count(eps) if n_rot else 0.0
        c = stats.num_toffoli_like + (stats.num_t_like + n_rot * t_rot) / 4
        value = circuit.num_qubits * c
        print(f'{tag} {name} worst {worst:.3f} Q={circuit.num_qubits} '
              f'CCX={stats.num_toffoli_like} n_rot={n_rot} C={c:.2f} '
              f'score={value:,.0f} ({REFERENCE / value:.2f}x) '
              f'[{time.monotonic() - t0:.0f}s]', flush=True)
        it.build(d, table=table).to_file(f'{tag}.kmb', format='kmb')
        np.save(f'{tag}.npy', table)
        open(f'{tag}.design.json', 'w').write(json.dumps(dataclasses.asdict(d), indent=2))


if __name__ == '__main__':
    main()
