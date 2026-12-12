"""Random-restart table fit: perturb the rounded table, descend, keep the best.

The single descent always lands on the same local optimum. This starts from
perturbed tables (each entry moved by a random +-1/+-2) and keeps whichever
restart ends with the lowest worst ratio. Its job is to answer one question:
is the 0.9415 (or 1.1271) figure a local optimum or the true minimum for that
table shape?

Usage:
    python restart_fit.py DESIGN_JSON RESTARTS [SEED]
"""

from __future__ import annotations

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


def main() -> None:
    path = sys.argv[1]
    restarts = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    rng = np.random.default_rng(int(sys.argv[3]) if len(sys.argv) > 3 else 0)
    design = it.Design(**json.loads(open(path).read()))
    xs = np.arange(1, it.MAX_X + 1)
    limits = np.array([w + (1 if k == 0 else 0) for k, w in enumerate(design.widths)])
    subs = sf.segments(design, xs)
    fresh = it.int_table(design)

    best_table, best_worst = None, math.inf
    for r in range(restarts):
        t0 = time.monotonic()
        table = fresh.copy()
        if r:
            noise = rng.integers(-2, 3, size=table.shape)
            table = np.clip(table + noise, 0, (1 << limits) - 1)
        table, worst = it.refine_table(design, sweeps=3, table=table, verbose=False)
        table, worst = sf.two_d_pass(design, table, xs, subs, limits)
        print(f'{path} restart {r}: worst {worst:.4f} [{time.monotonic() - t0:.0f}s]', flush=True)
        if worst < best_worst:
            best_table, best_worst = table, worst

    print(f'{path} BEST worst {best_worst:.4f}', flush=True)
    if best_worst < 1.0:
        _, margin = tt.margin_units(design, best_table)
        circuit = it.build(design, table=best_table)
        stats = circuit.operation_statistics()
        n_rot = int(stats.num_z_pow(min_clifford_hierarchy_level=4))
        eps = math.pi * margin / n_rot if n_rot else None
        t_rot = rotation_t_count(eps) if n_rot else 0.0
        c = stats.num_toffoli_like + (stats.num_t_like + n_rot * t_rot) / 4
        score = circuit.num_qubits * c
        print(f'{path}: Q={circuit.num_qubits} CCX={stats.num_toffoli_like} '
              f'C={c:.2f} score={score:,.0f} ({REFERENCE / score:.3f}x)', flush=True)
        out = path.replace('.design.json', '_restart')
        it.build(design, table=best_table).to_file(out + '.kmb', format='kmb')
        np.save(out + '.npy', best_table)
        print(f'wrote {out}.kmb', flush=True)


if __name__ == '__main__':
    main()
