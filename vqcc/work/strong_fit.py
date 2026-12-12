"""A stronger table fit: 2-D moves per row plus random restarts.

`refine_table` only moves one coefficient by one unit. When two coefficients of
the same row need to move together (one step each), that descent stalls. This
tries every pair of coefficients in a row at once, then keeps the best of three
perturbed restarts. It reports the worst ratio after each phase and, when the
design passes, the real score.

Usage:
    python strong_fit.py DESIGN_JSON [DESIGN_JSON ...]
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
import tune_invsqrt as tt  # noqa: E402
from invsqrt.verify_submission_invsqrt import rotation_t_count  # noqa: E402

T_PER_TOFFOLI = 4
REFERENCE = 2076774.2337


def segments(design: it.Design, xs: np.ndarray):
    _, _, j = it._address(design, xs)
    order = np.argsort(j, kind='stable')
    edges = np.searchsorted(j[order], np.arange(design.num_entries + 1))
    return [order[edges[r]:edges[r + 1]] for r in range(design.num_entries)]


def two_d_pass(design, table, xs, subs, limits) -> tuple[np.ndarray, float]:
    """Sweep every row, trying all ordered coefficient pairs one step each."""
    table = table.copy()
    worst_all = None
    for r, rows in enumerate(subs):
        if not len(rows):
            continue
        sub = xs[rows]
        try:
            current = float(it.ratios(design, table, sub).max())
        except OverflowError:
            current = math.inf
        moved = True
        while moved:
            moved = False
            for k1 in range(design.degree + 1):
                for k2 in range(design.degree + 1):
                    if k1 == k2:
                        continue
                    for s1 in (-1, 1):
                        for s2 in (-1, 1):
                            v1 = table[r, k1] + s1
                            v2 = table[r, k2] + s2
                            if not (0 <= v1 < (1 << limits[k1]) and 0 <= v2 < (1 << limits[k2])):
                                continue
                            a, b = table[r, k1], table[r, k2]
                            table[r, k1], table[r, k2] = v1, v2
                            try:
                                cand = float(it.ratios(design, table, sub).max())
                            except OverflowError:
                                cand = math.inf
                            if cand < current:
                                current, moved = cand, True
                                a, b = v1, v2
                            else:
                                table[r, k1], table[r, k2] = a, b
        worst_all = current if worst_all is None else max(worst_all, current)
    return table, float(it.ratios(design, table, xs).max())


def main() -> None:
    paths = sys.argv[1:] or ['best_w3.design.json']
    xs = np.arange(1, it.MAX_X + 1)
    for path in paths:
        design = it.Design(**json.loads(open(path).read()))
        limits = np.array([w + (1 if k == 0 else 0) for k, w in enumerate(design.widths)])
        subs = segments(design, xs)
        t0 = time.monotonic()
        table, worst = it.refine_table(design, sweeps=4, verbose=False)
        print(f'{path}: descent worst {worst:.4f} [{time.monotonic() - t0:.0f}s]', flush=True)
        table, worst = two_d_pass(design, table, xs, subs, limits)
        print(f'{path}: after 2-D worst {worst:.4f} [{time.monotonic() - t0:.0f}s]', flush=True)
        if worst < 1.0:
            _, margin = tt.margin_units(design, table)
            circuit = it.build(design, table=table)
            stats = circuit.operation_statistics()
            n_rot = int(stats.num_z_pow(min_clifford_hierarchy_level=4))
            eps = math.pi * margin / n_rot if n_rot else None
            t_rot = rotation_t_count(eps) if n_rot else 0.0
            c = stats.num_toffoli_like + (stats.num_t_like + n_rot * t_rot) / T_PER_TOFFOLI
            score = circuit.num_qubits * c
            print(f'{path}: Q={circuit.num_qubits} CCX={stats.num_toffoli_like} '
                  f'n_rot={n_rot} C={c:.2f} score={score:,.0f} ({REFERENCE / score:.3f}x)', flush=True)
            out = path.replace('.design.json', '_strong')
            it.build(design, table=table).to_file(out + '.kmb', format='kmb')
            np.save(out + '.npy', table)
            print(f'{path}: wrote {out}.kmb', flush=True)


if __name__ == '__main__':
    main()
