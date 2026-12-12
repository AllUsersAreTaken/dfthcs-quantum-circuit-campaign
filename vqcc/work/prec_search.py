"""Search the invsqrt precision widths against the official fixed-point model.

For each candidate `Precision` this reports the exact circuit cost (qubits and
Toffoli-like gates, from the reference builder itself) and the worst relative
error of the official `fixed_point_model` over the whole domain.
A candidate is usable only if that error stays below 2^-24 (the verifier's
tolerance), with margin left for the rotation-synthesis budget.

Usage:
    python prec_search.py [--stride N] [--limit K]
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools
import sys
import time
from pathlib import Path

import numpy as np

VERIFIERS = Path(__file__).resolve().parent.parent / 'vqcc/third_party/verifiers'
sys.path.insert(0, str(VERIFIERS))

import kickmix as km  # noqa: E402
from invsqrt import nr_reference_circuit as nr  # noqa: E402

N_P = 10
MAX_X = 3 * (2**N_P - 2) ** 2
TOL = 2.0**-24
BASE = nr.Precision()


def toffolis(circuit: km.Circuit) -> int:
    return circuit.operation_statistics().num_toffoli_like


def worst_error(prec: nr.Precision, xs: np.ndarray) -> float:
    try:
        return float(np.max(nr.relative_error(N_P, prec, xs)))
    except OverflowError:
        return float('inf')


def evaluate(prec: nr.Precision, xs: np.ndarray) -> dict:
    circuit = nr.build_nr_circuit(N_P, prec=prec)
    return {
        'prec': prec,
        'qubits': circuit.num_qubits,
        'toffolis': toffolis(circuit),
        'worst_rel_error': worst_error(prec, xs),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--stride', type=int, default=7, help='keep every Nth x (1 = all)')
    ap.add_argument('--limit', type=int, default=0, help='cap the number of candidates')
    args = ap.parse_args()

    xs = np.arange(1, MAX_X + 1, dtype=np.int64)[:: args.stride]
    print(f'domain sample: {len(xs)} values of x, tolerance 2^-24 = {TOL:.3e}')
    t0 = time.monotonic()
    base = evaluate(BASE, xs)
    print(f'reference  Q={base["qubits"]:>4} CCX={base["toffolis"]:>5} '
          f'err={base["worst_rel_error"]:.3e} ({base["worst_rel_error"] / TOL:.2f} of tol) '
          f'[{time.monotonic() - t0:.1f}s]')

    # One notch down on each width at a time, around the reference.
    fields = [f.name for f in dataclasses.fields(nr.Precision) if f.name.endswith('_bits')]
    single = []
    for name in fields:
        for drop in (1, 2, 3):
            cand = dataclasses.replace(BASE, **{name: getattr(BASE, name) - drop})
            try:
                single.append(evaluate(cand, xs))
            except Exception as ex:  # noqa: BLE001
                print(f'  {name}-{drop}: build failed ({ex})')
    print('\nsingle-width reductions:')
    print(f'{"field":>15} {"Q":>4} {"CCX":>5} {"err/tol":>8}  score ratio')
    for r in sorted(single, key=lambda r: r['qubits'] * r['toffolis']):
        p = r['prec']
        changed = [f.name for f in dataclasses.fields(BASE)
                   if getattr(p, f.name) != getattr(BASE, f.name)]
        ratio = (p and (base['qubits'] * base['toffolis']) / (r['qubits'] * r['toffolis']))
        print(f'{",".join(changed):>15} {r["qubits"]:>4} {r["toffolis"]:>5} '
              f'{r["worst_rel_error"] / TOL:>8.2f}  {ratio:.3f}')

    if args.limit:
        return

    # Joint search: the fields that worked individually, all together.
    good = {name for r in single if r['worst_rel_error'] < TOL
            for name in [next(f.name for f in dataclasses.fields(BASE)
                              if getattr(r['prec'], f.name) != getattr(BASE, f.name))]}
    print(f'\njoint search over {sorted(good)}')
    grids = []
    for name in fields:
        vals = [getattr(BASE, name)]
        if name in good:
            vals += [getattr(BASE, name) - d for d in (1, 2, 3, 4)]
        grids.append(vals)
    best = None
    for combo in itertools.product(*grids):
        cand = dataclasses.replace(BASE, **dict(zip(fields, combo)))
        try:
            r = evaluate(cand, xs)
        except Exception:  # noqa: BLE001
            continue
        if r['worst_rel_error'] >= TOL:
            continue
        ratio = (base['qubits'] * base['toffolis']) / (r['qubits'] * r['toffolis'])
        if best is None or ratio > best[0]:
            best = (ratio, r)
    if best:
        ratio, r = best
        print(f'best joint: {r["prec"]}')
        print(f'  Q={r["qubits"]} CCX={r["toffolis"]} err/tol={r["worst_rel_error"] / TOL:.2f} '
              f'score ratio {ratio:.3f}x')


if __name__ == '__main__':
    main()
