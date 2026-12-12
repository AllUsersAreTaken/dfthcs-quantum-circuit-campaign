"""Tune the QROM + cubic Horner invsqrt design, then emit the best circuit.

The objective is the verifier's score, `Q * (CCX + T/4)`, computed the way the
verifier computes it: the rotations are priced at the precision the leftover
phase margin allows. The constraint is the worst phase error over every x in
[1, 3,133,452], from the exact integer model, which must stay below a safety
fraction of the tolerance.

Usage:
    python tune_invsqrt.py [--rounds N] [--target 0.95]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import invsqrt_table as it  # noqa: E402

TOL = 2.0**-24
MASK64 = (1 << 64) - 1
XS = np.arange(1, it.MAX_X + 1)
SQRT_X = np.sqrt(XS.astype(np.float64))


def margin_units(design: it.Design, table=None) -> tuple[float, float]:
    """`(worst error over tolerance, smallest remaining margin in turns)`.

    The verifier tracks the phase in units of 2^-64 turns, so the margin it sees
    is `floor(tol) - |error|` in those units; both are reproduced here.
    """
    ratio = it.ratios(design, table, XS)
    tol = TOL / SQRT_X
    margin = tol - ratio * tol
    return float(ratio.max()), float(margin.min())


def score(design: it.Design, circuit, table=None) -> tuple[float, dict]:
    """The verifier's score for this design, using its own rotation pricing."""
    worst, margin = margin_units(design, table)
    stats = circuit.operation_statistics()
    q = circuit.num_qubits
    n_rot = design.output_bits - design.drop_phase_bits
    if n_rot:
        eps = math.pi * margin / n_rot
        if not eps > 0:
            return float('inf'), {'worst_over_tol': worst, 'margin': margin, 'eps': eps,
                                  'qubits': q, 'ccx': stats.num_toffoli_like}
        t_rot = n_rot * (0.56 * math.log2(1 / eps) + 5.3)
    else:
        eps, t_rot = None, 0.0
    c = stats.num_toffoli_like + (stats.num_t_like + t_rot) / 4
    return q * c, {'worst_over_tol': worst, 'margin': margin, 'eps': eps,
                   'qubits': q, 'ccx': stats.num_toffoli_like, 'n_rot': n_rot,
                   'c': c}


def evaluate(design: it.Design, target: float, table=None) -> tuple[float, dict] | None:
    try:
        worst, _ = margin_units(design, table)
    except (ValueError, OverflowError):
        return None
    if not worst < target:
        return None
    try:
        circuit = it.build(design, table=table)
    except Exception:  # noqa: BLE001
        return None
    value, info = score(design, circuit, table)
    if not math.isfinite(value):
        return None
    return value, info


def scan(target: float) -> None:
    """One line per design on a small grid: quadratic vs. cubic, several table sizes."""
    print(f'{"deg":>3} {"addr":>4} {"err/tol":>8} {"Q":>4} {"CCX":>6} {"C":>10} {"score":>12}')
    for degree in (2, 3):
        for addr_bits in (8, 9, 10, 11):
            widths = {2: dict(w0=28, w1=21, w2=15, w3=10),
                      3: dict(w0=28, w1=21, w2=14, w3=7)}[degree]
            design = it.Design(addr_bits=addr_bits, degree=degree, delta_bits=14,
                               drop_phase_bits=3, **widths)
            try:
                worst, _ = margin_units(design)
                circuit = it.build(design)
                value, info = score(design, circuit)
            except Exception as exc:  # noqa: BLE001
                print(f'{degree:>3} {addr_bits:>4}  {type(exc).__name__}: {exc}')
                continue
            flag = '' if worst < target else '  (over target)'
            text = f'{value:>12,.0f}' if math.isfinite(value) else f'{"fail":>12}'
            print(f'{degree:>3} {addr_bits:>4} {worst:>8.3f} {info["qubits"]:>4} '
                  f'{info["ccx"]:>6} {info.get("c", 0):>10.2f} {text}{flag}')


def refine(args) -> None:
    """Improve the rounded table with coordinate descent, then retry width cuts."""
    design = (it.Design(**json.loads(args.start)) if args.start
              else it.Design(w0=28, w1=21, w2=14, w3=7, delta_bits=14, drop_phase_bits=3))
    print(f'start {design}')
    table, worst = it.refine_table(design, sweeps=args.sweeps, verbose=True)
    circuit = it.build(design, table=table)
    value, info = score(design, circuit, table)
    print(f'  refined worst {worst:.4f}, score {value:,.0f} ({2076774.2337 / value:.2f}x)  {info}')
    best = (value, design, table, info)

    # A cut in any width needs its own rounding and its own rounding errors, so
    # re-round the table at the narrower widths and refine that table too.
    cuts = ['addr_bits', 'w0', 'w1', 'w2', 'w3', 'delta_bits', 'drop_phase_bits', 'bias', 'degree']
    for name in cuts:
        for delta in (-1, -2):
            try:
                cand = dataclasses.replace(design, **{name: getattr(design, name) + delta})
                fresh = it.int_table(cand)
            except (ValueError, IndexError):
                continue
            cand_table, cand_worst = it.refine_table(cand, sweeps=max(1, args.sweeps - 1), table=fresh)
            if cand_worst >= args.target:
                continue
            cand_circuit = it.build(cand, table=cand_table)
            cand_value, cand_info = score(cand, cand_circuit, cand_table)
            if cand_value < best[0]:
                print(f'  {name} {getattr(design, name)} -> {getattr(cand, name)}: '
                      f'{cand_value:,.0f} err/tol {cand_worst:.3f} Q={cand_info["qubits"]} '
                      f'CCX={cand_info["ccx"]}')
                best = (cand_value, cand, cand_table, cand_info)

    value, design, table, info = best
    print(f'\nbest {design}\n  score {value:,.0f} ({2076774.2337 / value:.2f}x over the reference)\n  {info}')
    it.build(design, table=table).to_file(args.out, format='kmb')
    np.save(Path(args.out).with_suffix('.npy'), table)
    Path(args.out).with_suffix('.design.json').write_text(json.dumps(dataclasses.asdict(design), indent=2))
    print(f'wrote {args.out} and its table')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--rounds', type=int, default=6)
    ap.add_argument('--target', type=float, default=0.95,
                    help='worst error must stay below this fraction of the tolerance')
    ap.add_argument('--start', default='', help='JSON Design to start from')
    ap.add_argument('--out', default='invsqrt_table.kmb')
    ap.add_argument('--scan', action='store_true',
                    help='print properties for a grid of designs instead of searching')
    ap.add_argument('--refine', action='store_true',
                    help='tune the quantized coefficients, then try single-width cuts')
    ap.add_argument('--sweeps', type=int, default=4, help='refinement sweeps on the start design')
    args = ap.parse_args()

    if args.scan:
        scan(args.target)
        return
    if args.refine:
        refine(args)
        return

    if args.start:
        design = it.Design(**json.loads(args.start))
    else:
        # A design that passes: two extra bits on the two widest scales.
        design = it.Design(w0=28, w1=22, w2=15, w3=10)

    best = evaluate(design, args.target)
    if best is None:
        raise SystemExit(f'start design does not pass: {design}')
    print(f'start {design}')
    print(f'  score {best[0]:,.0f}  {best[1]}')

    fields = ['addr_bits', 'degree', 'w0', 'w1', 'w2', 'w3', 'delta_bits', 'drop_phase_bits', 'bias']
    for rnd in range(args.rounds):
        improved = False
        for name in fields:
            for delta in (-2, -1, 1, 2):
                value = getattr(design, name) + delta
                try:
                    cand = dataclasses.replace(design, **{name: value})
                except ValueError:
                    continue
                r = evaluate(cand, args.target)
                if r is None or r[0] >= best[0]:
                    continue
                print(f'  {name} {getattr(design, name)} -> {value}: '
                      f'{r[0]:,.0f} ({best[0] / r[0]:.3f}x) err/tol {r[1]["worst_over_tol"]:.3f} '
                      f'Q={r[1]["qubits"]} CCX={r[1]["ccx"]}')
                design, best = cand, r
                improved = True
        if not improved:
            break

    value, info = best
    print(f'\nbest {design}')
    print(f'  score {value:,.0f}  ({2076774.2337 / value:.2f}x over the reference)')
    print(f'  {info}')
    circuit = it.build(design)
    circuit.to_file(args.out, format='kmb')
    print(f'wrote {args.out}')
    Path(args.out).with_suffix('.design.json').write_text(json.dumps(dataclasses.asdict(design), indent=2))


if __name__ == '__main__':
    main()
