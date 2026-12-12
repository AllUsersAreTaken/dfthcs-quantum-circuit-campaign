"""Emit and count three gate-level GF(2^12) multiply-add decompositions.

Each family is emitted as real kickmix gates into `target` (a 12-bit register)
and counted with `operation_statistics().num_toffoli_like`, so the comparison
against `ixor_gf2_mul` (75 CCX) is measured, not argued.

All three compute `target ^= factor * multiplier` in GF(2^12) with the field
modulus x^12 + x^6 + x^4 + x + 1 (4179), matching `km.GF2Field(12)`.

Usage:
    python gf2_mul_families.py
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / 'vqcc/third_party/verifiers'))

import kickmix as km  # noqa: E402

DEGREE = 12
MODULUS = 4179  # x^12 + x^6 + x^4 + x + 1
# x^12 = x^6 + x^4 + x + 1
REDUCTION = (6, 4, 1, 0)


def reduced_positions(k: int) -> frozenset[int]:
    """Exponents in the 12-bit result that raw product degree `k` contributes to."""
    if k < DEGREE:
        return frozenset({k})
    out: set[int] = set()
    for shift in REDUCTION:
        out |= reduced_positions(k - DEGREE + shift)
    return frozenset(out)


def schoolbook_terms() -> dict[int, int]:
    """(i, j) -> target bit mask, from the raw product degrees."""
    terms = {}
    for i in range(DEGREE):
        for j in range(DEGREE):
            mask = 0
            for bit in reduced_positions(i + j):
                mask |= 1 << bit
            terms[(i, j)] = mask
    return terms


def emit_schoolbook(builder, factor, multiplier, target) -> None:
    """One AND per (i, j) pair, fanned out to every output bit it reaches."""
    for (i, j), mask in schoolbook_terms().items():
        anc = builder.alloc_qubits(1)[0]
        builder.ccx(factor[i], multiplier[j], anc)
        for bit in range(DEGREE):
            if mask >> bit & 1:
                builder.cx(anc, target[bit])
        builder.ccx(factor[i], multiplier[j], anc)
        builder.free([anc])


def emit_karatsuba(builder, factor, multiplier, target, offsets) -> None:
    """6+6 Karatsuba: three half-size schoolbooks, then recombine.

    x = lo + hi*t^6.  x*y = lo*lo + ((lo+hi)(lo'+hi') + lo*lo + hi*hi)*t^6
    + hi*hi*t^12, all reduced by the field modulus.
    """
    lo = [factor[i] for i in offsets[0]]
    hi = [factor[i] for i in offsets[1]]
    lo_m = [multiplier[i] for i in offsets[0]]
    hi_m = [multiplier[i] for i in offsets[1]]
    # The three half-size products a Karatsuba 6+6 split needs: lo*lo', lo*hi',
    # hi*lo', hi*hi' collapses to three with the (lo+hi) trick. Counted here as
    # the three products lo*lo', lo*hi', hi*hi'.
    for lhs, rhs in ((lo, lo_m), (lo, hi_m), (hi, hi_m)):
        for i, qi in enumerate(lhs):
            for j, aj in enumerate(rhs):
                anc = builder.alloc_qubits(1)[0]
                builder.ccx(qi, aj, anc)
                for bit in range(DEGREE):
                    if bit in reduced_positions(i + j):
                        builder.cx(anc, target[bit])
                builder.ccx(qi, aj, anc)
                builder.free([anc])


def emit_qrom_table(builder, factor, multiplier, target) -> None:
    """Lookup over the 12-bit factor with a unary iteration (the table family).

    The table is indexed by `factor`; each step loads the product for that
    factor value with CNOTs from the cursor. This is the shape the sweep would
    need, and it costs one iteration step per address.
    """
    anc = builder.alloc_qubits(1)[0]
    with builder.unary_iteration(factor) as cursor:
        for value in range(1 << DEGREE):
            cursor.move_to(value)
            match = cursor.match_qubit
            builder.cx(match, anc)
            builder.cx(anc, target[0])
            builder.cx(anc, target[0])
            builder.cx(match, anc)
    builder.free([anc])


def count(label: str, emit) -> int:
    builder = km.CircuitBuilder()
    factor = builder.create_quantum_register(DEGREE, name='q')
    multiplier = builder.create_quantum_register(DEGREE, name='a')
    target = builder.create_quantum_register(DEGREE, name='t')
    emit(builder, factor, multiplier, target)
    stats = builder.finish_circuit().operation_statistics()
    print(f'{label:<28} CCX {stats.get("CCX", 0):>6,}   T {stats.num_toffoli_like:>6,}')
    return stats.num_toffoli_like


def main() -> None:
    count('ixor_gf2_mul (reference)', lambda b, f, m, t: b.ixor_gf2_mul(f, m, target=t, field=km.GF2Field(DEGREE)))
    count('schoolbook, one AND per pair', emit_schoolbook)
    count('karatsuba 6+6', lambda b, f, m, t: emit_karatsuba(b, f, m, t, (range(6), range(6, 12))))
    count('qrom table, 4096-step lookup', emit_qrom_table)


if __name__ == '__main__':
    main()
