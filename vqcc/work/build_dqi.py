"""Build the dqi reference decoder with a chosen EEA iteration count.

The reference uses `3 * (n + 1) + 9` iterations. Fewer iterations means the EEA
stops early on inputs that need more, which costs a phase error on those shots
but cuts T almost proportionally. The reverse pass is the exact adjoint of the
forward pass, so every qubit is still restored either way.

Usage:
    python build_dqi.py OUT.kmb [--n-iters N] [--m 4095] [--n 70] [--degree 12]
"""

from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / 'vqcc/third_party/verifiers'))

import kickmix as km  # noqa: E402
import dqi.dqi_reference_circuit as ref  # noqa: E402


def build(out: str, *, n_iters: int | None, m: int, n: int, degree: int) -> None:
    builder = km.CircuitBuilder()
    syndromes = [builder.create_quantum_register(degree, name=f'S{i}') for i in range(n)]
    error_mbuc = [builder.create_classical_register(degree, name=f'E{j}') for j in range(m)]
    ref.ProosAndZalkaDecoder(n, km.GF2Field(degree)).build_syndrome_decoding_mbuc(
        builder,
        syndromes=syndromes,
        error_mbuc=error_mbuc,
        n_iters=n_iters or ref.default_n_iters(n),
    )
    circuit = builder.finish_circuit()
    circuit.to_file(out, format='kmb')
    stats = circuit.operation_statistics()
    print(f'wrote {out}: n_iters={n_iters or ref.default_n_iters(n)} '
          f'toffoli={stats.num_toffoli_like:,} qubits={circuit.num_qubits}', flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('output')
    p.add_argument('--n-iters', type=int, default=None)
    p.add_argument('--m', type=int, default=4095)
    p.add_argument('--n', type=int, default=70)
    p.add_argument('--degree', type=int, default=12)
    a = p.parse_args()
    build(a.output, n_iters=a.n_iters, m=a.m, n=a.n, degree=a.degree)


if __name__ == '__main__':
    main()
