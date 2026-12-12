"""Build the dqi decoder from a patched copy of the reference circuit.

`dqi_cut_circuit.py` is a copy of `dqi/dqi_reference_circuit.py` with the
multiply gate tightened to `multiplies = i < lim_a`. This script builds it so
the change can be verified without touching the third-party mirror.

Usage:
    python build_dqi_cut.py OUT.kmb [--n-iters N]
"""

from __future__ import annotations

import argparse
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'vqcc/third_party/verifiers'))
sys.path.insert(0, str(HERE))

import kickmix as km  # noqa: E402
import dqi_cut_circuit as ref  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('output')
    p.add_argument('--n-iters', type=int, default=219)
    a = p.parse_args()

    builder = km.CircuitBuilder()
    syndromes = [builder.create_quantum_register(12, name=f'S{i}') for i in range(70)]
    errors = [builder.create_classical_register(12, name=f'E{j}') for j in range(4095)]
    ref.ProosAndZalkaDecoder(70, km.GF2Field(12)).build_syndrome_decoding_mbuc(
        builder, syndromes=syndromes, error_mbuc=errors, n_iters=a.n_iters
    )
    circuit = builder.finish_circuit()
    circuit.to_file(a.output, format='kmb')
    stats = circuit.operation_statistics()
    print(f'wrote {a.output}: n_iters={a.n_iters} '
          f'toffoli={stats.num_toffoli_like:,} qubits={circuit.num_qubits}', flush=True)


if __name__ == '__main__':
    main()
