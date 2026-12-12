"""Structural probe: shrink the EEA register count `m = n + 3`.

The decoder keeps `m` 12-bit registers in `reg_a` and `m` in `reg_b`, and that
2 * m * degree is 92.6% of the qubit total. `m = n + 3` carries three head
registers for the quotient; the probe asks how many the algorithm really needs.

It execs a patched copy of the reference source, so the third-party mirror is
untouched.

Usage:
    python dqi_s2_build.py OUT.kmb --m-extra 2 [--n-iters 219]
"""

from __future__ import annotations

import argparse
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'vqcc/third_party/verifiers'))

import kickmix as km  # noqa: E402

SRC = HERE.parent / 'vqcc/third_party/verifiers/dqi/dqi_reference_circuit.py'


def patched_module(extra: int):
    code = SRC.read_text()
    if 'm = n + 3' not in code:
        raise SystemExit('pattern m = n + 3 not found; source changed')
    code = code.replace('m = n + 3', f'm = n + {extra}')
    ns = {'__name__': 'dqi_patched', '__file__': str(SRC)}
    exec(compile(code, str(SRC), 'exec'), ns)  # noqa: S102
    return ns


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('output')
    p.add_argument('--m-extra', type=int, default=2)
    p.add_argument('--n-iters', type=int, default=219)
    p.add_argument('--m', type=int, default=4095)
    p.add_argument('--n', type=int, default=70)
    p.add_argument('--degree', type=int, default=12)
    a = p.parse_args()

    ns = patched_module(a.m_extra)
    ref = ns['ProosAndZalkaDecoder']
    builder = km.CircuitBuilder()
    syndromes = [builder.create_quantum_register(a.degree, name=f'S{i}') for i in range(a.n)]
    error_mbuc = [builder.create_classical_register(a.degree, name=f'E{j}') for j in range(a.m)]
    ref(a.n, km.GF2Field(a.degree)).build_syndrome_decoding_mbuc(
        builder, syndromes=syndromes, error_mbuc=error_mbuc, n_iters=a.n_iters)
    circuit = builder.finish_circuit()
    circuit.to_file(a.output, format='kmb')
    stats = circuit.operation_statistics()
    print(f'wrote {a.output}: m_extra={a.m_extra} n_iters={a.n_iters} '
          f'toffoli={stats.num_toffoli_like:,} qubits={circuit.num_qubits}', flush=True)


if __name__ == '__main__':
    main()
