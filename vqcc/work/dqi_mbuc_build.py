"""Build the dqi decoder with the EEA block swap made measurement-based.

Only the `_swap_a_and_b` site is converted. Its AND target (`swap_ctrl`) is used
by nothing except this swap, so measuring it into a classical bit, doing a free
SWAP under that classical condition, and letting hmr restore the qubit to |0>
is exact: every register-file gate acts on the per-shot basis state.

Usage: python dqi_mbuc_build.py OUT.kmb [--n-iters 219] [--site swap|all]
"""

from __future__ import annotations

import argparse
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'vqcc/third_party/verifiers'))

import kickmix as km  # noqa: E402

SRC = HERE.parent / 'vqcc/third_party/verifiers/dqi/dqi_reference_circuit.py'

OLD_SWAP = """            swap_ctrl = builder.alloc_qubits(1)[0]
            builder.init_and(c3_hc, flag, swap_ctrl)
            lhs = km.array([q for r in (n_A, n_a, *reg_a) for q in r])
            rhs = km.array([q for r in (n_B, n_b, *reg_b) for q in r])
            builder.cswap(swap_ctrl, lhs, rhs)
            builder.del_and(c3_hc, flag, swap_ctrl)
            builder.free(swap_ctrl)"""

NEW_SWAP = """            swap_ctrl = builder.alloc_qubits(1)[0]
            cond = builder.alloc_bits(1)[0]
            builder.init_and(c3_hc, flag, swap_ctrl)
            lhs = km.array([q for r in (n_A, n_a, *reg_a) for q in r])
            rhs = km.array([q for r in (n_B, n_b, *reg_b) for q in r])
            builder.hmr(swap_ctrl, cond)
            builder.push_condition(cond)
            builder.swap(lhs, rhs)
            builder.pop_condition()
            builder.free(swap_ctrl)"""

OLD_CHIEN = """                        if len(swaps) == 1:
                            builder.cswap(swaps[0], q_i, reg_a[i])
                        elif swaps:
                            both = builder.alloc_qubits(1)[0]
                            builder.cx(km.array(swaps), both)
                            builder.cswap(both, q_i, reg_a[i])
                            builder.cx(km.array(swaps), both)
                            builder.free(both)"""

NEW_CHIEN = """                        if swaps:
                            both = builder.alloc_qubits(1)[0]
                            cbit = builder.alloc_bits(1)[0]
                            builder.cx(km.array(swaps), both)
                            builder.hmr(both, cbit)
                            builder.push_condition(cbit)
                            builder.swap(q_i, reg_a[i])
                            builder.pop_condition()
                            builder.free(both)"""

OLD_SHIFT = "                    builder.cswap(do_shift, reg_b[i - 1], reg_b[i])"
NEW_SHIFT = """                    shift_bit = builder.alloc_bits(1)[0]
                    builder.hmr(do_shift, shift_bit)
                    builder.push_condition(shift_bit)
                    builder.swap(reg_b[i - 1], reg_b[i])
                    builder.pop_condition()"""


def patched_module(site: str):
    code = SRC.read_text()
    if OLD_SWAP not in code:
        raise SystemExit('swap pattern not found')
    code = code.replace(OLD_SWAP, NEW_SWAP)
    if site in ('chien', 'all'):
        if OLD_CHIEN not in code:
            raise SystemExit('chien pattern not found')
        code = code.replace(OLD_CHIEN, NEW_CHIEN)
    if site == 'all':
        if OLD_SHIFT not in code:
            raise SystemExit('shift pattern not found')
        code = code.replace(OLD_SHIFT, NEW_SHIFT)
    ns = {'__name__': 'dqi_mbuc', '__file__': str(SRC)}
    exec(compile(code, str(SRC), 'exec'), ns)  # noqa: S102
    return ns


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('output')
    p.add_argument('--n-iters', type=int, default=219)
    p.add_argument('--site', default='swap', choices=('swap', 'chien', 'all'))
    a = p.parse_args()

    ns = patched_module(a.site)
    builder = km.CircuitBuilder()
    n, m, degree = 70, 4095, 12
    syndromes = [builder.create_quantum_register(degree, name=f'S{i}') for i in range(n)]
    error_mbuc = [builder.create_classical_register(degree, name=f'E{j}') for j in range(m)]
    ns['ProosAndZalkaDecoder'](n, km.GF2Field(degree)).build_syndrome_decoding_mbuc(
        builder, syndromes=syndromes, error_mbuc=error_mbuc, n_iters=a.n_iters)
    circuit = builder.finish_circuit()
    circuit.to_file(a.output, format='kmb')
    stats = circuit.operation_statistics()
    print(f'wrote {a.output}: site={a.site} n_iters={a.n_iters} '
          f'ccx={stats.get("CCX", 0):,} cswap={stats.get("CSWAP", 0):,} '
          f'toffoli={stats.num_toffoli_like:,} qubits={circuit.num_qubits}', flush=True)


if __name__ == '__main__':
    main()
