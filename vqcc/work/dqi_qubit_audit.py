"""Attribute the dqi qubit peak: how many qubits are live during an EEA round
and how many are the reg_a/reg_b mirror pair."""

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'vqcc/third_party/verifiers'))

import kickmix as km  # noqa: E402
import dqi.dqi_reference_circuit as ref  # noqa: E402

for n_iters in (1, 2, 3):
    b = km.CircuitBuilder()
    n, degree = 70, 12
    syn = [b.create_quantum_register(degree, name=f'S{i}') for i in range(n)]
    err = [b.create_classical_register(degree, name=f'E{j}') for j in range(4095)]
    d = ref.ProosAndZalkaDecoder(n, km.GF2Field(degree))
    before = b.num_allocated_qubits
    d.build_syndrome_decoding_mbuc(b, syndromes=syn, error_mbuc=err, n_iters=n_iters)
    after = b.num_allocated_qubits
    peak = b.max_qubits() if callable(getattr(b, 'max_qubits', None)) else getattr(b, 'max_qubits', None)
    circ = b.finish_circuit()
    st = circ.operation_statistics()
    print(f'n_iters={n_iters}: allocated_before={before} allocated_after={after} '
          f'max_qubits={peak} circuit_qubits={circ.num_qubits} '
          f'ccx={st.get("CCX", 0):,} cswap={st.get("CSWAP", 0):,}', flush=True)
