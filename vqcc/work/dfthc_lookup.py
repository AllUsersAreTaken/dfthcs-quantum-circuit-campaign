"""Build the ANGLE_k family as one library QROM load per circuit.

The starter kit builds each ANGLE_k from Qualtran's AND-ladder QROM: 7,948
Toffolis and a 12*J+23 qubit width. The same unitary - |address>|0> ->
|address>|table[address]> - is what `CircuitBuilder.init_lookup` computes, and
the library charges 254 Toffolis for it whatever the width. This emits that
family with the same register names, so the verifier reads it unchanged.

Usage:
    python dfthc_lookup.py SOURCE_DIR OUT_DIR [J]
"""

from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np

KIT = Path('S:/Agent/QSExplore/vqcc/data/starter_kit')
sys.path.insert(0, str(KIT))

import kickmix as km  # noqa: E402
from starter.task1_factorization.solution_io import read_factorization  # noqa: E402
from starter.task2_angles.encode import TREES, encode_inputs  # noqa: E402
from starter.task3_circuits.angle_k_kickmix import kmx_path, word_register  # noqa: E402
from verifier.circuits import SELECTION_REGISTER  # noqa: E402
from verifier.score import load_inputs  # noqa: E402

SYSTEM = 'FeMoCo76o113e'
FACTORIZATION = (
    'S:/Agent/QSExplore/vqcc/data/starter_kit/baselines/'
    'FeMoCo76o113e_65_60_60_ep50000_seed0.npz'
)
TREE = 'log_depth'
BROT = 12
ROUNDING = 'nearest'


def encode_words() -> np.ndarray:
    params, _ = read_factorization(FACTORIZATION)
    inputs = load_inputs(SYSTEM, params)
    edges = np.asarray(TREES[TREE](inputs.num_orbitals), dtype=np.int64)
    return np.asarray(encode_inputs(inputs, edges, BROT, ROUNDING))


def build_one(table: list[int], batch: int) -> km.Circuit:
    builder = km.CircuitBuilder()
    # The library QROM needs a power-of-two table; the unused addresses above
    # the vector count load zero, and they never occur in the real state.
    bits = int(math.ceil(math.log2(len(table))))
    table = list(table) + [0] * ((1 << bits) - len(table))
    selection = builder.create_quantum_register(bits, name=SELECTION_REGISTER)
    words = [builder.create_quantum_register(BROT, name=word_register(j)) for j in range(batch)]
    target = km.array([q for reg in words for q in reg])
    builder.init_lookup(table=table, address=selection, target=target)
    return builder.finish_circuit()


def main() -> None:
    source, out = Path(sys.argv[1]), Path(sys.argv[2])
    batch = int(sys.argv[3]) if len(sys.argv) > 3 else 9
    words = encode_words()
    num_vectors, num_angles = words.shape
    count = math.ceil(num_angles / batch)
    print(f'words {words.shape}, J={batch}, {count} circuits', flush=True)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source / 'submission.npz', out / 'submission.npz')
    widths = []
    for k in range(count):
        lo, hi = k * batch, min((k + 1) * batch, num_angles)
        width = hi - lo
        table = []
        for r in range(num_vectors):
            value = 0
            for j in range(width):
                value |= int(words[r, lo + j]) << (BROT * j)
            table.append(value)
        # Every circuit must declare the same word registers, so a short last
        # batch keeps `batch` registers and leaves its extra columns at zero.
        circuit = build_one(table, batch)
        path = kmx_path(out, k)
        path.write_text(f'# ANGLE_{k}\n' + str(circuit).rstrip('\n') + '\n', encoding='utf-8')
        stats = circuit.operation_statistics()
        widths.append((k, circuit.num_qubits, int(stats.num_toffoli_like)))
        print(f'  angle_k_{k}: Q={circuit.num_qubits} CCX={int(stats.num_toffoli_like)} '
              f'words={width}', flush=True)
    summary = {
        'system': SYSTEM, 'batch_size': batch, 'brot': BROT, 'circuits': count,
        'angles_qubits': max(w[1] for w in widths),
        'angles_toffoli': sum(w[2] for w in widths),
        'per_circuit': widths,
    }
    (out / 'lookup_summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != 'per_circuit'}, indent=2))


if __name__ == '__main__':
    main()
