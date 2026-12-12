"""Build a page-constant two-level ANGLE family: 10 low address bits only.

The 3,976-vector table is split into four pages of 1,024 rows. Circuit `k`
loads page `PAGE` with a 10-bit selection register, so the ANGLE width is
10 + 12*J + ladder instead of 12 + 12*J + ladder. This is the shape that would
fit 128 qubits; the run below tells the verifier's own verdict on it.

Usage:
    python dfthc_page.py SOURCE_DIR OUT_DIR PAGE [J]
"""

from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, '.')

import dfthc_lookup as dl  # noqa: E402
import kickmix as km  # noqa: E402
from verifier.circuits import SELECTION_REGISTER  # noqa: E402
from starter.task3_circuits.angle_k_kickmix import kmx_path, word_register  # noqa: E402

PAGE_BITS = 10  # rows per page


def build_one(table: list[int], batch: int) -> km.Circuit:
    builder = km.CircuitBuilder()
    table = list(table) + [0] * ((1 << PAGE_BITS) - len(table))
    selection = builder.create_quantum_register(PAGE_BITS, name=SELECTION_REGISTER)
    words = [builder.create_quantum_register(dl.BROT, name=word_register(j)) for j in range(batch)]
    target = km.array([q for reg in words for q in reg])
    builder.init_lookup(table=table, address=selection, target=target)
    return builder.finish_circuit()


def main() -> None:
    source, out, page = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    batch = int(sys.argv[4]) if len(sys.argv) > 4 else 9
    words = dl.encode_words()
    num_vectors, num_angles = words.shape
    lo_row = page * (1 << PAGE_BITS)
    hi_row = min(lo_row + (1 << PAGE_BITS), num_vectors)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source / 'submission.npz', out / 'submission.npz')
    per = []
    for k in range(math.ceil(num_angles / batch)):
        lo, hi = k * batch, min((k + 1) * batch, num_angles)
        table = []
        for r in range(lo_row, hi_row):
            value = 0
            for j in range(hi - lo):
                value |= int(words[r, lo + j]) << (dl.BROT * j)
            table.append(value)
        circuit = build_one(table, batch)
        kmx_path(out, k).write_text(f'# ANGLE_{k}\n' + str(circuit).rstrip('\n') + '\n',
                                    encoding='utf-8')
        stats = circuit.operation_statistics()
        per.append((k, circuit.num_qubits, int(stats.num_toffoli_like)))
    summary = {'page': page, 'rows': [lo_row, hi_row], 'batch_size': batch,
               'circuits': len(per), 'angles_qubits': max(p[1] for p in per),
               'angles_toffoli': sum(p[2] for p in per), 'per_circuit': per}
    (out / 'page_summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != 'per_circuit'}, indent=2))


if __name__ == '__main__':
    main()
