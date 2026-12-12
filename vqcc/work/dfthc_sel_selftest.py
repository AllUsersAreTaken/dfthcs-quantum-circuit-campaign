"""Self-test of the two-level QROM against the verifier's own word recovery.

Usage: python dfthc_sel_selftest.py
"""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
KIT = ROOT / "data/starter_kit"
sys.path.insert(0, str(KIT))
sys.path.insert(0, str(ROOT / "work"))

import numpy as np  # noqa: E402

from dfthc_sel_oracle import batch_deltas, build_qrom  # noqa: E402
from verifier.circuits import recover_words_from_circuits  # noqa: E402

rng = np.random.default_rng(7)
failures = []
for rows, brot, batch, outer_bits, borrowed in (
    (37, 4, 2, 3, 0),
    (1000, 5, 3, 4, 0),
    (3976, 12, 2, 5, 0),
    (3976, 12, 2, 4, 0),
    (1000, 5, 3, 0, 3),  # flat tree, three deepest levels borrowed
):
    table = rng.integers(0, 1 << brot, size=(rows, batch), dtype=np.int64)
    table[rows // 2 :] = 0  # zero padding rows, like a sparse table
    delta = batch_deltas(table, batch)[0]
    # The last word is all zero, so its bits are free ancillas for every node.
    table[:, -1] = 0
    delta[:, -1] = 0
    pool = [(batch - 1, b) for b in range(brot)] if borrowed else ()
    circuit, stats = build_qrom(
        delta, brot, outer_bits=outer_bits, pool=pool, n_borrow=borrowed
    )
    recovered, layout, toffoli = recover_words_from_circuits(
        [circuit], num_vectors=rows, num_angles=batch, shots_per_address=4, seed=11
    )
    ok = np.array_equal(recovered, delta)
    width = circuit.num_qubits - (rows - 1).bit_length() - batch * brot
    print(
        f"rows={rows} brot={brot} J={batch} outer={outer_bits} borrow={borrowed}: "
        f"words {'OK' if ok else 'MISMATCH'} ccx={stats['ccx']} toffoli={toffoli:.1f} "
        f"qubits={circuit.num_qubits} workspace={width}",
        flush=True,
    )
    if not ok:
        bad = np.argwhere(recovered != delta)[:5]
        print("  first mismatches (address, word):", bad.tolist(), flush=True)
        failures.append(rows)

print("SELFTEST", "FAIL" if failures else "PASS", flush=True)
raise SystemExit(1 if failures else 0)
