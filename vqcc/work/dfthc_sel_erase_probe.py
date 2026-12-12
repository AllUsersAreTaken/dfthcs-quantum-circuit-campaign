"""Compare flag-erase schedules on the real table: Toffolis, workspace, validity.

For each schedule it builds one ANGLE circuit (J=9, brot=12, 3976 rows) and runs
the verifier's own word recovery, which also checks the phase kickback and the
workspace cleanliness.

Usage: python dfthc_sel_erase_probe.py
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
from starter.task1_factorization.solution_io import read_factorization  # noqa: E402
from starter.task2_angles.encode import TREES, encode_inputs  # noqa: E402
from verifier.circuits import InvalidCircuits, recover_words_from_circuits  # noqa: E402
from verifier.score import load_inputs  # noqa: E402

params, _ = read_factorization(
    KIT / "baselines/FeMoCo76o113e_65_60_60_ep50000_seed0.npz"
)
inputs = load_inputs("FeMoCo76o113e", params)
edges = np.asarray(TREES["log_depth"](inputs.num_orbitals), dtype=np.int64)
words = encode_inputs(inputs, edges, 12, "nearest")
delta = batch_deltas(words.astype(np.int64), 9)[0]

print("mode      outer  workspace  qubits@J9  ccx  verifier check", flush=True)
for mode, outer in (("rebuild", 4), ("rebuild", 5), ("rebuild", 6), ("reset", 5)):
    circuit, stats = build_qrom(delta, 12, outer_bits=outer, erase_mode=mode)
    try:
        recovered, _, toffoli = recover_words_from_circuits(
            [circuit], num_vectors=3976, num_angles=9, shots_per_address=2, seed=5
        )
        verdict = "words OK" if np.array_equal(recovered, delta) else "words MISMATCH"
    except InvalidCircuits as exc:
        verdict = "REJECTED: %s" % exc
    print(
        "%-9s %5d %10d %10d %5d  %s"
        % (mode, outer, stats["width"], circuit.num_qubits, stats["ccx"], verdict),
        flush=True,
    )
