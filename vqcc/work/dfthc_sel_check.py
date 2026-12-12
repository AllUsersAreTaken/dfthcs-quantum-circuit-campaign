"""Independent post-synthesis error_2 check for the new build.

Recovers the words of a build directory with a fresh simulator seed (not the
submission-hash seed the verifier uses), recomputes the DF-THC metrics on the
same Hamiltonian with the same ``evaluate_inputs`` path that produced
18.6396 mHa on work/dfthc_b0, and compares the recovered words with the
baseline's stored words.

Usage: python dfthc_sel_check.py NEW_DIR [BASELINE_DIR] [SEED]
"""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
KIT = ROOT / "data/starter_kit"
sys.path.insert(0, str(KIT))

import numpy as np  # noqa: E402

from starter.task1_factorization.solution_io import read_factorization  # noqa: E402
from verifier.circuits import load_circuits, recover_words_from_circuits  # noqa: E402
from verifier.score import evaluate_inputs, load_inputs  # noqa: E402

new_dir = ROOT / sys.argv[1]
base_dir = ROOT / (sys.argv[2] if len(sys.argv) > 2 else "work/dfthc_b0")
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 20261211

params, _ = read_factorization(new_dir / "submission.npz")
inputs = load_inputs("FeMoCo76o113e", params)
tree_edges = np.asarray(np.load(new_dir / "submission.npz")["tree_edges"])
family = load_circuits(new_dir)
rank_r, bases_b, _ = inputs.w.shape
num_vectors = inputs.num_orbitals + rank_r * bases_b
words, layout, toffoli = recover_words_from_circuits(
    family,
    num_vectors=num_vectors,
    num_angles=inputs.num_orbitals - 1,
    shots_per_address=64,
    seed=seed,
)
metrics = evaluate_inputs(inputs, words, tree_edges, layout.brot)
base = np.load(base_dir / "submission.npz")["angle_words"]
print("seed", seed, "circuits", len(family), "J", layout.batch_size, "brot", layout.brot)
print("recovered words equal the baseline's:", bool(np.array_equal(words, base)))
print("toffoli per pass (this seed) = %.1f" % (toffoli / 2))
print(
    "error_1 = %.6f mHa  error_2 = %.6f mHa  Lambda = %.6f  E_gap = %.6f  "
    "lambda_eff = %.10f"
    % (
        1e3 * metrics["error_1"],
        1e3 * metrics["error_2"],
        metrics["Lambda"],
        metrics["E_gap"],
        metrics["lambda_eff"],
    )
)
print("baseline error_2 = 18.639570630974017 mHa")
