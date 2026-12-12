"""Score a factorization .npz on the verifier's continuous (Part 1) path.

Usage: python work/screen_fact.py FILE.npz [FILE2.npz ...]

This is the verifier's own evaluate_inputs with no angle words, so it measures
the factorization itself.  The 12-bit build adds about 2 mHa to error_2 on top
of it.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KIT = os.path.join(ROOT, "data", "starter_kit")
sys.path.insert(0, KIT)

from starter.task1_factorization.solution_io import read_factorization  # noqa: E402
from verifier.score import evaluate_inputs, load_inputs  # noqa: E402

for path in sys.argv[1:]:
    params, _ = read_factorization(path)
    inputs = load_inputs("FeMoCo76o113e", params)
    m = evaluate_inputs(inputs)
    rows = 76 + params["W"].shape[0] * params["W"].shape[1]
    ok = (m["error_1"] <= 0.020 and m["error_2"] <= 0.020
          and m["Lambda"] > 49.0 and m["E_gap"] > 3.914898)
    print("%-30s R=%3d rows=%5d e1=%7.4f e2=%7.4f mHa Lambda=%8.4f E_gap=%8.5f lam_eff=%8.4f %s"
          % (os.path.basename(path), params["W"].shape[0], rows, 1e3 * m["error_1"],
             1e3 * m["error_2"], m["Lambda"], m["E_gap"], m["lambda_eff"],
             "GATES PASS" if ok else "gates fail"), flush=True)
