"""Build + score + write the two-level dfthcsos ANGLE_k family.

Usage: python dfthc_sel_build.py OUTDIR [J] [MODE] [SIM]

MODE is "borrow" (flat tree with 3 borrowed word bits where they exist, block
tree elsewhere) or "outer<N>" (one uniform block tree, N high flag bits).

Encode (brot 12, nearest, log_depth) -> two-level segment-tree QROM family ->
simulate and score with the starter verifier -> write angle_k_*.kmx,
submission.npz and summary.json.  Prints stage timings and the measured peak
live workspace qubits.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
KIT = ROOT / "data/starter_kit"
sys.path.insert(0, str(KIT))
sys.path.insert(0, str(ROOT / "work"))

import numpy as np  # noqa: E402

T0 = time.time()


def stage(message: str) -> None:
    print("[%7.1fs] %s" % (time.time() - T0, message), flush=True)


stage("imports")
from dfthc_sel_oracle import SHAPES, build_family, peak_live  # noqa: E402
from starter.task1_factorization.solution_io import read_factorization  # noqa: E402
from starter.task2_angles.encode import TREES, encode_inputs  # noqa: E402
from verifier.circuits import circuit_costs  # noqa: E402
from verifier.reference import FACTORIZATION_KEYS  # noqa: E402
from verifier.score import KEEP_BITS, evaluate_circuits, load_inputs  # noqa: E402

out = ROOT / sys.argv[1]
batch = int(sys.argv[2]) if len(sys.argv) > 2 else 9
mode = sys.argv[3] if len(sys.argv) > 3 else "borrow"
simulate = not (len(sys.argv) > 4 and sys.argv[4] == "0")
brot = int(os.environ.get("DFTHC_BROT", "12"))
fact = pathlib.Path(os.environ.get(
    "DFTHC_FACT", str(KIT / "baselines/FeMoCo76o113e_65_60_60_ep50000_seed0.npz")
))

stage("load inputs")
params, _ = read_factorization(fact)
inputs = load_inputs("FeMoCo76o113e", params)
n = inputs.num_orbitals

stage("encode inputs (brot=%d)" % brot)
tree_edges = np.asarray(TREES["log_depth"](n), dtype=np.int64)
words = encode_inputs(inputs, tree_edges, brot, "nearest")
stage("encode done: words %s" % (words.shape,))

shapes = SHAPES if mode == "borrow" else ((int(mode.replace("outer", "")), 0),)
stage("build family (J=%d, mode=%s, shapes=%s)" % (batch, mode, list(shapes)))
circuits, stats = build_family(words.astype(np.int64), brot, batch, shapes)
stage(
    "family: %d circuits, CCX %s (%d total), %d qubits"
    % (
        len(circuits),
        stats["ccx_per_circuit"],
        stats["ccx"],
        max(c.num_qubits for c in circuits),
    )
)

stage("simulate")
if simulate:
    result = evaluate_circuits(inputs, circuits, tree_edges, KEEP_BITS)
    stage("simulate done: score=%.10g" % result["score"])
    if not np.array_equal(result["angle_words"], words):
        raise SystemExit("simulated words differ from the encoded words")
else:
    result = {
        "resources": {"qubits": 0, "toffoli": 0.0},
        "metrics": {},
        "score": float("inf"),
    }
    stage("simulate skipped")

stage("write kmx family")
out.mkdir(parents=True, exist_ok=True)
for stale in sorted(out.glob("angle_k_*.kmx")):
    stale.unlink()
for k, circuit in enumerate(circuits):
    (out / f"angle_k_{k}.kmx").write_text(
        f"# ANGLE_{k}\n" + str(circuit).rstrip("\n") + "\n", encoding="utf-8"
    )
np.savez(
    out / "submission.npz",
    tree_edges=tree_edges,
    angle_words=words,
    **{key: inputs.params[key] for key in FACTORIZATION_KEYS},
)

live = peak_live(out / "angle_k_0.kmx")
summary = {
    "system": "FeMoCo76o113e",
    "factorization": str(fact),
    "tree": "log_depth",
    "brot": brot,
    "batch_size": batch,
    "mode": mode,
    "shapes": [list(shape) for shape in stats["shapes"]],
    "rounding": "nearest",
    "num_vectors": int(words.shape[0]),
    "num_angles": int(words.shape[1]),
    "circuits": [f"angle_k_{k}.kmx" for k in range(len(circuits))],
    "costs": circuit_costs(circuits),
    "angles_ccx_per_circuit": stats["ccx_per_circuit"],
    "workspace_qubits": [c.num_qubits - 12 - 12 * batch for c in circuits],
    "qubits_per_circuit": stats["qubits"],
    "peak_live_workspace": live["peak_live"],
    "resources": result["resources"],
    "metrics": {
        k: (bool(v) if isinstance(v, (bool, np.bool_)) else float(v))
        for k, v in result["metrics"].items()
    },
    "score": float(result["score"]),
    "directory": str(out),
}
(out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

m, r = summary["metrics"], summary["resources"]
if not m:
    print(
        "BUILD (simulation skipped) qubits=%d ccx=%s peak_live=%d"
        % (
            max(c.num_qubits for c in circuits),
            stats["ccx_per_circuit"],
            live["peak_live"],
        ),
        flush=True,
    )
    raise SystemExit(0)
print(
    "BUILD score=%.10g T=%d Q=%d lambda_eff=%.8f e1=%.4f mHa e2=%.4f mHa "
    "Lambda=%.4f E_gap=%.4f angles_qubits=%d angles_temp=%d peak_live=%d ccx=%s"
    % (
        summary["score"],
        r["toffoli"],
        r["qubits"],
        m["lambda_eff"],
        1e3 * m["error_1"],
        1e3 * m["error_2"],
        m["Lambda"],
        m["E_gap"],
        r["angles_qubits"],
        r["angles_temporary_qubits"],
        live["peak_live"],
        stats["ccx_per_circuit"],
    ),
    flush=True,
)
