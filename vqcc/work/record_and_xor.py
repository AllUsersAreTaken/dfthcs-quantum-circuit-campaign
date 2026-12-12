"""Record the AND-XOR loader synthesis in work/dfthc_levers.json.

Rebuilds circuit 0 (J=6, h=3), simulates every address, prices the family,
checks the 128-qubit cap through the verifier's own cost path, and appends one
block.  The file is written byte-for-byte as json.dumps(indent=2) with CRLF, so
the existing entries and their formatting stay unchanged.
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(r"S:/Agent/QSExplore")
sys.path.insert(0, str(ROOT / "vqcc/work"))
sys.path.insert(0, str(ROOT / "verifier_snapshot"))

import kickmix as km  # noqa: E402
from mc_xor import (  # noqa: E402
    BROT, NPZ, RECORD_CCX_CIRCUIT, ROWS, batch_deltas, build_circuit, circuit_cost,
    plane_tables,
)
from dfthcsos.verify import QUBIT_CAP, angles_costs  # noqa: E402
from dfthcsos.scoreinfra.circuits import SELECTION_REGISTER, word_register  # noqa: E402

J, H = 6, 3
LEVERS = ROOT / "vqcc/work/dfthc_levers.json"


def render(data) -> str:
    return json.dumps(data, indent=2).replace("\n", "\r\n")


def main() -> None:
    with LEVERS.open(encoding="utf-8", newline="") as handle:
        raw = handle.read()
    data = json.loads(raw)
    if render(data) != raw:
        raise SystemExit("refusing to rewrite: json round-trip is not byte identical")

    words = np.load(NPZ)["angle_words"].astype(np.int64)
    deltas = batch_deltas(words, J)
    lo = list(range(H))
    hi = [b for b in range(12) if b not in lo]

    per_circuit = [circuit_cost(plane_tables(d, lo, hi)) for d in deltas]
    total = sum(c["ccx"] for c in per_circuit)
    anc = max(c["ancilla"] for c in per_circuit)

    circuit, stats = build_circuit(deltas[0], lo)
    sim = km.Simulator(batch_size=ROWS, debug_print=False, seed=1234, counting_operations=True)
    sim.use_same_registers_as(circuit)
    layout = circuit.register_data
    addresses = np.arange(ROWS, dtype=np.int64)
    sim.write_across_shots(
        layout[SELECTION_REGISTER],
        ((addresses[None, :] >> np.arange(12)[:, None]) & 1).astype(bool),
    )
    sim.do(circuit)
    got = np.stack(
        [(np.int64(1) << np.arange(BROT)) @ sim.read_across_shots(layout[word_register(k)])
         .astype(np.int64) for k in range(J)], axis=1).reshape(ROWS, J)
    wrong = int((got != np.asarray(deltas[0], dtype=np.int64)).sum())

    costs = angles_costs((circuit,), 2 * stats["ccx"])
    over_cap = int(costs["qubits"]) > QUBIT_CAP
    T = 4137 + 2 * total
    Q = 742
    score = 48.98740625056867 * T * Q

    print("circuit 0: ccx %d, qubits %d, wrong cells %d / %d"
          % (stats["ccx"], circuit.num_qubits, wrong, ROWS * J))
    print("family: %d circuits, %d CCX per pass, tree %d/circuit, qubits %d over cap %d: %s"
          % (len(deltas), total, RECORD_CCX_CIRCUIT, costs["qubits"], QUBIT_CAP, over_cap))
    if wrong:
        raise SystemExit("simulation disagrees with the table")

    data["and_xor_loader_synthesis"] = {
        "what": "AND-XOR (multiplicative complexity) synthesiser for our 3,976-row angle table",
        "tool": "vqcc/work/mc_xor.py",
        "method": (
            "split the 12 address bits into low L (3 bits) and high H (9 bits) and expand "
            "f(a) = sum_t m_t(L) g_t(H): at most 2^3 = 8 ANDs per bit-plane by construction, "
            "one init_and per non-free term, free CX fanout into the word bit, free del_and; "
            "the H-monomials are materialised once per circuit and shared by all planes"
        ),
        "built_and_simulated": {
            "batch_J": J, "low_bits_h": H, "circuit": 0,
            "ccx": stats["ccx"], "num_qubits": int(circuit.num_qubits),
            "words_wrong": wrong, "words_checked": ROWS * J,
            "simulator": "kickmix, 3976 addresses, seed 1234",
        },
        "tree_reference": {
            "ccx_per_circuit": RECORD_CCX_CIRCUIT, "batch_J": 6,
            "ratio_mc_over_tree": round(stats["ccx"] / RECORD_CCX_CIRCUIT, 4),
        },
        "family_J6_h3": {
            "circuits": len(deltas), "ccx_per_pass": total,
            "mean_per_circuit": round(total / len(deltas), 1),
            "max_per_circuit": max(c["ccx"] for c in per_circuit),
            "monomial_ancillas_max": anc,
        },
        "projected_if_legal": {
            "T": T, "Q": Q, "score": round(score, 1),
            "vs_record_3170656865": round(3170656865.194494 / score, 3),
        },
        "blocker": (
            "the construction must keep its monomial dictionary live: %d ancillas, %d qubits "
            "against QUBIT_CAP %d, so score_from_metrics returns inf and no PASS exists"
            % (anc, costs["qubits"], QUBIT_CAP)
        ),
        "no_shape_fits_cap": (
            "sweep J 4-6 and h 4-7: the smallest ancilla count of the family is 117 (h=6), "
            "177 qubits at J=4; inside the cap h must be >= 6, where the best shape "
            "(J=4, h=6) costs 2932 CCX per circuit, worse than the tree's 2826"
        ),
        "verdict": "unusable under the 128-qubit cap; no record claim, standing record unchanged",
    }
    sub = data["levers_measured_shut"]["sub_1_toffoli_per_row"]
    sub["refuted_as_general_bound"] = (
        "the AND-XOR column form loads 3,976 rows in %d CCX (0.233 per row) and its words are "
        "verified by simulation, so 'at least one Toffoli per row' holds for the tree family "
        "only; it stays closed for the score because the same construction needs %d qubits"
        % (stats["ccx"], costs["qubits"])
    )
    data["loader_lever_status"] = (
        "SHUT for the score under the 128-qubit cap; the 1-Toffoli-per-row bound is a tree "
        "bound only (see and_xor_loader_synthesis: 0.233 per row at 592 qubits)"
    )
    LEVERS.write_text(render(data), encoding="utf-8", newline="")
    print("recorded and_xor_loader_synthesis")


if __name__ == "__main__":
    main()
