"""AND-XOR synthesiser for the ANGLE_k loader, plus a circuit builder.

One circuit must map |a>|z> -> |a>|z XOR delta[a]> for 3,976 addresses, i.e.
compute ``12 * J`` Boolean functions of the 12 address bits into the word
registers (one per word bit), with the workspace back in |0> and no phase.

Method.  Split the address into a low part L (h bits) and a high part H
(12-h bits).  Expanding over the monomials of L gives the exact identity

    f(a) = sum_{t subset L} m_t(L) * g_t(H),
    g_t(H) = sum_{s subset H} M[s][t] m_s(H),

where M is the ANF coefficient matrix of f in the monomial basis.  There are
at most 2^h terms per bit-plane, whatever the table, and each term is one AND
gadget: ``init_and(g_t, m_t)``, XORed into the word bit by a free ``CX`` and
released by the free ``del_and``.  So a circuit costs

    (monomials of H materialised, shared by all planes) + (one AND per term)

and the per-plane AND count is bounded by 2^h by construction, not by the
data.  The g_t factors are XORs of H-monomials, built by free CX.

The monomials with |L| = h are cheap (2^h - 1 - h ANDs); H-monomials are only
built where a plane needs them, plus their ancestors.

Usage:
    python mc_xor.py plan           # sweep J and h
    python mc_xor.py build J h OUT  # build circuit 0, simulate, check the words
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(r"S:/Agent/QSExplore")
KIT = ROOT / "vqcc/data/starter_kit"
sys.path.insert(0, str(KIT))

import kickmix as km  # noqa: E402
from verifier.circuits import SELECTION_REGISTER, word_register  # noqa: E402

NB = 12
BROT = 12
ROWS = 3976
NPZ = str(ROOT / "vqcc/work/dfthc_sel9_floor/submission.npz")
RECORD_CCX_CIRCUIT = 2826  # tree, J=6 family (13 circuits), CCX per circuit


# ---------------------------------------------------------------- decomposition
def mobius_bits(bit: np.ndarray) -> np.ndarray:
    f = np.zeros(1 << NB, dtype=np.uint8)
    f[: len(bit)] = bit
    f = f.reshape([2] * NB)
    for ax in range(NB):
        f = np.moveaxis(f, ax, 0)
        f[1] ^= f[0]
        f = np.moveaxis(f, 0, ax)
    return f.reshape(-1)


def decompose(anf: np.ndarray, lo_bits: list[int], hi_bits: list[int]):
    """Terms ``(hi monomials of g_t, lo monomial m_t)`` for one bit-plane."""
    nh, nl = len(hi_bits), len(lo_bits)
    row_mono = [sum(1 << b for k, b in enumerate(hi_bits) if (s >> k) & 1) for s in range(1 << nh)]
    col_mono = [sum(1 << b for k, b in enumerate(lo_bits) if (t >> k) & 1) for t in range(1 << nl)]
    terms = []
    check = np.zeros(1 << NB, dtype=np.uint8)
    for t, cm in enumerate(col_mono):
        support = [row_mono[s] for s in range(1 << nh) if anf[row_mono[s] | cm]]
        if not support:
            continue
        terms.append((support, col_mono[t]))
        for sm in support:
            check[sm | cm] ^= 1
    if not np.array_equal(check, anf):
        raise AssertionError("column decomposition does not reproduce the ANF")
    return terms


def plane_tables(delta: np.ndarray, lo_bits: list[int], hi_bits: list[int]):
    out = []
    for j in range(delta.shape[1]):
        for b in range(BROT):
            bit = ((delta[:, j] >> b) & 1).astype(np.uint8)
            if not bit.any():
                continue
            out.append(
                dict(word=j, bit=b,
                     terms=decompose(mobius_bits(bit), lo_bits, hi_bits))
            )
    return out


def closure(masks) -> list[int]:
    """Every monomial needed, with ancestors, in increasing degree order."""
    need = set()
    for m in masks:
        while m and m not in need:
            need.add(m)
            m &= m - 1
    return sorted(need, key=lambda m: (bin(m).count("1"), m))


def circuit_cost(planes) -> dict:
    hi_masks = [m for p in planes for sup, _ in p["terms"] for m in sup]
    lo_masks = [t for p in planes for _, t in p["terms"]]
    hi_mon = [m for m in closure([m for m in set(hi_masks) if bin(m).count("1") >= 2])
              if bin(m).count("1") >= 2]
    lo_mon = [m for m in closure([m for m in set(lo_masks) if bin(m).count("1") >= 2])
              if bin(m).count("1") >= 2]
    terms = sum(len(p["terms"]) for p in planes)
    # a term is free (CX) when one side is a single monomial or the constant 1
    free = sum(
        1 for p in planes for sup, t in p["terms"]
        if len([m for m in sup if m]) <= 1 or t == 0
    )
    ands = terms - free
    cx = 0
    for p in planes:
        for sup, t in p["terms"]:
            cx += len(sup) + (1 if t else 0)
    return dict(planes=len(planes), terms=terms, ands=ands, free=free,
                monomials=len(hi_mon) + len(lo_mon), ccx=len(hi_mon) + len(lo_mon) + ands,
                ancilla=len(hi_mon) + len(lo_mon) + 3, cx=2 * cx)


# ---------------------------------------------------------------------- builder
def build_circuit(delta: np.ndarray, lo_bits: list[int]):
    dm = np.asarray(delta, dtype=np.int64)
    rows, j_words = dm.shape
    nbits = (rows - 1).bit_length()
    hi_bits = [b for b in range(nbits) if b not in lo_bits]

    builder = km.CircuitBuilder()
    selection = builder.create_quantum_register(nbits, SELECTION_REGISTER)
    words = [builder.create_quantum_register(BROT, word_register(j)) for j in range(j_words)]

    planes = plane_tables(dm, lo_bits, hi_bits)
    hi_masks = [m for p in planes for sup, _ in p["terms"] for m in sup]
    lo_masks = [t for p in planes for _, t in p["terms"]]
    hi_mon = closure([m for m in set(hi_masks) if bin(m).count("1") >= 2])
    lo_mon = closure([m for m in set(lo_masks) if bin(m).count("1") >= 2])

    def source(mask: int):
        """The live qubit that holds monomial `mask` (degree >= 1)."""
        if mask == 0:
            raise AssertionError("the constant monomial has no qubit")
        if mask in mono_q:
            return mono_q[mask]
        return selection[mask.bit_length() - 1]

    mono_q: dict[int, object] = {}
    ccx = 0
    for m in sorted([x for x in set(hi_mon) | set(lo_mon) if bin(x).count("1") >= 2],
                    key=lambda x: (bin(x).count("1"), x)):
        parent_mask = m & (m - 1)
        new_bit = [b for b in range(nbits) if (m >> b) & 1 and not (parent_mask >> b) & 1][0]
        target = builder.alloc_qubits(1)[0]
        builder.init_and(source(parent_mask), selection[new_bit], target)
        mono_q[m] = target
        ccx += 1

    p_anc, and_anc = builder.alloc_qubits(2)

    def load(masks: list[int], target) -> None:
        if 0 in masks:
            builder.x(target)
        for m in masks:
            if m:
                builder.cx(source(m), target)

    def unload(masks: list[int], target) -> None:
        for m in reversed(masks):
            if m:
                builder.cx(source(m), target)
        if 0 in masks:
            builder.x(target)

    stats = dict(terms=0, ands=0, free=0)
    for plane in planes:
        out = words[plane["word"]][plane["bit"]]
        for support, t_mono in plane["terms"]:
            stats["terms"] += 1
            live = [m for m in support if m]
            if not live:  # column is the constant 1
                builder.x(out) if not t_mono else builder.cx(source(t_mono), out)
                stats["free"] += 1
                continue
            if t_mono == 0:  # term is g_t itself
                if len(live) == 1 and 0 not in support:
                    builder.cx(source(live[0]), out)
                else:
                    load(support, p_anc)
                    builder.cx(p_anc, out)
                    unload(support, p_anc)
                stats["free"] += 1
                continue
            if len(live) == 1 and 0 not in support:
                p_src = source(live[0])
            else:
                load(support, p_anc)
                p_src = p_anc
            builder.init_and(p_src, source(t_mono), and_anc)
            builder.cx(and_anc, out)
            builder.del_and(p_src, source(t_mono), and_anc)
            ccx += 1
            stats["ands"] += 1
            if p_src is p_anc:
                unload(support, p_anc)

    for m in sorted(mono_q, key=lambda x: -bin(x).count("1")):
        parent_mask = m & (m - 1)
        new_bit = [b for b in range(nbits) if (m >> b) & 1 and not (parent_mask >> b) & 1][0]
        builder.del_and(source(parent_mask), selection[new_bit], mono_q[m])
    builder.free([p_anc, and_anc])
    return builder.finish_circuit(), dict(
        ccx=ccx, monomials=len(mono_q), planes=len(planes), **stats
    )


# --------------------------------------------------------------------- batching
def batch_deltas(words: np.ndarray, batch: int) -> np.ndarray:
    a, na = words.shape
    k = -(-na // batch)
    pad = np.zeros((a, k * batch), dtype=np.int64)
    pad[:, :na] = words
    batches = pad.reshape(a, k, batch).transpose(1, 0, 2)
    d = batches.copy()
    d[1:] ^= batches[:-1]
    return d


def plan() -> None:
    words = np.load(NPZ)["angle_words"].astype(np.int64)
    print("rows %d  angles %d  brot %d" % (words.shape[0], words.shape[1], BROT))
    base_score, base_T, base_Q = 3170656865.194494, 87229, 742
    for j in (4, 5, 6):
        deltas = batch_deltas(words, j)
        for h in (4, 5, 6, 7):
            lo = list(range(h))
            hi = [b for b in range(12) if b not in lo]
            total = anc = cx = planes_total = 0
            per = []
            for delta in deltas:
                c = circuit_cost(plane_tables(delta, lo, hi))
                per.append(c["ccx"])
                total += c["ccx"]
                anc = max(anc, c["ancilla"])
                cx += c["cx"]
                planes_total += c["planes"]
            qubits = 12 + 12 * j + anc
            T = 4137 + 2 * total
            score = base_score * (T / base_T) * (base_Q / base_Q)
            print(
                "  J %d h %d | %2d ckts %3d planes | CCX %6d (mean %5.0f max %5d) vs %d"
                " | anc %4d qub %3d %s | T %6d score %.4g (%.3fx) CX %d"
                % (j, h, len(deltas), planes_total, total, total / len(deltas), max(per),
                   RECORD_CCX_CIRCUIT, anc, qubits, "OK " if qubits <= 128 else "CAP",
                   T, score, score / base_score, cx)
            )


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] == "plan":
        plan()
        return
    if sys.argv[1] == "build":
        j, h = int(sys.argv[2]), int(sys.argv[3])
        out = ROOT / "vqcc/work" / sys.argv[4]
        words = np.load(NPZ)["angle_words"].astype(np.int64)
        delta = batch_deltas(words, j)[0]
        t0 = time.time()
        circuit, stats = build_circuit(delta, list(range(h)))
        print("built circuit 0 in %.1fs: %s" % (time.time() - t0, json.dumps(stats)))
        print("num_qubits %d  toffoli-like %d  instructions %d"
              % (circuit.num_qubits, circuit.operation_statistics().num_toffoli_like, len(circuit)))
        out.mkdir(parents=True, exist_ok=True)
        (out / "angle_k_0.kmx").write_text(
            "# ANGLE_0\n" + str(circuit).rstrip("\n") + "\n", encoding="utf-8")
        sim = km.Simulator(batch_size=ROWS, debug_print=False, seed=1234, counting_operations=True)
        sim.use_same_registers_as(circuit)
        layout = circuit.register_data
        sel = layout[SELECTION_REGISTER]
        addresses = np.arange(ROWS, dtype=np.int64)
        sim.write_across_shots(
            sel, ((addresses[None, :] >> np.arange(len(sel))[:, None]) & 1).astype(bool))
        sim.do(circuit)
        got = np.stack(
            [(np.int64(1) << np.arange(BROT)) @ sim.read_across_shots(layout[word_register(k)])
             .astype(np.int64) for k in range(j)], axis=1).reshape(ROWS, j)
        want = np.asarray(delta, dtype=np.int64)
        bad = int((got != want).sum())
        print("words: %d / %d cells wrong" % (bad, want.size))
        if bad:
            raise SystemExit(1)
        print("Toffoli per address (one pass): %.1f"
              % (sim.operation_statistics().num_toffoli_like / ROWS))
        return
    raise SystemExit("usage: mc_xor.py [plan | build J h OUT]")


if __name__ == "__main__":
    main()
