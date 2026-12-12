"""Segment-tree ANGLE_k QROM, with borrowed word-register ancillas.

Same logical map as the flat reference tree
(``dfthcsos/example_submission/angle_k_reference_circuit.py``):
``|a>|z> -> |a>|z XOR delta[a]>`` for ``a`` in ``0 .. A-1``.

Shapes:

* ``outer_bits = 0``: the flat reference tree (the top address bit is the free
  root, one ancilla per remaining level, ``ceil(log2 A) - 1`` in total).
* ``outer_bits = b``: ``2**b`` blocks of ``2**(n-b)`` leaves.  One AND ladder
  over the block's high bits builds a group flag, its intermediates are
  released with the free ``del_and`` before the block subtree runs, and they are
  rebuilt afterwards so the flag's ``del_and`` keeps live controls.

Borrowed ancillas (``n_borrow = m``): the ``m`` deepest tree levels take their
ancilla from a *word register* bit instead of a fresh qubit.  A bit qualifies at
a node ``[lo, hi)`` when

* it is zero for **every** vector in the previous batch (so the ``R`` inside
  ``init_and`` destroys nothing), and
* the delta table is zero in that bit on ``[lo, hi)`` (so no CX targets it while
  it is live and its value is already the value the word must keep).

It is then reset by the free ``del_and`` exactly like a normal ancilla, so the
word register ends correct.  Bits are chosen per node, deepest levels first, and
distinct along a path.
"""

from __future__ import annotations

import pathlib
import sys

import kickmix as km
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
KIT = ROOT / "data/starter_kit"
if str(KIT) not in sys.path:
    sys.path.insert(0, str(KIT))

from verifier.circuits import SELECTION_REGISTER, word_register  # noqa: E402


class BorrowUnavailable(RuntimeError):
    """No word bit can serve as an ancilla for some node of this tree."""


def batch_deltas(angle_words, batch_size: int) -> np.ndarray:
    """``(K, A, J)`` tables: ``delta[0] = batch[0]``, ``delta[k] = batch[k] ^ batch[k-1]``."""
    words = np.asarray(angle_words)
    if words.ndim != 2 or not np.issubdtype(words.dtype, np.integer):
        raise ValueError("angle_words must be a 2-D integer array")
    num_vectors, num_angles = words.shape
    num_batches = max(1, -(-num_angles // batch_size))
    padded = np.zeros((num_vectors, num_batches * batch_size), dtype=np.int64)
    padded[:, :num_angles] = words
    batches = padded.reshape(num_vectors, num_batches, batch_size).transpose(1, 0, 2)
    deltas = batches.copy()
    deltas[1:] ^= batches[:-1]
    return deltas


def batch_bits(angle_words, batch_size: int) -> np.ndarray:
    """``(K, A, J, brot)`` bits of every batch, zero padded past the last angle."""
    words = np.asarray(angle_words, dtype=np.int64)
    num_vectors, num_angles = words.shape
    brot = int(max(1, int(words.max()).bit_length()))
    num_batches = max(1, -(-num_angles // batch_size))
    padded = np.zeros((num_vectors, num_batches * batch_size), dtype=np.int64)
    padded[:, :num_angles] = words
    batches = padded.reshape(num_vectors, num_batches, batch_size).transpose(1, 0, 2)
    shifts = np.arange(brot)
    return ((batches[:, :, :, None] >> shifts[None, None, None, :]) & 1).astype(bool)


def zero_bits(angle_words, batch_size: int, k: int) -> list[tuple[int, int]]:
    """``(word, bit)`` pairs that are zero for every vector of batch ``k``.

    ``k = -1`` gives every pair (the batch before the first one is all zero).
    """
    width = np.asarray(angle_words, dtype=np.int64).shape[1]
    # widest word bit present; capped at 12 so a brot-12 table keeps the pool it
    # always had, and a coarser table never offers a bit outside its registers
    bwidth = min(12, max(1, int(np.asarray(angle_words, dtype=np.int64).max()).bit_length()))
    if k < 0:
        return [(j, b) for j in range(batch_size) for b in range(bwidth)]
    bits = batch_bits(angle_words, batch_size)[k]
    zero = ~np.any(bits, axis=0)
    return [
        (j, b)
        for j in range(zero.shape[0])
        for b in range(zero.shape[1])
        if bool(zero[j, b])
    ]


def clean_word_bits(angle_words, batch_size: int, k: int) -> list[tuple[int, int]]:
    """``(word, bit)`` pairs that are zero in batch ``k-1`` and batch ``k`` everywhere."""
    previous = set(zero_bits(angle_words, batch_size, k - 1))
    return [pair for pair in zero_bits(angle_words, batch_size, k) if pair in previous]


def build_qrom(delta, brot: int, outer_bits: int = 5, pool=(), n_borrow: int = 0):
    """One XOR oracle; returns (circuit, stats).

    ``pool`` is the sequence of ``(word, bit)`` pairs that may lend an ancilla;
    ``n_borrow`` is how many of the deepest tree levels must borrow.
    """
    delta = np.asarray(delta, dtype=np.int64)
    if delta.ndim != 2 or delta.shape[0] < 2:
        raise ValueError("delta must have shape (A, J) with A >= 2")
    if np.any(delta < 0) or np.any(delta >= np.int64(1) << brot):
        raise ValueError(f"words must lie in [0, 2**{brot})")
    rows, batch = delta.shape
    nbits = (rows - 1).bit_length()
    pool = list(pool)
    if len(set(pool)) != len(pool):
        raise ValueError("pool entries must be distinct")
    if any(not (0 <= j < batch and 0 <= b < brot) for j, b in pool):
        raise ValueError("pool entry outside the word registers")

    builder = km.CircuitBuilder()
    selection = builder.create_quantum_register(nbits, SELECTION_REGISTER)
    words = [
        builder.create_quantum_register(brot, word_register(j)) for j in range(batch)
    ]
    # bad[(j, b)][r] is the delta bit that leaf r must load into that word bit.
    bad = {(j, b): ((delta[:, j] >> b) & 1).astype(bool) for j, b in pool}
    # Fewest blocked leaves first: keep the sparse bits for the nodes that need them.
    order = sorted(pool, key=lambda key: int(bad[key].sum()))

    ccx = 0
    if outer_bits == 0:
        inner_bits = nbits - 1
        if not 0 <= n_borrow <= inner_bits:
            raise ValueError("too many borrowed levels for the flat tree")
        own_depth = inner_bits - n_borrow
        flat_work = builder.alloc_qubits(own_depth) if own_depth else []
        own = [flat_work[i] for i in range(own_depth)]
        flag = None
        partials = []
        groups = 1
    else:
        if not 3 <= outer_bits <= nbits - 1:
            raise ValueError("outer_bits must be 0 or 3 .. nbits - 1")
        inner_bits = nbits - outer_bits
        groups = 1 << outer_bits
        span = 1 << inner_bits
        if not 0 <= n_borrow <= inner_bits:
            raise ValueError("too many borrowed levels for the block tree")
        own_depth = inner_bits - n_borrow
        ladder_qubits = outer_bits - 2
        width = 1 + max(own_depth, ladder_qubits)
        work = builder.alloc_qubits(width)
        flag = work[0]
        own = [work[i] for i in range(1, 1 + own_depth)]
        partials = [work[i] for i in range(1, 1 + ladder_qubits)]

    def pick(lo: int, hi: int, used: frozenset):
        top = min(hi, rows)
        for key in order:
            if key in used:
                continue
            if not bad[key][lo:top].any():
                return key
        raise BorrowUnavailable(
            "no free word bit for the node [%d, %d)" % (lo, hi)
        )

    def load(row: int, control) -> None:
        for j in range(batch):
            value = int(delta[row, j])
            for bit in range(brot):
                if (value >> bit) & 1:
                    builder.cx(control, words[j][bit])

    def node(control, level: int, lo: int, hi: int, used: frozenset) -> None:
        # `control` is ON exactly when the address lies in [lo, hi).
        nonlocal ccx
        if lo >= rows:
            return
        if hi <= rows and (hi - lo == 1 or bool(np.all(delta[lo:hi] == delta[lo]))):
            load(lo, control)
            return
        mid = (lo + hi) // 2
        if rows <= mid:
            node(control, level + 1, lo, mid, used)
            return
        bit = selection[inner_bits - level]
        if level <= own_depth:
            ancilla = own[level - 1]
            child_used = used
        else:
            key = pick(lo, hi, used)
            ancilla = words[key[0]][key[1]]
            child_used = used | {key}
        builder.x(bit)
        builder.init_and(control, bit, ancilla)  # ancilla = control AND NOT bit
        builder.x(bit)
        ccx += 1
        node(ancilla, level + 1, lo, mid, child_used)
        builder.cx(control, ancilla)  # ancilla = control AND bit
        node(ancilla, level + 1, mid, hi, child_used)
        builder.del_and(control, bit, ancilla)  # free: HMR + CZ phase fixup

    def ladder(literals, targets) -> list:
        """AND ladder over `literals` into `targets`; returns the (c1, c2, x, q) gates."""
        nonlocal ccx
        if len(literals) != len(targets) + 1:
            raise ValueError("a ladder of n targets needs n + 1 literals")
        gates = []
        previous = None
        for index, target in enumerate(targets):
            if index == 0:
                (c1, v1), (c2, v2) = literals[0], literals[1]
            else:
                (c1, v1), (c2, v2) = (previous, 1), literals[index + 1]
            negated = [q for q, value in ((c1, v1), (c2, v2)) if not value]
            for q in negated:
                builder.x(q)
            builder.init_and(c1, c2, target)
            for q in negated:
                builder.x(q)
            gates.append((c1, c2, negated, target))
            previous = target
        ccx += len(gates)
        return gates

    def erase(gates) -> None:
        """del_and the gates in reverse order (free); their controls are live."""
        for c1, c2, negated, target in reversed(gates):
            for q in negated:
                builder.x(q)
            builder.del_and(c1, c2, target)
            for q in negated:
                builder.x(q)

    root_used: frozenset = frozenset()
    if outer_bits == 0:
        root = selection[nbits - 1]
        half = 1 << (nbits - 1)
        builder.x(root)  # root ON for the lower half
        node(root, 1, 0, half, root_used)
        builder.x(root)  # root ON for the upper half
        node(root, 1, half, 2 * half, root_used)
    else:
        for g in range(groups):
            start = g * span
            if start >= rows:
                break
            literals = [
                (selection[inner_bits + k], (g >> k) & 1)
                for k in reversed(range(outer_bits))
            ]
            gates = ladder(literals, partials + [flag])
            erase(gates[:-1])  # early release: only the flag is needed from here
            node(flag, 1, start, start + span, root_used)
            rebuilt = ladder(literals[:-1], partials)  # so the flag can be erased
            erase([gates[-1]])  # the flag, against its true controls
            erase(rebuilt)  # then the intermediates, in reverse

    width = own_depth + (1 if outer_bits else 0)
    return builder.finish_circuit(), {
        "ccx": ccx,
        "width": width,
        "borrowed": n_borrow,
        "groups": groups,
    }


# Cheapest legal shape first: (outer_bits, borrowed levels).  Every entry needs
# `12 + 108 + 8` qubits when the block tree's flag is counted.
SHAPES = ((0, 3), (3, 2), (4, 1), (5, 0))


def build_family(angle_words, brot: int, batch_size: int, shapes=SHAPES):
    """The ``ceil((N - 1) / J)`` circuits and their summed stats.

    Each circuit takes the first shape that can build it, so the expensive ones
    only run where no word bit is free to lend.
    """
    deltas = batch_deltas(angle_words, batch_size)
    num_batches = len(deltas)
    pools = [zero_bits(angle_words, batch_size, k - 1) for k in range(num_batches)]
    circuits = []
    per_circuit = []
    chosen = []
    for delta, pool in zip(deltas, pools):
        for outer_bits, n_borrow in shapes:
            try:
                circuit, stats = build_qrom(
                    delta, brot, outer_bits=outer_bits, pool=pool, n_borrow=n_borrow
                )
            except BorrowUnavailable:
                continue
            break
        else:
            circuit, stats = build_qrom(delta, brot, outer_bits=5, pool=(), n_borrow=0)
            chosen.append((5, 0))
            circuits.append(circuit)
            per_circuit.append(stats["ccx"])
            continue
        circuits.append(circuit)
        per_circuit.append(stats["ccx"])
        chosen.append((outer_bits, n_borrow))
    return tuple(circuits), {
        "ccx": sum(per_circuit),
        "ccx_per_circuit": per_circuit,
        "shapes": chosen,
        "qubits": [c.num_qubits for c in circuits],
        "width": max(c.num_qubits for c in circuits) - 12 - 12 * batch_size,
    }


def peak_live(path) -> dict:
    """Peak number of simultaneously live *temporary* qubits of a .kmx file.

    A temporary qubit is live from the instruction that writes it (the ``R`` of
    an ``init_and``, a ``CCX`` target, a ``CX`` target) until its ``HMR`` reset.
    Public ``selection`` / ``word_j`` qubits are excluded.
    """
    text = pathlib.Path(path).read_text(encoding="utf-8")
    public: set[str] = set()
    register_qubits: dict[str, list[str]] = {}
    instructions = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if parts[0] == "APPEND_TO_REGISTER":
            register_qubits.setdefault(parts[2], []).append(parts[1])
            continue
        if parts[0] == "REGISTER":
            name = parts[2].strip('"')
            if name == SELECTION_REGISTER or name.startswith("word_"):
                public.update(register_qubits.get(parts[1], []))
            continue
        instructions.append(parts)

    live: set[str] = set()
    peak = 0
    for parts in instructions:
        op = parts[0]
        if op == "R" and parts[1] not in public:
            live.add(parts[1])
        elif op == "HMR":
            live.discard(parts[1])
        elif op == "CCX" and parts[3] not in public:
            live.add(parts[3])
        elif op == "CX" and parts[2] not in public:
            live.add(parts[2])
        peak = max(peak, len(live))
    return {"peak_live": peak, "public": len(public)}


__all__ = [
    "BorrowUnavailable",
    "SHAPES",
    "batch_bits",
    "batch_deltas",
    "build_family",
    "build_qrom",
    "clean_word_bits",
    "peak_live",
    "zero_bits",
]
