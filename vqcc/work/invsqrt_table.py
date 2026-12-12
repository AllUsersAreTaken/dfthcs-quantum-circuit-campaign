"""invsqrt: QROM of piecewise-cubic coefficients plus a truncated Horner step.

The circuit maps |x>|0> -> e^{2 pi i / sqrt(x)}|x>|0> for every x in [1, max_x],
with |error| <= 2^-24 / sqrt(x) turns, and restores every scratch qubit.

Pipeline (all reversible, all uncomputed in reverse):

1. Normalize by pairs of bits: `s` leading zero pairs move into a unary flag
   register, and `x` shifts left by `2s`, so `M = x_norm / 2^20` lands in [1, 4).
2. Read a QROM addressed by the top `addr_bits` bits of `x_norm`. It loads the
   four coefficients of the cubic for that segment, at four different scales
   (w0 > w1 > w2 > w3 bits), into the result register `p` and three registers.
   The read is a binary AND tree over the address bits: 2^addr_bits - 1
   Toffolis, `addr_bits` ancillas, and the tree is torn down by measurement.
3. Horner, in subtract form with truncating shifts between the scales:
       acc3 = c3
       acc2 = c2 - delta acc3          (scaled by 2^(w2 - w3))
       acc1 = c1 - delta acc2          (scaled by 2^(w1 - w2))
       p    = c0 - delta acc1          (scaled by 2^(w0 - w1))
   where `delta` is the offset of `M` inside its segment, in [0, 2^-h_exp).
4. Denormalize (shift back by `s`) and apply the phase bit by bit with `Z_POW`,
   leaving out the `drop_phase_bits` lowest bits, which sit below the tolerance.

`model()` reproduces the circuit's integer arithmetic exactly, so the worst
error over the whole domain is known before the circuit is simulated.

Only the competition's own files are used: `kickmix` for the builder, and the
reference circuit's normalize/denormalize helpers, which are structure only.
"""

from __future__ import annotations

import dataclasses
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'vqcc/third_party/verifiers'))

import kickmix as km  # noqa: E402
from invsqrt.nr_reference_circuit import _denormalize, _normalize  # noqa: E402

N_P = 10
WIDTH = 2 * N_P + 2
MAX_X = 3 * (2**N_P - 2) ** 2
M_EXP = 20  # M = x_norm / 2^M_EXP


@dataclasses.dataclass(frozen=True)
class Design:
    """Register widths and table shape of the design."""

    addr_bits: int = 8  # top bits of x_norm used as the table address
    degree: int = 3  # 3 = cubic (three Horner rows), 2 = quadratic (two rows)
    w0: int = 26  # result scale: p = c0 - delta acc1, in units of 2^-w0 (plus 1 integer bit)
    w1: int = 19  # scale of the c1 / acc1 register
    w2: int = 14  # scale of the c2 / acc2 register
    w3: int = 9  # scale of the c3 / acc3 register
    delta_bits: int = 14  # number of delta bits kept, weights 2^-(7 .. 6 + delta_bits)
    drop_phase_bits: int = 2  # lowest phase bits left out of the Z_POW chain
    # Shift both registers by a binary shift count instead of one controlled
    # shift per unary flag: 4 stages instead of 10, and 4 qubits instead of 10.
    binary_shift: bool = False
    # Constant subtracted from c0, in units of the c0 scale. Truncating the
    # Horner rows always rounds the subtrahend down, so the result runs high by
    # a fixed amount; this cancels it, which buys back register width.
    bias: int = 0

    def __post_init__(self) -> None:
        if not self.w0 > self.w1 > self.w2 > self.w3 > 0:
            raise ValueError('need w0 > w1 > w2 > w3 > 0')
        if not 2 <= self.addr_bits <= WIDTH:
            raise ValueError('addr_bits must be at least 2 and fit in x_norm')
        if self.degree not in (2, 3):
            raise ValueError('degree must be 2 or 3')

    @property
    def widths(self) -> tuple[int, ...]:
        """Scales of the `degree + 1` coefficients that are used."""
        return (self.w0, self.w1, self.w2, self.w3)[:self.degree + 1]

    @property
    def addr_shift(self) -> int:
        """`x_norm >> addr_shift` is the segment index."""
        return WIDTH - self.addr_bits

    @property
    def h_exp(self) -> int:
        """The segment width is 2^-h_exp."""
        return M_EXP - self.addr_shift

    @property
    def num_entries(self) -> int:
        return 1 << self.addr_bits

    @property
    def result_bits(self) -> int:
        """Bits of `p`, the register that ends up holding c0 - delta acc1.

        The value `c0 - delta acc1` is `2/sqrt(M)` in (1, 2], so its bit `w0`
        (the integer bit) is 1 for every x.  That bit is not stored: `p` keeps
        the `w0` fractional bits only, and the circuit sets the constant bit in
        the `y1` copy.  Dropping it removes one qubit and one Toffoli from the
        widest Horner subtract, and no borrow can cross it because the value
        never drops below `2^w0`.
        """
        return self.w0

    @property
    def output_bits(self) -> int:
        """Fractional bits of `y1` after the denormalizing shift."""
        return self.w0 + N_P + 1

    def delta_weights(self) -> range:
        """Bit weights `m` of delta: bit 20 - m of x_norm, value 2^-m."""
        return range(self.h_exp + 1, self.h_exp + 1 + self.delta_bits)


# ---------------------------------------------------------------------------
# Coefficients
# ---------------------------------------------------------------------------


def float_table(design: Design) -> np.ndarray:
    """Exact cubic coefficients of 1/sqrt(M) on each segment, in ascending powers of delta.

    The target is `2 / sqrt(M)`, in [1, 2], which leaves the result register one
    bit of headroom above the value 1 that has to be exact at `M = 1`. The cubic
    is the Taylor expansion about the segment midpoint, re-expanded about the
    left endpoint, so its truncation error is `|f''''| (h/2)^4 / 24` relative,
    about 1e-9 at `h = 2^-6`. Rows outside [1, 4) repeat the nearest segment.
    """
    h = 2.0**-design.h_exp
    d = design.degree
    rows = []
    for j in range(design.num_entries):
        m = max(1.0, j * h)
        u = m + h / 2.0
        # a[k] = f^(k)(u) / k! for f(M) = 2 M^-1/2: 2 (-1)^k (2k-1)!! / (2^k k!) u^(-k-1/2)
        a = [2.0 * (-1.0) ** k * math.prod(range(1, 2 * k, 2)) / (2**k * math.factorial(k))
             * u ** (-k - 0.5) for k in range(d + 1)]
        z = -h / 2.0
        rows.append([sum(a[k2] * math.comb(k2, k) * z ** (k2 - k) for k2 in range(k, d + 1))
                     for k in range(d + 1)])
    return np.array(rows)


def int_table(design: Design) -> np.ndarray:
    """`(entries, 4)` integer magnitudes: [c0, |c1|, c2, |c3|] at their scales.

    The cubic of 1/sqrt(M) has alternating signs, so the circuit only needs the
    magnitudes: y = c0 - delta (|c1| - delta (c2 - delta |c3|)).
    """
    c = float_table(design)
    if not all(np.all(np.sign(c[:, k]) == (1 if k % 2 == 0 else -1)) for k in range(design.degree + 1)):
        raise ValueError('coefficient signs do not alternate; the subtract Horner form needs them to')
    limits = tuple(design.widths)
    scaled = np.column_stack([c[:, k] * (-1.0) ** k * 2.0**design.widths[k]
                              for k in range(design.degree + 1)])
    # c0 is stored without its constant integer bit, which is 1 for every row.
    scaled[:, 0] -= design.bias + (1 << design.w0)
    out = np.minimum(np.round(scaled), (1 << np.array(limits)) - 1).astype(np.int64)
    for k, bits in enumerate(limits):
        if out[:, k].max() >= 1 << bits or out[:, k].min() < 0:
            raise ValueError(f'coefficient {k} does not fit its {bits}-bit register')
    return out


# ---------------------------------------------------------------------------
# Exact integer model
# ---------------------------------------------------------------------------


def _address(design: Design, xs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`(s, x_norm, table row)` for each x."""
    xs = np.asarray(xs, dtype=np.int64)
    if not ((1 <= xs) & (xs < 2**WIDTH)).all():
        raise ValueError('x out of range')
    s = (WIDTH - (np.floor(np.log2(xs)).astype(np.int64) + 1)) // 2
    xn = xs << (2 * s)
    return s, xn, xn >> design.addr_shift


def model(design: Design, xs: np.ndarray, table: np.ndarray | None = None
          ) -> tuple[np.ndarray, np.ndarray]:
    """`(y1, s)` for each x: the integer the circuit phases by, and the shift.

    `y1 / 2^output_bits` approximates 1/sqrt(x); `y1 = p << s`, so the circuit's
    phase is `y1 / 2^output_bits` turns, applied bit by bit.
    """
    table = int_table(design) if table is None else table
    s, xn, j = _address(design, xs)
    vals = [table[:, k][j] for k in range(design.degree + 1)]
    w = design.widths

    def bit(i: int) -> np.ndarray:
        return (xn >> i) & 1

    for i in range(design.degree - 1, -1, -1):
        hi = vals[i + 1]
        for m in design.delta_weights():
            vals[i] = vals[i] - bit(M_EXP - m) * _shr(hi, m - (w[i] - w[i + 1]))
    if any((v < 0).any() for v in vals):
        raise OverflowError('the subtract Horner chain went negative')
    return ((vals[0] + (1 << design.w0)) << s) % (1 << design.output_bits), s


def _shr(value: np.ndarray, k: int) -> np.ndarray:
    """Truncating shift, in the direction the circuit's dropped bits go."""
    return value << -k if k < 0 else value >> k


TOL = 2.0**-24


def ratios(design: Design, table: np.ndarray | None = None, xs: np.ndarray | None = None
           ) -> np.ndarray:
    """`|error| / tolerance` for each x, the quantity the verifier checks is below 1."""
    xs = np.arange(1, MAX_X + 1) if xs is None else np.asarray(xs, dtype=np.int64)
    y1, _ = model(design, xs, table)
    # The phase chain leaves out the lowest `drop_phase_bits`, so they read as zero.
    y1 = (y1 >> design.drop_phase_bits) << design.drop_phase_bits
    approx = y1 / 2.0**design.output_bits
    root = np.sqrt(xs.astype(np.float64))
    diff = approx - 1.0 / root
    diff = diff - np.round(diff)  # phases compare modulo one turn
    return np.abs(diff) * root / TOL


def refine_table(design: Design, sweeps: int = 4, table: np.ndarray | None = None,
                 verbose: bool = False) -> tuple[np.ndarray, float]:
    """Coordinate descent on the integer coefficients, one segment at a time.

    The model for an x depends only on the row its address selects, so each row
    can be improved on its own share of the domain against the exact circuit
    arithmetic: try each coefficient one unit up and down, keep what lowers the
    worst error in that segment.  Returns `(table, worst ratio)`.
    """
    table = (int_table(design) if table is None else table).copy()
    limits = np.array(list(design.widths))
    xs = np.arange(1, MAX_X + 1)
    _, _, j = _address(design, xs)
    order = np.argsort(j, kind='stable')
    edges = np.searchsorted(j[order], np.arange(design.num_entries + 1))
    subsets = [order[edges[r]:edges[r + 1]] for r in range(design.num_entries)]

    def worst(rows: np.ndarray) -> float:
        sub = xs[rows]
        try:
            return float(ratios(design, table, sub).max())
        except OverflowError:
            return math.inf

    for sweep in range(sweeps):
        changed = 0
        for r in range(design.num_entries):
            rows = subsets[r]
            if not len(rows):
                continue
            current = worst(rows)
            for k in range(design.degree + 1):
                for step in (-1, 1):
                    value = table[r, k] + step
                    if not 0 <= value < 1 << limits[k]:
                        continue
                    saved = table[r, k]
                    table[r, k] = value
                    score_ = worst(rows)
                    if score_ < current:
                        current, changed = score_, changed + 1
                    else:
                        table[r, k] = saved
        if verbose:
            print(f'  sweep {sweep}: {changed} moves, worst {worst(np.arange(len(xs))):.4f}')
        if not changed:
            break
    return table, worst(np.arange(len(xs)))


class _Log:
    """A short list of self-inverse gates, so one description serves both directions."""

    def __init__(self) -> None:
        self.gates: list[tuple[str, tuple]] = []

    def x(self, q) -> None:
        self.gates.append(('x', (q,)))

    def cx(self, control, target) -> None:
        self.gates.append(('cx', (control, target)))

    def ccx(self, a, b, target) -> None:
        self.gates.append(('ccx', (a, b, target)))

    def replay(self, builder: km.CircuitBuilder, inverse: bool) -> None:
        for kind, qubits in (reversed(self.gates) if inverse else self.gates):
            getattr(builder, kind)(*qubits)


def _parity_terms(n: int) -> list[tuple[int, int | None]]:
    """Terms whose XOR is the parity of a prefix of n ones: `(i, i+1)` or `(n-1, None)`.

    Only one term of a prefix can be true, so their XOR is their OR.
    """
    terms = [(i, i + 1) for i in range(0, n - 1, 2)]
    if n % 2:
        terms.append((n - 1, None))
    return terms


def _count_prefix(builder: km.CircuitBuilder, seq: list, out: list, temp) -> None:
    """`out ^= number of leading ones of seq`, which is a prefix of ones.

    k = 2 * count(seq[1::2]) + parity(seq), so the bits come out one level at a
    time, top bit first; each level halves the length.  Every step is an XOR into
    `out` plus a matched `init_and`/`del_and` pair on `temp`, so the same sequence
    also undoes itself and one term costs one Toffoli instead of two.
    """
    if len(seq) == 1:
        builder.cx(seq[0], out[0])
        return
    for i, j in _parity_terms(len(seq)):
        if j is None:
            builder.cx(seq[i], out[0])
            continue
        builder.init_and(seq[i], seq[j], temp)
        builder.cx(seq[i], temp)  # temp = seq[i] and not seq[j], with plain controls
        builder.cx(temp, out[0])
        builder.cx(seq[i], temp)  # undo the XOR, so temp is the plain AND again
        builder.del_and(seq[i], seq[j], temp)
    _count_prefix(builder, seq[1::2], out[1:], temp)


def _encode_s(builder: km.CircuitBuilder, inverse: bool, x: km.array, b: km.array,
              anc: km.array) -> None:
    """`b := number of leading zero pairs of x`, in binary, or undo that.

    `anc` holds the zero-pair indicators, their prefix ANDs, and one scratch qubit.
    Both chains are cleared with `del_and`, which uncomputes an AND by measuring it
    and so costs no Toffolis; replaying them backwards cost 21 per direction.

    `del_and`'s correction is a phase on the controls, so it must not sit inside an
    X conjugation: each indicator is built from a plain AND plus two free XORs (see
    `pair_and`), so both controls reach `del_and` un-conjugated.
    """
    n_pairs = (len(x) + 1) // 2  # bit pairs, the top one holding the last bit
    z, f = anc[:n_pairs], anc[n_pairs:2 * n_pairs]
    temp = anc[2 * n_pairs]

    def pair_and(clear: bool) -> None:
        """`z[k] = not x[2k] and not x[2k+1]`, as a plain AND plus free XORs.

        The AND is taken on the pair itself (both bits set) and the two bits are
        then XORed in, which turns it into their OR, and the `x` inverts that.  The
        controls stay un-conjugated, so the measurement correction of `del_and`
        lands in the basis it was computed for: measured, building the indicator as
        `not (a and b)` instead is off by one pair for many x.
        """
        for k in range(n_pairs):
            a, c = x[2 * k], x[2 * k + 1]
            if clear:  # the exact inverse of the build below, then the AND is measured away
                builder.x(z[k])
                builder.cx(c, z[k])
                builder.cx(a, z[k])
                builder.del_and(a, c, z[k])
            else:
                builder.init_and(a, c, z[k])
                builder.cx(a, z[k])
                builder.cx(c, z[k])
                builder.x(z[k])  # z[k] = not a and not c

    def prefix_and(clear: bool) -> None:
        """Prefix ANDs of the indicators, plain controls, so `del_and` clears them."""
        if clear:
            for k in reversed(range(1, n_pairs)):
                builder.del_and(f[k - 1], z[n_pairs - 1 - k], f[k])
            builder.cx(z[n_pairs - 1], f[0])
        else:
            builder.cx(z[n_pairs - 1], f[0])
            for k in range(1, n_pairs):
                builder.init_and(f[k - 1], z[n_pairs - 1 - k], f[k])

    # The indicators are only needed while counting, and `anc` doubles as the
    # Horner and QROM workspace, so clear them before either of those runs.
    # The count is self-inverse: every step is an XOR into `b`, so the same
    # sequence runs for both directions and `inverse` needs no gate ordering.
    pair_and(False)
    prefix_and(False)
    _count_prefix(builder, list(f), list(b), temp)
    prefix_and(True)
    pair_and(True)


def _ladder_limits(width: int, top: int, amounts: tuple[int, ...], s_max: int) -> tuple[int, ...]:
    """Swaps each shift stage needs, given the highest data bit `top` before the first.

    Stage `k` is only active when the total shift is at least `k`, so the data top
    before it is at most `top + partial`, where `partial` is the largest sum of the
    smaller active stages: at most `k - 1` and at most `s_max - k`.  Sources above
    that are zero, so their swaps do nothing and are dropped.
    """
    out = []
    for k in amounts:
        partial = min(k - 1, s_max - k) if k <= s_max else 0
        out.append(min(width - k, top + partial + 1))
    return tuple(out)


def _shift_by(builder: km.CircuitBuilder, inverse: bool, reg: km.array, bits: km.array,
              amounts: tuple[int, ...], limits: tuple[int, ...] | None = None) -> None:
    """`reg <<= sum(bits[i] * amounts[i])`, or undo it. The order does not matter.

    Each stage is a ladder of controlled swaps that moves every bit up by `amounts[i]`
    and lets the top ones fall off the end; `left_rotate` does the same permutation but
    as a rotation, which costs `len(reg)` swaps whatever the amount. The two agree
    because the top `amounts[i]` bits are zero whenever the stage is active: the data
    after the full shift is below `2^21` (x) or `2^38` (y1), and the stages run in
    ascending order, so the partial shift before a stage is at most `amounts[i] - 1`.
    Measured: 480 Toffolis for the four stages of both registers, 398 with the ladders.
    `limits` caps each stage at the swaps that can move data (see `_ladder_limits`);
    it is the same list in both directions, since the reverse runs the same swaps.
    """
    n = len(reg)
    for i in (reversed(range(len(amounts))) if inverse else range(len(amounts))):
        k = amounts[i]
        if not 0 <= k < n:
            continue
        stops = n - k if limits is None else min(n - k, limits[i])
        # Descending carries data up once each; the reverse order undoes it exactly.
        ladders = range(stops) if inverse else range(stops - 1, -1, -1)
        for j in ladders:
            builder.cswap(bits[i], reg[j], reg[j + k])


def relative_error(design: Design, xs: np.ndarray) -> np.ndarray:
    y1, _ = model(design, xs)
    # The phase chain leaves out the lowest `drop_phase_bits`, so they read as zero.
    y1 = (y1 >> design.drop_phase_bits) << design.drop_phase_bits
    exact = 1.0 / np.sqrt(np.asarray(xs, dtype=np.float64))
    approx = y1 / 2.0**design.output_bits
    # The verifier compares phases modulo one turn.
    err = (approx - exact) % 1.0
    return np.minimum(err, 1.0 - err) * np.sqrt(np.asarray(xs, dtype=np.float64))


# ---------------------------------------------------------------------------
# Circuit
# ---------------------------------------------------------------------------


def _subtract_row(builder: km.CircuitBuilder, inverse: bool, control: km.q, mult: km.array,
                  acc: km.array, shift: int, m: int, scratch: km.array,
                  span: int | None = None) -> None:
    """`acc -= control * (mult << shift) * 2^-m`, keeping only bits inside `acc`.

    `span` limits the subtract to `acc[low:span]`.  The last Horner row passes
    `result_bits - 1`: its top bit is the integer bit of 2/sqrt(M) in (1, 2], so
    it is `1` for every x and no borrow ever crosses it.  Leaving that bit out
    drops one qubit from the subtractor's carry ancillas and one Toffoli per row.
    """
    span = len(acc) if span is None else span
    terms = [(mult[i], i + shift - m) for i in range(len(mult)) if 0 <= i + shift - m < span]
    if not terms:
        return
    sources = km.array([q for q, _ in terms])
    products = km.array([scratch[i] for _, i in terms])
    low = min(i for _, i in terms)
    builder.init_and(control, sources, products)
    if inverse:
        builder.iadd(scratch[low:span], target=acc[low:span])
    else:
        builder.isub(scratch[low:span], target=acc[low:span])
    builder.del_and(control, sources, products)


def _qrom(builder: km.CircuitBuilder, addr: km.array, data: list[tuple[km.array, np.ndarray]],
          anc: km.array) -> None:
    """XOR the table row of the address into `data`: `(register, column)` pairs.

    Binary AND tree over the address bits, visited in address order, so each tree
    node is built and torn down once: 2^len(addr) - 1 Toffolis and len(addr)
    ancillas. Tearing a node down is measurement based.
    """
    index = [0]

    def rec(level: int, parent) -> None:
        if level == len(addr):
            row = index[0]
            for reg, column in data:
                for i in range(len(reg)):
                    if (int(column[row]) >> i) & 1:
                        builder.cx(parent, reg[i])
            index[0] += 1
            return
        # The register is little endian, and the tree branches on the high bit
        # first, so branch `level` must read address bit len(addr) - 1 - level.
        qubit = addr[len(addr) - 1 - level]
        for branch in (0, 1):
            if branch == 0:
                builder.x(qubit)
            child = anc[level]
            if parent is None:
                builder.cx(qubit, child)
            else:
                builder.init_and(parent, qubit, child)
            rec(level + 1, child)
            if parent is None:
                builder.cx(qubit, child)
            else:
                builder.del_and(parent, qubit, child)
            if branch == 0:
                builder.x(qubit)

    rec(0, None)


def build(design: Design, compute_only: bool = False, table: np.ndarray | None = None) -> km.Circuit:
    """The circuit: compute p, denormalize, phase, then uncompute everything.

    `compute_only` stops after the denormalize step, with the registers named, so
    the arithmetic can be read back and compared with the model.
    """
    builder = km.CircuitBuilder()
    table = int_table(design) if table is None else table

    def alloc(n: int, name: str):
        return builder.create_quantum_register(n, name=name) if compute_only else builder.alloc_qubits(n)

    x = builder.create_quantum_register(WIDTH, name='x')
    b_shift = alloc(4, 'b') if design.binary_shift else None
    flags = None if design.binary_shift else alloc(N_P, 'flags')
    # `y1` and the coefficients are one contiguous block so a single table lookup
    # can load them all: a lookup costs 254 Toffolis whatever its width.
    # `p` is the low part of `y1`, where the denormalizing shift expects it.
    coef = alloc(_coef_bits(design), 'coef')
    p = coef[:design.result_bits]
    regs = [p] + [coef[o:o + w] for o, w in zip(_coef_offsets(design), design.widths[1:])]
    y1 = None  # allocated after the Horner rows, as a copy of `p`
    # The QROM's tree ancillas are idle while the Horner rows run, and the row
    # workspace is idle during the QROM read, so they share one register.
    # Row workspace: the widest row masks bits 0..max(i + shift - m), and the
    # encoder needs 23 qubits of its own. Anything above that is never written.
    scratch = alloc(scratch_bits(design), 'scratch')

    def enc_anc():
        """Encoder workspace: the first 23 qubits of the current row workspace."""
        return scratch[:2 * ((WIDTH + 1) // 2) + 1]  # only while normalizing

    if design.binary_shift and len(enc_anc()) > len(scratch):
        raise ValueError(f'scratch of {len(scratch)} qubits is too narrow for the encoder')

    addr = x[design.addr_shift:]
    packed = _packed_table(design, table)
    w = design.widths

    # The x ladder is already exact at the register width: MAX_X < 2^22 fills the
    # 22-bit register, so the 0..MAX_X bound removes no swap.  s is always even, and
    # at s = 2 the data top is bit 19, so dropping swap (19, 21) destroys real data
    # (measured: wrong phase on 5 of 7,992 x, worst 1.2e7 times tolerance).
    x_limits = None

    def normalize(inverse: bool) -> None:
        if design.binary_shift:
            if inverse:  # shift back first, or the count no longer matches x
                _shift_by(builder, True, x, b_shift, (2, 4, 8, 16), x_limits)
                _encode_s(builder, True, x, b_shift, enc_anc())
            else:
                _encode_s(builder, False, x, b_shift, enc_anc())
                _shift_by(builder, False, x, b_shift, (2, 4, 8, 16), x_limits)
        else:
            _normalize(builder, inverse, x, flags)

    def denormalize(inverse: bool) -> None:
        if design.binary_shift:
            _shift_by(builder, inverse, y1, b_shift, (1, 2, 4, 8),
                      _ladder_limits(len(y1), design.result_bits, (1, 2, 4, 8), N_P))
        else:
            _denormalize(builder, inverse, flags, y1)

    def compute() -> None:
        nonlocal y1
        with builder.mark('normalize'):
            normalize(False)
        with builder.mark('qrom'):
            builder.init_lookup(table=packed, address=addr, target=coef)
        with builder.mark('horner'):
            for i in range(design.degree - 1, -1, -1):
                with builder.mark(f'row{i}'):
                    for m in design.delta_weights():
                        _subtract_row(builder, False, x[M_EXP - m], regs[i + 1], regs[i],
                                     w[i] - w[i + 1], m, scratch)
        # The shift room above `p` is idle while the rows run, so `y1` is created
        # here, as a copy of `p`, after the row workspace is released.  The row
        # subtractor then allocates its carry ancillas below the shift room.
        builder.free(scratch)
        y1 = alloc(design.output_bits, 'y1')
        for i in range(design.result_bits):
            builder.cx(p[i], y1[i])
        builder.x(y1[design.result_bits])  # the constant integer bit of 2/sqrt(M)
        with builder.mark('denormalize'):
            denormalize(False)

    compute()
    if compute_only:
        return builder.finish_circuit()
    with builder.mark('phase'):
        for bit_index in range(design.drop_phase_bits, len(y1)):
            builder.z_pow(y1[bit_index], Fraction(2) ** (bit_index - len(y1) + 1))
    # Reverse: denormalize, Horner, QROM, normalize all run backwards.
    with builder.mark('uncompute'):
        with builder.mark('un_denormalize'):
            denormalize(True)
        for i in range(design.result_bits):
            builder.cx(p[i], y1[i])
        builder.x(y1[design.result_bits])
        builder.free(y1)
        scratch = builder.alloc_qubits(scratch_bits(design))
        for i in range(design.degree):
            with builder.mark(f'unrow{i}'):
                for m in reversed(list(design.delta_weights())):
                    _subtract_row(builder, True, x[M_EXP - m], regs[i + 1], regs[i],
                                                                      w[i] - w[i + 1], m, scratch)
        with builder.mark('qrom'):
            builder.del_lookup(table=packed, address=addr, target=coef)
        with builder.mark('un_normalize'):
            normalize(True)

    for reg in ([b_shift] if b_shift else [flags]) + [coef, scratch]:
        builder.free(reg)  # the coefficient slices are part of `coef`
    return builder.finish_circuit()


def scratch_bits(design: Design) -> int:
    """Width of the row workspace: the encoder's need, not the accumulator's.

    A row subtracts `scratch[low:]` from `acc[low:]`.  A source shorter than the
    target is zero-extended by the library: it charges half a Toffoli per missing
    bit and takes two more carry ancillas.  Measured on the shipped design
    (w0 = 28, 26 wide row 0 subtracts):

        scratch 28 -> Q 136, 2,725 CCX
        scratch 27, 26, 25 -> Q 135, 2,725 CCX
        scratch 24 -> Q 134, 2,751 CCX
        scratch 23 -> Q 133, 2,777 CCX

    So 25 is the bottom of the flat step: three live bits cheaper for free.  The
    products reach index 20 and the encoder needs 23, so 23 is the floor; 24 and
    23 build but their zero-extension price is above the qubit saving.
    """
    return max(2 * ((WIDTH + 1) // 2) + 1, min(design.w0, 25))


def _coef_offsets(design: Design) -> list[int]:
    """Bit offset of each coefficient above the lowest one, inside the block."""
    offsets, off = [], design.result_bits
    for k in range(1, design.degree + 1):
        offsets.append(off)
        off += design.widths[k]
    return offsets


def _coef_bits(design: Design) -> int:
    """Width of the lookup target: the result plus the higher coefficients.

    `y1` is not part of this block.  It is allocated after the Horner rows and
    holds a copy of `p`, so its shift room is not live while the row subtractor
    allocates its carry ancillas.  That is ten fewer peak qubits.
    """
    return design.result_bits + sum(design.widths[1:])


def _packed_table(design: Design, table: np.ndarray) -> list[int]:
    """One integer per row: `p`, its spare zero bits, then the coefficients above it."""
    out = [int(row[0]) for row in table]
    for k, off in enumerate(_coef_offsets(design), 1):
        out = [v | int(row[k]) << off for v, row in zip(out, table)]
    return out


def cost(circuit: km.Circuit) -> tuple[int, int]:
    """`(qubits, Toffoli-like gates)`, the static counts the verifier's cost uses."""
    return circuit.num_qubits, circuit.operation_statistics().num_toffoli_like


def toffoli_equivalent(circuit: km.Circuit, n_rot: int, eps: float) -> float:
    """`CCX + T/4`, with every Z_POW rotation priced at its synthesis precision."""
    stats = circuit.operation_statistics()
    t = stats.num_t_like + n_rot * (0.56 * math.log2(1 / eps) + 5.3)
    return stats.num_toffoli_like + t / 4


if __name__ == '__main__':
    import time

    d = Design()
    t0 = time.monotonic()
    err = relative_error(d, np.arange(1, MAX_X + 1))
    print(f'design {d}')
    print(f'model: worst error {err.max():.3e} = {err.max() / 2**-24:.3f} of tolerance '
          f'at x={err.argmax() + 1} [{time.monotonic() - t0:.1f}s]')
    c = build(d)
    q, ccx = cost(c)
    print(f'circuit: Q={q} CCX={ccx} ops={len(c)} depth={c.reaction_depth()}')
