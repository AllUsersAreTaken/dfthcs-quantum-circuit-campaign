# invsqrt: the QROM + cubic Horner design

**Locked entry: `best_deg2.kmb`** (Q=148, CCX=2,751, C=2,979.09, score
**440,904.96, 4.71x**, PASS on 200,540,928 shots, err/tol 0.69583). It
supersedes `best_w3.kmb` (480,068.58, 4.33x) and `best_lut.kmb` (495,267.27,
4.19x). See `PIVOT_NOTES.md` for the dqi and dfthcsos work.

## The structural cut: quadratic table, 512 segments

The cubic needed three Horner rows. The rows are 69% of the Toffolis (1,986 of
2,861, measured by removing them), so one row fewer is worth more than any
width tweak. A quadratic cannot hold 256 segments, but it does hold 512: the
segments halve, the quadratic truncation drops below the tolerance, and the
coefficient set loses `c3` entirely.

Design: `{addr_bits 9, degree 2, w0 28, w1 19, w2 9, delta_bits 13,
drop_phase_bits 3, binary_shift true, bias 0}`. `delta_bits` is 13 because
`addr 9 + 13 = 22 = WIDTH`, so every x bit is still used.

| | cubic `best_w3` | quadratic `best_deg2` |
| --- | ---: | ---: |
| qubits Q | 155 | **148** |
| Toffolis | 2,861 | **2,751** |
| phase rotations | 33 | 33 |
| C = CCX + T/4 | 3,097.22 | **2,979.09** |
| score | 480,068.58 | **440,904.96** |
| improvement | 4.33x | **4.71x** |
| worst error / tolerance | 0.9415 | 0.6958 |

Both numbers are full official runs: PASS, 0 bad shots, 200,540,928 shots.

Width scan on this shape (fit, then verifier cost):

| w1, w2 | err/tol | Q | CCX | score |
| --- | ---: | ---: | ---: | ---: |
| 20, 14 | 0.451 | 154 | 2,851 | 473,559 |
| 20, 13 | 0.451 | 153 | 2,851 | 470,484 |
| 19, 13 | 0.668 | 152 | 2,763 | 454,543 |
| 19, 12 | 0.668 | 151 | 2,763 | 451,552 |
| 19, 11 | 0.710 | 150 | 2,763 | 448,698 |
| 19, 10 | 0.710 | 149 | 2,759 | 445,111 |
| **19, 9** | **0.696** | **148** | **2,751** | **440,905** |
| 19, 8 | 1.695 | - | - | fail |
| 18, 9 | 1.060 | - | - | fail (closest) |
| 18, 10 | 1.135 | - | - | fail |
| addr 10, w 20, 10 | 0.360 | 153 | 2,901 | 479,035 |
| addr 10, w 18, 12 | 0.892 | 150 | 3,062 | 494,419 |

Bias moves the ratio only slightly at w1 19 (`bias -1`: 440,805, `bias +2`:
441,053) and does not rescue w1 18 (1.048 at best). So `w1 19, w2 9` is the
floor on this axis.

## Width-vector audit: no cheaper design passes (this pass)

`best_w3.kmb` was re-run unchanged at the end of the audit: PASS, Q=155, CCX=2,861,
C=3,097.22, 33 rotations, err/tol 0.94148, 200,540,928 shots, **score 480,068.58
(4.33x)**, same circuit hash `a38349ce...`. Nothing below beats it.

The whole width vector was searched as one problem: each candidate got its own
fresh fit, then the same fitting was strengthened with 2-D moves and random
restarts. Ratios are worst error / tolerance; `fail` means no fit reached 1.0.

| lever | design change | err/tol | Q | CCX | score |
| --- | --- | ---: | ---: | ---: | ---: |
| reference | base (w3=3) | 0.9415 | 155 | 2,861 | **480,069** |
| joint widths | delta_bits 15 / 16 | 0.9415 | 155 | 2,931 / 2,999 | 490,919 / 501,459 |
| joint widths | delta_bits 13 | fail 7.94 | - | - | - |
| joint widths | w2 11 (+delta 15, 16) | fail 1.158 | - | - | - |
| joint widths | w3 2 | fail 1.232 | - | - | - |
| joint widths | w2 11 + w3 2 | fail 1.310 | - | - | - |
| joint widths | addr_bits 7 | fail 3.59 | - | - | - |
| joint widths | bias 2 / 4 | 0.948 / 0.984 | 155 | 2,931 | 491,302 / 492,555 |
| stronger fit (2-D moves) | base | 0.9415 | 155 | 2,861 | 480,069 (same) |
| stronger fit (2-D moves) | w2 11 | 1.187 | - | - | - |
| stronger fit (2-D moves) | w0 27 | 1.193 (was 1.257) | - | - | - |
| stronger fit (2-D moves) | w1 19 | 1.323 | - | - | - |
| joint cuts | w0 27 + w1 19 | fail 1.502 | - | - | - |
| joint cuts | w0 27 + w2 11 | fail 1.338 | - | - | - |
| joint cuts | w1 19 + w2 11 | fail 1.337 | - | - | - |
| joint cuts | w0 27 + delta 15 | fail 1.193 | - | - | - |
| joint cuts | w0 27 + w3 4 | fail 1.127 | - | - | - |
| rotation cost | drop_phase_bits 4 / 5 | fail 1.155 / 1.706 | - | - | - |
| random restarts | w0 27 + w3 4, 4 seeds | 1.127 / 1.310 / 1.261 / 1.430 | - | - | - |
| compile | rebuild `best_lut` from its design | 0.9710 | 159 | 2,873 | 495,267 (same) |

Why it stops here:

* The cubic truncation is not the limit. At generous widths the same design
  sits at **0.0203** of tolerance, so the 0.9415 figure is rounding, and rounding
  is what the fit already minimises: the 2-D pass and four random restarts all
  come back to the same or a worse table.
* Each qubit cut costs about 19 to 50 percent more error (w2 11: 1.19, w1 19:
  1.32, w0 27: 1.19) and no table moves that, because a narrower register has
  less to round with. The offsets do not cancel either: every joint pair is
  worse than its better half.
* `scratch_bits` is `max(23, w0)` and already measured: a shorter row workspace
  charges 2,957 CCX instead of 2,873 to save 3 qubits. `delta_bits` 14 is the
  smallest that fits, and it changes neither Q nor the ratio.

So the remaining headroom is structural (fewer qubits in the circuit, not a
better table), and this pass did not start that work.

## The w3 cut: the last coefficient needs 3 bits, not 7
The `w3` width is the cubic coefficient's fractional width. Coordinate descent
on the table at w3 = 6, 5, 4, 3 keeps the tolerance ratio under 1, so the width
is not needed for accuracy. Built and verified at w3 = 3:

| design | Q | CCX | C | score | ratio | err/tol |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `best_lut` w3=7 | 159 | 2,873 | 3,114.89 | 495,267.27 | 4.19x | 0.9710 |
| w3=4 | 156 | 2,869 | 3,105.93 | 484,525.80 | 4.29x | 0.9599 |
| **w3=3** | **155** | **2,861** | **3,097.22** | **480,068.58** | **4.33x** | **0.9415** |
| w3=2 | 154 | 2,849 | - | fails | - | 1.768 |

Widths were cut one at a time with the table re-refined each time. Cuts that
fail: w3=2 (1.768), w2=11 (1.158), w1=19 (1.325). w3=3 is the floor on this axis.
Rebuilding `best_lut.kmb` from its design gives the same 2,873 CCX, so the
lookup-versus-AND-tree remark below applies only to the older designs.

## Earlier result (superseded)

## Current result (verified)

`best_lut.kmb`, design `{addr_bits 8, degree 3, w0 28, w1 20, w2 12, w3 7,
delta_bits 14, drop_phase_bits 3, binary_shift true}`, table from `best_lut.npy`
(coordinate descent on the rounded coefficients), full official verification:
**PASS**, all 200,540,928 shots, 165 s on 16 cores.

| | reference | first design | now |
| --- | ---: | ---: | ---: |
| qubits Q | 260 | 168 | **159** |
| Toffolis (static) | 7,735 | 4,024 | **2,873** |
| phase rotations | 37 | 33 | 33 |
| cost C = CCX + T/4 | 7,987.59 | 4,253.19 | **3,114.89** |
| score Q x C | 2,076,774.23 | 714,536.44 | **495,267.27** |
| improvement | 1.00x | 2.91x | **4.19x** |
| worst error / tolerance | 0.48 | 0.7594 | 0.9710 |

The exact integer model and the simulator agree: the model predicts
0.9709560848 and the verifier measures 0.9709560861.

Note: the `.kmb` files below are the files that were verified. Rebuilding them
from their `.design.json` now gives a cheaper circuit, because `build()` loads
the table with `init_lookup` instead of the AND tree. Earlier verified designs:
`best_bin.kmb` (Q=159, 3,610, 612,450.27 = 3.39x), `best_refined.kmb` (166,
3,914, 688,084.93 = 3.02x), `best_invsqrt.kmb` (168, 4,024, 714,536.44 = 2.91x).

## The QROM is one built-in lookup now (saves 737)

The hand-built AND tree cost 508 per pass, measured, and the design does two
passes. That is not the 255 a measurement-torn tree would cost: `del_and` cannot
measure its ancilla there, because the tree reuses it for the next branch in the
same instant. `init_lookup` and `del_lookup` do the same job for 254 + 25: the
cost does not depend on the width of the target, so `p`, `c1`, `c2`, `c3` live in
one contiguous block and a single lookup loads them all. Q stays at 159.

| | tree, two passes | `init_lookup` + `del_lookup` |
| --- | ---: | ---: |
| Toffolis | 1,016 | **279** |

## Cost audit: the AND chains were never double-charged

The old section table put 508 of the second QROM pass inside `uncompute`, so the
AND chains looked like 1,206 instead of 640. Per-stage marks show the truth:
each uncompute row costs exactly what its compute row costs.

| row | AND (compute) | subtract | AND (uncompute) |
| --- | ---: | ---: | ---: |
| `p`, 14 rows, 21..8 terms | 202 | 391 | 202 |
| `c1`, 13 rows, 12..1 terms | 90 | 246 | 90 |
| `c2`, 5 rows, 5..1 terms | 15 | 55 | 15 |
| total | 307 | 692 | 307 |

So the AND layer is 614 for 320 bit-pairs = 1.9 per pair, the figure a
`del_and`-is-free model predicts. There was nothing to recover there.

The subtract is 2.2 per pair because a row subtracts over the whole remaining
accumulator width, not just its own terms: the borrow must ripple to the top.
The one-call alternative, `isub(mult[i0:i1+1], target=acc[low:], control=ctl)`,
costs **more** (62 vs 48 for the widest row) because the library prices a
controlled subtract over the full span. A hand-written fused adder would need a
three-input majority per bit, which is 2 CCX, exactly the AND plus carry it
would replace. The fuse does not pay; I did not write it.

Files: `invsqrt_table.py` (table, model, circuit, refinement, binary shift),
`tune_invsqrt.py` (width search, `--scan` grid, `--refine` coefficient descent),
`debug_y1.py` (model vs. circuit check), `best_lut.kmb`, `.design.json`, `.npy`.

## Binary shift stages (12% of CCX)

Scenario: `binary_shift` replaces the 10 unary flag qubits and their 10 controlled
shifts with a 4-bit shift count and 4 controlled shifts by 1,2,4,8. The count is
built straight from x: 11 zero-pair indicators, their prefix ANDs (the flag
chain), then a count of that prefix that needs no carry chain, because a prefix
of ones has parity = XOR of its `(i and not i+1)` boundaries, and
`k = 2*count(odd positions) + parity` halves the length each level.

Measured, same widths and table:

| stage | unary | binary |
| --- | ---: | ---: |
| normalize: shift x by 2s | 120 | 88, plus 58 for the encoder |
| denormalize: shift y1 by s | 290 | 152 |
| both inverse shifts | 400 | 240 |
| total | 810 | 538 |
| qubits | 10 flags | 4 count |

The encoder is a DAG over 23 scratch qubits that is replayed in reverse to clear
them, so the QROM and Horner still see clean workspace. Both orders were wrong on
the first try (encode after the forward shift, and a dirty encoder left in
scratch); `debug_y1.py` style bit checks caught them.

## What paid, measured

1. **Quantized coefficient descent** (`refine_table` in `invsqrt_table.py`): the
   circuit's error depends on one table row only, so each of the 256 rows is
   improved on its own share of the domain by moving single coefficients one unit
   up or down. At fixed widths this took the worst error from 0.7594 to 0.5675
   of the tolerance in 4 sweeps (~3 min). No width changed, so C rose only from
   the tighter rotation margin.
2. **Spending the error budget**: with the refined table, w2 14 -> 12 passes at
   0.866. That is Q 168 -> 166 and CCX 4,024 -> 3,914.
3. Rejected: `w0` 28 -> 27 (0.936, Q=165, 693,249 by the model, worse), and the
   pair `w0=27, w2=12` (1.10, fails even after refinement).

## Cubic vs. quadratic + wider QROM: tested, quadratic loses

`tune_invsqrt.py --scan`, coarse widths, no refinement:

| degree | addr bits | err/tol | Q | CCX | score |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 8 | 0.759 | 168 | 4,024 | 718,139 |
| 2 | 9 | 0.656 | 162 | 4,714 | 803,913 |
| 2 | 10 | 0.490 | 162 | 6,668 | 1,120,035 |

With the full greedy search and refinement the best quadratic is
`{addr_bits 9, w0 27, w1 21, w2 13, delta_bits 13}`: Q=157, CCX=4,572, score
758,552 (2.74x). It loses for a concrete reason: a quadratic at `h = 2^-7` needs
a 512-entry lookup is 510 Toffolis instead of 254 on **both** the load and the
clear, so the table grows by 512 while the dropped Horner stage is only ~370
Toffolis. `addr_bits 7` is the other side of the same coin: the cubic on a
2^-5 segment is far too coarse (3.96 of the tolerance after refinement), so 8
bits is fixed by the arithmetic, not by the cost.

## Where the 2,873 Toffolis are (innermost section, measured)

| stage | gates | share |
| --- | ---: | ---: |
| Horner row subtracts, both directions | 1,384 | 48.2% |
| Horner AND chains, both directions | 614 | 21.4% |
| table lookup and clear | 279 | 9.7% |
| un-denormalize (`right_rotate`) | 240 | 8.4% |
| denormalize (`left_rotate`) | 152 | 5.3% |
| normalize: encoder and x shift | 146 | 5.1% |
| phase | 0 | |

So Horner is 70% of CCX. Partial products, counted from the design
(`w0 28, w1 20, w2 12, w3 7`, `delta_bits 14`, shifts 8 / 8 / 5):

| stage | accumulator | multiplier | rows | bit-pairs | per row |
| --- | ---: | ---: | ---: | ---: | --- |
| `c2` (lowest) | 12 | 7 | 5 | 15 | 5,4,3,2,1 |
| `c1` | 21 | 12 | 14 | 102 | 12..1 |
| `p` (widest) | 29 | 21 | 14 | 203 | 21..8 |
| total | | | 33 | **320** | |

The lower triangle is already truncated: a term `mult[i] << (shift - m)` is
skipped when it lands above the accumulator, which is why the rows shrink from
21 pairs to 8. So 320 bit-pairs carry 1,998 CCX = 6.2 per pair, split as
1,384 for the subtracts (4.3 per pair, both directions) and 614 for the AND
chains (1.9 per pair, both directions).

Uncomputation is already the cheap kind for the Horner rows: they use
`init_and`/`iadd`/`del_and` with no reversed multiplier. The second table pass
is one `del_lookup`, which measures its ancillas, so it costs 25.

`binary_shift` needs `w0 >= 23` (the encoder borrows 23 scratch qubits).

---

# Where the cost is, and what to do about it

## Reference circuit (measured, exact)

`Q = 260`, `CCX = 7735` (static), `C = 7987.59`, `score = 2,076,774.2337`.
Error margin used: 0.477 of the tolerance `2^-24`.

Toffoli share of the compute half (the other half is the same, in reverse):

| stage | gates | share |
| --- | ---: | ---: |
| Horner, 3 steps (14-bit delta x 17-bit coef) | 1071 | 27.7% |
| `multiply_m` (22 x 28) | 1043 | 27.0% |
| `multiply_y0` (17 x 28) | 867 | 22.4% |
| `square` (17-bit y0) | 442 | 11.4% |
| denormalize (10 unary shifts) | 300 | 7.8% |
| normalize (10 unary shifts) | 120 | 3.1% |
| coefficient XOR + misc | 24 | 0.6% |

So the Newton step (square + multiply_m + multiply_y0) is 61% of the gates, and
Horner another 28%. Widths: `delta 14, coef 17, square 28, product 28, result 29`,
`output_bits = 40`.

## Width trimming alone does not work

`work/prec_search.py` builds circuits for reduced widths and checks the official
`fixed_point_model` over the whole domain. Every single-field reduction that
saves more than 2% breaks the tolerance:

| change | Q | CCX | score ratio | err/tolerance |
| --- | ---: | ---: | ---: | ---: |
| delta -1 | 260 | 7375 | 1.049 | 2.38 (fails) |
| coef -1 | 252 | 7125 | 1.120 | 5.31 (fails) |
| product -1 | 256 | 7445 | 1.055 | 3.44 (fails) |
| result -1 | 257 | 7471 | 1.047 | 2.19 (fails) |
| product -3 | 258 | 7645 | 1.020 | 0.79 (passes) |
| delta -3 | 260 | 7621 | 1.015 | 0.60 (passes) |

The reference is already near-minimal for its own algorithm. A large win needs a
different algorithm.

## The design to build

Published result for this task: a 256-entry QROM of piecewise-polynomial
coefficients replaces the whole Newton step, giving `Q = 155`, `CCX = 2543`,
score 431,442 (4.81x). The best public circuit is `Q = 62`, `C = 1514`.

My plan, from the arithmetic:

1. **Normalize** as the reference does: `s` leading zero pairs, `x_norm = x 2^(2s)`,
   `M = x_norm / 2^20` in `[1, 4)`. 10 flags.
2. **Address** the top 8 bits of `x_norm`. 256 entries, segment width `2^-6`.
   Below it, `delta` is the 14 remaining bits, weights `2^-7 .. 2^-20`.
3. **Coefficients**: cubic per segment, `y = a0 - delta(a1 - delta(a2 - delta a3))`.
   A cubic on a `2^-6` segment has worst relative error ~3e-10 at `M = 1`
   (quadratic would give 8.9e-7, too big). Fit each segment to minimise relative
   error, expand at the segment midpoint so the fit is centred, and check the
   coefficients keep the alternating sign pattern.
4. **Multi-scale widths are essential** (not uniform): `a0` needs ~26 bits, `a1`
   ~21, `a2` ~12. Uniform widths make the registers 4 x 26 = 104 qubits, which
   ruins `Q`. After each Horner step, truncate the accumulator below the scale the
   next multiply needs.
5. **QROM read** by unary iteration; uncompute by measurement (`HMR` plus
   conditioned `CZS`), not by running the read backwards.
6. **Denormalize** and apply the phase with `Z_POW`, dropping the low bits that
   sit below the tolerance (the reference leaves out 2).
7. **Uncompute** in reverse.

Estimated outcome: `Q` about 150-170, `C` about 2800-3300, so 3.9x to 5.0x.

## Three more cuts, measured and rejected

1. **Narrower row workspace**: `scratch` 28 -> 23 qubits cuts Q to 156, but the
   row subtract is `scratch[low:] from acc[low:]`, so a shorter workspace shortens
   the subtract and the library charges **more**: 2,957 CCX instead of 2,873.
   Score 499,000 against 495,267. Reverted; `scratch_bits` keeps `w0` as a floor.
2. **Fewer delta bits**: 13 instead of 14 puts the worst error at 8.61 of the
   tolerance (12 bits: 24.4). The delta range is at its floor.
3. **Radix-4 Booth on delta**: the digit set is {-2,-1,0,1,2}, so a window needs
   two masked copies of the multiplicand (magnitude 1 and magnitude 2), which is
   the same 2n AND gates as two 1-bit rows. The saving would come from one ripple
   per window instead of two, but only if the sign can ride on the adder's
   carry-in. `isub` has no carry-in, and a two's-complement operand leaves a +1
   correction per negative digit, which is another controlled increment of the
   same width. The net saving is about 50 CCX, not 550, so I did not build it.
4. **Deferred carry-outs are not exact**: a dropped borrow at bit 21 of `p` is
   2^-7 of a turn against a 2^-24 tolerance. The borrow has to ripple.

## The remaining 400 CCX, and why carry-save loses

The row ripple pays for `span` bits (28 for a `p` row) although only `n` (21) are
masked: 692 of the 1,384 subtract Toffolis are this overlap.

Measured on the smallest unit, three `p` rows against a carry-save compressor of
the same three rows (masked copies, in-place majority `CNOT, CNOT, CCX` per bit,
then two adds into the accumulator):

| unit | Q | CCX |
| --- | ---: | ---: |
| three ripple rows | 103 | 154 |
| carry-save of three rows | 143 | **149** |

The compressor saves 5 Toffolis and costs 40 qubits. At this operating point one
qubit is worth `C / Q` = 3,115 / 159 = **19.6 CCX**, so 40 qubits have to buy
~780 CCX to break even. A full 14-row tree would keep the reduced pair live for
the whole stage, about +58 qubits for perhaps 60 CCX.

The cause is that the library's subtract is 1 CCX per bit with no extra storage,
while a hand-built 3:2 compressor is also 1 CCX per bit but three fresh operands
wide. Ripple-into-the-accumulator is the cheapest structure once qubits are the
scarce resource, which they are here.

## What would actually close the gap

`Q` 159 against the benchmark's 155, and `C` 3,115 against 2,783. Both matter:
the 4 qubits are worth 2.5% and the 400 CCX another 12%. Every idea measured so
far trades qubits for gates at a rate worse than 19.6 CCX per qubit (carry-save
+40 Q for -5 CCX; a 512-entry table +256 CCX for one fewer Horner stage; a
quadratic +256 CCX per pass). The design is at the frontier of Q x C for this
library, and the next gain needs a smaller `y1` block (39 bits, of which 29 are
`p` and 10 are shift room), not a different adder.

## Levers still untried

* **One refinement pass at the end of the width search**: the two interact
  (refinement bought 2 bits of w2). A joint loop of cut-then-refine-then-cut
  would probably find one more bit, worth ~1%.
* **The shift of `y1` (392)**: the shift is by `s`, a 4-bit count, so 4 stages
  is already minimal; only a narrower register would help.
* **Live-register count**: the reference keeps all four coefficients live. One
  lookup loads them all for 254, so nothing is gained by loading them two at a
  time.
* Quadratic + wider QROM: measured, loses (see above).
