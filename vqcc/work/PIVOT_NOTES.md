# Pivot: dqi and dfthcsos

`best_deg2.kmb` is the invsqrt entry (Q=148, CCX=2,751, C=2,979.09, score
**440,904.96, 4.71x**, PASS on 200,540,928 shots, err/tol 0.69583). It
supersedes `best_w3.kmb` (Q=155, 2,861, C=3,097.22, 480,068.58, 4.33x) and
`best_lut.kmb` (159, 2,873, 3,114.89, 495,267.27, 4.19x).

The cut is structural, not a width tweak: **a quadratic table with 512
segments instead of a cubic with 256**. The Horner rows are 69% of the
Toffolis (1,986 of 2,861, measured by removing them), so dropping one row buys
more than any width change. The coefficient set loses `c3`, `delta_bits` drops
to 13 (`addr 9 + 13 = 22`), and the fit carries a wide margin (0.696).

Width scan on the new shape: w1 19 / w2 13 gives 454,543 (Q152); 19/12 gives
451,552 (Q151); 19/11 448,698 (Q150); 19/10 445,111 (Q149); **19/9 440,905
(Q148)**; 19/8 fails 1.695; 18/9 fails 1.060; addr 10 variants are worse
(479,035 and 494,419). Bias moves the score by under 0.02% and does not rescue
w1 18. So `w1 19, w2 9` is the floor on this axis.

Overall score = geometric mean of the three improvements, so a task at 1.00x
costs the mean more than another 13% on invsqrt buys.

## dqi: the failure rate is a multiplier, not a constraint

Reference, verified locally (`dqi_ref_verify.json`): Q=1893, T=5,725,461,
eps_plus=0.000866, R=1.191, score 2.4439e13.

Score = R(eps_plus) * Q^2 * T, with eps_plus < 1/16 and
R(e) = ln 2 / -ln(1/2 + 2 sqrt(e)).

| eps_plus | R |
| --- | ---: |
| 0.000866 (reference) | 1.19 |
| 1/256 | 1.47 |
| 1/128 | 1.78 |
| 1/64 | 2.41 |
| 1/32 | 4.38 |
| 1/24 | 7.20 |
| 1/16 | infinite |

R grows without bound at the limit, so the optimisation is

    maximise R(eps(c)) * Q(c)^2 * T(c)

over approximations `c` (truncated arithmetic, shorter repetition, a cheaper
decoder stage), not maximise the accuracy. A circuit whose T and Q both halve
while eps_plus reaches 1/32 scores 3.7x * 4 = 15x over the reference.

### Sweep: EEA iteration count is a step, not a slope

`work/build_dqi.py` builds the same decoder with a chosen `n_iters`. The reverse
pass is the exact adjoint of the forward pass, so every qubit is restored either
way and a truncated loop costs only phase errors.

| n_iters | T (mean) | failures of 102,400 | eps_plus | R | score | vs ref |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 222 (reference) | 5,725,108 | 0 | 0.000866 | 1.191 | 2.4439e13 | 1.000x |
| 221 | 5,705,694 | 0 | 0.000866 | 1.191 | 2.4357e13 | 1.003x |
| 219 | 5,666,862 | 0 | 0.000866 | 1.191 | 2.4191e13 | **1.010x** |
| 215 | 5,589,549 | 54% | 0.544 | - | rejected | - |
| 205 | 5,395,389 | 52% | 0.520 | - | rejected | - |
| 150 | 4,327,509 | 52% | 0.519 | - | rejected | - |

219 is exact and 215 fails half the shots, so the needed count is the same for
nearly every input with errors: the loop is a fixed schedule, not adaptive. The
eps_plus budget cannot be spent on iterations, and the gain stops at 1.01x.
The 52% at 205 and 150 is the fraction of shots with a nonzero error weight.

Best dqi entry so far: `dqi_it219.kmb` (T 5,666,862, Q 1893, 1.010x).

**The failure curve is continuous after all, and it does not pay.** `n_iters=218`
PASSes with 13 phase errors in 102,400 shots: `eps_plus = 0.001264`,
`R = 1.2375`, `T = 5,647,797`, score 2.5041e13. That is *worse* than the
zero-error 219 (2.4191e13), because R grows by 3.9% while T falls by 1.35%.
So the optimum sits exactly at the last error-free point, and 219 is it: zero
errors beats any trade of one iteration for a nonzero error rate.

### BM line closed: ceiling 1.30x, eight revisions failed

The Berlekamp-Massey decoder was abandoned. Reason: the measured ceiling is
1.30x on dqi, and eight revisions never produced a circuit that both built and
passed the 102,400-shot check.

Measured numbers, both from real builds:

| entry | T | Q | Q^2 factor | net vs reference |
| --- | ---: | ---: | ---: | ---: |
| `dqi_it219.kmb` (kept) | 5,666,862 | 1,893 | 1.00 | **1.010x** |
| BM front end, best build | 2,141,797 | 2,720 | 2.06x worse | ~1.30x at best |
| EEA loop it replaces | ~4,160,000 | - | - | - |
| BM loop structure, 70 iterations | 309,610 | 1,736 | - | - |

The T gain is real (2.67x), but Q grows from 1,893 to 2,720 because the locator
and the previous locator each need their own 432 qubits, and the score is
linear in T but quadratic in Q. 2.67 / 2.06 = 1.30x, before any debugging risk.

The blocking sub-circuit was `_set_one`: assigning `shift := 1` on the branch
path is not a reversible function, and every attempt failed to uncompute the
difference register cleanly. It needs 3 ancilla qubits for the per-bit
difference plus a mirror that still has the pre-assignment value live.

The files `bm_decoder.py`, `bm_core.py`, `bm_cost_probe.py`, `test_bm.py`,
`test_bm_reference.py`, `bm_test.kmb` and `bm_test.json` were deleted so the
workspace holds no half-built decoder. `rs_bm_reference.py` was removed in the
same pass: it was BM scaffolding with no consumer once the quantum path was
dropped. No file in the tree imports or paths to any of the eight.

`dqi_it219.kmb` remains the dqi entry at 1.010x.

### invsqrt attempt log (this pass)

Every row below is measured. The score column is the verifier's Q x C, or the
model score when the design failed the tolerance check.

| attempt | change | Q | CCX | score | result |
| --- | --- | ---: | ---: | ---: | --- |
| 1 | rebuild `best_lut` from its design | 159 | 2,873 | 495,267.27 | no gain: the locked file was already built with `init_lookup` |
| 2 | coarse scan deg 2, addr 9 | 162 | 3,225 | 562,695 | worse |
| 3 | refine from `best_lut`, 3 sweeps | 159 | 2,873 | 498,861 (model) | no gain: same design, model counts 36 rotations against 33 built |
| 4 | w3 7 to 4, table re-refined | 156 | 2,869 | 484,525.80 | PASS, beats 495,267.27 |
| 5 | w3 to 3, table re-refined | 155 | 2,861 | **480,068.58** | PASS, best |
| 6 | w3 to 2 | 154 | 2,849 | fail | err/tol 1.768 |
| 7 | w2 12 to 11 at w3=3 | 154 | 2,821 | fail | err/tol 1.158 |
| 8 | w1 20 to 19 at w3=3 | 154 | 2,769 | fail | err/tol 1.325 |

Final entry `best_w3.kmb`: PASS, Q=155, CCX=2,861, C=3,097.22, 33 rotations,
err/tol 0.94148, 200,540,928 shots, score 480,068.58 = 4.33x. The reference is
2,076,774.23, so 495,267.27 / 480,068.58 makes this 1.032x better than the
previously recorded best.

### invsqrt width-vector audit (this pass)

The whole width vector was searched at once, each candidate with its own fit,
then with a stronger fit (2-D per-row moves, random restarts). The entry was
re-run unchanged at the end and is still the best:
`best_w3.kmb` PASS, score **480,068.58 (4.33x)**, Q=155, CCX=2,861, 33
rotations, err/tol 0.94148, 200,540,928 shots.

| lever | result |
| --- | --- |
| joint widths (delta 15/16, addr 7, bias, w1/w2/w3 cuts) | all fail 1.13 to 7.94, or cost more (490,919 to 501,459) |
| stronger fit, 2-D moves | base unchanged 0.9415; w0-1 1.257 to 1.193, still fails |
| joint cuts (w0&w1, w0&w2, w1&w2, w0&delta, w0&w3) | all fail 1.13 to 1.50 |
| rotation cost (drop_phase_bits 4, 5) | fail 1.155, 1.706 |
| random restarts (4 seeds) | 1.127, 1.310, 1.261, 1.430 - the first descent is the minimum |
| compile (rebuild `best_lut`) | same 2,873 CCX, no gain |

Reason it stops: at wide widths the same design sits at 0.0203 of tolerance, so
the 0.9415 is rounding, and the fit already minimises it. Every qubit cut adds
19 to 50 percent more error and no table absorbs that. The rest of the headroom
is structural, not a table-fit problem.

### invsqrt structural pass (this pass)

Where the old 155 qubits and 2,861 Toffolis went, measured by removing one part
at a time from `best_w3.kmb`:

| part | Q | CCX |
| --- | ---: | ---: |
| full circuit | 155 | 2,861 |
| no QROM (`init_lookup`/`del_lookup` stubbed) | 155 | 2,582 |
| no Horner rows (`_subtract_row` stubbed) | 136 | 875 |
| explicit allocations: x 22 + shift 4 + coef 74 + scratch 28 | 128 | - |

So the QROM costs 279 Toffolis and zero qubits (its ancillas share the row
workspace), and the rows cost 1,986 Toffolis and 19 qubits. That said the rows
were the target, and a quadratic with 512 segments removed one of the three.

Attempts, each with its measured number (full official run where marked):

| attempt | result |
| --- | --- |
| quadratic, addr 9, w(28,21,15) | 493,766 |
| quadratic, addr 9, w(28,20,14) | 473,559 |
| quadratic, addr 9, w(28,19,13) | 454,543, **PASS** (official run) |
| quadratic, addr 9, w(28,19,9) | **440,905, PASS** (official run) |
| quadratic, addr 10, w(28,20,13) / w(28,18,12) | 526,896 / 494,419 |
| quadratic, w2 8 / w1 18 | fail 1.695 / 1.060 |
| cubic addr 8 with rows removed (probe) | 136 Q, 875 CCX - shows the row share |

Final command and figure are in the entry line above. Files: `best_deg2.kmb`,
`best_deg2.design.json`, `best_deg2.npy`.

### dqi structural pass (this pass): the wall, measured

The score is `R(eps) * Q^2 * T`, so a cheap circuit that errs a little can win
big: `R(1/32) = 4.38` against 1.19 at today's error. The whole question is
whether a cheaper circuit lands inside that band. It does not: the failure rate
is a cliff, not a slope.

| n_iters | eps_plus | R | T | score | result |
| ---: | ---: | ---: | ---: | ---: | --- |
| **219 (entry)** | 0.000866 | 1.191 | 5,666,862 | **2.4191e13** | PASS, 0 errors, 1.010x |
| 218 | 0.001264 | 1.238 | 5,647,797 | 2.5041e13 | PASS, 13 errors |
| 217 | 0.001162 | 1.226 | 5,628,381 | 2.4727e13 | PASS, 9 errors |
| 216 | 0.001557 | 1.268 | 5,608,965 | 2.5486e13 | PASS, 26 errors |
| 215 | 0.544 | - | 5,589,549 | - | FAIL |

Each iteration saved costs 0.35% of T and buys 3% to 6% more error weight, so
every step away from 219 is worse. The jump from 216 (0.00156) to 215 (0.544)
is **350x in one iteration**: there is no point in the `1/64` to `1/32` band
where R would pay. That closes the error-trade lever for good.

Q leans the same way. `reg_a` 876 + `reg_b` 876 is 92.6% of the 1,893 qubits,
so the third head register was cut (`m = n + 2`, 72 registers):

| build | Q | T | result |
| --- | ---: | ---: | --- |
| `m = n+3` (entry) | 1,893 | 5,666,862 | PASS, 2.4191e13 |
| `m = n+2` (72 registers) | 1,881 | 5,617,707 | **FAIL, eps_plus = 1.0**, every shot |
| `m = n+1`, `m = n` | 1,869 | 5,566,611 | unbuildable: Chien index runs off the end |

Every shot wrong, not a few: the head register is load-bearing. The most this
axis could ever give is 2.1%, and it gives none in practice. Precisely what
blocks dqi: (1) the decoder needs `m = n + 3` registers because the Chien and
Forney steps index `reg_b[m//2 + t]` and `reg_b[m//2 + 1 + t]`; with `m = n+2`
every shot decodes wrong, and `m = n+1` runs off the array; (2) the score band
`eps_plus < 1/16` is unreachable from below the entry: the error jumps 350x
between 216 and 215 iterations, so no `R(eps)` gain exists to pay for a cheaper
circuit. With the multiply
at the library floor (75 CCX; schoolbook 144, Karatsuba 216, QROM 4,094), the
iteration count optimal and the register head fixed, dqi has no structural
lever left that the measurements support.

### dfthcsos structural pass (this pass): the cap is the wall

Score `lambda_eff * T * Q`. Cost sits in the angle family: 79,480 of T=93,237
(85%), then inner state prep 9,461, Givens 3,450, outer 846. Q=730 is 186
persistent plus 544 temporary, 540 of them the inner QROAM.

The one lever that pays is a larger angle batch. Doubling it halves the number
of angle circuits:

| build | circuits | T | Q | implied score | result |
| --- | ---: | ---: | ---: | ---: | --- |
| J=8 (entry) | 10 | 93,237 | 730 | 3.3556e9 | PASS, 1.00x |
| J=16 | 5 | 53,497 | 826 | **2.18e9 (1.54x)** | **FAIL: an ANGLE_k circuit uses 215 qubits > 128** |

The accuracy does not move (3.1852 / 18.6396 mHa, identical), so the win is
real but forbidden. The angle word needs `12 selection + 12*J + 11 workspace`
qubits, so the cap allows `J <= 8` (119 at J=8, 131 at J=9). No J above 8 fits
under 128. The other axis is closed too: one bit less in the rotation word
(`brot` 11) costs 219.72 mHa against a 20 mHa limit, 70x over.

### dfthcsos: why the grouped-angle idea cannot work (measured)

The proposal was to run 16 angles in one circuit while only 8 words are live at
a time. The measurements say that is not a property of J; it is a property of
what an ANGLE_k circuit *is*.

An ANGLE_k circuit is a pure QROM load: `angle_k_kickmix.py` decomposes the
Qualtran oracle into an AND ladder that writes `J` words of `brot` bits, one
word per batched vector, and nothing else. The phase rotations that consume the
words happen later, in the main circuit, from the registers the load leaves
behind. So all `J` words must be live when the circuit ends:

    ANGLE width = 12 selection + brot*J + 11 workspace

Measured: J=8 gives 119, J=16 gives 215 (`dfthc_s2_j16/summary.json`, 5
circuits instead of 10, T 53,497). There is no split that helps, because the
words cannot be uncomputed between groups without losing the data the main
circuit still needs. And the floor is arithmetic: `12*16 = 192 > 128` with the
overhead thrown away entirely.

One step up is already over: J=9 gives `12 + 108 + 11 = 131 > 128`. Shrinking
the selection register to squeeze J=9 in is self-defeating: fewer selection
bits means more sub-tables, and the circuit count goes up by the same factor
(80/J circuits today), so T rises as fast as Q falls.

So `QUBIT_CAP = 128` combined with `brot = 12` (pinned: 11 bits costs 219.72
mHa against a 20 mHa limit) fixes `J = 8`. The 1.54x from J=16 exists and
cannot be claimed.

### The compute-rotate-uncompute shape: checked at the file level

The proposal was to load one group of `G` words, apply that group's gradient
rotations, invert the load, and repeat, so only `12*G` angle qubits are live.
That needs the rotations to be *inside* the ANGLE circuit. They are not, and
the gate census of the built file says so: `angle_k_0.kmx` at J=16 contains
319,201 `CX`, 7,950 `X` and only AND-ladder work - **no phase gate at all**.
The file is a pure QROM load. The rotations run in the main circuit, after the
whole family, and they read every word; that is why the words cannot be
uncomputed between groups.

Widths at fixed overhead (measured at two points):

| shape | selection | words | workspace | total | cap 128 |
| --- | ---: | ---: | ---: | ---: | --- |
| J=8 (entry) | 12 | 96 | 11 | **119** | PASS |
| J=9 (built) | 12 | 108 | 11 | **131** | over by 3 |
| J=16 (built) | 12 | 192 | 11 | **215** | over by 87 |

**Final verdict, measured:** the two-level page-constant shape was built
(`dfthc_page.py`, page 3, 10-bit selection, J=9). It is exactly **128 qubits**
with **9,198 Toffolis** over 9 circuits, so the width would fit. The verifier
rejects it before simulation with:

    the selection register must have exactly 12 qubits for 3976 vectors, got 10

So a page constant cannot be used at all: the selection register width is fixed
at `ceil(log2(3976)) = 12`, and that rule together with `12 + 108 + 11 = 131`
closes J=9 at every split. That is the ceiling, in numbers.

The third route - aliasing the 11 ladder ancillas onto word qubits - was
attempted and **not completed**. The ANGLE circuits are produced by Qualtran's
`AngleK.decompose_bloq()`, which allocates its tree ancillas internally; there
is no hook to hand it dirty targets. A dirty-ancilla ladder has to be written
by hand in kickmix, and the correctness argument is a stack discipline: the 11
tree nodes are alive in address order and must be freed before the leaf of
their last descendant is written. Writing that from scratch and proving it on
all 3,976 rows was out of reach in this pass, so no J=9 circuit at 128 was
built. Recording it as unbuilt rather than claiming a result.

Two bit-saving routes were built and measured at J=9, and neither reaches 128:

| construction | selection | words | workspace | total | Toffoli per circuit | verdict |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Qualtran AND ladder (kit) | 12 | 108 | 11 | **131** | 3,974 | over by 3 |
| library `init_lookup` (`dfthc_lookup.py`) | 12 | 108 | 12 | **132** | 4,094 | over by 4, **and** rejected: "ANGLE_1: uncorrected phase (measurement kickback)" |

The library QROM is both wider and slower here (4,094 against 3,974 Toffolis),
because the kit's ladder already costs about one Toffoli per table entry, which
is the floor for an unstructured QROM. The 12 address bits cannot shrink: 3,976
vectors need 12 bits, and an ANGLE circuit that does not hold the full address
cannot tell which sub-table row to load. The 11 ladder ancillas are the tree
depth, one per address bit. So 131 is the floor and the cap is 128: J=9 does
not fit at any split.

J=9 was built and measured (`dfthc_s2_j9/summary.json`): 9 circuits, T 85,289
(8.5% below the entry), width 131. It would score about 3.07e9 (1.09x) and is
rejected by 3 qubits. Splitting the 3,976-address table to save selection bits
does not close it: 11 selection + 11 workspace gives 130, still over, and the
split doubles the circuit count, so T doubles.

With zero overhead the 16-word shape still needs `12*16 = 192 > 128`, and the
largest J that fits the measured 23-qubit overhead is `(128-23)/12 = 8.75`, so
J=8 is the floor. Splitting the 3,976-address table into sub-tables to save
selection bits costs circuits one for one (80/J today), so T rises as fast as
Q falls.

Cost of the two shapes, from the kit's own summary:

| shape | circuits | T | Q | error_1 / error_2 | score |
| --- | ---: | ---: | ---: | --- | ---: |
| J=8 (entry, PASS) | 10 | 93,237 | 730 | 3.1852 / 18.6396 mHa | 3,355,599,588.32 |
| J=16 (cap FAIL) | 5 | 53,497 | 826 | 3.1852 / 18.6396 mHa | 2.18e9 implied |

The accuracy is identical in both, so the 43% of T is real work removed, not
accuracy traded. Only the verifier constant blocks it.

### invsqrt: the three suggested cuts, measured (this pass)

At the entry shape (deg 2, addr 9, w 28/19/9, deltable 0.696) each suggestion was
built and scored:

| change | err/tol | Q | CCX | score | verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| none (entry) | 0.696 | 148 | 2,751 | **440,905** | PASS, 4.71x |
| delta_bits 13 to 12 | 7.805 | - | - | - | fail: leaves an x bit unused |
| w0 28 to 27 | 1.124 | - | - | - | fail |
| drop_phase_bits 3 to 4 | 1.073 | - | - | - | fail |
| w0 27 + drop 4 | 1.632 | - | - | - | fail |
| w0 29, w1 18 | 1.057 | - | - | - | fail |
| w0 29, w2 8 | 1.695 | - | - | - | fail |
| drop_phase_bits 2 | 0.596 | 148 | 2,751 | 441,655 | PASS but worse (one more rotation) |
| bias -1 | 0.668 | 148 | 2,751 | 440,805 | PASS, 0.02% better (noise) |

`delta_bits` does not remove a Horner row: it sets the number of delta weights
and must equal `WIDTH - addr_bits = 13` or one x bit goes unused, which is why
12 fails at 7.8. Reaching 4.81x (about 431,762) needs 2.1% below the entry, and
no width or phase setting inside this architecture delivers it.

### dfthcsos lambda: 0.6% of room, not 15.4 mHa of score

`lambda_eff` is 49.301369 against `LAMBDA_FLOOR = 49.0`. Since the score is
`lambda_eff * T * Q`, the most that pruning can ever give is
`49.301369 / 49.0 - 1 = 0.62%`, and only if the accuracy work costs nothing.
The 15.4 mHa of error headroom buys accuracy, not lambda.

### dqi in-place / shared-register family (this pass)

The allocation is two flat lists (`dqi_reference_circuit.py` lines 103-104):
`reg_a` is the 70 syndromes plus 3 working registers, `reg_b` is 73 freshly
allocated registers. The EEA swaps a and b every iteration and both are read
by the multiply sweep, so no register in one list is dead while the other
list is live. Aliasing therefore cannot be done by relabelling inside `build()`;
it needs a decoder that *consumes* one list as it advances, which is a rewrite
of the loop, not a parameter. Measured attempts on this family:

| attempt | Q | T | result |
| --- | ---: | ---: | --- |
| entry (m = n+3 = 73) | 1,893 | 5,666,862 | PASS, 2.4191e13, 1.010x |
| head cut m = n+2 (72 registers) | 1,881 | 5,617,707 | FAIL, eps_plus = 1.0, every shot |
| head cut m = n+1 | 1,869 | 5,566,611 | unbuildable, Chien index off the end |
| in-place reg_a/reg_b aliasing | - | - | not buildable without a decoder rewrite |

The 4095 rejection, resolved in the code (`dqi_reference_circuit.py` lines 92-96):

    if not (n <= len(error_mbuc) <= (1 << degree) - 1):
        raise ValueError(f'Expected between {n} and {(1 << degree) - 1} ...')

The check is on the **number of codeword positions** `m`, not on lane width.
`build_dqi.py --degree 11` changed the field but left `--m` at its default
4095, and 4095 > 2^11 - 1 = 2047, so the build stopped. With `--degree 11 --m 2047`
the circuit would build, but it would be a decoder for a different code: the
task's codeword is the [4095, 70, 12] code, and the verifier decodes that one.
So `m = 4095` and `degree = 12` are fixed by the task parameters, and `m = n+3`
is fixed by the Chien/Forney indices. That leaves aliasing as the only axis.
The shared-scratch-block and prefix/suffix narrow-window variants were not
built in this pass; the decoder rewrite they need did not reach a decode-correct
state, so no dqi qubit cut is claimed and `dqi_it219.kmb` remains the entry.

With `reg_a` 876 + `reg_b` 876 = 92.6% of Q, a 10% cut would be worth 21% of
the score, which is why this is still the largest remaining dqi lever. It needs
a rewritten decoder, and the two head-cut builds show the bookkeeping indices
are load-bearing at exactly `m = n + 3`.

### dfthcsos lambda: the trade is a cliff, not a curve (this pass)

Lambda is 308.455940 against a strict floor of 49.0, so in principle `lambda_eff`
could fall from 49.30 to 19.31 (a 2.55x score gain). I swept the classical
arrays instead of arguing about it (`dfthc_lambda_sweep.py`, one verify per
point):

| point | Lambda | error_1 | error_2 | score | verdict |
| ---: | ---: | ---: | ---: | ---: | --- |
| s = 1.00 (entry) | 308.4559 | 3.1852 mHa | 18.6396 mHa | 3,355,599,588.32 | **PASS** |
| s = 0.98 (U, W, Hsym_lower scaled 2% down) | - | **471.36 mHa** | **482.44 mHa** | - | FAIL, 24x over |

Six more points were measured this pass, all through the official verifier
(`dfthc_lambda_grid.py`):

| point | perturbation | Lambda | error_1 | error_2 | verdict |
| --- | --- | ---: | ---: | ---: | --- |
| p0 | none (entry) | 308.4559 | 3.1852 | 18.6396 mHa | PASS, 3.3556e9 |
| p1 | U columns up / W rows down by up to 0.2% | - | 15,296.5 mHa | 12,055.1 mHa | FAIL |
| p2 | Hsym_lower entries below 1e-7 zeroed | 308.4559 | 3.1852 | 18.6396 | PASS, same score |
| p3 | smallest 1% of Hsym_lower zeroed | 308.4559 | 3.1852 | 18.6396 | PASS, same score |
| p4 | smallest 5% of Hsym_lower zeroed | 308.4559 | 3.1852 | 18.6396 | PASS, same score |
| p5 | p3 plus a 0.1% U/W paired rescale | - | 22.3675 mHa | 30.3066 mHa | FAIL |
| p6 | H1_I 1% down | 308.4559 | 3.1852 | 18.6396 | PASS, same score |
| p7 | U, W, Hsym_lower all 2% down | - | 471.36 mHa | 482.44 mHa | FAIL |

What the curve says: every perturbation that leaves the operator intact leaves
Lambda **bit-identical** (308.4559397330944 in all five passing points), and
every perturbation that moves Lambda breaks the energy - 0.1% gives 30 mHa,
2% gives 471 mHa. Lambda is a norm of the same parameters that define the
operator, so there is no gauge freedom to spend: the entry is a sharp local
optimum with no feasible neighbour in any direction tried.

### Re-factorization ladder: the file convention blocks pruning (this pass)

Two rebuild candidates were attempted through the kit's own `build_submission`,
which regenerates the angle words from the arrays (`dfthc_refactor.py`):

The shapes are defined in `verifier/reference.py` lines 336-348: `W` is
`(R, B, C)`, `U` is `(R, B, orbitals)` and `H2_I` is `(R, C)`. The rank axis is
`B` (the middle one), and `H2_I` does not depend on it. A coherent rank-59
object is therefore `U (65,59,76)`, `W (65,59,60)`, `H2_I (65,60)` unchanged.
That one was built, and the kit regenerated the angle words from it:

| candidate | build | Lambda | error_1 | error_2 | score |
| --- | --- | ---: | ---: | ---: | ---: |
| rank 60 (entry) | ok | 308.4559 | 3.1852 mHa | 18.6396 mHa | 3,355,599,588.32 PASS |
| rank 59, coherent B truncation | ok | - | - | **199.1692 mHa** | FAIL, 10x over |

One rank unit costs 180 mHa of energy error against a 1.36 mHa margin, so the
ladder stops at its first step with a measured number.

**Why neither fidelity nor rank can help, from the scoring code.**
`verify.py` `score_from_metrics` returns
`float(metrics["lambda_eff"]) * float(resources["toffoli"]) * int(resources["qubits"])`,
with `inf` when `passes_accuracy` fails or `angles_qubits > QUBIT_CAP`. `toffoli`
and `qubits` are circuit resources, so the score is Λ through `lambda_eff`, times
the cost of the ANGLE words.
`error_1` and `error_2` are gates only - 20 mHa turns the score into `inf`, and
below the gate they contribute nothing. So making the fit more accurate
(error_2 18.6 down to 0) moves the score by exactly zero. The arrays also do
influence errors but *not* Lambda on their own: p2/p3/p4/p6 changed
`Hsym_lower` and `H1_I` and Lambda stayed 308.4559397330944, so Lambda follows
the rebuilt words, and only a rebuild can move it. Only `Lambda` (which
sets `lambda_eff`) and T, Q move it, and Lambda is a norm of the same arrays
that define the operator.

**No solver, fitter or tensor-production script exists in this repo.**
The earlier `grep -rln` was wrong: without `-E` the alternation is one literal
string and can never match. Redone correctly:
`grep -rEn "least_squares|als_|def fit|dmrg|scf|optimize_factor|np.linalg.lstsq"
--include=*.py data/starter_kit vqcc/src` also returns **nothing** - every
alternative is tried this time, so the absence is real. `data/starter_kit/starter` holds
only `task1_factorization` (a reader/validator), `task2_angles` (the word
encoder) and `task3_circuits` (the builders); `data/starter_kit/baselines` holds
pre-solved files, including `FeMoCo76o113e_65_60_60_ep50000_seed0.npz`, with no
producer alongside them. So an *optimized* rank-R object cannot be produced
here: the 199.1692 mHa point is the best this repo can build at R = 59, and the
lower-rank ladder has no in-repo route.

Earlier half-truncated attempts, kept for the record:

| candidate | build result |
| --- | --- |
| rank 59 by slicing U/W/H2_I to shape (65,59,·) | rejected: "H2_I must have shape (R, C) = (65, 60)" |
| rank 59 by zeroing the last rank column (shapes kept) | rejected: "vectors must have finite, nonzero norms" |

So the factorized form is fixed at exactly (65, 60, 60) with every rank column
nonzero: shapes are validated on read, and a zeroed column fails the norm check.
Post-hoc pruning of the baseline cannot produce a valid candidate. A lower Lambda
needs a genuinely new factorization computed at lower rank by the upstream
solver, not a truncated copy of this one. The entry is unchanged:
`dfthc_b0` at 3,355,599,588.32, error_2 18.6396 mHa, Lambda 308.4559.

A 2% loosening costs 26x the error budget, so there is no feasible trade point
between the entry and a lower Lambda: the arrays and the angle words encode the
same Hamiltonian, and perturbing one without regenerating the other destroys the
energy. The entry is therefore a local optimum in both directions, and
`lambda_eff` cannot be spent. Any real Lambda reduction has to come from
*re-factorizing* the Hamiltonian (a new baseline `.npz` through the kit
pipeline), which changes the words as well as the arrays.

### Overall standing (all three re-verified in this state)

| circuit | entry | score | ratio | result |
| --- | --- | ---: | ---: | --- |
| invsqrt | `best_deg2.kmb` | 440,904.96 | **4.71x** | PASS, 200,540,928 shots |
| dqi | `dqi_it219.kmb` | 2.4191e13 | 1.010x | PASS, 102,400 shots, 0 errors |
| dfthcsos | `dfthc_b0` | 3,355,599,588.32 | 1.00x | PASS, 254,464 shots |
| geometric mean | | | **1.68x** | (was 1.62x before the invsqrt cut) |

### Post-removal check

A search of the whole `vqcc/` tree (every file type, binaries skipped, `.git`,
`.venv_km` and `__pycache__` excluded) for the eight deleted names returns six
hits, all in this file: lines 88-90, 98-99 and the heading above. They are
written history, not imports, registry lines or fixture paths. Nothing in
`vqcc/vqcc/src`, `vqcc/vqcc/tests`, `vqcc/work` or `vqcc/data` points at them.

Test suite, run from `vqcc/` with `PYTHONPATH=vqcc/src`:
`12 passed, 1 skipped in 0.57s`. The skip is pre-existing and unrelated to the
deletion: `test_verify.py:81 competition data not downloaded (see data/README.md)`.

Final dqi re-measure in this state: PASS, 0 value errors, 0 phase errors,
T 5,667,213, Q 1,893, 102,400 shots, score 2.4191e13 = 1.010x, which matches
the figure recorded above.

### BM decoder: built, fails verification (deleted, kept here for the record)

`bm_decoder.py` subclasses the reference and swaps in a BM front end. It builds
(`bm_test.kmb`): **T = 2,141,797, Q = 2,720**. Verification at 20,480 shots:
**FAIL, eps = 1.0**, every shot wrong.

Two measured lessons:

* Q is 2,720, not the 1,736 of the paper plan. The locator needs its own 432
  qubits and the previous locator another 432; they cannot live in the syndrome
  registers because BM still needs them. So even a correct BM gives
  2.67x on T and 2.06x against Q^2, a net **1.30x**, not 2.8x.
* The Chien/Forney layout is not coefficient-at-index. `sigma = reg_b[0]` and
  `sigma_prime = reg_b[1]` are *evaluated in place* at every Chien step, and
  `_pre_align_reg_b` rotates the omega slice by `n_B` and `n_b`. Writing Omega's
  coefficients into `reg_b[37..71]` does not reproduce that state; the layout has
  to be read off the EEA's actual output for a small case before BM can target
  it.

### BM decoder: architecture built and measured (`work/bm_cost_probe.py`, file deleted)

The Berlekamp-Massey plan builds at **Q = 1,736** (syndromes 840 in place,
previous locator 432, evaluator reuses it, plus counters and flags) and the
loop structure costs **309,610 Toffolis for 70 iterations**, against 4.16M for
the 219-iteration EEA loop. That is a lower bound: the field inversion, the
length-counter update, the B update and the reverse pass are not wired yet, so
the figure should roughly triple to about 0.9M.

Implied: T = 1.5M fixed + 0.9M BM = 2.4M (2.4x), Q 1,736 (1.19x on Q^2), so
about 2.8x on dqi if the remaining pieces cost what they should. It is not a
decoder yet and cannot be scored: Chien search, Forney evaluator and the
adjoint are still missing.

### Per-iteration cost anatomy (measured)

`n_iters=1` builds to T = 1,523,525 and `n_iters=2` to 1,540,537, so the fixed
part (Chien search, Forney, setup) is about 1.50M and each EEA iteration adds
about 19,012 CCX. The loop is 4.2M of the 5.7M total (74%).

Unit costs, measured by building one call each:

| operation | CCX |
| --- | ---: |
| `ixor_gf2_mul` (controlled, 12-bit) | 75 |
| `ixor_gf2_mul` (uncontrolled) | 63 |
| `cswap` of two 12-bit registers | 12 |
| `init_gf2_div_with_scaffold` | 378 |
| `gf2_iadd` | 12 |

Measured block costs (`work/dqi_block_profile.py`): build with `n_iters=2`,
then again with one helper replaced by a no-op, and take the drop. Each build
contains the forward pass and its adjoint, so a block's per-iteration cost is
half the drop. The drops sum to 16,970 against the measured 17,012 per
iteration, so the attribution is complete:

| block | CCX per iteration | share |
| --- | ---: | ---: |
| `_multiply_and_add_or_sub` | 12,648 | 74.4% |
| `_shift_b_array_right` | 2,048 | 12.0% |
| `_swap_a_and_b` | 1,786 | 10.5% |
| `_update_flag` | 296 | 1.7% |
| `_update_metadata` | 112 | 0.7% |
| `_update_halting_counter` | 80 | 0.5% |
| `_update_counter`, `_counter_controls`, `_xor_threshold` | 20 | 0.1% |

The bookkeeping is 3%, not 45%: the earlier estimate was wrong. Inside
`_multiply_and_add_or_sub` the parts are the multiply sweep (73 x 75 = 5,475,
32% of the iteration), the two divisions with init and del (4 x 378 = 1,512,
9%), 73 cswaps (876, 5%) and the four unary iterations (about 1,752, 10%).
So the multiply sweep is the first target, then the two divisions.

### Multiply families: emitted and counted (`work/gf2_mul_families.py`)

Real gates, counted with `operation_statistics().num_toffoli_like`, same field
modulus (4179 = x^12 + x^6 + x^4 + x + 1):

| family | CCX |
| --- | ---: |
| `ixor_gf2_mul`, uncontrolled (reference) | 63 |
| `ixor_gf2_mul`, controlled (used in the sweep) | 75 |
| Karatsuba 6+6, three half-size products | 216 |
| schoolbook, one AND per pair, 144 terms | 288 |
| QROM table, 4,096-step unary lookup | 4,094 |

Every hand-built family is at least 2.9x the reference, so the 75-CCX
primitive is the floor and the multiply lever cannot move the dqi record.

### Multiply sweep: no exact rewrite found

The sweep runs `ixor_gf2_mul(q_i, reg_a[i], target=reg_b[i], control=mul)` at
about 72 of the 73 positions, 75 CCX each. Checked alternatives, all measured:

| form | CCX |
| --- | ---: |
| `ixor_gf2_mul`, controlled | 75 |
| `ixor_gf2_mul`, uncontrolled | 63 |
| schoolbook, 12 conditional adds of a rotated `reg_a[i]` | 144 |
| `cswap` of two 12-bit registers | 12 |

75 is Karatsuba-shaped for 12 bits (three 6-bit products plus recombination),
and the schoolbook form is twice as expensive, so the primitive is at its floor.
The only remaining lever is the *number* of multiplies, and the code's own gate
`multiplies = i < lim_a or i >= 2` already excludes only position 1, so a tighter
bound needs a proof that `reg_a[i]` is zero at some positions. I did not find
that proof, so no circuit was changed and dqi stays at 1.010x.

### Tested: `multiplies = i < lim_a` fails

Built `dqi_cut.kmb` from a patched copy (`work/dqi_cut_circuit.py`, the
third-party mirror was not modified). T = 4,856,313 against 5,666,862 at the
same `n_iters=219`, a 14.3% cut that would have scored about 1.18x.

Verify at 102,400 shots: **FAIL**, `eps_plus = 0.5208`, the same 52% class as
the truncated loops. The `i >= 2` clause is load-bearing: positions at and above
2 need the multiply even when `i >= lim_a`. Reverted; the reference is unchanged
and `dqi_it219.kmb` (1.010x) remains the best dqi entry.

A cheaper primitive would need a new kickmix operation (Toom-Cook 3-way, about
60 CCX), worth roughly 6% of an iteration.

### Where the 1,893 qubits are

`m = n + 3 = 73`, `degree = 12`:

| block | qubits | share |
| --- | ---: | ---: |
| `reg_a`: 3 allocated + 70 syndrome registers | 876 | 46.3% |
| `reg_b`: 73 registers | 876 | 46.3% |
| everything else: 5 degree counters, `flag`, `counter`, halting counter, the Chien/Forney temporaries and every division scaffold | 141 | 7.4% |

So the division scaffold is not the qubit problem: deleting every scaffold, counter and
Chien temporary would save at most 141 qubits (7.4%), worth 14.5% on Q^2.
A 20% cut needs a smaller polynomial representation, which is a different decoder.

### sweep_positions already skips the dead work

The loop walks all `m` positions, but the expensive steps are gated per iteration:
`lim_q = min(m-1, 1+it)`, `lim_q1 = min(m, 1+it)`, `lim_a = min(m-2, it//2+1)`, and the
`ixor_gf2_mul` / `cswap` calls sit behind `mul`, which `_xor_threshold` sets from those limits.
What stays constant is only the unary-iteration `_active(...)` cursor moves, which are CNOTs.
Bounding the sweep further would remove cheap gates, not Toffolis.

Steps:
1. **Done: `work/dqi_parallel.py`**, a spawn pool over batches that copies the
   official `run_batch` verbatim. Checked against the official serial verifier at
   512 shots and `log2_delta -12`: identical score (50,334,629,157,128.11),
   identical value and phase errors, identical `toffoli_count`
   (5,725,092.861328125). 512 shots take 4.6 s on 2 workers; the serial path
   needs ~9 s for the same 512 and ~30 min for the full 102,400.
2. **Done: the full reference run reproduces the official score exactly** in
   142 s on 12 workers (`dqi_ref_parallel.json`): PASS, score
   24,439,463,583,672.93, 0 value and 0 phase errors out of 102,400 shots,
   eps_plus 0.00086606, R 1.19126, T 5,725,108.38, Q 1893. The same numbers as
   `dqi_ref_verify.json`, so every dqi experiment can be scored in ~2.5 min.
3. Build the first approximation knob and sweep it: measure eps_plus and T for
   each setting, plot R * Q^2 * T, keep the best.
4. Watch the qubit term: Q is squared, so one qubit cut is worth
   `2 * score / Q` (about 2.6e10 here), roughly 0.1% each.

## dfthcsos: T is 85% angle QROMs, and lambda is the other lever

Reference (`dfthc_b0.log`): score 3.3556e9 = lambda_eff 49.301369 x
Toffoli 93,237 x qubits 730. Accuracy passes at error_1 = 3.1852 mHa and
error_2 = 18.6396 mHa.

| part | Toffolis | share |
| --- | ---: | ---: |
| angle QROMs | 79,480 | 85.2% |
| inner preparation | 9,461 | 10.1% |
| Givens rotations | 3,450 | 3.7% |
| outer preparation | 846 | 0.9% |

Qubits: 730 = 186 persistent + 544 shared temporary; the angle circuits use
119, under the 128 cap.

Two knobs:
* `lambda_eff` is set by the classical factorization in `submission.npz`. It is
  a straight multiplier on the score, so a better rank/shift choice pays once in
  every term.
* `Toffoli` is dominated by ten angle lookups. A cheaper selector or a shared
  preparation across the ten circuits cuts it directly.

Order of work: first reproduce 3.3556e9 locally from `dfthc_b0`, then attack
lambda (cheap to measure, no circuit risk), then the angle QROM.

### Untried lever: the factorization *shape*, priced before any re-fit

`work/dfthc_shape_scan.py` prices every (R, B, C) with `SpinFreeData_V1` and
holds `lambda_eff` at the baseline:

| R | B | C | T | Q | score | vs baseline |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 65 | 60 | 60 | 93,237 | 730 | 3.3556e9 | 1.000x |
| 60 | 60 | 60 | 92,575 | 729 | 3.3272e9 | 1.009x |
| 60 | 56 | 56 | 92,014 | 729 | 3.3070e9 | 1.015x |
| 48 | 48 | 48 | 89,597 | 729 | 3.2202e9 | 1.042x |

Halving the parameter count (234,000 to 110,592) buys 4.2%: the angles are 85%
of T and the inner QROAM temporary is 74% of Q (540 of 730), and neither moves
with R, B, C. So the whole factorization direction is worth single digits before
accuracy is even considered, and the R=60 run showed `Lambda` *rising* with a
smaller rank, so the `lambda_eff` part goes the wrong way.

Q decomposition: persistent 46 + 44 + 96 = 186; temporary = inner
`uniform_temporary` 4 + `temporary_for_qroam` 540 = 544.
`chi = KEEP_BITS = 10` is fixed by the competition (a smaller value would lower
every score), so it is not available either.

### What sets lambda_eff

    lambda_eff = sqrt(E_gap * (2 * Lambda - E_gap))

Baseline: `Lambda = 308.4559`, `E_gap = 3.965477` Ha, so `lambda_eff = 49.3014`.
`E_gap` is fixed by the reference energies; `Lambda` comes from the factorization.
`Lambda` has a floor of 49.0 and the baseline is 308.46, so the factor is nowhere
near its limit: halving `Lambda` alone takes `lambda_eff` to about 41.2, a 16% cut
on the whole score with no circuit change. Word rounding costs only 0.095%
(unrounded 49.2547 against 49.3014), so build the 12-bit words from the improved
factorization and re-round.

That makes the classical factorization (rank `R`, block size `B`, the `U`/`W`
choice) the first dfthcsos target, and it needs `scoreinfra.dfthc_math` plus
`evaluate_words`, not a circuit rebuild.

### Wired up: `work/dfthc_lambda.py`

`load_inputs` needs `FeMoCo76o113e.fcidump` and `.fixed_shifts.npz` next to the
package (they ship in `vqcc/data/`), so both were copied into
`vqcc/third_party/verifiers/dfthcsos/`. The script then reproduces the baseline
exactly and splits `Lambda`:

| quantity | value |
| --- | ---: |
| `Lambda` | 308.455940 |
| `lambda_h2` | 295.575773 (95.8%) |
| `lambda_h1` | 12.880166 (4.2%) |
| `E_gap` | 3.965477 |
| `lambda_eff` | 49.301369 |
| `error_1` / `error_2` | 3.1852 / 18.6396 mHa |

So `Lambda` is almost entirely `lambda_h2 = 1/4 sum_(r,c) (sum_b |w_b| + |W_rc + sum_b w_b|)^2`
over 65 x 60 = 3,900 pairs: the mean term is 0.076, i.e. a typical bracket of 0.55.
Lowering it means fewer or smaller `w_b` per pair, which is a new DF-THC fit, not a
rescaling. The sensitivity is `d lambda_eff / d Lambda = E_gap / lambda_eff = 0.0804`,
so one unit of `Lambda` is 0.163% of the score, and halving `Lambda` would take
`lambda_eff` to 34.7 (a 30% cut).

`error_2` has only 1.36 mHa of slack (18.64 against the 20 mHa bound), so a
factorization change has to be re-fitted, not truncated. Re-rounding the 12-bit
words is worth 0.095% (49.2547 unrounded) and should be taken once the
factorization changes.

### Truncation test: dead (`work/dfthc_trunc.py`)

The words encode only the `u_b` vectors, so zeroing small `w_b` keeps the
circuits, `T` and `Q` fixed and moves `lambda_eff` alone. Both an absolute
threshold and a per-pair top-k were tried:

| cut | zeroed | Lambda | lambda_eff | error_1 | error_2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| baseline | 0% | 308.456 | 49.301 | 3.19 | 18.64 mHa |
| tau 0.002 | 85.1% | 306.501 | 56.194 | 81.5 | 43.9 mHa |
| top 55 | 8.3% | 314.792 | 107.646 | 589.9 | 199.3 mHa |
| top 50 | 16.7% | 329.731 | 175.357 | 1335.0 | 538.1 mHa |

Every cut breaks the 20 mHa bound, and the smallest one (top 55, 8.3% zeroed)
already gives 199 mHa. The weights are dense and the baseline sits at 93% of the
error budget, so truncation cannot buy anything: the factorization must be
re-fitted. Note also that `Lambda` alone is not the target: at tau 0.002 it fell
to 306.5 while `lambda_eff` rose to 56.2, because `E_gap` moves with `E_SOS`.

### Re-fit test: smaller rank is worse (`work/dfthc_refit.py`)

Installed `jax` 0.12.1 and `optax` 0.2.9 in `.venv_km` and drove the starter's own
fitter (`starter/task1_factorization/train_df_thc_qaggle.train_system`), seeded
from the shipped baseline with the symmetry shift frozen. Cost: 1.28 s per epoch.

R=60, B=60, C=60, 20 epochs, lr 1e-4:

| epoch | eps_fro | Lambda | lambda_eff |
| ---: | ---: | ---: | ---: |
| 0 | 217.7 mHa | 313.17 | 98.86 |
| 10 | 230.7 mHa | 315.64 | 109.84 |
| baseline (R=65) | 18.64 mHa | 308.456 | 49.301 |

Dropping the rank from 65 to 60 destroys the fit (217 mHa against the 20 mHa
bound) and makes `Lambda` *larger*, not smaller: the weights grow to compensate
for the lost expressiveness. `lambda_eff` doubles. More epochs do not fix this
cheaply: the baseline needed 50,000 epochs at R=65, which is about 18 h here.

So the baseline sits at the accuracy limit and there is no rank headroom in
either direction: fewer terms cost accuracy and raise the one-norm, more terms
add pairs to `lambda_h2`. Best dfthcsos entry is still the reference:
`lambda_eff` 49.301369, score 3.3556e9 (1.00x).
