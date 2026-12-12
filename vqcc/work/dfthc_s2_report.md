# dfthcsos structural pass: the wall, measured

Entry: `dfthc_b0` — PASS, lambda_eff 49.301369, T 93,237, Q 730,
score 3,355,599,588.32 (1.00x).

## Where the cost sits (verifier's own breakdown, `dfthc_b0/summary.json`)

| part | Toffoli | share |
| --- | ---: | ---: |
| ANGLE circuits (2 passes x 39,740) | 79,480 | 85.2% |
| inner state prep | 9,461 | 10.1% |
| Givens rotations | 3,450 | 3.7% |
| outer state prep | 846 | 0.9% |
| **total T** | **93,237** | |

| qubits | count |
| --- | ---: |
| persistent | 186 |
| temporary (max of outer 370, inner 544) | 544 |
| **total Q** | **730** |

The ANGLES family is the lever: 12 selection qubits + J x 12 word bits + 11
workspace = 119 at the current batch size J = 8, over 3,976 vectors and 75
angles.

## Attempt 1: smaller rotation words (brot 12 to 11, 10, 9, 8)

Words re-rounded by `word >> (12 - b)` and evaluated with `evaluate_words`:

| brot | error_1 | error_2 | lambda_eff | verdict |
| ---: | ---: | ---: | ---: | --- |
| 12 (entry) | 3.1852 mHa | 18.6396 mHa | 49.3014 | PASS |
| 11 | 219.7182 mHa | 51.1067 mHa | 50.4021 | FAIL (limit 20 mHa) |
| 10 | 700.6061 mHa | 139.1833 mHa | 56.6714 | FAIL |
| 9 | 1706.9853 mHa | 318.7062 mHa | 73.8877 | FAIL |
| 8 | 3995.1147 mHa | 674.0719 mHa | 109.1048 | FAIL |

One bit less of rotation precision costs 70x the energy error against a 20 mHa
limit with 1.36 mHa of slack. brot 12 is pinned; this also explains why the
"word re-rounding" lever recorded earlier was closed.

## Attempt 2: larger angle batch (J = 16, half the circuits)

Built through the starter-kit pipeline:
`build_circuits.py FeMoCo76o113e --tree log_depth --brot 12 --batch-size 16`.

| | J = 8 (entry) | J = 16 |
| --- | ---: | ---: |
| circuits | 10 | 5 |
| Toffoli T | 93,237 | **53,497** (-43%) |
| qubits Q | 730 | 826 (+13%) |
| ANGLES width | 119 | 215 |
| recovered error_1 / error_2 | 3.1852 / 18.6396 | 3.1852 / 18.6396 (identical) |
| implied score | 3.3556e9 | 2.18e9 (1.54x better) |
| official verifier | PASS | **FAIL: "an ANGLE_k circuit uses 215 qubits > 128"** |

The accuracy does not move at all (the words are unchanged), and the Toffoli
count really does fall 43%. The competition's 128-qubit cap on the ANGLE_k
circuit is the only thing that rejects it.

## Why J = 9 does not rescue it

ANGLES width = 12 (selection) + 12 J (word registers) + 11 (workspace). At J = 8
that is 119, which is measured. J = 9 gives 131 > 128, so 8 is the largest batch
that fits, and 8 is what the entry already uses.

## What blocks dfthcsos

1. 85% of T is the ANGLE circuits, whose Toffoli count is set by the number of
   vectors (3,976) and the word width (12 bits), both fixed by the factorization
   and the 20 mHa error budget.
2. The batch lever that would cut T by 43% needs 215 qubits; the verifier caps an
   ANGLE_k circuit at 128.
3. Every remaining lever is already measured closed: rank re-fit, truncation,
   select-swap QROM, word re-rounding, KEEP_BITS (fixed by the competition).

So dfthcsos has no structural gain available under the current cap. The one
change that would pay (J = 16) is exactly the one the cap forbids, and that is
now measured, not assumed.

## Files

* `dfthc_s2_j16/` — the built J = 16 submission (circuits, npz, summary),
  kept as the evidence for the capped attempt.
* `dfthc_s2_j16.log` — the builder's cost report.
* `dfthc_s2_tcount.log` — Qualtran T-count sweep (started; superseded by the
  measured build above).
* Nothing else was modified; `dfthc_b0` is intact and still the entry.
