# Quantum circuit compilation campaign (DF-THC)

Working record of an autonomous research campaign on the Google Quantum AI
"verifiable quantum circuit compilation" problem (the `dfthcsos` task: a
double-factorisation THC block encoding of FeMoCo76o113e).

Score rule: `score = lambda_eff * T * Q`, lower is better, with a hard accuracy
gate (`error_1`, `error_2` <= 20 mHa, `Lambda` > 49.0, `E_gap` > 3.914898).

## Standing result

| field | value |
|---|---|
| status | PASS (official verifier) |
| score | 3,170,656,865.194494 |
| lambda_eff | 48.987406 (at the 49.0 floor) |
| T (Toffolis) | 87,229 |
| Q (qubits) | 742 |
| error_2 | 19.115 mHa |
| shape (R,B,C) | (65,60,60), 3,976 angle rows |

## Where the cost sits (measured)

- `T = 13,757` from the verifier's own cost model + `73,472` from the angle
  loader (84 % of T).
- The loader is at 0.9995 Toffolis per table row, which is the information
  bound for a 3,976 x 900-bit table under the 128-qubit cap.
- `Q = 742 = 90` (model persistent) `+ 108` (word registers) `+ 544` (model
  temporary). The shape alone fixes 85 % of Q.

## What was tried

- Rank drop to 64: fit converged, but 12-bit encoding put `error_2` at
  21.14 mHa (gate 20), and lambda_eff rose 1.93 % against a 1.46 % T saving.
- Loader redesigns (separable terms, address transform, distinct values, page
  split, precision): all price above 1 Toffoli per row.
- Shape reduction (the 12x axis): the measured floor at (30,12,12) is 2.62e8,
  12.1x better, but every small shape misses the accuracy gate.
  Measured `eps_fro`: 30/12/12 -> 1,914 mHa, 20/20/20 -> 1,018, 14/60/60 -> 441,
  56/60/60 -> 27.9 (verifier), 60/60/60 -> 20.8, 64/60/60 -> 17.5,
  baseline 65/60/60 -> 16.13.
- The error gate and lambda_eff fight each other: raising rho buys
  lambda_eff 52.5 -> 49.7 at the cost of eps 27.9 -> 34.9 mHa.

## Frontier reconciliation

- 3,356,000,000 is the competition's reference (baseline) cost. Our score is
  1.0585x better than it. That is the "1.05x".
- 244,258,992 is the best publicly reported dfthcsos score. Our score is
  **12.98x worse**. A leaderboard blend check (geometric mean -> 33.628 against
  a recorded plateau of 33.6252) confirms the 13x reading.

## Layout

- `vqcc/work/dfthc_levers.json` — every lever with its measured numbers, and
  the reproducibility block with file hashes.
- `vqcc/work/dfthc_sel9_floor/` — the standing record artifact (angle_k_*.kmx,
  submission.npz, summary.json).
- `vqcc/work/dfthc_sel_build.py` — builder: `DFTHC_FACT=<npz> python
  work/dfthc_sel_build.py OUTDIR 9 borrow`.
- `vqcc/work/dfthc_sel_oracle.py` — the segment-tree ANGLE_k QROM.
- `vqcc/work/dfthc_lowrank_fit.py`, `dfthc_r64_penalty_fit.py`,
  `dfthc_fd_decomp.py` — relaxed fits and the gradient check.
- `vqcc/work/run_small_train.py`, `cont_train.py`, `screen_fact.py` — shape
  training, checkpoint continuation, and a fast verifier screen.
- `verifier_snapshot/dfthcsos/` — a copy of the shipped verifier that produced
every number here (its FCIDUMP is not included).

## Not in this repository

Left out on purpose, because each is either huge or regenerable:

- the 128 MB competition FCIDUMP files and the starter-kit zip;
- virtual environments, caches and other projects' data in the same workspace;
- the >20 MB `.npy` intermediates;
- the embedded clones of the starter kit (`vqcc/vqcc/`, `vqcc/kickmix-compiler/`,
  `vqcc/invsqrt/`); the verifier is kept in `verifier_snapshot/` instead;
- the experimental build families under `vqcc/work/dfthc_*/` and their
  `angle_k_*.kmx` dumps, plus per-run `submission.npz` tables. They rebuild
  from the scripts in `vqcc/work/` and the recorded fits. The record family
  `vqcc/work/dfthc_sel9_floor/` is complete and kept.

Get the FCIDUMP from the competition; the verifier checks its SHA-256.

Nothing in this repository was ever uploaded to Kaggle.
