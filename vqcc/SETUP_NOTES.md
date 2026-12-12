# Local scoring loop for the VQCC competition (Windows)

Verified working on 2026-12-10 on this machine (16 cores, 31 GB RAM, Python 3.12.10).

## What is installed

* `.venv_km/` at the project root: Python 3.12 venv with `kickmix` 1.0.0 (PyPI,
  win_amd64 wheel), numpy, scipy, attrs, qualtran 0.7.0.
  The `win_amd64` wheel exists, so the competition does **not** need WSL.
* `vqcc/official/` — not the official bundle. The official, unmodified verifiers
  and Kaggle metric come from two public mirrors:
  * `vqcc/vqcc/third_party/verifiers/` (invsqrt, dqi, dfthcsos) and
    `third_party/kaggle_metric/google_quantum_ai_metric.py`, verbatim, from
    `github.com/notsnaykey/vqcc`. LICENSE.txt is Apache-2.0.
  * `vqcc/invsqrt/` — the invsqrt verifier, from `github.com/qarena-ai/invsqrt`.
* `vqcc/data/starter_kit/` — the public dfthcsos starter kit
  (`sohier/verifiable-circuit-compilation-starter-kit`), downloaded anonymously
  with the Kaggle datasets API. It holds the 128 MB FeMoCo FCIDUMP, the fixed
  symmetry shifts, the baseline factorization `.npz` and the `dfthc` builders.

The competition bundle itself (kickmix.so, sample_submission) needs accepted
rules plus a Kaggle token. It is **not** needed: the reference circuits are
regenerable from the verifiers, as done below.

## Reference (baseline) circuits, and their measured cost

| Task | Builder | Q | Toffoli-equiv | Baseline score |
| --- | --- | ---: | ---: | ---: |
| invsqrt | `invsqrt/nr_reference_circuit.py out.kmb` | 260 | 7987.59 | 2,076,774.2337 |
| dqi | `dqi/dqi_reference_circuit.py out.kmb` | 1893 | (5,725,461 static Toffolis) | 2.443946e13 |
| dfthcsos | starter kit `build_circuits.py` (log_depth, brot 12, J 8) | 730 | 93237 | 3.3556e9 |

All three match the published baseline costs, so the local loop is faithful.

## Fast scoring

invsqrt, full 200,540,928-shot domain, 16 workers, **255 s**:

```
.venv_km/Scripts/python.exe vqcc/work/km_parallel.py invsqrt_ref.kmb --workers 16
```

`km_parallel.py` is the official invsqrt verifier's per-chunk math with a
`spawn` pool. The official `verify()` uses a `fork`-only pool, which on Windows
falls back to one process (~1 hour for the same run). Output is identical to the
official verifier: same circuit hash, same seeds, same chunks.

dqi (102,400 shots, one process, ~3.4 GB): about 6 minutes.

dfthcsos: `python verifier/verify.py <dir>` from the starter kit, about 25 s.
The verifier needs `FeMoCo76o113e.fcidump` and `FeMoCo76o113e.fixed_shifts.npz`
beside `third_party/verifiers/dfthcsos/` (copy them from the starter kit).

## Reproduce the chemistry baseline

```
cd vqcc/data/starter_kit
../../.venv_km/Scripts/python.exe starter/task3_circuits/build_circuits.py \
    FeMoCo76o113e --tree log_depth --brot 12 --batch-size 8 \
    --output ../../work/dfthc_b0
```

About 8 minutes (it rebuilds 10 Qualtran QROMs and simulates every address).
It prints `score = 3.3556e+09`, `Toffoli = 93237`, `qubits = 730`,
`lambda_eff = 49.301369`.

## Still blocked without a Kaggle token

Uploading. Submit limit is 5 per day, about 45 minutes per score.
