"""Lambda decomposition: how much of lambda_H2 comes from |w_B| and how much from n = sum_b |w_b|?

Also evaluates the verifier metrics for rescaled H2_I (i.e. a moved W) with the same
U, w and words, so the lambda_eff / error_1 trade is visible before any build.
"""

from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
KIT = ROOT / 'data/starter_kit'
sys.path.insert(0, str(KIT))
sys.path.insert(0, str(KIT / 'starter/task3_circuits'))

import numpy as np  # noqa: E402

from verifier.reference import FACTORIZATION_KEYS, load_factorization  # noqa: E402
from verifier.score import evaluate_inputs, load_inputs  # noqa: E402

FACT = KIT / 'baselines/FeMoCo76o113e_65_60_60_ep50000_seed0.npz'
SYSTEM = 'FeMoCo76o113e'

params = load_factorization(FACT)
inputs = load_inputs(SYSTEM, FACT)
w, W, S, beta_1 = inputs.w, inputs.W, inputs.S, inputs.beta_1
H2_I = np.asarray(params['H2_I'], dtype=np.float64)
n = np.abs(w).sum(axis=1)                 # (R, C) sum_b |w_b|
s = w.sum(axis=1)                         # (R, C) sum_b w_b
wB = W + s                                # == H2_I
print('lambda_H2 =', float(0.25 * np.sum((np.abs(wB) + n) ** 2)))
print('  term if |w_B| = 0 :', float(0.25 * np.sum(n ** 2)))
print('  sum |w_B| =', float(np.abs(wB).sum()), ' sum n =', float(n.sum()))
print('  |w_B|/n percentiles:', np.percentile(np.abs(wB) / n, [0, 25, 50, 75, 100]).round(4))
print('  sum_b w signed / 1-norm:', float(np.abs(s).sum() / n.sum()))
print('  lambda_H1 =', float(0.25 * 0 + inputs.params.get('H1_I', 0)))

# Metrics for H2_I scaled by k (W moves, U/w/words fixed).
base = evaluate_inputs(inputs)
for k in (1.0, 0.8, 0.6, 0.4, 0.2, 0.0):
    p = {key: np.asarray(params[key]) for key in FACTORIZATION_KEYS}
    p['H2_I'] = (k * H2_I).astype(p['H2_I'].dtype)
    m = evaluate_inputs(load_inputs(SYSTEM, p))
    print(
        f'k={k:4.2f} Lambda={m["Lambda"]:8.3f} E_gap={m["E_gap"]:7.4f} '
        f'lam_eff={m["lambda_eff"]:8.4f} e1={1e3*m["error_1"]:7.4f} '
        f'e2={1e3*m["error_2"]:7.4f} pass={m["error_1"]<=0.02 and m["error_2"]<=0.02}'
    )
print('baseline', json.dumps({k: round(float(v), 6) for k, v in base.items()}))
