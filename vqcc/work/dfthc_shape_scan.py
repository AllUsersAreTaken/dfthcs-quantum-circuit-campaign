"""Cost-model scan: what a smaller (R, B, C) factorization would be worth.

Score = lambda_eff * T_total * Q_total, with

    T_total = angles (2 * circuits * per_pass) + outer + inner + Givens
    Q_total = persistent + max(outer_temp, inner_temp, ang_temp)

Only R, B, C are submission-controlled (chi and beta are fixed). This prints the
model cost of each shape and the score it would give if lambda_eff were held at
the baseline 49.301369, so the prize is known before any long re-fit.

Usage:
    python dfthc_shape_scan.py
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / 'vqcc/third_party/verifiers'))

from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1  # noqa: E402

LAMBDA_EFF = 49.30136925057438
BASELINE_SCORE = 3355599588.3155365
N = 76
CHI = 10
BETA = 12
ANGLES_PER_PASS = 39740.0  # 10 circuits, unchanged by R/B/C
GIVENS = 3450


def scan(rank: int, bases: int, copies: int) -> None:
    model = SpinFreeData_V1(R=rank, B=bases, C=copies, N=N, chi=CHI, beta=BETA)
    outer_t = model.outer_state_prep()
    inner_t = model.inner_state_prep()
    outer_q = model.outer_state_prep_qubit_cost()
    inner_q = model.inner_state_prep_qubit_cost()
    persistent = (
        outer_q['persistent'] + inner_q['persistent'] + 8 * BETA
        if 'persistent' in outer_q and 'persistent' in inner_q
        else None
    )
    temp = max(outer_q.get('temporary', 0), inner_q.get('temporary', 0), 11)
    t_total = 2 * ANGLES_PER_PASS + outer_t + inner_t + GIVENS
    if persistent is None:
        print(f'{rank:3d} {bases:3d} {copies:3d}  keys {sorted(outer_q)} {sorted(inner_q)}')
        return
    q_total = persistent + temp
    score = LAMBDA_EFF * t_total * q_total
    print(
        f'{rank:3d} {bases:3d} {copies:3d}  T {t_total:9,.0f}  Q {q_total:5d}  '
        f'score {score:12.4e}  {BASELINE_SCORE / score:5.3f}x'
    )


def main() -> None:
    print('  R   B   C')
    for shape in ((65, 60, 60), (64, 60, 60), (60, 60, 60), (65, 56, 60),
                  (65, 60, 56), (60, 56, 56), (56, 52, 52), (48, 48, 48)):
        scan(*shape)


if __name__ == '__main__':
    main()
