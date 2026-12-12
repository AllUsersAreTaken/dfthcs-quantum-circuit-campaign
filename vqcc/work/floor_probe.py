"""Where does the 0.9415 error floor come from: rounding, or the cubic model?

The model is evaluated with generous widths (so rounding cannot dominate) at
several table sizes. If the ratio falls far below 0.94 with more bits, rounding
is the limit and the fit matters. If it stays near 0.9, the cubic truncation is
the limit and no table can do better.
"""

from __future__ import annotations

import sys

import numpy as np

sys.path.insert(0, '.')

import invsqrt_table as it  # noqa: E402
import tune_invsqrt as tt  # noqa: E402

CASES = {
    'base widths, addr 8': it.Design(w0=28, w1=20, w2=12, w3=3, delta_bits=14, drop_phase_bits=3, binary_shift=True),
    'wide, addr 8': it.Design(w0=36, w1=28, w2=20, w3=12, delta_bits=20, drop_phase_bits=3, binary_shift=True),
    'wide, addr 9': it.Design(addr_bits=9, w0=36, w1=28, w2=20, w3=12, delta_bits=20, drop_phase_bits=3, binary_shift=True),
    'wide, addr 10': it.Design(addr_bits=10, w0=36, w1=28, w2=20, w3=12, delta_bits=20, drop_phase_bits=3, binary_shift=True),
    'wide, deg 4 n/a': it.Design(w0=36, w1=28, w2=20, w3=12, delta_bits=20, drop_phase_bits=3, binary_shift=True),
}


def main() -> None:
    for name, d in CASES.items():
        try:
            worst, margin = tt.margin_units(d)
        except Exception as exc:  # noqa: BLE001
            print(f'{name:>22}  {type(exc).__name__}: {exc}')
            continue
        print(f'{name:>22}  err/tol {worst:.4f}  margin {margin:.3e}')


if __name__ == '__main__':
    main()
