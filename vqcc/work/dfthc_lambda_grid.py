"""Six measured Lambda perturbations, verified in parallel.

Gauge-preserving first: a paired rescale of a U column against the matching W
row, and dropping machine-noise entries. Then the prescribed small trims.
Every point is verified by the official verifier; metrics are read from it.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

VERIFY = 'S:/Agent/QSExplore/vqcc/vqcc/third_party/verifiers/dfthcsos/verify.py'
PY = 'S:/Agent/QSExplore/.venv_km/Scripts/python.exe'
SRC = Path('dfthc_b0')
OUT = Path('dfthc_lg')


def make(name: str, fn) -> Path:
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    data = dict(np.load(SRC / 'submission.npz'))
    fn(data)
    np.savez(out / 'submission.npz', **data)
    for path in SRC.glob('angle_k_*'):
        shutil.copy2(path, out / path.name)
    return out


def main() -> None:
    points = {
        # paired: grow U's last column, shrink W's last row by the same factor
        'p1_pair': lambda d: (d.__setitem__('U', (d['U'] * np.linspace(1.0, 1.002, d['U'].shape[1])[None, :, None] * d['U']).astype(np.float32)),
                              d.__setitem__('W', (d['W'] / np.linspace(1.0, 1.002, d['W'].shape[1])[None, :, None] * d['W']).astype(np.float32))),
        # noise floor: zero entries below 1e-7 in Hsym_lower
        'p2_noise': lambda d: d.__setitem__('Hsym_lower', np.where(np.abs(d['Hsym_lower']) < 1e-7, 0.0, d['Hsym_lower']).astype(np.float32)),
        # prescribed trim: smallest 1% of Hsym_lower to zero
        'p3_trim1': lambda d: d.__setitem__('Hsym_lower', np.where(
            np.abs(d['Hsym_lower']) < np.quantile(np.abs(d['Hsym_lower']), 0.01), 0.0, d['Hsym_lower']).astype(np.float32)),
        # prescribed trim: smallest 5% to zero
        'p4_trim5': lambda d: d.__setitem__('Hsym_lower', np.where(
            np.abs(d['Hsym_lower']) < np.quantile(np.abs(d['Hsym_lower']), 0.05), 0.0, d['Hsym_lower']).astype(np.float32)),
        # combined: 1% trim plus a 0.1% U/W paired rescale
        'p5_combo': lambda d: (d.__setitem__('Hsym_lower', np.where(
            np.abs(d['Hsym_lower']) < np.quantile(np.abs(d['Hsym_lower']), 0.01), 0.0, d['Hsym_lower']).astype(np.float32)),
            d.__setitem__('U', (d['U'] * 1.001).astype(np.float32)),
            d.__setitem__('W', (d['W'] / 1.001).astype(np.float32))),
        # H1_I is a scalar: 1% down
        'p6_h1': lambda d: d.__setitem__('H1_I', np.float32(d['H1_I'] * 0.99)),
    }
    procs = []
    for name, fn in points.items():
        out = make(name, fn)
        procs.append((name, out, subprocess.Popen([PY, VERIFY, str(out)],
                                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                                  text=True)))
    for name, out, proc in procs:
        stdout, stderr = proc.communicate()
        try:
            res = json.loads(stdout)
        except json.JSONDecodeError:
            print(f'{name}: not json: {stdout[:150]!r} {stderr[:150]!r}', flush=True)
            continue
        m = res.get('metrics', {})
        print(f'{name}: {res.get("status")} score={res.get("score")} '
              f'Lambda={m.get("Lambda")} e1={m.get("error_1")} e2={m.get("error_2")} '
              f'err={res.get("error")}', flush=True)


if __name__ == '__main__':
    main()
