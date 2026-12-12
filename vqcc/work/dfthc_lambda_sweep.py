"""Sweep a scalar loosening of the dfthcsos arrays and read the verifier metrics.

Each point writes a candidate submission.npz (U and W scaled by s, Hsym_lower
scaled by s), then runs the official verifier and prints (Lambda, error_1,
error_2, score). No circuit is rebuilt: the angle words are unchanged.

Usage:
    python dfthc_lambda_sweep.py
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
OUT = Path('dfthc_ls')

POINTS = [
    ('s1.00', {'U': 1.0, 'W': 1.0, 'H': 1.0}),
    ('s0.98', {'U': 0.98, 'W': 0.98, 'H': 0.98}),
    ('s0.95', {'U': 0.95, 'W': 0.95, 'H': 0.95}),
    ('s0.90', {'U': 0.90, 'W': 0.90, 'H': 0.90}),
]


def run_point(name: str, factors: dict[str, float]) -> dict:
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    data = dict(np.load(SRC / 'submission.npz'))
    data['U'] = (data['U'] * factors['U']).astype(np.float32)
    data['W'] = (data['W'] * factors['W']).astype(np.float32)
    data['Hsym_lower'] = (data['Hsym_lower'] * factors['H']).astype(np.float32)
    np.savez(out / 'submission.npz', **data)
    for path in SRC.glob('angle_k_*'):
        shutil.copy2(path, out / path.name)
    proc = subprocess.run([PY, VERIFY, str(out)], capture_output=True, text=True)
    try:
        result = json.loads(proc.stdout)
    except json.JSONDecodeError:
        print(f'{name}: verifier error: {proc.stdout[:200]} {proc.stderr[:200]}', flush=True)
        return {}
    metrics = result.get('metrics', {})
    print(f'{name}: status={result.get("status")} score={result.get("score")} '
          f'Lambda={metrics.get("Lambda")} e1={metrics.get("error_1")} '
          f'e2={metrics.get("error_2")}', flush=True)
    return result


def main() -> None:
    for name, factors in POINTS:
        run_point(name, factors)


if __name__ == '__main__':
    main()
