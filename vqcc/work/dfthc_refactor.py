"""Re-factorize dfthcsos: truncate the rank of the factorized baseline, rebuild
the ANGLE family from the pruned arrays, and verify.

The arrays and words are built together by the kit's own `build_submission`, so
they stay consistent. Each candidate is a new directory; the passing entry is
never touched.

Usage:
    python dfthc_refactor.py RANK ...
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

KIT = Path('S:/Agent/QSExplore/vqcc/data/starter_kit')
sys.path.insert(0, str(KIT)); sys.path.insert(0, str(KIT / 'starter' / 'task3_circuits'))

BASE = Path('S:/Agent/QSExplore/vqcc/data/starter_kit/baselines/FeMoCo76o113e_65_60_60_ep50000_seed0.npz')
OUTROOT = Path('dfthc_rf')
VERIFY = 'S:/Agent/QSExplore/vqcc/vqcc/third_party/verifiers/dfthcsos/verify.py'
PY = 'S:/Agent/QSExplore/.venv_km/Scripts/python.exe'


def prune(rank: int) -> Path:
    data = dict(np.load(BASE))
    # W is (R, B, C) and B is the rank axis: U is (R, B, orbitals), H2_I is
    # (R, C) and does not depend on B, so only U and W get the B slice. Every
    # declared dimension is then consistent at the new rank.
    u = data['U']
    if u.shape[1] > rank:
        data['U'] = u[:, :rank, ...].copy()
    w = data['W']
    if w.shape[1] > rank:
        data['W'] = w[:, :rank, ...].copy()
    dims = [f'{d}' for d in (data['U'].shape[0], data['U'].shape[1], data['W'].shape[1])]
    out = OUTROOT / f'FeMoCo76o113e_{"_".join(dims)}_ep50000_seed0.npz'
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **data)
    print(f'pruned rank {rank} -> {out}', flush=True)
    return out


def main() -> None:
    import build_circuits as bc

    for rank in [int(a) for a in sys.argv[1:]]:
        path = prune(rank)
        name = path.stem.split('_ep')[0]
        out = OUTROOT / name
        try:
            summary = bc.build_submission('FeMoCo76o113e', path, tree='log_depth',
                                          brot=12, batch_size=8, rounding='nearest',
                                          output_directory=out, overwrite=True)
        except Exception as exc:  # noqa: BLE001
            print(f'rank {rank}: build failed: {type(exc).__name__}: {exc}', flush=True)
            continue
        proc = subprocess.run([PY, VERIFY, str(out)], capture_output=True, text=True)
        try:
            res = json.loads(proc.stdout)
        except json.JSONDecodeError:
            print(f'rank {rank}: verify did not return json: {proc.stdout[:200]}', flush=True)
            continue
        m = res.get('metrics', {})
        print(f'rank {rank}: {res.get("status")} score={res.get("score")} '
              f'Lambda={m.get("Lambda")} e1={m.get("error_1")} e2={m.get("error_2")} '
              f'err={res.get("error")}', flush=True)


if __name__ == '__main__':
    main()
