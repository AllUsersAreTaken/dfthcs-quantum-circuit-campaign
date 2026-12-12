"""Build the ANGLE family from the fitted rank-59 arrays and verify it."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

KIT = Path('S:/Agent/QSExplore/vqcc/data/starter_kit')
sys.path.insert(0, str(KIT))
sys.path.insert(0, str(KIT / 'starter' / 'task3_circuits'))

VERIFY = 'S:/Agent/QSExplore/vqcc/vqcc/third_party/verifiers/dfthcsos/verify.py'
PY = 'S:/Agent/QSExplore/.venv_km/Scripts/python.exe'


def main() -> None:
    src = Path(sys.argv[1])
    suffix = sys.argv[2]
    data = dict(np.load(src / 'submission.npz', allow_pickle=False))
    u, w = data['U'], data['W']
    path = Path(f'dfthc_rf/FeMoCo76o113e_{u.shape[0]}_{u.shape[1]}_{w.shape[2]}_{suffix}_ep50000_seed0.npz')
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **data)
    print(f'wrote {path} U{u.shape} W{w.shape} H2{data["H2_I"].shape}', flush=True)

    import build_circuits as bc
    out = Path(suffix)
    bc.build_submission('FeMoCo76o113e', path, tree='log_depth', brot=12, batch_size=8,
                        rounding='nearest', output_directory=out, overwrite=True)
    print('built', out, flush=True)
    proc = subprocess.run([PY, VERIFY, str(out)], capture_output=True, text=True)
    try:
        res = json.loads(proc.stdout)
    except json.JSONDecodeError:
        print('verify not json:', proc.stdout[:300], proc.stderr[:300], flush=True)
        return
    m = res.get('metrics', {})
    print(f'{suffix}: {res.get("status")} score={res.get("score")} '
          f'Lambda={m.get("Lambda")} e1={m.get("error_1")} e2={m.get("error_2")} '
          f'err={res.get("error")}', flush=True)


if __name__ == '__main__':
    main()
