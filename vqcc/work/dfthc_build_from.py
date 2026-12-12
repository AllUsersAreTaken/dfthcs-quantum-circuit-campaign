"""Build + score + write a dfthcsos submission from an arbitrary factorization npz.

Usage: python dfthc_build_from.py FACT.npz OUTDIR [BROT] [J]
"""

from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
KIT = ROOT / 'data/starter_kit'
sys.path.insert(0, str(KIT))
sys.path.insert(0, str(KIT / 'starter/task3_circuits'))

import build_circuits as bc  # noqa: E402

fact, out = sys.argv[1], sys.argv[2]
brot = int(sys.argv[3]) if len(sys.argv) > 3 else 12
batch = int(sys.argv[4]) if len(sys.argv) > 4 else 8

summary = bc.build_submission(
    'FeMoCo76o113e', ROOT / fact if not pathlib.Path(fact).is_absolute() else fact,
    tree='log_depth', brot=brot, batch_size=batch, rounding='nearest',
    output_directory=ROOT / out, overwrite=True,
)
m, r = summary['metrics'], summary['resources']
print('score=%.10g  T=%d  Q=%d  lambda_eff=%.6f  error_1=%.4f mHa  error_2=%.4f mHa  '
      'Lambda=%.4f  E_gap=%.4f  angles_qubits=%d'
      % (summary['score'], r['toffoli'], r['qubits'], m['lambda_eff'],
         1e3 * m['error_1'], 1e3 * m['error_2'], m['Lambda'], m['E_gap'], r['angles_qubits']))
pathlib.Path(ROOT / out, 'summary.json').write_text(json.dumps(summary, indent=2))
