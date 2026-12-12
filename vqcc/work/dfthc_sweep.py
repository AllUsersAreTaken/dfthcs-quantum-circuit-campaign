"""Build + score one dfthcsos rank-60 candidate with chosen build options.

Usage: python dfthc_sweep.py OUTDIR TREE ROUNDING BROT BATCH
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

FACT = KIT / 'baselines/FeMoCo76o113e_65_60_60_ep50000_seed0.npz'

out, tree, rounding, brot, batch = sys.argv[1:6]
summary = bc.build_submission(
    'FeMoCo76o113e', FACT,
    tree=tree, brot=int(brot), batch_size=int(batch), rounding=rounding,
    output_directory=pathlib.Path(out), overwrite=True,
)
print(json.dumps({k: summary[k] for k in sorted(summary) if not isinstance(summary[k], (list, dict))}, indent=2), flush=True)
pathlib.Path(out).joinpath('summary.json').write_text(json.dumps(summary, indent=2))
