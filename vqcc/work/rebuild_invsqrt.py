"""Rebuild a verified invsqrt design with the current `build()`.

The locked `best_lut.kmb` was built before `build()` switched the table load to
`init_lookup`. Rebuilding the same design and table gives a cheaper circuit, so
this re-emits it and prints the static counts.

Usage:
    python rebuild_invsqrt.py best_lut.design.json best_lut.npy OUT.kmb
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import invsqrt_table as m  # noqa: E402


def main() -> None:
    design_path, table_path, out = sys.argv[1:4]
    design = m.Design(**json.loads(pathlib.Path(design_path).read_text()))
    table = np.load(table_path)
    circuit = m.build(design, table=table)
    circuit.to_file(out, format='kmb')
    q, ccx = m.cost(circuit)
    print(f'design {design}')
    print(f'wrote {out}: Q={q} CCX={ccx} ops={len(circuit)} '
          f'depth={circuit.reaction_depth()}')


if __name__ == '__main__':
    main()
