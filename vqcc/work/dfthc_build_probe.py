"""Stage-logged dfthcsos build: prints BEFORE/AFTER each stage with timings.

Usage: python dfthc_build_probe.py FACT.npz OUTDIR [BROT] [J]
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
KIT = ROOT / 'data/starter_kit'
sys.path.insert(0, str(KIT))
sys.path.insert(0, str(KIT / 'starter/task3_circuits'))

import numpy as np  # noqa: E402

T0 = time.time()


def stage(msg):
    print('[%7.1fs] %s' % (time.time() - T0, msg), flush=True)


fact = pathlib.Path(sys.argv[1]) if pathlib.Path(sys.argv[1]).is_absolute() else ROOT / sys.argv[1]
outdir = ROOT / sys.argv[2]
brot = int(sys.argv[3]) if len(sys.argv) > 3 else 12
batch = int(sys.argv[4]) if len(sys.argv) > 4 else 8

stage('import build_circuits')
import build_circuits as bc  # noqa: E402
from dfthc.build_angle_k import build_angle_ks  # noqa: E402
from starter.task1_factorization.solution_io import read_factorization  # noqa: E402
from starter.task2_angles.encode import TREES, encode_inputs  # noqa: E402
from starter.task3_circuits.angle_k_kickmix import angle_ks_to_circuits, write_kmx_family  # noqa: E402
from verifier.circuits import circuit_costs  # noqa: E402
from verifier.reference import FACTORIZATION_KEYS  # noqa: E402
from verifier.score import KEEP_BITS, evaluate_circuits, load_inputs  # noqa: E402

stage('load inputs')
params, _ = read_factorization(fact)
inputs = load_inputs('FeMoCo76o113e', params)
n = inputs.num_orbitals
stage('encode inputs (brot=%d)' % brot)
tree_edges = np.asarray(TREES['log_depth'](n), dtype=np.int64)
words = encode_inputs(inputs, tree_edges, brot, 'nearest')
stage('encode done: words %s' % (words.shape,))
stage('build_angle_ks (J=%d)' % batch)
oracles = build_angle_ks(words.astype(np.int64), brot=brot, batch_size=batch)
stage('angle_ks -> %d oracles' % len(oracles))
stage('decompose to kickmix circuits')
circuits = angle_ks_to_circuits(oracles)
stage('circuits: %d' % len(circuits))
for c in circuits[:1]:
    stage('first circuit qubits=%d' % c.num_qubits)
stage('evaluate_circuits (simulate)')
result = evaluate_circuits(inputs, circuits, tree_edges, KEEP_BITS)
stage('evaluate done score=%.6g' % result['score'])
if not np.array_equal(result['angle_words'], words):
    raise SystemExit('simulated words differ from encoded words')
stage('write kmx family')
write_kmx_family(circuits, outdir, header=['probe'], overwrite=True)
np.savez(outdir / 'submission.npz', tree_edges=tree_edges, angle_words=words,
         **{k: inputs.params[k] for k in FACTORIZATION_KEYS})
summary = {
    'factorization': str(fact), 'tree': 'log_depth', 'brot': brot, 'batch_size': batch,
    'rounding': 'nearest', 'costs': circuit_costs(circuits),
    'resources': result['resources'],
    'metrics': {k: (bool(v) if isinstance(v, (bool, np.bool_)) else float(v))
                for k, v in result['metrics'].items()},
    'score': float(result['score']), 'directory': str(outdir),
}
(outdir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
m, r = summary['metrics'], summary['resources']
print('BUILD score=%.10g T=%d Q=%d lambda_eff=%.8f e1=%.4f mHa e2=%.4f mHa Lambda=%.3f E_gap=%.4f aq=%d'
      % (summary['score'], r['toffoli'], r['qubits'], m['lambda_eff'],
         1e3 * m['error_1'], 1e3 * m['error_2'], m['Lambda'], m['E_gap'], r['angles_qubits']),
      flush=True)
