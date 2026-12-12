"""Spawn-safe parallel driver for the official dqi verifier.

The official `verify()` pools with `concurrent.futures`, which on Windows falls
back to one process (about 30 min for 102,400 shots). This driver copies its
per-batch math exactly and distributes the same batches with a `spawn` pool, so
the seeds, the samples and the counts are identical.

Usage:
    python dqi_parallel.py CIRCUIT.kmb [--num-shots N] [--batch-size N]
                            [--workers N] [--salt S] [--log2-delta -128]
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import pathlib
import sys
import time

import numpy as np

_V = None  # the official verifier module
_CFG: dict = {}


def _init(circuit_path: str, num_shots: int, batch_size: int, salt: str) -> None:
    global _V
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / 'vqcc/third_party/verifiers'))
    import dqi.verify_submission_dqi as v

    _V = v
    circuit = v.km.Circuit.from_file(circuit_path, format='kmb')
    spec = v.ProblemSpecDQI(m=v.DEFAULT_M, n=v.DEFAULT_N, degree=v.DEFAULT_DEGREE,
                            r=v.DEFAULT_R, num_shots=num_shots)
    syndrome, mbuc, ancilla = v.validate_registers(circuit, spec)
    _CFG.update(
        circuit=circuit,
        spec=spec,
        batch_size=batch_size,
        syndrome=v.km.array(syndrome),
        mbuc=v.km.array(mbuc),
        ancilla=v.km.array(ancilla),
        weight_probs=v.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2,
        tables=v.FieldTables(v.km.GF2Field(spec.degree)),
    )


def _run_batch(task: tuple[int, int, int]) -> tuple[int, int, int, dict[str, int]]:
    """Verbatim logic of the official `run_batch`."""
    start, rng_seed, sim_seed = task
    v, cfg = _V, _CFG
    spec, batch_size = cfg['spec'], cfg['batch_size']

    rng = np.random.default_rng(rng_seed)
    syndromes, mbuc, phases = v.sample_shots(spec, cfg['tables'], rng, batch_size, cfg['weight_probs'])

    sim = v.km.Simulator(batch_size=batch_size, debug_print=False,
                         counting_operations=True, seed=sim_seed)
    sim.use_same_registers_as(cfg['circuit'])
    input_syndromes = v.to_bits(syndromes, spec.degree)
    sim.write_across_shots(cfg['syndrome'], input_syndromes)
    sim.write_across_shots(cfg['mbuc'], v.to_bits(mbuc, spec.degree))
    sim.do(cfg['circuit'])

    phase_flipped = sim.read_phase_flipped_across_shots()
    reg_diff = sim.read_across_shots(cfg['syndrome']) ^ input_syndromes
    junk = (sim.read_across_shots(cfg['ancilla']) if len(cfg['ancilla'])
            else np.zeros((0, batch_size), dtype=bool))

    val_err = reg_diff.any(axis=0) | junk.any(axis=0)
    phase_err = (phase_flipped ^ phases) & ~val_err
    stats = sim.operation_statistics()
    return int(val_err.sum()), int(phase_err.sum()), int(stats.num_toffoli_like), dict(stats)


def score(circuit_path: str, *, num_shots: int, batch_size: int = 256, salt: str = '',
          log2_delta: float = -128.0, workers: int | None = None) -> dict:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / 'vqcc/third_party/verifiers'))
    import dqi.verify_submission_dqi as v

    circuit = v.km.Circuit.from_file(circuit_path, format='kmb')
    if 'Z_POW' in circuit.operation_statistics():
        raise ValueError('Z_POW gates are not allowed in Benchmark II.')
    spec = v.ProblemSpecDQI(m=v.DEFAULT_M, n=v.DEFAULT_N, degree=v.DEFAULT_DEGREE,
                            r=v.DEFAULT_R, num_shots=num_shots)
    circuit_hash = v._circuit_sha256(circuit)
    base_seed = v._initial_seed(circuit_hash, salt)

    starts = range(0, num_shots, batch_size)
    seeds = np.random.SeedSequence(base_seed, pool_size=8).generate_state(
        8 * len(starts), dtype=np.uint64).reshape(-1, 2, 4)
    tasks = [(s, int.from_bytes(seeds[i, 0], 'little'), int.from_bytes(seeds[i, 1], 'little'))
             for i, s in enumerate(starts)]

    t0 = time.monotonic()
    workers = workers or 8
    workers = max(1, min(workers, len(tasks)))
    with mp.get_context('spawn').Pool(workers, initializer=_init,
                                      initargs=(str(circuit_path), num_shots, batch_size, salt)) as pool:
        results = pool.map(_run_batch, tasks, chunksize=1)
    elapsed = time.monotonic() - t0

    value_errors = sum(r[0] for r in results)
    phase_errors = sum(r[1] for r in results)
    total = value_errors + phase_errors
    eps_plus = v.clopper_pearson_upper_bound(total, num_shots, log2_delta=log2_delta)
    rep_factor = v.repetition_overhead(eps_plus)
    toffolis = sum(r[2] for r in results) / num_shots
    qubits = circuit.num_qubits
    return {
        'status': 'PASS' if eps_plus < 1 / 16 else 'FAIL',
        'score': rep_factor * qubits ** 2 * toffolis,
        'value_errors': value_errors,
        'phase_errors': phase_errors,
        'empirical_error_rate': total / num_shots,
        'effective_error_rate': eps_plus,
        'repetition_factor': rep_factor,
        'toffoli_count': toffolis,
        'max_toffoli_count': circuit.operation_statistics().num_toffoli_like,
        'num_qubits': qubits,
        'verified_shots': num_shots,
        'circuit_sha256': circuit_hash,
        'seconds': elapsed,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('circuit')
    p.add_argument('--num-shots', type=int, default=102400)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--salt', default='')
    p.add_argument('--log2-delta', type=float, default=-128.0)
    p.add_argument('--workers', type=int, default=None)
    a = p.parse_args()
    print(json.dumps(score(a.circuit, num_shots=a.num_shots, batch_size=a.batch_size,
                           salt=a.salt, log2_delta=a.log2_delta, workers=a.workers), indent=2))


if __name__ == '__main__':
    main()
