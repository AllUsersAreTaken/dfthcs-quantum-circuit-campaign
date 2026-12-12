"""Spawn-safe parallel driver for the official invsqrt verifier.

The official `verify()` distributes chunks with a `fork`-only process pool, so on
Windows it falls back to one process (about an hour for the full domain). This
driver copies the official per-chunk math exactly and distributes the same chunks
with a `spawn` pool. Same circuit hash -> same seeds -> same chunks -> the same
numbers, only faster.

Usage:
    python km_parallel.py CIRCUIT.kmb [--max-x N] [--workers N] [--salt S]
                          [--shots-per-x 64]
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import pathlib
import sys
import time

import numpy as np

_V = None  # the imported official verifier module, set by the initializer
_CFG: dict = {}  # spec, circuit, regs, batch_size, reference; filled by the initializer


def _init(circuit_path: str, max_x: int | None, shots_per_x: int, batch_size: int) -> None:
    global _V
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / 'vqcc/third_party/verifiers'))
    import invsqrt.verify_submission_invsqrt as v

    _V = v
    circuit = v.km.Circuit.from_file(circuit_path, format='kmb')
    spec = v.ProblemSpecInvSqrt.for_n_p(10, shots_per_x=shots_per_x)
    if max_x is not None:
        spec = v.dataclasses.replace(spec, max_x=max_x)
    x_reg, scratch = v.validate_registers(circuit, spec)
    target, tol = v.reference_values(spec, np.arange(1, spec.max_x + 1, dtype=np.uint64))
    _CFG.update(spec=spec, circuit=circuit, regs=(x_reg, scratch), batch_size=batch_size,
                reference=(target, tol))


def _run_chunk(task: tuple[int, int, int]) -> tuple[int, tuple[float, int], int, int, int]:
    """Verbatim logic of the official `run_chunk`."""
    chunk_start, chunk_stop, sim_seed = task
    v = _V
    spec = _CFG['spec']
    circuit = _CFG['circuit']
    x_reg, scratch = _CFG['regs']
    batch_size = _CFG['batch_size']
    target, tol = _CFG['reference']

    sim = v.km.Simulator(batch_size=batch_size, debug_print=False, counting_operations=True, seed=sim_seed)
    min_margin = 1 << 64
    worst = (-1.0, 0)
    for start in range(chunk_start, chunk_stop, batch_size):
        xs = v.sample_shots(spec, start, start + batch_size)
        sim.clear_for_shot()
        sim.write_across_shots(x_reg, v.to_bits(xs, spec.width))
        sim.do(circuit)

        if not np.array_equal(v.from_bits(sim.read_across_shots(x_reg)), xs):
            raise AssertionError('x was not restored.')
        if len(scratch):
            dirty = sim.read_across_shots(scratch).any(axis=1)
            if dirty.any():
                raise AssertionError(
                    f'Scratch qubit {scratch[int(np.argmax(dirty))]} did not return to |0>.')

        theta = np.array([v.half_turns_to_units(sim.read_shot_phase(i)) for i in range(batch_size)],
                         dtype=np.uint64)
        allowed = tol[xs - np.uint64(1)]
        error = (theta - target[xs - np.uint64(1)]).view(np.int64)
        used = np.abs(error).view(np.uint64)
        bad = np.flatnonzero(used > allowed)
        if len(bad):
            i = bad[0]
            raise AssertionError(f'x={xs[i]}: phase error {error[i] / 2**64:.3e} turns '
                                 f'exceeds tolerance {allowed[i] / 2**64:.3e}.')
        ratio = np.divide(used, allowed, out=np.zeros(batch_size), where=allowed > 0)
        min_margin = min(min_margin, int((allowed - used).min()))
        worst = max(worst, (float(ratio.max()), -int(xs[ratio == ratio.max()].min())))

    stats = sim.operation_statistics()
    return (min_margin, worst, int(stats.num_toffoli_like), int(stats.num_t_like),
            int(stats.num_z_pow(min_clifford_hierarchy_level=4)))


def score(circuit_path: str, *, max_x: int | None = None, shots_per_x: int = 64,
          salt: str = '', workers: int | None = None, batch_size: int = 256) -> dict:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / 'vqcc/third_party/verifiers'))
    import invsqrt.verify_submission_invsqrt as v

    circuit = v.km.Circuit.from_file(circuit_path, format='kmb')
    spec = v.ProblemSpecInvSqrt.for_n_p(10, shots_per_x=shots_per_x)
    if max_x is not None:
        spec = v.dataclasses.replace(spec, max_x=max_x)
    num_shots = spec.num_shots
    if num_shots % batch_size:
        raise ValueError(f'num_shots {num_shots} is not a multiple of batch_size={batch_size}')

    circuit_hash = v._circuit_sha256(circuit)
    x_reg, scratch = v.validate_registers(circuit, spec)
    target, tol = v.reference_values(spec, np.arange(1, spec.max_x + 1, dtype=np.uint64))
    if tol[-1] < 1 << 16:
        raise ValueError('The tolerance is too small for 64-bit phase arithmetic.')
    base_seed = v._initial_seed(circuit_hash, salt)

    chunk_shots = v.BATCHES_PER_CHUNK * batch_size
    starts = list(range(0, num_shots, chunk_shots))
    seeds = np.random.SeedSequence(base_seed, pool_size=8).generate_state(
        4 * len(starts), dtype=np.uint64).reshape(-1, 4)
    tasks = [(s, min(s + chunk_shots, num_shots), int.from_bytes(seeds[i], 'little'))
             for i, s in enumerate(starts)]

    t0 = time.monotonic()
    workers = workers or mp.cpu_count()
    workers = min(workers, len(tasks))
    initargs = (str(circuit_path), max_x, shots_per_x, batch_size)
    with mp.get_context('spawn').Pool(workers, initializer=_init, initargs=initargs) as pool:
        results = pool.map(_run_chunk, tasks, chunksize=1)
    elapsed = time.monotonic() - t0

    min_margin = min(r[0] for r in results)
    worst = max(r[1] for r in results)
    toffoli_count = sum(r[2] for r in results) / num_shots
    t_base = sum(r[3] for r in results) / num_shots
    n_rot = sum(r[4] for r in results) / num_shots
    eps = np.pi * min_margin / 2**64 / n_rot if n_rot else None
    if n_rot and not eps > 0:
        raise AssertionError('No tolerance left for rotation synthesis error.')
    t_count = t_base + (n_rot * v.rotation_t_count(eps) if n_rot else 0)
    toffolis = toffoli_count + t_count / v.T_PER_TOFFOLI
    return {
        'status': 'PASS',
        'score': circuit.num_qubits * toffolis,
        'toffoli_equivalent': toffolis,
        'toffoli_count': toffoli_count,
        'max_toffoli_count': circuit.operation_statistics().num_toffoli_like,
        't_count': t_base,
        'rotation_count': n_rot,
        'rotation_eps': eps,
        'num_qubits': circuit.num_qubits,
        'num_ops': len(circuit),
        'verified_shots': num_shots,
        'worst_error_over_tolerance': worst[0],
        'worst_x': -worst[1],
        'circuit_sha256': circuit_hash,
        'seconds': elapsed,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('circuit')
    p.add_argument('--max-x', type=int, default=None)
    p.add_argument('--shots-per-x', type=int, default=64)
    p.add_argument('--salt', default='')
    p.add_argument('--workers', type=int, default=None)
    a = p.parse_args()
    try:
        print(json.dumps(score(a.circuit, max_x=a.max_x, shots_per_x=a.shots_per_x,
                               salt=a.salt, workers=a.workers), indent=2))
    except (AssertionError, ValueError, RuntimeError, OSError) as ex:
        print(json.dumps({'status': 'FAIL', 'error': str(ex)}, indent=2))
        sys.exit(1)


if __name__ == '__main__':
    main()
