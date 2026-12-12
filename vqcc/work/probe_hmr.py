"""Probe: does hmr measure in the Z basis, and does push_condition+swap act as a
classical conditional?"""

import numpy as np

import kickmix as km

N = 8  # shots

b = km.CircuitBuilder()
q = b.create_quantum_register(4, name='q')
bit = b.alloc_bits(1)[0]
b.ccx(q[0], q[1], q[2])
b.hmr(q[2], bit)
b.push_condition(bit)
b.swap(km.array([q[3]]), km.array([q[0]]))
b.pop_condition()
circ = b.finish_circuit()

sim = km.Simulator(batch_size=N, debug_print=False, counting_operations=False, seed=7)
sim.use_same_registers_as(circ)
rng = np.random.default_rng(0)
a = rng.integers(0, 2, (N, 2)).astype(bool)
sim.write_across_shots(km.array([q[0]]), a[:, 0:1].T)
sim.write_across_shots(km.array([q[1]]), a[:, 1:2].T)
sim.write_across_shots(km.array([q[3]]), np.zeros((1, N), dtype=bool))
sim.do(circ)
q0, q3 = (sim.read_across_shots(km.array([x]))[0] for x in (q[0], q[3]))
andv = a[:, 0] & a[:, 1]
print('a0  ', a[0].astype(int))
print('a1  ', a[:, 1].astype(int))
print('and ', andv.astype(int))
print('q3  ', q3.astype(int))
print('MATCH_AND', bool((q3 == andv).all()), 'MATCH_NONE', bool((q3 == ~andv).all()))
