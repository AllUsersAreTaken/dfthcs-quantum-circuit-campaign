"""Compare the circuit's computed y1 with the model, bit for bit."""

import numpy as np

import invsqrt_table as it
import kickmix as km

DESIGN = it.Design(w0=28, w1=22, w2=15, w3=10)


def circuit_y1(design, xs):
    circuit = it.build(design, compute_only=True)
    regs = circuit.register_data
    y1 = list(regs['y1'])
    x_reg = list(regs['x'])
    sim = km.Simulator(batch_size=len(xs), counting_operations=False, seed=0)
    sim.clear_for_shot()
    bits = np.array([[(int(v) >> i) & 1 == 1 for v in xs] for i in range(len(x_reg))])
    sim.write_across_shots(km.array(x_reg), bits)
    sim.do(circuit)
    out = sim.read_across_shots(km.array(y1))
    return sum(int(out[i].astype(int)[0]) << i for i in range(len(y1)))


for x in (2, 5, 100, 12345):
    got = circuit_y1(DESIGN, [x])
    want, s = it.model(DESIGN, np.array([x]))
    print(f'x={x:>8}  circuit y1={got:>15}  model y1={int(want[0]):>15}  s={int(s[0])}  '
          f'ratio={got / max(int(want[0]), 1):.6f}')
