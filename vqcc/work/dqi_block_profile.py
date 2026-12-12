"""Attribute the per-iteration dqi Toffoli cost to each helper block.

Builds the decoder with `n_iters=2` once normally, then once per helper with that
helper replaced by a no-op. The drop in `num_toffoli_like` is that block's exact
cost. The patched circuits are not correct; only the counts matter.

Usage:
    python dqi_block_profile.py
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / 'vqcc/third_party/verifiers'))

import kickmix as km  # noqa: E402
import dqi.dqi_reference_circuit as ref  # noqa: E402

DECODER = ref.ProosAndZalkaDecoder
BLOCKS = (
    '_update_flag',
    '_update_metadata',
    '_update_counter',
    '_update_halting_counter',
    '_multiply_and_add_or_sub',
    '_shift_b_array_right',
    '_swap_a_and_b',
    '_counter_controls',
    '_del_counter_controls',
)


def build(n_iters: int, patch: str | None = None) -> int:
    builder = km.CircuitBuilder()
    syndromes = [builder.create_quantum_register(12, name=f'S{i}') for i in range(70)]
    errors = [builder.create_classical_register(12, name=f'E{j}') for j in range(4095)]
    decoder = DECODER(70, km.GF2Field(12))
    saved = None
    if patch is not None:
        if patch == '_xor_threshold':
            saved = ref._xor_threshold
            ref._xor_threshold = lambda *a, **k: None
        else:
            saved = DECODER.__dict__[patch]
            if patch == '_update_flag':
                # Returns four control qubits that the caller keeps using.
                def stub(self, builder, *a, **k):
                    return tuple(builder.alloc_qubits(4))
                setattr(DECODER, patch, stub)
            elif patch == '_counter_controls':
                def stub_static(builder, *a, **k):
                    return tuple(builder.alloc_qubits(4))
                setattr(DECODER, patch, staticmethod(stub_static))
            elif isinstance(saved, staticmethod):
                setattr(DECODER, patch, staticmethod(lambda *a, **k: None))
            else:
                setattr(DECODER, patch, lambda self, *a, **k: None)
    try:
        decoder.build_syndrome_decoding_mbuc(
            builder, syndromes=syndromes, error_mbuc=errors, n_iters=n_iters
        )
    finally:
        if patch is not None:
            if patch == '_xor_threshold':
                ref._xor_threshold = saved
            else:
                setattr(DECODER, patch, saved)
    return builder.finish_circuit().operation_statistics().num_toffoli_like


def main() -> None:
    one, two = build(1), build(2)
    per_iter = two - one
    print(f'n_iters=1 {one:,}  n_iters=2 {two:,}  per iteration {per_iter:,}\n')
    rows = []
    for name in BLOCKS + ('_xor_threshold',):
        drop = two - build(2, patch=name)
        rows.append((drop, name))
    for drop, name in sorted(rows, reverse=True):
        print(f'{name:>26} {drop:>8,}  {100.0 * drop / per_iter:5.1f}% of an iteration')


if __name__ == '__main__':
    main()
