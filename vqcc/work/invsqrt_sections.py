"""Attribute the invsqrt circuit's Toffolis to the innermost open INFO_TAG section."""

from __future__ import annotations

import collections
import sys

path = sys.argv[1] if len(sys.argv) > 1 else 'invsqrt_ref.kmx'
counts: collections.Counter = collections.Counter()
stack: list[str] = []
total = 0
for line in open(path, encoding='utf-8'):
    body = line.split('#')[0].strip()
    if not body:
        continue
    name = body.split()[0]
    if name == 'INFO_TAG':
        tag = body[len('INFO_TAG'):].strip().strip('"')
        if tag.startswith('@enter:'):
            stack.append(tag[len('@enter:'):])
        elif stack:
            stack.pop()
        continue
    if name in ('CCX', 'CCZ', 'CSWAP'):
        total += 1
        counts['/'.join(stack) if stack else '<none>'] += 1

print(f'total toffoli-like gates: {total}')
print(f'{"gates":>7}  {"share":>6}  section (outer/inner)')
for key, n in counts.most_common(25):
    print(f'{n:>7}  {100 * n / total:>5.1f}%  {key}')
