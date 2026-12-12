"""Dump every exported kickmix primitive with its signature and docstring."""

import inspect
import pathlib

import kickmix as km

OUT = pathlib.Path(__file__).with_name('api_audit.log')
lines = []


def dump(cls_name, obj):
    lines.append(f'===== {cls_name} =====')
    for name in sorted(dir(obj)):
        if name.startswith('__'):
            continue
        attr = getattr(obj, name, None)
        try:
            sig = str(inspect.signature(attr))
        except (TypeError, ValueError):
            sig = '(?)'
        doc = (inspect.getdoc(attr) or '').strip().replace('\n', ' | ')
        lines.append(f'{name}{sig}\n    DOC: {doc[:600]}')


dump('kickmix module', km)
dump('CircuitBuilder', km.CircuitBuilder)
dump('Circuit', km.Circuit)
dump('Simulator', km.Simulator)
dump('OperationStatistics', km.OperationStatistics)

text = '\n'.join(lines)
OUT.write_text(text)
print(f'wrote {OUT} ({len(text)} chars)')
for kw in ('measure', 'basis', 'classical', 'bit', 'reset'):
    hits = [ln for ln in text.splitlines() if kw in ln.lower()]
    print(f'--- occurrences of {kw!r}: {len(hits)}')
