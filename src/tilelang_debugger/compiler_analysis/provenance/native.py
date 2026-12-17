"""Read native statement Spans; do not mutate compiler IR or pass factories."""
from collections import Counter
from contextlib import contextmanager

from ..observation import subscribe
from ...source_analysis.span_map import resolve
from .artifacts import Capture, snapshot
from .regions import tir


def fragments(mod, mapping):
    from tilelang.ir import get_stmt_span
    found, counts = [], Counter()
    def visit(node):
        if not isinstance(node, (tir.Evaluate, tir.BufferStore)):
            return
        s = get_stmt_span(node)
        span = None if s is None or s.source_name is None else dict(
            file=str(s.source_name.name), line=int(s.line), end_line=int(s.end_line),
            column=int(s.column), end_column=int(s.end_column))
        ids = resolve(mapping, span)
        counts['linked' if len(ids) == 1 else 'ambiguous' if ids else 'unmapped'] += 1
        if len(ids) == 1:
            found.append(dict(source_id=ids[0], ir=str(node), span=span, basis='native_source_span'))
    for function in mod.functions.values():
        if isinstance(function, tir.PrimFunc):
            tir.stmt_functor.post_order_visit(function.body, visit)
    return found, dict(counts)


class NativeCapture(Capture):
    def __init__(self, directory, sources, points, mapping):
        super().__init__(directory, sources, points)
        self.mapping = mapping
        self.result.update(backend='native_span', source_map=mapping, limitations=[
            'Native Span links identify surviving statements, not complete operation coverage.',
            'Macro definition locations and lost/ambiguous source spans remain unmapped.',
        ])

    def observe(self, mod, name):
        stages = {'LayoutInference': 'tile', 'LowerTileOp': 'expanded'}
        stage = stages.get(name.rsplit('.', 1)[-1])
        if stage is None:
            return
        ordinal = sum(c['stage'] == stage for c in self.result['checkpoints'])
        label = f'{stage}-{ordinal}'
        snapshot(self.directory, label, mod)
        records, counts = fragments(mod, self.mapping)
        self.result['checkpoints'].append(dict(stage=stage, file=label + '.py',
                                               operations=[], regions=[], native_fragments=records,
                                               native_span_counts=counts))

    def device_evidence(self, device):
        evidence = super().device_evidence(device)
        records, counts = fragments(device, self.mapping)
        evidence.update(native_fragments=records, native_span_counts=counts)
        return evidence


@contextmanager
def capture(directory, function, sources, points, mapping):
    directory.mkdir()
    state = NativeCapture(directory, sources, points, mapping)
    with subscribe(state.observe):
        yield state
        if {c['stage'] for c in state.result['checkpoints']} != {'tile', 'expanded'}:
            raise RuntimeError('native provenance checkpoints not observed; compilation cache must be disabled')
