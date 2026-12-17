"""Attach source metadata without adding an execution instruction."""
import inspect

PREFIX = 'tldbg-source://'
ANNOTATION = 'tldbg_source_id'


def source_operation(value, source_id):
    from ..observation import native_provenance
    # The wrapper anchors staged source lines only. Preserve native Span and the
    # original object; no custom annotation is necessary on the upstream path.
    return value if native_provenance() else operation(value, source_id)


def operation(value, source_id):
    from tilelang import tvm
    tir = getattr(tvm, 'tirx', None) or tvm.tir
    if not isinstance(value, tir.Call):
        # Macro-only operations have no returned node. Keep their normal behavior;
        # their source entry will explicitly remain unmapped.
        return value
    span = tvm.ir.Span(tvm.ir.SourceName(PREFIX + source_id), 1, 1, 1, 1)
    kwargs = dict(span=span)
    if 'annotations' in inspect.signature(tir.Call).parameters:
        annotations = dict(value.annotations or {})
        if ANNOTATION in annotations:
            raise ValueError('reserved source provenance annotation already exists')
        annotations[ANNOTATION] = tir.StringImm(source_id)
        kwargs['annotations'] = annotations
    return tir.Call(value.dtype, value.op, value.args, **kwargs)


def identity(node):
    annotations = getattr(node, 'annotations', None)
    if annotations is not None and ANNOTATION in annotations:
        value = annotations[ANNOTATION]
        return str(getattr(value, 'value', value))
    span = getattr(node, 'span', None)
    name = str(span.source_name.name) if span is not None else ''
    return name[len(PREFIX):] if name.startswith(PREFIX) else None
