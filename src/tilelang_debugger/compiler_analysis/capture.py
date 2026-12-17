"""Observe the result of the existing LayoutInference pass, without changing it."""
from contextlib import contextmanager
import json
import itertools
import math

from .expressions import encode, evaluate


def _shape(values):
    from tvm import tirx
    return [int(v) if isinstance(v, tirx.IntImm) else str(v) for v in values]


def _same_buffer(a, b):
    import tvm
    # Same storage alone is insufficient for differently shaped/offset views.
    return (a.data.same_as(b.data) and a.dtype == b.dtype and a.scope() == b.scope() and tvm.ir.structural_equal(a.shape, b.shape)
            and tvm.ir.structural_equal(a.strides, b.strides)
            and tvm.ir.structural_equal(a.elem_offset, b.elem_offset))


def snapshot(mod, directory, bindings, ordinal):
    import tvm
    from tvm import tirx
    from tilelang.layout import Fragment, Layout
    from tilelang.tools import plot_layout

    entries, buffers, inferred = [], [], []
    def remember(buffer):
        if buffer.scope().startswith('shared') or buffer.scope() == 'local.fragment':
            if not any(buffer.same_as(b) for b in buffers): buffers.append(buffer)
    def visit(node):
        if isinstance(node, tirx.SBlock):
            for b in node.alloc_buffers: remember(b)
            for b, layout in node.annotations.get('layout_map', {}).items():
                remember(b)
                if not any(b.same_as(old) and tvm.ir.structural_equal(layout, previous) for old, previous in inferred):
                    inferred.append((b, layout))
    for function in mod.functions.values():
        if isinstance(function, tirx.PrimFunc): tirx.stmt_functor.post_order_visit(function.body, visit)
    (directory / f'inferred-{ordinal}.json').write_text(tvm.ir.save_json(mod), encoding='utf-8')
    (directory / f'inferred-{ordinal}.py').write_text(mod.script(), encoding='utf-8')
    candidates = [(b, layout) for b, layout in inferred if any(b.same_as(known) for known in buffers)]
    candidates.extend((b, None) for b in buffers if not any(b.same_as(old) for old, _ in inferred))
    for buffer, layout in candidates:
        kind = 'fragment' if isinstance(layout, Fragment) or buffer.scope() == 'local.fragment' else 'shared'
        origin = 'inferred' if layout is not None else 'declared_identity'
        if layout is None and kind == 'shared':
            # LowerTileOp leaves buffers absent from layout_map unremapped.
            layout = Layout(buffer.shape, lambda *indices: indices)
        lid = f'{ordinal}-{len(entries)}'
        entry = dict(id=lid, buffer=str(buffer.name), scope=buffer.scope(), dtype=str(buffer.dtype), kind=kind,
                     shape=_shape(buffer.shape), source=origin, point_ids=[], plot_status='not_available',
                     mapping_status='unavailable', labels=[], inferred_snapshot=f'inferred-{ordinal}.json')
        entry.update(declared_strides=_shape(buffer.strides), declared_elem_offset=str(buffer.elem_offset))
        for pid, bound in bindings.items():
            bound = bound.buffer if isinstance(bound, (tirx.BufferLoad, tirx.BufferRegion)) else bound
            if isinstance(bound, tirx.Buffer) and _same_buffer(buffer, bound): entry['point_ids'].append(pid)
        if layout is None:
            entry['reason'] = 'No inferred fragment layout at this checkpoint'
            entries.append(entry)
            continue
        entry.update(input_shape=_shape(layout.get_input_shape()), output_shape=_shape(layout.get_output_shape()),
                     forward=[str(v) for v in layout.get_forward_index()], layout_text=str(layout))
        if kind == 'fragment':
            entry.update(thread=str(layout.forward_thread), replicate=str(layout.replicate_size))
        else:
            variables = [getattr(v, 'var', v) for v in layout.get_forward_vars()]
            try:
                entry['mapping'] = [encode(v, variables) for v in layout.get_forward_index()]
                entry['mapping_status'] = 'available'
                # Check codec agreement against TVM before persisting it.
                if all(type(n) is int and n > 0 for n in entry['input_shape']):
                    for point in ([0] * len(variables), [n - 1 for n in entry['input_shape']]):
                        expected = [int(tvm.arith.Analyzer().simplify(v)) for v in layout.map_forward_index(point)]
                        if expected != [evaluate(v, point) for v in entry['mapping']]:
                            raise ValueError('offline expression codec differs from TVM mapping')
            except (ValueError, TypeError, AttributeError) as exc:
                entry.pop('mapping', None)
                entry.update(mapping_status='unavailable', reason=str(exc))
            if entry.get('mapping_status') == 'available':
                if 'bitwise_xor' in json.dumps(entry['mapping']):
                    entry['labels'].append('Contains XOR coordinate remapping (not a hardware swizzle mode assertion)')
                shape, output = entry['input_shape'], entry['output_shape']
                if all(type(n) is int and n > 0 for n in shape + output) and math.prod(shape) <= 4096:
                    try:
                        coordinates = [tuple(evaluate(n, point) for n in entry['mapping']) for point in itertools.product(*(range(n) for n in shape))]
                        valid = all(len(p) == len(output) and all(0 <= i < n for i, n in zip(p, output)) for p in coordinates)
                        entry['occupancy'] = dict(logical_elements=len(coordinates), unique_storage_coordinates=len(set(coordinates)),
                                                  output_box_elements=math.prod(output), all_coordinates_in_output_box=valid,
                                                  unused_output_coordinates=math.prod(output)-len(set(coordinates)) if valid else None)
                    except (ValueError, ZeroDivisionError, OverflowError) as exc:
                        entry.pop('mapping', None)
                        entry.update(mapping_status='unavailable', reason=str(exc))
        static = all(type(n) is int and n > 0 for n in entry['input_shape'])
        if not static or math.prod(entry['input_shape']) > 4096 or kind == 'fragment' and (len(entry['input_shape']) != 2 or str(layout.replicate_size) != '1'):
            entry['plot_status'] = 'omitted_shape_or_budget'
        else:
            try:
                plot_layout(layout, save_directory=str(directory), name=f'layout-{lid}', formats='svg')
                entry.update(plot=f'layout-{lid}.svg', plot_status='available')
            except Exception as exc:
                (directory / f'layout-{lid}.svg').unlink(missing_ok=True)
                entry.update(plot_status='unavailable', plot_reason=f'{type(exc).__name__}: {exc}')
        entries.append(entry)
    return entries


@contextmanager
def capture(directory, bindings, enabled=False):
    if not enabled:
        yield
        return
    import tilelang
    from .observation import available, subscribe
    native = available()
    directory.mkdir()
    result = dict(schema='tilelang-layout-v1', checkpoint='after_LayoutInference', status='not_observed', layouts=[], point_links={},
                  backend='native_pass_instrument' if native else 'legacy_factory_hook')
    calls = 0
    def record(mod, name):
        nonlocal calls
        if name.rsplit('.', 1)[-1] != 'LayoutInference':
            return
        result['layouts'].extend(snapshot(mod, directory, bindings, calls))
        calls += 1
        result['status'] = 'captured'

    def factory(*args, **kwargs):
        transform = original(*args, **kwargs)
        def observe(mod):
            lowered = transform(mod)
            record(lowered, 'LayoutInference')
            return lowered
        return observe
    original = tilelang.transform.LayoutInference
    if not native:
        tilelang.transform.LayoutInference = factory
    try:
        if native:
            with subscribe(record):
                yield
        else:
            yield
        if not calls: raise RuntimeError('layout capture: compilation did not invoke LayoutInference')
    finally:
        if not native:
            tilelang.transform.LayoutInference = original
        for pid in bindings:
            ids = [entry['id'] for entry in result['layouts'] if pid in entry['point_ids']]
            result['point_links'][pid] = dict(status='linked' if len(ids) == 1 else 'ambiguous' if ids else 'unmapped', layout_ids=ids,
                                             basis='buffer_storage_identity_shape_strides_offset')
        (directory / 'manifest.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
