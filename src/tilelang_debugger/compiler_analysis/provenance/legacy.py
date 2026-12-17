"""Compile-scoped three-checkpoint capture; all hooks restored on failure."""
from contextlib import contextmanager

from .regions import mark, collect, strip, tir
from .names import tag_temporaries, tag_buffers, graph
from .frontend import identity


from .artifacts import Capture, snapshot


@contextmanager
def capture(directory, function, sources, points, enabled=False, bindings=None):
    if not enabled:
        yield None
        return
    import tilelang
    directory.mkdir()
    state = Capture(directory, sources, points)
    state.frontend(function)
    native_layouts = False
    originals = {name: getattr(tilelang.transform, name) for name in ('LayoutInference', 'LowerTileOp')}
    counts = dict.fromkeys(originals, 0)
    def factory(name):
        def wrapped(*args, **kwargs):
            transform = originals[name](*args, **kwargs)
            def invoke(mod):
                nonlocal native_layouts
                ordinal = counts[name]
                counts[name] += 1
                if name == 'LayoutInference':
                    from tilelang import tvm
                    keys = list(bindings or {})
                    # Native Layout objects depend on canonical internal Vars that
                    # JSON roundtripping does not preserve in the tested TVM builds.
                    # Keep these modules native; object identity and local regions
                    # still provide provenance without serializing them back in.
                    native_layouts = any(n['type'] in {'tl.Layout', 'tl.Fragment'} for n in graph(mod)['nodes'])
                    if native_layouts:
                        data_names = []
                        state.result['identity_strategy'] = 'native_objects_for_declared_layouts'
                    elif keys:
                        packed, data_names = tag_buffers(tvm.runtime.convert([mod, *(bindings[k] for k in keys)]))
                        mod = packed[0]
                        bindings.update(zip(keys, packed[1:]))
                    else:
                        mod, data_names = tag_buffers(mod)
                    state.result.setdefault('data_names', []).extend(data_names)
                    result = transform(mod)
                    label = f'tile-{ordinal}'
                    snapshot(directory, label, result)
                    _, ops = mark(result)
                    state.result['checkpoints'].append(dict(stage='tile', file=label + '.py', operations=ops))
                    return result
                label = f'expanded-{ordinal}'
                def remember(node):
                    if not isinstance(node, tir.Call) or not getattr(node.op, 'name', '').endswith('.copy') or not identity(node):
                        return
                    buffers = []
                    for argument in list(node.args)[:2]:
                        found = []
                        tir.stmt_functor.post_order_visit(argument, lambda n: found.append(n.buffer.data) if isinstance(n, tir.BufferLoad) else None)
                        if len(found) != 1:
                            return
                        buffers.append(found[0])
                    if len(buffers) == 2:
                        state.copies.append(dict(source_id=identity(node), source=buffers[0], destination=buffers[1]))
                for f in mod.functions.values():
                    if isinstance(f, tir.PrimFunc):
                        tir.stmt_functor.post_order_visit(f.body, remember)
                marked, ops = mark(mod, len(state.result['operations']))
                state.result['operations'].extend(ops)
                result = transform(marked)
                snapshot(directory, label, result)
                state.result['checkpoints'].append(dict(stage='expanded', file=label + '.py', regions=collect(result)))
                try:
                    if native_layouts:
                        result, variables = strip(result), []
                    else:
                        result, variables, _ = tag_temporaries(result)
                    state.result['variables'].extend(variables)
                except ValueError as exc:
                    # Unsupported metadata/binder traversal loses optional carriers,
                    # not the exact checkpoint evidence or the original computation.
                    state.result.setdefault('limitations', []).append(str(exc))
                    result = strip(result)
                return result
            return invoke
        return wrapped
    try:
        for name in originals:
            setattr(tilelang.transform, name, factory(name))
        yield state
        if not all(counts.values()):
            raise RuntimeError('provenance checkpoints not observed; compilation cache must be disabled')
    finally:
        for name, original in originals.items():
            setattr(tilelang.transform, name, original)
