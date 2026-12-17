"""Final-IR evidence. Carrier references and print dependencies are separate claims."""
from .regions import tir
from .names import TOKEN


def analyze(mod, copies=()):
    carriers, observations, related = [], [], []
    def loads(expr):
        result = []
        tir.stmt_functor.post_order_visit(expr, lambda n: result.append(n) if isinstance(n, tir.BufferLoad) else None)
        return result

    for function in mod.functions.values():
        if not isinstance(function, tir.PrimFunc):
            continue
        writes = []
        def same_storage(a, b):
            if a.same_as(b):
                return True
            left, right = TOKEN.match(str(a.name)), TOKEN.match(str(b.name))
            return bool(left and right and left.group() == right.group() and str(a.name) == str(b.name))
        def copy_relation(destination, sources, node, context):
            ids = sorted({copy['source_id'] for copy in copies if same_storage(copy['destination'], destination)
                          and any(same_storage(copy['source'], source) for source in sources)})
            if ids:
                related.append(dict(source_ids=ids, ir=str(node), context=context,
                                    basis='explicit_storage_identity_copy_operands', status='related'))

        def pointer(expr):
            if isinstance(expr, tir.Call) and getattr(expr.op, 'name', '').endswith('tvm_access_ptr') and len(expr.args) == 5:
                return expr.args[1]
            return None

        def leaf(node, context):
            tokens = set()
            def variable(n):
                if isinstance(n, tir.Var):
                    match = TOKEN.search(str(n.name))
                    if match:
                        tokens.add(match.group())
            tir.stmt_functor.post_order_visit(node, variable)
            if tokens:
                carriers.append(dict(tokens=sorted(tokens), ir=str(node), context=context))
            if isinstance(node, tir.BufferStore):
                reads = loads(node.value)
                writes.append((node.buffer.data, dict(ir=str(node), context=context), reads))
                copy_relation(node.buffer.data, [read.buffer.data for read in reads], node, context)
            if not isinstance(node, tir.Evaluate) or not isinstance(node.value, tir.Call):
                return
            call = node.value
            if getattr(call.op, 'name', '').endswith('.tma_load') and len(call.args) >= 2:
                dst, src = pointer(call.args[0]), pointer(call.args[1])
                if dst is not None and src is not None:
                    copy_relation(dst, [src], node, context)
                    writes.append((dst, dict(ir=str(node), context=context, intrinsic='tma_load',
                                            source_pointer=str(call.args[1]), barrier=str(call.args[2])), []))
            if not getattr(call.op, 'name', '').endswith('call_extern') or len(call.args) < 12:
                return
            if not isinstance(call.args[0], tir.StringImm) or call.args[0].value != 'printf':
                return
            fmt = call.args[1]
            if not isinstance(fmt, tir.StringImm) or not fmt.value.startswith('TLDBG3|'):
                return
            parts = fmt.value.split('|')
            if len(parts) < 3 or parts[2] != 'D':
                return
            read_buffers = loads(call.args[10]) + loads(call.args[11])
            chains = []
            def trace(load, end, seen, depth=0):
                # A lexical backward slice only; guards and indices are retained,
                # never promoted to a proof of executed reaching definitions.
                choices = [(i, w) for i, w in enumerate(writes[:end]) if w[0].same_as(load.buffer.data)]
                if depth >= 4:
                    return [dict(read=str(load), producers=[], reason='slice_depth_limit')]
                if not choices:
                    return [dict(read=str(load), producers=[], reason='no_preceding_BufferStore; intrinsic/parameter/alias may require adapter')]
                # A guarded last writer is not necessarily the executed writer.
                # Retain alternatives instead of assigning the else arm by order.
                selected = []
                for choice in reversed(choices):
                    selected.append(choice)
                    if not any(c['kind'] == 'branch' for c in choice[1][1]['context']) or len(selected) == 8:
                        break
                entries = []
                for i, (_, record, inputs) in selected:
                    if i in seen:
                        continue
                    entries.append(dict(read=str(load), producers=[record], preceding_write_count=len(choices),
                                        alternative_count=len(selected),
                                        inputs=[item for value in inputs[:4] for item in trace(value, i, seen | {i}, depth + 1)]))
                return entries
            for load in read_buffers:
                chains.extend(trace(load, len(writes), set()))
            observations.append(dict(point=parts[1], ir=str(node), context=context, reads=[str(n) for n in read_buffers],
                                     chains=chains, basis='lexical_buffer_identity_slice',
                                     status='related' if chains else 'anchor_only'))

        def walk(node, context):
            if isinstance(node, tir.SeqStmt):
                for child in node.seq: walk(child, context)
            elif isinstance(node, tir.For):
                walk(node.body, context + [dict(kind='loop', variable=str(node.loop_var), minimum=str(node.min), extent=str(node.extent))])
            elif isinstance(node, tir.IfThenElse):
                walk(node.then_case, context + [dict(kind='branch', condition=str(node.condition), arm='then')])
                if node.else_case is not None:
                    walk(node.else_case, context + [dict(kind='branch', condition=str(node.condition), arm='else')])
            elif isinstance(node, (tir.BufferStore, tir.Evaluate)):
                leaf(node, context)
            elif hasattr(node, 'body'):
                walk(node.body, context)
            elif hasattr(node, 'block'):
                walk(node.block, context)
        walk(function.body, [])
    return dict(carriers=carriers, observations=observations, related=related)
