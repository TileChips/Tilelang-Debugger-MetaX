"""Source-only rewriting from the prepared control-flow model."""
import ast

from ..source_analysis.normalize import normalized


def inject(source, points, *, enabled=True, ir_provenance=False):
    tree = normalized(source)
    prefix = points[0]['prefix']
    if ir_provenance:
        from ..source_analysis.operations import annotate
        tree, _ = annotate(tree, source, f'{prefix}_operation')
    loop_kinds = {'serial', 'unroll', 'parallel', 'pipeline', 'while'}
    loops = {s['line']: s for p in points for s in p['scopes'] if s['kind'] in loop_kinds}
    from ..source_analysis.functions import Functions, body_nodes
    functions = Functions(tree)
    build_points = {}
    for function in functions.functions:
        kernel_lines = {n.lineno for owner in functions.reachable(function)
                        for n in body_nodes(owner) if isinstance(n, ast.With)}
        build_points[function.lineno] = [p['id'] for p in points if p['kernel_line'] in kernel_lines]
    # A direct child of the kernel root is visited once by every participating
    # thread. Close that observation immediately, so its counters and printf do
    # not remain live across later register-budget changes in user code.
    # Roots with returns keep the existing exit-aware closure placement.
    early_finish = set()
    for root in (n for n in ast.walk(tree) if isinstance(n, ast.With)):
        if any(isinstance(n, ast.Return) for n in ast.walk(root)):
            continue
        direct_lines = {n.lineno for n in root.body}
        early_finish.update(p['id'] for p in points if p['kernel_line'] == root.lineno and p['line'] in direct_lines)

    def statements(text):
        return ast.parse(text).body

    def tuple_code(values):
        return '(' + ','.join(values) + (',' if values else '') + ')'

    def counter(p):
        return f"{prefix}_{p['id']}_counter"

    def end(p):
        completion = ', rendezvous=True' if p['id'] in early_finish else ''
        return statements(f"{prefix}_finish({p['id']!r}, {counter(p)}{completion})")

    class Insert(ast.NodeTransformer):
        def __init__(self):
            self.roots = []

        def visit_FunctionDef(self, node):
            # Only wrap the frontend function that owns these lexical roots.
            own = build_points[node.lineno]
            decorators = [i for i, d in enumerate(node.decorator_list) if ast.unparse(d) == 'T.prim_func' or isinstance(d, ast.Call) and ast.unparse(d.func) == 'T.prim_func']
            if decorators and own:
                for i in decorators:
                    node.decorator_list[i] = ast.Call(func=ast.Name(id=f'{prefix}_building', ctx=ast.Load()), args=[node.decorator_list[i], ast.parse(repr(own), mode='eval').body], keywords=[])
            old = self.roots
            self.roots = []
            node = self.generic_visit(node)
            self.roots = old
            return node

        def visit_With(self, node):
            roots = [p for p in points if p['kernel_line'] == node.lineno]
            old = self.roots
            if roots and enabled:
                self.roots = roots
            node = self.generic_visit(node)
            if roots and enabled:
                # Kernel/ClusterKernel accept a prelude. Keep the user's code
                # and append an inline predicate opaque to pre-specialization
                # simplification. Conditional launch expressions use both arms.
                for item in node.items:
                    for call in ast.walk(item.context_expr):
                        if not isinstance(call, ast.Call) or ast.unparse(call.func) not in ('T.Kernel', 'T.ClusterKernel'):
                            continue
                        prelude_keyword = next((k for k in call.keywords if k.arg == 'prelude'), None)
                        value = ast.Call(func=ast.Name(id=f'{prefix}_with_prelude', ctx=ast.Load()),
                                         args=[] if prelude_keyword is None else [prelude_keyword.value], keywords=[])
                        if prelude_keyword is None:
                            call.keywords.append(ast.keyword(arg='prelude', value=value))
                        else:
                            prelude_keyword.value = value
                node.body[:0] = [n for p in roots for n in statements(f"{counter(p)} = {prefix}_start({p['id']!r})")]
                node.body.extend(n for p in roots if p['id'] not in early_finish for n in end(p))
            self.roots = old
            return node

        def visit_Return(self, node):
            # The fixed frontend decides whether this return is legal. Do not
            # move/evaluate its value: nonempty returns here need a dedicated adapter.
            if self.roots and node.value is not None:
                from ..instrument import Unsupported
                raise Unsupported('value-return inside kernel needs a frontend return adapter')
            return [n for p in self.roots for n in end(p)] + [node] if self.roots else node

        def visit_For(self, node):
            node = self.generic_visit(node)
            s = loops.get(node.lineno)
            if not s or not enabled:
                return node
            prelude = []
            # Consume the analyzer's evaluation plan. The frontend adapter
            # decides binding semantics from the actual object, not AST names.
            for argument in s['arguments']:
                i, name = argument['index'], argument['binding']
                original = node.iter.args[i] if argument['slot'] == 'positional' else node.iter.keywords[i].value
                if ast.unparse(original) != argument['expression']:
                    raise ValueError('loop argument differs from source evaluation plan')
                value = ast.Call(func=ast.Name(id=f'{prefix}_reference', ctx=ast.Load()), args=[original], keywords=[])
                prelude.append(ast.Assign(targets=[ast.Name(id=name, ctx=ast.Store())], value=value))
                if argument['slot'] == 'positional':
                    node.iter.args[i] = ast.Name(id=name, ctx=ast.Load())
                else:
                    node.iter.keywords[i].value = ast.Name(id=name, ctx=ast.Load())
            node.body[:0] = [n for alias, original in zip(s['aliases'], s['names']) for n in statements(f'{alias} = {prefix}_reference({original})')]
            return prelude + [node]

        def visit_While(self, node):
            node = self.generic_visit(node)
            s = loops.get(node.lineno)
            if not s or not enabled:
                return node
            name = s['ordinal'].removesuffix('[0]')
            before = statements(f'{name} = {prefix}_ordinal()')
            node.body[:0] = statements(f'{name}[0] = {name}[0] + 1')
            return before + [node]

        def visit(self, node):
            out = super().visit(node)
            if isinstance(node, ast.stmt):
                matching = [p for p in points if p['line'] == node.lineno]
                if matching and enabled:
                    def observation(p):
                        scopes = [s for s in p['scopes'] if s['kind'] in loop_kinds]
                        coords = tuple_code([a for s in scopes for a in s['aliases']])
                        ordinals = tuple_code([s['ordinal'] for s in scopes])
                        if p.get('mode') == 'access':
                            spec = p['access_spec']
                            other = spec['destination' if spec.get('side') == 0 else 'source'] if spec['kind'] == 'copy' else 'None'
                            return statements(f"{prefix}_observe_access({spec['expression']}, {other}, {spec['predicate']}, {p['id']!r}, {counter(p)}, {coords}, {ordinals})")
                        return statements(f"{prefix}_observe({p['buffer']}, {p['id']!r}, {counter(p)}, {coords}, {ordinals})")
                    def capture(p):
                        return observation(p) + (end(p) if p['id'] in early_finish else [])
                    body = out if isinstance(out, list) else [out]
                    return [n for p in matching if p['when'] == 'before' for n in capture(p)] + body + [n for p in matching if p['when'] == 'after' for n in capture(p)]
            return out

    tree = Insert().visit(tree)
    pos = int(bool(tree.body and isinstance(tree.body[0], ast.Expr) and isinstance(tree.body[0].value, ast.Constant) and isinstance(tree.body[0].value.value, str)))
    while pos < len(tree.body) and isinstance(tree.body[pos], ast.ImportFrom) and tree.body[pos].module == '__future__':
        pos += 1
    tree.body.insert(pos, ast.ImportFrom(module='tilelang_debugger.emitters.unified', names=[ast.alias(name=n, asname=f'{prefix}_{n}') for n in ('start', 'finish', 'observe', 'ordinal', 'iteration')], level=0))
    tree.body.insert(pos, ast.ImportFrom(module='tilelang_debugger.emitters.thread_domains', names=[ast.alias(name='with_prelude', asname=f'{prefix}_with_prelude')], level=0))
    tree.body.insert(pos, ast.ImportFrom(module='tilelang_debugger.frontend.bindings', names=[ast.alias(name='reference', asname=f'{prefix}_reference')], level=0))
    if any(p.get('mode') == 'access' for p in points):
        tree.body.insert(pos, ast.ImportFrom(module='tilelang_debugger.emitters.access', names=[ast.alias(name='observe_access', asname=f'{prefix}_observe_access')], level=0))
    tree.body.insert(pos, ast.ImportFrom(module='tilelang_debugger.runtime.builds', names=[ast.alias(name='building', asname=f'{prefix}_building')], level=0))
    if ir_provenance:
        tree.body.insert(pos, ast.ImportFrom(module='tilelang_debugger.compiler_analysis.provenance.frontend', names=[ast.alias(name='source_operation', asname=f'{prefix}_operation')], level=0))
    return ast.unparse(ast.fix_missing_locations(tree)) + '\n'
