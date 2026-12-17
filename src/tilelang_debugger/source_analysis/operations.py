"""Source identities for explicit TileLang operation calls (no compiler imports)."""
import ast
import hashlib

OPERATIONS = {'copy', 'gemm', 'fill', 'clear', 'reduce', 'reduce_sum', 'reduce_max',
              'reduce_min', 'reduce_abssum', 'reduce_absmax', 'atomic_add', 'atomic_max', 'atomic_min'}


def annotate(tree, source, helper):
    """Wrap original calls before observation insertion; never wrap debug copies."""
    revision = hashlib.sha256(source.encode()).hexdigest()
    inventory = []

    class Operations(ast.NodeTransformer):
        def __init__(self):
            self.functions = []
            self.active = False

        def visit_FunctionDef(self, node):
            old = self.active
            self.functions.append(node.name)
            self.active = any(ast.unparse(d.func if isinstance(d, ast.Call) else d) == 'T.prim_func' for d in node.decorator_list)
            node = self.generic_visit(node)
            self.functions.pop()
            self.active = old
            return node

        def visit_Call(self, node):
            name = ast.unparse(node.func)
            if not self.active or not name.startswith('T.') or name[2:] not in OPERATIONS:
                return self.generic_visit(node)
            identity = f'{revision}:{node.lineno}:{node.col_offset}:{node.end_lineno}:{node.end_col_offset}'
            sid = 's' + hashlib.sha256(identity.encode()).hexdigest()[:20]
            inventory.append(dict(id=sid, function='.'.join(self.functions), kind=name[2:],
                                  line=node.lineno, end_line=node.end_lineno, column=node.col_offset,
                                  source=ast.get_source_segment(source, node), source_sha256=revision))
            node = self.generic_visit(node)
            return ast.copy_location(ast.Call(func=ast.Name(id=helper, ctx=ast.Load()),
                                              args=[node, ast.Constant(sid)], keywords=[]), node)

    return Operations().visit(tree), inventory


def inventory(source):
    return annotate(ast.parse(source), source, '_unused')[1]
