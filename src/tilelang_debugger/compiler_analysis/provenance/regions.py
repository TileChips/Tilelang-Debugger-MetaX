"""Short-lived operation regions around LowerTileOp, removed before later passes."""
from tilelang import tvm
from .frontend import identity

tir = getattr(tvm, 'tirx', None) or tvm.tir
KEY = 'tldbg.source_op'


def tile_call(node):
    if not isinstance(node, tir.Evaluate) or not isinstance(node.value, tir.Call):
        return False
    name = getattr(node.value.op, 'name', '')
    return name.startswith('tl.tileop.') or name in {'tl.copy', 'tl.gemm', 'tl.fill', 'tl.reduce'}


def transform(mod, post):
    result = tvm.IRModule(mod.functions, attrs=mod.attrs)
    for gv, function in mod.functions.items():
        if isinstance(function, tir.PrimFunc):
            result.update_func(gv, function.with_body(tir.stmt_functor.ir_transform(function.body, None, post)))
    return result


def mark(mod, offset=0):
    entries = []
    def post(node):
        if not tile_call(node):
            return None
        oid = f'op{offset + len(entries):06d}'
        entries.append(dict(id=oid, source_id=identity(node.value) or identity(node), kind=str(node.value.op.name),
                            ir=str(node)))
        return tir.AttrStmt(tir.StringImm(oid), KEY, tir.StringImm(oid), node)
    return transform(mod, post), entries


def collect(mod):
    entries = []
    def visit(node):
        if isinstance(node, tir.AttrStmt) and node.attr_key == KEY:
            entries.append(dict(id=node.value.value, ir=str(node.body)))
    for function in mod.functions.values():
        if isinstance(function, tir.PrimFunc):
            tir.stmt_functor.post_order_visit(function.body, visit)
    return entries


def strip(mod):
    return transform(mod, lambda node: node.body if isinstance(node, tir.AttrStmt) and node.attr_key == KEY else None)
