"""Source operation labels and checks backed by explicit value observations."""
import ast
import math
import re

from .values import decode, identity
from ..numerics import json_number


_SENSITIVE_CALLS = {
    'T.sqrt': 'sqrt', 'T.rsqrt': 'rsqrt', 'T.log': 'log', 'T.log2': 'log',
    'T.exp': 'exp', 'T.exp2': 'exp2',
}


def _root_name(node):
    while isinstance(node, ast.Subscript):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def _operand(kind, node):
    operand = ast.unparse(node)
    return dict(kind=kind, operand=operand, buffer=_root_name(node) or operand)


def describe(source, line):
    empty = dict(statement='', calls=[], sensitive=[], conversion=None)
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return empty
    nodes = [n for n in ast.walk(tree) if isinstance(n, ast.stmt) and n.lineno == line]
    if len(nodes) != 1:
        return empty

    statement = nodes[0]
    sensitive, calls = [], set()
    for n in ast.walk(statement):
        if isinstance(n, ast.Call):
            name = ast.unparse(n.func)
            calls.add(name)
            if name in _SENSITIVE_CALLS and n.args:
                sensitive.append(_operand(_SENSITIVE_CALLS[name], n.args[0]))
        elif isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Div, ast.FloorDiv, ast.Mod)):
            sensitive.append(_operand('denominator', n.right))

    target = None
    if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
        target = statement.targets[0]
    elif isinstance(statement, ast.AnnAssign):
        target = statement.target

    conversion = None
    if target is not None:
        expr = statement.value
        if isinstance(expr, ast.Call) and len(expr.args) == 2:
            fn_name = ast.unparse(expr.func)
            if fn_name in ('T.cast', 'T.Cast'):
                src, dtype = expr.args if fn_name == 'T.cast' else (expr.args[1], expr.args[0])
                input_expr, output_expr = ast.unparse(src), ast.unparse(target)
                dtype_name = dtype.value if isinstance(dtype, ast.Constant) and isinstance(dtype.value, str) else ast.unparse(dtype).strip("'\"")
                conversion = dict(input=input_expr, output=output_expr,
                                  input_buffer=_root_name(src) or input_expr,
                                  output_buffer=_root_name(target) or output_expr,
                                  target_dtype=dtype_name)
        elif isinstance(expr, (ast.Name, ast.Subscript)) and isinstance(target, (ast.Name, ast.Subscript)):
            input_expr, output_expr = ast.unparse(expr), ast.unparse(target)
            conversion = dict(input=input_expr, output=output_expr,
                              input_buffer=_root_name(expr) or input_expr,
                              output_buffer=_root_name(target) or output_expr,
                              target_dtype=None, implicit_copy=True)
    elif isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call):
        call = statement.value
        if ast.unparse(call.func) == 'T.copy' and len(call.args) >= 2:
            src, dst = call.args[0], call.args[1]
            input_expr, output_expr = ast.unparse(src), ast.unparse(dst)
            conversion = dict(input=input_expr, output=output_expr,
                              input_buffer=_root_name(src) or input_expr,
                              output_buffer=_root_name(dst) or output_expr,
                              target_dtype=None, implicit_copy=True)
    return dict(statement=ast.get_source_segment(source, statement) or ast.unparse(statement),
                calls=sorted(calls), sensitive=sensitive, conversion=conversion)


def _candidates(group, when, operand, buffer):
    names = {operand, buffer or operand}
    return [p for p in group if p['mode'] == 'value' and p['when'] == when
            and p['buffer'] in names]


def _suspicious(kind, v, dtype, near_zero):
    if not math.isfinite(v):
        return True
    if kind == 'denominator':
        return abs(v) <= near_zero
    if kind == 'sqrt':
        return v < 0
    if kind in ('rsqrt', 'log'):
        return v <= 0
    if kind == 'exp':
        return v > (11.0 if dtype == 'float16' else 88.0)
    if kind == 'exp2':
        return v > (15.0 if dtype == 'float16' else 127.0)
    return False


def _exact_key(row):
    return identity(row, point=False)


def _element_key(row):
    return (row['launch'], row['compile'], tuple(row['block']), row['visit'],
            tuple(row['coordinates']), tuple(row['ordinals']), row['index'])


def _index(points, key):
    index = {}
    for p in points:
        for row in p['values']:
            k = key(row)
            index[k] = None if k in index else (row, row.get('dtype') or p.get('dtype'))
    return index


def _aligned(before, after):
    if not before or not after:
        return
    for key in (_exact_key, _element_key):
        left, right = _index(before, key), _index(after, key)
        found = False
        for k, dest in right.items():
            src = left.get(k)
            if src is not None and dest is not None:
                found = True
                yield src[0], dest[0], src[1], dest[1]
        if found:
            return


def _width(dtype):
    if dtype is None:
        return None
    name = str(dtype).strip("'\"").rsplit('.', 1)[-1].lower()
    aliases = {'bool': 1, 'half': 16, 'float': 32, 'double': 64}
    match = re.fullmatch(r'(?:float|bfloat|u?int)(\d+)(?:_e\d+m\d+\w*)?', name)
    return int(match[1]) if match else aliases.get(name)


def _common_dtype(points):
    types = {p.get('dtype') for p in points if p.get('dtype')}
    return types.pop() if len(types) == 1 else None


def _conversion_check(launch, line, group, spec):
    before = _candidates(group, 'before', spec['input'], spec.get('input_buffer'))
    after = _candidates(group, 'after', spec['output'], spec.get('output_buffer'))
    in_dtype, out_dtype = _common_dtype(before), _common_dtype(after)
    if spec.get('implicit_copy') and (not before or not after or not in_dtype or not out_dtype or in_dtype == out_dtype):
        return None
    target_dtype = spec['target_dtype'] or out_dtype
    target_width = _width(target_dtype)
    widths = {p.get('dtype'): _width(p.get('dtype')) for p in before}
    samples = overflow = underflow = loss = 0
    max_abs = max_rel = None
    examples = []

    for src, dst, src_dtype, dst_dtype in _aligned(before, after):
        a, b = decode(src['actual']), decode(dst['actual'])
        finite_a, finite_b = math.isfinite(a), math.isfinite(b)
        to_inf = finite_a and not finite_b
        overflow += to_inf
        underflow += finite_a and a != 0 and b == 0
        absolute = relative = None
        rounding_signal = False
        if finite_a and finite_b:
            absolute = abs(a - b)
            relative = absolute / abs(a) if a else (0 if absolute == 0 else math.inf)
            max_abs = absolute if max_abs is None else max(max_abs, absolute)
            max_rel = relative if max_rel is None else max(max_rel, relative)
            if src_dtype not in widths:
                widths[src_dtype] = _width(src_dtype)
            src_w = widths[src_dtype]
            dst_w = target_width if target_width is not None else _width(dst_dtype)
            rounding_signal = (dst_w is not None and src_w is not None
                               and dst_w < src_w and absolute > 1e-3 and relative > 0.01)
        loss += to_inf or dst.get('matched') is False or rounding_signal
        samples += 1
        if len(examples) < 20:
            examples.append(dict(before=src, after=dst, abs_change=json_number(absolute),
                                 rel_change=json_number(relative)))

    meta = {k: v for k, v in spec.items() if k != 'implicit_copy'}
    meta['target_dtype'] = target_dtype
    return dict(launch=launch, line=line, kind='conversion', **meta,
                status='observed' if samples else 'not_collected', samples=samples,
                input_dtype=in_dtype, output_dtype=out_dtype,
                max_abs_change=json_number(max_abs), max_rel_change=json_number(max_rel),
                overflow_to_inf=overflow, underflow_to_zero=underflow,
                precision_loss_signals=loss, examples=examples,
                explanation='Pairs use execution identity, or unique element identity if no '
                            'execution identities match. Rounding alone does not prove an error.')


def checks(points, near_zero):
    results = []
    groups = {}
    for p in points:
        groups.setdefault((p['launch'], p['line']), []).append(p)
    for (launch, line), group in groups.items():
        description = group[0]['operation']
        for check in description['sensitive']:
            candidates = _candidates(group, 'before', check['operand'], check.get('buffer'))
            samples = signals = 0
            examples = []
            for p in candidates:
                for row in p['values']:
                    samples += 1
                    if _suspicious(check['kind'], decode(row['actual']),
                                   row.get('dtype') or p.get('dtype'), near_zero):
                        signals += 1
                        if len(examples) < 20:
                            examples.append(row)
            results.append(dict(launch=launch, line=line, **check,
                                status='observed' if samples else 'not_collected',
                                samples=samples, signals=signals, examples=examples,
                                near_zero=near_zero,
                                explanation='Operand risk indicators do not prove that the '
                                            'operation inside a branch executed.'))
        if description['conversion']:
            entry = _conversion_check(launch, line, group, description['conversion'])
            if entry is not None:
                results.append(entry)
    return results
