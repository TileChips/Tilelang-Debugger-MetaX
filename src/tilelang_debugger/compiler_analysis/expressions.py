"""Small, explicit integer expression codec for offline layout coordinates.

Unknown expressions remain visible as text, and are never evaluated as Python.
Integer overflow follows the expression's TIR dtype.
"""
import re


def encode(node, variables):
    from tvm import tirx
    if isinstance(node, tirx.IntImm):
        return dict(op='constant', value=int(node), dtype=str(node.dtype))
    if isinstance(node, tirx.Var):
        for i, var in enumerate(variables):
            if node.same_as(var):
                return dict(op='axis', axis=i, dtype=str(node.dtype))
        raise ValueError(f'unbound layout symbol: {node}')
    kind = type(node).__name__
    binary = {'Add', 'Sub', 'Mul', 'FloorDiv', 'FloorMod', 'Div', 'Mod', 'Min', 'Max', 'EQ', 'NE', 'LT', 'LE', 'GT', 'GE', 'And', 'Or'}
    if kind in binary:
        return dict(op=kind, args=[encode(node.a, variables), encode(node.b, variables)], dtype=str(node.dtype))
    if kind == 'Cast':
        return dict(op=kind, args=[encode(node.value, variables)], dtype=str(node.dtype))
    if kind == 'Select':
        return dict(op=kind, args=[encode(n, variables) for n in (node.condition, node.true_value, node.false_value)], dtype=str(node.dtype))
    if kind == 'Call':
        op = str(getattr(node.op, 'name', '')).split('.')[-1]
        if op in {'bitwise_xor', 'bitwise_and', 'bitwise_or', 'shift_left', 'shift_right', 'if_then_else'}:
            return dict(op=op, args=[encode(n, variables) for n in node.args], dtype=str(node.dtype))
    raise ValueError(f'unsupported layout expression: {node}')


def evaluate(node, axes):
    op = node['op']
    if op == 'constant':
        value = node['value']
    elif op == 'axis':
        value = axes[node['axis']]
    elif op in {'Select', 'if_then_else'}:
        value = evaluate(node['args'][1 if evaluate(node['args'][0], axes) else 2], axes)
    else:
        args = [evaluate(n, axes) for n in node['args']]
        a, b = args[0], args[1] if len(args) > 1 else None
        if op == 'Cast': value = a
        elif op == 'Add': value = a + b
        elif op == 'Sub': value = a - b
        elif op == 'Mul': value = a * b
        elif op == 'FloorDiv': value = a // b
        elif op == 'FloorMod': value = a % b
        elif op in {'Div', 'Mod'}:
            q = (abs(a) // abs(b)) * (-1 if (a < 0) != (b < 0) else 1)
            value = q if op == 'Div' else a - q * b
        elif op == 'Min': value = min(a, b)
        elif op == 'Max': value = max(a, b)
        elif op == 'bitwise_xor': value = a ^ b
        elif op == 'bitwise_and': value = a & b
        elif op == 'bitwise_or': value = a | b
        elif op in {'shift_left', 'shift_right'}:
            if not 0 <= b < 64: raise ValueError('invalid layout shift')
            value = a << b if op == 'shift_left' else a >> b
        elif op == 'EQ': value = a == b
        elif op == 'NE': value = a != b
        elif op == 'LT': value = a < b
        elif op == 'LE': value = a <= b
        elif op == 'GT': value = a > b
        elif op == 'GE': value = a >= b
        elif op == 'And': value = bool(a) and bool(b)
        elif op == 'Or': value = bool(a) or bool(b)
        else: raise ValueError(f'unsupported layout operation: {op}')
    dtype = node['dtype']
    if dtype == 'bool': return int(bool(value))
    match = re.fullmatch(r'(u?int)(8|16|32|64)', dtype)
    if not match: raise ValueError(f'unsupported layout dtype: {dtype}')
    width = int(match[2])
    value = int(value) % (1 << width)
    if match[1] == 'int' and value >= 1 << (width - 1): value -= 1 << width
    return value
