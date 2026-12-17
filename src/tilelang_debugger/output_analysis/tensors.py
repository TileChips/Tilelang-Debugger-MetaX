"""Read logical tensor snapshots and portable JSON references without Torch."""
import hashlib
import json
import math

from ..protocols.dtypes import UNIFIED_WIDTH
from ..protocols.unified import value


def shape_count(shape):
    if not isinstance(shape, list) or any(type(n) is not int or n < 0 for n in shape):
        raise ValueError('shape must contain nonnegative integer extents')
    return math.prod(shape)


def snapshot(capture, target):
    from ..runtime.comparison import snapshot_mode
    folder = capture / snapshot_mode(capture) / 'launches' / str(target['launch'])
    items = json.loads((folder / 'after.json').read_text(encoding='utf-8'))
    item = items[target['snapshot']]
    filename = f'after-{target["snapshot"]}.bin'
    if item['file'] != filename:
        raise ValueError('unexpected tensor snapshot filename')
    raw = (folder / filename).read_bytes()
    width = max(1, UNIFIED_WIDTH[item['dtype']] // 8)
    if len(raw) != shape_count(item['shape']) * width or hashlib.sha256(raw).hexdigest() != item['sha256']:
        raise ValueError('tensor snapshot size or hash differs')
    return dict(shape=item['shape'], dtype=item['dtype'], raw=raw)


def elements(tensor):
    # Capture saves contiguous logical-order bytes even for strided views.
    # Do not apply the original stride/offset a second time.
    width = max(1, UNIFIED_WIDTH[tensor['dtype']] // 8)
    for offset in range(0, len(tensor['raw']), width):
        bits = int.from_bytes(tensor['raw'][offset:offset + width], 'little')
        decoded = bool(bits) if tensor['dtype'] == 'bool' else value(bits, tensor['dtype'])
        yield offset // width, decoded, f'0x{bits:0{width * 2}x}'


def reference(source):
    def invalid(token):
        raise ValueError(f'use quoted NaN/+Inf/-Inf in reference JSON, got {token}')
    data = json.loads(source, parse_constant=invalid)
    if not isinstance(data, dict) or set(data) != {'shape', 'dtype', 'values'}:
        raise ValueError('reference requires exactly shape, dtype, values (flat row-major list)')
    dtype = data['dtype']
    if dtype not in UNIFIED_WIDTH or not isinstance(data['values'], list) or len(data['values']) != shape_count(data['shape']):
        raise ValueError('reference dtype or element count is invalid')
    values = []
    for number in data['values']:
        if dtype == 'bool':
            valid = type(number) is bool
        elif dtype.startswith(('int', 'uint')):
            width = UNIFIED_WIDTH[dtype]
            low = 0 if dtype.startswith('uint') else -(1 << (width - 1))
            high = (1 << width) - 1 if low == 0 else (1 << (width - 1)) - 1
            valid = type(number) is int and low <= number <= high
        else:
            if isinstance(number, str) and number in {'NaN', '+Inf', '-Inf'}:
                number = {'NaN': math.nan, '+Inf': math.inf, '-Inf': -math.inf}[number]
                valid = True
            else:
                try:
                    valid = type(number) in (int, float) and math.isfinite(number)
                    if valid:
                        number = float(number)
                except OverflowError:
                    valid = False
        if not valid:
            raise ValueError(f'invalid reference value for {dtype}')
        values.append(number)
    return dict(data, values=values)
