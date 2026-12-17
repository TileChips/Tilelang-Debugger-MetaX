"""Scan complete result tensors; emit only anomalous logical coordinates."""
import math
from decimal import Decimal, localcontext

from ..numerics import coordinates, finite_tolerance, json_number, scalar_error
from .tensors import elements, shape_count


def scan(actual, expected, *, atol, rtol, emit):
    atol, rtol = finite_tolerance(atol), finite_tolerance(rtol)
    integer = actual['dtype'].startswith(('int', 'uint', 'bool'))
    if expected is None and (atol or rtol):
        raise ValueError('tolerances require a reference')
    if expected is not None:
        if actual['shape'] != expected['shape']:
            raise ValueError('reference shape must exactly match target (no broadcasting)')
        if integer and (expected['dtype'] != actual['dtype'] or atol or rtol):
            raise ValueError('integer/bool reference requires identical dtype and zero tolerances')
        if not integer and not expected['dtype'].startswith(('float', 'bfloat')):
            raise ValueError('floating target requires floating reference')
    count, failures, max_abs, max_rel = shape_count(actual['shape']), 0, None, None
    special = dict(nan=0, posinf=0, neginf=0)
    preview = []
    for index, a, bits in elements(actual):
        if math.isnan(a): special['nan'] += 1
        elif math.isinf(a): special['posinf' if a > 0 else 'neginf'] += 1
        e, absolute, relative = None, None, None
        if expected is None:
            matched = math.isfinite(a)
            kind = 'nan' if math.isnan(a) else 'posinf' if a > 0 else 'neginf'
        else:
            e = expected['values'][index]
            if integer:
                absolute = abs(int(a) - int(e))
                matched = a == e
                relative = absolute / abs(e) if e else (math.inf if absolute else 0.0)
                kind = 'value_mismatch'
            else:
                matched, absolute, relative, kind = scalar_error(a, e, atol, rtol)
                # Float64 subtraction or tolerance multiplication may overflow.
                if math.isfinite(a) and math.isfinite(e) and (not math.isfinite(absolute) or not math.isfinite(atol + rtol * abs(e))):
                    with localcontext() as context:
                        context.prec = 1200
                        delta = abs(Decimal.from_float(a) - Decimal.from_float(e))
                        matched = delta <= Decimal.from_float(atol) + Decimal.from_float(rtol) * abs(Decimal.from_float(e))
                        relative = float(delta / abs(Decimal.from_float(e))) if e else (math.inf if delta else 0.0)
                if kind == 'finite': kind = 'tolerance_exceeded'
            if absolute is not None:
                max_abs = absolute if max_abs is None else max(max_abs, absolute)
                max_rel = relative if max_rel is None else max(max_rel, relative)
        if not matched:
            failures += 1
            row = dict(index=index, coordinates=coordinates(index, actual['shape']), actual=json_number(a), actual_bits=bits,
                       expected=json_number(e), abs_error=json_number(absolute), relative_error=json_number(relative), reason=kind)
            emit(row)
            if len(preview) < 100:
                preview.append(row)
    if count == 0:
        outcome = 'empty'
    elif expected is not None:
        outcome = 'mismatch' if failures else 'matched'
    else:
        outcome = 'nonfinite_found' if failures else 'no_nonfinite_found'
    return dict(mode='reference' if expected is not None else 'nonfinite', outcome=outcome,
                elements=count, anomalies=failures, special_values=special, atol=atol, rtol=rtol,
                expected_dtype=expected['dtype'] if expected is not None else None,
                max_abs_error=json_number(max_abs), max_relative_error=json_number(max_rel), preview=preview)
