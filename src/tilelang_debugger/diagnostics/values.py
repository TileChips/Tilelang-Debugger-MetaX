"""Numeric summaries preserving exact integers and explicit nonfinite values."""
import math
from statistics import mean

from ..numerics import json_number
from ..protocols.unified import value


def decode(number):
    if isinstance(number, str):
        return {'NaN': math.nan, '+Inf': math.inf, '-Inf': -math.inf}.get(number, number)
    return number


def identity(row, *, point=True):
    return (row['launch'], row['compile'], row['point'] if point else None,
            tuple(row['block']), row['thread'], row['visit'], tuple(row['coordinates']),
            tuple(row['ordinals']), row['index'])


def samples(records, comparisons):
    result = []
    for record in records:
        actual = value(record['bits'], record['dtype'])
        row = dict(record, actual=json_number(actual), bits=hex(record['bits']), expected=None,
                   matched=None, abs_error=None, relative_error=None, comparison='not_provided')
        comparison = comparisons.get(identity(record))
        if comparison is not None:
            expected = decode(comparison['expected'])
            if expected is None or math.isnan(actual) or math.isnan(expected):
                error, relative = None, None
            elif math.isinf(actual) or math.isinf(expected):
                error = 0 if actual == expected else math.inf
                relative = error
            else:
                error = abs(actual - expected)
                relative = error / abs(expected) if expected else (0 if error == 0 else math.inf)
            row.update(expected=comparison['expected'], matched=comparison['matched'],
                       abs_error=json_number(error), relative_error=json_number(relative),
                       comparison='saved_reference')
        result.append(row)
    return result


def _mean_square(errors):
    if not errors:
        return None
    peak = max(errors)
    if isinstance(peak, float) and math.isinf(peak * peak):
        return mean((e / peak) ** 2 for e in errors) * peak * peak
    return mean(e * e for e in errors)


def summarize(rows):
    actual = [decode(r['actual']) for r in rows]
    finite = [v for v in actual if math.isfinite(v)]
    errors = []
    finite_compared_errors = []
    for r in rows:
        if r['abs_error'] is not None:
            error = decode(r['abs_error'])
            errors.append(error)
            if r['matched'] is not None and math.isfinite(error):
                finite_compared_errors.append(error)
    relative = [decode(r['relative_error']) for r in rows if r['relative_error'] is not None]

    return dict(samples=len(rows), finite=len(finite), nan=sum(math.isnan(v) for v in actual),
                posinf=sum(v == math.inf for v in actual), neginf=sum(v == -math.inf for v in actual),
                minimum=min(finite) if finite else None, maximum=max(finite) if finite else None,
                compared=sum(r['matched'] is not None for r in rows),
                mismatches=sum(r['matched'] is False for r in rows),
                max_abs_error=json_number(max(errors)) if errors else None,
                max_relative_error=json_number(max(relative)) if relative else None,
                mean=json_number(mean(finite) if finite else None),
                mse=json_number(_mean_square(finite_compared_errors)))
