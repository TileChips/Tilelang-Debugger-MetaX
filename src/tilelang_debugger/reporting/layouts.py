"""Offline layout projection and native image packaging."""
import base64
import itertools
import json
import math

from ..compiler_analysis.expressions import evaluate


def project(entry, request, limit=256):
    result = dict(status='unavailable', cells=[], requested_elements=math.prod(request['extent']),
                  active=request['active'], semantics='layout_storage_coordinates_not_addresses_or_transactions')
    if not request['active']:
        return dict(result, status='masked')
    shape = entry.get('input_shape', [])
    if (entry['kind'] != 'shared' or entry.get('mapping_status') != 'available'
            or not shape or not all(type(n) is int for n in shape) or shape != request['shape']):
        return dict(result, reason='layout mapping unavailable or observed shape differs from this version')
    ranges = [range(max(0, a), min(n, a + k)) for a, k, n in zip(request['origin'], request['extent'], shape)]
    total = math.prod(len(r) for r in ranges)
    try:
        for indices in itertools.islice(itertools.product(*ranges), limit):
            result['cells'].append(dict(logical=list(indices), storage=[evaluate(n, indices) for n in entry['mapping']]))
    except (ValueError, KeyError, IndexError, ZeroDivisionError, OverflowError) as exc:
        return dict(result, status='unavailable', cells=[], reason=str(exc))
    return dict(result, status='complete' if total <= limit else 'partial', mapped_elements=len(result['cells']),
                in_bounds_elements=total, excluded_elements=result['requested_elements'] - total,
                omitted_elements=max(0, total - limit))


def load(directory, *, enabled):
    path = directory / 'layout/manifest.json'
    if not enabled: return dict(status='not_collected', layouts=[], point_links={})
    result = json.loads(path.read_text(encoding='utf-8'))
    for entry in result['layouts']:
        if entry.get('plot'):
            mime = 'image/svg+xml' if entry['plot'].endswith('.svg') else 'image/png'
            entry['image'] = f'data:{mime};base64,' + base64.b64encode((path.parent / entry['plot']).read_bytes()).decode('ascii')
        shape = entry.get('input_shape', [])
        if entry['kind'] == 'shared' and len(shape) == 2 and all(type(n) is int and n > 0 for n in shape) and math.prod(shape) <= 1024:
            grid = project(entry, dict(active=True, origin=[0, 0], extent=shape, shape=shape), limit=1024)
            if grid['status'] == 'complete': entry['grid'] = grid['cells']
    return result


def attach(points, compiler):
    for point in points:
        compiled = next((c for c in compiler if c['compile'] == point['compile'] and c['mode'] == 'instrumented'), None)
        if not compiled: continue
        layouts = compiled['layouts']
        link = layouts['point_links'].get(point['id'], dict(status='unmapped', layout_ids=[]))
        point['layout_link'] = link
        if link['status'] != 'linked': continue
        entry = next(e for e in layouts['layouts'] if e['id'] == link['layout_ids'][0])
        budget = 8192
        mapped = []
        for request in point['accesses']:
            item = project(entry, request, limit=min(256, budget))
            budget -= len(item['cells'])
            mapped.append(item)
        point['layout_requests'] = mapped
