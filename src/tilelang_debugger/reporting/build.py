"""Assemble source, observations and offline diagnostics into one report."""
from collections import defaultdict
from datetime import datetime, timezone

from ..diagnostics.values import samples, summarize
from ..diagnostics.operations import describe, checks
from ..diagnostics.classify import classify
from .model import portable
from .load import read
from . import layouts, provenance, locations


def build(data, near_zero=1e-8):
    records, accesses = defaultdict(list), defaultdict(list)
    for row in data['records']:
        records[row['launch'], row['point']].append(row)
    for row in data['accesses']:
        accesses[row['launch'], row['point']].append(row)
    comparisons = {(l['launch'], p['point']): p for l in (data['analysis'] or {}).get('launches', []) for p in l['comparisons']}
    points = []
    for contract in data['contracts']:
        launch = contract['launch']
        for p in contract['points']:
            key = launch, p['id']
            access = p.get('access', {})
            mode = p.get('mode', 'value')
            values = samples(records[key], data['comparisons']) if mode == 'value' else []
            points.append(dict(key=f'{launch}:{p["id"]}', id=p['id'], launch=launch, compile=contract['compile'], line=p['line'],
                               when=p['when'], mode=mode, buffer=p['buffer'], dtype=access.get('dtype', p.get('dtype')),
                               memory=access.get('memory_scope', p.get('scope')), shape=p.get('shape', []) if mode == 'value' else None,
                               config=p, operation=describe(data['source'], p['line']), values=values, accesses=accesses[key],
                               summary=summarize(values), comparison=comparisons.get(key),
                               coverage=data['run']['coverage'][str(launch)][p['id']]))
    for p in data['monitor']['points']:
        if p['id'] in data['run']['unlaunched_points']:
            points.append(dict(key='unlaunched:' + p['id'], id=p['id'], launch=None, compile=None, line=p['line'], when=p['when'],
                               mode=p.get('mode', 'value'), buffer=p['buffer'], dtype=None, memory=None, shape=[], config=p,
                               operation=describe(data['source'], p['line']), values=[], accesses=[], summary=summarize([]), comparison=None,
                               coverage=dict(capture_integrity='unlaunched')))
    compiler = data.get('compiler', [])
    for c in data['execution']['compiles']:
        for mode in ('baseline', 'instrumented'):
            directory = data['capture'] / mode / 'compiles' / str(c['compile'])
            compiler.append(dict(compile=c['compile'], mode=mode, layouts=layouts.load(directory, enabled=data['run'].get('layout', False)),
                                 provenance=provenance.load(directory, enabled=data['run'].get('ir_provenance', False)), settings=read(directory / 'compile.json'),
                                 frontend=(directory / 'frontend.py').read_text(encoding='utf-8'),
                                 device=(directory / 'device.py').read_text(encoding='utf-8'),
                                 cuda=(directory / 'kernel.cu').read_text(encoding='utf-8')))
    layouts.attach(points, compiler)
    diagnostics = checks(points, near_zero)
    all_values = [r for p in points for r in p['values']]
    special_points = [dict(key=p['key'], line=p['line'], launch=p['launch'], id=p['id'],
                           nan=p['summary']['nan'], posinf=p['summary']['posinf'], neginf=p['summary']['neginf'])
                      for p in sorted(points, key=lambda p: p['line']) if any(p['summary'][k] for k in ('nan', 'posinf', 'neginf'))]
    maca = data['run'].get('backend') == 'maca'
    model = dict(schema='tilelang-debug-report-v1', generated_at=datetime.now(timezone.utc).isoformat(),
                 integer_encoding='integers outside JavaScript safe range are decimal strings; bits are hexadecimal strings',
                 run=data['run'], environment=data['environment'], monitor=data['monitor'],
                 source=dict(path=data['run']['source_path'], text=data['source']), points=points, compiler=compiler,
                 locations=locations.project(data.get('locations', []), points, compiler),
                 numeric_summary=summarize(all_values), operations=diagnostics, special_points=special_points,
                 analysis=dict(status='linked' if data['analysis'] else 'not_provided',
                               explanation='Capture origin and actual values verified. Showing saved observation and call-result reference analysis; the reference was not rerun.' if data['analysis'] else 'No analyze result was provided for observations or call results. Sampled values, nonfinite values and access parameters remain available. Independent output diagnoses appear below.',
                               result=data['analysis']),
                 requirements=[
                     dict(id='2.1-1', title='Capture range, level and context', status='available', detail='Capture ranges, regions, budgets, execution levels and memory scopes. Summary/detail views do not establish execution-level coverage.'),
                     dict(id='2.1-2', title='Source and operation association', status='available', detail='Source lines, statements, calls and access roles; arbitrary program dependencies are not inferred.'),
                     dict(id='2.2-numeric', title='Numeric differences', status='available' if data['analysis'] else 'not_analyzed', detail='Actual values, references, errors and saved comparisons; uncaptured elements remain missing.'),
                     dict(id='2.2-output', title='Output tensors and writeback CTAs', status='linked' if data.get('locations') else 'not_provided', detail='Saved locate results provide full-tensor diagnoses and candidate writes, preserving partial coverage, multiple writers and missing capture.'),
                     dict(id='2.2-special', title='NaN/Inf observation evidence', status='observed_subset', detail='Counts and distributions at observed points; source order does not establish execution order or the origin of an anomaly.'),
                     dict(id='2.2-cast', title='Cast precision', status='observed' if any(x['kind']=='conversion' and x['status']=='observed' for x in diagnostics) else 'not_collected', detail='Explicit scalar/tile casts at the same source line are paired by execution identity; changes are not automatically errors.'),
                     dict(id='2.2-sensitive', title='Sensitive operations', status='observed' if any(x['kind']!='conversion' and x['status']=='observed' for x in diagnostics) else 'not_collected', detail=f'Observed absolute divisors ≤ {near_zero}, negative sqrt inputs, nonpositive rsqrt/log inputs, exp overflow risk and nonfinite values; these do not prove conditional execution.'),
                     dict(id='2.2-access', title='Indices, shapes, layouts and ranges', status='available' if data['accesses'] or data['run'].get('layout') or any(c.get('maca_layouts') for c in compiler) else 'not_collected', detail='Logical indices, shape, stride, masks and bounds; captured layouts show mappings and associated requests. Hardware constraints still need operation-specific checks.'),
                     dict(id='2.3-ir', title='Runtime and compiler artifacts', status='available' if compiler else 'not_collected', detail='See the saved compiler stages for each build.'),
                     dict(id='2.3-hardware', title='Hardware scope', status='project_scope', detail='MetaX C500 / MACA capture.' if maca else 'Validated hardware scope: NVIDIA H200. This report does not establish multi-backend acceptance.')])
    model['diagnosis'] = classify(model)
    return portable(model)
