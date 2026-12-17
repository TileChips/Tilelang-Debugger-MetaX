"""Replay MACA device buffers using the shared offline report and output comparison."""
from ..diagnostics.values import identity
from ..numerics import finite_tolerance, json_number, scalar_error
from ..output_analysis import tensors
from ..output_analysis.compare import scan
from ..output_analysis.maca import read_snapshot
from ..runtime.maca_capture import output_target, verify
from .load import read


def _point(directory, spec, records, comparisons):
    actual = read_snapshot(directory, spec['actual'])
    ref = read_snapshot(directory, spec['expected']) if 'expected' in spec else None
    owners = read_snapshot(directory, spec['writers']) if 'writers' in spec else None
    if any(t is not None and t['shape'] != actual['shape'] for t in (ref, owners)):
        raise ValueError('point snapshot shapes differ')
    atol, rtol = (finite_tolerance(spec[k]) for k in ('atol', 'rtol'))
    point = {k: v for k, v in spec.items() if k not in ('actual', 'expected', 'writers')}
    point.setdefault('loops', [])
    point.update(shape=actual['shape'], dtype=actual['dtype'], when=spec.get('when', 'after'),
                 scope=spec.get('scope'), logical_tile=True)
    expected = tensors.elements(ref) if ref else None
    writers = tensors.elements(owners) if owners else None
    mismatches = 0
    for index, number, bits in tensors.elements(actual):
        writer = next(writers)[1] if writers is not None else None
        if writer is not None and (type(writer) is not int or writer < 0):
            raise ValueError('invalid device writer id')
        row = dict(launch=0, compile=0, point=point['id'], block=point['block'],
                   thread=writer, visit=0, coordinates=point.get('coordinates', point['loops']),
                   ordinals=point['loops'], index=index, dtype=actual['dtype'], bits=int(bits, 16))
        records.append(row)
        if expected is not None:
            reference = next(expected)[1]
            matched = scalar_error(number, reference, atol, rtol)[0]
            mismatches += not matched
            comparisons[identity(row)] = dict(expected=json_number(reference), matched=matched)
    count = tensors.shape_count(actual['shape'])
    if count == 0:
        raise ValueError('MACA device observation is empty')
    result = dict(point=point['id'], observed_records=count, mismatches=mismatches, matched=mismatches == 0,
                  missing_keys=[], unexpected_keys=[], atol=atol, rtol=rtol) if ref else None
    return point, result


def _compiler(directory):
    entries = []
    for mode in ('baseline', 'instrumented'):
        folder = directory / mode
        if folder.is_dir():
            entry = dict(compile=0, mode=mode, settings=dict(backend='maca'),
                         provenance=dict(status='not_collected'),
                         layouts=dict(status='not_collected', layouts=[], point_links={}))
            for key in ('frontend', 'inferred', 'expanded', 'device', 'code'):
                path = folder / (key + '.txt')
                if path.is_file():
                    entry[key] = path.read_text(encoding='utf-8')
            if (folder / 'layouts.json').is_file():
                entry['maca_layouts'] = read(folder / 'layouts.json')
            if (folder / 'source_links.json').is_file():
                entry['source_links'] = read(folder / 'source_links.json')
            entries.append(entry)
    return entries


def load_capture(directory, run, analysis):
    if analysis:
        raise ValueError('MACA buffer captures include their paired operator references')
    hashes = verify(directory)
    actual, baseline = (read_snapshot(directory, run[key]) for key in ('actual', 'baseline'))
    if (actual['dtype'], actual['shape']) != (baseline['dtype'], baseline['shape']):
        raise ValueError('MACA output structures differ')
    same = actual['raw'] == baseline['raw']
    expected = tensors.reference((directory / 'reference.json').read_bytes())
    output = scan(actual, expected, atol=run['atol'], rtol=run['rtol'], emit=lambda row: None)
    source = (directory / 'source.py').read_text(encoding='utf-8')
    points, results, records, comparisons, coverage = [], [], [], {}, {}
    for spec in run['points']:
        if spec['id'] in coverage or not 1 <= spec['line'] <= len(source.splitlines()):
            raise ValueError('duplicate point id or invalid source line')
        point, result = _point(directory, spec, records, comparisons)
        points.append(point)
        coverage[point['id']] = dict(capture_integrity='complete', recorded=tensors.shape_count(point['shape']))
        if result is not None:
            results.append(result)
    accesses = []
    if run.get('writebacks'):
        from ..output_analysis.maca_writebacks import observed_writes
        point, accesses = observed_writes(directory, run, output_target(run, 0))
        points.append(point)
        coverage[point['id']] = dict(capture_integrity='complete', recorded=len(accesses))
    if not points:
        raise ValueError('MACA capture contains no observed points')
    output_ok = output['outcome'] == 'matched'
    linked = dict(matched=all(item['matched'] for item in results) and output_ok,
                  launches=[dict(launch=0, comparisons=results, arguments_outputs_matched=output_ok)],
                  output=output)
    run_view = dict(run_id=run['run_id'], case=run['case'], backend='maca', status='passed',
                    source_path=run['source_path'], numerical_status='passed' if output_ok else 'failed',
                    writebacks=bool(run.get('writebacks')), cross_run=dict(status='identical' if same else 'different', post_launch_equal=same),
                    coverage={'0': coverage}, unlaunched_points=[])
    return dict(capture=directory, analysis_path=None, run=run_view, contracts=[dict(launch=0, compile=0, points=points)],
                records=records, comparisons=comparisons, analysis=linked, capture_hashes=hashes, analysis_hashes=None,
                accesses=accesses, source=source, monitor=dict(points=points, case=run['case'], metadata=run['metadata']),
                environment=run['environment'], execution=dict(compiles=[]), compiler=_compiler(directory))
