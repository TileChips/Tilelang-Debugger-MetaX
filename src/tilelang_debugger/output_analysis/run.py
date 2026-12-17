"""Verified offline result selection, diagnosis, and portable artifacts."""
import hashlib
import json
from pathlib import Path

from ..analysis import manifest, save
from ..runtime.unified_evidence import verify
from . import targets, tensors
from .compare import scan


def checked(capture):
    capture = Path(capture).resolve()
    run = json.loads((capture / 'run.json').read_text(encoding='utf-8'))
    from ..runtime.maca_capture import SCHEMA, verify as verify_maca
    if run.get('schema') == SCHEMA:
        return capture, run, verify_maca(capture)
    if run.get('schema') != 'source-unified-v3':
        raise ValueError('result location currently requires a schema 3 capture')
    if any(p.is_symlink() for p in capture.rglob('*')):
        raise ValueError('capture must not contain symbolic links')
    evidence = manifest(capture)
    verify(capture, run['sanitizer'])
    return capture, run, evidence


def list_targets(capture, launch):
    capture, run, evidence = checked(capture)
    result = targets.catalog(capture, launch)
    if manifest(capture) != evidence:
        raise ValueError('capture changed while listing targets')
    return dict(run_id=run['run_id'], launch=launch, targets=result)


def locate(capture, output, *, launch, target, reference=None, atol=0.0, rtol=0.0):
    capture, output = Path(capture).resolve(), Path(output).resolve()
    if output == capture or capture in output.parents or output in capture.parents:
        raise ValueError('location output must be separate from capture')
    if output.exists():
        raise FileExistsError('location output already exists')
    reference_path = Path(reference).resolve() if reference is not None else None
    if reference_path and output in reference_path.parents:
        raise ValueError('reference must be outside output')
    capture, run, evidence = checked(capture)
    catalog = targets.catalog(capture, launch)
    selected = targets.select(catalog, target)
    from .writebacks import load as load_writebacks
    from ..runtime.maca_capture import SCHEMA
    if run['schema'] == SCHEMA and run.get('writebacks'):
        from .maca_writebacks import matcher
        writebacks = matcher(capture, run, selected)
    else:
        writebacks = load_writebacks(capture, selected, catalog, collected=bool(run.get('writebacks')))
    if run['schema'] == SCHEMA:
        from .maca import read_snapshot
        actual = read_snapshot(capture, run['actual'])
    else:
        actual = tensors.snapshot(capture, selected)
    reference_bytes = reference_path.read_bytes() if reference_path else None
    expected = tensors.reference(reference_bytes) if reference_bytes is not None else None
    output.mkdir(parents=True)
    summary = dict(schema='output-location-v1', status='running', run_id=run['run_id'], target=selected,
                   capture_integrity=run.get('status', 'passed'), snapshot_complete=True, cta_attribution='not_analyzed')
    if writebacks is not None:
        summary.update(cta_attribution='analyzed', writeback_coverage=writebacks.summary())
    save(output / 'location.json', summary)
    try:
        identity = dict(run_id=run['run_id'], launch=selected['launch'], compile=selected['compile'],
                        target=selected['id'], parameter=selected['parameter'])
        with (output / 'errors.jsonl').open('w', encoding='utf-8') as stream:
            def emit(row):
                if writebacks is not None:
                    row['attribution'] = writebacks.match(row['coordinates'])
                stream.write(json.dumps(dict(identity, **row), allow_nan=False) + '\n')
            result = scan(actual, expected, atol=atol, rtol=rtol, emit=emit)
        if manifest(capture) != evidence:
            raise ValueError('capture changed during result diagnosis')
        if reference_bytes is not None:
            (output / 'reference.json').write_bytes(reference_bytes)
        summary.update(result, status='completed', reference_sha256=hashlib.sha256(reference_bytes).hexdigest() if reference_bytes is not None else None)
        save(output / 'evidence.json', evidence)
        from ..reporting.output import render
        (output / 'report.html').write_text(render(summary), encoding='utf-8')
        save(output / 'location.json', summary)
        save(output / 'manifest.json', dict(schema='output-location-manifest-v1', status='completed', files=manifest(output)))
        return summary
    except Exception as exc:
        summary.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        save(output / 'location.json', summary)
        raise
