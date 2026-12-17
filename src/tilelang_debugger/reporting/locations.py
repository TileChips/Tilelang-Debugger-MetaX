"""Consume saved locate artifacts and link their evidence to report observations."""
import hashlib
import json
import math

from ..analysis import manifest
from ..numerics import coordinates
from ..output_analysis.targets import catalog, select


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def load(directory, data):
    hashes = manifest(directory)
    receipt = read(directory / 'manifest.json')
    files = {k: v for k, v in hashes.items() if k != 'manifest.json'}
    if receipt.get('schema') != 'output-location-manifest-v1' or receipt.get('status') != 'completed' or receipt.get('files') != files:
        raise ValueError('location artifact manifest differs or is incomplete')
    result = read(directory / 'location.json')
    if result.get('schema') != 'output-location-v1' or result.get('status') != 'completed' or result.get('run_id') != data['run']['run_id']:
        raise ValueError('location must be completed and belong to this capture')
    if read(directory / 'evidence.json') != data['capture_hashes']:
        raise ValueError('location evidence does not match this capture')
    target = result['target']
    if select(catalog(data['capture'], target['launch']), target['id']) != target:
        raise ValueError('location target differs from saved launch/parameter')
    if result['capture_integrity'] != data['run']['status'] or result['snapshot_complete'] is not True:
        raise ValueError('location snapshot/capture status differs')
    reference = directory / 'reference.json'
    if result['reference_sha256'] != (hashlib.sha256(reference.read_bytes()).hexdigest() if reference.exists() else None):
        raise ValueError('location reference hash differs')
    points = {(c['launch'], c['compile'], p['id']): p for c in data['contracts'] for p in c['points']}
    identity = dict(run_id=result['run_id'], launch=target['launch'], compile=target['compile'], target=target['id'], parameter=target['parameter'])
    preview, previous, count = [], -1, 0
    if result['elements'] != math.prod(target['shape']):
        raise ValueError('location element count differs from target')
    if result.get('cta_attribution') == 'analyzed' and not data['run'].get('writebacks'):
        raise ValueError('location attribution lacks writeback capture')
    with (directory / 'errors.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            if any(row.get(k) != v for k, v in identity.items()):
                raise ValueError('location error identity differs from target')
            index = row['index']
            if type(index) is not int or not previous < index < result['elements'] or row['coordinates'] != coordinates(index, target['shape']):
                raise ValueError('invalid/duplicate location error coordinate')
            previous = index; count += 1
            if result.get('cta_attribution') == 'analyzed':
                for candidate in row['attribution']['candidates']:
                    point = points.get((target['launch'], target['compile'], candidate['point']))
                    if point is None or 'writeback' not in point or point['line'] != candidate['line'] or point['source_path'] != candidate['source']:
                        raise ValueError('location writeback source identity differs')
            elif 'attribution' in row:
                raise ValueError('undeclared location attribution')
            if len(preview) < 100:
                preview.append({k: v for k, v in row.items() if k not in identity})
    if count != result['anomalies'] or preview != result['preview']:
        raise ValueError('location preview/count differs from full errors')
    if manifest(directory) != hashes:
        raise ValueError('location artifacts changed while loading')
    return dict(path=directory, hashes=hashes, result=result)


def project(locations, points, compiler):
    """Add navigation references without changing any saved diagnosis."""
    linked = []
    point_keys = {p['key']: p for p in points}
    for i, entry in enumerate(locations):
        # Never mutate the original verified artifact while adding UI links.
        result = json.loads(json.dumps(entry['result']))
        target = result['target']
        for error in result['preview']:
            for candidate in error.get('attribution', {}).get('candidates', []):
                key = f'{target["launch"]}:{candidate["point"]}'
                point = point_keys.get(key)
                candidate['point_key'] = key if point and point['compile'] == target['compile'] else None
                candidate['ir_source_ids'] = sorted({op['id'] for c in compiler if c['compile'] == target['compile']
                    for op in c['provenance'].get('operations', [])
                    if op['line'] == candidate['line'] and op.get('function', '').split('.')[-1] == point['config']['writeback']['kernel']}) if point else []
        linked.append(dict(id=str(i), result=result, evidence=f'evidence/locations/{i}'))
    return linked
