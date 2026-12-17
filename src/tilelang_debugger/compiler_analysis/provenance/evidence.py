"""Offline manifest validation without importing TileLang."""
import json
import re


def files(compile_directory, sources=None):
    directory = compile_directory / 'provenance'
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('schema') != 'tilelang-provenance-v1' or manifest.get('status') != 'captured':
        raise ValueError('IR provenance capture incomplete')
    if sources is not None and manifest['sources'] != sources:
        raise ValueError('IR source inventory differs')
    ids = [s['id'] for s in manifest['sources']]
    if len(ids) != len(set(ids)) or any(not re.fullmatch(r's[0-9a-f]{20}', x) for x in ids):
        raise ValueError('invalid source operation identities')
    ops = [op['id'] for op in manifest['operations']]
    if len(ops) != len(set(ops)):
        raise ValueError('duplicate compilation operation identities')
    for op in manifest['operations']:
        if not re.fullmatch(r'op\d+', op['id']) or op['source_id'] is not None and op['source_id'] not in ids:
            raise ValueError('unknown operation source')
    names = manifest['files']
    if len(names) != len(set(names)) or any(not re.fullmatch(r'(?:(?:tile|expanded)-\d+|device)\.(?:json|py)', name) for name in names):
        raise ValueError('invalid IR evidence filename')
    if not {'device.py', 'device.json'} <= set(names):
        raise ValueError('final device IR missing')
    if {c['stage'] for c in manifest['checkpoints']} != {'tile', 'expanded'}:
        raise ValueError('three IR checkpoints required')
    for c in manifest['checkpoints']:
        if c['file'] not in names or c['file'].replace('.py', '.json') not in names:
            raise ValueError('checkpoint snapshot missing')
        for op in c.get('operations', []):
            if op['source_id'] is not None and op['source_id'] not in ids:
                raise ValueError('checkpoint source differs')
        if any(r['id'] not in ops for r in c.get('regions', [])):
            raise ValueError('expanded region lacks operation')
    if any(v['owner'] not in ops for v in manifest['variables']):
        raise ValueError('carrier owner missing')
    if any(s not in ids for link in manifest['point_links'].values() for s in link['source_ids']):
        raise ValueError('observation source missing')
    if any(r['source_id'] not in ids for r in manifest.get('frontend', [])):
        raise ValueError('frontend source missing')
    known_tokens = {v['prefix'] for v in manifest['variables'] + manifest.get('data_names', [])}
    if any(t not in known_tokens for c in manifest['device']['carriers'] for t in c['tokens']):
        raise ValueError('unknown final variable carrier')
    if any(s not in ids for r in manifest['device'].get('related', []) for s in r['source_ids']):
        raise ValueError('unknown final copy source')
    if any(o['point'] not in manifest['point_links'] for o in manifest['device']['observations']):
        raise ValueError('final print observation missing from compile')
    if manifest.get('backend') == 'native_span':
        from ...source_analysis.span_map import resolve
        mapping = manifest['source_map']
        if any(a['source_id'] not in ids or type(a['line']) is not int or type(a['end_line']) is not int
               or not 0 < a['line'] <= a['end_line'] for a in mapping['anchors']):
            raise ValueError('invalid native source anchor')
        for container in [*manifest['checkpoints'], manifest['device']]:
            for r in container.get('native_fragments', []):
                if (r['source_id'] not in ids or r['basis'] != 'native_source_span'
                        or resolve(mapping, r['span']) != [r['source_id']]):
                    raise ValueError('native source span differs from staged source anchor')
    return {'provenance/manifest.json', *('provenance/' + name for name in names)}
