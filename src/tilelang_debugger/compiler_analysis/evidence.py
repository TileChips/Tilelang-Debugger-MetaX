"""Validate optional layout assets without importing TileLang or TVM."""
import json
import re


def files(compile_directory):
    directory = compile_directory / 'layout'
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('schema') != 'tilelang-layout-v1' or manifest.get('status') != 'captured':
        raise ValueError('layout capture did not complete')
    names = {'layout/manifest.json'}
    ids = set()
    for entry in manifest['layouts']:
        if not re.fullmatch(r'\d+-\d+', entry['id']) or entry['id'] in ids:
            raise ValueError('invalid/duplicate layout identity')
        ids.add(entry['id'])
        snapshot = entry['inferred_snapshot']
        if not re.fullmatch(r'inferred-\d+\.json', snapshot): raise ValueError('invalid layout snapshot path')
        names.update(('layout/' + snapshot, 'layout/' + snapshot.replace('.json', '.py')))
        if entry.get('plot'):
            if entry['plot'] not in {'layout-' + entry['id'] + suffix for suffix in ('.png', '.svg')}:
                raise ValueError('invalid layout image path')
            names.add('layout/' + entry['plot'])
    # An empty layout_map still has the observed IR snapshot.
    for path in directory.glob('inferred-*.json'):
        if re.fullmatch(r'inferred-\d+\.json', path.name):
            names.update(('layout/' + path.name, 'layout/' + path.with_suffix('.py').name))
    for pid, link in manifest['point_links'].items():
        expected = [e['id'] for e in manifest['layouts'] if pid in e['point_ids']]
        state = 'linked' if len(expected) == 1 else 'ambiguous' if expected else 'unmapped'
        if link['layout_ids'] != expected or link['status'] != state: raise ValueError('layout link identity differs')
    return names
