"""Decode the per-output CTA/thread witness recorded beside a 2D MACA store."""
from ..numerics import coordinates
from .maca import read_snapshot
from .tensors import elements
from .writebacks import Matcher


def observed_writes(directory, run, target):
    spec = run['writebacks']
    shape = target['shape']
    tensor = read_snapshot(directory, spec['elements'])
    if len(shape) != 2 or tensor['dtype'] != 'int32' or tensor['shape'] != [*shape, 4]:
        raise ValueError('writeback witness must store row, column, CTA x and thread x for each output')
    source_lines = (directory / 'source.py').read_text(encoding='utf-8').splitlines()
    if not 1 <= spec['line'] <= len(source_lines):
        raise ValueError('invalid writeback source line')
    point = dict(id='output_writeback', mode='access', buffer=spec['buffer'], when='after', line=spec['line'],
                 source_path=run['source_path'], access=dict(memory_scope='global', dtype=target['dtype']),
                 writeback=dict(kernel=run['case']))
    vals = (v for _, v, _ in elements(tensor))
    events = []
    for i, (r, c, bx, tx) in enumerate(zip(vals, vals, vals, vals)):
        origin = [r, c]
        if origin != coordinates(i, shape) or bx < 0 or tx < 0:
            raise ValueError(f'incomplete or misindexed MACA writeback at logical element {i}')
        events.append(dict(launch=0, compile=0, point=point['id'], source=run['source_path'], line=point['line'],
                           block=[bx, 0, 0], thread=tx, visit=0, coordinates=[], ordinals=[], origin=origin,
                           stop=[r + 1, c + 1], extent=[1, 1], kind='store', operation='store',
                           buffer=spec['buffer'], writer_kind='store', memory_scope='global', active=True,
                           status='in_bounds', stride=[shape[1], 1], shape=shape, dtype=target['dtype'],
                           parameter=target['parameter']))
    return point, events


def matcher(directory, run, target):
    point, events = observed_writes(directory, run, target)
    binding = dict(status='exact', parameter=target['parameter'])
    selected = dict(launch=0, compile=0, point=point['id'], bound=True,
                    target=dict(parameter_hint=target['parameter'], discovery='complete', binding=binding),
                    coverage=dict(capture_integrity='complete'))
    # This fixture has one output allocation and one witnessed store per logical coordinate.
    target = dict(target, alias_group=0)
    return Matcher(dict(points=[selected]), events, target, [target])
