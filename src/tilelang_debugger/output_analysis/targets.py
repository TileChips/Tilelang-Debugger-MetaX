"""Resolve frontend parameter identities to saved post-launch tensors."""
import json
from ..runtime.comparison import snapshot_mode


def catalog(capture, launch):
    if type(launch) is not int or launch < 0:
        raise ValueError('launch must be a nonnegative integer')
    from ..runtime.maca_capture import SCHEMA
    run_path = capture / 'run.json'
    if run_path.is_file():
        run = json.loads(run_path.read_text(encoding='utf-8'))
        if run.get('schema') == SCHEMA:
            from ..runtime.maca_capture import output_target
            return [output_target(run, launch)]
    execution = json.loads((capture / snapshot_mode(capture) / 'execution.json').read_text(encoding='utf-8'))
    launches = [item for item in execution['launches'] if item['launch'] == launch]
    if len(launches) != 1:
        raise ValueError(f'unknown launch: {launch}')
    call = launches[0]
    compilation = next(c for c in execution['compiles'] if c['compile'] == call['compile'])
    parameters, outputs = compilation['parameters'], compilation['outputs']
    # Snapshots store caller arguments first, then returned tensors in out_idx order.
    roles = [i for i in range(len(parameters)) if i not in outputs] + outputs
    folder = capture / snapshot_mode(capture) / 'launches' / str(launch)
    after = json.loads((folder / 'after.json').read_text(encoding='utf-8'))
    if len(after) != len(roles):
        raise ValueError('snapshot cardinality differs from parameter roles')
    targets = []
    for slot, (parameter, item) in enumerate(zip(roles, after)):
        if item['kind'] != 'tensor':
            continue
        returned = outputs.index(parameter) if parameter in outputs else None
        targets.append(dict(id=f'parameter:{parameter}', output_id=f'output:{returned}' if returned is not None else None,
                            parameter=parameter, name=parameters[parameter]['name'], snapshot=slot,
                            launch=launch, compile=call['compile'], shape=item['shape'], dtype=item['dtype'],
                            stride=item['stride'], storage_offset=item['storage_offset'], alias_group=item['alias_group']))
    return targets


def select(targets, identity):
    found = [t for t in targets if identity == t['id'] or identity == t['output_id']]
    if len(found) != 1:
        raise ValueError(f'unknown tensor target: {identity}; use --list-targets')
    return found[0]
