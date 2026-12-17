"""Store device-buffer observations and same-input MACA operator snapshots."""
import json
from pathlib import Path
import shutil
import tempfile
import uuid

from ..analysis import manifest, save
from ..numerics import finite_tolerance, json_number
from ..output_analysis.maca import write_snapshot

SCHEMA = 'maca-buffer-v1'


def _snapshot(directory, name, tensor):
    import torch
    tensor = tensor.detach().cpu().contiguous()
    raw = tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
    return write_snapshot(directory / (name + '.bin'), shape=list(tensor.shape),
                          dtype=str(tensor.dtype).removeprefix('torch.'), raw=raw)


def save_capture(directory, **capture):
    """Publish a complete evidence directory only after all snapshots and receipts are saved."""
    destination = Path(directory)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix='.maca-capture-') as scratch:
        staged = Path(scratch) / 'capture'
        _write_capture(staged, **capture)
        staged.rename(destination)
    return dict(case=capture['case'], capture=str(destination), points=len(capture['points']))


def _write_capture(directory, *, case, source, inputs, actual, baseline, expected, points,
                   atol, rtol, metadata=None, compiler=None, writeback=None):
    """Persist a completed launch. References may have a wider dtype."""
    import torch
    import tilelang
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    source = Path(source)
    shutil.copyfile(source, directory / 'source.py')
    inputs_meta = {name: _snapshot(directory, f'input-{i}', tensor)
                   for i, (name, tensor) in enumerate(inputs.items())}
    output = _snapshot(directory, 'actual', actual)
    plain = _snapshot(directory, 'baseline', baseline)
    if (plain['shape'], plain['dtype']) != (output['shape'], output['dtype']):
        raise ValueError('plain and instrumented outputs have different tensor types')
    if list(expected.shape) != output['shape']:
        raise ValueError('output reference shape differs')
    expected = expected.detach().cpu()
    save(directory / 'reference.json', dict(shape=list(expected.shape), dtype=str(expected.dtype).removeprefix('torch.'),
         values=[json_number(x) for x in expected.reshape(-1).tolist()]))
    specs = []
    for i, point in enumerate(points):
        spec = {k: v for k, v in point.items() if k not in ('actual', 'expected', 'writers')}
        spec['actual'] = _snapshot(directory, f'point-{i}', point['actual'])
        for key in ('expected', 'writers'):
            if point.get(key) is not None:
                if list(point[key].shape) != spec['actual']['shape']:
                    raise ValueError(f'point {i} {key} shape differs from its observation')
                spec[key] = _snapshot(directory, f'point-{i}-{key}', point[key])
        specs.append(spec)
    for mode, stages in (compiler or {}).items():
        if mode not in ('baseline', 'instrumented'):
            raise ValueError('invalid compilation mode')
        folder = directory / mode
        folder.mkdir()
        for stage, content in stages.items():
            if stage in ('layouts', 'source_links'):
                save(folder / (stage + '.json'), content)
            elif stage in ('frontend', 'inferred', 'expanded', 'device', 'code') and isinstance(content, str):
                (folder / f'{stage}.txt').write_text(content, encoding='utf-8')
            else:
                raise ValueError(f'invalid compiler evidence: {stage}')
    run = dict(schema=SCHEMA, run_id=str(uuid.uuid4()), case=case, source_path=source.name,
               environment=dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                                tilelang=str(getattr(tilelang, '__version__', 'unknown')), backend='maca'),
               inputs=inputs_meta, actual=output, baseline=plain, points=specs, metadata=metadata or {},
               atol=finite_tolerance(atol), rtol=finite_tolerance(rtol))
    if writeback is not None:
        run['writebacks'] = dict(line=writeback['line'], buffer=writeback['buffer'],
                                 elements=_snapshot(directory, 'writeback', writeback['elements']))
    save(directory / 'run.json', run)
    save(directory / 'capture-manifest.json', manifest(directory))


def output_target(run, launch):
    if type(launch) is not int or launch != 0:
        raise ValueError(f'unknown MACA launch: {launch}')
    actual = run['actual']
    return dict(id='output:0', output_id='output:0', name='output', parameter=None,
                launch=0, compile=0, shape=actual['shape'], dtype=actual['dtype'])


def verify(directory):
    """Validate file membership and content before an offline replay."""
    if any(p.is_symlink() for p in directory.rglob('*')):
        raise ValueError('MACA capture must not contain symbolic links')
    expected = json.loads((directory / 'capture-manifest.json').read_text(encoding='utf-8'))
    files = manifest(directory)
    if expected != {k: v for k, v in files.items() if k != 'capture-manifest.json'}:
        raise ValueError('MACA capture manifest differs from evidence')
    return files
