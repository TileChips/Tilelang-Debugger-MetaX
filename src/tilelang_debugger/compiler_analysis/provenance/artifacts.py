"""Snapshot serialization and shared provenance manifest fields."""
import json
from .regions import tir
from .frontend import identity
from .device import analyze


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def snapshot(directory, name, mod):
    from tilelang import tvm
    (directory / (name + '.json')).write_text(tvm.ir.save_json(mod), encoding='utf-8')
    (directory / (name + '.py')).write_text(mod.script(show_meta=True), encoding='utf-8')


class Capture:
    def __init__(self, directory, sources, points):
        self.directory = directory
        self.copies = []
        self.result = dict(schema='tilelang-provenance-v1', status='collecting', sources=sources,
                           operations=[], checkpoints=[], variables=[], point_links={}, frontend=[])
        for point in points:
            ids = [s['id'] for s in sources if s['line'] <= point['line'] <= s['end_line']]
            self.result['point_links'][point['id']] = dict(source_ids=ids, when=point['when'],
                                                          basis='source_statement_selection')

    def frontend(self, function):
        def visit(node):
            sid = identity(node)
            if sid and isinstance(node, tir.Call):
                self.result['frontend'].append(dict(source_id=sid, ir=str(node)))
        tir.stmt_functor.post_order_visit(function.body, visit)

    def device_evidence(self, device):
        return analyze(device, self.copies)

    def finish(self, device):
        snapshot(self.directory, 'device', device)
        self.result['device'] = self.device_evidence(device)
        self.result['status'] = 'captured'
        self.result['files'] = sorted(p.name for p in self.directory.iterdir() if p.is_file() and p.name != 'manifest.json')
        save(self.directory / 'manifest.json', self.result)
